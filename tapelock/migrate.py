"""Option-A seamless, idempotent migration from legacy ashare_sim SQLite into TapeLock ShadowLedger."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
import logging
import math
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from tapelock.intel import _clean_text, ensure_intel_schema
from tapelock.rules import normalize_date_str, normalize_main_board_symbol, q2, q4
from tapelock.shadow import ShadowLedger

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)

_MIGRATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS migration_receipts (
    source_table TEXT NOT NULL,
    source_pk TEXT NOT NULL,
    target_table TEXT NOT NULL,
    target_pk TEXT NOT NULL,
    migrated_at TEXT NOT NULL,
    PRIMARY KEY (source_table, source_pk)
);

CREATE TABLE IF NOT EXISTS migrated_bots (
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    source_track TEXT NOT NULL,
    model_name TEXT NOT NULL,
    thinking_level TEXT NOT NULL,
    status TEXT NOT NULL,
    latest_playbook_version INTEGER NOT NULL DEFAULT 0,
    latest_playbook_md TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (track, arm_id)
);

CREATE TABLE IF NOT EXISTS migrated_position_flags (
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    sell_only_legacy INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (track, arm_id, symbol)
);

CREATE TABLE IF NOT EXISTS migrated_playbooks (
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_md TEXT NOT NULL DEFAULT '',
    nav_at_update REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (track, arm_id, version)
);
"""

_INDEX_DISPLAY_NAMES = {
    "sh000001": "上证指数",
    "000001": "上证指数",
    "sz399001": "深证成指",
    "399001": "深证成指",
    "sh000300": "沪深300",
    "000300": "沪深300",
    "sh000905": "中证500",
    "000905": "中证500",
}


@dataclass(frozen=True)
class MigrationReport:
    """Structured summary of an Option-A ashare_sim -> TapeLock migration run."""

    source_db: str
    target_db: str
    bots_migrated: int
    positions_migrated: int
    nav_rows_migrated: int
    orders_migrated: int
    trades_migrated: int
    reviews_migrated: int
    postmortems_migrated: int
    playbooks_migrated: int
    market_pulse_days_migrated: int
    sell_only_legacy_symbols: List[str] = field(default_factory=list)
    skipped_existing: int = 0
    idempotent_noop: bool = False
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconcileLegacyReport:
    """Structured summary of an authoritative ashare_sim -> shadow.db reconciliation run."""

    source_db: str
    target_db: str
    trade_date: str
    backup_path: str
    bots_reconciled: int
    cash_updated: int
    positions_replaced: int
    orders_expired: int
    orders_inserted: int
    idempotent_noop: bool
    per_bot: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


@contextmanager
def _open_source_snapshot(source_db: Path) -> Iterator[sqlite3.Connection]:
    """Copy source SQLite (plus -wal/-shm if present) into a private tempdir before opening."""
    resolved = Path(source_db).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Source ashare_sim database not found: {resolved}")
    with tempfile.TemporaryDirectory(prefix="tapelock_migrate_src_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        snap_db = tmp_path / resolved.name
        shutil.copy2(resolved, snap_db)
        for sfx in ("-wal", "-shm"):
            sidecar = resolved.with_name(resolved.name + sfx)
            if sidecar.exists():
                shutil.copy2(sidecar, tmp_path / sidecar.name)
        conn = sqlite3.connect(str(snap_db), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()


def _connect_source_ro(source_db: Path) -> sqlite3.Connection:
    """Open an immutable read-only SQLite connection (prefers _open_source_snapshot for live WAL safety)."""
    resolved = Path(source_db).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Source ashare_sim database not found: {resolved}")
    has_sidecars = any(resolved.with_name(resolved.name + sfx).exists() for sfx in ("-wal", "-shm"))
    uri = f"{resolved.as_uri()}?mode=ro" + ("" if has_sidecars else "&immutable=1")
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _source_tables(conn: sqlite3.Connection) -> set[str]:
    return {
        str(r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }


def _extract_bots_from_py_ast(raw: str, filename: str) -> Dict[str, Dict[str, Any]]:
    tree = ast.parse(raw, filename=filename)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "INITIAL_BOTS" for t in node.targets):
            continue
        val = ast.literal_eval(node.value)
        if isinstance(val, list):
            return {str(b["bot_id"]): dict(b) for b in val if isinstance(b, dict) and "bot_id" in b}
    return {}


def _load_optional_config_bots(config_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if config_path is None:
        return {}
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Config path not found: {cfg_file}")
    raw = cfg_file.read_text(encoding="utf-8")
    if cfg_file.suffix.lower() != ".json":
        return _extract_bots_from_py_ast(raw, str(cfg_file))
    parsed = json.loads(raw)
    items = parsed.get("INITIAL_BOTS", parsed) if isinstance(parsed, dict) else parsed
    return {str(b["bot_id"]): dict(b) for b in (items or []) if isinstance(b, dict) and "bot_id" in b}


def _map_track(raw_track: Any, initial_cash: float, bot_id: str) -> str:
    tr = str(raw_track or "").strip().upper()
    if tr in ("A", "MAIN_100K", "MAIN"):
        return "A"
    if tr in ("B", "SMALL_3K", "MICRO", "CANARY"):
        return "B"
    if bot_id.upper().startswith("B") or float(initial_cash) <= 5000.0:
        return "B"
    return "A"


def _normalize_or_flag_legacy(raw_symbol: str) -> Tuple[str, bool]:
    """Return (canonical_symbol, is_sell_only_legacy)."""
    s = str(raw_symbol or "").strip()
    try:
        return normalize_main_board_symbol(s), False
    except ValueError:
        low = s.lower()
        if re.match(r"^(?:sh|sz|bj)\.\d{6}$", low):
            return low, True
        if re.match(r"^(?:sh|sz|bj)\d{6}$", low):
            return f"{low[:2]}.{low[2:]}", True
        if re.match(r"^\d{6}$", low):
            if low.startswith(("68", "51", "56", "58")):
                return f"sh.{low}", True
            if low.startswith(("30", "15", "16", "12")):
                return f"sz.{low}", True
            if low.startswith(("43", "83", "87", "92")):
                return f"bj.{low}", True
        return low or "unknown", True


def _prev_day_iso(dt_str: str) -> str:
    return (date.fromisoformat(normalize_date_str(dt_str)) - timedelta(days=1)).isoformat()


def _receipt_exists(conn: sqlite3.Connection, source_table: str, source_pk: str) -> Optional[str]:
    row = conn.execute(
        "SELECT target_pk FROM migration_receipts WHERE source_table = ? AND source_pk = ?",
        (source_table, source_pk),
    ).fetchone()
    return str(row["target_pk"]) if row is not None else None


def _save_receipt(
    conn: sqlite3.Connection,
    source_table: str,
    source_pk: str,
    target_table: str,
    target_pk: str,
    ts: str,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO migration_receipts (
            source_table, source_pk, target_table, target_pk, migrated_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (source_table, source_pk, target_table, target_pk, ts),
    )


def _resolve_ref_date(src: sqlite3.Connection, tables: set[str]) -> str:
    candidates: List[str] = []
    for tbl in ("daily_nav", "orders", "daily_equity_breakdown"):
        if tbl in tables:
            row = src.execute(f"SELECT MAX(trade_date) FROM {tbl}").fetchone()
            if row and row[0]:
                candidates.append(str(row[0])[:10])
    return max(candidates) if candidates else datetime.now(BJT).strftime("%Y-%m-%d")


def _load_buy_date_bounds(
    src: sqlite3.Connection, tables: set[str]
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    bounds: Dict[Tuple[str, str], Tuple[str, str]] = {}
    if "orders" not in tables:
        return bounds
    rows = src.execute(
        """
        SELECT bot_id, symbol, MIN(trade_date) AS first_dt, MAX(trade_date) AS last_dt
        FROM orders
        WHERE UPPER(side) = 'BUY' AND UPPER(status) = 'FILLED'
        GROUP BY bot_id, symbol
        """
    ).fetchall()
    for r in rows:
        bounds[(str(r["bot_id"]), str(r["symbol"]))] = (str(r["first_dt"])[:10], str(r["last_dt"])[:10])
    return bounds


def _load_latest_playbooks(
    src: sqlite3.Connection, tables: set[str]
) -> Dict[str, Tuple[int, str]]:
    out: Dict[str, Tuple[int, str]] = {}
    if "playbooks" not in tables:
        return out
    rows = src.execute(
        """
        SELECT p.bot_id, p.version, p.content_md
        FROM playbooks p
        JOIN (
            SELECT bot_id, MAX(version) AS max_ver FROM playbooks GROUP BY bot_id
        ) m ON m.bot_id = p.bot_id AND m.max_ver = p.version
        """
    ).fetchall()
    for r in rows:
        out[str(r["bot_id"])] = (int(r["version"] or 1), str(r["content_md"] or ""))
    return out


def _load_bot_nav_meta(
    src: sqlite3.Connection, src_tables: set[str]
) -> Tuple[Dict[str, str], Dict[str, str]]:
    nav_fees: Dict[str, str] = {}
    started_dates: Dict[str, str] = {}
    if "daily_nav" not in src_tables:
        return nav_fees, started_dates
    for r in src.execute(
        "SELECT bot_id, MIN(trade_date) AS start_dt FROM daily_nav GROUP BY bot_id"
    ).fetchall():
        started_dates[str(r["bot_id"])] = str(r["start_dt"])[:10]
    for r in src.execute(
        """
        SELECT d.bot_id, d.total_fees
        FROM daily_nav d
        JOIN (SELECT bot_id, MAX(trade_date) AS max_dt FROM daily_nav GROUP BY bot_id) m
          ON m.bot_id = d.bot_id AND m.max_dt = d.trade_date
        """
    ).fetchall():
        nav_fees[str(r["bot_id"])] = str(q2(r["total_fees"] or 0.0))
    return nav_fees, started_dates


def _upsert_migrated_bot_meta(
    dst: sqlite3.Connection,
    track: str,
    bid: str,
    src_track: str,
    b: sqlite3.Row,
    meta: Mapping[str, Any],
    pb_ver: int,
    pb_md: str,
    now_ts: str,
) -> None:
    dst.execute(
        """
        INSERT INTO migrated_bots (
            track, arm_id, source_track, model_name, thinking_level, status,
            latest_playbook_version, latest_playbook_md, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(track, arm_id) DO UPDATE SET
            source_track = excluded.source_track,
            model_name = excluded.model_name,
            thinking_level = excluded.thinking_level,
            status = excluded.status,
            latest_playbook_version = CASE
                WHEN excluded.latest_playbook_version > migrated_bots.latest_playbook_version
                THEN excluded.latest_playbook_version
                ELSE migrated_bots.latest_playbook_version END,
            latest_playbook_md = CASE
                WHEN excluded.latest_playbook_version > migrated_bots.latest_playbook_version
                THEN excluded.latest_playbook_md
                ELSE migrated_bots.latest_playbook_md END,
            updated_at = excluded.updated_at
        """,
        (
            track,
            bid,
            src_track or track,
            str(b["model_name"] or meta.get("model_name") or bid),
            str(b["thinking_level"] or meta.get("thinking_level") or ""),
            str(b["status"] or "ACTIVE"),
            pb_ver,
            pb_md,
            now_ts,
        ),
    )


def _migrate_bots(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    cfg_bots: Mapping[str, Mapping[str, Any]],
    playbooks: Mapping[str, Tuple[int, str]],
    ref_date: str,
    now_ts: str,
) -> Tuple[Dict[str, str], Dict[str, float], int, int, int]:
    if "bots" not in src_tables:
        return {}, {}, 0, 0, 0

    nav_fees, started_dates = _load_bot_nav_meta(src, src_tables)
    track_by_bot: Dict[str, str] = {}
    init_cash_by_bot: Dict[str, float] = {}
    bots_migrated = 0
    playbooks_migrated = 0
    skipped = 0

    for b in src.execute("SELECT * FROM bots ORDER BY bot_id ASC").fetchall():
        bid = str(b["bot_id"])
        meta = cfg_bots.get(bid, {})
        init_cash = float(b["initial_cash"] if b["initial_cash"] is not None else meta.get("initial_cash", 100000.0))
        cash_bal = float(b["cash_balance"] if b["cash_balance"] is not None else init_cash)
        src_track = str(b["track"] or meta.get("track") or "")
        track = _map_track(src_track, init_cash, bid)
        track_by_bot[bid] = track
        init_cash_by_bot[bid] = init_cash

        pb_ver, pb_md = playbooks.get(bid, (0, ""))
        playbooks_migrated += int(pb_ver > 0)
        _upsert_migrated_bot_meta(dst, track, bid, src_track, b, meta, pb_ver, pb_md, now_ts)

        if _receipt_exists(dst, "bots", bid) is not None:
            skipped += 1
            continue
        if dst.execute("SELECT 1 FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, bid)).fetchone() is None:
            dst.execute(
                """
                INSERT INTO shadow_arms (
                    track, arm_id, arm_role, initial_cash, initial_equity, cash_balance,
                    total_fees, total_dividend_tax, started_date, updated_at
                ) VALUES (?, ?, 'migrated_bot', ?, ?, ?, ?, '0.00', ?, ?)
                """,
                (track, bid, str(q2(init_cash)), str(q2(init_cash)), str(q2(cash_bal)), nav_fees.get(bid, "0.00"), started_dates.get(bid, ref_date), now_ts),
            )
        _save_receipt(dst, "bots", bid, "shadow_arms", f"{track}:{bid}", now_ts)
        bots_migrated += 1

    return track_by_bot, init_cash_by_bot, bots_migrated, playbooks_migrated, skipped


def _build_position_lots(
    total_qty: int,
    sellable_qty: int,
    first_buy_date: str,
    last_buy_date: str,
    ref_date: str,
) -> List[Tuple[int, str, str]]:
    sellable = max(0, min(total_qty, int(sellable_qty)))
    locked = total_qty - sellable
    prev_ref = _prev_day_iso(ref_date)
    lots: List[Tuple[int, str, str]] = []
    if sellable > 0:
        buy_dt = first_buy_date if first_buy_date <= ref_date else ref_date
        unlock_dt = min(buy_dt, prev_ref)
        lots.append((sellable, buy_dt, unlock_dt))
    if locked > 0:
        buy_dt = last_buy_date
        unlock_dt = max(last_buy_date, ref_date)
        lots.append((locked, buy_dt, unlock_dt))
    return lots


def _refresh_imported_cash(  # CHANGED
    src: sqlite3.Connection, dst: sqlite3.Connection, now_ts: str,
    *, has_bots_table: bool = True,
) -> Tuple[set[Tuple[str, str]], int]:
    # CHANGED: Leave books with TapeLock executions or settlements under local ownership.
    imported = {(r[0], r[1]) for r in dst.execute("""
        SELECT a.track, a.arm_id FROM shadow_arms a
        JOIN migration_receipts b ON b.source_table = 'bots' AND b.source_pk = a.arm_id
          AND b.target_pk = a.track || ':' || a.arm_id
        WHERE a.arm_role = 'migrated_bot'
          AND NOT EXISTS (
            SELECT 1 FROM shadow_orders o
            WHERE o.track = a.track AND o.arm_id = a.arm_id AND o.status = 'FILLED'
              AND NOT EXISTS (
                SELECT 1 FROM migration_receipts m
                WHERE m.target_table = 'shadow_orders' AND m.target_pk = CAST(o.order_id AS TEXT)
              )
          )
          AND NOT EXISTS (
            SELECT 1 FROM shadow_order_receipts r WHERE r.track = a.track AND r.arm_id = a.arm_id
          )
          AND NOT EXISTS (
            SELECT 1 FROM shadow_daily_nav n
            WHERE n.track = a.track AND n.arm_id = a.arm_id
              AND (n.snapshot_path <> '' OR NOT EXISTS (
                SELECT 1 FROM migration_receipts m WHERE m.source_table = 'daily_nav'
                  AND m.target_pk = n.trade_date || ':' || n.track || ':' || n.arm_id
              ))
          )
    """)}
    changes = 0
    if not has_bots_table:
        return imported, changes
    cash_by_arm = dict(src.execute("SELECT bot_id, cash_balance FROM bots WHERE cash_balance IS NOT NULL"))
    for track, arm in sorted(imported):
        if arm in cash_by_arm:
            amount = str(q2(cash_by_arm[arm]))
            changes += dst.execute("""
                UPDATE shadow_arms SET cash_balance = ?, updated_at = ?
                WHERE track = ? AND arm_id = ? AND cash_balance <> ?
            """, (amount, now_ts, track, arm, amount)).rowcount
    return imported, changes


def _refresh_imported_lots(  # CHANGED
    dst: sqlite3.Connection, track: str, src_pk: str, lot_ids: str,
    expected: List[Tuple[int, str, str, str]],
) -> bool:
    arm = src_pk.split(":", 1)[0]
    ids = [(track, arm, lot_id) for lot_id in lot_ids.split(",")]
    old_lots = dst.execute("""
        SELECT qty, buy_date, unlock_after_date, cost_price FROM shadow_positions
        WHERE track = ? AND arm_id = ? AND instr(',' || ? || ',', ',' || lot_id || ',') > 0
        ORDER BY lot_id
    """, (track, arm, lot_ids)).fetchall()
    if expected and [tuple(lot) for lot in old_lots] == expected:
        return False
    dst.executemany("DELETE FROM shadow_positions WHERE track = ? AND arm_id = ? AND lot_id = ?", ids)
    dst.execute("DELETE FROM migration_receipts WHERE source_table = 'positions' AND source_pk = ?", (src_pk,))
    return True


def _insert_imported_position(  # CHANGED
    dst: sqlite3.Connection, track: str, bid: str, symbol: str, cost: str,
    lots: List[Tuple[int, str, str]], src_pk: str, now_ts: str,
) -> None:
    ids = []
    for qty, buy_dt, unlock_dt in lots:
        cur = dst.execute("""
            INSERT INTO shadow_positions (
                track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div
            ) VALUES (?, ?, ?, ?, ?, ?, ?, '0.00')
        """, (track, bid, symbol, qty, cost, buy_dt, unlock_dt))
        ids.append(str(cur.lastrowid))
    _save_receipt(dst, "positions", src_pk, "shadow_positions", ",".join(ids), now_ts)


def _remove_closed_imported_positions(  # CHANGED
    dst: sqlite3.Connection, receipts: Mapping[str, str], track_by_bot: Mapping[str, str],
    imported: set[Tuple[str, str]],
) -> int:
    removed = 0
    for src_pk, lot_ids in receipts.items():
        bid = src_pk.split(":", 1)[0]
        track = track_by_bot.get(bid)
        if track is not None and (track, bid) in imported:
            _refresh_imported_lots(dst, track, src_pk, lot_ids, [])
            removed += 1
    return removed


def _migrate_positions(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    track_by_bot: Mapping[str, str],
    ref_date: str,
    now_ts: str,
    imported: set[Tuple[str, str]],  # CHANGED
) -> Tuple[int, int, List[str]]:
    if "positions" not in src_tables:
        return 0, 0, []

    buy_bounds = _load_buy_date_bounds(src, src_tables)
    rows = src.execute("SELECT * FROM positions WHERE total_qty > 0 ORDER BY bot_id ASC, symbol ASC").fetchall()
    migrated = 0
    skipped = 0
    legacy_syms: List[str] = []
    receipts = dict(dst.execute("SELECT source_pk, target_pk FROM migration_receipts WHERE source_table = 'positions'"))  # CHANGED

    for r in rows:
        bid = str(r["bot_id"])
        raw_sym = str(r["symbol"])
        track = track_by_bot.get(bid, _map_track("", 100000.0, bid))
        if (track, bid) not in imported:  # CHANGED
            skipped += 1
            continue
        canon_sym, is_legacy = _normalize_or_flag_legacy(raw_sym)
        if is_legacy:
            legacy_syms.append(canon_sym)
            dst.execute(
                """
                INSERT INTO migrated_position_flags (track, arm_id, symbol, sell_only_legacy, reason)
                VALUES (?, ?, ?, 1, 'NON_MAIN_BOARD_LEGACY')
                ON CONFLICT(track, arm_id, symbol) DO UPDATE SET
                    sell_only_legacy = 1,
                    reason = excluded.reason
                """,
                (track, bid, canon_sym),
            )

        cost_str = str(q4(r["avg_cost"] or 0.0))
        first_dt, last_dt = buy_bounds.get((bid, raw_sym), (ref_date, ref_date))
        lots = _build_position_lots(int(r["total_qty"]), int(r["sellable_qty"]), first_dt, last_dt, ref_date)  # CHANGED
        src_pk = f"{bid}:{raw_sym}"  # CHANGED
        old_ids = receipts.pop(src_pk, None)  # CHANGED
        if old_ids and not _refresh_imported_lots(dst, track, src_pk, old_ids, [(*lot, cost_str) for lot in lots]):  # CHANGED
            skipped += 1
            continue
        _insert_imported_position(dst, track, bid, canon_sym, cost_str, lots, src_pk, now_ts)  # CHANGED
        migrated += 1

    migrated += _remove_closed_imported_positions(dst, receipts, track_by_bot, imported)  # CHANGED
    return migrated, skipped, sorted(set(legacy_syms))


def _load_equity_breakdown(
    src: sqlite3.Connection, src_tables: set[str]
) -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    breakdown: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    if "daily_equity_breakdown" not in src_tables:
        return breakdown
    for b in src.execute(
        "SELECT trade_date, bot_id, cash_balance, market_value, total_equity FROM daily_equity_breakdown"
    ):
        breakdown[(str(b["trade_date"])[:10], str(b["bot_id"]))] = (
            float(b["cash_balance"]),
            float(b["market_value"]),
            float(b["total_equity"]),
        )
    return breakdown


def _insert_nav_row(
    dst: sqlite3.Connection,
    r: sqlite3.Row,
    track: str,
    base_cash: float,
    prev_eq: float,
    bd: Optional[Tuple[float, float, float]],
    now_ts: str,
) -> bool:
    dt = normalize_date_str(str(r["trade_date"]))
    bid = str(r["bot_id"])
    eq = float(r["total_equity"])
    cash_bal = bd[0] if bd is not None else eq
    mv = bd[1] if bd is not None else 0.0
    daily_ret = (eq / prev_eq - 1.0) if prev_eq > 0.0 else 0.0
    log_nav = math.log(max(eq, 1e-9) / max(base_cash, 1e-9))
    cum_ret = float(
        r["cum_return"]
        if r["cum_return"] is not None
        else (eq / base_cash - 1.0 if base_cash > 0 else 0.0)
    )
    total_fees = float(r["total_fees"] or 0.0)
    cur = dst.execute(
        """
        INSERT OR IGNORE INTO shadow_daily_nav (
            trade_date, track, arm_id, cash_balance, market_value, total_equity,
            daily_return, net_log_nav, cum_return, total_fees, settle_quality,
            snapshot_path, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLEAN', '', ?)
        """,
        (dt, track, bid, cash_bal, mv, eq, daily_ret, log_nav, cum_ret, total_fees, now_ts),
    )
    if cur.rowcount > 0:  # CHANGED: A collision with a locally settled row does not transfer ownership.
        _save_receipt(dst, "daily_nav", f"{dt}:{bid}", "shadow_daily_nav", f"{dt}:{track}:{bid}", now_ts)
    return cur.rowcount > 0


def _migrate_nav(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    track_by_bot: Mapping[str, str],
    init_cash_by_bot: Mapping[str, float],
    now_ts: str,
    imported: set[Tuple[str, str]],
) -> Tuple[int, int]:
    if "daily_nav" not in src_tables:
        return 0, 0
    breakdown = _load_equity_breakdown(src, src_tables)
    prev_eq_by_bot: Dict[str, float] = {}
    migrated = 0
    skipped = 0
    for r in src.execute("SELECT * FROM daily_nav ORDER BY bot_id ASC, trade_date ASC").fetchall():
        dt = normalize_date_str(str(r["trade_date"]))
        bid = str(r["bot_id"])
        base_cash = float(init_cash_by_bot.get(bid, 100000.0))
        prev_eq = prev_eq_by_bot.get(bid, base_cash)
        prev_eq_by_bot[bid] = float(r["total_equity"])
        track = track_by_bot.get(bid, _map_track("", 100000.0, bid))
        if (track, bid) not in imported:
            skipped += 1
            continue
        if _receipt_exists(dst, "daily_nav", f"{dt}:{bid}") is not None:
            skipped += 1
            continue
        if _insert_nav_row(dst, r, track, base_cash, prev_eq, breakdown.get((dt, bid)), now_ts):
            migrated += 1
        else:
            skipped += 1
    return migrated, skipped


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


def _s_or(val: Any, default: str = "") -> str:
    return str(val) if val not in (None, "") else default


def _build_order_insert_params(
    o: sqlite3.Row, track: str, bid: str, now_ts: str
) -> Tuple[Any, ...]:
    canon_sym, _ = _normalize_or_flag_legacy(_s_or(o["symbol"]))
    status = _s_or(o["status"], "PENDING").upper()
    qty = int(o["qty"])
    exec_px = _opt_float(o["exec_price"])
    filled_qty = qty if status == "FILLED" else 0
    amount = round(exec_px * filled_qty, 2) if (exec_px and filled_qty) else 0.0
    fee_val = float(o["fee"]) if o["fee"] is not None else 0.0
    return (
        normalize_date_str(str(o["trade_date"])), track, bid, canon_sym,
        _s_or(o["side"]).upper(), _s_or(o["order_type"], "MARKET").upper(), qty,
        exec_px, _opt_float(o["cond_low"]), _opt_float(o["cond_high"]), status,
        exec_px, filled_qty, amount, fee_val,
        _s_or(o["reject_reason"]), _s_or(o["reason"]), _s_or(o["created_at"], now_ts), o["filled_at"],
    )


def _insert_one_order(
    dst: sqlite3.Connection, o: sqlite3.Row, track: str, bid: str, now_ts: str
) -> int:
    params = _build_order_insert_params(o, track, bid, now_ts)
    cur = dst.execute(
        "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, "
        "cond_low, cond_high, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, "
        "reject_reason, reason, submitted_at, settled_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, NULL, ?, ?, ?, ?)",
        params,
    )
    return int(cur.lastrowid)


def _migrate_orders(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    track_by_bot: Mapping[str, str],
    now_ts: str,
    imported: set[Tuple[str, str]],  # CHANGED
) -> Tuple[int, int, Dict[int, int]]:
    orders_migrated = 0
    skipped = 0
    order_id_map: Dict[int, int] = {}
    if "orders" not in src_tables:
        return 0, 0, order_id_map
    for o in src.execute("SELECT * FROM orders ORDER BY trade_date ASC, order_id ASC").fetchall():
        src_oid = int(o["order_id"])
        bid = str(o["bot_id"])  # CHANGED
        track = track_by_bot.get(bid, _map_track("", 100000.0, bid))  # CHANGED
        if (track, bid) not in imported:
            skipped += 1
            continue
        existing_target = _receipt_exists(dst, "orders", str(src_oid))
        if existing_target is not None:
            order_id_map[src_oid] = int(existing_target)
            if (track, bid) in imported and _s_or(o["status"], "PENDING").upper() != "PENDING":  # CHANGED
                params = _build_order_insert_params(o, track, bid, now_ts)
                updated = dst.execute("""
                    UPDATE shadow_orders SET status = ?, exec_price = ?, filled_qty = ?, amount = ?,
                        fee = ?, reject_reason = ?, settled_at = ?
                    WHERE order_id = ? AND status = 'PENDING'
                """, (*params[10:16], params[18], existing_target)).rowcount
                if updated:
                    orders_migrated += 1
                    continue
            skipped += 1
            continue
        new_oid = _insert_one_order(dst, o, track, bid, now_ts)
        order_id_map[src_oid] = new_oid
        _save_receipt(dst, "orders", str(src_oid), "shadow_orders", str(new_oid), now_ts)
        orders_migrated += 1
    return orders_migrated, skipped, order_id_map


def _migrate_trades(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    track_by_bot: Mapping[str, str],
    order_id_map: Mapping[int, int],
    now_ts: str,
    imported: set[Tuple[str, str]],
) -> Tuple[int, int]:
    trades_migrated = 0
    skipped = 0
    if "trades" not in src_tables:
        return 0, 0
    for t in src.execute("SELECT * FROM trades ORDER BY trade_id ASC").fetchall():
        src_tid = int(t["trade_id"])
        bid = str(t["bot_id"])
        track = track_by_bot.get(bid, _map_track("", 100000.0, bid))
        if (track, bid) not in imported:
            skipped += 1
            continue
        if _receipt_exists(dst, "trades", str(src_tid)) is not None:
            skipped += 1
            continue
        canon_sym, _ = _normalize_or_flag_legacy(str(t["symbol"]))
        close_oid = int(t["close_order_id"] or 0)
        cur = dst.execute(
            """
            INSERT INTO shadow_realized_trades (
                trade_date, track, arm_id, symbol, sell_order_id, qty,
                entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?)
            """,
            (
                normalize_date_str(str(t["exit_date"] or t["created_at"])), track, bid, canon_sym,
                order_id_map.get(close_oid, close_oid), int(t["qty"]),
                float(t["entry_avg_cost"]), float(t["exit_price"]),
                float(t["gross_pnl"]), float(t["fees"] or 0.0), float(t["net_pnl"]),
            ),
        )
        _save_receipt(dst, "trades", str(src_tid), "shadow_realized_trades", str(cur.lastrowid), now_ts)
        trades_migrated += 1
    return trades_migrated, skipped


def _migrate_eod_closes(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    now_ts: str,
) -> None:
    if "eod_prices" not in src_tables:
        return
    rows = src.execute(
        """
        SELECT e.symbol, e.close_price, e.trade_date
        FROM eod_prices e
        JOIN (SELECT symbol, MAX(trade_date) AS max_dt FROM eod_prices GROUP BY symbol) m
          ON m.symbol = e.symbol AND m.max_dt = e.trade_date
        """
    ).fetchall()
    for r in rows:
        canon_sym, _ = _normalize_or_flag_legacy(str(r["symbol"]))
        dt = normalize_date_str(str(r["trade_date"]))
        if _receipt_exists(dst, "eod_prices", f"{dt}:{canon_sym}") is not None:
            continue
        dst.execute(
            """
            INSERT INTO shadow_last_closes (symbol, close_price, trade_date)
            VALUES (?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                close_price = CASE WHEN excluded.trade_date >= shadow_last_closes.trade_date THEN excluded.close_price ELSE shadow_last_closes.close_price END,
                trade_date = CASE WHEN excluded.trade_date >= shadow_last_closes.trade_date THEN excluded.trade_date ELSE shadow_last_closes.trade_date END
            """,
            (canon_sym, str(q2(r["close_price"])), dt),
        )
        _save_receipt(dst, "eod_prices", f"{dt}:{canon_sym}", "shadow_last_closes", canon_sym, now_ts)


def _migrate_reviews(
    src: sqlite3.Connection, dst: sqlite3.Connection, src_tables: set[str], now_ts: str
) -> Tuple[int, int]:
    migrated = 0
    skipped = 0
    if "review_reports" not in src_tables:
        return 0, 0
    for r in src.execute("SELECT * FROM review_reports ORDER BY report_id ASC").fetchall():
        rid = str(r["report_id"])
        if _receipt_exists(dst, "review_reports", rid) is not None:
            skipped += 1
            continue
        rkey = f"ashare_sim:review:{rid}"
        body = str(r["content_md"] or "")
        dst.execute(
            """
            INSERT OR IGNORE INTO intel_audit_reviews (
                review_key, report_date, report_type, title, summary, content_md, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'ashare_sim', ?)
            """,
            (
                rkey, normalize_date_str(str(r["report_date"])), str(r["report_type"] or "daily"),
                _clean_text(r["title"], 140), _clean_text(body, 260), body, str(r["created_at"] or now_ts),
            ),
        )
        _save_receipt(dst, "review_reports", rid, "intel_audit_reviews", rkey, now_ts)
        migrated += 1
    return migrated, skipped


def _insert_one_postmortem(dst: sqlite3.Connection, p: sqlite3.Row, now_ts: str) -> str:
    pkey = f"ashare_sim:pm:{int(p['postmortem_id'])}"
    canon_sym, _ = _normalize_or_flag_legacy(str(p["symbol"]))
    tid = int(p["trade_id"]) if p["trade_id"] is not None else None
    params = (
        pkey, tid, str(p["bot_id"]), canon_sym, int(p["holding_days"] or 0), float(p["pnl_pct"] or 0.0),
        _opt_float(p["csi300_pct"]), _opt_float(p["excess_pct"]), _opt_float(p["mfe_pct"]), _opt_float(p["mae_pct"]),
        int(p["stop_breached"] or 0), int(p["limit_down_blocked"] or 0),
        str(p["exit_type"] or ""), str(p["attr_tag"] or ""), str(p["rule_reason"] or ""), str(p["created_at"] or now_ts),
    )
    dst.execute(
        "INSERT OR IGNORE INTO intel_trade_postmortems (postmortem_key, trade_id, bot_id, symbol, holding_days, "
        "pnl_pct, csi300_pct, excess_pct, mfe_pct, mae_pct, stop_breached, limit_down_blocked, exit_type, "
        "attr_tag, rule_reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        params,
    )
    return pkey


def _migrate_postmortems(
    src: sqlite3.Connection, dst: sqlite3.Connection, src_tables: set[str], now_ts: str
) -> Tuple[int, int]:
    if "trade_postmortems" not in src_tables:
        return 0, 0
    migrated, skipped = 0, 0
    for p in src.execute("SELECT * FROM trade_postmortems ORDER BY postmortem_id ASC").fetchall():
        pid = str(p["postmortem_id"])
        if _receipt_exists(dst, "trade_postmortems", pid) is not None:
            skipped += 1
            continue
        pkey = _insert_one_postmortem(dst, p, now_ts)
        _save_receipt(dst, "trade_postmortems", pid, "intel_trade_postmortems", pkey, now_ts)
        migrated += 1
    return migrated, skipped


def _load_source_indices_and_breadth(
    src: sqlite3.Connection, src_tables: set[str]
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, sqlite3.Row]]:
    indices_by_dt: Dict[str, List[Dict[str, Any]]] = {}
    if "daily_indices" in src_tables:
        for idx_row in src.execute("SELECT * FROM daily_indices ORDER BY trade_date ASC, code ASC").fetchall():
            dt = normalize_date_str(str(idx_row["trade_date"]))
            code = str(idx_row["code"]).lower()
            pct_raw = float(idx_row["pct_chg"] or 0.0)
            # Derive the ratio from prices when available: the legacy 0.35 magnitude heuristic
            # mis-scaled ordinary index moves (e.g. +0.25% stored as 0.25 became +25%).
            prev_c, last_c = idx_row["prev_close"], idx_row["close_price"]
            try:
                prev_f, last_f = float(prev_c or 0.0), float(last_c or 0.0)
            except (TypeError, ValueError):
                prev_f, last_f = 0.0, 0.0
            if prev_f > 0.0 and last_f > 0.0:
                pct = last_f / prev_f - 1.0
            else:
                pct = pct_raw / 100.0
            indices_by_dt.setdefault(dt, []).append(
                {"code": code, "name": _INDEX_DISPLAY_NAMES.get(code, str(idx_row["name"] or code)), "last": float(idx_row["close_price"]), "pct": pct}
            )
    breadth_by_dt: Dict[str, sqlite3.Row] = {}
    if "daily_market_breadth" in src_tables:
        for br in src.execute("SELECT * FROM daily_market_breadth ORDER BY trade_date ASC").fetchall():
            breadth_by_dt[normalize_date_str(str(br["trade_date"]))] = br
    return indices_by_dt, breadth_by_dt


def _migrate_market_pulse(
    src: sqlite3.Connection, dst: sqlite3.Connection, src_tables: set[str], now_ts: str
) -> Tuple[int, int]:
    indices_by_dt, breadth_by_dt = _load_source_indices_and_breadth(src, src_tables)
    migrated = 0
    skipped = 0
    for dt in sorted(set(indices_by_dt) | set(breadth_by_dt)):
        if _receipt_exists(dst, "market_pulse", dt) is not None:
            skipped += 1
            continue
        br = breadth_by_dt.get(dt)
        b_vals = (int(br["total"]), int(br["advancers"]), int(br["decliners"]), int(br["flat"]), int(br["limit_up"]), int(br["limit_down"]), str(br["sentiment_json"] or "{}"), str(br["updated_at"] or now_ts)) if br is not None else (0, 0, 0, 0, 0, 0, "{}", now_ts)
        dst.execute(
            """
            INSERT OR IGNORE INTO intel_market_pulse (
                trade_date, indices_json, total, advancers, decliners, flat,
                limit_up, limit_down, sentiment_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (dt, json.dumps(indices_by_dt.get(dt, []), ensure_ascii=False), *b_vals),
        )
        _save_receipt(dst, "market_pulse", dt, "intel_market_pulse", dt, now_ts)
        migrated += 1
    return migrated, skipped


def _migrate_playbooks(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    track_by_bot: Mapping[str, str],
    now_ts: str,
) -> Tuple[int, int]:
    if "playbooks" not in src_tables:
        return 0, 0
    migrated = 0
    skipped = 0
    for p in src.execute("SELECT * FROM playbooks ORDER BY bot_id ASC, version ASC").fetchall():
        bid = str(p["bot_id"])
        ver = int(p["version"] or 1)
        src_pk = f"{bid}:{ver}"
        if _receipt_exists(dst, "playbooks", src_pk) is not None:
            skipped += 1
            continue
        track = track_by_bot.get(bid, _map_track("", 100000.0, bid))
        dst.execute(
            """
            INSERT OR IGNORE INTO migrated_playbooks (
                track, arm_id, version, content_md, nav_at_update, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                track, bid, ver, str(p["content_md"] or ""),
                float(p["nav_at_update"]) if p["nav_at_update"] is not None else None,
                str(p["created_at"] or now_ts),
            ),
        )
        _save_receipt(dst, "playbooks", src_pk, "migrated_playbooks", f"{track}:{bid}:{ver}", now_ts)
        migrated += 1
    return migrated, skipped


def _run_migration_tx(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    src_tables: set[str],
    cfg_bots: Mapping[str, Mapping[str, Any]],
    playbooks: Mapping[str, Tuple[int, str]],
    ref_date: str,
    now_ts: str,
) -> Dict[str, Any]:
    track_by_bot, init_cash_by_bot, n_bots, _pb_latest_cnt, sk_bots = _migrate_bots(
        src, dst, src_tables, cfg_bots, playbooks, ref_date, now_ts
    )
    imported, cash_updates = _refresh_imported_cash(src, dst, now_ts, has_bots_table=("bots" in src_tables))
    n_pos, sk_pos, legacy_syms = _migrate_positions(src, dst, src_tables, track_by_bot, ref_date, now_ts, imported)  # CHANGED
    n_nav, sk_nav = _migrate_nav(src, dst, src_tables, track_by_bot, init_cash_by_bot, now_ts, imported)
    n_ord, sk_ord, order_id_map = _migrate_orders(src, dst, src_tables, track_by_bot, now_ts, imported)  # CHANGED
    n_trd, sk_trd = _migrate_trades(src, dst, src_tables, track_by_bot, order_id_map, now_ts, imported)
    _migrate_eod_closes(src, dst, src_tables, now_ts)
    n_pb, sk_pb = _migrate_playbooks(src, dst, src_tables, track_by_bot, now_ts)
    n_rev, sk_rev = _migrate_reviews(src, dst, src_tables, now_ts)
    n_pm, sk_pm = _migrate_postmortems(src, dst, src_tables, now_ts)
    n_pulse, sk_pulse = _migrate_market_pulse(src, dst, src_tables, now_ts)
    return {
        "n_bots": n_bots, "n_pos": n_pos, "n_nav": n_nav, "n_ord": n_ord, "n_trd": n_trd,
        "n_rev": n_rev, "n_pm": n_pm, "n_pb": n_pb, "n_pulse": n_pulse,
        "legacy_syms": legacy_syms,
        "cash_updates": cash_updates,  # CHANGED
        "skipped": sk_bots + sk_pos + sk_nav + sk_ord + sk_trd + sk_pb + sk_rev + sk_pm + sk_pulse,
    }


def _missing_source_report(src_path: Path, tgt_path: Path, allow_missing_source: bool) -> MigrationReport:
    if not allow_missing_source:
        raise FileNotFoundError(f"Source ashare_sim database not found: {src_path.resolve()}")
    msg = f"Source ashare_sim database not found: {src_path.resolve()}; skipping migration."
    logger.warning(msg)
    return MigrationReport(
        source_db=str(src_path.resolve()),
        target_db=str(tgt_path.resolve()),
        bots_migrated=0, positions_migrated=0, nav_rows_migrated=0,
        orders_migrated=0, trades_migrated=0, reviews_migrated=0,
        postmortems_migrated=0, playbooks_migrated=0, market_pulse_days_migrated=0,
        sell_only_legacy_symbols=[], skipped_existing=0, idempotent_noop=True, warning=msg,
    )


def migrate_ashare_sim(
    source_db: Path,
    target_shadow_db: Path,
    config_path: Optional[Path] = None,
    *,
    allow_missing_source: bool = True,
) -> MigrationReport:
    """Migrate all ashare_sim bots, cash, positions, NAV curves, orders, trades, and reviews idempotently."""
    src_path = Path(source_db)
    tgt_path = Path(target_shadow_db)
    if not src_path.exists():
        return _missing_source_report(src_path, tgt_path, allow_missing_source)
    cfg_bots = _load_optional_config_bots(config_path)
    ledger = ShadowLedger(tgt_path)
    now_ts = _now_iso_bjt()

    with _open_source_snapshot(src_path) as src:
        src_tables = _source_tables(src)
        ref_date = _resolve_ref_date(src, src_tables)
        playbooks = _load_latest_playbooks(src, src_tables)
        dst = ledger._connect(immediate=True)
        try:
            dst.executescript(_MIGRATION_SCHEMA_SQL)
            ensure_intel_schema(dst)
            dst.execute("BEGIN IMMEDIATE;")
            try:
                res = _run_migration_tx(src, dst, src_tables, cfg_bots, playbooks, ref_date, now_ts)
                dst.execute("COMMIT;")
            except Exception:
                if dst.in_transaction:
                    dst.execute("ROLLBACK;")
                raise
        finally:
            dst.close()

    total_new = res["n_bots"] + res["n_pos"] + res["n_nav"] + res["n_ord"] + res["n_trd"] + res["n_pb"] + res["n_rev"] + res["n_pm"] + res["n_pulse"] + res["cash_updates"]  # CHANGED
    return MigrationReport(
        source_db=str(src_path.resolve()),
        target_db=str(tgt_path.resolve()),
        bots_migrated=res["n_bots"],
        positions_migrated=res["n_pos"],
        nav_rows_migrated=res["n_nav"],
        orders_migrated=res["n_ord"],
        trades_migrated=res["n_trd"],
        reviews_migrated=res["n_rev"],
        postmortems_migrated=res["n_pm"],
        playbooks_migrated=res["n_pb"],
        market_pulse_days_migrated=res["n_pulse"],
        sell_only_legacy_symbols=res["legacy_syms"],
        skipped_existing=res["skipped"],
        idempotent_noop=(total_new == 0 and res["skipped"] > 0),
    )


def _backup_sqlite_online(target_db: Path) -> Path:
    """Create a timestamped online SQLite backup before modifying target_db."""
    backup_dir = target_db.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    now_bjt = datetime.now(BJT)
    backup_path = backup_dir / f"shadow_pre_reconcile_{now_bjt.strftime('%Y%m%d_%H%M%S')}.db"
    if backup_path.exists():
        backup_path = backup_dir / f"shadow_pre_reconcile_{now_bjt.strftime('%Y%m%d_%H%M%S_%f')}.db"
    src_conn = sqlite3.connect(str(target_db), timeout=10.0)
    try:
        dst_conn = sqlite3.connect(str(backup_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return backup_path


def _reconcile_bot_cash(
    dst: sqlite3.Connection,
    track: str,
    bid: str,
    init_cash: float,
    cash_bal: float,
    dt: str,
    now_ts: str,
) -> int:
    cash_str = str(q2(cash_bal))
    row = dst.execute(
        "SELECT cash_balance FROM shadow_arms WHERE track = ? AND arm_id = ?",
        (track, bid),
    ).fetchone()
    if row is None:
        dst.execute(
            """
            INSERT INTO shadow_arms (
                track, arm_id, arm_role, initial_cash, initial_equity, cash_balance,
                total_fees, total_dividend_tax, started_date, updated_at
            ) VALUES (?, ?, 'migrated_bot', ?, ?, ?, '0.00', '0.00', ?, ?)
            """,
            (track, bid, str(q2(init_cash)), str(q2(init_cash)), cash_str, dt, now_ts),
        )
        return 1
    if str(row["cash_balance"]) != cash_str:
        dst.execute(
            "UPDATE shadow_arms SET cash_balance = ?, updated_at = ? WHERE track = ? AND arm_id = ?",
            (cash_str, now_ts, track, bid),
        )
        return 1
    return 0


def _load_arm_lot_history(
    dst: sqlite3.Connection, track: str, bid: str
) -> Tuple[Dict[str, str], Dict[int, str]]:
    """Return ({symbol: earliest real buy_date}, {lot_id: symbol}) for an arm."""
    earliest: Dict[str, str] = {}
    lot_symbol: Dict[int, str] = {}
    for r in dst.execute(
        "SELECT lot_id, symbol, buy_date FROM shadow_positions WHERE track = ? AND arm_id = ?",
        (track, bid),
    ).fetchall():
        sym, buy_dt = str(r[1]), str(r[2] or "")
        lot_symbol[int(r[0])] = sym
        if buy_dt and (sym not in earliest or buy_dt < earliest[sym]):
            earliest[sym] = buy_dt
    return earliest, lot_symbol


def _repoint_position_receipts(
    dst: sqlite3.Connection, track: str, bid: str, lot_symbol: Mapping[int, str],
    new_lots_by_symbol: Mapping[str, Sequence[int]],
) -> None:
    """Keep migration_receipts pointing at the replaced lot ids (prevents 2x duplication).

    Reconcile deletes and re-inserts shadow_positions rows, which mints brand-new lot_ids. If
    the receipts keep the stale ids, the next ``migrate`` run sees no matching rows, deletes
    nothing, and inserts the whole position again - doubling every holding.
    """
    rows = dst.execute(
        "SELECT source_pk, target_pk FROM migration_receipts "
        "WHERE source_table = 'positions' AND source_pk LIKE ?",
        (f"{bid}:%",),
    ).fetchall()
    if not rows:
        return
    now_ts = _now_iso_bjt()
    for r in rows:
        src_pk = str(r[0])
        old_ids = [int(x) for x in str(r[1] or "").split(",") if x.strip().isdigit()]
        symbols = {lot_symbol[i] for i in old_ids if i in lot_symbol}
        # Fall back to the symbol encoded in the source primary key when the lot rows are gone.
        if not symbols:
            raw_sym = src_pk.split(":", 1)[1]
            canon_sym, _ = _normalize_or_flag_legacy(raw_sym)
            symbols = {canon_sym}
        new_ids: List[int] = []
        for sym in symbols:
            new_ids.extend(new_lots_by_symbol.get(sym, ()))
        if new_ids:
            dst.execute(
                "UPDATE migration_receipts SET target_pk = ?, migrated_at = ? "
                "WHERE source_table = 'positions' AND source_pk = ?",
                (",".join(str(i) for i in sorted(new_ids)), now_ts, src_pk),
            )
        else:
            dst.execute(
                "DELETE FROM migration_receipts WHERE source_table = 'positions' AND source_pk = ?",
                (src_pk,),
            )


def _reconcile_bot_positions(
    dst: sqlite3.Connection,
    track: str,
    bid: str,
    pos_rows: List[sqlite3.Row],
    prev_dt: str,
    dt: str,
) -> int:
    history_buy_dates, lot_symbol = _load_arm_lot_history(dst, track, bid)
    expected_lots: List[Tuple[str, int, str, str, str]] = []
    legacy_syms: set[str] = set()
    for pos in pos_rows:
        raw_sym = str(pos["symbol"])
        canon_sym, is_legacy = _normalize_or_flag_legacy(raw_sym)
        if is_legacy:
            legacy_syms.add(canon_sym)
        cost_str = str(q4(pos["avg_cost"] or 0.0))
        # Preserve the real entry date instead of stamping every lot with yesterday.
        real_first = history_buy_dates.get(canon_sym) or prev_dt
        first_dt = min(real_first, prev_dt)
        lots = _build_position_lots(
            int(pos["total_qty"]),
            int(pos["sellable_qty"]),
            first_dt,
            dt,
            dt,
        )
        for qty, buy_dt, unlock_dt in lots:
            expected_lots.append((canon_sym, int(qty), cost_str, buy_dt, unlock_dt))
    expected_lots.sort()

    for canon_sym in sorted(legacy_syms):
        # sell_only_legacy flags must survive reconciliation, not only the initial migration.
        dst.execute(
            """
            INSERT INTO migrated_position_flags (track, arm_id, symbol, sell_only_legacy, reason)
            VALUES (?, ?, ?, 1, 'NON_MAIN_BOARD_LEGACY')
            ON CONFLICT(track, arm_id, symbol) DO UPDATE SET
                sell_only_legacy = 1,
                reason = excluded.reason
            """,
            (track, bid, canon_sym),
        )

    existing_lots = [
        (str(r[0]), int(r[1]), str(r[2]), str(r[3]), str(r[4]))
        for r in dst.execute(
            """
            SELECT symbol, qty, cost_price, buy_date, unlock_after_date
            FROM shadow_positions
            WHERE track = ? AND arm_id = ?
            ORDER BY symbol ASC, qty ASC, cost_price ASC, buy_date ASC, unlock_after_date ASC
            """,
            (track, bid),
        ).fetchall()
    ]
    if existing_lots == expected_lots:
        return 0

    dst.execute("DELETE FROM shadow_positions WHERE track = ? AND arm_id = ?", (track, bid))
    new_lots_by_symbol: Dict[str, List[int]] = {}
    for canon_sym, qty, cost_str, buy_dt, unlock_dt in expected_lots:
        cur = dst.execute(
            """
            INSERT INTO shadow_positions (
                track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div
            ) VALUES (?, ?, ?, ?, ?, ?, ?, '0.00')
            """,
            (track, bid, canon_sym, qty, cost_str, buy_dt, unlock_dt),
        )
        new_lots_by_symbol.setdefault(canon_sym, []).append(int(cur.lastrowid))
    _repoint_position_receipts(dst, track, bid, lot_symbol, new_lots_by_symbol)
    return 1


def _order_signature(
    trade_date: str,
    symbol: str,
    side: str,
    order_type: str,
    qty: int,
    cond_low: Optional[float],
    cond_high: Optional[float],
    reason: str,
) -> Tuple[str, str, str, str, int, Optional[float], Optional[float], str]:
    return (
        trade_date,
        symbol,
        side,
        order_type,
        qty,
        round(cond_low, 4) if cond_low is not None else None,
        round(cond_high, 4) if cond_high is not None else None,
        reason,
    )


def _build_desired_orders(
    pending_src_rows: List[sqlite3.Row],
    dt: str,
    now_ts: str,
) -> List[Tuple[Tuple[str, str, str, str, int, Optional[float], Optional[float], str], str]]:
    desired: List[Tuple[Tuple[str, str, str, str, int, Optional[float], Optional[float], str], str]] = []
    for o in pending_src_rows:
        canon_sym, _ = _normalize_or_flag_legacy(_s_or(o["symbol"]))
        sig = _order_signature(
            dt,
            canon_sym,
            _s_or(o["side"]).upper(),
            _s_or(o["order_type"], "MARKET").upper(),
            int(o["qty"]),
            _opt_float(o["cond_low"]),
            _opt_float(o["cond_high"]),
            _s_or(o["reason"]),
        )
        desired.append((sig, _s_or(o["created_at"], now_ts)))
    return desired


def _partition_existing_orders(
    existing_rows: List[sqlite3.Row],
    desired: List[Tuple[Tuple[str, str, str, str, int, Optional[float], Optional[float], str], str]],
) -> Tuple[List[int], List[int]]:
    unmatched_desired = list(range(len(desired)))
    expired_ids: List[int] = []
    for r in existing_rows:
        oid = int(r["order_id"])
        if str(r["status"]).upper() != "PENDING":
            expired_ids.append(oid)
            continue
        sig = _order_signature(
            normalize_date_str(str(r["trade_date"])),
            str(r["symbol"]),
            str(r["side"]).upper(),
            str(r["order_type"]).upper(),
            int(r["qty"]),
            _opt_float(r["cond_low"]),
            _opt_float(r["cond_high"]),
            _s_or(r["reason"]),
        )
        matched_idx = next((idx for idx in unmatched_desired if desired[idx][0] == sig), None)
        if matched_idx is not None:
            unmatched_desired.remove(matched_idx)
        else:
            expired_ids.append(oid)
    return expired_ids, unmatched_desired


def _reconcile_bot_orders(
    dst: sqlite3.Connection,
    track: str,
    bid: str,
    pending_src_rows: List[sqlite3.Row],
    dt: str,
    now_ts: str,
) -> Tuple[int, int]:
    desired = _build_desired_orders(pending_src_rows, dt, now_ts)
    existing_rows = dst.execute(
        """
        SELECT order_id, trade_date, symbol, side, order_type, qty, cond_low, cond_high, status, reason
        FROM shadow_orders
        WHERE track = ? AND arm_id = ? AND status IN ('WAIT', 'PENDING')
        ORDER BY order_id ASC
        """,
        (track, bid),
    ).fetchall()
    expired_ids, unmatched_desired = _partition_existing_orders(existing_rows, desired)

    for oid in expired_ids:
        dst.execute(
            "UPDATE shadow_orders SET status = 'EXPIRED', reject_reason = 'legacy_reconcile_cleanup', settled_at = ? WHERE order_id = ?",
            (now_ts, oid),
        )
    for idx in unmatched_desired:
        sig, submitted_at = desired[idx]
        o_dt, canon_sym, side, order_type, qty, cond_low, cond_high, reason = sig
        dst.execute(
            """
            INSERT INTO shadow_orders (
                trade_date, track, arm_id, symbol, side, order_type, qty, expected_price,
                cond_low, cond_high, status, exec_price, filled_qty, amount, fee, dividend_tax,
                shortfall_bps, reject_reason, reason, submitted_at, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 'PENDING', NULL, 0, 0.0, 0.0, 0.0, NULL, '', ?, ?, NULL)
            """,
            (o_dt, track, bid, canon_sym, side, order_type, qty, cond_low, cond_high, reason, submitted_at),
        )
    return len(expired_ids), len(unmatched_desired)


def _load_legacy_reconcile_snapshot(
    src_path: Path, dt: str
) -> Tuple[List[sqlite3.Row], Dict[str, List[sqlite3.Row]], Dict[str, List[sqlite3.Row]]]:
    with _open_source_snapshot(src_path) as src:
        bots = src.execute("SELECT bot_id, track, initial_cash, cash_balance FROM bots ORDER BY bot_id ASC").fetchall()
        pos_by_bot: Dict[str, List[sqlite3.Row]] = {}
        for r in src.execute("SELECT bot_id, symbol, total_qty, sellable_qty, avg_cost FROM positions WHERE total_qty > 0 ORDER BY bot_id ASC, symbol ASC").fetchall():
            pos_by_bot.setdefault(str(r["bot_id"]), []).append(r)
        ord_by_bot: Dict[str, List[sqlite3.Row]] = {}
        for r in src.execute("SELECT order_id, trade_date, bot_id, symbol, side, order_type, qty, cond_low, cond_high, reason, created_at FROM orders WHERE status = 'PENDING' ORDER BY bot_id ASC, order_id ASC").fetchall():
            if normalize_date_str(str(r["trade_date"])) == dt:
                ord_by_bot.setdefault(str(r["bot_id"]), []).append(r)
    return bots, pos_by_bot, ord_by_bot


def _apply_reconcile_tx(
    dst: sqlite3.Connection,
    bots: List[sqlite3.Row],
    pos_by_bot: Mapping[str, List[sqlite3.Row]],
    ord_by_bot: Mapping[str, List[sqlite3.Row]],
    prev_dt: str,
    dt: str,
    now_ts: str,
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    counts = {"cash_updated": 0, "positions_replaced": 0, "orders_expired": 0, "orders_inserted": 0}
    per_bot: List[Dict[str, Any]] = []
    for b in bots:
        bid = str(b["bot_id"])
        init_cash = float(b["initial_cash"] if b["initial_cash"] is not None else 100000.0)
        cash_bal = float(b["cash_balance"] if b["cash_balance"] is not None else init_cash)
        track = _map_track(str(b["track"] or ""), init_cash, bid)
        c_upd = _reconcile_bot_cash(dst, track, bid, init_cash, cash_bal, dt, now_ts)
        p_rep = _reconcile_bot_positions(dst, track, bid, list(pos_by_bot.get(bid, [])), prev_dt, dt)
        o_exp, o_ins = _reconcile_bot_orders(dst, track, bid, list(ord_by_bot.get(bid, [])), dt, now_ts)
        counts["cash_updated"] += c_upd
        counts["positions_replaced"] += p_rep
        counts["orders_expired"] += o_exp
        counts["orders_inserted"] += o_ins
        per_bot.append({
            "track": track, "arm_id": bid, "cash_balance": str(q2(cash_bal)),
            "positions_count": len(pos_by_bot.get(bid, [])), "pending_orders_count": len(ord_by_bot.get(bid, [])),
            "cash_updated": bool(c_upd), "positions_replaced": bool(p_rep),
            "orders_expired": o_exp, "orders_inserted": o_ins,
        })
    return counts, per_bot


def reconcile_legacy_shadow(
    source_db: Path,
    target_shadow_db: Path,
    trade_date: Optional[str] = None,
) -> ReconcileLegacyReport:
    """Authoritatively reconcile shadow_arms, shadow_positions, and active orders from retired ashare_sim."""
    src_path = Path(source_db).resolve()
    tgt_path = Path(target_shadow_db).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source ashare_sim database not found: {src_path}")
    if not tgt_path.exists():
        raise FileNotFoundError(f"Target shadow database not found: {tgt_path}")

    dt = normalize_date_str(trade_date) if trade_date else datetime.now(BJT).strftime("%Y-%m-%d")
    prev_dt = _prev_day_iso(dt)
    now_ts = _now_iso_bjt()
    backup_path = _backup_sqlite_online(tgt_path)
    bots, pos_by_bot, ord_by_bot = _load_legacy_reconcile_snapshot(src_path, dt)

    dst = ShadowLedger(tgt_path)._connect(immediate=True)
    try:
        dst.execute("BEGIN IMMEDIATE;")
        try:
            counts, per_bot = _apply_reconcile_tx(dst, bots, pos_by_bot, ord_by_bot, prev_dt, dt, now_ts)
            dst.execute("COMMIT;")
        except Exception:
            if dst.in_transaction:
                dst.execute("ROLLBACK;")
            raise
    finally:
        dst.close()

    total_changes = sum(counts.values())
    return ReconcileLegacyReport(
        source_db=str(src_path),
        target_db=str(tgt_path),
        trade_date=dt,
        backup_path=str(backup_path),
        bots_reconciled=len(bots),
        cash_updated=counts["cash_updated"],
        positions_replaced=counts["positions_replaced"],
        orders_expired=counts["orders_expired"],
        orders_inserted=counts["orders_inserted"],
        idempotent_noop=(total_changes == 0),
        per_bot=per_bot,
    )
