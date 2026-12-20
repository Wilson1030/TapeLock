"""Unified daily trading + incremental 36-year lake scheduler (TapeLock + classic AI-bot windows)."""

from __future__ import annotations

from bisect import bisect_left  # CHANGED
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone  # CHANGED
from decimal import Decimal
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import duckdb
import numpy as np

from tapelock.action_card import ActionCard, ActionPreview, build_0845_preview, build_1440_action_card
from tapelock.dashboard import build_dashboard_html, compute_beijing_market_phase, load_dashboard_state
from tapelock.intel import IntelStore, build_daily_postmortem_summary, build_weekend_review_summary
from tapelock.judge import TrialLedger, _daily_log_growth_uplift, _simultaneous_block_bootstrap_lcb
from tapelock.lake import DEFAULT_LAKE_DIR, LakeManager
from tapelock.models import PortfolioState
from tapelock.publish import DEFAULT_BRANCH, DEFAULT_REMOTE_URL, DEFAULT_REPO_DIR, publish_to_github_pages
from tapelock.rules import (  # CHANGED
    CN_MARKET_HOLIDAYS,
    REGISTRATION_IPO_EFFECTIVE_DATE,
    normalize_date_str,
    normalize_main_board_symbol,
    q2,
)
_CN_MARKET_HOLIDAYS = CN_MARKET_HOLIDAYS  # back-compat alias
from tapelock.sandbox import TRACK_B_DEFAULT_CAPITAL
from tapelock.shadow import (
    DEFAULT_TRACK_A_CAPITAL,
    PROVENANCE_KIND_EOD_CLOSE,
    PROVENANCE_KIND_ORDER_1440,
    ShadowLedger,
    ShadowOrderSpec,
    archive_1440_snapshot,
    fetch_tencent_batch_quotes,
    is_eod_close_quote,
    load_1440_snapshot,
    load_1440_snapshot_provenance,
)

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)
# Paired dev-vs-baseline shadow sessions required before an EOD promotion screen is meaningful.
MIN_EOD_PAIRED_SESSIONS = 5

ALL_STEPS: Tuple[str, ...] = (
    "premarket_health_0810",
    "warmup_0800",
    "premarket_0845",
    "auction_0926",
    "open_0930",
    "open_refresh_0935",
    "midday_1131",
    "pre_afternoon_1255",
    "afternoon_1430",
    "action_1440",
    "postclose_1530",
    "eod_promotion_1830",
    "weekend_midday_1130",
    "weekend_review",
    "cctv_evening",
)

_TRADING_WINDOWS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("warmup_0800", "08:00:00", "11:30:00"),
    ("premarket_0845", "08:45:00", "11:30:00"),
    ("auction_0926", "09:25:30", "09:29:30"),
    ("open_0930", "09:30:05", "09:35:00"),
    ("open_refresh_0935", "09:35:00", "11:30:00"),
    ("midday_1131", "11:31:00", "12:55:00"),
    ("pre_afternoon_1255", "12:55:00", "14:25:00"),
    ("afternoon_1430", "14:25:00", "14:40:00"),
    ("action_1440", "14:40:00", "15:00:00"),
    ("postclose_1530", "15:30:00", "18:30:00"),
    ("eod_promotion_1830", "18:30:00", None),
)

_SCHEDULER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scheduler_runs (
    trade_date TEXT NOT NULL,
    step_name TEXT NOT NULL,
    status TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, step_name)
);
"""


def _now_bjt() -> datetime:
    return datetime.now(BJT)


def _atomic_write_text(path: Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=target.suffix or ".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8", newline="\n")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target




def _read_dim_calendar_row(con: duckdb.DuckDBPyConnection, src: str, dt: str) -> Optional[Any]:
    cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    date_col = next((c for c in ("calendar_date", "trade_date") if c in cols), None)
    if date_col is None or "is_trading_day" not in cols:
        return None
    row = con.execute(
        f"SELECT is_trading_day FROM {src} WHERE LEFT(CAST({date_col} AS VARCHAR), 10) = ? LIMIT 1",
        [dt],
    ).fetchone()
    return None if row is None else row[0]


def _query_dim_calendar_flag(dt: str, lake_dir: Optional[Path]) -> Optional[bool]:
    if lake_dir is None:
        return None
    cal_pq, duck_p = Path(lake_dir) / "dim_calendar.parquet", Path(lake_dir) / "ashare_lake.duckdb"
    if not (duck_p.exists() or cal_pq.exists()):
        return None
    con = duckdb.connect(str(duck_p), read_only=True) if duck_p.exists() else duckdb.connect(":memory:")
    try:
        src = "dim_calendar" if duck_p.exists() else f"read_parquet('{cal_pq.resolve().as_posix().replace(chr(39), chr(39)*2)}')"
        val = _read_dim_calendar_row(con, src, dt)
        if val is None:
            return None
        return bool(int(val) == 1) if isinstance(val, (int, float)) else bool(val)
    except Exception:
        return None
    finally:
        con.close()


def is_ashare_trading_day(dt_str: str, *, lake_dir: Optional[Path] = None) -> bool:
    """Return True iff dt_str is an open SSE/SZSE trading day (checks dim_calendar when present + statutory holidays)."""
    dt = normalize_date_str(dt_str)
    if datetime.strptime(dt, "%Y-%m-%d").weekday() >= 5:
        return False
    cal_flag = _query_dim_calendar_flag(dt, lake_dir)
    return cal_flag if cal_flag is not None else (dt not in _CN_MARKET_HOLIDAYS)


def _default_is_trading_day(dt_str: str) -> bool:
    return is_ashare_trading_day(dt_str)


def _read_premarket_dimensions(
    con: duckdb.DuckDBPyConnection, lake_dir: Path,
) -> Tuple[List[Tuple[str, Optional[date]]], List[Tuple[date, int]]]:  # CHANGED
    instruments_path = lake_dir / "dim_instrument.parquet"
    calendar_path = lake_dir / "dim_calendar.parquet"
    instruments = con.read_parquet(str(instruments_path)) if instruments_path.exists() else con.table("dim_instrument")
    calendar = con.read_parquet(str(calendar_path)) if calendar_path.exists() else con.table("dim_calendar")
    listing_dates = [f"TRY_CAST({col} AS DATE)" for col in ("ipo_date", "list_date") if col in instruments.columns]
    if not listing_dates:
        return [], []
    listing_sql = "COALESCE(" + ", ".join(listing_dates) + ")"
    calendar_col = "calendar_date" if "calendar_date" in calendar.columns else "trade_date"
    return (
        instruments.project(f"code, {listing_sql} AS listed_on").fetchall(),
        calendar.project(f"TRY_CAST({calendar_col} AS DATE) AS session_date, CAST(is_trading_day AS INTEGER)").fetchall(),
    )


def _exchange_sessions_through(
    flags: Mapping[date, int], trade_date: date, day_checker: Callable[[str], bool],
) -> List[date]:  # CHANGED
    sessions = sorted(day for day, is_open in flags.items() if is_open == 1 and day <= trade_date)
    # The post-close calendar refresh can leave today's session beyond the published range.
    day = max(flags) + timedelta(days=1)
    while day <= trade_date:
        if day_checker(day.isoformat()):
            sessions.append(day)
        day += timedelta(days=1)
    return sessions


def _count_held_listing_sessions(
    listings: Sequence[Tuple[str, Optional[date]]], held: Sequence[str],
    sessions: Sequence[date], calendar_start: date, trade_date: date,
) -> Dict[str, int]:  # CHANGED
    return {
        sym: len(sessions) - bisect_left(sessions, listed_on)
        for sym, listed_on in listings
        if sym in held and listed_on is not None and calendar_start <= listed_on <= trade_date
    }


@dataclass
class SchedulerConfig:
    """Configuration and injectable hooks for deterministic or live daily scheduling."""

    shadow_db: Path = Path(r"D:\Orca\tapelock\data\shadow.db")
    ledger_db: Path = Path(r"D:\Orca\tapelock\data\trial_ledger.db")
    lake_dir: Path = DEFAULT_LAKE_DIR
    snapshot_dir: Path = Path(r"D:\Orca\tapelock\data\snapshots_1440")
    output_dir: Path = Path(r"D:\Orca\tapelock\data\daily_cards")
    dashboard_output: Path = Path(r"D:\Orca\tapelock\data\dashboard.html")
    watchlist_symbols: Tuple[str, ...] = ("sh.600030", "sz.000001")
    dry_run: bool = False
    cctv_retry_interval_seconds: int = 1200
    wscn_poll_interval_seconds: int = 120
    intraday_refresh_interval_seconds: int = 120
    publish_enabled: bool = False
    publish_repo_dir: Path = DEFAULT_REPO_DIR
    publish_remote_url: str = DEFAULT_REMOTE_URL
    publish_branch: str = DEFAULT_BRANCH
    publish_min_interval_sec: float = 60.0
    publish_fn: Optional[Callable[..., Dict[str, Any]]] = None
    now_fn: Callable[[], datetime] = _now_bjt
    trading_day_checker: Callable[[str], bool] = _default_is_trading_day
    quote_fetcher: Optional[Callable[[Sequence[str]], Mapping[str, Any]]] = None
    cctv_fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None
    macro_fetcher: Optional[Callable[[str, float], Dict[str, Any]]] = None
    indices_fetcher: Optional[Callable[[str, float], str]] = None
    breadth_fetcher: Optional[Callable[[], Sequence[Mapping[str, Any]]]] = None
    cninfo_fetcher: Optional[Callable[[Sequence[str], str, str], Sequence[Mapping[str, Any]]]] = None
    events_provider: Optional[Callable[[str], Sequence[Mapping[str, Any]]]] = None
    plan_provider: Optional[Callable[[str], Optional[Mapping[str, Any]]]] = None
    orders_provider: Optional[Callable[[str], Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]]] = None
    lake_updater: Optional[Callable[[str], Any]] = None
    lake_confirmed_checker: Optional[Callable[[str], bool]] = None
    eod_candidates_provider: Optional[Callable[[str], Sequence[Mapping[str, Any]]]] = None
    sleep_fn: Callable[[float], None] = time.sleep
    postclose_lake_enabled: bool = True  # CHANGED
    # Wave 7B: free LHB / margin network feeds (opt-in so offline tests stay deterministic).
    intel_market_extras: bool = False


def default_plan_provider(lake_dir: Path, shadow_db: Path) -> Callable[[str], Optional[Mapping[str, Any]]]:
    """Return a 14:40 plan provider backed by tapelock.research with HOLD fallback on error."""

    def _provide(trade_date: str) -> Optional[Mapping[str, Any]]:
        try:
            from tapelock.research import make_default_plan_provider

            provider = make_default_plan_provider(lake_dir, shadow_db)
            return provider(trade_date)
        except Exception as exc:
            logger.warning("Default plan_provider failed for %s; falling back to HOLD: %s", trade_date, exc)
            return None

    return _provide


def default_orders_provider(
    lake_dir: Path, shadow_db: Path
) -> Callable[[str], Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]]:
    """Return a 15:30 orders provider backed by tapelock.research with empty-orders fallback on error."""

    def _provide(trade_date: str) -> Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]:
        try:
            from tapelock.research import make_default_orders_provider

            provider = make_default_orders_provider(lake_dir, shadow_db)
            return provider(trade_date)
        except Exception as exc:
            logger.warning("Default orders_provider failed for %s; falling back to empty orders: %s", trade_date, exc)
            return {}

    return _provide


class DailyScheduler:
    """Orchestrates full trading-day, evening CCTV/WallstreetCN, weekend review, and lake update loops."""

    def __init__(self, config: Optional[SchedulerConfig] = None) -> None:
        self.cfg = config or SchedulerConfig()
        self._last_cctv_attempt_ts: Dict[str, float] = {}
        self._last_wscn_poll_ts: float = 0.0
        self._last_intraday_refresh_ts: float = 0.0
        self._ensure_schema()

    def _now(self) -> datetime:
        dt = self.cfg.now_fn()
        return dt.astimezone(BJT) if dt.tzinfo is not None else dt.replace(tzinfo=BJT)

    def _ensure_schema(self) -> None:
        if self.cfg.dry_run and not self.cfg.shadow_db.exists():
            return
        ledger = ShadowLedger(self.cfg.shadow_db)
        with closing(ledger._connect()) as conn, conn:
            conn.executescript(_SCHEDULER_SCHEMA_SQL)

    def _get_step_status(self, trade_date: str, step_name: str) -> Optional[str]:
        row = self._get_step_record(trade_date, step_name)  # CHANGED
        return str(row["status"]) if row is not None else None  # CHANGED

    def _get_step_record(self, trade_date: str, step_name: str) -> Optional[sqlite3.Row]:  # CHANGED
        if not self.cfg.shadow_db.exists():
            return None
        ledger = ShadowLedger(self.cfg.shadow_db)
        with closing(ledger._connect()) as conn:
            tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scheduler_runs'").fetchone()
            if tbl is None:
                return None
            return conn.execute(  # CHANGED
                "SELECT status, details_json FROM scheduler_runs WHERE trade_date = ? AND step_name = ?",  # CHANGED
                (trade_date, step_name),
            ).fetchone()

    def _record_step_status(
        self, trade_date: str, step_name: str, status: str, details: Mapping[str, Any]
    ) -> None:
        if self.cfg.dry_run:
            return
        ledger = ShadowLedger(self.cfg.shadow_db)
        with closing(ledger._connect()) as conn, conn:
            conn.executescript(_SCHEDULER_SCHEMA_SQL)
            conn.execute(
                """
                INSERT INTO scheduler_runs (trade_date, step_name, status, details_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(trade_date, step_name) DO UPDATE SET
                    status = excluded.status,
                    details_json = excluded.details_json,
                    updated_at = excluded.updated_at
                """,
                (
                    trade_date,
                    step_name,
                    status,
                    json.dumps(dict(details), ensure_ascii=False, default=str),
                    self._now().isoformat(timespec="seconds"),
                ),
            )

    @staticmethod
    def _append_valid_symbol(syms: List[str], raw: str) -> None:
        try:
            canon = normalize_main_board_symbol(str(raw))
        except ValueError:
            return
        if canon not in syms:
            syms.append(canon)

    def _collect_tracked_symbols(self) -> List[str]:
        syms: List[str] = []
        for s in self.cfg.watchlist_symbols:
            self._append_valid_symbol(syms, str(s))
        if not self.cfg.shadow_db.exists():
            return syms
        ledger = ShadowLedger(self.cfg.shadow_db)
        with closing(ledger._connect()) as conn:
            rows = conn.execute("SELECT DISTINCT symbol FROM shadow_positions WHERE qty > 0").fetchall()
        for r in rows:
            self._append_valid_symbol(syms, str(r["symbol"]))
        return syms

    def _fetch_quotes(self, symbols: Sequence[str]) -> Dict[str, Any]:
        if not symbols:
            return {}
        if self.cfg.quote_fetcher is not None:
            return dict(self.cfg.quote_fetcher(symbols))
        return fetch_tencent_batch_quotes(symbols)

    def _fetch_eod_close_quotes(self, trade_date: str, symbols: Sequence[str]) -> Dict[str, Any]:
        """Fetch official closing-auction prints (>=14:57) for EOD settlement."""
        if not symbols:
            return {}
        try:
            quotes = self._fetch_quotes(symbols)
        except Exception as exc:  # pragma: no cover - network failures must fall back gracefully
            logger.warning("EOD close quote fetch failed for %s: %s", trade_date, exc)
            return {}
        return {
            sym: q for sym, q in quotes.items()
            if is_eod_close_quote(q, trade_date)
        }

    def _pending_order_symbols(self, trade_date: str) -> List[str]:
        if not self.cfg.shadow_db.exists():
            return []
        dt = normalize_date_str(trade_date)
        syms: List[str] = []
        try:
            ledger = ShadowLedger(self.cfg.shadow_db)
            with closing(ledger._connect()) as conn:
                rows = conn.execute(
                    "SELECT DISTINCT symbol FROM shadow_orders WHERE trade_date = ? AND status IN ('PENDING', 'WAIT')",
                    (dt,),
                ).fetchall()
        except sqlite3.Error:
            return []
        for r in rows:
            self._append_valid_symbol(syms, str(r["symbol"]))
        return syms

    def _order_spec_symbols(
        self, orders_by_arm: Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]
    ) -> List[str]:
        syms: List[str] = []
        for specs in (orders_by_arm or {}).values():
            for spec in specs or ():
                raw = spec.get("symbol") if isinstance(spec, Mapping) else getattr(spec, "symbol", None)
                if raw:
                    self._append_valid_symbol(syms, str(raw))
        return syms

    @staticmethod
    def _plan_target_symbols(plan: Optional[Mapping[str, Any]]) -> List[str]:
        """Canonical symbols named by a generated plan's target weights."""
        if not isinstance(plan, Mapping):
            return []
        raw = plan.get("target_weights")
        if not isinstance(raw, Mapping):
            raw = plan
        syms: List[str] = []
        for key, weight in raw.items():
            try:
                if isinstance(weight, (int, float)) and not isinstance(weight, bool) and float(weight) <= 0.0:
                    continue
            except (TypeError, ValueError):
                continue
            try:
                canon = normalize_main_board_symbol(str(key))
            except ValueError:
                continue
            if canon not in syms:
                syms.append(canon)
        return syms

    @staticmethod
    def _missing_symbols(quotes: Mapping[str, Any], symbols: Sequence[str]) -> List[str]:
        missing: List[str] = []
        for raw in symbols or ():
            sym = str(raw)
            if sym and sym not in quotes and sym not in missing:
                missing.append(sym)
        return missing

    def _merge_missing_quotes(self, quotes: Mapping[str, Any], symbols: Sequence[str]) -> Dict[str, Any]:
        """Fetch/merge quotes for symbols absent from `quotes` (new plan targets, fresh orders).

        Tracked symbols only cover the watchlist and existing holdings; a newly generated plan or
        orders_by_arm can name a target that was never held, which used to settle as
        MISSING_QUOTE. Missing symbols are fetched here and merged without overriding live quotes.
        """
        merged: Dict[str, Any] = dict(quotes or {})
        missing = self._missing_symbols(merged, symbols)
        if not missing:
            return merged
        try:
            extra = self._fetch_quotes(missing)
        except Exception as exc:  # pragma: no cover - network failure falls back to existing map
            logger.warning("Supplemental quote fetch failed for %s: %s", ",".join(missing), exc)
            return merged
        for sym, quote in (extra or {}).items():
            merged.setdefault(sym, quote)
        return merged

    @staticmethod
    def _load_one_track_portfolio(
        ledger: ShadowLedger, arms: set[Tuple[str, str]], track: str, default_cap: Decimal
    ) -> PortfolioState:
        if (track, "incumbent") in arms:
            return ledger.get_portfolio(track, "incumbent")
        first_arm = next((a for t, a in sorted(arms) if t == track), None)
        if first_arm is not None:
            return ledger.get_portfolio(track, first_arm)
        return PortfolioState(f"{track}:incumbent", default_cap, default_cap)

    def _load_track_portfolios(self) -> Tuple[PortfolioState, PortfolioState]:
        if not self.cfg.shadow_db.exists():
            return (
                PortfolioState("A:incumbent", DEFAULT_TRACK_A_CAPITAL, DEFAULT_TRACK_A_CAPITAL),
                PortfolioState("B:incumbent", TRACK_B_DEFAULT_CAPITAL, TRACK_B_DEFAULT_CAPITAL),
            )
        ledger = ShadowLedger(self.cfg.shadow_db)
        arms = {(a["track"], a["arm_id"]) for a in ledger.list_arms()}
        return (
            self._load_one_track_portfolio(ledger, arms, "A", DEFAULT_TRACK_A_CAPITAL),
            self._load_one_track_portfolio(ledger, arms, "B", TRACK_B_DEFAULT_CAPITAL),
        )

    @staticmethod
    def _cninfo_events_sql(cols: set[str]) -> str:
        defaults = {
            "event_type": ("VARCHAR", "''"),
            "direction": ("DOUBLE", "0.0"),
            "magnitude": ("DOUBLE", "0.0"),
            "ann_date": ("VARCHAR", "''"),
            "first_seen_ts": ("VARCHAR", "NULL"),
            "title": ("VARCHAR", "''"),
        }
        proj = {col: (f"CAST({col} AS {dtype})" if col in cols else fb) for col, (dtype, fb) in defaults.items()}
        return (
            f"SELECT code, {proj['event_type']}, {proj['direction']}, {proj['magnitude']}, "
            f"CAST(effective_trade_date AS VARCHAR), {proj['ann_date']}, {proj['first_seen_ts']}, {proj['title']} "
            "FROM fact_cninfo_events WHERE LEFT(CAST(effective_trade_date AS VARCHAR), 10) = ? ORDER BY code ASC LIMIT 100"
        )

    @staticmethod
    def _cninfo_row_to_dict(r: Tuple[Any, ...]) -> Dict[str, Any]:
        return {
            "code": str(r[0]),
            "event_type": str(r[1] or ""),
            "direction": float(r[2] or 0.0),
            "magnitude": float(r[3] or 0.0),
            "effective_trade_date": str(r[4] or ""),
            "ann_date": str(r[5] or ""),
            "first_seen_ts": r[6],
            "title": str(r[7] or ""),
        }

    def _load_overnight_events(self, trade_date: str) -> List[Dict[str, Any]]:
        if self.cfg.events_provider is not None:
            return [dict(e) for e in self.cfg.events_provider(trade_date)]
        duck_path = Path(self.cfg.lake_dir) / "ashare_lake.duckdb"
        if not duck_path.exists():
            return []
        con = duckdb.connect(str(duck_path), read_only=True)
        try:
            views = {str(r[0]) for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()}
            if "fact_cninfo_events" not in views:
                return []
            cols = {str(r[0]) for r in con.execute("DESCRIBE SELECT * FROM fact_cninfo_events").fetchall()}
            if not {"code", "effective_trade_date"} <= cols:
                return []
            rows = con.execute(self._cninfo_events_sql(cols), [trade_date]).fetchall()
            return [self._cninfo_row_to_dict(r) for r in rows]
        except Exception as exc:
            logger.warning("Failed reading overnight CNINFO events: %s", exc)
            return []
        finally:
            con.close()

    def _publish_dashboard(
        self, *, force: bool = False, verify_unchanged: bool = False, reconcile_sha: Optional[str] = None,
    ) -> Dict[str, Any]:  # CHANGED
        if not self.cfg.publish_enabled and self.cfg.publish_fn is None:
            return {"skipped": True, "reason": "disabled"}
        if self.cfg.publish_fn is not None:
            return dict(self.cfg.publish_fn(self.cfg.dashboard_output, force=force))
        return publish_to_github_pages(
            self.cfg.dashboard_output,
            repo_dir=self.cfg.publish_repo_dir,
            remote_url=self.cfg.publish_remote_url,
            branch=self.cfg.publish_branch,
            min_interval_sec=self.cfg.publish_min_interval_sec,
            force=force,
            dry_run=self.cfg.dry_run,
            verify_unchanged=verify_unchanged,  # CHANGED
            reconcile_sha=reconcile_sha,  # CHANGED
        )

    def _rebuild_dashboard(
        self, trade_date: str, *, force_publish: bool = False, cctv_count: int = 0,
    ) -> Dict[str, Any]:  # CHANGED
        p_path = self.cfg.output_dir / f"preview_0845_{trade_date}.json"
        c_path = self.cfg.output_dir / f"action_card_1440_{trade_date}.json"
        prev_obj = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None
        card_obj = json.loads(c_path.read_text(encoding="utf-8")) if c_path.exists() else None
        state = load_dashboard_state(
            shadow_db=self.cfg.shadow_db if self.cfg.shadow_db.exists() else None,
            ledger_db=self.cfg.ledger_db if self.cfg.ledger_db.exists() else None,
            lake_dir=self.cfg.lake_dir if self.cfg.lake_dir.exists() else None,
            preview_0845=prev_obj,
            action_card_1440=card_obj,
            trade_date=trade_date,
            market_phase=compute_beijing_market_phase(self._now()),
        )
        html_doc = build_dashboard_html(state)
        content = html_doc.encode("utf-8")  # CHANGED
        info = {"dashboard_output": str(self.cfg.dashboard_output), "bytes": len(content)}  # CHANGED
        if self.cfg.dry_run:  # CHANGED
            return {**info, "publish": {"dry_run": True}}
        _atomic_write_text(self.cfg.dashboard_output, html_doc)
        if cctv_count:  # CHANGED
            self._record_pending_cctv_dashboard(trade_date, cctv_count, content, info)
        info["publish"] = self._publish_dashboard(force=force_publish, verify_unchanged=cctv_count > 0)  # CHANGED
        return info  # CHANGED

    def _collect_intel(self, trade_date: str):
        use_cninfo = self.cfg.cninfo_fetcher is not None or self.cfg.cctv_fetcher is None
        store = IntelStore(self.cfg.shadow_db)
        res = store.collect_all(
            trade_date,
            shadow_db=self.cfg.shadow_db if use_cninfo else None,
            lake_dir=self.cfg.lake_dir if use_cninfo else None,
            cctv_fetcher=self.cfg.cctv_fetcher,
            macro_fetcher=self.cfg.macro_fetcher,
            indices_fetcher=self.cfg.indices_fetcher,
            breadth_fetcher=self.cfg.breadth_fetcher,
            cninfo_fetcher=self.cfg.cninfo_fetcher,
            extras=bool(self.cfg.intel_market_extras and not self.cfg.dry_run),
        )
        self._collect_market_structure(store, trade_date)
        return res

    def _collect_market_structure(self, store: "IntelStore", trade_date: str) -> Optional[Dict[str, Any]]:
        """Compute + persist the 4-dim regime compass and sector strength from lake bars."""
        if self.cfg.dry_run or not Path(self.cfg.lake_dir).exists():
            return None
        try:
            return store.collect_market_structure(trade_date, self.cfg.lake_dir)
        except Exception as exc:
            logger.warning("Market structure collection failed for %s: %s", trade_date, exc)
            return None

    @staticmethod
    def _extract_valid_quote(sym: str, quote: Any, default_dt: str) -> Optional[Tuple[str, str, str]]:
        getter = quote.get if isinstance(quote, Mapping) else (lambda k, d=None: getattr(quote, k, d))
        if bool(getter("is_suspended", False)):
            return None
        raw_px = getter("price")
        if raw_px is None and isinstance(quote, Mapping):
            raw_px = quote.get("close_price")
        if raw_px is None:
            return None
        try:
            px = q2(raw_px)
        except (ValueError, TypeError, ArithmeticError):
            return None
        if px <= 0:
            return None
        q_dt = str(getter("trade_date") or default_dt)[:10] or default_dt
        return (str(sym), str(px), q_dt)

    def _persist_intraday_quotes(self, trade_date: str, quotes: Mapping[str, Any]) -> int:
        if not quotes or not self.cfg.shadow_db.exists():
            return 0
        updates = [
            item
            for sym, quote in quotes.items()
            if (item := self._extract_valid_quote(str(sym), quote, trade_date)) is not None
        ]
        if not updates:
            return 0
        ledger = ShadowLedger(self.cfg.shadow_db)
        with closing(ledger._connect(immediate=True)) as conn:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO shadow_last_closes (symbol, close_price, trade_date)
                    VALUES (?, ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        close_price = CASE WHEN excluded.trade_date >= shadow_last_closes.trade_date THEN excluded.close_price ELSE shadow_last_closes.close_price END,
                        trade_date = CASE WHEN excluded.trade_date >= shadow_last_closes.trade_date THEN excluded.trade_date ELSE shadow_last_closes.trade_date END
                    """,
                    updates,
                )
        return len(updates)

    def _run_intel_refresh_window(self, step_name: str, trade_date: str, *, fetch_quotes: bool = True) -> Dict[str, Any]:
        if self.cfg.dry_run:
            return {"step": step_name, "trade_date": trade_date, "dry_run": True}
        quotes = self._fetch_quotes(self._collect_tracked_symbols()) if fetch_quotes else {}
        if quotes:
            self._persist_intraday_quotes(trade_date, quotes)
        quotes_cnt = len(quotes)
        intel_res = self._collect_intel(trade_date)
        dash = self._rebuild_dashboard(trade_date)
        out = {
            "step": step_name,
            "trade_date": trade_date,
            "quotes_count": quotes_cnt,
            "news_briefing_count": intel_res.news_briefing_count,
            "macro_flashes_count": intel_res.macro_flashes_count,
            "indices_count": intel_res.indices_count,
            "dashboard": dash,
            "dry_run": False,
        }
        self._record_step_status(trade_date, step_name, "DONE", out)
        return out

    def _summarize_lake_history(
        self, rows: Sequence[Tuple[Any, ...]]
    ) -> Tuple[Dict[str, float], Dict[str, bool], Dict[str, float]]:  # CHANGED
        hist: Dict[str, List[Tuple[Optional[float], bool, Optional[float]]]] = {}
        for r in rows:
            hist.setdefault(str(r[0]), []).append((r[1], bool(int(r[2] or 0)), r[3]))
        ref_closes, st_map, vol_map = {}, {}, {}  # CHANGED
        for sym, seq in hist.items():
            if seq[0][0] is not None and float(seq[0][0]) > 0:
                ref_closes[sym] = float(seq[0][0])
            st_map[sym] = seq[0][1]  # CHANGED
            rets = [abs(float(item[2])) / 100.0 for item in seq[:20] if item[2] is not None]
            if rets:
                vol_map[sym] = round(sum(rets) / len(rets), 6)
        return ref_closes, st_map, vol_map  # CHANGED

    def _query_lake_premarket_rows(self, held: Sequence[str], trade_date: str) -> List[Tuple[Any, ...]]:
        duck_path = Path(self.cfg.lake_dir) / "ashare_lake.duckdb"
        bfq_dir = Path(self.cfg.lake_dir) / "fact_daily_bfq"
        if not held or (not duck_path.exists() and not (bfq_dir.exists() and list(bfq_dir.glob("year=*/*.parquet")))):
            return []
        con = duckdb.connect(str(duck_path), read_only=True) if duck_path.exists() else duckdb.connect(":memory:")
        try:
            src = "fact_daily_bfq" if duck_path.exists() else f"read_parquet('{bfq_dir.resolve().as_posix().replace(chr(39), chr(39)*2)}/year=*/*.parquet', hive_partitioning=true)"
            ph = ",".join("?" for _ in held)
            return con.execute(
                f"SELECT code, close, is_st_clean, pct_chg FROM {src} WHERE code IN ({ph}) AND CAST(trade_date AS VARCHAR) < ? ORDER BY trade_date DESC",
                [*held, trade_date],
            ).fetchall()
        except Exception as exc:
            logger.warning("08:45 regime state lake lookup failed (non-fatal): %s", exc)
            return []
        finally:
            con.close()

    def _held_listing_ages(self, trade_date: str, held: Sequence[str]) -> Dict[str, int]:  # CHANGED
        if not held:
            return {}
        lake_dir = Path(self.cfg.lake_dir)
        duck_path = lake_dir / "ashare_lake.duckdb"
        try:
            with duckdb.connect(str(duck_path), read_only=True) if duck_path.exists() else duckdb.connect(":memory:") as con:
                listing_rows, calendar_rows = _read_premarket_dimensions(con, lake_dir)
        except duckdb.CatalogException:
            return {}
        flags = {day: flag for day, flag in calendar_rows if day is not None}
        if not flags:
            return {}
        through = date.fromisoformat(trade_date)
        sessions = _exchange_sessions_through(flags, through, self.cfg.trading_day_checker)
        return _count_held_listing_sessions(listing_rows, held, sessions, min(flags), through)

    def _build_0845_regime_state(self, trade_date: str, pf_a: PortfolioState) -> Dict[str, Any]:
        """Populate authoritative ref_closes, ST/IPO listing-age flags, and lagged regime metrics for 08:45 preview."""
        held = list(pf_a.positions)  # CHANGED
        rows = self._query_lake_premarket_rows(held, trade_date)
        ref_closes, st_map, vol_map = self._summarize_lake_history(rows)  # CHANGED
        tdi_map = self._held_listing_ages(trade_date, held)
        ipo_days = 5 if trade_date >= REGISTRATION_IPO_EFFECTIVE_DATE else 1
        for sym, pos in pf_a.positions.items():
            if sym not in ref_closes and pos.avg_cost > Decimal("0"):
                ref_closes[sym] = float(pos.avg_cost)
        return {
            "regime_label": "正常状态",
            "ref_closes": ref_closes,
            "trading_day_index_by_symbol": tdi_map,
            "event_type_by_symbol": {sym: "IPO" for sym, day in tdi_map.items() if 1 <= day <= ipo_days},  # CHANGED
            "is_st_by_symbol": st_map,
            "volatility_by_symbol": vol_map,
        }

    def run_premarket_health_0810(self, trade_date: str) -> Dict[str, Any]:
        """08:10 pre-market self-test probe: verify DBs, lake, paths, and scheduler dirs before open."""
        checks: Dict[str, Any] = {}
        ok = True
        try:
            shadow = ShadowLedger(self.cfg.shadow_db)
            with closing(shadow._connect()) as conn:
                conn.execute("SELECT 1").fetchone()
            checks["shadow_db"] = True
        except Exception as exc:
            checks["shadow_db"] = f"ERROR:{exc}"
            ok = False
        try:
            ledger = TrialLedger(self.cfg.ledger_db)
            with closing(sqlite3.connect(str(ledger.db_path), timeout=5.0)) as conn:
                conn.execute("SELECT 1").fetchone()
            checks["ledger_db"] = True
        except Exception as exc:
            checks["ledger_db"] = f"ERROR:{exc}"
            ok = False
        checks["lake_dir"] = self._has_lake_data(self.cfg.lake_dir)
        for key, path in (("output_dir", self.cfg.output_dir), ("snapshot_dir", self.cfg.snapshot_dir)):
            try:
                Path(path).mkdir(parents=True, exist_ok=True)
                probe = Path(path) / ".health_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink(missing_ok=True)
                checks[key] = True
            except Exception as exc:
                checks[key] = f"ERROR:{exc}"
                ok = False
        out = {
            "step": "premarket_health_0810",
            "trade_date": trade_date,
            "healthy": bool(ok),
            "checks": checks,
            "dry_run": self.cfg.dry_run,
        }
        if not self.cfg.dry_run:
            self._record_step_status(trade_date, "premarket_health_0810", "DONE" if ok else "FAILED", out)
        return out

    def run_premarket_0845(self, trade_date: str) -> Dict[str, Any]:
        """08:45 pre-market preview: refresh CNINFO/CCTV/WSCN intelligence, write preview, rebuild/publish."""
        corp_action_arms = 0  # CHANGED: idempotent ex-date corporate actions belong to premarket
        if not self.cfg.dry_run and self.cfg.shadow_db.exists():
            try:
                corp_action_arms = ShadowLedger(self.cfg.shadow_db).apply_corp_actions_for_date(trade_date)
            except Exception as exc:  # pragma: no cover - corporate action feed must never block premarket
                logger.warning("premarket corp actions failed for %s: %s", trade_date, exc)
        events = self._load_overnight_events(trade_date)
        intel_counts: Dict[str, Any] = {}
        dash: Dict[str, Any] = {"dry_run": True}
        if not self.cfg.dry_run:
            intel_res = self._collect_intel(trade_date)
            intel_counts = {"news_briefing_count": intel_res.news_briefing_count, "macro_flashes_count": intel_res.macro_flashes_count}
        pf_a, _ = self._load_track_portfolios()
        regime_state = self._build_0845_regime_state(trade_date, pf_a)
        preview: ActionPreview = build_0845_preview(
            trade_date, events, pf_a, regime_state, ref_closes=regime_state.get("ref_closes"),
        )
        preview_path = self.cfg.output_dir / f"preview_0845_{trade_date}.json"
        if not self.cfg.dry_run:
            _atomic_write_text(preview_path, preview.to_json())
            dash = self._rebuild_dashboard(trade_date)
        out = {
            "step": "premarket_0845",
            "trade_date": trade_date,
            "overnight_events": len(preview.overnight_events),
            "sell_only_holdings": len(preview.sell_only_holdings),
            "preview_path": str(preview_path),
            "dashboard": dash,
            "corp_action_arms_applied": corp_action_arms,  # CHANGED
            "dry_run": self.cfg.dry_run,
            **intel_counts,
        }
        self._record_step_status(trade_date, "premarket_0845", "DONE", out)
        return out

    def run_auction_0926(self, trade_date: str) -> Dict[str, Any]:
        """09:26 opening auction snapshot: capture auction prices/gaps/volume into intel tables."""
        dt = normalize_date_str(trade_date)
        quotes = self._fetch_quotes(self._collect_tracked_symbols())
        captured_ts = self._now().isoformat(timespec="seconds")
        out: Dict[str, Any] = {"step": "auction_0926", "trade_date": dt, "quotes_count": len(quotes),
                               "captured_at": captured_ts, "stats": {}, "dry_run": self.cfg.dry_run}
        if not self.cfg.dry_run and quotes:
            try:
                res = IntelStore(self.cfg.shadow_db).record_auction_snapshot(dt, quotes, captured_at=captured_ts)
                stats = res.get("stats")
                out["stats"] = dict(stats) if isinstance(stats, dict) else {}
            except Exception as exc:
                logger.warning("Auction 0926 snapshot persist failed for %s: %s", dt, exc)
        self._record_step_status(dt, "auction_0926", "DONE", out)
        return out

    def run_action_1440(self, trade_date: str) -> Dict[str, Any]:
        """14:40 action card: fetch live Tencent qt.gtimg.cn snapshot, build Track A + B card, rebuild/publish."""
        quotes = self._fetch_quotes(self._collect_tracked_symbols())
        pf_a, pf_b = self._load_track_portfolios()
        plan_fn = self.cfg.plan_provider or default_plan_provider(self.cfg.lake_dir, self.cfg.shadow_db)
        plan = plan_fn(trade_date)
        # Newly generated plans can target symbols that are not held yet and therefore were not in
        # the tracked-symbol fetch above; fetch them before archiving and building the card.
        quotes = self._merge_missing_quotes(quotes, self._plan_target_symbols(plan))
        captured_ts = self._now().isoformat(timespec="seconds")
        snap_path: Optional[Path] = None
        if not self.cfg.dry_run and quotes:
            snap_path = archive_1440_snapshot(quotes, trade_date, self.cfg.snapshot_dir, captured_at_bjt=captured_ts)
        card: ActionCard = build_1440_action_card(
            trade_date, quotes, pf_a, pf_b, plan, ledger_db=self.cfg.ledger_db, shadow_db=self.cfg.shadow_db,
        )
        card_path = self.cfg.output_dir / f"action_card_1440_{trade_date}.json"
        dash: Dict[str, Any] = {"dry_run": True}
        if not self.cfg.dry_run:
            _atomic_write_text(card_path, card.to_json())
            dash = self._rebuild_dashboard(trade_date)
        out = {
            "step": "action_1440",
            "trade_date": trade_date,
            "quotes_count": len(quotes),
            "snapshot_path": str(snap_path) if snap_path else None,
            "card_path": str(card_path),
            "sell_count": len(card.sell_steps),
            "buy_count": len(card.buy_steps),
            "track_b_idle": bool(card.track_b_check.get("idle", True)),
            "dashboard": dash,
            "dry_run": self.cfg.dry_run,
        }
        self._record_step_status(trade_date, "action_1440", "DONE", out)
        return out

    @staticmethod
    def _active_guardrail_candidate_id(ledger: ShadowLedger, track: str, ledger_db: Optional[Path] = None) -> str:
        """Resolve the real incumbent candidate id for breach receipts (fallback: incumbent)."""
        if ledger_db is None:
            return "incumbent"
        try:
            state = TrialLedger(ledger_db).get_incumbent_state(track)
            cand = str((state or {}).get("candidate_id") or "").strip()
            if cand:
                return cand
        except Exception:
            pass
        return "incumbent"

    @staticmethod
    def _guardrail_look_count(ledger: ShadowLedger, track: str) -> int:
        """Number of settled sessions observed so far (the e-process look count ``d``)."""
        try:
            with closing(ledger._connect()) as conn:
                row = conn.execute(
                    "SELECT COUNT(DISTINCT trade_date) FROM shadow_daily_nav WHERE track = ? AND arm_id = 'incumbent'",
                    (track,),
                ).fetchone()
            return max(1, int(row[0] or 1)) if row is not None else 1
        except Exception:
            return 1

    def _run_lake_daily(self, trade_date: str) -> Dict[str, Any]:
        if self.cfg.lake_updater is not None:
            res = self.cfg.lake_updater(trade_date)
            return res.__dict__ if hasattr(res, "__dict__") else {"result": res}
        dim_inst = Path(self.cfg.lake_dir) / "dim_instrument.parquet"
        if not dim_inst.exists():
            return {"status": "skipped_lake_not_initialized"}
        stats = LakeManager(lake_dir=self.cfg.lake_dir).update_daily(end_date=trade_date)
        return stats.__dict__

    def _resolve_settlement_quotes(
        self, trade_date: str, symbols: Sequence[str],
    ) -> Tuple[Mapping[str, Any], str, str, Optional[Path]]:
        """Pick official EOD closes for settlement, falling back to the 14:40 provenance snapshot."""
        eod_quotes = self._fetch_eod_close_quotes(trade_date, symbols)
        if eod_quotes:
            return eod_quotes, PROVENANCE_KIND_EOD_CLOSE, self._now().isoformat(timespec="seconds"), self.cfg.snapshot_dir
        snap_file = self.cfg.snapshot_dir / f"{trade_date}.json"
        has_snap = snap_file.exists()
        quotes = load_1440_snapshot(trade_date, self.cfg.snapshot_dir) if has_snap else self._fetch_quotes(symbols)
        captured = (load_1440_snapshot_provenance(trade_date, self.cfg.snapshot_dir) if has_snap else None)
        captured_ts = captured or self._now().isoformat(timespec="seconds")
        return quotes, PROVENANCE_KIND_ORDER_1440, captured_ts, (self.cfg.snapshot_dir if quotes else None)

    def run_postclose_1530(self, trade_date: str) -> Dict[str, Any]:
        """15:30 post-close: settle ShadowLedger on official EOD closes, update lake, postmortem, publish."""
        if self.cfg.dry_run:
            return {"step": "postclose_1530", "trade_date": trade_date, "dry_run": True, "lake_status": "skipped_dry_run"}
        ledger = ShadowLedger(self.cfg.shadow_db, lake_dir=self.cfg.lake_dir)
        ledger.ensure_core_arms(started_date=trade_date)
        orders_fn = self.cfg.orders_provider or default_orders_provider(self.cfg.lake_dir, self.cfg.shadow_db)
        orders_by_arm = orders_fn(trade_date)
        symbols = list(dict.fromkeys([
            *self._collect_tracked_symbols(),
            *self._pending_order_symbols(trade_date),
            *self._order_spec_symbols(orders_by_arm),
        ]))
        quotes, provenance_kind, captured_ts, snap_dir = self._resolve_settlement_quotes(trade_date, symbols)
        # Settle with a complete quote map: any orders_by_arm / pending-order symbol missing from
        # the EOD or 14:40 snapshot set is fetched and merged before matching.
        quotes = self._merge_missing_quotes(quotes, symbols)
        settle_summary = ledger.run_shadow_session(
            trade_date, quotes, orders_by_arm,
            snapshot_dir=snap_dir,
            captured_at_bjt=captured_ts,
            provenance_kind=provenance_kind,
        )
        lake_info = self._run_lake_daily(trade_date) if self.cfg.postclose_lake_enabled else {"status": "deferred"}  # CHANGED
        guardrails = {
            tr: ledger.evaluate_incumbent_guardrail(
                tr, ledger_db=self.cfg.ledger_db,
                # Pass the real active candidate and sequential-look count instead of the
                # placeholder defaults, so breach receipts reference the actual candidate.
                candidate_id=self._active_guardrail_candidate_id(ledger, tr, self.cfg.ledger_db),
                d=self._guardrail_look_count(ledger, tr),
            )
            for tr in ("A", "B")
        }
        postmortem = build_daily_postmortem_summary(self.cfg.shadow_db, trade_date, persist=True)
        dash_info = self._rebuild_dashboard(trade_date, force_publish=True)
        out = {
            "step": "postclose_1530",
            "trade_date": trade_date,
            "fills_count": settle_summary.fills_count,
            "rejects_count": settle_summary.rejects_count,
            "arms_settled": len(settle_summary.nav_by_track_arm),
            "settlement_provenance": provenance_kind,
            "lake": lake_info,
            "guardrails": guardrails,
            "postmortem": {"review_key": postmortem["review_key"], "summary": postmortem["summary"]},
            "dashboard": dash_info,
            "dry_run": False,
        }
        self._record_step_status(trade_date, "postclose_1530", "DONE", out)
        return out

    @staticmethod
    def _checkpoint_last_date(ck_path: Path) -> Optional[str]:
        if not ck_path.exists():
            return None
        try:
            with closing(sqlite3.connect(str(ck_path), timeout=5.0)) as conn:
                row = conn.execute("SELECT value FROM lake_meta WHERE key = 'last_daily_date' LIMIT 1").fetchone()
                return str(row[0]) if row is not None and row[0] is not None else None
        except sqlite3.Error:
            return None

    @staticmethod
    def _duckdb_last_date(duck_path: Path) -> Optional[str]:
        if not duck_path.exists():
            return None
        try:
            with duckdb.connect(str(duck_path), read_only=True) as con:
                row = con.execute("SELECT MAX(CAST(trade_date AS VARCHAR)) FROM fact_daily_bfq").fetchone()
                return str(row[0]) if row is not None and row[0] is not None else None
        except Exception:
            return None

    def _is_lake_same_date_confirmed(self, trade_date: str) -> bool:
        if self.cfg.lake_confirmed_checker is not None:
            return bool(self.cfg.lake_confirmed_checker(trade_date))
        lake = Path(self.cfg.lake_dir)
        ck_dt = self._checkpoint_last_date(lake / "ingest_checkpoint.sqlite")
        if ck_dt is not None and ck_dt >= trade_date:
            return True
        duck_dt = self._duckdb_last_date(lake / "ashare_lake.duckdb")
        return bool(duck_dt is not None and duck_dt >= trade_date)

    @staticmethod
    def _canonical_playbook_hash(cand: Mapping[str, Any]) -> str:
        if cand.get("playbook_hash"):
            return str(cand["playbook_hash"]).strip()
        payload = {
            "bot_id": str(cand.get("bot_id") or cand.get("arm_id") or ""),
            "track": str(cand.get("track") or "A").strip().upper(),
            "playbook_version": cand.get("version"),
            "source_code": str(cand.get("source_code") or cand.get("content_md") or "").strip(),
            "params": dict(cand.get("params") or {}),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def _paired_series(cls, cand: Mapping[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        strat_r, base_r = cand.get("dev_returns"), cand.get("baseline_returns")
        if strat_r is None or base_r is None:
            return None, None, "INSUFFICIENT_PAIRED_SESSIONS:0"
        s_arr = np.asarray(list(strat_r), dtype=np.float64)
        b_arr = np.asarray(list(base_r), dtype=np.float64)
        if len(s_arr) == 0 or len(b_arr) == 0 or len(s_arr) != len(b_arr):
            return None, None, f"INSUFFICIENT_PAIRED_SESSIONS:{min(len(s_arr), len(b_arr))}"
        if len(s_arr) < MIN_EOD_PAIRED_SESSIONS:
            return None, None, f"INSUFFICIENT_PAIRED_SESSIONS:{len(s_arr)}"
        return s_arr, b_arr, ""

    @classmethod
    def _screen_paired_uplift_lcb(cls, cand: Mapping[str, Any], seed: int = 42) -> Tuple[bool, Optional[float], str]:
        """Return (ok, lcb, reason); missing paired baseline data is never a real 0.000000 LCB."""
        if cand.get("dev_uplift_lcb") is not None:
            val = float(cand["dev_uplift_lcb"])
            return (True, val, "OK") if val > 0.0 else (False, val, f"DEV_PAIRED_LCB_NOT_POSITIVE:{val:.6f}")
        s_arr, b_arr, missing_reason = cls._paired_series(cand)
        if missing_reason:
            return False, None, missing_reason
        uplift = _daily_log_growth_uplift(s_arr, b_arr) - float(cand.get("switching_cost_daily", 0.0))
        lcb_val = float(_simultaneous_block_bootstrap_lcb(uplift[:, None], alpha=0.05, seed=seed)[0][0])
        if lcb_val > 0.0:
            return True, lcb_val, "OK"
        return False, lcb_val, f"DEV_PAIRED_LCB_NOT_POSITIVE:{lcb_val:.6f}"

    def request_l3_trial(
        self,
        *,
        bot_id: str,
        track: str,
        playbook_hash: str,
        trade_date: Optional[str] = None,
        dev_uplift_lcb: Optional[float] = None,
        dev_returns: Optional[Sequence[float]] = None,
        baseline_returns: Optional[Sequence[float]] = None,
        switching_cost_daily: float = 0.0,
    ) -> Dict[str, Any]:
        """Unified L3 trial reservation path for both automated 18:30 checks and manual requests."""
        dt = normalize_date_str(trade_date) if trade_date else self._now().strftime("%Y-%m-%d")
        tr = str(track or "A").strip().upper()
        ledger = TrialLedger(self.cfg.ledger_db)
        has_active_inc = ledger.has_any_active_incumbent()
        lcb_ok, lcb_val, reason = self._screen_paired_uplift_lcb(
            {
                "dev_uplift_lcb": dev_uplift_lcb,
                "dev_returns": dev_returns,
                "baseline_returns": baseline_returns,
                "switching_cost_daily": switching_cost_daily,
            }
        )
        if not lcb_ok:
            return {
                "reserved": False, "queued": False, "reason": reason,
                "dev_uplift_lcb": lcb_val, "track": tr, "bot_id": bot_id,
            }
        res = ledger.reserve_weekly_trial(
            bot_id, tr, playbook_hash, has_active_incumbent=has_active_inc, trade_date=dt,
        )
        res["dev_uplift_lcb"] = lcb_val
        return res

    @staticmethod
    def _read_playbooks_map(conn: sqlite3.Connection, tbls: set[str]) -> Dict[Tuple[str, str], Tuple[int, str]]:
        if "migrated_bots" not in tbls:
            return {}
        return {
            (str(r["track"]), str(r["arm_id"])): (int(r["latest_playbook_version"] or 0), str(r["latest_playbook_md"] or ""))
            for r in conn.execute("SELECT track, arm_id, latest_playbook_version, latest_playbook_md FROM migrated_bots").fetchall()
        }

    @classmethod
    def _build_arm_eod_candidate(
        cls, conn: sqlite3.Connection, tr: str, aid: str, dt: str, pb_map: Mapping[Tuple[str, str], Tuple[int, str]],
    ) -> Optional[Dict[str, Any]]:
        paired = conn.execute(
            "SELECT c.daily_return AS r_cand, p.daily_return AS r_base FROM shadow_daily_nav c "
            "JOIN shadow_daily_nav p ON p.trade_date = c.trade_date AND p.track = c.track AND p.arm_id = 'passive_null' "
            "WHERE c.track = ? AND c.arm_id = ? AND c.trade_date <= ? "
            "AND c.settle_quality = 'CLEAN' AND p.settle_quality = 'CLEAN' "
            "ORDER BY c.trade_date ASC",
            (tr, aid, dt),
        ).fetchall()
        ver, md = pb_map.get((tr, aid), (1, f"{tr}:{aid}:default"))
        if not paired and (ver <= 0 or not md.strip()):
            return None
        return {
            "bot_id": aid, "track": tr, "version": ver, "content_md": md,
            "dev_returns": [float(r["r_cand"]) for r in paired],
            "baseline_returns": [float(r["r_base"]) for r in paired],
        }

    @classmethod
    def load_default_eod_candidates(cls, shadow_db: Path, dt: str) -> List[Dict[str, Any]]:
        """Build default EOD candidate specs + paired shadow returns from shadow.db."""
        if not Path(shadow_db).exists():
            return []
        try:
            with closing(sqlite3.connect(f"file:{Path(shadow_db)}?mode=ro", uri=True, timeout=5.0)) as conn:
                conn.row_factory = sqlite3.Row
                tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "shadow_arms" not in tbls or "shadow_daily_nav" not in tbls:
                    return []
                pb_map = cls._read_playbooks_map(conn, tbls)
                arms = conn.execute("SELECT track, arm_id FROM shadow_arms WHERE arm_id NOT IN ('cash', 'passive_null') ORDER BY track, arm_id").fetchall()
                items = [cls._build_arm_eod_candidate(conn, str(a["track"]), str(a["arm_id"]), dt, pb_map) for a in arms]
                return [x for x in items if x is not None]
        except sqlite3.Error:
            return []

    def _resolve_eod_candidates(
        self, dt: str, candidates: Optional[Sequence[Mapping[str, Any]]]
    ) -> List[Mapping[str, Any]]:
        if candidates is not None:
            return list(candidates)
        if self.cfg.eod_candidates_provider is not None:
            return list(self.cfg.eod_candidates_provider(dt))
        return self.load_default_eod_candidates(self.cfg.shadow_db, dt)

    def _screen_and_reserve_candidate(self, dt: str, cand: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        bot_id = str(cand.get("bot_id") or cand.get("arm_id") or "").strip()
        if not bot_id:
            return None
        return self.request_l3_trial(
            bot_id=bot_id,
            track=str(cand.get("track") or "A").strip().upper(),
            playbook_hash=self._canonical_playbook_hash(cand),
            trade_date=dt,
            dev_uplift_lcb=cand.get("dev_uplift_lcb"),
            dev_returns=cand.get("dev_returns"),
            baseline_returns=cand.get("baseline_returns"),
            switching_cost_daily=float(cand.get("switching_cost_daily", 0.0)),
        )

    def _eod_track_budget(self, dt: str) -> Dict[str, Any]:
        ledger = TrialLedger(self.cfg.ledger_db)
        has_active = ledger.has_any_active_incumbent()
        return {tr: ledger.get_weekly_budget_status(has_active_incumbent=has_active, trade_date=dt) for tr in ("A", "B")}

    def _eod_precheck_skip(self, dt: str, candidates: Optional[Sequence[Mapping[str, Any]]]) -> Optional[Dict[str, Any]]:
        if self.cfg.dry_run:
            return {"step": "eod_promotion_1830", "trade_date": dt, "dry_run": True}
        now_bjt = self._now()
        if candidates is None and now_bjt.date().isoformat() == dt and now_bjt.strftime("%H:%M:%S") < "18:30:00":
            return {"step": "eod_promotion_1830", "trade_date": dt, "skipped": True, "done": False, "reason": "BEFORE_1830_WINDOW"}
        if not self._is_lake_same_date_confirmed(dt):
            return {"step": "eod_promotion_1830", "trade_date": dt, "skipped": True, "done": False, "reason": "LAKE_SAME_DATE_NOT_CONFIRMED"}
        return None

    @staticmethod
    def _has_lake_data(lake_dir: Optional[Path]) -> bool:
        if lake_dir is None:
            return False
        lp = Path(lake_dir)
        if (lp / "ashare_lake.duckdb").exists():
            return True
        bfq_dir = lp / "fact_daily_bfq"
        if bfq_dir.exists() and (list(bfq_dir.glob("*.parquet")) or list(bfq_dir.glob("year=*/*.parquet"))):
            return True
        return (lp / "fact_daily_bfq.parquet").exists()

    def _run_auto_funnel_if_lake_ready(self, dt: str) -> Optional[Dict[str, Any]]:
        if not self._has_lake_data(self.cfg.lake_dir):
            return None
        try:
            from tapelock.research import run_auto_funnel
            return run_auto_funnel(
                self.cfg.lake_dir,
                self.cfg.shadow_db,
                dt,
                track="A",
                tracks=("A", "B"),  # CHANGED: Track B now rides the same auto funnel
                trial_ledger_db=self.cfg.ledger_db,
                auto_judge=True,
            )
        except Exception as exc:
            logger.warning("run_auto_funnel failed for %s: %s", dt, exc)
            return {"error": str(exc)}

    @staticmethod
    def _has_funnel_error(auto_funnel: Optional[Mapping[str, Any]]) -> bool:
        if auto_funnel is None:
            return False
        return bool(auto_funnel.get("error")) or bool(auto_funnel.get("errors"))

    def _build_eod_out(self, dt: str, results: List[Dict[str, Any]], auto_funnel: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        funnel_err = self._has_funnel_error(auto_funnel)
        done_ok = (not funnel_err) and (bool(results) or auto_funnel is not None)
        baseline_missing = self._all_candidates_missing_baseline(results)
        out: Dict[str, Any] = {
            "step": "eod_promotion_1830", "trade_date": dt, "lake_confirmed": True,
            "candidates_checked": len(results), "reserved_count": sum(int(bool(r.get("reserved"))) for r in results),
            "queued_count": sum(int(bool(r.get("queued"))) for r in results),
            "results": results, "auto_funnel": auto_funnel, "budget": self._eod_track_budget(dt),
            "done": done_ok, "dry_run": False,
        }
        if done_ok and baseline_missing:
            # Every candidate failed only because paired baseline sessions are absent:
            # surface an explicit degraded step instead of recording the step as DONE.
            out["done"] = False
            out["degraded"] = True
            out["reason"] = "DEGRADED_MISSING_BASELINE_DATA"
            out["warning"] = "paired baseline (passive_null) NAV sessions missing for every candidate"
            self._record_step_status(dt, "eod_promotion_1830", "DEGRADED", out)
            return out
        if done_ok:
            self._record_step_status(dt, "eod_promotion_1830", "DONE", out)
        elif funnel_err:
            out["reason"] = "AUTO_FUNNEL_FAILED"
            self._record_step_status(dt, "eod_promotion_1830", "FAILED", out)
        else:
            out["reason"] = "NO_CANDIDATES_CHECKED"
        return out

    @staticmethod
    def _all_candidates_missing_baseline(results: Sequence[Mapping[str, Any]]) -> bool:
        return bool(results) and all(
            str(r.get("reason") or "").startswith("INSUFFICIENT_PAIRED_SESSIONS") for r in results
        )

    def run_eod_promotion_check(
        self,
        trade_date: str,
        *,
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """18:30 BJT EOD promotion-trigger check after verified same-date lake commit."""
        dt = normalize_date_str(trade_date)
        skip = self._eod_precheck_skip(dt, candidates)
        if skip is not None:
            return skip
        results = [r for r in (self._screen_and_reserve_candidate(dt, c) for c in self._resolve_eod_candidates(dt, candidates)) if r is not None]
        return self._build_eod_out(dt, results, self._run_auto_funnel_if_lake_ready(dt))

    def _rank_weekly_tournament(self) -> List[Dict[str, Any]]:
        if not self.cfg.shadow_db.exists():
            return []
        sh = ShadowLedger(self.cfg.shadow_db)
        rankings: List[Dict[str, Any]] = []
        with closing(sh._connect()) as conn:
            arms = conn.execute("SELECT track, arm_id, arm_role, initial_equity, cash_balance FROM shadow_arms").fetchall()
            for ar in arms:
                tr, aid = str(ar["track"]), str(ar["arm_id"])
                nav = conn.execute(
                    "SELECT total_equity, cum_return FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date DESC LIMIT 1",
                    (tr, aid),
                ).fetchone()
                eq = float(nav["total_equity"]) if nav is not None else float(ar["cash_balance"])
                ret = float(nav["cum_return"]) if nav is not None else 0.0
                rankings.append({"track": tr, "arm_id": aid, "arm_role": str(ar["arm_role"]), "total_equity": eq, "cum_return": ret})
        rankings.sort(key=lambda r: (r["track"], -r["cum_return"], r["arm_id"]))
        return rankings

    def run_weekend_review(self, trade_date: str) -> Dict[str, Any]:
        """Weekend scheduled strategy review meeting (周末复盘会) + tournament ranking + dashboard publish."""
        if self.cfg.dry_run:
            return {"step": "weekend_review", "trade_date": trade_date, "dry_run": True}
        auto_funnel = self._run_auto_funnel_if_lake_ready(trade_date)
        funnel_err = self._has_funnel_error(auto_funnel)
        rev = build_weekend_review_summary(self.cfg.shadow_db, trade_date, persist=True)
        rankings = self._rank_weekly_tournament()
        dash_info = self._rebuild_dashboard(trade_date, force_publish=True)
        out = {
            "step": "weekend_review",
            "trade_date": trade_date,
            "review_key": rev["review_key"],
            "title": rev["title"],
            "playbooks_count": rev["playbooks_count"],
            "auto_funnel": auto_funnel,
            "tournament_rankings": rankings,
            "dashboard": dash_info,
            "done": not funnel_err,
            "dry_run": False,
        }
        self._record_step_status(trade_date, "weekend_review", "FAILED" if funnel_err else "DONE", out)
        return out

    def _record_pending_cctv_dashboard(  # CHANGED
        self, trade_date: str, count: int, content: bytes, dashboard: Mapping[str, Any],
    ) -> None:
        if self.cfg.publish_enabled and self.cfg.publish_fn is None:
            self._record_step_status(trade_date, "cctv_evening", "PENDING", {
                "sha256": hashlib.sha256(content).hexdigest(), "item_count": count, "dashboard": dashboard,
            })

    def _resume_cctv_dashboard(self, trade_date: str) -> Optional[Tuple[int, Dict[str, Any]]]:  # CHANGED
        if not self.cfg.publish_enabled or self.cfg.publish_fn is not None:
            return None
        row = self._get_step_record(trade_date, "cctv_evening")
        if row is None or row["status"] != "PENDING":
            return None
        pending = json.loads(row["details_json"])
        if not pending.get("sha256"):
            return None
        publication = self._publish_dashboard(reconcile_sha=pending["sha256"])
        if publication.get("remote_verified") or publication.get("reason") == "locked":
            return pending["item_count"], {**pending["dashboard"], "publish": publication}
        return None

    def run_cctv_evening(self, trade_date: str) -> Dict[str, Any]:
        """Collect CCTV between 21:30 and 23:30 and retry until collection and publication succeed."""  # CHANGED
        if self.cfg.dry_run:
            return {"step": "cctv_evening", "trade_date": trade_date, "dry_run": True, "item_count": 0}
        resumed = self._resume_cctv_dashboard(trade_date)  # CHANGED
        if resumed is None:  # CHANGED
            count = IntelStore(self.cfg.shadow_db).collect_cctv(trade_date, fetcher=self.cfg.cctv_fetcher)
            dash_info = self._rebuild_dashboard(trade_date, force_publish=count > 0, cctv_count=count)
        else:  # CHANGED
            count, dash_info = resumed
        publication = dash_info["publish"]
        published = publication.get("ok") is True and (  # CHANGED
            not publication.get("skipped")
            or (publication.get("reason") == "unchanged" and publication.get("remote_verified") is True)
        )
        done = count > 0 and (published or publication.get("reason") == "disabled")  # CHANGED
        if done:
            self._record_step_status(
                trade_date, "cctv_evening", "DONE", {"item_count": count, "dashboard": dash_info}
            )
        return {
            "step": "cctv_evening",
            "trade_date": trade_date,
            "item_count": count,
            "done": done,
            "dashboard": dash_info,
        }

    def run_step(self, step_name: str, *, trade_date: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        """Execute a single named scheduler step cleanly."""
        dt = normalize_date_str(trade_date) if trade_date else self._now().strftime("%Y-%m-%d")
        if step_name not in ALL_STEPS:
            raise ValueError(f"Unknown scheduler step {step_name!r}; expected one of {ALL_STEPS}")
        if not force and not self.cfg.dry_run and self._get_step_status(dt, step_name) == "DONE":
            return {"step": step_name, "trade_date": dt, "skipped_already_done": True}

        custom_handlers: Dict[str, Callable[[str], Dict[str, Any]]] = {
            "premarket_health_0810": self.run_premarket_health_0810,
            "premarket_0845": self.run_premarket_0845,
            "auction_0926": self.run_auction_0926,
            "action_1440": self.run_action_1440,
            "postclose_1530": self.run_postclose_1530,
            "eod_promotion_1830": self.run_eod_promotion_check,
            "weekend_review": self.run_weekend_review,
            "cctv_evening": self.run_cctv_evening,
        }
        if step_name in custom_handlers:
            return custom_handlers[step_name](dt)
        fetch_q = step_name in ("open_0930", "open_refresh_0935", "midday_1131", "pre_afternoon_1255", "afternoon_1430")
        return self._run_intel_refresh_window(step_name, dt, fetch_quotes=fetch_q)

    def _maybe_poll_wscn_lives(self, dt: str, now_ts: float) -> Optional[Dict[str, Any]]:
        if self.cfg.dry_run or (now_ts - self._last_wscn_poll_ts) < max(10, self.cfg.wscn_poll_interval_seconds):
            return None
        self._last_wscn_poll_ts = now_ts
        res = IntelStore(self.cfg.shadow_db).poll_wscn_lives_incremental(dt, macro_fetcher=self.cfg.macro_fetcher)
        if res.get("changed"):
            dash = self._rebuild_dashboard(dt)
            return {"step": "wscn_live_poll", "added": res["added"], "dashboard": dash}
        return None

    def _maybe_intraday_rt_refresh(self, dt: str, hhmmss: str, now_ts: float) -> Optional[Dict[str, Any]]:
        in_session = ("09:31:00" <= hhmmss <= "11:30:00") or ("13:00:00" <= hhmmss <= "14:57:00")
        if self.cfg.dry_run or not in_session:
            return None
        if (now_ts - self._last_intraday_refresh_ts) < max(10, self.cfg.intraday_refresh_interval_seconds):
            return None
        self._last_intraday_refresh_ts = now_ts
        quotes = self._fetch_quotes(self._collect_tracked_symbols())
        if quotes:
            self._persist_intraday_quotes(dt, quotes)
        dash = self._rebuild_dashboard(dt)
        return {"step": "intraday_rt_refresh", "quotes_count": len(quotes), "dashboard": dash}

    def _run_non_trading_windows(self, now: datetime, dt: str, hhmmss: str) -> List[Dict[str, Any]]:
        executed: List[Dict[str, Any]] = []
        if hhmmss >= "11:30:00" and self._get_step_status(dt, "weekend_midday_1130") != "DONE":
            executed.append(self.run_step("weekend_midday_1130", trade_date=dt))
        if now.weekday() == 5 and hhmmss >= "10:00:00" and self._get_step_status(dt, "weekend_review") != "DONE":
            executed.append(self.run_step("weekend_review", trade_date=dt))
        return executed

    def _run_day_window_steps(self, now: datetime, dt: str, hhmmss: str) -> List[Dict[str, Any]]:
        is_open = (
            is_ashare_trading_day(dt, lake_dir=self.cfg.lake_dir)
            if self.cfg.trading_day_checker is _default_is_trading_day
            else self.cfg.trading_day_checker(dt)
        )
        if not is_open:
            return self._run_non_trading_windows(now, dt, hhmmss)
        executed = [
            self.run_step(step_name, trade_date=dt)
            for step_name, start_t, end_t in _TRADING_WINDOWS
            if ((start_t <= hhmmss <= end_t) if end_t else (hhmmss >= start_t)) and self._get_step_status(dt, step_name) != "DONE"
        ]
        if (rt_res := self._maybe_intraday_rt_refresh(dt, hhmmss, now.timestamp())) is not None:
            executed.append(rt_res)
        return executed

    def run_tick(self) -> Dict[str, Any]:
        """Evaluate current Beijing Time windows once and execute any due steps idempotently."""
        now = self._now()
        dt, hhmmss, now_ts = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), now.timestamp()
        executed: List[Dict[str, Any]] = []
        if (wscn_res := self._maybe_poll_wscn_lives(dt, now_ts)) is not None:
            executed.append(wscn_res)
        executed.extend(self._run_day_window_steps(now, dt, hhmmss))
        if "21:30:00" <= hhmmss <= "23:30:00" and self._get_step_status(dt, "cctv_evening") != "DONE":
            last_ts = self._last_cctv_attempt_ts.get(dt)
            if last_ts is None or (now_ts - last_ts) >= self.cfg.cctv_retry_interval_seconds:
                self._last_cctv_attempt_ts[dt] = now_ts
                executed.append(self.run_step("cctv_evening", trade_date=dt, force=True))
        return {"trade_date": dt, "time_bjt": hhmmss, "executed": executed}

    def run_loop(self, *, interval_seconds: float = 30.0, max_iterations: Optional[int] = None) -> List[Dict[str, Any]]:
        """Run periodic scheduler ticks (bounded by max_iterations for tests or infinite daemon)."""
        ticks: List[Dict[str, Any]] = []
        count = 0
        while max_iterations is None or count < int(max_iterations):
            try:
                ticks.append(self.run_tick())
            except Exception as exc:
                logger.exception("Scheduler tick failed: %s", exc)
                ticks.append({"error": str(exc), "executed": []})
            count += 1
            if max_iterations is not None and count >= int(max_iterations):
                break
            self.cfg.sleep_fn(float(interval_seconds))
        return ticks
