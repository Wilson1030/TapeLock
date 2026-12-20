"""AI Trader tool suite and optional FastMCP server backed by TapeLock P0 physics and ShadowLedger."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging
from pathlib import Path
import json
import re
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import duckdb
import pandas as pd

from tapelock.engine import apply_fill, try_match, unlock_t1_positions
from tapelock.events import extract_cninfo_magnitude_meta
from tapelock.intel import (
    classify_cninfo_announcement,
    compute_market_regime_compass,
    compute_portfolio_risk_xray,
    compute_report_season_minefield,
    compute_sector_strength,
    load_intel_snapshot,
    load_lake_daily_frame,
    load_lake_instrument_frame,
    load_lake_industry_map,
)
from tapelock.lake import DEFAULT_LAKE_DIR
from tapelock.models import MatchDecision, OrderRequest, PortfolioState, QuoteBar
from tapelock.rules import (
    calc_fee,
    get_price_limits,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    parse_main_board_code,
    q2,
    to_decimal,
)
from tapelock.sandbox import TRACK_B_MAX_PRICE_RMB
from tapelock.shadow import LiveQuote, ShadowLedger, _coerce_quote_bar, _compute_shortfall_bps, fetch_tencent_batch_quotes

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)

_VALID_ORDER_TYPES = frozenset(
    {"MARKET", "LIMIT", "RANGE", "OPEN_RANGE", "PRICE_BELOW", "PRICE_ABOVE", "CLOSING_AUCTION", "TRAILING_STOP"}
)


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def resolve_bot_track_arm(shadow_db: Path, bot_id: str) -> Tuple[str, str]:
    """Resolve a bot identifier such as 'A1', 'B1', or 'A:incumbent' to (track, arm_id)."""
    raw = str(bot_id or "").strip()
    if not raw:
        raise ValueError("bot_id must be non-empty")
    if ":" in raw:
        tr, aid = raw.split(":", 1)
        return tr.strip().upper(), aid.strip()

    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect()) as conn:
        rows = conn.execute(
            "SELECT track, arm_id FROM shadow_arms WHERE arm_id = ? ORDER BY track ASC",
            (raw,),
        ).fetchall()
    if rows:
        return str(rows[0]["track"]), str(rows[0]["arm_id"])
    guess_track = "B" if raw.upper().startswith("B") else "A"
    return guess_track, raw


def _is_sell_only_legacy(conn: sqlite3.Connection, track: str, arm_id: str, symbol: str) -> bool:
    tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='migrated_position_flags'"
    ).fetchone()
    if tbl is None:
        return False
    row = conn.execute(
        "SELECT sell_only_legacy FROM migrated_position_flags WHERE track = ? AND arm_id = ? AND symbol = ?",
        (track, arm_id, symbol),
    ).fetchone()
    return bool(row is not None and int(row["sell_only_legacy"]) == 1)


def _reserved_buy_cash(conn: sqlite3.Connection, track: str, arm_id: str, trade_date: str) -> Decimal:
    rows = conn.execute(
        """
        SELECT qty, expected_price, cond_high, cond_low
        FROM shadow_orders
        WHERE track = ? AND arm_id = ? AND trade_date = ? AND side = 'BUY' AND status = 'PENDING'
        """,
        (track, arm_id, trade_date),
    ).fetchall()
    total = Decimal("0.00")
    for r in rows:
        px_raw = r["cond_high"] or r["expected_price"] or r["cond_low"]
        if px_raw is None:
            continue
        amt = q2(to_decimal(px_raw) * Decimal(int(r["qty"])))
        total += amt + calc_fee(amt, "BUY")
    return q2(total)


def _lake_last_closes(lake_dir: Optional[Path], trade_date: str) -> Dict[str, float]:
    if lake_dir is None:
        return {}
    daily = load_lake_daily_frame(lake_dir, end_date=trade_date)
    if daily is None or daily.empty or "close" not in daily.columns:
        return {}
    last = daily.sort_values("trade_date").groupby("code").last()
    return {str(k): float(v) for k, v in last["close"].items() if float(v) > 0}


def _position_value_map(pf: PortfolioState, lake_dir: Optional[Path], trade_date: str) -> Dict[str, float]:
    """Position market values for the read-only risk xray (latest close -> avg_cost fallback)."""
    closes = _lake_last_closes(lake_dir, trade_date)
    out: Dict[str, float] = {}
    for sym, pos in pf.positions.items():
        px = closes.get(sym) or float(pos.avg_cost or 0.0)
        if px > 0 and pos.total_qty > 0:
            out[sym] = float(px) * float(pos.total_qty)
    return out


def _portfolio_positions_out(pf: PortfolioState, conn: sqlite3.Connection, track: str, arm_id: str) -> List[Dict[str, Any]]:
    positions_out: List[Dict[str, Any]] = []
    for sym, pos in sorted(pf.positions.items()):
        positions_out.append({
            "symbol": sym, "total_qty": pos.total_qty, "sellable_qty": pos.sellable_qty,
            "avg_cost": float(pos.avg_cost),
            "sell_only_legacy": _is_sell_only_legacy(conn, track, arm_id, sym),
            "lots": [{"qty": lot.qty, "cost_price": float(lot.cost_price), "buy_date": lot.buy_date,
                      "unlock_after_date": lot.unlock_after_date} for lot in pos.lots],
        })
    return positions_out


def get_portfolio(
    shadow_db: Path,
    bot_id: str,
    *,
    trade_date: Optional[str] = None,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Query portfolio cash, T+1 unlocked positions, pending orders, latest NAV, and risk xray."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect()) as conn:
        pf = unlock_t1_positions(ledger._load_portfolio(conn, track, arm_id), dt)
        reserved = _reserved_buy_cash(conn, track, arm_id, dt)
        pending_rows = conn.execute(
            "SELECT * FROM shadow_orders WHERE track = ? AND arm_id = ? AND status = 'PENDING' ORDER BY order_id DESC",
            (track, arm_id),
        ).fetchall()
        latest_nav = conn.execute(
            "SELECT * FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date DESC LIMIT 1",
            (track, arm_id),
        ).fetchone()
        positions_out = _portfolio_positions_out(pf, conn, track, arm_id)
    avail = max(Decimal("0.00"), q2(pf.cash_balance - reserved))
    values = _position_value_map(pf, lake_dir, dt)
    return {
        "ok": True, "bot_id": arm_id, "track": track, "trade_date": dt,
        "cash_balance": float(pf.cash_balance), "reserved_cash": float(reserved),
        "available_cash": float(avail), "initial_cash": float(pf.initial_cash),
        "total_fees": float(pf.total_fees), "total_dividend_tax": float(pf.total_dividend_tax),
        "positions": positions_out, "pending_orders": [dict(r) for r in pending_rows],
        "latest_nav": dict(latest_nav) if latest_nav is not None else None,
        "risk_xray": compute_portfolio_risk_xray(values, lake_dir, dt),
    }


def _filter_valid_main_board(symbols: Sequence[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    valid_syms: List[str] = []
    rejected: List[Dict[str, str]] = []
    for raw in symbols:
        try:
            canon = normalize_main_board_symbol(str(raw))
            if canon not in valid_syms:
                valid_syms.append(canon)
        except ValueError as exc:
            rejected.append({"symbol": str(raw), "reason": str(exc)})
    return valid_syms, rejected


def get_live_quotes(
    symbols: Sequence[str],
    *,
    trade_date: Optional[str] = None,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> Dict[str, Any]:
    """Fetch live Tencent qt.gtimg.cn Main-Board quotes with bitemporal price limits."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    valid_syms, rejected = _filter_valid_main_board(symbols)
    quotes = fetch_tencent_batch_quotes(valid_syms, timeout=timeout, fetcher=fetcher) if valid_syms else {}
    out_quotes: Dict[str, Dict[str, Any]] = {}
    for sym, lq in quotes.items():
        ex, _ = parse_main_board_code(sym)
        ref = lq.prev_close if lq.prev_close > Decimal("0") else lq.price
        lim_up, lim_dn = get_price_limits(ex, lq.trade_date or dt, ref, is_st=lq.is_st)
        item = lq.to_dict()
        item["limit_up"] = float(lim_up) if lim_up is not None else None
        item["limit_down"] = float(lim_dn) if lim_dn is not None else None
        out_quotes[sym] = item
    return {
        "ok": True, "trade_date": dt, "quotes": out_quotes,
        "missing_symbols": [s for s in valid_syms if s not in out_quotes],
        "rejected_symbols": rejected,
    }


def _fetch_cninfo_events_from_lake(lake_dir: Optional[Path], trade_date: str, limit: int) -> List[Dict[str, Any]]:
    """Read PIT-cut CNINFO events straight from the lake DuckDB view.

    Schema errors are raised so the caller can degrade loudly instead of pretending the
    lake has no announcements.
    """
    if lake_dir is None:
        return []
    duck_path = Path(lake_dir) / "ashare_lake.duckdb"
    if not duck_path.exists():
        return []
    con: Optional[duckdb.DuckDBPyConnection] = None
    try:
        con = duckdb.connect(str(duck_path), read_only=True)
        views = {
            str(r[0])
            for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()
        }
        if "fact_cninfo_events" not in views:
            return []
        cols = {
            str(r[0])
            for r in con.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='main' AND table_name='fact_cninfo_events'"
            ).fetchall()
        }
        required = {"code", "title", "ann_date", "ann_ts", "effective_trade_date", "first_seen_ts"}
        missing = sorted(required - cols)
        if missing:
            raise RuntimeError(f"fact_cninfo_events missing columns: {missing}")
        rows = con.execute(
            """
            SELECT code, title, CAST(ann_date AS VARCHAR), CAST(ann_ts AS VARCHAR),
                   CAST(effective_trade_date AS VARCHAR), CAST(first_seen_ts AS VARCHAR)
            FROM fact_cninfo_events
            WHERE COALESCE(CAST(effective_trade_date AS VARCHAR), CAST(ann_date AS VARCHAR)) <= ?
              AND COALESCE(CAST(first_seen_ts AS VARCHAR), CAST(ann_date AS VARCHAR)) <= ?
            ORDER BY ann_date DESC, code ASC
            LIMIT ?
            """,
            [trade_date, f"{trade_date}T23:59:59+08:00", int(limit)],
        ).fetchall()
    finally:
        if con is not None:
            con.close()
    return [
        {
            "symbol": str(r[0]),
            "title": str(r[1]),
            "ann_date": str(r[2]),
            "ann_ts": str(r[3]) if r[3] is not None else "",
            "effective_trade_date": str(r[4]) if r[4] is not None else "",
            "first_seen_ts": str(r[5]) if r[5] is not None else "",
        }
        for r in rows
    ]


def _intel_cninfo_events(intel_db: Optional[Path], trade_date: str, limit: int) -> List[Dict[str, Any]]:
    """Read CNINFO announcements from the intel_db fallback (intel_cninfo_announcements)."""
    if intel_db is None or not Path(intel_db).exists():
        return []
    with closing(sqlite3.connect(str(intel_db))) as conn:
        conn.row_factory = sqlite3.Row
        tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "intel_cninfo_announcements" not in tbls:
            return []
        rows = conn.execute(
            """
            SELECT announcement_id, code, stock_name, ann_date, effective_trade_date,
                   event_type, direction, title, adjunct_url, fetched_at
            FROM intel_cninfo_announcements
            WHERE ann_date <= ?
              AND (effective_trade_date = '' OR effective_trade_date <= ?)
            ORDER BY ann_date DESC, ABS(direction) DESC, code ASC, announcement_id DESC
            LIMIT ?
            """,
            (trade_date, trade_date, int(limit)),
        ).fetchall()
    return [_intel_cninfo_row(r) for r in rows]


def _intel_cninfo_row(row: sqlite3.Row) -> Dict[str, Any]:
    """Map an intel_cninfo_announcements row onto the CNINFO event shape."""
    return {
        "symbol": str(row["code"] or ""),
        "announcement_id": str(row["announcement_id"] or ""),
        "title": str(row["title"] or ""),
        "ann_date": str(row["ann_date"] or ""),
        "effective_trade_date": str(row["effective_trade_date"] or ""),
        "event_type": str(row["event_type"] or ""),
        "direction": float(row["direction"] or 0.0),
        "adjunct_url": str(row["adjunct_url"] or ""),
        # fetched_at is our ingestion time, not an observation cutoff: never use it as
        # first_seen_ts or a later fetch would hide historical announcements.
        "first_seen_ts": "",
        "fetched_at": str(row["fetched_at"] or ""),
    }


def _cninfo_row_visible(row: Mapping[str, Any], trade_date: str, cutoff: str) -> bool:
    """Hard PIT cutoff: ann_date/effective date and observation time must all be <= trade_date."""
    ann_date = str(row.get("ann_date") or "")
    eff_dt = str(row.get("effective_trade_date") or ann_date)
    seen_ts = str(row.get("first_seen_ts") or "")
    if ann_date and ann_date > trade_date:
        return False
    if eff_dt and eff_dt > trade_date:
        return False
    return not (seen_ts and len(seen_ts) >= 19 and seen_ts[:19] > cutoff[:19])


def _classify_cninfo_rows(rows: Sequence[Mapping[str, Any]], trade_date: str, limit: int) -> List[Dict[str, Any]]:
    """Classify CNINFO rows in Python and enforce a hard PIT cutoff at ``trade_date``."""
    cutoff = f"{trade_date}T23:59:59+08:00"
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for row in rows:
        if not _cninfo_row_visible(row, trade_date, cutoff):
            continue
        item = _classified_cninfo_item(row)
        key = (item["symbol"], item["title"], item["ann_date"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= int(limit):
            break
    return out


def _classified_cninfo_item(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Classify one CNINFO row (event/direction labels + magnitude metadata) and normalise PIT fields."""
    title = str(row.get("title") or "")
    ev_type, direction, ev_label, dir_label, _is_l1 = classify_cninfo_announcement(title)
    ann_date = str(row.get("ann_date") or "")
    meta = extract_cninfo_magnitude_meta(title)
    return {
        "symbol": str(row.get("symbol") or ""),
        "announcement_id": str(row.get("announcement_id") or ""),
        "title": title,
        "event_type": ev_type,
        "event_label": ev_label,
        "direction": float(direction or 0.0),
        "direction_label": dir_label,
        "ann_date": ann_date,
        "ann_ts": str(row.get("ann_ts") or ""),
        "effective_trade_date": str(row.get("effective_trade_date") or ann_date),
        "first_seen_ts": str(row.get("first_seen_ts") or ""),
        "growth_midpoint_pct": meta["growth_midpoint_pct"],
        "buyback_amount_yi": meta["buyback_amount_yi"],
    }


def _load_cninfo_events_ro(
    lake_dir: Optional[Path], trade_date: str, limit: int, intel_db: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Merge PIT-cut CNINFO events from the lake with the intel_db fallback."""
    rows: List[Dict[str, Any]] = []
    try:
        rows.extend(_fetch_cninfo_events_from_lake(lake_dir, trade_date, limit))
    except Exception as exc:
        logger.warning("CNINFO lake query failed for %s: %s", lake_dir, exc)
    try:
        rows.extend(_intel_cninfo_events(intel_db, trade_date, limit))
    except Exception as exc:
        logger.warning("CNINFO intel_db query failed for %s: %s", intel_db, exc)
    return _classify_cninfo_rows(rows, trade_date, limit)


def _live_market_structure(
    lake_dir: Optional[Path], dt: str, snap: Mapping[str, Any],
) -> Dict[str, Any]:
    """Prefer freshly computed lake regime/sector analytics; fall back to stored snapshot rows."""
    if lake_dir is not None:
        start = (datetime.fromisoformat(dt) - timedelta(days=120)).date().isoformat()
        daily = load_lake_daily_frame(lake_dir, start_date=start, end_date=dt)
        if not daily.empty:
            ind_map = load_lake_industry_map(lake_dir, daily_df=daily) or load_lake_industry_map(lake_dir)
            return {
                "market_regime": compute_market_regime_compass(daily, dt),
                "sector_strength": compute_sector_strength(daily, dt, industry_map=ind_map),
            }
    return {
        "market_regime": snap.get("market_regime") or {},
        "sector_strength": snap.get("sector_strength") or {},
    }


def get_intel_briefing(
    intel_db: Optional[Path],
    *,
    trade_date: Optional[str] = None,
    limit: int = 15,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read cached CCTV/news/breadth/CNINFO + regime compass, sector strength, LHB, margin, auction."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    snap = load_intel_snapshot(intel_db, trade_date=dt, limit=limit)
    cninfo = _load_cninfo_events_ro(lake_dir, dt, limit, intel_db=intel_db)
    structure = _live_market_structure(lake_dir, dt, snap)
    return {
        "ok": True,
        "trade_date": dt,
        "connected": snap["connected"],
        "news_briefing": snap["news_briefing"],
        "macro_flashes": snap["macro_flashes"],
        "market_pulse": snap["market_pulse"],
        "audit_reviews": snap["audit_reviews"],
        "cninfo_events": cninfo,
        "anti_playbook": _load_anti_playbook(intel_db, limit=10),
        "market_regime": structure["market_regime"],
        "sector_strength": structure["sector_strength"],
        "lhb_daily": snap.get("lhb_daily", []),
        "margin_balance": snap.get("margin_balance", []),
        "auction_snapshot": snap.get("auction_snapshot", {}),
        "minefield": compute_report_season_minefield(dt, cninfo),
    }


def _load_anti_playbook(db_path: Optional[Path], *, limit: int = 10) -> List[Dict[str, Any]]:
    """Recent negative lessons (L2/L3 rejections, e-process demotions) from the shadow db."""
    if db_path is None or not Path(db_path).exists():
        return []
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='anti_playbook_entries'"
        ).fetchone()
        if tbl is None:
            return []
        rows = conn.execute(
            "SELECT trade_date, track, arm_id, candidate_id, source, stage, reason, lesson "
            "FROM anti_playbook_entries ORDER BY entry_id DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
    return [dict(r) for r in rows]


_LEGACY_PREFIX_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("68", "51", "56", "58"), "sh"),
    (("30", "15", "16", "12"), "sz"),
    (("43", "83", "87", "92"), "bj"),
)


def _normalize_legacy_candidate(raw_symbol: str) -> str:
    low = str(raw_symbol or "").strip().lower()
    if len(low) == 8 and low[:2] in ("sh", "sz", "bj") and low[2:].isdigit():
        return f"{low[:2]}.{low[2:]}"
    if len(low) == 6 and low.isdigit():
        ex = next((p for prefixes, p in _LEGACY_PREFIX_RULES if low.startswith(prefixes)), None)
        return f"{ex}.{low}" if ex else low
    return low


def _normalize_symbol_for_order(
    conn: sqlite3.Connection, track: str, arm_id: str, raw_symbol: str, side: str
) -> Tuple[Optional[str], Optional[str]]:
    try:
        return normalize_main_board_symbol(str(raw_symbol)), None
    except ValueError as exc:
        cand = _normalize_legacy_candidate(raw_symbol)
        if not _is_sell_only_legacy(conn, track, arm_id, cand):
            return None, f"INVALID_MAIN_BOARD_SYMBOL:{exc}"
        return (cand, None) if side == "SELL" else (None, f"SELL_ONLY_LEGACY_SYMBOL:{cand}")


def _validate_sell_qty(pf: PortfolioState, canon_sym: str, qty: int) -> Optional[str]:
    pos = pf.positions.get(canon_sym)
    sellable = pos.sellable_qty if pos is not None else 0
    if sellable < qty:
        return f"INSUFFICIENT_SELLABLE_QTY:{sellable}<{qty}"
    if qty % 100 != 0 and qty != sellable:
        return f"SELL_ODD_LOT_MUST_BE_FULL:{qty}!={sellable}"
    return None


def _validate_trailing_stop(side: str, order_type: str, trail_pct: Optional[Decimal]) -> Optional[str]:
    if order_type != "TRAILING_STOP":
        return None
    if side != "SELL":
        return "TRAILING_STOP_SELL_ONLY"
    if trail_pct is None or not (Decimal("0") < trail_pct < Decimal("1")):
        return "INVALID_TRAIL_PCT"
    return None


def _validate_order_shape(
    side: str,
    order_type: str,
    qty: int,
    cond_low: Optional[Decimal],
    cond_high: Optional[Decimal],
    pf: PortfolioState,
    canon_sym: str,
    trail_pct: Optional[Decimal] = None,
) -> Optional[str]:
    checks = (
        (side not in ("BUY", "SELL"), f"INVALID_SIDE:{side}"),
        (order_type not in _VALID_ORDER_TYPES, f"INVALID_ORDER_TYPE:{order_type}"),
        (qty <= 0, "NON_POSITIVE_QTY"),
        (side == "BUY" and qty % 100 != 0, "BUY_LOT_NOT_MULTIPLE_OF_100"),
        (cond_low is not None and cond_high is not None and cond_low > cond_high, "INVALID_COND_BOUNDS"),
    )
    if (err := next((msg for bad, msg in checks if bad), None)) is not None:
        return err
    if (trail_err := _validate_trailing_stop(side, order_type, trail_pct)) is not None:
        return trail_err
    return _validate_sell_qty(pf, canon_sym, qty) if side == "SELL" else None


def _check_buy_cash_reserve(
    conn: sqlite3.Connection,
    ledger: ShadowLedger,
    pf: PortfolioState,
    track: str,
    arm_id: str,
    dt: str,
    qty_i: int,
    ref_px: Optional[Decimal],
) -> Optional[str]:
    if ref_px is None or ref_px <= Decimal("0"):
        return None
    est_amt = q2(ref_px * Decimal(qty_i))
    est_total = est_amt + calc_fee(est_amt, "BUY", include_transfer_fee=ledger.include_transfer_fee, trade_date=dt)
    avail_cash = max(Decimal("0.00"), q2(pf.cash_balance - _reserved_buy_cash(conn, track, arm_id, dt)))
    return f"INSUFFICIENT_CASH:{avail_cash}<{est_total}" if est_total > avail_cash else None


def _validate_arm_and_symbol(
    conn: sqlite3.Connection, track: str, arm_id: str, symbol: str, side_u: str
) -> Tuple[Optional[str], Optional[str]]:
    arm_row = conn.execute("SELECT arm_role FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)).fetchone()
    if arm_row is None:
        return None, f"UNKNOWN_BOT:{track}:{arm_id}"
    if str(arm_row["arm_role"]) == "cash":
        return None, "CASH_ARM_NO_TRADING"
    canon_sym, sym_err = _normalize_symbol_for_order(conn, track, arm_id, symbol, side_u)
    if sym_err is not None or canon_sym is None:
        return None, sym_err or "INVALID_SYMBOL"
    if side_u == "BUY" and _is_sell_only_legacy(conn, track, arm_id, canon_sym):
        return None, f"SELL_ONLY_LEGACY_SYMBOL:{canon_sym}"
    return canon_sym, None


def _track_b_ref_price(
    canon_sym: str, dt: str, c_low: Optional[Decimal], c_high: Optional[Decimal],
    exp_px: Optional[Decimal], execute_now: bool, quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
) -> Optional[Decimal]:
    if execute_now and quote is not None:
        return _coerce_quote_bar(canon_sym, quote, dt).price
    return c_high or exp_px or c_low


def _check_track_b_constraints(
    track: str,
    side_u: str,
    canon_sym: str,
    dt: str,
    pf: PortfolioState,
    c_low: Optional[Decimal],
    c_high: Optional[Decimal],
    exp_px: Optional[Decimal],
    execute_now: bool,
    quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
) -> Optional[str]:
    if track != "B" or side_u != "BUY":
        return None
    if any(p.total_qty > 0 for p in pf.positions.values()):
        return "MAX_SLOT_1_OCCUPIED"
    check_px = _track_b_ref_price(canon_sym, dt, c_low, c_high, exp_px, execute_now, quote)
    if check_px is not None and check_px > TRACK_B_MAX_PRICE_RMB:
        return f"TRACK_B_BUY_PRICE_CAP_EXCEEDED:{canon_sym}:{check_px}"
    return None


def _precheck_order_tx(
    conn: sqlite3.Connection,
    ledger: ShadowLedger,
    track: str,
    arm_id: str,
    dt: str,
    symbol: str,
    side_u: str,
    otype_u: str,
    qty_i: int,
    c_low: Optional[Decimal],
    c_high: Optional[Decimal],
    exp_px: Optional[Decimal],
    execute_now: bool,
    quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]] = None,
    trail_pct: Optional[Decimal] = None,
) -> Tuple[Optional[str], Optional[PortfolioState], Optional[str]]:
    canon_sym, arm_err = _validate_arm_and_symbol(conn, track, arm_id, symbol, side_u)
    if arm_err is not None or canon_sym is None:
        return None, None, arm_err
    pf = unlock_t1_positions(ledger._load_portfolio(conn, track, arm_id), dt)
    if (shape_err := _validate_order_shape(side_u, otype_u, qty_i, c_low, c_high, pf, canon_sym, trail_pct)) is not None:
        return None, None, shape_err
    if (tb_err := _check_track_b_constraints(track, side_u, canon_sym, dt, pf, c_low, c_high, exp_px, execute_now, quote)) is not None:
        return None, None, tb_err
    if side_u == "BUY" and not execute_now:
        if (cash_err := _check_buy_cash_reserve(conn, ledger, pf, track, arm_id, dt, qty_i, c_high or exp_px or c_low)) is not None:
            return None, None, cash_err
    return canon_sym, pf, None


def _match_and_persist_order_tx(
    conn: sqlite3.Connection,
    ledger: ShadowLedger,
    oid: int,
    track: str,
    arm_id: str,
    dt: str,
    canon_sym: str,
    pf: PortfolioState,
    side_u: str,
    otype_u: str,
    qty_i: int,
    c_low: Optional[Decimal],
    c_high: Optional[Decimal],
    exp_px: Optional[Decimal],
    reason: str,
    invalidation_rule: str,
    quote: Union[LiveQuote, QuoteBar, Mapping[str, Any]],
    now_ts: str,
    trail_pct: Optional[Decimal] = None,
) -> MatchDecision:
    qb = _coerce_quote_bar(canon_sym, quote, dt)
    req = OrderRequest(
        order_id=oid, bot_id=pf.bot_id, trade_date=dt, symbol=canon_sym, side=side_u,
        order_type=otype_u, qty=qty_i, cond_low=c_low, cond_high=c_high,
        reason=str(reason or ""), invalidation_rule=str(invalidation_rule or ""),
        trail_pct=trail_pct,
    )
    decision = try_match(
        req, qb, pf, participation_cap=ledger.participation_cap,
        slippage_rate=ledger.slippage_rate, include_transfer_fee=ledger.include_transfer_fee,
    )
    sbps = _compute_shortfall_bps(side_u, decision.exec_price, exp_px or qb.price) if decision.status == "FILLED" else None
    ledger._persist_order_decision(conn, oid, dt, track, arm_id, canon_sym, side_u, decision, sbps, now_ts)
    if decision.status == "FILLED":
        ledger._save_portfolio(conn, track, arm_id, apply_fill(pf, decision, dt))
    return decision


def _insert_and_maybe_match_tx(
    conn: sqlite3.Connection,
    ledger: ShadowLedger,
    track: str,
    arm_id: str,
    dt: str,
    canon_sym: str,
    pf: PortfolioState,
    side_u: str,
    otype_u: str,
    qty_i: int,
    c_low: Optional[Decimal],
    c_high: Optional[Decimal],
    exp_px: Optional[Decimal],
    reason: str,
    invalidation_rule: str,
    quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    execute_now: bool,
    now_ts: str,
    rule_id: str = "",
    logic_type: str = "",
    trail_pct: Optional[Decimal] = None,
) -> Tuple[int, Optional[MatchDecision]]:
    cur = conn.execute(
        """
        INSERT INTO shadow_orders (
            trade_date, track, arm_id, symbol, side, order_type, qty,
            expected_price, cond_low, cond_high, trail_pct, status, reason,
            rule_id, logic_type, submitted_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)
        """,
        (
            dt, track, arm_id, canon_sym, side_u, otype_u, qty_i,
            float(exp_px) if exp_px is not None else None,
            float(c_low) if c_low is not None else None,
            float(c_high) if c_high is not None else None,
            float(trail_pct) if trail_pct is not None else None,
            str(reason or ""), str(rule_id or ""), str(logic_type or ""), now_ts,
        ),
    )
    oid = int(cur.lastrowid)
    if not (execute_now and quote is not None):
        return oid, None
    decision = _match_and_persist_order_tx(
        conn, ledger, oid, track, arm_id, dt, canon_sym, pf, side_u, otype_u,
        qty_i, c_low, c_high, exp_px, reason, invalidation_rule, quote, now_ts, trail_pct,
    )
    return oid, decision


def _format_submit_response(
    oid: int, arm_id: str, track: str, canon_sym: str, side_u: str, otype_u: str, qty_i: int, decision: Any
) -> Dict[str, Any]:
    if decision is None:
        return {"ok": True, "order_id": oid, "bot_id": arm_id, "track": track, "symbol": canon_sym, "side": side_u, "order_type": otype_u, "qty": qty_i, "status": "PENDING"}
    return {
        "ok": decision.status == "FILLED", "order_id": oid, "bot_id": arm_id, "track": track,
        "symbol": canon_sym, "side": side_u, "status": decision.status,
        "exec_price": float(decision.exec_price) if decision.exec_price is not None else None,
        "filled_qty": decision.filled_qty, "fee": float(decision.fee),
        "dividend_tax": float(decision.dividend_tax), "reject_reason": decision.reject_reason,
    }


def _execute_submit_tx(
    ledger: ShadowLedger,
    track: str,
    arm_id: str,
    dt: str,
    symbol: str,
    side_u: str,
    otype_u: str,
    qty_i: int,
    c_low: Optional[Decimal],
    c_high: Optional[Decimal],
    exp_px: Optional[Decimal],
    reason: str,
    invalidation_rule: str,
    quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    execute_now: bool,
    rule_id: str = "",
    logic_type: str = "",
    trail_pct: Optional[Decimal] = None,
) -> Dict[str, Any]:
    conn = ledger._connect(immediate=True)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        canon_sym, pf, err = _precheck_order_tx(
            conn, ledger, track, arm_id, dt, symbol, side_u, otype_u, qty_i,
            c_low, c_high, exp_px, execute_now, quote=quote, trail_pct=trail_pct,
        )
        if err is not None or canon_sym is None or pf is None:
            conn.execute("ROLLBACK;")
            return {"ok": False, "status": "REJECTED", "reject_reason": err or "INVALID_ORDER"}
        oid, decision = _insert_and_maybe_match_tx(
            conn, ledger, track, arm_id, dt, canon_sym, pf, side_u, otype_u, qty_i,
            c_low, c_high, exp_px, reason, invalidation_rule, quote, execute_now, _now_iso_bjt(),
            rule_id=rule_id, logic_type=logic_type, trail_pct=trail_pct,
        )
        conn.execute("COMMIT;")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return _format_submit_response(oid, arm_id, track, canon_sym, side_u, otype_u, qty_i, decision)


def submit_order(
    shadow_db: Path,
    bot_id: str,
    symbol: str,
    side: str,
    qty: int,
    order_type: str = "MARKET",
    *,
    trade_date: Optional[str] = None,
    cond_low: Optional[float] = None,
    cond_high: Optional[float] = None,
    expected_price: Optional[float] = None,
    reason: str = "",
    invalidation_rule: str = "",
    quote: Optional[Union[LiveQuote, QuoteBar, Mapping[str, Any]]] = None,
    execute_now: bool = False,
    rule_id: str = "",
    logic_type: str = "",
    trail_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate and submit/match a Main-Board order strictly via P0 engine.try_match (zero arbitrary dogmas)."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    c_low = to_decimal(cond_low) if cond_low is not None else None
    c_high = to_decimal(cond_high) if cond_high is not None else None
    exp_px = to_decimal(expected_price) if expected_price is not None else None
    trail = to_decimal(trail_pct) if trail_pct is not None else None
    return _execute_submit_tx(
        ShadowLedger(shadow_db), track, arm_id, dt, symbol,
        str(side or "").strip().upper(), str(order_type or "MARKET").strip().upper(), int(qty),
        c_low, c_high, exp_px, reason, invalidation_rule, quote, execute_now,
        rule_id=str(rule_id or ""), logic_type=str(logic_type or ""), trail_pct=trail,
    )


def cancel_order(shadow_db: Path, bot_id: str, order_id: int) -> Dict[str, Any]:
    """Cancel a PENDING order belonging to bot_id (idempotent)."""
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    ledger = ShadowLedger(shadow_db)
    conn = ledger._connect(immediate=True)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            row = conn.execute(
                "SELECT status FROM shadow_orders WHERE order_id = ? AND track = ? AND arm_id = ?",
                (int(order_id), track, arm_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK;")
                return {"ok": False, "error": f"Order {order_id} not found for {track}:{arm_id}"}
            cur_status = str(row["status"])
            if cur_status == "CANCELLED":
                conn.execute("COMMIT;")
                return {"ok": True, "order_id": int(order_id), "status": "CANCELLED", "idempotent": True}
            if cur_status != "PENDING":
                conn.execute("ROLLBACK;")
                return {"ok": False, "order_id": int(order_id), "status": cur_status, "error": f"Cannot cancel {cur_status} order"}
            conn.execute(
                "UPDATE shadow_orders SET status = 'CANCELLED', reject_reason = 'Cancelled by bot', settled_at = ? WHERE order_id = ?",
                (_now_iso_bjt(), int(order_id)),
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
    finally:
        conn.close()
    return {"ok": True, "order_id": int(order_id), "status": "CANCELLED", "idempotent": False}


def get_orders(
    shadow_db: Path,
    bot_id: str,
    *,
    status: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    """Query recent orders for a bot."""
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect()) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM shadow_orders WHERE track = ? AND arm_id = ? AND status = ? ORDER BY trade_date DESC, order_id DESC LIMIT ?",
                (track, arm_id, str(status).strip().upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM shadow_orders WHERE track = ? AND arm_id = ? ORDER BY trade_date DESC, order_id DESC LIMIT ?",
                (track, arm_id, int(limit)),
            ).fetchall()
    return {"ok": True, "bot_id": arm_id, "track": track, "orders": [dict(r) for r in rows]}


def _finite_pnl(raw: Any) -> float:
    try:
        val = float(raw if raw is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return val if val == val and abs(val) != float("inf") else 0.0


def _calc_trade_metrics(trades: Sequence[sqlite3.Row]) -> Tuple[int, float, Optional[float], float]:
    pnls = [_finite_pnl(t["net_pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p < 0]
    total = len(pnls)
    win_rate = round(len(wins) / total, 4) if total else 0.0
    gross_win, gross_loss = sum(wins), sum(losses)
    pf_val = round(gross_win / gross_loss, 4) if gross_loss > 0 else None
    return total, win_rate, pf_val, round(sum(pnls), 2)


def get_bot_performance(shadow_db: Path, bot_id: str, *, lake_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compute realized PnL, win rate, profit factor, fees, NAV history, and RSI telemetry."""
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    ledger = ShadowLedger(shadow_db, lake_dir=lake_dir)
    with closing(ledger._connect()) as conn:
        arm = conn.execute("SELECT * FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)).fetchone()
        if arm is None:
            raise KeyError(f"Unknown bot: {track}:{arm_id}")
        trades = conn.execute("SELECT * FROM shadow_realized_trades WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC, trade_id ASC", (track, arm_id)).fetchall()
        navs = conn.execute("SELECT * FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC", (track, arm_id)).fetchall()
    total_trades, win_rate, profit_factor, net_realized = _calc_trade_metrics(trades)
    rsi_scoreboard = ledger.get_bot_rsi_scoreboard(track, arm_id)
    return {
        "ok": True, "bot_id": arm_id, "track": track, "initial_cash": float(arm["initial_cash"]),
        "cash_balance": float(arm["cash_balance"]), "total_fees": float(arm["total_fees"]),
        "total_dividend_tax": float(arm["total_dividend_tax"]), "closed_trades_count": total_trades,
        "win_rate": win_rate, "profit_factor": profit_factor, "net_realized_pnl": net_realized,
        "latest_nav": dict(navs[-1]) if navs else None, "nav_series": [dict(n) for n in navs],
        "rsi_scoreboard": rsi_scoreboard,
        "exit_efficiency": rsi_scoreboard.get("exit_efficiency") or {},
    }


def get_performance(shadow_db: Path, bot_id: str, *, lake_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Alias for `get_bot_performance` including the per-bot RSI scoreboard."""
    return get_bot_performance(shadow_db, bot_id, lake_dir=lake_dir)


_PLAYBOOK_SCHEMA_SQL = """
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


def read_playbook(shadow_db: Path, bot_id: str) -> Dict[str, Any]:
    """Read a bot's Tier-1 free-exploration strategy playbook (latest version)."""
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    with closing(ShadowLedger(shadow_db)._connect()) as conn:
        conn.executescript(_PLAYBOOK_SCHEMA_SQL)
        row = conn.execute(
            "SELECT model_name, latest_playbook_version, latest_playbook_md, updated_at "
            "FROM migrated_bots WHERE track = ? AND arm_id = ?",
            (track, arm_id),
        ).fetchone()
    if row is None:
        return {"ok": True, "bot_id": arm_id, "track": track, "version": 0, "content_md": "", "updated_at": ""}
    return {
        "ok": True, "bot_id": arm_id, "track": track,
        "model_name": str(row["model_name"]),
        "version": int(row["latest_playbook_version"] or 0),
        "content_md": str(row["latest_playbook_md"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def save_playbook(shadow_db: Path, bot_id: str, content_md: str) -> Dict[str, Any]:
    """Persist a new Tier-1 free-exploration playbook version (1..6000 chars) for a bot."""
    body = str(content_md or "").strip()
    if not body or len(body) > 6000:
        return {"ok": False, "error": "Playbook content_md must be 1..6000 chars"}
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    now_ts = _now_iso_bjt()
    ledger = ShadowLedger(shadow_db)
    conn = ledger._connect(immediate=True)
    try:
        conn.executescript(_PLAYBOOK_SCHEMA_SQL)
        conn.execute("BEGIN IMMEDIATE;")
        arm = conn.execute("SELECT cash_balance FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)).fetchone()
        if arm is None:
            conn.execute("ROLLBACK;")
            return {"ok": False, "error": f"Unknown bot: {track}:{arm_id}"}
        cur = conn.execute("SELECT COALESCE(MAX(version), 0) FROM migrated_playbooks WHERE track = ? AND arm_id = ?", (track, arm_id)).fetchone()
        next_ver = int(cur[0] or 0) + 1
        nav_row = conn.execute("SELECT total_equity FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date DESC LIMIT 1", (track, arm_id)).fetchone()
        nav_val = float(nav_row["total_equity"]) if nav_row is not None else float(arm["cash_balance"])
        conn.execute(
            "INSERT INTO migrated_playbooks (track, arm_id, version, content_md, nav_at_update, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (track, arm_id, next_ver, body, nav_val, now_ts),
        )
        conn.execute(
            """
            INSERT INTO migrated_bots (track, arm_id, source_track, model_name, thinking_level, status, latest_playbook_version, latest_playbook_md, updated_at)
            VALUES (?, ?, ?, ?, '', 'ACTIVE', ?, ?, ?)
            ON CONFLICT(track, arm_id) DO UPDATE SET
                latest_playbook_version = excluded.latest_playbook_version,
                latest_playbook_md = excluded.latest_playbook_md,
                updated_at = excluded.updated_at
            """,
            (track, arm_id, track, arm_id, next_ver, body, now_ts),
        )
        conn.execute("COMMIT;")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
    return {"ok": True, "bot_id": arm_id, "track": track, "version": next_ver, "nav_at_update": nav_val, "created_at": now_ts}


def _instrument_text(rec: Mapping[str, Any], col: str) -> str:
    raw = rec.get(col)
    return "" if raw is None else str(raw)


def _instr_lookup(lake_dir: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """code -> {name, industry} from dim_instrument (graceful empty when absent)."""
    frame = load_lake_instrument_frame(lake_dir)
    if frame is None or frame.empty:
        return {}
    name_col = "code_name" if "code_name" in frame.columns else "name"
    has_name = name_col in frame.columns
    out: Dict[str, Dict[str, str]] = {}
    for rec in frame.to_dict("records"):
        code = _instrument_text(rec, "code").strip().lower()
        if code:
            out[code] = {"name": _instrument_text(rec, name_col) if has_name else "",
                         "industry": _instrument_text(rec, "industry").strip()}
    return out


def _keyword_match_tokens(keyword: str) -> List[str]:
    """Expand a sector-style keyword via intel._SECTOR_KEYWORDS so policy news maps to tickers."""
    from tapelock.intel import _SECTOR_KEYWORDS  # local import avoids widening module import cost

    key = str(keyword or "").strip()
    if not key:
        return []
    tokens = {key}
    for sector, words in _SECTOR_KEYWORDS:
        if key in sector or any(key in w or w in key for w in words):
            tokens.update(words)
            tokens.add(sector)
    return sorted(tokens)


def _last_series_value(series: Optional[pd.Series], idx: int) -> Optional[float]:
    if series is None or len(series) == 0:
        return None
    try:
        val = series.iloc[idx]
    except IndexError:
        return None
    return float(val) if pd.notna(val) else None


def _numeric_series(grp: pd.DataFrame, col: str) -> pd.Series:
    if col not in grp.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(grp[col], errors="coerce").dropna()


def _prev_close_value(grp: pd.DataFrame, closes: pd.Series) -> float:
    last_prev = _last_series_value(_numeric_series(grp, "preclose"), -1)
    if last_prev is not None and last_prev > 0:
        return last_prev
    if len(closes) >= 2:
        return float(closes.iloc[-2])
    return float(closes.iloc[-1])


def _code_bar_summary(grp: pd.DataFrame) -> Optional[Dict[str, float]]:
    closes = _numeric_series(grp, "close")
    if closes.empty:
        return None
    prev_close = _prev_close_value(grp, closes)
    vols = _numeric_series(grp, "volume")
    amts = _numeric_series(grp, "amount")
    prior_vol = float(vols.iloc[:-1].tail(5).mean()) if len(vols) >= 2 else 0.0
    last_close = float(closes.iloc[-1])
    pct = (last_close / prev_close - 1.0) * 100.0 if prev_close > 0 else 0.0
    return {
        "trade_date": str(grp["trade_date"].iloc[-1])[:10], "close": last_close,
        "prev_close": prev_close, "pct_chg": pct,
        "avg_amount_5d": float(amts.tail(5).mean()) if len(amts) else 0.0,
        "vol_ratio": float(vols.iloc[-1]) / prior_vol if prior_vol > 0 else 0.0,
    }


def _latest_bar_summary(daily: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Per-code latest close, pct change and trailing 5-session average amount/volume."""
    out: Dict[str, Dict[str, float]] = {}
    for code, grp in daily.sort_values(["code", "trade_date"]).groupby("code"):
        summary = _code_bar_summary(grp)
        if summary is not None:
            out[str(code)] = summary
    return out


def _candidate_hit(code: str, info: Mapping[str, str], tokens: Sequence[str]) -> Optional[str]:
    haystack = f"{info.get('name', '')} {info.get('industry', '')} {code}".lower()
    return next((tok for tok in tokens if tok in haystack), None)


def _match_main_board_candidate(
    code: str, tokens: Sequence[str], instr: Mapping[str, Mapping[str, str]],
    bars: Mapping[str, Mapping[str, float]], min_amount: float,
) -> Optional[Dict[str, Any]]:
    try:
        canon = normalize_main_board_symbol(code)
    except ValueError:
        return None
    info = instr.get(code, {})
    hit = _candidate_hit(code, info, tokens)
    if tokens and hit is None:
        return None
    bar = bars.get(code, {})
    threshold = float(min_amount) if min_amount else 0.0
    avg_amount = float(bar.get("avg_amount_5d", 0.0))
    if avg_amount < threshold:
        return None
    matched = hit if hit is not None else "all"
    return {
        "symbol": canon, "name": info.get("name", ""), "industry": info.get("industry", ""),
        "close": bar.get("close"), "pct_chg": round(float(bar.get("pct_chg", 0.0)), 4),
        "avg_amount_5d": bar.get("avg_amount_5d"), "matched_on": matched,
    }


def find_main_board_stocks(
    shadow_db: Optional[Path],
    lake_dir: Optional[Path],
    keyword_or_industry: str,
    *,
    min_amount: float = 0.0,
    limit: int = 15,
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Event-to-ticker fast resolver: map a policy/sector keyword to liquid Main Board tickers."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    daily = load_lake_daily_frame(
        lake_dir, start_date=(datetime.fromisoformat(dt) - timedelta(days=60)).date().isoformat(), end_date=dt,
    )
    instr = _instr_lookup(lake_dir)
    if daily.empty and not instr:
        return {"ok": True, "trade_date": dt, "keyword": keyword_or_industry, "count": 0, "matches": [],
                "note": "LAKE_DATA_UNAVAILABLE"}
    bars = _latest_bar_summary(daily) if not daily.empty else {}
    tokens = [t.lower() for t in _keyword_match_tokens(keyword_or_industry)]
    matches = [m for code in sorted(set(bars) | set(instr))
               if (m := _match_main_board_candidate(code, tokens, instr, bars, min_amount)) is not None]
    matches.sort(key=lambda r: (-float(r.get("avg_amount_5d") or 0.0), r["symbol"]))
    return {"ok": True, "trade_date": dt, "keyword": keyword_or_industry,
            "count": len(matches), "matches": matches[: max(1, int(limit))]}


def scan_intraday_movers(
    lake_dir: Optional[Path],
    *,
    min_pct: float = 2.0,
    max_pct: float = 9.8,
    min_vol_ratio: float = 1.5,
    limit: int = 15,
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Full Main Board scanner: unusual volume surges inside a price-change band."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    daily = load_lake_daily_frame(
        lake_dir, start_date=(datetime.fromisoformat(dt) - timedelta(days=45)).date().isoformat(), end_date=dt,
    )
    if daily.empty:
        return {"ok": True, "trade_date": dt, "count": 0, "movers": [], "note": "LAKE_DATA_UNAVAILABLE"}
    bars = _latest_bar_summary(daily)
    instr = _instr_lookup(lake_dir)
    movers: List[Dict[str, Any]] = []
    for code, bar in bars.items():
        if not is_main_board_stock(code):
            continue
        pct, vr = float(bar["pct_chg"]), float(bar["vol_ratio"])
        if not (float(min_pct) <= pct <= float(max_pct)) or vr < float(min_vol_ratio):
            continue
        movers.append({
            "symbol": code, "name": instr.get(code, {}).get("name", ""),
            "pct_chg": round(pct, 4), "vol_ratio": round(vr, 4),
            "close": bar["close"], "avg_amount_5d": bar["avg_amount_5d"],
        })
    movers.sort(key=lambda r: (-r["vol_ratio"], r["symbol"]))
    return {"ok": True, "trade_date": dt, "count": len(movers), "movers": movers[: max(1, int(limit))]}


def _coerce_symbols_arg(symbols: Any) -> List[str]:
    """Accept a JSON array string, CSV string, or sequence of symbols."""
    if symbols is None:
        return []
    if isinstance(symbols, str):
        raw = symbols.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, (list, tuple)):
                return [str(s).strip() for s in parsed if str(s).strip()]
        return [s.strip() for s in re.split(r"[,\s;]+", raw) if s.strip()]
    if isinstance(symbols, (list, tuple, set)):
        return [str(s).strip() for s in symbols if str(s).strip()]
    return [str(symbols).strip()] if str(symbols).strip() else []


def create_trader_mcp_server(
    shadow_db: Path,
    *,
    intel_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    locked_bot_id: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> Any:
    """Create a FastMCP stdio/SSE server exposing TapeLock AI Trader tools."""
    from mcp.server.fastmcp import FastMCP  # type: ignore

    mcp = FastMCP("tapelock-trader", host=host, port=port)
    _register_trader_tools(mcp, shadow_db, intel_db, lake_dir, locked_bot_id)
    return mcp


def _register_trader_tools(
    mcp: Any, shadow_db: Path, intel_db: Optional[Path], lake_dir: Optional[Path], locked_bot_id: Optional[str],
) -> None:
    """Register every TapeLock trader tool with typed signatures (FastMCP derives a schema)."""

    def _bot(bot_id: str) -> str:
        return locked_bot_id or bot_id

    _register_read_tools(mcp, shadow_db, intel_db, lake_dir, _bot)
    _register_scanner_tools(mcp, shadow_db, lake_dir)
    _register_write_tools(mcp, shadow_db, _bot)


def _register_read_tools(
    mcp: Any, shadow_db: Path, intel_db: Optional[Path], lake_dir: Optional[Path], _bot: Callable[[str], str],
) -> None:
    """Read-only trader tools (playbooks, portfolio, quotes, intel, orders, performance)."""

    @mcp.tool(name="read_playbook")
    def read_playbook_tool(bot_id: str = "") -> Dict[str, Any]:
        """Read the active playbook for a bot."""
        return read_playbook(shadow_db, _bot(bot_id))

    @mcp.tool(name="save_playbook")
    def save_playbook_tool(bot_id: str = "", content_md: str = "") -> Dict[str, Any]:
        """Persist a new playbook version for a bot."""
        return save_playbook(shadow_db, _bot(bot_id), content_md)

    @mcp.tool(name="get_portfolio")
    def get_portfolio_tool(bot_id: str = "", trade_date: str = "") -> Dict[str, Any]:
        """Return cash, positions, NAV and the read-only risk_xray for a bot."""
        return get_portfolio(shadow_db, _bot(bot_id), trade_date=trade_date or None, lake_dir=lake_dir)

    @mcp.tool(name="get_live_quotes")
    def get_live_quotes_tool(
        symbols: Union[str, Sequence[str], None] = None, trade_date: str = "",
    ) -> Dict[str, Any]:
        """Fetch live Tencent quotes with bitemporal price limits (CSV, JSON array, or list)."""
        return get_live_quotes(_coerce_symbols_arg(symbols), trade_date=trade_date or None)

    @mcp.tool(name="get_intel_briefing")
    def get_intel_briefing_tool(trade_date: str = "", limit: int = 15) -> Dict[str, Any]:
        """Return CCTV briefings, macro flashes, breadth, CNINFO events and anti-playbook."""
        return get_intel_briefing(
            intel_db or shadow_db, trade_date=trade_date or None, limit=int(limit), lake_dir=lake_dir,
        )

    @mcp.tool(name="cancel_order")
    def cancel_order_tool(order_id: int, bot_id: str = "") -> Dict[str, Any]:
        """Cancel a still-pending order."""
        return cancel_order(shadow_db, _bot(bot_id), int(order_id))

    @mcp.tool(name="get_orders")
    def get_orders_tool(bot_id: str = "", status: str = "", limit: int = 50) -> Dict[str, Any]:
        """List orders for a bot, optionally filtered by status."""
        return get_orders(shadow_db, _bot(bot_id), status=status or None, limit=int(limit))

    @mcp.tool(name="get_bot_performance")
    def get_bot_performance_tool(bot_id: str = "") -> Dict[str, Any]:
        """Return realised/unrealised PnL, trade stats, RSI scoreboard, and exit efficiency."""
        return get_bot_performance(shadow_db, _bot(bot_id), lake_dir=lake_dir)

    @mcp.tool(name="get_performance")
    def get_performance_tool(bot_id: str = "") -> Dict[str, Any]:
        """Alias of get_bot_performance: PnL, trade stats, per-rule RSI scoreboard, exit efficiency."""
        return get_bot_performance(shadow_db, _bot(bot_id), lake_dir=lake_dir)


def _register_scanner_tools(mcp: Any, shadow_db: Path, lake_dir: Optional[Path]) -> None:
    """Event-to-ticker and volume-surge scanners (read-only, lake backed)."""

    @mcp.tool(name="find_main_board_stocks")
    def find_main_board_stocks_tool(
        keyword_or_industry: str = "", min_amount: float = 0.0, limit: int = 15,
    ) -> Dict[str, Any]:
        """Map a policy/sector keyword to liquid Main Board 60xxxx/00xxxx tickers in one call."""
        return find_main_board_stocks(
            shadow_db, lake_dir, keyword_or_industry, min_amount=min_amount, limit=limit,
        )

    @mcp.tool(name="scan_intraday_movers")
    def scan_intraday_movers_tool(
        min_pct: float = 2.0, max_pct: float = 9.8, min_vol_ratio: float = 1.5, limit: int = 15,
    ) -> Dict[str, Any]:
        """Scan Main Board quotes for unusual volume surges inside a price-change band."""
        return scan_intraday_movers(
            lake_dir, min_pct=min_pct, max_pct=max_pct, min_vol_ratio=min_vol_ratio, limit=limit,
        )


def _register_write_tools(mcp: Any, shadow_db: Path, _bot: Callable[[str], str]) -> None:
    """Order-submission tool (P0 physics pre-checks into the shadow ledger)."""

    @mcp.tool(name="submit_order")
    def submit_order_tool(
        bot_id: str = "", symbol: str = "", side: str = "", qty: int = 0,
        order_type: str = "MARKET", trade_date: str = "", cond_low: Optional[float] = None,
        cond_high: Optional[float] = None, reason: str = "", invalidation_rule: str = "",
        rule_id: str = "", logic_type: str = "", trail_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Submit an order through the P0 physics pre-checks into the shadow ledger."""
        return submit_order(
            shadow_db, _bot(bot_id), symbol, side, int(qty), order_type=order_type,
            trade_date=trade_date or None, cond_low=cond_low, cond_high=cond_high,
            reason=reason, invalidation_rule=invalidation_rule,
            rule_id=rule_id, logic_type=logic_type, trail_pct=trail_pct,
        )


def run_trader_mcp(
    *,
    shadow_db: Path,
    intel_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    bot_id: Optional[str] = None,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the TapeLock AI Trader FastMCP server."""
    server = create_trader_mcp_server(
        shadow_db,
        intel_db=intel_db,
        lake_dir=lake_dir,
        locked_bot_id=bot_id,
        host=host,
        port=port,
    )
    server.run(transport=transport)


def main() -> None:
    parser = argparse.ArgumentParser(description="TapeLock AI Trader MCP Server")
    parser.add_argument("--shadow-db", type=Path, default=Path(r"D:\Orca\tapelock\data\shadow.db"))
    parser.add_argument("--intel-db", type=Path, default=None)
    parser.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    parser.add_argument("--bot-id", type=str, default=None)
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_trader_mcp(
        shadow_db=args.shadow_db,
        intel_db=args.intel_db,
        lake_dir=args.lake_dir,
        bot_id=args.bot_id,
        transport=args.transport,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
