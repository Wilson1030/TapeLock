"""AI Trader tool suite and optional FastMCP server backed by TapeLock P0 physics and ShadowLedger."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import duckdb

from tapelock.engine import apply_fill, try_match, unlock_t1_positions
from tapelock.intel import load_intel_snapshot
from tapelock.models import MatchDecision, OrderRequest, PortfolioState, QuoteBar
from tapelock.rules import (
    calc_fee,
    get_price_limits,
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

_VALID_ORDER_TYPES = frozenset({"MARKET", "LIMIT", "RANGE", "OPEN_RANGE", "PRICE_BELOW", "PRICE_ABOVE", "CLOSING_AUCTION"})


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


def get_portfolio(
    shadow_db: Path,
    bot_id: str,
    *,
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Query portfolio cash, T+1 unlocked positions, pending orders, and latest NAV."""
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
        positions_out: List[Dict[str, Any]] = []
        for sym, pos in sorted(pf.positions.items()):
            positions_out.append(
                {
                    "symbol": sym,
                    "total_qty": pos.total_qty,
                    "sellable_qty": pos.sellable_qty,
                    "avg_cost": float(pos.avg_cost),
                    "sell_only_legacy": _is_sell_only_legacy(conn, track, arm_id, sym),
                    "lots": [
                        {
                            "qty": lot.qty,
                            "cost_price": float(lot.cost_price),
                            "buy_date": lot.buy_date,
                            "unlock_after_date": lot.unlock_after_date,
                        }
                        for lot in pos.lots
                    ],
                }
            )
    avail = max(Decimal("0.00"), q2(pf.cash_balance - reserved))
    return {
        "ok": True,
        "bot_id": arm_id,
        "track": track,
        "trade_date": dt,
        "cash_balance": float(pf.cash_balance),
        "reserved_cash": float(reserved),
        "available_cash": float(avail),
        "initial_cash": float(pf.initial_cash),
        "total_fees": float(pf.total_fees),
        "total_dividend_tax": float(pf.total_dividend_tax),
        "positions": positions_out,
        "pending_orders": [dict(r) for r in pending_rows],
        "latest_nav": dict(latest_nav) if latest_nav is not None else None,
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


def _load_cninfo_events_ro(lake_dir: Optional[Path], trade_date: str, limit: int) -> List[Dict[str, Any]]:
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
        rows = con.execute(
            """
            SELECT code, title, event_type, direction, CAST(ann_date AS VARCHAR), CAST(effective_trade_date AS VARCHAR)
            FROM fact_cninfo_events
            WHERE CAST(effective_trade_date AS VARCHAR) <= ?
            ORDER BY ann_date DESC, code ASC
            LIMIT ?
            """,
            [trade_date, int(limit)],
        ).fetchall()
        return [
            {
                "symbol": str(r[0]),
                "title": str(r[1]),
                "event_type": str(r[2]),
                "direction": float(r[3] or 0.0),
                "ann_date": str(r[4]),
                "effective_trade_date": str(r[5]),
            }
            for r in rows
        ]
    except Exception:
        return []
    finally:
        if con is not None:
            con.close()


def get_intel_briefing(
    intel_db: Optional[Path],
    *,
    trade_date: Optional[str] = None,
    limit: int = 15,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read cached CCTV briefings, macro flashes, market breadth, and CNINFO events read-only."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    snap = load_intel_snapshot(intel_db, trade_date=dt, limit=limit)
    cninfo = _load_cninfo_events_ro(lake_dir, dt, limit)
    return {
        "ok": True,
        "trade_date": dt,
        "connected": snap["connected"],
        "news_briefing": snap["news_briefing"],
        "macro_flashes": snap["macro_flashes"],
        "market_pulse": snap["market_pulse"],
        "audit_reviews": snap["audit_reviews"],
        "cninfo_events": cninfo,
    }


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


def _validate_order_shape(
    side: str,
    order_type: str,
    qty: int,
    cond_low: Optional[Decimal],
    cond_high: Optional[Decimal],
    pf: PortfolioState,
    canon_sym: str,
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
    est_total = est_amt + calc_fee(est_amt, "BUY", include_transfer_fee=ledger.include_transfer_fee)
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
) -> Tuple[Optional[str], Optional[PortfolioState], Optional[str]]:
    canon_sym, arm_err = _validate_arm_and_symbol(conn, track, arm_id, symbol, side_u)
    if arm_err is not None or canon_sym is None:
        return None, None, arm_err
    pf = unlock_t1_positions(ledger._load_portfolio(conn, track, arm_id), dt)
    if (shape_err := _validate_order_shape(side_u, otype_u, qty_i, c_low, c_high, pf, canon_sym)) is not None:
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
) -> MatchDecision:
    qb = _coerce_quote_bar(canon_sym, quote, dt)
    req = OrderRequest(
        order_id=oid, bot_id=pf.bot_id, trade_date=dt, symbol=canon_sym, side=side_u,
        order_type=otype_u, qty=qty_i, cond_low=c_low, cond_high=c_high,
        reason=str(reason or ""), invalidation_rule=str(invalidation_rule or ""),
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
) -> Tuple[int, Optional[MatchDecision]]:
    cur = conn.execute(
        """
        INSERT INTO shadow_orders (
            trade_date, track, arm_id, symbol, side, order_type, qty,
            expected_price, cond_low, cond_high, status, reason, submitted_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
        """,
        (
            dt, track, arm_id, canon_sym, side_u, otype_u, qty_i,
            float(exp_px) if exp_px is not None else None,
            float(c_low) if c_low is not None else None,
            float(c_high) if c_high is not None else None,
            str(reason or ""), now_ts,
        ),
    )
    oid = int(cur.lastrowid)
    if not (execute_now and quote is not None):
        return oid, None
    decision = _match_and_persist_order_tx(
        conn, ledger, oid, track, arm_id, dt, canon_sym, pf, side_u, otype_u,
        qty_i, c_low, c_high, exp_px, reason, invalidation_rule, quote, now_ts,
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
) -> Dict[str, Any]:
    conn = ledger._connect(immediate=True)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        canon_sym, pf, err = _precheck_order_tx(conn, ledger, track, arm_id, dt, symbol, side_u, otype_u, qty_i, c_low, c_high, exp_px, execute_now, quote=quote)
        if err is not None or canon_sym is None or pf is None:
            conn.execute("ROLLBACK;")
            return {"ok": False, "status": "REJECTED", "reject_reason": err or "INVALID_ORDER"}
        oid, decision = _insert_and_maybe_match_tx(conn, ledger, track, arm_id, dt, canon_sym, pf, side_u, otype_u, qty_i, c_low, c_high, exp_px, reason, invalidation_rule, quote, execute_now, _now_iso_bjt())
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
) -> Dict[str, Any]:
    """Validate and submit/match a Main-Board order strictly via P0 engine.try_match (zero arbitrary dogmas)."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    c_low = to_decimal(cond_low) if cond_low is not None else None
    c_high = to_decimal(cond_high) if cond_high is not None else None
    exp_px = to_decimal(expected_price) if expected_price is not None else None
    return _execute_submit_tx(
        ShadowLedger(shadow_db), track, arm_id, dt, symbol,
        str(side or "").strip().upper(), str(order_type or "MARKET").strip().upper(), int(qty),
        c_low, c_high, exp_px, reason, invalidation_rule, quote, execute_now,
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


def _calc_trade_metrics(trades: Sequence[sqlite3.Row]) -> Tuple[int, float, Optional[float], float]:
    pnls = [float(t["net_pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p < 0]
    total = len(pnls)
    win_rate = round(len(wins) / total, 4) if total else 0.0
    gross_win, gross_loss = sum(wins), sum(losses)
    pf_val = round(gross_win / gross_loss, 4) if gross_loss > 0 else None
    return total, win_rate, pf_val, round(sum(pnls), 2)


def get_bot_performance(shadow_db: Path, bot_id: str) -> Dict[str, Any]:
    """Compute realized PnL, win rate, profit factor, fees, and NAV history for a bot."""
    track, arm_id = resolve_bot_track_arm(shadow_db, bot_id)
    with closing(ShadowLedger(shadow_db)._connect()) as conn:
        arm = conn.execute("SELECT * FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)).fetchone()
        if arm is None:
            raise KeyError(f"Unknown bot: {track}:{arm_id}")
        trades = conn.execute("SELECT * FROM shadow_realized_trades WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC, trade_id ASC", (track, arm_id)).fetchall()
        navs = conn.execute("SELECT * FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC", (track, arm_id)).fetchall()
    total_trades, win_rate, profit_factor, net_realized = _calc_trade_metrics(trades)
    return {
        "ok": True, "bot_id": arm_id, "track": track, "initial_cash": float(arm["initial_cash"]),
        "cash_balance": float(arm["cash_balance"]), "total_fees": float(arm["total_fees"]),
        "total_dividend_tax": float(arm["total_dividend_tax"]), "closed_trades_count": total_trades,
        "win_rate": win_rate, "profit_factor": profit_factor, "net_realized_pnl": net_realized,
        "latest_nav": dict(navs[-1]) if navs else None, "nav_series": [dict(n) for n in navs],
    }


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

    def _bot(bot_id: str) -> str:
        return locked_bot_id or bot_id

    mcp.tool(name="read_playbook")(lambda bot_id="": read_playbook(shadow_db, _bot(bot_id)))
    mcp.tool(name="save_playbook")(lambda bot_id="", content_md="": save_playbook(shadow_db, _bot(bot_id), content_md))
    mcp.tool(name="get_portfolio")(lambda bot_id="", trade_date="": get_portfolio(shadow_db, _bot(bot_id), trade_date=trade_date or None))
    mcp.tool(name="get_live_quotes")(lambda symbols, trade_date="": get_live_quotes(symbols, trade_date=trade_date or None))
    mcp.tool(name="get_intel_briefing")(lambda trade_date="", limit=15: get_intel_briefing(intel_db or shadow_db, trade_date=trade_date or None, limit=limit, lake_dir=lake_dir))
    mcp.tool(name="submit_order")(
        lambda bot_id="", symbol="", side="", qty=0, order_type="MARKET", trade_date="", cond_low=None, cond_high=None, reason="", invalidation_rule="": submit_order(
            shadow_db, _bot(bot_id), symbol, side, qty, order_type=order_type, trade_date=trade_date or None,
            cond_low=cond_low, cond_high=cond_high, reason=reason, invalidation_rule=invalidation_rule,
        )
    )
    mcp.tool(name="cancel_order")(lambda order_id, bot_id="": cancel_order(shadow_db, _bot(bot_id), order_id))
    mcp.tool(name="get_orders")(lambda bot_id="", status="", limit=50: get_orders(shadow_db, _bot(bot_id), status=status or None, limit=limit))
    mcp.tool(name="get_bot_performance")(lambda bot_id="": get_bot_performance(shadow_db, _bot(bot_id)))
    return mcp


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
    parser.add_argument("--lake-dir", type=Path, default=None)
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
