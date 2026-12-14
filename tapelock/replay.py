"""Read-only tick-covered replay parity verifier for ashare_sim."""  # CHANGED

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from tapelock.engine import (
    DEFAULT_SLIPPAGE_RATE,
    _is_opening_ts,  # CHANGED
    match_batch,
    settle_eod_nav,
    unlock_t1_positions,
)
from tapelock.models import OrderRequest, PortfolioState, QuoteBar
from tapelock.rules import normalize_main_board_symbol, q2, to_decimal

DEFAULT_ASHARE_SIM_DB = Path(r"D:\Orca\ashare_sim\data\sim_trading.db")
DEFAULT_ARCHIVE_DIR = Path(r"D:\Orca\ashare_sim\data\archive")


@dataclass
class DaySourceCoverage:
    """Market-quote source availability for a single replayed trading date."""

    trade_date: str
    source_mode: str  # CHANGED: quote_ticks | archive_snapshot | eod_prices_only | unverified_no_source_ticks
    quote_ticks_count: int
    archive_snapshot_count: int
    eod_prices_count: int


@dataclass
class BotDayParity:
    """Parity comparison for a single (trade_date, bot_id) row."""

    trade_date: str
    bot_id: str
    replayed_equity: Decimal
    live_equity: Decimal
    diff_rmb: Decimal
    abs_bps: Decimal
    replayed_cash: Decimal
    live_cash: Optional[Decimal]
    settle_quality: str
    source_mode: str


@dataclass
class ReplayReport:
    """Aggregate report of the read-only replay parity check."""

    trade_dates: List[str]
    bot_ids: List[str]
    rows: List[BotDayParity] = field(default_factory=list)
    source_coverage: Dict[str, DaySourceCoverage] = field(default_factory=dict)
    max_abs_bps: Decimal = Decimal("0.0000")
    mean_abs_bps: Decimal = Decimal("0.0000")
    tick_covered_max_abs_bps: Decimal = Decimal("0.0000")
    total_orders: int = 0
    replayed_fills: int = 0
    live_fills: int = 0
    fill_count_diffs: List[str] = field(default_factory=list)


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Replay database not found: {resolved}")
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _normalize_bjt_ts(ts: Optional[str]) -> str:
    if not ts:
        return ""
    s = str(ts).strip()
    return f"{s}+08:00" if (len(s) == 19 and "+" not in s and "Z" not in s) else s


def _extract_cancel_ts(reject_reason: str) -> Optional[str]:
    prefix = "Cancelled by bot at "
    if prefix in reject_reason:
        return _normalize_bjt_ts(reject_reason.split(prefix, 1)[1].strip())
    return None


def _is_closing_ts(ts: str) -> bool:
    return len(ts) >= 19 and ("14:57:00" <= ts[11:19] <= "15:00:00")


def _snapshot_item_to_tick(item: Dict[str, Any], ts: str) -> Optional[Dict[str, Any]]:
    sym = str(item.get("symbol", "")).strip()
    px = item.get("price")
    if not sym or px is None or float(px) <= 0:
        return None
    return {
        "ts": ts,
        "symbol": sym,
        "open": item.get("open") or px,
        "price": px,
        "prev_close": item.get("prev_close") or px,
        "is_suspended": 0,
    }


def _load_archive_snapshot_ticks(
    archive_dir: Optional[Path], dt: str
) -> Dict[str, List[Dict[str, Any]]]:
    snap_path = (Path(archive_dir) / dt / "main_board_snapshot.json.gz") if archive_dir else None
    if snap_path is None or not snap_path.exists():
        return {}
    with gzip.open(snap_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    ts = _normalize_bjt_ts(data.get("updated_at")) or f"{dt}T15:00:00+08:00"
    ticks = [t for item in (data.get("stocks") or []) if (t := _snapshot_item_to_tick(item, ts)) is not None]
    return {ts: ticks} if ticks else {}


def _build_eod_fallback_ticks(dt: str, eod_prices: Dict[str, Decimal]) -> Dict[str, List[Dict[str, Any]]]:
    if not eod_prices:
        return {}
    ts = f"{dt}T15:00:00+08:00"
    return {
        ts: [
            {"ts": ts, "symbol": sym, "open": px, "price": px, "prev_close": px, "is_suspended": 0}
            for sym, px in sorted(eod_prices.items())
        ]
    }


def _load_day_ticks(
    conn: sqlite3.Connection,
    dt: str,
    eod_prices: Dict[str, Decimal],
    archive_dir: Optional[Path],
) -> Tuple[Dict[str, List[Dict[str, Any]]], DaySourceCoverage]:
    """Load source market quotes strictly from quote_ticks, archive snapshot, or eod_prices."""
    tick_rows = conn.execute(
        "SELECT ts, symbol, open, price, prev_close, is_suspended "
        "FROM quote_ticks WHERE trade_date = ? ORDER BY ts ASC, id ASC",
        (dt,),
    ).fetchall()
    if tick_rows:
        by_ts: Dict[str, List[Dict[str, Any]]] = {}
        for tr in tick_rows:
            ts = _normalize_bjt_ts(tr["ts"])
            by_ts.setdefault(ts, []).append({
                "ts": ts, "symbol": str(tr["symbol"]), "open": tr["open"],
                "price": tr["price"], "prev_close": tr["prev_close"], "is_suspended": tr["is_suspended"],
            })
        return by_ts, DaySourceCoverage(dt, "quote_ticks", len(tick_rows), 0, len(eod_prices))

    arch_ticks = _load_archive_snapshot_ticks(archive_dir, dt)
    if arch_ticks:
        snap_cnt = sum(len(v) for v in arch_ticks.values())
        return arch_ticks, DaySourceCoverage(dt, "archive_snapshot", 0, snap_cnt, len(eod_prices))

    return _build_eod_fallback_ticks(dt, eod_prices), DaySourceCoverage(dt, "eod_prices_only", 0, 0, len(eod_prices))


def _build_quotes_map(dt: str, raw_ticks: List[Dict[str, Any]], is_open_tick: bool) -> Dict[str, QuoteBar]:
    quotes_map: Dict[str, QuoteBar] = {}
    for t in raw_ticks:
        canon = normalize_main_board_symbol(t["symbol"])
        ts = str(t["ts"])
        price_dec = to_decimal(0 if t["price"] is None else t["price"])
        closing = _is_closing_ts(ts)
        quotes_map[canon] = QuoteBar(
            symbol=canon,
            trade_date=dt,
            open=to_decimal(0 if t["open"] is None else t["open"]),
            price=price_dec,
            prev_close=to_decimal(0 if t["prev_close"] is None else t["prev_close"]),
            close=price_dec if closing else None,
            is_suspended=bool(t["is_suspended"]),
            is_open_tick=is_open_tick,
            is_closing_auction=closing,
            ts=ts,
        )
    return quotes_map


def _to_order_request(o: sqlite3.Row, dt: str, created_ts: str) -> OrderRequest:
    return OrderRequest(
        order_id=int(o["order_id"]),
        bot_id=str(o["bot_id"]),
        trade_date=dt,
        symbol=normalize_main_board_symbol(str(o["symbol"])),
        side=str(o["side"]).upper(),
        order_type=str(o["order_type"]).upper(),
        qty=int(o["qty"]),
        cond_low=to_decimal(o["cond_low"]) if o["cond_low"] is not None else None,
        cond_high=to_decimal(o["cond_high"]) if o["cond_high"] is not None else None,
        status="PENDING",
        reason=str(o["reason"] or ""),
        invalidation_rule=str(o["invalidation_rule"] or ""),
        created_at=created_ts,
    )


def _active_orders_at_ts(
    day_orders: List[sqlite3.Row],
    order_states: Dict[int, str],
    order_meta: Dict[int, Tuple[str, Optional[str]]],
    dt: str,
    ts: str,
) -> Dict[str, List[OrderRequest]]:
    pending_by_bot: Dict[str, List[OrderRequest]] = {}
    for o in day_orders:
        oid = int(o["order_id"])
        if order_states[oid] != "PENDING":
            continue
        created_ts, cancel_ts = order_meta[oid]
        if created_ts and ts < created_ts:
            continue
        if cancel_ts and ts >= cancel_ts:
            order_states[oid] = "CANCELLED"
            continue
        pending_by_bot.setdefault(str(o["bot_id"]), []).append(_to_order_request(o, dt, created_ts))
    return pending_by_bot


def _process_day_ticks(
    dt: str,
    day_orders: List[sqlite3.Row],
    order_states: Dict[int, str],
    order_meta: Dict[int, Tuple[str, Optional[str]]],
    ticks_by_ts: Dict[str, List[Dict[str, Any]]],
    has_real_ticks: bool,
    portfolios: Dict[str, PortfolioState],
    slippage_rate: Decimal,
) -> int:
    sorted_ts = sorted(ticks_by_ts.keys())
    first_ts = sorted_ts[0] if (sorted_ts and has_real_ticks) else None
    day_fills = 0
    for ts in sorted_ts:
        quotes_map = _build_quotes_map(dt, ticks_by_ts[ts], is_open_tick=(ts == first_ts and _is_opening_ts(ts)))  # CHANGED
        pending_by_bot = _active_orders_at_ts(day_orders, order_states, order_meta, dt, ts)
        for bot_id, bot_orders in pending_by_bot.items():
            portfolios[bot_id], decisions = match_batch(
                bot_orders, quotes_map, portfolios[bot_id], dt, slippage_rate=slippage_rate
            )
            for dec in decisions:
                if dec.status in ("FILLED", "REJECTED", "EXPIRED"):
                    order_states[dec.order_id] = dec.status
                day_fills += 1 if dec.status == "FILLED" else 0
    return day_fills


def _settle_day_parity(
    dt: str,
    source_mode: str,
    portfolios: Dict[str, PortfolioState],
    eod_prices: Dict[str, Decimal],
    live_nav_rows: Dict[Tuple[str, str], Decimal],
    live_cash_rows: Dict[Tuple[str, str], Decimal],
) -> List[BotDayParity]:
    rows: List[BotDayParity] = []
    for bot_id in sorted(portfolios.keys()):
        nav = settle_eod_nav(portfolios[bot_id], dt, eod_prices)
        assert nav.total_equity is not None
        live_eq = live_nav_rows[(dt, bot_id)]
        abs_bps = (
            (abs(nav.total_equity - live_eq) / live_eq * Decimal("10000")).quantize(
                Decimal("0.0001"), rounding=ROUND_HALF_UP
            )
            if live_eq > Decimal("0")
            else Decimal("0.0000")
        )
        rows.append(
            BotDayParity(
                trade_date=dt,
                bot_id=bot_id,
                replayed_equity=nav.total_equity,
                live_equity=live_eq,
                diff_rmb=q2(nav.total_equity - live_eq),
                abs_bps=abs_bps,
                replayed_cash=nav.cash_balance,
                live_cash=live_cash_rows.get((dt, bot_id)),
                settle_quality=nav.settle_quality,
                source_mode=source_mode,
            )
        )
    return rows


def _replay_single_day(
    conn: sqlite3.Connection,
    dt: str,
    day_orders: List[sqlite3.Row],
    portfolios: Dict[str, PortfolioState],
    live_nav_rows: Dict[Tuple[str, str], Decimal],
    live_cash_rows: Dict[Tuple[str, str], Decimal],
    slippage_rate: Decimal,
    archive_dir: Optional[Path],
) -> Tuple[List[BotDayParity], DaySourceCoverage, int, List[str]]:
    for bot_id in portfolios:
        portfolios[bot_id] = unlock_t1_positions(portfolios[bot_id], dt)

    order_states = {int(o["order_id"]): "PENDING" for o in day_orders}
    order_meta = {
        int(o["order_id"]): (
            _normalize_bjt_ts(o["created_at"]),
            _extract_cancel_ts(str(o["reject_reason"] or "")) if o["status"] == "CANCELLED" else None,
        )
        for o in day_orders
    }
    eod_rows = conn.execute("SELECT symbol, close_price FROM eod_prices WHERE trade_date = ?", (dt,)).fetchall()
    eod_prices = {str(r["symbol"]): to_decimal(r["close_price"]) for r in eod_rows}
    ticks_by_ts, coverage = _load_day_ticks(conn, dt, eod_prices, archive_dir)
    day_fills = _process_day_ticks(
        dt, day_orders, order_states, order_meta, ticks_by_ts,
        coverage.source_mode == "quote_ticks", portfolios, slippage_rate,
    )
    fill_diffs = [
        f"order {o['order_id']} ({dt}): live={o['status']} replayed={order_states[int(o['order_id'])]}"
        for o in day_orders
        if (o["status"] == "FILLED") != (order_states[int(o['order_id'])] == "FILLED")
    ]
    day_parity = _settle_day_parity(dt, coverage.source_mode, portfolios, eod_prices, live_nav_rows, live_cash_rows)
    return day_parity, coverage, day_fills, fill_diffs


def _load_replay_inputs(
    conn: sqlite3.Connection,
) -> Tuple[List[str], List[sqlite3.Row], Dict[str, PortfolioState], Dict[Tuple[str, str], Decimal], Dict[Tuple[str, str], Decimal]]:
    bots_rows = conn.execute("SELECT bot_id, initial_cash FROM bots WHERE status='ACTIVE' ORDER BY bot_id").fetchall()
    trade_dates = [str(r[0]) for r in conn.execute("SELECT DISTINCT trade_date FROM daily_nav ORDER BY trade_date ASC").fetchall()]
    all_orders = conn.execute("SELECT * FROM orders ORDER BY trade_date ASC, order_id ASC").fetchall()
    live_nav = {(str(r[0]), str(r[1])): to_decimal(r[2]) for r in conn.execute("SELECT trade_date, bot_id, total_equity FROM daily_nav").fetchall()}
    live_cash = {(str(r[0]), str(r[1])): to_decimal(r[2]) for r in conn.execute("SELECT trade_date, bot_id, cash_balance FROM daily_equity_breakdown").fetchall()}
    portfolios = {
        str(b["bot_id"]): PortfolioState(str(b["bot_id"]), q2(b["initial_cash"]), q2(b["initial_cash"]))
        for b in bots_rows
    }
    return trade_dates, all_orders, portfolios, live_nav, live_cash


def _seed_prior_state(
    conn: sqlite3.Connection,
    portfolios: Dict[str, PortfolioState],
    start_date: str,
) -> None:
    """Bootstrap portfolio cash and lots from settled orders strictly before start_date."""
    prior_orders = conn.execute(
        "SELECT order_id, trade_date, bot_id, symbol, side, qty, exec_price, fee "
        "FROM orders WHERE status='FILLED' AND trade_date < ? ORDER BY trade_date ASC, order_id ASC",
        (start_date,),
    ).fetchall()
    from tapelock.engine import apply_fill
    from tapelock.models import MatchDecision

    last_dt = ""
    for o in prior_orders:
        dt = str(o["trade_date"])
        if dt != last_dt:
            for bid in portfolios:
                portfolios[bid] = unlock_t1_positions(portfolios[bid], dt)
            last_dt = dt
        bid = str(o["bot_id"])
        if bid not in portfolios:
            continue
        px = to_decimal(o["exec_price"])
        qty = int(o["qty"])
        dec = MatchDecision(
            order_id=int(o["order_id"]),
            bot_id=bid,
            symbol=normalize_main_board_symbol(str(o["symbol"])),
            side=str(o["side"]).upper(),
            status="FILLED",
            exec_price=px,
            filled_qty=qty,
            amount=q2(px * Decimal(qty)),
            fee=to_decimal(o["fee"]),
        )
        portfolios[bid] = apply_fill(portfolios[bid], dec, dt)


def _summarize_replay_metrics(
    parity_rows: List[BotDayParity], max_bps_threshold: Optional[Decimal]
) -> Tuple[Decimal, Decimal, Decimal]:
    max_bps = max((r.abs_bps for r in parity_rows), default=Decimal("0.0000"))
    tick_bps = max((r.abs_bps for r in parity_rows if r.source_mode == "quote_ticks"), default=Decimal("0.0000"))
    mean_bps = (
        (sum(r.abs_bps for r in parity_rows) / Decimal(len(parity_rows))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        if parity_rows else Decimal("0.0000")
    )
    if max_bps_threshold is not None and max_bps > max_bps_threshold:
        raise AssertionError(f"Replay parity breach: max_abs_bps={max_bps} > threshold={max_bps_threshold}")
    return max_bps, tick_bps, mean_bps


def _execute_replay_loop(
    conn: sqlite3.Connection,
    trade_dates: List[str],
    all_orders: List[sqlite3.Row],
    portfolios: Dict[str, PortfolioState],
    live_nav: Dict[Tuple[str, str], Decimal],
    live_cash: Dict[Tuple[str, str], Decimal],
    slippage_rate: Decimal,
    archive_dir: Optional[Path],
    tick_dates: Optional[set[str]],  # CHANGED
) -> Tuple[List[BotDayParity], Dict[str, DaySourceCoverage], int, List[str]]:
    parity_rows: List[BotDayParity] = []
    source_cov: Dict[str, DaySourceCoverage] = {}
    replayed_fills, fill_diffs = 0, []
    initial_portfolios = portfolios.copy()  # CHANGED
    needs_seed = tick_dates is not None  # CHANGED
    for dt in trade_dates:
        # CHANGED: a source gap ends the run of sessions replayed from ticks.
        if tick_dates is not None and dt not in tick_dates:
            eod_count = conn.execute("SELECT COUNT(*) FROM eod_prices WHERE trade_date = ?", (dt,)).fetchone()[0]
            source_cov[dt] = DaySourceCoverage(dt, "unverified_no_source_ticks", 0, 0, eod_count)
            needs_seed = True
            continue
        if needs_seed:
            portfolios.update(initial_portfolios)
            _seed_prior_state(conn, portfolios, dt)
            needs_seed = False
        day_orders = [o for o in all_orders if str(o["trade_date"]) == dt]
        day_par, cov, day_fills, day_diffs = _replay_single_day(
            conn, dt, day_orders, portfolios, live_nav, live_cash, slippage_rate, archive_dir
        )
        parity_rows.extend(day_par)
        source_cov[dt] = cov
        replayed_fills += day_fills
        fill_diffs.extend(day_diffs)
    return parity_rows, source_cov, replayed_fills, fill_diffs


def run_replay(
    db_path: Path = DEFAULT_ASHARE_SIM_DB,
    *,
    archive_dir: Optional[Path] = DEFAULT_ARCHIVE_DIR,
    start_date: Optional[str] = None,
    max_bps_threshold: Optional[Decimal] = None,
    slippage_rate: Decimal = DEFAULT_SLIPPAGE_RATE,
) -> ReplayReport:
    """Replay tick-covered sessions by default, with fallback replay available via start_date."""  # CHANGED
    conn = _connect_readonly(db_path)
    try:
        trade_dates, all_orders, portfolios, live_nav, live_cash = _load_replay_inputs(conn)
        tick_dates = None  # CHANGED
        if start_date is not None:
            _seed_prior_state(conn, portfolios, start_date)
            trade_dates = [dt for dt in trade_dates if dt >= start_date]
            all_orders = [o for o in all_orders if str(o["trade_date"]) >= start_date]
        else:  # CHANGED
            tick_dates = {str(r[0]) for r in conn.execute("SELECT DISTINCT trade_date FROM quote_ticks")}
            tick_dates.intersection_update(trade_dates)
            all_orders = [o for o in all_orders if str(o["trade_date"]) in tick_dates]

        parity_rows, source_cov, replayed_fills, fill_diffs = _execute_replay_loop(
            conn, trade_dates, all_orders, portfolios, live_nav, live_cash, slippage_rate, archive_dir, tick_dates  # CHANGED
        )
        max_bps, tick_bps, mean_bps = _summarize_replay_metrics(parity_rows, max_bps_threshold)
        return ReplayReport(
            trade_dates=trade_dates, bot_ids=sorted(portfolios.keys()), rows=parity_rows,
            source_coverage=source_cov, max_abs_bps=max_bps, mean_abs_bps=mean_bps,
            tick_covered_max_abs_bps=tick_bps, total_orders=len(all_orders),
            replayed_fills=replayed_fills, live_fills=sum(o["status"] == "FILLED" for o in all_orders),  # CHANGED
            fill_count_diffs=fill_diffs,
        )
    finally:
        conn.close()


if __name__ == "__main__":
    report = run_replay(max_bps_threshold=Decimal("3.0"))  # CHANGED
    total_ticks = sum(cov.quote_ticks_count for cov in report.source_coverage.values())  # CHANGED
    print(
        f"Tick-covered replay: {len(report.rows)} bot-day rows, {total_ticks} quote_ticks, "  # CHANGED
        f"fills={report.replayed_fills}/{report.live_fills}, "
        f"max_abs_bps={report.max_abs_bps}, mean_abs_bps={report.mean_abs_bps}"
    )
    for dt, cov in report.source_coverage.items():
        if cov.source_mode == "unverified_no_source_ticks":  # CHANGED
            print(f"  {dt}: unverified_no_source_ticks ({cov.quote_ticks_count} quote_ticks)")
            continue
        print(f"  {dt}: source={cov.source_mode}, ticks={cov.quote_ticks_count}, eod={cov.eod_prices_count}")
    for row in report.rows:
        if row.abs_bps > Decimal("0"):
            print(f"  {row.trade_date} {row.bot_id} ({row.source_mode}): replay={row.replayed_equity} live={row.live_equity} diff={row.diff_rmb} bps={row.abs_bps}")
