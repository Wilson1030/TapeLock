"""Deterministic passive_null benchmark rebalancer for Track A and Track B."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from tapelock.engine import unlock_t1_positions
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.rules import (
    calc_fee,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    q2,
    q4,
    to_decimal,
)
from tapelock.sandbox import (
    TRACK_A_DEFAULT_CAPITAL,
    TRACK_B_DEFAULT_CAPITAL,
    TRACK_B_MAX_PRICE_RMB,
    TrackAAllocator,
    TrackBAllocator,
    _sizing_reference,
)
from tapelock.shadow import LiveQuote
from tapelock.universe import DEFAULT_BUY_FEE_CASH_BUFFER

_DEFAULT_SLIPPAGE_RATE = 0.0015
# Canonical Passive Null benchmark shape shared by the live rebalancer and the L3 backtest.
PASSIVE_NULL_MAX_POSITIONS_A = 5
PASSIVE_NULL_REBALANCE_INTERVAL_DAYS = 20


def _coerce_position(canon: str, raw: Any, trade_date: str) -> Optional[PositionState]:
    if isinstance(raw, PositionState):
        return raw.copy()
    if not isinstance(raw, Mapping):
        return None
    qty = int(raw.get("total_qty", raw.get("qty", 0)))
    if qty <= 0:
        return None
    sellable = int(raw.get("sellable_qty", qty))
    avg_cost = q4(raw.get("avg_cost", raw.get("cost_price", "0.0000")))
    buy_dt = str(raw.get("buy_date", "1990-12-19"))
    unlock_dt = str(raw.get("unlock_after_date", "1990-12-19" if sellable >= qty else trade_date))
    return PositionState(
        symbol=canon,
        lots=[Lot(qty=qty, cost_price=avg_cost, buy_date=buy_dt, unlock_after_date=unlock_dt)],
        total_qty=qty,
        sellable_qty=sellable,
        avg_cost=avg_cost,
    )


def _coerce_portfolio(portfolio: Any, track: str, trade_date: str) -> PortfolioState:
    default_cash = TRACK_B_DEFAULT_CAPITAL if track == "B" else TRACK_A_DEFAULT_CAPITAL
    if isinstance(portfolio, PortfolioState):
        return unlock_t1_positions(portfolio, trade_date)
    if portfolio is None:
        return PortfolioState(bot_id="passive_null", cash_balance=q2(default_cash), initial_cash=q2(default_cash))
    if not isinstance(portfolio, Mapping):
        raise TypeError(f"Unsupported portfolio type: {type(portfolio)!r}")

    cash = q2(portfolio.get("cash_balance", default_cash))
    init_cash = q2(portfolio.get("initial_cash", cash))
    positions: Dict[str, PositionState] = {}
    raw_pos = portfolio.get("positions")
    if isinstance(raw_pos, Mapping):
        for sym, pinfo in raw_pos.items():
            raw_sym = str(sym).strip()
            canon = normalize_main_board_symbol(raw_sym) if is_main_board_stock(raw_sym) else raw_sym.lower()
            pos = _coerce_position(canon, pinfo, trade_date)
            if pos is not None:
                positions[canon] = pos
    pf = PortfolioState(
        bot_id=str(portfolio.get("bot_id", "passive_null")),
        cash_balance=cash,
        initial_cash=init_cash,
        positions=positions,
    )
    return unlock_t1_positions(pf, trade_date)


def _opt_q2(val: Any) -> Optional[Decimal]:
    if val is None:
        return None
    dec = to_decimal(val)
    return q2(dec) if dec > Decimal("0") else None


def _resolve_in_universe(
    bar: Mapping[str, Any], canon: str, susp: bool, is_st: bool, px: Decimal
) -> bool:
    if "buy_eligible" in bar:
        return bool(bar["buy_eligible"])
    if "in_universe" in bar:
        return bool(bar["in_universe"])
    return is_main_board_stock(canon) and (not susp) and (not is_st) and (px >= Decimal("2.00"))


def _pos_q2(val: Any, fallback: Decimal) -> Decimal:
    if val is None:
        return fallback
    dec = to_decimal(val)
    return q2(dec) if dec > Decimal("0") else fallback


def _mapping_to_quote_bar(canon: str, bar: Mapping[str, Any], trade_date: str) -> Optional[QuoteBar]:
    px = _opt_q2(bar.get("close", bar.get("price", bar.get("open"))))
    if px is None:
        return None
    ts_val = bar.get("tradestatus")
    susp = bool(bar.get("is_suspended", False)) or (ts_val is not None and int(ts_val) != 1)
    is_st = bool(bar.get("is_st", False)) or int(bar.get("is_st_clean", 0) or 0) == 1
    adv_raw = bar.get("adv_20d", bar.get("median_amount_20d", bar.get("amount")))
    tdi = bar.get("trading_day_index")
    vol_raw = bar.get("volume")
    return QuoteBar(
        symbol=canon,
        trade_date=normalize_date_str(str(bar.get("trade_date", trade_date))),
        open=_pos_q2(bar.get("open"), px),
        price=px,
        prev_close=_pos_q2(bar.get("preclose", bar.get("prev_close")), px),
        high=_opt_q2(bar.get("high")),
        low=_opt_q2(bar.get("low")),
        close=px,
        ex_rights_ref_price=_opt_q2(bar.get("ex_rights_ref_price")),
        volume=to_decimal(vol_raw) if vol_raw is not None else None,
        amount=_opt_q2(bar.get("amount")),
        adv_20d=_opt_q2(adv_raw),
        is_suspended=susp,
        is_st=is_st,
        is_closing_auction=bool(bar.get("is_closing_auction", True)),
        event_type=str(bar.get("event_type", "NORMAL")),
        trading_day_index=int(tdi) if tdi is not None else None,
        in_universe=_resolve_in_universe(bar, canon, susp, is_st, px),
    )


def _coerce_market_bar(sym: str, bar: Any, trade_date: str) -> Optional[QuoteBar]:
    raw_sym = str(sym).strip()
    canon = normalize_main_board_symbol(raw_sym) if is_main_board_stock(raw_sym) else raw_sym.lower()
    if isinstance(bar, QuoteBar):
        return replace(bar, symbol=canon) if bar.symbol != canon else bar
    if isinstance(bar, LiveQuote):
        return bar.to_quote_bar()
    if not isinstance(bar, Mapping):
        return None
    return _mapping_to_quote_bar(canon, bar, trade_date)


def _is_rebalance_due(
    portfolio: PortfolioState,
    trade_date: str,
    rebalance_interval_days: int,
    last_rebalance_date: Optional[str],
) -> bool:
    has_positions = any(pos.total_qty > 0 for pos in portfolio.positions.values())
    if not has_positions:
        return True
    if last_rebalance_date is None or not str(last_rebalance_date).strip():
        return True
    last_dt = normalize_date_str(last_rebalance_date)
    if last_dt >= trade_date:
        return False
    busdays = int(np.busday_count(last_dt, trade_date))
    return busdays >= max(1, int(rebalance_interval_days))


def _liquidity_score(q: QuoteBar) -> Decimal:
    if q.adv_20d is not None and q.adv_20d > Decimal("0"):
        return q.adv_20d
    if q.amount is not None and q.amount > Decimal("0"):
        return q.amount
    return Decimal("0")


def _compute_total_equity(portfolio: PortfolioState, quotes: Mapping[str, QuoteBar]) -> Decimal:
    equity = portfolio.cash_balance
    for sym, pos in portfolio.positions.items():
        if pos.total_qty <= 0:
            continue
        q = quotes.get(sym)
        if q is not None and q.price > Decimal("0"):
            px = q.price
        elif q is not None and _sizing_reference(q) > Decimal("0"):
            px = _sizing_reference(q)
        else:
            px = pos.avg_cost
        equity += q2(px * Decimal(pos.total_qty))
    return q2(equity)


def _project_after_sells(
    portfolio: PortfolioState,
    sells: List[OrderRequest],
    quotes: Mapping[str, QuoteBar],
    slippage_rate: float = _DEFAULT_SLIPPAGE_RATE,
) -> PortfolioState:
    cash = portfolio.cash_balance
    positions = {k: v.copy() for k, v in portfolio.positions.items()}
    sell_factor = Decimal("1") - to_decimal(slippage_rate)
    for order in sells:
        q = quotes[order.symbol]
        est_px = q2(_sizing_reference(q) * sell_factor)
        if est_px > Decimal("0"):
            notional = q2(est_px * Decimal(order.qty))
            fee = calc_fee(notional, "SELL", include_transfer_fee=False)
            cash += max(Decimal("0"), notional - fee)
        pos = positions[order.symbol]
        if order.qty >= pos.total_qty:
            del positions[order.symbol]
        else:
            positions[order.symbol] = replace(
                pos,
                total_qty=pos.total_qty - order.qty,
                sellable_qty=max(0, pos.sellable_qty - order.qty),
            )
    return replace(portfolio, cash_balance=q2(cash), positions=positions)


def _rebalance_track_a(
    trade_date: str,
    portfolio: PortfolioState,
    quotes: Mapping[str, QuoteBar],
    max_positions_a: int,
) -> List[OrderRequest]:
    eligible = [
        (sym, q)
        for sym, q in quotes.items()
        if is_main_board_stock(sym) and q.in_universe and not q.is_suspended and not q.is_st and q.price > Decimal("0")
    ]
    eligible.sort(key=lambda item: (-_liquidity_score(item[1]), item[0]))
    selected = eligible[: max(1, int(max_positions_a))]
    if not selected:
        target_weights: Dict[str, float] = {}
    else:
        investable = 1.0 - float(DEFAULT_BUY_FEE_CASH_BUFFER)
        w = investable / float(len(selected))
        target_weights = {sym: w for sym, _ in selected}

    alloc_a = TrackAAllocator(participation_cap=0.01, cash_buffer_rate=float(DEFAULT_BUY_FEE_CASH_BUFFER))
    total_equity = _compute_total_equity(portfolio, quotes)
    sells, next_oid = alloc_a.build_sell_orders(portfolio, target_weights, quotes, trade_date, total_equity, 1)
    projected = _project_after_sells(portfolio, sells, quotes)
    buys, _ = alloc_a.build_buy_orders(
        projected, target_weights, quotes, trade_date, total_equity, next_oid, slippage_rate=_DEFAULT_SLIPPAGE_RATE
    )
    return sells + buys


def _select_track_b_candidates(
    trade_date: str,
    quotes: Mapping[str, QuoteBar],
    alloc_b: TrackBAllocator,
) -> List[Tuple[str, QuoteBar, Decimal]]:
    candidates: List[Tuple[str, QuoteBar, Decimal]] = []
    for sym, q in quotes.items():
        if not (is_main_board_stock(sym) and q.in_universe and not q.is_suspended and not q.is_st):
            continue
        if q.price <= Decimal("0") or q.price > TRACK_B_MAX_PRICE_RMB:
            continue
        lim_up = alloc_b.resolve_limit_up(sym, trade_date, q)
        if lim_up is not None and lim_up <= TRACK_B_MAX_PRICE_RMB:
            candidates.append((sym, q, lim_up))
    candidates.sort(key=lambda item: (-_liquidity_score(item[1]), item[0]))
    return candidates


def _build_track_b_sells(
    trade_date: str,
    portfolio: PortfolioState,
    quotes: Mapping[str, QuoteBar],
    top_sym: Optional[str],
) -> Tuple[List[OrderRequest], int]:
    sells: List[OrderRequest] = []
    next_oid = 1
    for sym, pos in sorted(portfolio.positions.items()):
        q = quotes.get(sym)
        if pos.total_qty <= 0 or pos.sellable_qty <= 0 or q is None or q.is_suspended or sym == top_sym:
            continue
        sells.append(
            OrderRequest(
                order_id=next_oid,
                bot_id=portfolio.bot_id,
                trade_date=trade_date,
                symbol=sym,
                side="SELL",
                order_type="CLOSING_AUCTION",
                qty=pos.sellable_qty,
                reason="passive_null_rebalance",
            )
        )
        next_oid += 1
    return sells, next_oid


def _rebalance_track_b(
    trade_date: str,
    portfolio: PortfolioState,
    quotes: Mapping[str, QuoteBar],
) -> List[OrderRequest]:
    alloc_b = TrackBAllocator(max_price_rmb=TRACK_B_MAX_PRICE_RMB)
    candidates = _select_track_b_candidates(trade_date, quotes, alloc_b)
    top_sym = candidates[0][0] if candidates else None
    sells, next_oid = _build_track_b_sells(trade_date, portfolio, quotes, top_sym)
    projected = _project_after_sells(portfolio, sells, quotes)
    if any(pos.total_qty > 0 for pos in projected.positions.values()):
        return sells

    for sym, _, lim_up in candidates:
        qty = alloc_b.max_affordable_lots_at_limit(projected.cash_balance, lim_up)
        if qty >= 100:
            buy = OrderRequest(
                order_id=next_oid,
                bot_id=portfolio.bot_id,
                trade_date=trade_date,
                symbol=sym,
                side="BUY",
                order_type="CLOSING_AUCTION",
                qty=qty,
                reason="passive_null_rebalance",
            )
            return sells + [buy]
    return sells


def generate_passive_null_orders(
    trade_date: str,
    track: str,
    portfolio: Any,
    market_bars: Dict[str, Any],
    *,
    rebalance_interval_days: int = PASSIVE_NULL_REBALANCE_INTERVAL_DAYS,
    last_rebalance_date: Optional[str] = None,
    max_positions_a: int = PASSIVE_NULL_MAX_POSITIONS_A,
) -> List[Any]:
    """Generate deterministic passive_null benchmark rebalance orders (sells before buys)."""
    dt = normalize_date_str(trade_date)
    tr = str(track or "A").strip().upper()
    if tr not in ("A", "B"):
        raise ValueError(f"Unsupported track {track!r}; expected 'A' or 'B'")

    pf = _coerce_portfolio(portfolio, tr, dt)
    if not _is_rebalance_due(pf, dt, rebalance_interval_days, last_rebalance_date):
        return []

    from collections.abc import Mapping as _Mapping
    if market_bars is not None and not isinstance(market_bars, _Mapping):
        raise TypeError(f"market_bars must be a symbol->bar mapping, got {type(market_bars).__name__}")

    quotes: Dict[str, QuoteBar] = {}
    for sym, bar in (market_bars or {}).items():
        qb = _coerce_market_bar(sym, bar, dt)
        if qb is not None:
            quotes[qb.symbol] = qb

    if tr == "B":
        return _rebalance_track_b(dt, pf, quotes)
    return _rebalance_track_a(dt, pf, quotes, max_positions_a)
