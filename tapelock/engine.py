"""Pure stateless market-physics matching engine and ledger transitions for TapeLock."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from tapelock.corp_actions import calc_dividend_tax, holding_calendar_days
from tapelock.models import (
    DailyNavRecord,
    LimitRegime,
    Lot,
    MatchDecision,
    OrderRequest,
    PortfolioState,
    PositionState,
    QuoteBar,
    RealizedTrade,
)
from tapelock.rules import (
    calc_fee,
    get_price_limits,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    parse_main_board_code,
    q2,
    q4,
    q6,
    to_decimal,
)

DEFAULT_SLIPPAGE_RATE = Decimal("0.0015")


class MissingSettlePriceError(ValueError):
    """Raised when EOD NAV settlement has no market close price for a held symbol."""


def _opt_dec(val: Any) -> Optional[Decimal]:
    return to_decimal(val) if val is not None else None


def _coerce_order(order: Union[OrderRequest, Dict[str, Any]]) -> OrderRequest:
    if isinstance(order, OrderRequest):
        return order
    return OrderRequest(
        order_id=int(order["order_id"]),
        bot_id=str(order["bot_id"]),
        trade_date=normalize_date_str(order["trade_date"]),
        symbol=str(order["symbol"]),
        side=str(order["side"]).strip().upper(),
        order_type=str(order["order_type"]).strip().upper(),
        qty=int(order["qty"]),
        cond_low=_opt_dec(order.get("cond_low")),
        cond_high=_opt_dec(order.get("cond_high")),
        status=str(order.get("status", "PENDING")).strip().upper(),
        reason=str(order.get("reason", "")),
        invalidation_rule=str(order.get("invalidation_rule", "")),
        stop_price=_opt_dec(order.get("stop_price")),
        exit_type=order.get("exit_type"),
        created_at=order.get("created_at"),
    )


def _is_closing_ts(ts: Optional[str]) -> bool:
    return isinstance(ts, str) and len(ts) >= 19 and ("14:57:00" <= ts[11:19] <= "15:00:00")


# CHANGED
def _is_opening_ts(ts: Optional[str]) -> bool:
    return isinstance(ts, str) and len(ts) >= 19 and ("09:30:00" <= ts[11:19] <= "09:35:00")


def _coerce_quote(quote: Union[QuoteBar, Dict[str, Any]], trade_date: str, symbol: str) -> QuoteBar:
    if isinstance(quote, QuoteBar):
        return quote
    ts = quote.get("ts")
    is_closing = bool(quote.get("is_closing_auction", False)) or _is_closing_ts(ts)
    open_raw = quote.get("open", quote.get("price", 0))
    price_raw = quote.get("price", quote.get("close", 0))
    prev_raw = quote.get("prev_close", quote.get("preclose", 0))
    return QuoteBar(
        symbol=symbol,
        trade_date=normalize_date_str(quote.get("trade_date", trade_date)),
        open=to_decimal(0 if open_raw is None else open_raw),
        price=to_decimal(0 if price_raw is None else price_raw),
        prev_close=to_decimal(0 if prev_raw is None else prev_raw),
        high=_opt_dec(quote.get("high")),
        low=_opt_dec(quote.get("low")),
        close=_opt_dec(quote.get("close")),
        ex_rights_ref_price=_opt_dec(quote.get("ex_rights_ref_price")),
        volume=_opt_dec(quote.get("volume")),
        amount=_opt_dec(quote.get("amount")),
        adv_20d=_opt_dec(quote.get("adv_20d")),
        is_suspended=bool(quote.get("is_suspended", False)),
        is_st=bool(quote.get("is_st", False)),
        is_open_tick=bool(quote.get("is_open_tick", False)),
        is_closing_auction=is_closing,
        event_type=str(quote.get("event_type", "NORMAL")),
        trading_day_index=quote.get("trading_day_index"),
        in_universe=bool(quote.get("in_universe", True)),
        ts=ts,
    )


def _resolve_limit_regime(
    canon_symbol: str,
    trade_date: str,
    quote: QuoteBar,
    limit_regime: Optional[Union[LimitRegime, Tuple[Optional[Decimal], Optional[Decimal]]]],
) -> LimitRegime:
    if isinstance(limit_regime, LimitRegime):
        return limit_regime
    if isinstance(limit_regime, tuple) and len(limit_regime) == 2:
        return LimitRegime(
            limit_up=_opt_dec(limit_regime[0]),
            limit_down=_opt_dec(limit_regime[1]),
            event_type=quote.event_type,
        )
    ref_price = (
        quote.ex_rights_ref_price
        if (quote.ex_rights_ref_price is not None and quote.ex_rights_ref_price > Decimal("0"))
        else quote.prev_close
    )
    if ref_price <= Decimal("0"):
        return LimitRegime(limit_up=None, limit_down=None, event_type=quote.event_type)
    exchange, _ = parse_main_board_code(canon_symbol)
    up, dn = get_price_limits(
        exchange=exchange,
        trade_date=trade_date,
        ref_price=ref_price,
        event_type=quote.event_type,
        is_st=quote.is_st,
        trading_day_index=quote.trading_day_index,
    )
    return LimitRegime(limit_up=up, limit_down=dn, event_type=quote.event_type)


def _in_band(px: Decimal, low: Optional[Decimal], high: Optional[Decimal]) -> bool:
    return low is not None and high is not None and low <= px <= high


def _check_open_range(order: OrderRequest, curr_price: Decimal, quote: QuoteBar) -> str:
    if not (quote.is_open_tick and _is_opening_ts(quote.ts)):  # CHANGED
        return "WAIT"
    return "TRIGGER" if _in_band(curr_price, order.cond_low, order.cond_high) else "EXPIRE"


def _check_limit(order: OrderRequest, curr_price: Decimal, quote: QuoteBar) -> str:
    if order.side == "BUY":
        limit_px = order.cond_high if order.cond_high is not None else order.cond_low
        return "TRIGGER" if (limit_px is not None and curr_price <= limit_px) else "WAIT"
    if order.side == "SELL":
        limit_px = order.cond_low if order.cond_low is not None else order.cond_high
        return "TRIGGER" if (limit_px is not None and curr_price >= limit_px) else "WAIT"
    return "WAIT"


def _check_trailing_stop(order: OrderRequest, curr_price: Decimal, quote: QuoteBar) -> str:
    """Wave 7B: trigger a SELL once price retraces >= trail_pct from the tracked peak.

    The peak travels in `order.stop_price` (updated by the caller as highs are made) and
    falls back to the quote high; T+1 and limit-down locks are enforced by the normal path.
    """
    trail = order.trail_pct
    peak = order.stop_price if order.stop_price is not None else quote.high
    if trail is None or peak is None or peak <= Decimal("0"):
        return "WAIT"
    if not (Decimal("0") < trail < Decimal("1")):
        return "WAIT"
    trigger_px = q2(peak * (Decimal("1") - trail))
    return "TRIGGER" if curr_price <= trigger_px else "WAIT"


_TRIGGER_HANDLERS = {
    "OPEN_RANGE": _check_open_range,
    "RANGE": lambda o, px, q: "TRIGGER" if _in_band(px, o.cond_low, o.cond_high) else "WAIT",
    "PRICE_BELOW": lambda o, px, q: "TRIGGER" if (o.cond_high is not None and px <= o.cond_high) else "WAIT",
    "PRICE_ABOVE": lambda o, px, q: "TRIGGER" if (o.cond_low is not None and px >= o.cond_low) else "WAIT",
    "LIMIT": _check_limit,
    "CLOSING_AUCTION": lambda o, px, q: "TRIGGER" if q.is_closing_auction else "WAIT",
    "MARKET": lambda o, px, q: "TRIGGER",
    "TRAILING_STOP": _check_trailing_stop,
}


def _check_trigger(order: OrderRequest, curr_price: Decimal, quote: QuoteBar) -> str:
    """Return 'TRIGGER', 'EXPIRE', or 'WAIT'."""
    handler = _TRIGGER_HANDLERS.get(order.order_type)
    return handler(order, curr_price, quote) if handler is not None else "WAIT"


def _estimate_sell_dividend_tax(pos: PositionState, sell_qty: int, sell_date: str) -> Decimal:
    """Preview FIFO dividend tax on the sellable lots consumed by a SELL fill."""
    rem = sell_qty
    total_tax = Decimal("0.00")
    for lot in pos.lots:
        if rem <= 0:
            break
        if lot.qty <= 0 or not lot.is_sellable_on(sell_date):
            continue
        take = min(rem, lot.qty)
        if lot.pending_cash_div > Decimal("0"):
            alloc = lot.pending_cash_div if take == lot.qty else q2(lot.pending_cash_div * Decimal(take) / Decimal(lot.qty))
            total_tax = q2(total_tax + calc_dividend_tax(alloc, holding_calendar_days(lot.buy_date, sell_date)))
        rem -= take
    return total_tax


def _reject(
    ord_req: OrderRequest, symbol: str, slip: Decimal, reason: str, status: str = "REJECTED"
) -> MatchDecision:
    return MatchDecision(
        order_id=ord_req.order_id,
        bot_id=ord_req.bot_id,
        symbol=symbol,
        side=ord_req.side,
        status=status,
        reject_reason=reason,
        slippage_rate=slip,
    )


def _validate_order_pre_quote(
    ord_req: OrderRequest, portfolio: PortfolioState, slip: Decimal
) -> Tuple[Optional[str], Optional[MatchDecision]]:
    if ord_req.side not in ("BUY", "SELL"):
        return None, _reject(ord_req, ord_req.symbol, slip, f"Invalid order side: {ord_req.side}")
    try:
        canon = normalize_main_board_symbol(ord_req.symbol)
    except ValueError as exc:
        return None, _reject(ord_req, ord_req.symbol, slip, str(exc))
    if ord_req.side == "BUY" and not is_main_board_stock(canon):
        return None, _reject(ord_req, canon, slip, f"Non-Main-Board symbol rejected for BUY: {canon}")
    pos = portfolio.positions.get(canon)
    odd_full_sell = ord_req.side == "SELL" and pos is not None and ord_req.qty == pos.sellable_qty
    if ord_req.qty <= 0 or (ord_req.qty % 100 != 0 and not odd_full_sell):
        return None, _reject(
            ord_req, canon, slip, f"Invalid lot quantity (must be positive multiple of 100): {ord_req.qty}"
        )
    return canon, None


def _is_limit_locked(side: str, curr_price: Decimal, quote: QuoteBar, regime: LimitRegime) -> bool:
    """Return True when the limit board physically blocks this side at the current tick.

    `quote.close` is a *future* print for any intraday / OPEN_RANGE / continuous match, so it may
    only be consulted once the quote itself is a closing-auction print; otherwise a locked close
    would retroactively reject an order that traded freely earlier in the session.
    """
    close_px = quote.close if quote.is_closing_auction else None
    if side == "BUY" and regime.limit_up is not None:
        up = regime.limit_up
        return any(px >= up for px in (curr_price, quote.low, close_px) if px is not None)
    if side == "SELL" and regime.limit_down is not None:
        dn = regime.limit_down
        return any(px <= dn for px in (curr_price, quote.high, close_px) if px is not None)
    return False


def _compute_buy_exec_price(
    ord_req: OrderRequest, curr_price: Decimal, slip: Decimal, limit_up: Optional[Decimal]
) -> Decimal:
    slipped = q2(curr_price * (Decimal("1") + slip))
    px = min(limit_up, slipped) if limit_up is not None else slipped
    # Hard price ceiling from the order's own limit condition: a LIMIT buy may never fill above
    # its cap even when only one of cond_low / cond_high was supplied.
    ceiling = ord_req.cond_high
    if ord_req.order_type == "LIMIT" and ceiling is None:
        ceiling = ord_req.cond_low
    if ceiling is not None:
        px = min(px, ceiling)
    if ord_req.order_type in ("RANGE", "OPEN_RANGE") and ord_req.cond_low is not None:
        px = max(px, ord_req.cond_low)
        if ord_req.cond_high is not None:
            px = min(px, ord_req.cond_high)
    return px


def _compute_sell_exec_price(
    ord_req: OrderRequest, curr_price: Decimal, slip: Decimal, limit_down: Optional[Decimal]
) -> Decimal:
    slipped = q2(curr_price * (Decimal("1") - slip))
    px = max(limit_down, slipped) if limit_down is not None else slipped
    # Hard price floor from the order's own limit condition (LIMIT sells never fill below it).
    floor = ord_req.cond_low
    if ord_req.order_type == "LIMIT" and floor is None:
        floor = ord_req.cond_high
    if floor is not None:
        px = max(px, floor)
    if ord_req.order_type in ("RANGE", "OPEN_RANGE") and ord_req.cond_high is not None:
        px = min(px, ord_req.cond_high)
        if ord_req.cond_low is not None:
            px = max(px, ord_req.cond_low)
    return px


def _compute_exec_price(
    ord_req: OrderRequest, curr_price: Decimal, slip: Decimal, regime: LimitRegime
) -> Decimal:
    if ord_req.side == "BUY":
        px = _compute_buy_exec_price(ord_req, curr_price, slip, regime.limit_up)
    else:
        px = _compute_sell_exec_price(ord_req, curr_price, slip, regime.limit_down)
    if regime.limit_down is not None:
        px = max(regime.limit_down, px)
    if regime.limit_up is not None:
        px = min(regime.limit_up, px)
    return q2(px)


def _select_curr_price(quote: QuoteBar) -> Decimal:
    if quote.is_open_tick and _is_opening_ts(quote.ts):  # CHANGED
        return quote.open
    if quote.is_closing_auction and quote.close is not None and quote.close > Decimal("0"):
        return quote.close
    return quote.price


def _exceeds_participation_cap(
    quote: QuoteBar, amount: Decimal, cap: Optional[Union[Decimal, float, str]]
) -> bool:
    if cap is None:
        return False
    liq = quote.adv_20d if quote.adv_20d is not None else quote.amount
    return liq is not None and liq > Decimal("0") and amount > liq * to_decimal(cap)


def _check_liquidity_and_account(
    ord_req: OrderRequest,
    canon: str,
    quote: QuoteBar,
    portfolio: PortfolioState,
    exec_price: Decimal,
    slip: Decimal,
    participation_cap: Optional[Union[Decimal, float, str]],
    include_transfer_fee: bool,
) -> MatchDecision:
    amount = q2(exec_price * Decimal(ord_req.qty))
    if _exceeds_participation_cap(quote, amount, participation_cap):
        return _reject(ord_req, canon, slip, f"Liquidity participation cap exceeded: {amount}")

    fee = calc_fee(amount, ord_req.side, include_transfer_fee=include_transfer_fee, trade_date=ord_req.trade_date)
    if ord_req.side == "BUY":
        total_cost = q2(amount + fee)
        if portfolio.cash_balance < total_cost:
            return _reject(ord_req, canon, slip, f"Insufficient cash: balance={portfolio.cash_balance}, required={total_cost}")
        return MatchDecision(ord_req.order_id, ord_req.bot_id, canon, "BUY", "FILLED", exec_price, ord_req.qty, amount, fee, Decimal("0.00"), "", slip)

    pos = portfolio.positions.get(canon)
    if pos is None or pos.sellable_qty < ord_req.qty:
        sellable = pos.sellable_qty if pos is not None else 0
        return _reject(ord_req, canon, slip, f"Insufficient sellable_qty for SELL: sellable={sellable}, qty={ord_req.qty}")

    div_tax = _estimate_sell_dividend_tax(pos, ord_req.qty, ord_req.trade_date)
    return MatchDecision(ord_req.order_id, ord_req.bot_id, canon, "SELL", "FILLED", exec_price, ord_req.qty, amount, fee, div_tax, "", slip)


def _quote_precheck(
    ord_req: OrderRequest, canon: str, quote: QuoteBar, slip: Decimal
) -> Optional[MatchDecision]:
    if ord_req.side == "BUY" and not quote.in_universe:
        return _reject(ord_req, canon, slip, f"Sell-only path active: {canon} excluded from buy universe")
    if quote.is_suspended or quote.price <= Decimal("0") or quote.open <= Decimal("0"):
        return _reject(ord_req, canon, slip, "Suspended or missing quote price", status="WAIT")
    return None


def try_match(
    order: Union[OrderRequest, Dict[str, Any]],
    quote_or_bar: Union[QuoteBar, Dict[str, Any]],
    portfolio: PortfolioState,
    limit_regime: Optional[
        Union[LimitRegime, Tuple[Optional[Decimal], Optional[Decimal]]]
    ] = None,
    *,
    participation_cap: Optional[Union[Decimal, float, str]] = None,
    slippage_rate: Union[Decimal, float, str] = DEFAULT_SLIPPAGE_RATE,
    include_transfer_fee: bool = False,
) -> MatchDecision:
    """Pure stateless order matcher shared identically by replay and live execution."""
    ord_req = _coerce_order(order)
    slip = to_decimal(slippage_rate)
    canon, pre_err = _validate_order_pre_quote(ord_req, portfolio, slip)
    if pre_err is not None or canon is None:
        return pre_err  # type: ignore[return-value]

    quote = _coerce_quote(quote_or_bar, ord_req.trade_date, canon)
    q_err = _quote_precheck(ord_req, canon, quote, slip)
    if q_err is not None:
        return q_err

    curr_price = _select_curr_price(quote)
    trigger = _check_trigger(ord_req, curr_price, quote)
    if trigger != "TRIGGER":
        reason = f"Open price {curr_price} outside OPEN_RANGE [{ord_req.cond_low}, {ord_req.cond_high}]" if trigger == "EXPIRE" else ""
        return MatchDecision(ord_req.order_id, ord_req.bot_id, canon, ord_req.side, "EXPIRED" if trigger == "EXPIRE" else "WAIT", reject_reason=reason, slippage_rate=slip)

    regime = _resolve_limit_regime(canon, ord_req.trade_date, quote, limit_regime)
    if _is_limit_locked(ord_req.side, curr_price, quote, regime):
        st = "REJECTED" if ord_req.order_type in ("OPEN_RANGE", "MARKET", "CLOSING_AUCTION") else "WAIT"
        return _reject(ord_req, canon, slip, f"Limit lock prevents {ord_req.side} fill at {curr_price}", status=st)

    exec_price = _compute_exec_price(ord_req, curr_price, slip, regime)
    return _check_liquidity_and_account(
        ord_req, canon, quote, portfolio, exec_price, slip, participation_cap, include_transfer_fee
    )


def _apply_buy_fill(out: PortfolioState, decision: MatchDecision, sym: str, dt: str) -> PortfolioState:
    total_cost = q2(decision.amount + decision.fee)
    if out.cash_balance < total_cost:
        raise ValueError(f"Cannot apply BUY fill: cash {out.cash_balance} < required {total_cost}")
    out.cash_balance = q2(out.cash_balance - total_cost)
    out.total_fees = q2(out.total_fees + decision.fee)

    pos = out.positions[sym].copy() if sym in out.positions else PositionState(symbol=sym)
    out.positions[sym] = pos
    pos.lots.append(
        Lot(
            qty=decision.filled_qty,
            cost_price=q4(decision.exec_price),
            buy_date=dt,
            unlock_after_date=dt,
            pending_cash_div=Decimal("0.00"),
            entry_fee=q2(decision.fee),
        )
    )
    prev_sellable = pos.sellable_qty
    pos.recompute_aggregates(trade_date=None)
    pos.sellable_qty = prev_sellable
    return out


def _consume_sell_lots_fifo(pos: PositionState, qty: int, dt: str) -> Tuple[Decimal, Decimal, Decimal]:
    """Consume sellable lots FIFO, returning (dividend tax, cost basis, allocated entry fees)."""
    rem = qty
    actual_div_tax = Decimal("0.00")
    consumed_cost = Decimal("0.00")
    consumed_entry_fee = Decimal("0.00")
    for lot in pos.lots:
        if rem <= 0:
            break
        if lot.qty <= 0 or not lot.is_sellable_on(dt):
            continue
        take = min(rem, lot.qty)
        consumed_cost += Decimal(take) * lot.cost_price
        fee_alloc = (
            lot.entry_fee if take == lot.qty
            else q4(lot.entry_fee * Decimal(take) / Decimal(lot.qty)) if lot.entry_fee > Decimal("0") else Decimal("0.0000")
        )
        lot.entry_fee = q4(max(Decimal("0.0000"), lot.entry_fee - fee_alloc))
        consumed_entry_fee = q4(consumed_entry_fee + fee_alloc)
        if lot.pending_cash_div > Decimal("0"):
            alloc = lot.pending_cash_div if take == lot.qty else q2(lot.pending_cash_div * Decimal(take) / Decimal(lot.qty))
            lot.pending_cash_div = q2(lot.pending_cash_div - alloc)
            actual_div_tax = q2(actual_div_tax + calc_dividend_tax(alloc, holding_calendar_days(lot.buy_date, dt)))
        lot.qty -= take
        rem -= take
    if rem != 0:
        raise ValueError(f"Lot sellable accounting mismatch on {pos.symbol}: leftover={rem}")
    return actual_div_tax, consumed_cost, consumed_entry_fee


def _apply_sell_fill(out: PortfolioState, decision: MatchDecision, sym: str, dt: str) -> PortfolioState:
    pos = out.positions.get(sym)
    if pos is None or pos.sellable_qty < decision.filled_qty:
        raise ValueError(f"Cannot apply SELL fill for {sym}: sellable={pos.sellable_qty if pos else 0}, qty={decision.filled_qty}")

    pos = pos.copy()
    actual_div_tax, consumed_cost, consumed_entry_fee = _consume_sell_lots_fifo(pos, decision.filled_qty, dt)
    entry_avg_cost = q4(consumed_cost / Decimal(decision.filled_qty))
    # Net proceeds may be negative (fees/tax above notional): debit the account rather than
    # silently clamping the credit at zero.
    proceeds = q2(decision.amount - decision.fee - actual_div_tax)
    out.cash_balance = q2(out.cash_balance + proceeds)
    out.total_fees = q2(out.total_fees + decision.fee)
    out.total_dividend_tax = q2(out.total_dividend_tax + actual_div_tax)

    exec_px = decision.exec_price or Decimal("0.00")
    gross_pnl = q2(exec_px * Decimal(decision.filled_qty) - consumed_cost)
    out.realized_trades.append(
        RealizedTrade(
            bot_id=out.bot_id,
            symbol=sym,
            sell_order_id=decision.order_id,
            qty=decision.filled_qty,
            entry_avg_cost=entry_avg_cost,
            exit_price=exec_px,
            gross_pnl=gross_pnl,
            fee=decision.fee,
            dividend_tax=actual_div_tax,
            net_pnl=q2(gross_pnl - decision.fee - actual_div_tax - consumed_entry_fee),
            trade_date=dt,
        )
    )
    pos.recompute_aggregates(trade_date=dt)
    if pos.total_qty <= 0:
        out.positions.pop(sym, None)
    else:
        out.positions[sym] = pos
    return out


def apply_fill(
    portfolio: PortfolioState,
    decision: MatchDecision,
    trade_date: str,
) -> PortfolioState:
    """Sole pure state transition applying a FILLED MatchDecision to PortfolioState."""
    out = portfolio.copy()
    if decision.status != "FILLED" or decision.exec_price is None or decision.filled_qty <= 0:
        return out
    dt = normalize_date_str(trade_date)
    sym = normalize_main_board_symbol(decision.symbol)
    if decision.side == "BUY":
        return _apply_buy_fill(out, decision, sym, dt)
    return _apply_sell_fill(out, decision, sym, dt)


def _normalize_quotes_map(
    quotes: Dict[str, Union[QuoteBar, Dict[str, Any]]]
) -> Dict[str, Union[QuoteBar, Dict[str, Any]]]:
    norm: Dict[str, Union[QuoteBar, Dict[str, Any]]] = {}
    for sym, q in quotes.items():
        try:
            norm[normalize_main_board_symbol(sym)] = q
        except ValueError:
            norm[sym] = q
    return norm


def _canon_or_raw(symbol: str) -> str:
    try:
        return normalize_main_board_symbol(symbol)
    except ValueError:
        return symbol


def match_batch(
    orders: Iterable[Union[OrderRequest, Dict[str, Any]]],
    quotes: Dict[str, Union[QuoteBar, Dict[str, Any]]],
    portfolio: PortfolioState,
    trade_date: str,
    *,
    limit_regimes: Optional[Dict[str, LimitRegime]] = None,
    participation_cap: Optional[Union[Decimal, float, str]] = None,
    slippage_rate: Union[Decimal, float, str] = DEFAULT_SLIPPAGE_RATE,
    include_transfer_fee: bool = False,
) -> Tuple[PortfolioState, List[MatchDecision]]:
    """Evaluate a batch of orders enforcing same-day SELL-before-BUY ordering."""
    dt = normalize_date_str(trade_date)
    ordered = sorted(
        (_coerce_order(o) for o in orders),
        key=lambda o: (0 if o.side == "SELL" else 1, o.order_id),
    )
    norm_quotes = _normalize_quotes_map(quotes)
    current = portfolio.copy()
    decisions: List[MatchDecision] = []

    for ord_req in ordered:
        if ord_req.trade_date != dt or ord_req.status != "PENDING":
            continue
        canon_sym = _canon_or_raw(ord_req.symbol)
        q = norm_quotes.get(canon_sym) or norm_quotes.get(ord_req.symbol)
        if q is None:
            continue
        reg = limit_regimes.get(canon_sym) if limit_regimes else None
        dec = try_match(
            ord_req,
            q,
            current,
            limit_regime=reg,
            participation_cap=participation_cap,
            slippage_rate=slippage_rate,
            include_transfer_fee=include_transfer_fee,
        )
        decisions.append(dec)
        if dec.status == "FILLED":
            current = apply_fill(current, dec, dt)
    return current, decisions


def unlock_t1_positions(portfolio: PortfolioState, trade_date: str) -> PortfolioState:
    """Unlock all T+1 / exchange-scheduled lots eligible for selling on trade_date."""
    dt = normalize_date_str(trade_date)
    out = portfolio.copy()
    for sym, pos in list(out.positions.items()):
        pos.recompute_aggregates(trade_date=dt)
        if pos.total_qty <= 0:
            out.positions.pop(sym, None)
    return out


def _estimate_reserved_order_px(
    ord_req: OrderRequest, quotes: Optional[Dict[str, Union[QuoteBar, Dict[str, Any]]]]
) -> Optional[Decimal]:
    for cand in (ord_req.cond_high, ord_req.cond_low):
        if cand is not None and cand > Decimal("0"):
            return cand
    q = quotes.get(_canon_or_raw(ord_req.symbol)) or quotes.get(ord_req.symbol) if quotes else None
    px_raw = (q.price if isinstance(q, QuoteBar) else q.get("price", 0)) if q is not None else None
    val = to_decimal(px_raw) if px_raw is not None else Decimal("0")
    return val if val > Decimal("0") else None


def compute_reserved_cash(
    pending_orders: Iterable[Union[OrderRequest, Dict[str, Any]]],
    trade_date: str,
    quotes: Optional[Dict[str, Union[QuoteBar, Dict[str, Any]]]] = None,
    include_transfer_fee: bool = False,
) -> Decimal:
    """Sum estimated notional + BUY fee strictly scoped to pending BUY orders on trade_date."""
    dt = normalize_date_str(trade_date)
    reserved = Decimal("0.00")
    for raw in pending_orders:
        ord_req = _coerce_order(raw)
        if ord_req.trade_date != dt or ord_req.side != "BUY" or ord_req.status != "PENDING":
            continue
        est_px = _estimate_reserved_order_px(ord_req, quotes)
        if est_px is not None:
            amt = q2(est_px * Decimal(ord_req.qty))
            reserved = q2(reserved + amt + calc_fee(amt, "BUY", include_transfer_fee=include_transfer_fee, trade_date=dt))
    return reserved


def _normalize_price_dict(
    prices: Optional[Dict[str, Union[Decimal, float, int, str]]]
) -> Dict[str, Decimal]:
    out: Dict[str, Decimal] = {}
    if not prices:
        return out
    for sym, px in prices.items():
        val = to_decimal(px)
        if val > Decimal("0"):
            out[_canon_or_raw(sym)] = val
    return out


def settle_eod_nav(
    portfolio: PortfolioState,
    trade_date: str,
    close_prices: Dict[str, Union[Decimal, float, int, str]],
    *,
    stale_close_prices: Optional[Dict[str, Union[Decimal, float, int, str]]] = None,
    allow_missing: bool = False,
) -> DailyNavRecord:
    """Compute end-of-day NAV with strict settle_quality audit (refuses silent avg_cost fallback)."""
    dt = normalize_date_str(trade_date)
    norm_closes = _normalize_price_dict(close_prices)
    norm_stale = _normalize_price_dict(stale_close_prices)

    market_value = Decimal("0.00")
    stale_symbols: List[str] = []
    missing_symbols: List[str] = []

    for sym, pos in sorted(portfolio.positions.items()):
        if pos.total_qty <= 0:
            continue
        if sym in norm_closes:
            market_value = q2(market_value + Decimal(pos.total_qty) * norm_closes[sym])
        elif sym in norm_stale:
            stale_symbols.append(sym)
            market_value = q2(market_value + Decimal(pos.total_qty) * norm_stale[sym])
        else:
            missing_symbols.append(sym)

    if missing_symbols:
        if not allow_missing:
            raise MissingSettlePriceError(f"Missing EOD close price on {dt} for bot={portfolio.bot_id}: {missing_symbols}")
        return DailyNavRecord(
            dt, portfolio.bot_id, q2(portfolio.cash_balance), None, None, None,
            q2(portfolio.total_fees), q2(portfolio.total_dividend_tax), "MISSING_PRICE", stale_symbols, missing_symbols,
        )

    total_equity = q2(portfolio.cash_balance + market_value)
    cum_ret = q6((total_equity - portfolio.initial_cash) / portfolio.initial_cash) if portfolio.initial_cash > Decimal("0") else Decimal("0.000000")
    quality = "STALE_CLOSE" if stale_symbols else "CLEAN"
    return DailyNavRecord(
        dt, portfolio.bot_id, q2(portfolio.cash_balance), market_value, total_equity, cum_ret,
        q2(portfolio.total_fees), q2(portfolio.total_dividend_tax), quality, stale_symbols, [],
    )
