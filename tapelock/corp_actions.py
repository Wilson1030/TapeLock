"""Corporate actions (ex-rights/ex-dividend, exchange unlock) and China individual dividend tax."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN
from typing import List, Tuple, Union

from tapelock.models import Lot, PortfolioState, PositionState
from tapelock.rules import normalize_date_str, q2, q4, to_decimal


@dataclass(frozen=True)
class CorporateAction:
    """Ex-rights / ex-dividend corporate action on a Main Board stock."""

    ex_date: str
    exchange: str
    cash_div_per_share: Decimal = Decimal("0.00")
    bonus_shares_per_share: Decimal = Decimal("0.00")
    transfer_shares_per_share: Decimal = Decimal("0.00")
    code: str = ""

    def __post_init__(self) -> None:
        ex = str(self.exchange).strip().lower()
        if ex not in ("sh", "sz"):
            raise ValueError(f"Invalid exchange for CorporateAction: {self.exchange!r}")
        object.__setattr__(self, "exchange", ex)
        object.__setattr__(self, "ex_date", normalize_date_str(self.ex_date))
        object.__setattr__(self, "cash_div_per_share", to_decimal(self.cash_div_per_share))
        object.__setattr__(self, "bonus_shares_per_share", to_decimal(self.bonus_shares_per_share))
        object.__setattr__(
            self, "transfer_shares_per_share", to_decimal(self.transfer_shares_per_share)
        )


def calc_ex_rights_ref_price(
    prev_close: Union[Decimal, float, int, str],
    action: CorporateAction,
) -> Decimal:
    """Compute exact SSE/SZSE ex-rights & ex-dividend reference price (除权除息参考价).

    Formula: (prev_close - cash_div_per_share) / (1 + bonus_shares_per_share + transfer_shares_per_share)
    Quantized to 0.01 RMB using ROUND_HALF_UP.
    """
    prev = to_decimal(prev_close)
    if prev <= Decimal("0"):
        raise ValueError(f"prev_close must be positive, got {prev_close!r}")
    denom = Decimal("1") + action.bonus_shares_per_share + action.transfer_shares_per_share
    if denom <= Decimal("0"):
        raise ValueError(f"Invalid share expansion denominator: {denom}")
    raw = (prev - action.cash_div_per_share) / denom
    if raw <= Decimal("0"):
        raise ValueError(f"Non-positive ex-rights reference price: {raw}")
    return q2(raw)


def calc_dividend_tax(
    cash_div_received: Union[Decimal, float, int, str],
    holding_calendar_days: int,
) -> Decimal:
    """Compute China individual dividend withholding tax strictly at SELL fill.

    Schedule (财税〔2015〕101号):
        - <= 30 calendar days: 20%
        - 31 .. 365 calendar days: 10%
        - > 365 calendar days: 0%
    """
    div_amt = to_decimal(cash_div_received)
    if div_amt <= Decimal("0"):
        return Decimal("0.00")
    days = int(holding_calendar_days)
    if days <= 30:
        rate = Decimal("0.20")
    elif days <= 365:
        rate = Decimal("0.10")
    else:
        rate = Decimal("0.00")
    return q2(div_amt * rate)


def holding_calendar_days(buy_date: str, sell_date: str) -> int:
    """Compute non-negative calendar holding days between buy_date and sell_date."""
    d_in = date.fromisoformat(normalize_date_str(buy_date))
    d_out = date.fromisoformat(normalize_date_str(sell_date))
    return max(0, (d_out - d_in).days)


def _rebase_lot(
    lot: Lot, action: CorporateAction, denom: Decimal, share_expansion: Decimal
) -> Tuple[List[Lot], Decimal]:
    """Rebase a single pre-ex-date lot and emit optional exchange-locked bonus lot."""
    lot_cash_div = q2(action.cash_div_per_share * Decimal(lot.qty))
    rebased_cost = q4(max(Decimal("0.0000"), (lot.cost_price - action.cash_div_per_share) / denom))
    bonus_qty = int((Decimal(lot.qty) * share_expansion).to_integral_value(rounding=ROUND_DOWN))
    out_lots = [
        Lot(
            qty=lot.qty,
            cost_price=rebased_cost,
            buy_date=lot.buy_date,
            unlock_after_date=lot.unlock_after_date,
            pending_cash_div=q2(lot.pending_cash_div + lot_cash_div),
        )
    ]
    if bonus_qty > 0:
        # Exchange unlock rule: SZ unlocks on ex-date R; SH unlocks on R+1.
        bonus_unlock = action.ex_date if action.exchange == "sh" else lot.unlock_after_date
        out_lots.append(
            Lot(
                qty=bonus_qty,
                cost_price=rebased_cost,
                buy_date=lot.buy_date,
                unlock_after_date=bonus_unlock,
                pending_cash_div=Decimal("0.00"),
            )
        )
    return out_lots, lot_cash_div


def apply_corporate_action(
    position: PositionState,
    action: CorporateAction,
    trade_date: str,
) -> Tuple[PositionState, Decimal]:
    """Apply corporate action to a PositionState on trade_date without mutating input."""
    dt = normalize_date_str(trade_date)
    pos = position.copy()
    if dt != action.ex_date or pos.total_qty <= 0:
        pos.recompute_aggregates(trade_date=dt)
        return pos, Decimal("0.00")

    share_expansion = action.bonus_shares_per_share + action.transfer_shares_per_share
    denom = Decimal("1") + share_expansion
    new_lots: List[Lot] = []
    total_cash_div = Decimal("0.00")

    for lot in pos.lots:
        if lot.qty <= 0:
            continue
        if lot.buy_date >= action.ex_date:
            new_lots.append(lot)
            continue
        rebased, lot_div = _rebase_lot(lot, action, denom, share_expansion)
        new_lots.extend(rebased)
        total_cash_div = q2(total_cash_div + lot_div)

    pos.lots = new_lots
    pos.recompute_aggregates(trade_date=dt)
    return pos, total_cash_div


def apply_corporate_action_to_portfolio(
    portfolio: PortfolioState,
    symbol: str,
    action: CorporateAction,
    trade_date: str,
) -> PortfolioState:
    """Apply a corporate action to a symbol inside PortfolioState and credit cash dividend."""
    out = portfolio.copy()
    pos = out.positions.get(symbol)
    if pos is None:
        return out
    updated_pos, cash_div = apply_corporate_action(pos, action, trade_date)
    out.positions[symbol] = updated_pos
    out.cash_balance = q2(out.cash_balance + cash_div)
    return out
