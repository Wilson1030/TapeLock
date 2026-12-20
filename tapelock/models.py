"""Core immutable-friendly domain models for TapeLock market-physics engine."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Dict, List, Optional


@dataclass
class Lot:
    """A FIFO share lot tracking acquisition date, unlock date, and unsettled dividend base."""

    qty: int
    cost_price: Decimal
    buy_date: str
    unlock_after_date: str
    pending_cash_div: Decimal = Decimal("0.00")
    entry_fee: Decimal = Decimal("0.00")

    def is_sellable_on(self, trade_date: str) -> bool:
        """Return True when this lot has unlocked for selling on trade_date."""
        return trade_date > self.unlock_after_date

    def copy(self) -> "Lot":
        return replace(self)


@dataclass
class PositionState:
    """Position state for a single Main Board symbol inside a portfolio."""

    symbol: str
    lots: List[Lot] = field(default_factory=list)
    total_qty: int = 0
    sellable_qty: int = 0
    avg_cost: Decimal = Decimal("0.0000")

    def recompute_aggregates(self, trade_date: Optional[str] = None) -> None:
        """Recompute total_qty, sellable_qty (if trade_date given), and weighted avg_cost."""
        self.lots = [lot for lot in self.lots if lot.qty > 0]
        self.total_qty = sum(lot.qty for lot in self.lots)
        if trade_date is not None:
            self.sellable_qty = sum(lot.qty for lot in self.lots if lot.is_sellable_on(trade_date))
        if self.total_qty > 0:
            total_cost = sum(lot.cost_price * Decimal(lot.qty) for lot in self.lots)
            self.avg_cost = (total_cost / Decimal(self.total_qty)).quantize(Decimal("0.0001"))
        else:
            self.avg_cost = Decimal("0.0000")
            self.sellable_qty = 0

    def copy(self) -> "PositionState":
        return PositionState(
            symbol=self.symbol,
            lots=[lot.copy() for lot in self.lots],
            total_qty=self.total_qty,
            sellable_qty=self.sellable_qty,
            avg_cost=self.avg_cost,
        )


@dataclass
class RealizedTrade:
    """Realized trade record generated on a SELL fill."""

    bot_id: str
    symbol: str
    sell_order_id: int
    qty: int
    entry_avg_cost: Decimal
    exit_price: Decimal
    gross_pnl: Decimal
    fee: Decimal
    dividend_tax: Decimal
    net_pnl: Decimal
    trade_date: str


@dataclass
class PortfolioState:
    """Complete account state for a single bot/account."""

    bot_id: str
    cash_balance: Decimal
    initial_cash: Decimal = Decimal("100000.00")
    positions: Dict[str, PositionState] = field(default_factory=dict)
    total_fees: Decimal = Decimal("0.00")
    total_dividend_tax: Decimal = Decimal("0.00")
    realized_trades: List[RealizedTrade] = field(default_factory=list)

    def copy(self) -> "PortfolioState":
        return PortfolioState(
            bot_id=self.bot_id,
            cash_balance=self.cash_balance,
            initial_cash=self.initial_cash,
            positions={k: v.copy() for k, v in self.positions.items()},
            total_fees=self.total_fees,
            total_dividend_tax=self.total_dividend_tax,
            realized_trades=list(self.realized_trades),
        )


@dataclass
class OrderRequest:
    """Order submitted to the pure matcher."""

    order_id: int
    bot_id: str
    trade_date: str
    symbol: str
    side: str
    order_type: str
    qty: int
    cond_low: Optional[Decimal] = None
    cond_high: Optional[Decimal] = None
    status: str = "PENDING"
    reason: str = ""
    invalidation_rule: str = ""
    stop_price: Optional[Decimal] = None
    exit_type: Optional[str] = None
    created_at: Optional[str] = None
    # Wave 7B: optional TRAILING_STOP retrace fraction (0 < trail_pct < 1); the tracked peak
    # price travels in `stop_price` so the matcher stays pure and stateless.
    trail_pct: Optional[Decimal] = None


@dataclass
class QuoteBar:
    """Unified intraday quote tick or daily bar input for try_match."""

    symbol: str
    trade_date: str
    open: Decimal
    price: Decimal
    prev_close: Decimal
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    close: Optional[Decimal] = None
    ex_rights_ref_price: Optional[Decimal] = None
    volume: Optional[Decimal] = None
    amount: Optional[Decimal] = None
    adv_20d: Optional[Decimal] = None
    is_suspended: bool = False
    is_st: bool = False
    is_open_tick: bool = False
    is_closing_auction: bool = False
    event_type: str = "NORMAL"
    trading_day_index: Optional[int] = None
    in_universe: bool = True
    ts: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            not self.is_closing_auction
            and isinstance(self.ts, str)
            and len(self.ts) >= 19
            and ("14:57:00" <= self.ts[11:19] <= "15:00:00")
        ):
            self.is_closing_auction = True


@dataclass
class LimitRegime:
    """Resolved price-limit bounds for an order evaluation."""

    limit_up: Optional[Decimal]
    limit_down: Optional[Decimal]
    event_type: str = "NORMAL"


@dataclass
class MatchDecision:
    """Deterministic output of pure stateless try_match."""

    order_id: int
    bot_id: str
    symbol: str
    side: str
    status: str  # FILLED, WAIT, EXPIRED, REJECTED
    exec_price: Optional[Decimal] = None
    filled_qty: int = 0
    amount: Decimal = Decimal("0.00")
    fee: Decimal = Decimal("0.00")
    dividend_tax: Decimal = Decimal("0.00")
    reject_reason: str = ""
    slippage_rate: Decimal = Decimal("0.0015")


@dataclass
class DailyNavRecord:
    """End-of-day NAV valuation with settle-quality audit metadata."""

    trade_date: str
    bot_id: str
    cash_balance: Decimal
    market_value: Optional[Decimal]
    total_equity: Optional[Decimal]
    cum_return: Optional[Decimal]
    total_fees: Decimal
    total_dividend_tax: Decimal
    settle_quality: str  # CLEAN, STALE_CLOSE, MISSING_PRICE
    stale_symbols: List[str] = field(default_factory=list)
    missing_symbols: List[str] = field(default_factory=list)
