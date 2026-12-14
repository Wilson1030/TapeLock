"""China A-share Main Board (sh.60 / sz.00) market-physics rules and fee schedule."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from typing import Any, Dict, List, Optional, Tuple, Union

QUANT_2 = Decimal("0.01")
QUANT_4 = Decimal("0.0001")
QUANT_6 = Decimal("0.000001")

COMMISSION_RATE = Decimal("0.00025")
MIN_COMMISSION = Decimal("5.00")
STAMP_DUTY_RATE = Decimal("0.0005")
TRANSFER_FEE_RATE = Decimal("0.00001")

_MAIN_BOARD_RE = re.compile(r"^(?:sh\.60|sz\.00)[0-9]{4}$", re.ASCII)
_BARE_MAIN_BOARD_RE = re.compile(r"^(?:60|00)[0-9]{4}$", re.ASCII)

ST_EFFECTIVE_DATE = "1998-04-22"
PRICE_LIMIT_EFFECTIVE_DATE = "1996-12-16"
REGISTRATION_IPO_EFFECTIVE_DATE = "2023-04-10"
ST_TEN_PCT_EFFECTIVE_DATE = "2026-07-06"


def to_decimal(value: Any) -> Decimal:
    """Convert numeric or string values cleanly into Decimal."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def q2(value: Any) -> Decimal:
    """Quantize monetary/price value to 2 decimal places using ROUND_HALF_UP."""
    return to_decimal(value).quantize(QUANT_2, rounding=ROUND_HALF_UP)


def q4(value: Any) -> Decimal:
    """Quantize average cost to 4 decimal places using ROUND_HALF_UP."""
    return to_decimal(value).quantize(QUANT_4, rounding=ROUND_HALF_UP)


def q6(value: Any) -> Decimal:
    """Quantize return/drawdown metrics to 6 decimal places using ROUND_HALF_UP."""
    return to_decimal(value).quantize(QUANT_6, rounding=ROUND_HALF_UP)


def normalize_date_str(trade_date: Union[str, date]) -> str:
    """Normalize a date or YYYY-MM-DD string to ISO YYYY-MM-DD."""
    if isinstance(trade_date, date):
        return trade_date.isoformat()
    s = str(trade_date).strip()
    if len(s) >= 10:
        s = s[:10]
    date.fromisoformat(s)
    return s


def is_main_board_stock(code: str) -> bool:
    """Validate strictly exchange-prefixed Shanghai/Shenzhen Main Board stock codes.

    Accepts 'sh.60xxxx' or 'sz.00xxxx'. Rejects bare 6-digit symbols, indices
    ('sh.000001'), ChiNext ('sz.300xxx'), STAR ('sh.688xxx'), ETFs ('sh.51xxxx',
    'sz.159xxx'), and BSE ('bj.xxxxxx').
    """
    if not isinstance(code, str):
        return False
    return bool(_MAIN_BOARD_RE.match(code.strip().lower()))


def parse_main_board_code(code: str) -> Tuple[str, str]:
    """Parse an exchange-prefixed Main Board code into (exchange, 6-digit symbol)."""
    if not is_main_board_stock(code):
        raise ValueError(f"Not a valid Main Board stock code (expected sh.60xxxx/sz.00xxxx): {code!r}")
    norm = code.strip().lower()
    exchange, symbol = norm.split(".", 1)
    return exchange, symbol


def normalize_main_board_symbol(symbol: str) -> str:
    """Convert a bare 6-digit Main Board symbol or prefixed code into canonical 'sh.60xxxx'/'sz.00xxxx'."""
    if not isinstance(symbol, str):
        raise ValueError(f"Invalid symbol type: {symbol!r}")
    s = symbol.strip().lower()
    if _MAIN_BOARD_RE.match(s):
        return s
    if _BARE_MAIN_BOARD_RE.match(s):
        prefix = "sh" if s.startswith("60") else "sz"
        return f"{prefix}.{s}"
    raise ValueError(f"Symbol is not a Shanghai/Shenzhen Main Board stock: {symbol!r}")


def _ipo_price_limits(
    dt: str, ref: Decimal, trading_day_index: Optional[int]
) -> Optional[Tuple[Optional[Decimal], Optional[Decimal]]]:
    """Return IPO price-limit tuple if IPO rule applies on dt, else None to fall through."""
    if dt >= REGISTRATION_IPO_EFFECTIVE_DATE:
        if trading_day_index is None or 1 <= trading_day_index <= 5:
            return None, None
        return None
    if trading_day_index is None or trading_day_index == 1:
        return q2(ref * Decimal("1.44")), q2(ref * Decimal("0.64"))
    return None


def _validate_limit_inputs(exchange: str, trade_date: Union[str, date], ref_price: Any) -> Tuple[str, Decimal]:
    ex = str(exchange).strip().lower()
    if ex not in ("sh", "sz"):
        raise ValueError(f"Invalid Main Board exchange: {exchange!r}")
    dt = normalize_date_str(trade_date)
    ref = to_decimal(ref_price)
    if ref <= Decimal("0"):
        raise ValueError(f"ref_price must be positive, got {ref_price!r}")
    return dt, ref


def get_price_limits(
    exchange: str,
    trade_date: Union[str, date],
    ref_price: Union[Decimal, float, int, str],
    event_type: str = "NORMAL",
    *,
    is_st: bool = False,
    trading_day_index: Optional[int] = None,
) -> Tuple[Optional[Decimal], Optional[Decimal]]:
    """Return (limit_up, limit_down) prices for a Main Board stock under bitemporal rules."""
    dt, ref = _validate_limit_inputs(exchange, trade_date, ref_price)
    ev = str(event_type or "NORMAL").strip().upper()
    if dt < PRICE_LIMIT_EFFECTIVE_DATE or ev in ("DELISTING_DAY1", "RELISTING_DAY1", "NO_LIMIT", "IPO_NO_LIMIT"):
        return None, None
    if ev in ("IPO", "IPO_DAY1"):
        ipo_lim = _ipo_price_limits(dt, ref, trading_day_index)
        if ipo_lim is not None:
            return ipo_lim

    st_active = (is_st or ev in ("ST", "RISK_WARNING")) and dt >= ST_EFFECTIVE_DATE
    rate = Decimal("0.05") if (st_active and dt < ST_TEN_PCT_EFFECTIVE_DATE) else Decimal("0.10")
    return q2(ref * (Decimal("1") + rate)), q2(ref * (Decimal("1") - rate))


def calc_fee(
    amount: Union[Decimal, float, int, str],
    side: str,
    include_transfer_fee: bool = False,
) -> Decimal:
    """Calculate A-share trading fee using exact Decimal ROUND_HALF_UP.

    - Commission: 0.025% with 5.00 RMB minimum per order (BUY and SELL).
    - Stamp duty: 0.05% on SELL only.
    - Transfer fee (optional): 0.001% (BUY and SELL) when include_transfer_fee=True.
    """
    side_clean = str(side).strip().upper()
    if side_clean not in ("BUY", "SELL"):
        raise ValueError(f"Invalid side: {side!r}")

    amt = to_decimal(amount)
    if amt <= Decimal("0"):
        return Decimal("0.00")

    comm_raw = q2(amt * COMMISSION_RATE)
    commission = max(MIN_COMMISSION, comm_raw)
    stamp_duty = q2(amt * STAMP_DUTY_RATE) if side_clean == "SELL" else Decimal("0.00")
    transfer_fee = q2(amt * TRANSFER_FEE_RATE) if include_transfer_fee else Decimal("0.00")
    return q2(commission + stamp_duty + transfer_fee)


_REGIME_SPECS: Tuple[Tuple[str, str, str, str, Optional[float], Optional[float], str], ...] = (
    ("pre_limit", "NORMAL", "1990-12-19", "1996-12-15", None, None, "Pre-price-limit era"),
    ("normal_10pct", "NORMAL", "1996-12-16", "9999-12-31", 0.10, -0.10, "Standard Main Board +/-10%"),
    ("st_5pct", "ST", "1998-04-22", "2026-07-05", 0.05, -0.05, "Main Board ST/*ST +/-5%"),
    ("st_10pct", "ST", "2026-07-06", "9999-12-31", 0.10, -0.10, "Main Board risk-warning +/-10% (Apr 24, 2026 CSRC/SSE/SZSE reform)"),
    ("ipo_pre_reg_day1", "IPO_DAY1", "1996-12-16", "2023-04-09", 0.44, -0.36, "Pre-registration Main Board IPO day-1 +44%/-36% cap"),
    ("ipo_reg_5d", "IPO", "2023-04-10", "9999-12-31", None, None, "Registration-era Main Board IPO first 5 trading days no price limit"),
    ("delisting_day1", "DELISTING_DAY1", "1996-12-16", "9999-12-31", None, None, "First day of delisting arrangement period: no price limit"),
    ("relisting_day1", "RELISTING_DAY1", "1996-12-16", "9999-12-31", None, None, "First day of relisting: no price limit"),
)


def get_regime_schedule() -> List[Dict[str, Any]]:
    """Return the materialized bitemporal price-limit regime table for dim_regime_limits."""
    rows: List[Dict[str, Any]] = []
    for ex in ("sh", "sz"):
        for suffix, ev, eff_from, eff_to, up_pct, dn_pct, notes in _REGIME_SPECS:
            rows.append(
                {
                    "regime_id": f"{ex}_{suffix}",
                    "exchange": ex,
                    "event_type": ev,
                    "effective_from": eff_from,
                    "effective_to": eff_to,
                    "limit_up_pct": up_pct,
                    "limit_down_pct": dn_pct,
                    "notes": notes,
                }
            )
    return rows
