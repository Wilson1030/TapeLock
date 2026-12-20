"""China A-share Main Board (sh.60 / sz.00) market-physics rules and fee schedule."""

from __future__ import annotations

from datetime import date, datetime, timedelta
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

# Stamp duty was halved from 0.10% to 0.05% effective 2023-08-28 (MOF/STA Notice 2023 No.39).
STAMP_DUTY_HALVED_EFFECTIVE_DATE = "2023-08-28"
STAMP_DUTY_RATE_LEGACY = Decimal("0.0010")

_MAIN_BOARD_RE = re.compile(r"^(?:sh\.60|sz\.00)[0-9]{4}$", re.ASCII)
_BARE_MAIN_BOARD_RE = re.compile(r"^(?:60|00)[0-9]{4}$", re.ASCII)

ST_EFFECTIVE_DATE = "1998-04-22"
PRICE_LIMIT_EFFECTIVE_DATE = "1996-12-16"
REGISTRATION_IPO_EFFECTIVE_DATE = "2023-04-10"
ST_TEN_PCT_EFFECTIVE_DATE = "2026-07-06"

# Statutory SSE/SZSE market holidays used to synthesise forward sessions beyond
# published calendar coverage (calendar refresh can lag the latest session).
CN_MARKET_HOLIDAYS: frozenset[str] = frozenset({
    # 2024
    "2024-01-01", "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16",
    "2024-04-04", "2024-04-05", "2024-05-01", "2024-05-02", "2024-05-03",
    "2024-06-10", "2024-09-16", "2024-09-17",
    "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07",
    # 2025
    "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04",
    "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05", "2025-06-02",
    "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
    # 2026
    "2026-01-01", "2026-01-02",
    "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-23",
    "2026-04-06", "2026-05-01", "2026-05-04", "2026-05-05", "2026-06-19", "2026-09-25",
    "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027
    "2027-01-01", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12",
    "2027-04-05", "2027-05-03", "2027-05-04", "2027-05-05", "2027-06-09", "2027-09-15",
    "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
})


def is_cn_trading_day(trade_date: Union[str, date]) -> bool:
    """Return True when trade_date is a weekday that is not a statutory market holiday."""
    dt = normalize_date_str(trade_date)
    if date.fromisoformat(dt).weekday() >= 5:
        return False
    return dt not in CN_MARKET_HOLIDAYS


def next_cn_trading_day(after_date: Union[str, date]) -> str:
    """Return the first trading session strictly after after_date (holiday-calendar aware)."""
    nxt = date.fromisoformat(normalize_date_str(after_date)) + timedelta(days=1)
    for _ in range(30):
        if is_cn_trading_day(nxt):
            return nxt.isoformat()
        nxt += timedelta(days=1)
    return nxt.isoformat()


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
    """Normalize a date or YYYY-MM-DD string to ISO YYYY-MM-DD (time components always stripped).

    `datetime` (and its pandas.Timestamp subclass) is a subclass of `date`, whose `.isoformat()`
    keeps the time part (`2026-01-05T14:40:00`). Left in place, that string breaks T+1 string
    comparisons such as `Lot.is_sellable_on()` (`'2026-01-05T14:40:00' > '2026-01-05'`), so any
    datetime-like input is collapsed to a pure calendar date.
    """
    if isinstance(trade_date, datetime):
        return trade_date.date().isoformat()
    if isinstance(trade_date, date):
        return trade_date.isoformat()
    s = str(trade_date).strip()
    for sep in ("T", " "):
        if sep in s:
            s = s.split(sep, 1)[0]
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
    """Return IPO price-limit tuple if IPO rule applies on dt, else None to fall through.

    `trading_day_index` is required: without it an IPO rule cannot be attributed to a
    specific listing session, so the caller falls through to the standard limits.
    """
    if trading_day_index is None:
        return None
    if dt >= REGISTRATION_IPO_EFFECTIVE_DATE:
        if 1 <= trading_day_index <= 5:
            return None, None
        return None
    if trading_day_index == 1:
        return q2(ref * Decimal("1.44")), q2(ref * Decimal("0.64"))
    return None


def _ipo_event_day_index(event_type: str, trading_day_index: Optional[int]) -> Optional[int]:
    """IPO_DAY1 pins the index to day 1; generic IPO requires an explicit trading_day_index."""
    if event_type == "IPO_DAY1":
        return 1 if trading_day_index is None else int(trading_day_index)
    return None if trading_day_index is None else int(trading_day_index)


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
        ipo_lim = _ipo_price_limits(dt, ref, _ipo_event_day_index(ev, trading_day_index))
        if ipo_lim is not None:
            return ipo_lim

    st_active = (is_st or ev in ("ST", "RISK_WARNING")) and dt >= ST_EFFECTIVE_DATE
    rate = Decimal("0.05") if (st_active and dt < ST_TEN_PCT_EFFECTIVE_DATE) else Decimal("0.10")
    return q2(ref * (Decimal("1") + rate)), q2(ref * (Decimal("1") - rate))


def stamp_duty_rate(trade_date: Optional[Union[str, date]] = None) -> Decimal:
    """Return the statutory SELL-side stamp duty rate for ``trade_date``.

    0.10% through 2023-08-27 and 0.05% from 2023-08-28 onward. ``None`` keeps the
    current (post-2023-08-28) rate for backward compatibility.
    """
    if trade_date is None:
        return STAMP_DUTY_RATE
    dt = normalize_date_str(trade_date) if not isinstance(trade_date, date) else trade_date.isoformat()
    return STAMP_DUTY_RATE_LEGACY if dt < STAMP_DUTY_HALVED_EFFECTIVE_DATE else STAMP_DUTY_RATE


def calc_fee(
    amount: Union[Decimal, float, int, str],
    side: str,
    include_transfer_fee: bool = False,
    trade_date: Optional[Union[str, date]] = None,
) -> Decimal:
    """Calculate A-share trading fee using exact Decimal ROUND_HALF_UP.

    - Commission: 0.025% with 5.00 RMB minimum per order (BUY and SELL).
    - Stamp duty: 0.10% on SELL through 2023-08-27, 0.05% from 2023-08-28 on.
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
    rate = stamp_duty_rate(trade_date)
    stamp_duty = q2(amt * rate) if side_clean == "SELL" else Decimal("0.00")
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
