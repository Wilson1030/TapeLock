"""60-trading-day sealed shadow arena and Tencent batch quote adapter."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import requests

from tapelock.engine import (
    DEFAULT_SLIPPAGE_RATE,
    apply_fill,
    settle_eod_nav,
    try_match,
    unlock_t1_positions,
)
from tapelock.judge import (
    DEFAULT_DSR_THRESHOLD,
    DEFAULT_PBO_THRESHOLD,
    JudgeVerdict,
    TrialLedger,
    _daily_log_growth_uplift,
    _simultaneous_block_bootstrap_lcb,
    compute_incumbent_e_process,
    evaluate_candidate,
)
from tapelock.models import Lot, MatchDecision, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.rules import (
    calc_fee,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    parse_main_board_code,
    q2,
    q4,
    to_decimal,
)
from tapelock.sandbox import TRACK_B_DEFAULT_CAPITAL, TRACK_B_MAX_PRICE_RMB

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)
DEFAULT_TRACK_A_CAPITAL = Decimal("1000000.00")
TRACK_A_MIN_SHADOW_SESSIONS = 10
TRACK_B_MIN_SHADOW_SESSIONS = 5
TRACK_A_MIN_ROUND_TRIPS = 2
TRACK_B_MIN_ROUND_TRIPS = 1
DEFAULT_SHADOW_MIN_SESSIONS = TRACK_A_MIN_SHADOW_SESSIONS
MAX_QUOTE_AGE_SECONDS = 60.0
DEFAULT_SLIPPAGE_ENVELOPE_BPS = 50.0
_CAPTURE_WIN_START = "14:40:00"
_CAPTURE_WIN_END = "14:44:59"
_POST_CLOSE_CUTOFF = "15:00:00"


def default_min_sessions_for_track(track: str) -> int:
    return TRACK_B_MIN_SHADOW_SESSIONS if str(track or "A").strip().upper() == "B" else TRACK_A_MIN_SHADOW_SESSIONS


def default_min_round_trips_for_track(track: str) -> int:
    return TRACK_B_MIN_ROUND_TRIPS if str(track or "A").strip().upper() == "B" else TRACK_A_MIN_ROUND_TRIPS
TENCENT_BATCH_URL = "https://qt.gtimg.cn/q="
TENCENT_CHUNK_SIZE = 50
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


@dataclass(frozen=True)
class LiveQuote:
    """Normalized Main Board live quote parsed from Tencent qt.gtimg.cn or 14:40 archive."""

    symbol: str
    code_6: str
    name: str
    price: Decimal
    prev_close: Decimal
    open: Decimal
    high: Decimal
    low: Decimal
    volume: Decimal
    amount: Decimal
    is_suspended: bool
    is_st: bool
    beijing_ts: str
    trade_date: str

    def to_quote_bar(
        self,
        *,
        in_universe: bool = True,
        adv_20d: Optional[Decimal] = None,
        ex_rights_ref_price: Optional[Decimal] = None,
        is_closing_auction: bool = False,
        is_open_tick: bool = False,
        trading_day_index: Optional[int] = None,
        event_type: str = "NORMAL",
    ) -> QuoteBar:
        """Convert this LiveQuote into a deterministic QuoteBar for tapelock.engine.try_match."""
        return QuoteBar(
            symbol=self.symbol,
            trade_date=self.trade_date,
            open=self.open,
            price=self.price,
            prev_close=self.prev_close,
            high=self.high if self.high > Decimal("0") else None,
            low=self.low if self.low > Decimal("0") else None,
            close=self.price if self.price > Decimal("0") else None,
            ex_rights_ref_price=ex_rights_ref_price,
            volume=self.volume if self.volume > Decimal("0") else None,
            amount=self.amount if self.amount > Decimal("0") else None,
            adv_20d=adv_20d,
            is_suspended=self.is_suspended,
            is_st=self.is_st,
            is_open_tick=is_open_tick,
            is_closing_auction=is_closing_auction,
            event_type=event_type,
            trading_day_index=trading_day_index,
            in_universe=in_universe,
            ts=self.beijing_ts,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "code_6": self.code_6,
            "name": self.name,
            "price": str(self.price),
            "prev_close": str(self.prev_close),
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "volume": str(self.volume),
            "amount": str(self.amount),
            "is_suspended": self.is_suspended,
            "is_st": self.is_st,
            "beijing_ts": self.beijing_ts,
            "trade_date": self.trade_date,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LiveQuote":
        sym = normalize_main_board_symbol(str(data["symbol"]))
        _, code_6 = parse_main_board_code(sym)
        return cls(
            symbol=sym,
            code_6=str(data.get("code_6") or code_6),
            name=str(data.get("name", "")),
            price=q2(data["price"]),
            prev_close=q2(data["prev_close"]),
            open=q2(data["open"]),
            high=q2(data.get("high", data["price"])),
            low=q2(data.get("low", data["price"])),
            volume=to_decimal(data.get("volume", "0")),
            amount=q2(data.get("amount", "0")),
            is_suspended=bool(data.get("is_suspended", False)),
            is_st=bool(data.get("is_st", False)),
            beijing_ts=str(data.get("beijing_ts", "")),
            trade_date=normalize_date_str(str(data["trade_date"])),
        )


def _now_bjt() -> datetime:
    return datetime.now(BJT)


def _now_iso_bjt() -> str:
    return _now_bjt().isoformat(timespec="seconds")


def _dec_or_zero(raw: Optional[str]) -> Decimal:
    if raw is None:
        return Decimal("0.00")
    s = str(raw).strip()
    if not s or s.lower() in ("none", "nan", "null", "--"):
        return Decimal("0.00")
    try:
        return to_decimal(s)
    except Exception:
        return Decimal("0.00")


def _parse_strict_decimal(raw: Optional[str], field_name: str) -> Decimal:
    s = str(raw or "").strip()
    if not s or s.lower() in ("none", "nan", "null", "--"):
        raise ValueError(f"Missing numeric Tencent field {field_name!r}")
    val = to_decimal(s)
    if not val.is_finite():
        raise ValueError(f"Non-finite Tencent field {field_name!r}: {raw!r}")
    return val


_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|([+-])(\d{2})(?::?(\d{2}))?)?$"
)


def _parse_tencent_ts(raw_ts: str) -> Tuple[str, str]:  # CHANGED
    s = raw_ts.strip()
    if len(s) == 14 and s.isdigit():
        dt = datetime.strptime(s, "%Y%m%d%H%M%S")
    elif len(s) >= 19:
        m = _ISO_TS_RE.match(s)
        if m is None:
            raise ValueError(f"Invalid Tencent quote timestamp: {raw_ts!r}")
        if m.group(2) is not None:
            tz_h, tz_m = int(m.group(2)), int(m.group(3) or "0")
            if tz_h > 23 or tz_m > 59:
                raise ValueError(f"Invalid Tencent quote timezone offset: {raw_ts!r}")
        dt = datetime.fromisoformat(s.replace(" ", "T").replace("Z", "+00:00"))
    else:
        raise ValueError(f"Invalid Tencent quote timestamp: {raw_ts!r}")
    dt_bjt = dt.replace(tzinfo=BJT) if dt.tzinfo is None else dt.astimezone(BJT)
    return dt_bjt.isoformat(timespec="seconds"), dt_bjt.date().isoformat()


def _extract_tencent_volume_amount(parts: Sequence[str]) -> Tuple[Decimal, Decimal]:
    if len(parts) > 36 and parts[36].strip():
        vol_raw = parts[36]
    elif len(parts) > 6:
        vol_raw = parts[6]
    else:
        vol_raw = "0"
    volume_shares = _dec_or_zero(vol_raw) * Decimal("100")
    amt_wan = _dec_or_zero(parts[37]) if len(parts) > 37 else Decimal("0")
    amount_rmb = q2(amt_wan * Decimal("10000"))
    if amount_rmb <= Decimal("0") and len(parts) > 35 and "/" in parts[35]:
        seg = parts[35].split("/")
        if len(seg) >= 3:
            amount_rmb = q2(_dec_or_zero(seg[2]))
    return volume_shares, amount_rmb


def _is_tencent_suspended(parts: Sequence[str], name: str, price: Decimal, open_px: Decimal) -> bool:
    if price <= Decimal("0") or open_px <= Decimal("0") or "停牌" in name:
        return True
    return len(parts) > 40 and parts[40].strip().upper() in ("S", "D", "P")


def _opt_field_px(parts: Sequence[str], idx: int, fallback: Decimal) -> Decimal:
    if len(parts) <= idx:
        return fallback
    val = _dec_or_zero(parts[idx])
    return q2(val) if val > Decimal("0") else fallback


def _parse_tencent_line(
    line: str, tc_to_symbol: Mapping[str, str]  # CHANGED
) -> Optional[LiveQuote]:
    if "=" not in line or "~" not in line:
        return None
    lhs, rhs = line.split("=", 1)
    canon_sym = tc_to_symbol.get(lhs.replace("v_", "").strip().lower())
    if canon_sym is None:
        return None
    parts = rhs.strip().rstrip(";").strip('"').split("~")
    if len(parts) < 31:  # CHANGED: field 30 is the required exchange timestamp.
        raise ValueError(f"Malformed Tencent quote row for {canon_sym}: expected >= 31 fields, got {len(parts)}")

    _, code_6 = parse_main_board_code(canon_sym)
    name = parts[1].strip()
    price = q2(_parse_strict_decimal(parts[3], "price"))
    prev_close = q2(_parse_strict_decimal(parts[4], "prev_close"))
    open_px = q2(_parse_strict_decimal(parts[5], "open"))
    high_px = _opt_field_px(parts, 33, price)
    low_px = _opt_field_px(parts, 34, price)
    volume_shares, amount_rmb = _extract_tencent_volume_amount(parts)
    beijing_ts, trade_date = _parse_tencent_ts(parts[30])  # CHANGED
    return LiveQuote(
        symbol=canon_sym, code_6=code_6, name=name, price=price, prev_close=prev_close, open=open_px,
        high=high_px, low=low_px, volume=volume_shares, amount=amount_rmb,
        is_suspended=_is_tencent_suspended(parts, name, price, open_px),
        is_st="ST" in name.upper(), beijing_ts=beijing_ts, trade_date=trade_date,
    )


def _build_tc_symbol_map(symbols: Sequence[str]) -> Dict[str, str]:
    tc_to_symbol: Dict[str, str] = {}
    for raw in symbols:
        try:
            canon = normalize_main_board_symbol(raw)
        except ValueError:
            continue
        if is_main_board_stock(canon):
            ex, code_6 = parse_main_board_code(canon)
            tc_to_symbol[f"{ex}{code_6}"] = canon
    return tc_to_symbol


def parse_tencent_payload(
    text: str,
    symbols: Sequence[str],
    *,
    now_bjt: Optional[datetime] = None,
) -> Dict[str, LiveQuote]:
    """Parse Tencent quote rows using their own timestamps. Retain now_bjt for caller compatibility."""  # CHANGED
    tc_to_symbol = _build_tc_symbol_map(symbols)
    if not tc_to_symbol:
        return {}

    out: Dict[str, LiveQuote] = {}
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            quote = _parse_tencent_line(line, tc_to_symbol)  # CHANGED
        except Exception as exc:
            logger.warning("Skipping malformed Tencent quote line: %s (%s)", line[:120], exc)
            continue
        if quote is not None:
            out[quote.symbol] = quote
    return out


def fetch_tencent_batch_quotes(
    symbols: Sequence[str],
    timeout: float = 8.0,
    *,
    fetcher: Optional[Callable[[str, float], str]] = None,
    chunk_size: int = TENCENT_CHUNK_SIZE,
) -> Dict[str, LiveQuote]:
    """Fetch batch live quotes from https://qt.gtimg.cn/q=... with injectable HTTP fetcher."""
    tc_keys: List[str] = []
    seen = set()
    canon_list: List[str] = []
    for raw in symbols:
        try:
            canon = normalize_main_board_symbol(raw)
        except ValueError:
            continue
        if is_main_board_stock(canon) and canon not in seen:
            seen.add(canon)
            canon_list.append(canon)
            ex, code_6 = parse_main_board_code(canon)
            tc_keys.append(f"{ex}{code_6}")
    if not tc_keys:
        return {}

    out: Dict[str, LiveQuote] = {}
    step = max(1, int(chunk_size))

    def _http_get(url: str, req_timeout: float) -> str:
        resp = requests.get(url, timeout=req_timeout, headers=_DEFAULT_HEADERS)
        resp.raise_for_status()
        return resp.content.decode("gbk", errors="replace")

    fetch_fn = fetcher or _http_get
    for i in range(0, len(tc_keys), step):
        url = f"{TENCENT_BATCH_URL}{','.join(tc_keys[i : i + step])}"
        payload = fetch_fn(url, float(timeout))
        out.update(parse_tencent_payload(payload, canon_list))
    return out


def _atomic_write_json(payload: Mapping[str, Any], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _quote_matches_trade_date(
    sym: str, q: Union[LiveQuote, QuoteBar, Mapping[str, Any]], dt: str
) -> bool:
    if isinstance(q, QuoteBar):  # CHANGED
        raw_dt = str(q.trade_date or "").strip() or str(q.ts or "").strip()
        if not raw_dt:
            return False
    else:
        raw_dt = q.trade_date if isinstance(q, LiveQuote) else q.get("trade_date")
    if raw_dt is None or str(raw_dt).strip() == "":
        return True
    try:
        return normalize_date_str(str(raw_dt)) == dt
    except ValueError:
        logger.warning("Dropping quote with invalid trade_date for %s: %r", sym, raw_dt)
        return False


def _parse_iso_bjt_opt(raw_ts: Any) -> Optional[datetime]:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    try:
        dt_obj = datetime.fromisoformat(s.replace(" ", "T").replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt_obj.replace(tzinfo=BJT) if dt_obj.tzinfo is None else dt_obj.astimezone(BJT)


def _prov_fail(status: str, captured_at: str = "", age: Optional[float] = None, checked: int = 0) -> Dict[str, Any]:
    return {
        "provenance_valid": False, "provenance_status": status,
        "captured_at": captured_at, "max_quote_age_sec": age, "checked_count": checked,
    }


def _validate_capture_ts(trade_date: str, captured_at_bjt: Optional[str]) -> Tuple[Optional[datetime], Optional[Dict[str, Any]]]:
    eff_ts = _now_iso_bjt() if captured_at_bjt is None else captured_at_bjt
    cap_dt = _parse_iso_bjt_opt(eff_ts)
    if cap_dt is None:
        return None, _prov_fail("INVALID_CAPTURE_TIMESTAMP", str(eff_ts))
    cap_iso, hhmmss = cap_dt.isoformat(timespec="seconds"), cap_dt.strftime("%H:%M:%S")
    if cap_dt.date().isoformat() != trade_date or hhmmss >= _POST_CLOSE_CUTOFF:
        return None, _prov_fail("POST_CLOSE_SUBSTITUTION", cap_iso)
    if not (_CAPTURE_WIN_START <= hhmmss <= _CAPTURE_WIN_END):
        return None, _prov_fail("OUTSIDE_CAPTURE_WINDOW", cap_iso)
    return cap_dt, None


def _extract_quote_raw_ts(q: Union[LiveQuote, QuoteBar, Mapping[str, Any]]) -> Any:
    if isinstance(q, LiveQuote):
        return q.beijing_ts
    return q.ts if isinstance(q, QuoteBar) else (q.get("beijing_ts") or q.get("ts"))


def _validate_single_quote_prov(
    q: Union[LiveQuote, QuoteBar, Mapping[str, Any]], cap_dt: Optional[datetime], max_quote_age_sec: float, checked: int,
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    q_dt = _parse_iso_bjt_opt(_extract_quote_raw_ts(q))
    cap_str = cap_dt.isoformat(timespec="seconds") if cap_dt else ""
    if q_dt is None:
        return None, _prov_fail("MISSING_QUOTE_TIMESTAMP", cap_str, checked=checked)
    q_hhmmss, ts_fallback = q_dt.strftime("%H:%M:%S"), cap_str or q_dt.isoformat(timespec="seconds")
    if q_hhmmss >= _POST_CLOSE_CUTOFF:
        return None, _prov_fail("POST_CLOSE_SUBSTITUTION", ts_fallback, checked=checked)
    if not (_CAPTURE_WIN_START <= q_hhmmss <= _CAPTURE_WIN_END):
        return None, _prov_fail("OUTSIDE_CAPTURE_WINDOW", ts_fallback, checked=checked)
    if cap_dt is None:
        return 0.0, None
    age = (cap_dt - q_dt).total_seconds()
    if age < -5.0 or age > float(max_quote_age_sec):
        return None, _prov_fail("STALE_QUOTE_AGE", cap_str, age=age, checked=checked)
    return max(0.0, age), None


def _evaluate_quotes_provenance(
    quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    trade_date: str,
    *,
    captured_at_bjt: Optional[str] = None,
    max_quote_age_sec: float = MAX_QUOTE_AGE_SECONDS,
) -> Dict[str, Any]:
    """Verify 14:40-14:44:59 BJT capture window, <=60s quote freshness, and zero post-close substitution."""
    cap_dt, cap_err = _validate_capture_ts(trade_date, captured_at_bjt)
    if cap_err is not None:
        return cap_err
    checked, max_age = 0, 0.0
    for q in quotes.values():
        age, q_err = _validate_single_quote_prov(q, cap_dt, max_quote_age_sec, checked)
        if q_err is not None:
            return q_err
        max_age = max(max_age, float(age or 0.0))
        checked += 1
    cap_str = cap_dt.isoformat(timespec="seconds") if cap_dt else ""
    if checked == 0:
        return _prov_fail("EMPTY_QUOTES", cap_str)
    return {
        "provenance_valid": True, "provenance_status": "VERIFIED_1440",
        "captured_at": cap_str or _now_iso_bjt(), "max_quote_age_sec": max_age, "checked_count": checked,
    }


def archive_1440_snapshot(
    quotes: Mapping[str, Union[LiveQuote, Mapping[str, Any]]],
    trade_date: str,
    snapshot_dir: Path,
    *,
    captured_at_bjt: Optional[str] = None,
) -> Path:
    """Atomically archive 14:40 live prices matching trade_date to YYYY-MM-DD.json with provenance."""
    dt = normalize_date_str(trade_date)
    serialized: Dict[str, Dict[str, Any]] = {}
    valid_quotes: Dict[str, Union[LiveQuote, Mapping[str, Any]]] = {}
    for sym, q in sorted(quotes.items()):
        if not _quote_matches_trade_date(sym, q, dt):
            logger.warning("Dropping stale-date quote for %s during %s snapshot archive", sym, dt)
            continue
        if isinstance(q, LiveQuote):
            serialized[q.symbol] = q.to_dict()
            valid_quotes[q.symbol] = q
        else:
            lq = LiveQuote.from_dict({**q, "symbol": q.get("symbol", sym), "trade_date": dt})
            serialized[lq.symbol] = lq.to_dict()
            valid_quotes[lq.symbol] = lq

    prov = _evaluate_quotes_provenance(valid_quotes, dt, captured_at_bjt=captured_at_bjt)
    payload = {
        "trade_date": dt,
        "snapshot_window": "14:40-14:44:59",
        "archived_at": _now_iso_bjt(),
        "provenance": prov,
        "count": len(serialized),
        "quotes": serialized,
    }
    return _atomic_write_json(payload, Path(snapshot_dir) / f"{dt}.json")


def load_1440_snapshot_provenance(trade_date: str, snapshot_dir: Path) -> Optional[str]:
    """Return archived captured_at BJT timestamp from YYYY-MM-DD.json if present."""
    dt = normalize_date_str(trade_date)
    snap_path = Path(snapshot_dir) / f"{dt}.json"
    if not snap_path.exists():
        return None
    try:
        data = json.loads(snap_path.read_text(encoding="utf-8"))
        cap = str((data.get("provenance") or {}).get("captured_at") or "").strip()
        return cap or None
    except Exception:
        return None


def load_1440_snapshot(trade_date: str, snapshot_dir: Path) -> Dict[str, LiveQuote]:
    """Load an archived YYYY-MM-DD.json 14:40 quote snapshot into LiveQuote objects."""
    dt = normalize_date_str(trade_date)
    snap_path = Path(snapshot_dir) / f"{dt}.json"
    if not snap_path.exists():
        raise FileNotFoundError(f"14:40 snapshot not found: {snap_path}")
    data = json.loads(snap_path.read_text(encoding="utf-8"))
    raw_quotes = data.get("quotes") or {}
    return {
        normalize_main_board_symbol(sym): LiveQuote.from_dict(item)
        for sym, item in raw_quotes.items()
    }


@dataclass(frozen=True)
class ShadowOrderSpec:
    """Static pre-execution order specification submitted before shadow matching."""

    symbol: str
    side: str
    qty: int
    order_type: str = "MARKET"
    cond_low: Optional[Decimal] = None
    cond_high: Optional[Decimal] = None
    expected_price: Optional[Decimal] = None
    reason: str = ""
    invalidation_rule: str = ""


@dataclass(frozen=True)
class ShadowSessionSummary:
    """Summary of one settled shadow trading session."""

    trade_date: str
    nav_by_track_arm: Dict[Tuple[str, str], float]
    shortfall_bps_by_track_arm: Dict[Tuple[str, str], Optional[float]]
    fills_count: int
    rejects_count: int
    snapshot_path: Optional[str]


@dataclass(frozen=True)
class ShadowGateResult:
    """Per-track shadow arena execution-parity and statistical promotion gate evaluation."""

    challenger_id: str
    track: str
    sessions_completed: int
    min_sessions: int
    gate_passed: bool
    verdict: JudgeVerdict
    vs_incumbent_lcb: Optional[float]
    mean_shortfall_bps: Optional[float]
    reject_reasons: List[str] = field(default_factory=list)
    round_trips_completed: int = 0
    min_round_trips: int = 1
    distinct_entry_sessions: int = 0
    provenance_failures: int = 0


_SHADOW_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shadow_arms (
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    arm_role TEXT NOT NULL,
    initial_cash TEXT NOT NULL,
    initial_equity TEXT NOT NULL DEFAULT '0.00',
    cash_balance TEXT NOT NULL,
    total_fees TEXT NOT NULL,
    total_dividend_tax TEXT NOT NULL,
    started_date TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (track, arm_id)
);

CREATE TABLE IF NOT EXISTS shadow_positions (
    lot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty INTEGER NOT NULL,
    cost_price TEXT NOT NULL,
    buy_date TEXT NOT NULL,
    unlock_after_date TEXT NOT NULL,
    pending_cash_div TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shadow_pos_arm ON shadow_positions (track, arm_id, symbol);

CREATE TABLE IF NOT EXISTS shadow_daily_nav (
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    cash_balance REAL NOT NULL,
    market_value REAL NOT NULL,
    total_equity REAL NOT NULL,
    daily_return REAL NOT NULL,
    net_log_nav REAL NOT NULL,
    cum_return REAL NOT NULL,
    total_fees REAL NOT NULL,
    settle_quality TEXT NOT NULL,
    snapshot_path TEXT NOT NULL DEFAULT '',
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, track, arm_id)
);

CREATE TABLE IF NOT EXISTS shadow_orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    qty INTEGER NOT NULL,
    expected_price REAL,
    cond_low REAL,
    cond_high REAL,
    status TEXT NOT NULL,
    exec_price REAL,
    filled_qty INTEGER NOT NULL DEFAULT 0,
    amount REAL NOT NULL DEFAULT 0.0,
    fee REAL NOT NULL DEFAULT 0.0,
    dividend_tax REAL NOT NULL DEFAULT 0.0,
    shortfall_bps REAL,
    reject_reason TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    submitted_at TEXT NOT NULL,
    settled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_shadow_orders_dt ON shadow_orders (trade_date, track, arm_id);

CREATE TABLE IF NOT EXISTS shadow_realized_trades (
    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    sell_order_id INTEGER NOT NULL,
    qty INTEGER NOT NULL,
    entry_avg_cost REAL NOT NULL,
    exit_price REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    fee REAL NOT NULL,
    dividend_tax REAL NOT NULL,
    net_pnl REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_last_closes (
    symbol TEXT PRIMARY KEY,
    close_price TEXT NOT NULL,
    trade_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_session_provenance (
    trade_date TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    provenance_status TEXT NOT NULL,
    provenance_valid INTEGER NOT NULL,
    max_quote_age_sec REAL,
    checked_count INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS shadow_order_receipts (
    receipt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL UNIQUE,
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    filled_qty INTEGER NOT NULL,
    exec_price REAL NOT NULL,
    expected_fee REAL NOT NULL,
    actual_fee REAL NOT NULL,
    shortfall_bps REAL,
    parity_ok INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_guardrail_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    state TEXT NOT NULL,
    demote INTEGER NOT NULL,
    risk_block INTEGER NOT NULL,
    triggered_streams TEXT NOT NULL DEFAULT '[]',
    e_values_json TEXT NOT NULL DEFAULT '{}',
    threshold REAL NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    recorded_at TEXT NOT NULL
);
"""


def _opt_q2(val: Any) -> Optional[Decimal]:
    return q2(val) if val is not None else None


def _coerce_quote_bar(sym: str, q: Union[LiveQuote, QuoteBar, Mapping[str, Any]], trade_date: str) -> QuoteBar:
    if isinstance(q, QuoteBar):
        return q
    if isinstance(q, LiveQuote):
        return q.to_quote_bar()
    if "beijing_ts" in q or "code_6" in q:
        return LiveQuote.from_dict({**q, "symbol": q.get("symbol", sym), "trade_date": q.get("trade_date", trade_date)}).to_quote_bar()
    return QuoteBar(
        symbol=normalize_main_board_symbol(sym),
        trade_date=normalize_date_str(str(q.get("trade_date", trade_date))),
        open=q2(q.get("open", q["price"])),
        price=q2(q["price"]),
        prev_close=q2(q.get("prev_close", q["price"])),
        high=_opt_q2(q.get("high")),
        low=_opt_q2(q.get("low")),
        close=q2(q.get("close", q["price"])),
        ex_rights_ref_price=_opt_q2(q.get("ex_rights_ref_price")),
        volume=to_decimal(q["volume"]) if q.get("volume") is not None else None,
        amount=_opt_q2(q.get("amount")),
        adv_20d=_opt_q2(q.get("adv_20d")),
        is_suspended=bool(q.get("is_suspended", False)),
        is_st=bool(q.get("is_st", False)),
        is_open_tick=bool(q.get("is_open_tick", False)),
        is_closing_auction=bool(q.get("is_closing_auction", False)),
        event_type=str(q.get("event_type", "NORMAL")),
        trading_day_index=q.get("trading_day_index"),
        in_universe=bool(q.get("in_universe", True)),
        ts=q.get("ts"),
    )


def _compute_shortfall_bps(
    side: str,
    exec_price: Optional[Decimal],
    expected_price: Optional[Decimal],
) -> Optional[float]:
    if exec_price is None or expected_price is None or expected_price <= Decimal("0"):
        return None
    diff = (exec_price - expected_price) if side == "BUY" else (expected_price - exec_price)
    return float((diff / expected_price) * Decimal("10000"))


def _infer_expected_price(spec: Any, quote: Optional[QuoteBar]) -> Optional[Decimal]:
    exp_px = getattr(spec, "expected_price", None)
    if exp_px is not None and exp_px > Decimal("0"):
        return q2(exp_px)
    if quote is not None and quote.price > Decimal("0"):
        return q2(quote.price)
    if spec.cond_low is not None and spec.cond_high is not None:
        return q2((spec.cond_low + spec.cond_high) / Decimal("2"))
    return spec.cond_high or spec.cond_low


def _quotes_to_live_map(
    quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]], dt: str
) -> Dict[str, Union[LiveQuote, Mapping[str, Any]]]:
    live_map: Dict[str, Union[LiveQuote, Mapping[str, Any]]] = {}
    for sym, q in quotes.items():
        if isinstance(q, LiveQuote):
            live_map[q.symbol] = q
        elif isinstance(q, QuoteBar):
            if not _quote_matches_trade_date(q.symbol, q, dt):  # CHANGED
                continue
            _, c6 = parse_main_board_code(q.symbol)
            live_map[q.symbol] = LiveQuote(
                symbol=q.symbol, code_6=c6, name="", price=q.price, prev_close=q.prev_close,
                open=q.open, high=q.high or q.price, low=q.low or q.price,
                volume=q.volume or Decimal("0"), amount=q.amount or Decimal("0"),
                is_suspended=q.is_suspended, is_st=q.is_st,
                beijing_ts=q.ts or f"{dt}T14:40:00+08:00", trade_date=dt,
            )
        else:
            live_map[sym] = q
    return live_map


class ShadowLedger:
    """SQLite WAL shadow ledger tracking incumbent, challengers, passive_null, and cash across Tracks A & B."""

    CORE_ARMS: Tuple[Tuple[str, str], ...] = (
        ("incumbent", "incumbent"),
        ("passive_null", "passive_null"),
        ("cash", "cash"),
    )

    def __init__(
        self,
        db_path: Path,
        *,
        slippage_rate: Decimal = DEFAULT_SLIPPAGE_RATE,
        participation_cap: Optional[Decimal] = Decimal("0.01"),
        include_transfer_fee: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.slippage_rate = to_decimal(slippage_rate)
        self.participation_cap = to_decimal(participation_cap) if participation_cap is not None else None
        self.include_transfer_fee = bool(include_transfer_fee)
        self._init_schema()

    def _connect(self, *, immediate: bool = False) -> sqlite3.Connection:
        iso = None if immediate else ""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=iso)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript("BEGIN IMMEDIATE;\n" + _SHADOW_SCHEMA_SQL)  # CHANGED
                cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(shadow_arms)").fetchall()}
                if "initial_equity" not in cols:
                    conn.execute("ALTER TABLE shadow_arms ADD COLUMN initial_equity TEXT NOT NULL DEFAULT '0.00'")
                # CHANGED: pre-migration arenas stored the full seed value as the cash arm's initial cash.
                for arm in conn.execute(
                    """
                    SELECT a.track, a.arm_id, a.initial_cash, cash.initial_cash AS seed_equity
                    FROM shadow_arms AS a
                    LEFT JOIN shadow_arms AS cash ON cash.track = a.track AND cash.arm_id = 'cash'
                    WHERE CAST(a.initial_equity AS REAL) <= 0
                    """
                ).fetchall():
                    equity = q2(arm["seed_equity"] or "0.00")
                    key = (arm["track"], arm["arm_id"])
                    if equity <= 0:
                        lots = conn.execute(
                            "SELECT qty, cost_price FROM shadow_positions WHERE track = ? AND arm_id = ?", key
                        )
                        equity = q2(arm["initial_cash"]) + sum(
                            (q2(to_decimal(lot["cost_price"]) * lot["qty"]) for lot in lots), Decimal("0.00")
                        )
                    if equity > 0:
                        conn.execute(
                            "UPDATE shadow_arms SET initial_equity = ? WHERE track = ? AND arm_id = ?",
                            (str(equity), *key),
                        )

    def _insert_arm_and_lots(
        self,
        conn: sqlite3.Connection,
        track: str,
        arm_id: str,
        arm_role: str,
        cash_balance: Decimal,
        initial_cash: Decimal,
        initial_equity: Decimal,
        lots: Sequence[Tuple[str, Lot]],
        started_date: Optional[str],
    ) -> None:
        now_ts = _now_iso_bjt()
        existing = conn.execute(
            "SELECT 1 FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)
        ).fetchone()
        if existing is not None:
            return
        conn.execute(
            """
            INSERT INTO shadow_arms (
                track, arm_id, arm_role, initial_cash, initial_equity, cash_balance,
                total_fees, total_dividend_tax, started_date, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, '0.00', '0.00', ?, ?)
            """,
            (
                track, arm_id, arm_role, str(q2(initial_cash)), str(q2(initial_equity)),
                str(q2(cash_balance)), started_date, now_ts,
            ),
        )
        for sym, lot in lots:
            canon = normalize_main_board_symbol(sym)
            conn.execute(
                """
                INSERT INTO shadow_positions (
                    track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track, arm_id, canon, int(lot.qty), str(q4(lot.cost_price)),
                    lot.buy_date, lot.unlock_after_date, str(q2(lot.pending_cash_div)),
                ),
            )

    @staticmethod
    def _validate_track_b_lots(lots: Sequence[Tuple[str, Lot]]) -> None:
        active_syms = {normalize_main_board_symbol(sym) for sym, lot in lots if int(lot.qty) > 0}
        if len(active_syms) > 1:
            raise ValueError(
                f"Track B enforces N <= 1 active positions at initialization, got {len(active_syms)}: {sorted(active_syms)}"
            )

    def _seed_track_arms(
        self,
        conn: sqlite3.Connection,
        track: str,
        cash: Decimal,
        lots: Sequence[Tuple[str, Lot]],
        arms: Sequence[Tuple[str, str]],
        started_date: Optional[str],
        initial_prices: Optional[Mapping[str, Decimal]] = None,
    ) -> None:
        if track == "B":
            self._validate_track_b_lots(lots)
        lots_val = Decimal("0.00")
        for sym, lot in lots:
            canon = normalize_main_board_symbol(sym)
            px = q2(initial_prices[canon]) if (initial_prices and canon in initial_prices) else lot.cost_price
            lots_val = q2(lots_val + q2(px * Decimal(lot.qty)))
        base_equity = q2(cash + lots_val)
        for arm_id, role in arms:
            arm_cash = base_equity if role == "cash" else cash
            arm_lots: Sequence[Tuple[str, Lot]] = () if role == "cash" else lots
            self._insert_arm_and_lots(conn, track, arm_id, role, arm_cash, arm_cash, base_equity, arm_lots, started_date)

    def init_arena(
        self,
        challenger_ids: Sequence[str] = (),
        *,
        track_a_cash: Decimal = DEFAULT_TRACK_A_CAPITAL,
        track_b_cash: Decimal = TRACK_B_DEFAULT_CAPITAL,
        starting_lots_a: Sequence[Tuple[str, Lot]] = (),
        starting_lots_b: Sequence[Tuple[str, Lot]] = (),
        started_date: Optional[str] = None,
        initial_prices: Optional[Mapping[str, Decimal]] = None,
    ) -> None:
        """Initialize incumbent, challengers, passive_null, and cash from identical starting book states."""
        self._validate_track_b_lots(starting_lots_b)
        arms: List[Tuple[str, str]] = list(self.CORE_ARMS)
        for cid in challenger_ids:
            if cid and all(aid != cid for aid, _ in arms):
                arms.append((str(cid), "challenger"))

        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                self._seed_track_arms(conn, "A", to_decimal(track_a_cash), starting_lots_a, arms, started_date, initial_prices)
                self._seed_track_arms(conn, "B", to_decimal(track_b_cash), starting_lots_b, arms, started_date, initial_prices)
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def _load_portfolio(self, conn: sqlite3.Connection, track: str, arm_id: str) -> PortfolioState:
        row = conn.execute(
            "SELECT * FROM shadow_arms WHERE track = ? AND arm_id = ?", (track, arm_id)
        ).fetchone()
        if row is None:
            raise KeyError(f"Shadow arm not initialized: track={track!r}, arm_id={arm_id!r}")
        lot_rows = conn.execute(
            "SELECT * FROM shadow_positions WHERE track = ? AND arm_id = ? ORDER BY lot_id ASC",
            (track, arm_id),
        ).fetchall()
        positions: Dict[str, PositionState] = {}
        for lr in lot_rows:
            sym = str(lr["symbol"])
            pos = positions.setdefault(sym, PositionState(symbol=sym))
            pos.lots.append(
                Lot(
                    qty=int(lr["qty"]),
                    cost_price=q4(lr["cost_price"]),
                    buy_date=str(lr["buy_date"]),
                    unlock_after_date=str(lr["unlock_after_date"]),
                    pending_cash_div=q2(lr["pending_cash_div"]),
                )
            )
        for pos in positions.values():
            pos.recompute_aggregates(trade_date=None)
        return PortfolioState(
            bot_id=f"{track}:{arm_id}",
            cash_balance=q2(row["cash_balance"]),
            initial_cash=q2(row["initial_cash"]),
            positions=positions,
            total_fees=q2(row["total_fees"]),
            total_dividend_tax=q2(row["total_dividend_tax"]),
        )

    def _save_portfolio(self, conn: sqlite3.Connection, track: str, arm_id: str, pf: PortfolioState) -> None:
        now_ts = _now_iso_bjt()
        conn.execute(
            """
            UPDATE shadow_arms
            SET cash_balance = ?, total_fees = ?, total_dividend_tax = ?, updated_at = ?
            WHERE track = ? AND arm_id = ?
            """,
            (str(q2(pf.cash_balance)), str(q2(pf.total_fees)), str(q2(pf.total_dividend_tax)), now_ts, track, arm_id),
        )
        conn.execute("DELETE FROM shadow_positions WHERE track = ? AND arm_id = ?", (track, arm_id))
        for sym, pos in sorted(pf.positions.items()):
            for lot in pos.lots:
                if lot.qty <= 0:
                    continue
                conn.execute(
                    """
                    INSERT INTO shadow_positions (
                        track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track, arm_id, sym, int(lot.qty), str(q4(lot.cost_price)),
                        lot.buy_date, lot.unlock_after_date, str(q2(lot.pending_cash_div)),
                    ),
                )
        for rt in pf.realized_trades:
            conn.execute(
                """
                INSERT INTO shadow_realized_trades (
                    trade_date, track, arm_id, symbol, sell_order_id, qty,
                    entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rt.trade_date, track, arm_id, rt.symbol, int(rt.sell_order_id), int(rt.qty),
                    float(rt.entry_avg_cost), float(rt.exit_price), float(rt.gross_pnl),
                    float(rt.fee), float(rt.dividend_tax), float(rt.net_pnl),
                ),
            )

    def get_portfolio(self, track: str, arm_id: str) -> PortfolioState:
        with closing(self._connect()) as conn:
            return self._load_portfolio(conn, track, arm_id)

    def list_arms(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM shadow_arms ORDER BY track ASC, arm_id ASC").fetchall()
            return [dict(r) for r in rows]

    def submit_pre_orders(
        self,
        trade_date: str,
        track: str,
        arm_id: str,
        orders: Sequence[ShadowOrderSpec],
    ) -> List[int]:
        """Persist static pre-execution orders before market matching."""
        dt = normalize_date_str(trade_date)
        now_ts = _now_iso_bjt()
        ids: List[int] = []
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for spec in orders:
                    canon = normalize_main_board_symbol(spec.symbol)
                    cur = conn.execute(
                        """
                        INSERT INTO shadow_orders (
                            trade_date, track, arm_id, symbol, side, order_type, qty,
                            expected_price, cond_low, cond_high, status, reason, submitted_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                        """,
                        (
                            dt, track, arm_id, canon, spec.side.strip().upper(),
                            spec.order_type.strip().upper(), int(spec.qty),
                            float(spec.expected_price) if spec.expected_price is not None else None,
                            float(spec.cond_low) if spec.cond_low is not None else None,
                            float(spec.cond_high) if spec.cond_high is not None else None,
                            spec.reason, now_ts,
                        ),
                    )
                    ids.append(int(cur.lastrowid))
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return ids

    def _insert_pre_orders_in_tx(
        self,
        conn: sqlite3.Connection,
        dt: str,
        orders_by_arm: Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]],
        quote_bars: Mapping[str, QuoteBar],
        settled_arms: Optional[set] = None,
    ) -> None:
        now_ts = _now_iso_bjt()
        for (track, arm_id), specs in orders_by_arm.items():
            if settled_arms and (track, arm_id) in settled_arms:
                continue
            for spec in specs:
                canon = normalize_main_board_symbol(spec.symbol)
                exp_px = _infer_expected_price(spec, quote_bars.get(canon))
                conn.execute(
                    """
                    INSERT INTO shadow_orders (
                        trade_date, track, arm_id, symbol, side, order_type, qty,
                        expected_price, cond_low, cond_high, status, reason, submitted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                    """,
                    (
                        dt, track, arm_id, canon, spec.side.strip().upper(),
                        spec.order_type.strip().upper(), int(spec.qty),
                        float(exp_px) if exp_px is not None else None,
                        float(spec.cond_low) if spec.cond_low is not None else None,
                        float(spec.cond_high) if spec.cond_high is not None else None,
                        spec.reason, now_ts,
                    ),
                )

    @staticmethod
    def _build_order_request(row: sqlite3.Row, dt: str, bot_id: str, sym: str, side: str) -> OrderRequest:
        c_low = row["cond_low"]
        c_high = row["cond_high"]
        return OrderRequest(
            order_id=int(row["order_id"]),
            bot_id=bot_id,
            trade_date=dt,
            symbol=sym,
            side=side,
            order_type=str(row["order_type"]).upper(),
            qty=int(row["qty"]),
            cond_low=to_decimal(c_low) if c_low is not None else None,
            cond_high=to_decimal(c_high) if c_high is not None else None,
            reason=str(row["reason"] or ""),
        )

    def _track_b_buy_gate(
        self, oid: int, sym: str, side: str, track: str, current: PortfolioState, q: Optional[QuoteBar],
    ) -> Optional[MatchDecision]:
        if track != "B" or side != "BUY":
            return None
        if any(p.total_qty > 0 for p in current.positions.values()):
            return MatchDecision(oid, current.bot_id, sym, side, "REJECTED", reject_reason="MAX_SLOT_1_OCCUPIED", slippage_rate=self.slippage_rate)
        if q is not None and q.price > TRACK_B_MAX_PRICE_RMB:
            return MatchDecision(
                oid, current.bot_id, sym, side, "REJECTED",
                reject_reason=f"TRACK_B_BUY_PRICE_CAP_EXCEEDED:{sym}:{q.price}", slippage_rate=self.slippage_rate,
            )
        return None

    def _precheck_order_gates(
        self,
        oid: int,
        sym: str,
        side: str,
        track: str,
        arm_role: str,
        current: PortfolioState,
        q: Optional[QuoteBar],
        stale_syms: Optional[set],
    ) -> Optional[MatchDecision]:
        if arm_role == "cash":
            return MatchDecision(oid, current.bot_id, sym, side, "REJECTED", reject_reason="CASH_ARM_NO_TRADING", slippage_rate=self.slippage_rate)
        if (tb_gate := self._track_b_buy_gate(oid, sym, side, track, current, q)) is not None:
            return tb_gate
        if stale_syms and sym in stale_syms:
            return MatchDecision(oid, current.bot_id, sym, side, "REJECTED", reject_reason="STALE_QUOTE_DATE", slippage_rate=self.slippage_rate)
        if q is None:
            return MatchDecision(oid, current.bot_id, sym, side, "WAIT", reject_reason="MISSING_QUOTE", slippage_rate=self.slippage_rate)
        return None

    def _evaluate_order_row(
        self,
        row: sqlite3.Row,
        dt: str,
        track: str,
        arm_role: str,
        current: PortfolioState,
        q: Optional[QuoteBar],
        stale_syms: Optional[set] = None,
    ) -> MatchDecision:
        oid = int(row["order_id"])
        sym = str(row["symbol"])
        side = str(row["side"]).upper()
        if (gate := self._precheck_order_gates(oid, sym, side, track, arm_role, current, q, stale_syms)) is not None:
            return gate
        assert q is not None
        req = self._build_order_request(row, dt, current.bot_id, sym, side)
        return try_match(
            req, q, current,
            participation_cap=self.participation_cap,
            slippage_rate=self.slippage_rate,
            include_transfer_fee=self.include_transfer_fee,
        )

    def _persist_order_decision(
        self,
        conn: sqlite3.Connection,
        oid: int,
        dt: str,
        track: str,
        arm_id: str,
        symbol: str,
        side: str,
        dec: MatchDecision,
        sbps: Optional[float],
        settled_ts: str,
    ) -> None:
        conn.execute(
            """
            UPDATE shadow_orders
            SET status = ?, exec_price = ?, filled_qty = ?, amount = ?, fee = ?,
                dividend_tax = ?, shortfall_bps = ?, reject_reason = ?, settled_at = ?
            WHERE order_id = ?
            """,
            (
                dec.status,
                float(dec.exec_price) if dec.exec_price is not None else None,
                int(dec.filled_qty),
                float(dec.amount),
                float(dec.fee),
                float(dec.dividend_tax),
                sbps,
                dec.reject_reason,
                settled_ts,
                oid,
            ),
        )
        if dec.status == "FILLED" and dec.exec_price is not None:
            exp_fee = calc_fee(dec.amount, side, include_transfer_fee=self.include_transfer_fee)
            fee_ok = abs(float(dec.fee) - float(exp_fee)) <= 0.02
            slip_ok = sbps is None or abs(float(sbps)) <= DEFAULT_SLIPPAGE_ENVELOPE_BPS
            conn.execute(
                """
                INSERT OR IGNORE INTO shadow_order_receipts (
                    order_id, trade_date, track, arm_id, symbol, side, filled_qty,
                    exec_price, expected_fee, actual_fee, shortfall_bps, parity_ok, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    oid, dt, track, arm_id, symbol, side, int(dec.filled_qty),
                    float(dec.exec_price), float(exp_fee), float(dec.fee),
                    sbps, 1 if (fee_ok and slip_ok) else 0, settled_ts,
                ),
            )

    def _match_arm_orders(
        self,
        conn: sqlite3.Connection,
        dt: str,
        track: str,
        arm_id: str,
        arm_role: str,
        pf: PortfolioState,
        quote_bars: Mapping[str, QuoteBar],
        stale_syms: Optional[set] = None,
    ) -> Tuple[PortfolioState, int, int, Optional[float]]:
        rows = conn.execute(
            """
            SELECT * FROM shadow_orders
            WHERE trade_date = ? AND track = ? AND arm_id = ? AND status = 'PENDING'
            ORDER BY CASE WHEN side = 'SELL' THEN 0 ELSE 1 END ASC, order_id ASC
            """,
            (dt, track, arm_id),
        ).fetchall()

        current = unlock_t1_positions(pf, dt)
        fills, rejects = 0, 0
        shortfalls: List[float] = []
        settled_ts = _now_iso_bjt()

        for row in rows:
            sym = str(row["symbol"])
            side = str(row["side"]).upper()
            q = quote_bars.get(sym)
            dec = self._evaluate_order_row(row, dt, track, arm_role, current, q, stale_syms)
            exp_px = to_decimal(row["expected_price"]) if row["expected_price"] is not None else (q.price if q is not None else None)
            sbps: Optional[float] = None
            if dec.status == "FILLED":
                current = apply_fill(current, dec, dt)
                fills += 1
                sbps = _compute_shortfall_bps(side, dec.exec_price, exp_px)
                if sbps is not None:
                    shortfalls.append(sbps)
            elif dec.status == "REJECTED":
                rejects += 1
            self._persist_order_decision(conn, int(row["order_id"]), dt, track, arm_id, sym, side, dec, sbps, settled_ts)

        mean_sbps = float(sum(shortfalls) / len(shortfalls)) if shortfalls else None
        return current, fills, rejects, mean_sbps

    def _load_stale_closes(self, conn: sqlite3.Connection) -> Dict[str, Decimal]:
        rows = conn.execute("SELECT symbol, close_price FROM shadow_last_closes").fetchall()
        return {str(r["symbol"]): q2(r["close_price"]) for r in rows}

    def _update_stale_closes(self, conn: sqlite3.Connection, dt: str, closes: Mapping[str, Decimal]) -> None:
        for sym, px in closes.items():
            conn.execute(
                """
                INSERT INTO shadow_last_closes (symbol, close_price, trade_date)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET close_price = excluded.close_price, trade_date = excluded.trade_date
                """,
                (sym, str(q2(px)), dt),
            )

    def _prev_equity(self, conn: sqlite3.Connection, track: str, arm_id: str, dt: str, initial_cash: Decimal) -> float:
        row = conn.execute(
            """
            SELECT total_equity FROM shadow_daily_nav
            WHERE track = ? AND arm_id = ? AND trade_date < ?
              AND settle_quality != 'MISSING_PRICE'
            ORDER BY trade_date DESC LIMIT 1
            """,
            (track, arm_id, dt),
        ).fetchone()
        return float(row["total_equity"]) if row is not None else float(initial_cash)

    @staticmethod
    def _fallback_market_value(
        pf: PortfolioState,
        closes: Mapping[str, Decimal],
        stale_closes: Mapping[str, Decimal],
    ) -> Decimal:
        mv = Decimal("0.00")
        for sym, pos in pf.positions.items():
            if pos.total_qty <= 0:
                continue
            px = closes.get(sym) or stale_closes.get(sym) or pos.avg_cost
            if px is not None and px > Decimal("0"):
                mv = q2(mv + Decimal(pos.total_qty) * px)
        return mv

    @staticmethod
    def _arm_baseline_equity(ar: sqlite3.Row) -> Decimal:
        raw_eq = ar["initial_equity"] if "initial_equity" in ar.keys() else None
        eq_dec = q2(raw_eq) if raw_eq is not None else Decimal("0.00")
        return eq_dec if eq_dec > Decimal("0.00") else q2(ar["initial_cash"])

    @staticmethod
    def _fetch_existing_arm_settlement(
        conn: sqlite3.Connection, dt: str, track: str, arm_id: str
    ) -> Optional[Tuple[float, Optional[float], int, int]]:
        existing_nav = conn.execute(
            "SELECT total_equity FROM shadow_daily_nav WHERE trade_date = ? AND track = ? AND arm_id = ?",
            (dt, track, arm_id),
        ).fetchone()
        if existing_nav is None:
            return None
        sb = conn.execute(
            "SELECT AVG(shortfall_bps) AS avg_sbps FROM shadow_orders WHERE trade_date = ? AND track = ? AND arm_id = ? AND status = 'FILLED' AND shortfall_bps IS NOT NULL",
            (dt, track, arm_id),
        ).fetchone()
        mean_sb = float(sb["avg_sbps"]) if sb is not None and sb["avg_sbps"] is not None else None
        return float(existing_nav["total_equity"]), mean_sb, 0, 0

    def _settle_single_arm_tx(
        self,
        conn: sqlite3.Connection,
        dt: str,
        ar: sqlite3.Row,
        quote_bars: Mapping[str, QuoteBar],
        closes: Mapping[str, Decimal],
        stale_closes: Mapping[str, Decimal],
        snap_path_str: str,
        stale_syms: set,
    ) -> Tuple[float, Optional[float], int, int]:
        track, arm_id, arm_role = str(ar["track"]), str(ar["arm_id"]), str(ar["arm_role"])
        existing = self._fetch_existing_arm_settlement(conn, dt, track, arm_id)
        if existing is not None:
            return existing

        base_eq = self._arm_baseline_equity(ar)
        pf = self._load_portfolio(conn, track, arm_id)
        updated_pf, fills, rejects, mean_sbps = self._match_arm_orders(
            conn, dt, track, arm_id, arm_role, pf, quote_bars, stale_syms
        )
        nav_rec = settle_eod_nav(updated_pf, dt, closes, stale_close_prices=stale_closes, allow_missing=True)
        if nav_rec.market_value is not None and nav_rec.total_equity is not None:
            mv_val = float(nav_rec.market_value)
            eq = float(nav_rec.total_equity)
        else:
            fallback_mv = self._fallback_market_value(updated_pf, closes, stale_closes)
            mv_val = float(fallback_mv)
            eq = float(q2(updated_pf.cash_balance + fallback_mv))
        prev_eq = self._prev_equity(conn, track, arm_id, dt, base_eq)
        daily_ret = (eq / prev_eq - 1.0) if prev_eq > 0.0 else 0.0
        log_nav = math.log(max(eq, 1e-9) / max(float(base_eq), 1e-9))
        cum_ret = (eq / float(base_eq) - 1.0) if base_eq > Decimal("0") else 0.0

        self._save_portfolio(conn, track, arm_id, updated_pf)
        conn.execute(
            """
            INSERT INTO shadow_daily_nav (
                trade_date, track, arm_id, cash_balance, market_value, total_equity,
                daily_return, net_log_nav, cum_return, total_fees, settle_quality,
                snapshot_path, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt, track, arm_id, float(nav_rec.cash_balance),
                mv_val, eq, daily_ret, log_nav,
                cum_ret, float(nav_rec.total_fees),
                nav_rec.settle_quality, snap_path_str, _now_iso_bjt(),
            ),
        )
        return eq, mean_sbps, fills, rejects

    @staticmethod
    def _is_mirrored_migrated_arm(conn: sqlite3.Connection, track: str, arm_id: str, arm_role: str) -> bool:
        if arm_role != "migrated_bot":
            return False
        has_receipt = conn.execute(
            "SELECT 1 FROM shadow_order_receipts WHERE track = ? AND arm_id = ? LIMIT 1",
            (track, arm_id),
        ).fetchone() is not None
        if has_receipt:
            return False
        has_mig_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='migration_receipts'"
        ).fetchone() is not None
        if has_mig_tbl:
            has_local_fill = conn.execute(
                """
                SELECT 1 FROM shadow_orders o
                WHERE o.track = ? AND o.arm_id = ? AND o.status = 'FILLED'
                  AND NOT EXISTS (
                    SELECT 1 FROM migration_receipts m
                    WHERE m.target_table = 'shadow_orders' AND m.target_pk = CAST(o.order_id AS TEXT)
                  )
                LIMIT 1
                """,
                (track, arm_id),
            ).fetchone() is not None
        else:
            has_local_fill = conn.execute(
                "SELECT 1 FROM shadow_orders WHERE track = ? AND arm_id = ? AND status = 'FILLED' LIMIT 1",
                (track, arm_id),
            ).fetchone() is not None
        return not has_local_fill

    def _execute_arms_tx(
        self,
        conn: sqlite3.Connection,
        dt: str,
        quote_bars: Mapping[str, QuoteBar],
        closes: Mapping[str, Decimal],
        snap_path_str: str,
        stale_syms: set,
        already_settled: bool,  # CHANGED
    ) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], Optional[float]], int, int]:
        stale_closes = {} if already_settled else self._load_stale_closes(conn)  # CHANGED
        arm_rows = conn.execute(
            "SELECT track, arm_id, arm_role, initial_cash, initial_equity FROM shadow_arms ORDER BY track ASC, arm_id ASC"
        ).fetchall()
        nav_out: Dict[Tuple[str, str], float] = {}
        shortfall_out: Dict[Tuple[str, str], Optional[float]] = {}
        total_fills, total_rejects = 0, 0
        for ar in arm_rows:
            if self._is_mirrored_migrated_arm(conn, str(ar["track"]), str(ar["arm_id"]), str(ar["arm_role"])):
                continue
            eq, sbps, fills, rejects = self._settle_single_arm_tx(
                conn, dt, ar, quote_bars, closes, stale_closes, snap_path_str, stale_syms
            )
            key = (str(ar["track"]), str(ar["arm_id"]))
            nav_out[key] = eq
            shortfall_out[key] = sbps
            total_fills += fills
            total_rejects += rejects
        if not already_settled:  # CHANGED
            self._update_stale_closes(conn, dt, closes)
        return nav_out, shortfall_out, total_fills, total_rejects

    @staticmethod
    def _build_session_quotes(
        quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]], dt: str
    ) -> Tuple[Dict[str, QuoteBar], Dict[str, Decimal], set]:
        quote_bars: Dict[str, QuoteBar] = {}
        stale_syms: set = set()
        for sym, q in quotes.items():
            canon = normalize_main_board_symbol(sym)
            if not _quote_matches_trade_date(canon, q, dt):
                logger.warning("Rejecting stale-date quote for %s on session %s", canon, dt)
                stale_syms.add(canon)
                continue
            quote_bars[canon] = _coerce_quote_bar(canon, q, dt)
        closes: Dict[str, Decimal] = {}
        for sym, qb in quote_bars.items():
            if not qb.is_suspended and qb.price > Decimal("0"):
                closes[sym] = qb.close if (qb.close is not None and qb.close > Decimal("0")) else qb.price
        return quote_bars, closes, stale_syms

    def _check_already_settled(
        self, conn: sqlite3.Connection, dt: str
    ) -> Tuple[bool, set, Optional[str]]:
        settled_rows = conn.execute(
            "SELECT track, arm_id, snapshot_path FROM shadow_daily_nav WHERE trade_date = ?", (dt,)
        ).fetchall()
        settled_arms = {(str(r["track"]), str(r["arm_id"])) for r in settled_rows}
        all_arms = {
            (str(r["track"]), str(r["arm_id"]))
            for r in conn.execute("SELECT track, arm_id, arm_role FROM shadow_arms").fetchall()
            if not self._is_mirrored_migrated_arm(conn, str(r["track"]), str(r["arm_id"]), str(r["arm_role"]))
        }
        snap_existing = settled_rows[0]["snapshot_path"] if settled_rows else None
        is_settled = bool(all_arms and all_arms.issubset(settled_arms))
        return is_settled, settled_arms, (str(snap_existing) if snap_existing else None)

    def _load_settled_summary_tx(
        self, conn: sqlite3.Connection, dt: str, snap_path_str: Optional[str]
    ) -> ShadowSessionSummary:
        arm_rows = conn.execute(
            "SELECT track, arm_id FROM shadow_arms ORDER BY track ASC, arm_id ASC"
        ).fetchall()
        nav_out: Dict[Tuple[str, str], float] = {}
        shortfall_out: Dict[Tuple[str, str], Optional[float]] = {}
        for ar in arm_rows:
            tr, aid = str(ar["track"]), str(ar["arm_id"])
            res = self._fetch_existing_arm_settlement(conn, dt, tr, aid)
            if res is not None:
                nav_out[(tr, aid)] = res[0]
                shortfall_out[(tr, aid)] = res[1]
        return ShadowSessionSummary(
            trade_date=dt,
            nav_by_track_arm=nav_out,
            shortfall_bps_by_track_arm=shortfall_out,
            fills_count=0,
            rejects_count=0,
            snapshot_path=snap_path_str,
        )

    @staticmethod
    def _record_session_provenance_tx(
        conn: sqlite3.Connection, dt: str, quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
        stale_syms: set[str], captured_at_bjt: Optional[str],
    ) -> Dict[str, Union[LiveQuote, Mapping[str, Any]]]:
        live_map = _quotes_to_live_map(quotes, dt)
        prov = _evaluate_quotes_provenance(live_map, dt, captured_at_bjt=captured_at_bjt)
        if stale_syms and prov["provenance_valid"]:
            prov = {**prov, "provenance_valid": False, "provenance_status": "STALE_QUOTE_DATE"}
        conn.execute(
            """
            INSERT OR IGNORE INTO shadow_session_provenance (
                trade_date, captured_at, provenance_status, provenance_valid,
                max_quote_age_sec, checked_count, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt, str(prov.get("captured_at") or ""), str(prov.get("provenance_status") or "UNKNOWN"),
                1 if prov.get("provenance_valid") else 0, prov.get("max_quote_age_sec"),
                int(prov.get("checked_count") or 0), json.dumps({"stale_syms": sorted(stale_syms)}, sort_keys=True),
            ),
        )
        return live_map

    def run_shadow_session(
        self,
        trade_date: str,
        quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
        orders_by_arm: Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]] = None,
        *,
        snapshot_dir: Optional[Path] = None,
        captured_at_bjt: Optional[str] = None,
    ) -> ShadowSessionSummary:
        """Execute one idempotent daily shadow session across all registered arms."""
        dt = normalize_date_str(trade_date)
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                already_settled, settled_arms, existing_snap = self._check_already_settled(conn, dt)
                if already_settled:
                    summary = self._load_settled_summary_tx(conn, dt, existing_snap)
                    conn.execute("COMMIT;")
                    return summary
                quote_bars, closes, stale_syms = self._build_session_quotes(quotes, dt)
                live_map = self._record_session_provenance_tx(conn, dt, quotes, stale_syms, captured_at_bjt)
                snap_path_str = (
                    str(archive_1440_snapshot(live_map, dt, snapshot_dir, captured_at_bjt=captured_at_bjt))
                    if snapshot_dir is not None else existing_snap
                )
                if orders_by_arm:
                    self._insert_pre_orders_in_tx(conn, dt, orders_by_arm, quote_bars, settled_arms)
                nav_out, shortfall_out, total_fills, total_rejects = self._execute_arms_tx(
                    conn, dt, quote_bars, closes, snap_path_str or "", stale_syms, False
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return ShadowSessionSummary(
            trade_date=dt, nav_by_track_arm=nav_out, shortfall_bps_by_track_arm=shortfall_out,
            fills_count=total_fills, rejects_count=total_rejects, snapshot_path=snap_path_str,
        )

    def get_nav_series(self, track: str, arm_id: str) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM shadow_daily_nav WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC",
                (track, arm_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_orders(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM shadow_orders ORDER BY trade_date DESC, order_id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def _query_gate_inputs(
        self, track: str, challenger_id: str, incumbent_id: str
    ) -> Tuple[List[sqlite3.Row], List[sqlite3.Row], Optional[float], int]:
        with closing(self._connect()) as conn:
            all_rows = conn.execute(
                """
                SELECT c.trade_date, c.daily_return AS r_chall, p.daily_return AS r_null, z.daily_return AS r_cash,
                       c.settle_quality, COALESCE(sp.provenance_valid, 0) AS prov_valid,
                       COALESCE(sp.provenance_status, 'MISSING_PROVENANCE') AS prov_status
                FROM shadow_daily_nav c
                JOIN shadow_daily_nav p
                  ON c.trade_date = p.trade_date AND c.track = p.track AND p.arm_id = 'passive_null'
                JOIN shadow_daily_nav z
                  ON c.trade_date = z.trade_date AND c.track = z.track AND z.arm_id = 'cash'
                LEFT JOIN shadow_session_provenance sp
                  ON sp.trade_date = c.trade_date
                WHERE c.track = ? AND c.arm_id = ?
                ORDER BY c.trade_date ASC
                """,
                (track, challenger_id),
            ).fetchall()
            valid_rows = [
                r for r in all_rows
                if str(r["settle_quality"]) == "CLEAN" and int(r["prov_valid"] or 0) == 1
            ]
            prov_failures = len(all_rows) - len(valid_rows)
            inc_rows = conn.execute(
                """
                SELECT c.trade_date, c.daily_return AS r_chall, i.daily_return AS r_inc
                FROM shadow_daily_nav c
                JOIN shadow_daily_nav i
                  ON c.trade_date = i.trade_date AND c.track = i.track AND i.arm_id = ?
                LEFT JOIN shadow_session_provenance sp
                  ON sp.trade_date = c.trade_date
                WHERE c.track = ? AND c.arm_id = ?
                  AND c.settle_quality = 'CLEAN' AND COALESCE(sp.provenance_valid, 0) = 1
                ORDER BY c.trade_date ASC
                """,
                (incumbent_id, track, challenger_id),
            ).fetchall()
            sb_row = conn.execute(
                """
                SELECT AVG(shortfall_bps) AS avg_sbps
                FROM shadow_orders
                WHERE track = ? AND arm_id = ? AND status = 'FILLED' AND shortfall_bps IS NOT NULL
                """,
                (track, challenger_id),
            ).fetchone()
        mean_sbps = float(sb_row["avg_sbps"]) if sb_row is not None and sb_row["avg_sbps"] is not None else None
        return valid_rows, inc_rows, mean_sbps, prov_failures

    @staticmethod
    def _validate_round_trip_leg_slippage(
        sym: str, cand_buy: Mapping[str, Any], sell_ord: Optional[Mapping[str, Any]], envelope_bps: float,
    ) -> List[str]:
        return [
            f"EXECUTION_SLIPPAGE_ENVELOPE_EXCEEDED:{leg_label}:{sym}:{float(leg['shortfall_bps']):.2f}bps"
            for leg_label, leg in (("BUY", cand_buy), ("SELL", sell_ord))
            if leg is not None and leg.get("shortfall_bps") is not None and abs(float(leg["shortfall_bps"])) > float(envelope_bps)
        ]

    @staticmethod
    def _load_round_trip_order_maps(
        conn: sqlite3.Connection, track: str, arm_id: str,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[int, Dict[str, Any]]]:
        buy_rows = conn.execute(
            "SELECT order_id, trade_date, symbol, filled_qty, exec_price, fee, shortfall_bps FROM shadow_orders WHERE track = ? AND arm_id = ? AND side = 'BUY' AND status = 'FILLED' ORDER BY trade_date ASC, order_id ASC",
            (track, arm_id),
        ).fetchall()
        sell_by_oid = {
            int(r["order_id"]): dict(r)
            for r in conn.execute("SELECT order_id, trade_date, symbol, filled_qty, exec_price, fee, shortfall_bps FROM shadow_orders WHERE track = ? AND arm_id = ? AND side = 'SELL' AND status = 'FILLED'", (track, arm_id)).fetchall()
        }
        buys_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        for b in buy_rows:
            buys_by_sym.setdefault(str(b["symbol"]), []).append(dict(b))
        return buys_by_sym, sell_by_oid

    @staticmethod
    def _rt_price_violation(
        track: str, sym: str, rt_cost: Any, cand_buy: Mapping[str, Any],
    ) -> Optional[str]:
        if track != "B":
            return None
        if float(rt_cost) > float(TRACK_B_MAX_PRICE_RMB):
            return f"TRACK_B_ENTRY_PRICE_CAP_EXCEEDED:{sym}:{rt_cost}"
        buy_px = cand_buy.get("exec_price")
        if buy_px is not None and float(buy_px) > float(TRACK_B_MAX_PRICE_RMB):
            return f"TRACK_B_BUY_PRICE_CAP_EXCEEDED:{sym}:{buy_px}"
        return None

    @staticmethod
    def _rt_sell_invalid(sell_ord: Mapping[str, Any], sym: str, qty: int) -> bool:  # CHANGED
        return qty <= 0 or str(sell_ord["symbol"]) != sym or int(sell_ord["filled_qty"]) < qty  # CHANGED

    @classmethod
    def _rt_violation_after_buy(
        cls, track: str, sym: str, exit_dt: str, rt_cost: Any, cand_buy: Mapping[str, Any],
        sell_ord: Mapping[str, Any], envelope_bps: float, sess_dates: Sequence[str],
    ) -> Optional[str]:
        buy_dt = str(cand_buy["trade_date"])
        if track == "B" and any(buy_dt < d < exit_dt for d in sess_dates):
            return f"TRACK_B_EXIT_NOT_NEXT_ELIGIBLE_SESSION:{sym}:{buy_dt}->{exit_dt}"
        if (cap_err := cls._rt_price_violation(track, sym, rt_cost, cand_buy)) is not None:
            return cap_err
        slip_errs = cls._validate_round_trip_leg_slippage(sym, cand_buy, sell_ord, envelope_bps)
        return slip_errs[0] if slip_errs else None

    @classmethod
    def _check_single_rt(
        cls, rt: sqlite3.Row, track: str, buys_by_sym: Mapping[str, Sequence[Dict[str, Any]]],
        sell_by_oid: Mapping[int, Dict[str, Any]], used_buy_ids: set[int], envelope_bps: float,
        sess_dates: Sequence[str] = (),
    ) -> Tuple[Optional[str], Optional[str]]:
        sym, realized_exit_dt, qty = str(rt["symbol"]), str(rt["trade_date"]), int(rt["qty"])  # CHANGED
        sell_ord = sell_by_oid.get(int(rt["sell_order_id"]))
        if sell_ord is None or cls._rt_sell_invalid(sell_ord, sym, qty):  # CHANGED
            return None, f"ROUND_TRIP_MISSING_OR_INVALID_SELL_ORDER:{sym}:{realized_exit_dt}"  # CHANGED
        exit_dt = str(sell_ord["trade_date"])  # CHANGED
        if realized_exit_dt != exit_dt:  # CHANGED
            return None, f"ROUND_TRIP_EXIT_DATE_MISMATCH:{sym}:{realized_exit_dt}!={exit_dt}"  # CHANGED
        cand_buy = next((b for b in buys_by_sym.get(sym, ()) if str(b["trade_date"]) < exit_dt and int(b["order_id"]) not in used_buy_ids), None)
        if cand_buy is None:
            return None, f"ROUND_TRIP_MISSING_PRIOR_BUY:{sym}:{exit_dt}"
        if (err := cls._rt_violation_after_buy(track, sym, exit_dt, rt["entry_avg_cost"], cand_buy, sell_ord, envelope_bps, sess_dates)) is not None:
            return None, err
        used_buy_ids.add(int(cand_buy["order_id"]))
        return str(cand_buy["trade_date"]), None

    @classmethod
    def _verify_round_trips(
        cls, conn: sqlite3.Connection, track: str, arm_id: str, slippage_envelope_bps: float = DEFAULT_SLIPPAGE_ENVELOPE_BPS,
    ) -> Tuple[int, int, List[str]]:
        """Verify completed buy->next-eligible-session sell round trips and execution parity."""
        rt_rows = conn.execute("SELECT * FROM shadow_realized_trades WHERE track = ? AND arm_id = ? ORDER BY trade_date ASC, trade_id ASC", (track, arm_id)).fetchall()
        sess_dates = [
            str(r["trade_date"])
            for r in conn.execute("SELECT DISTINCT trade_date FROM shadow_daily_nav WHERE track = ? ORDER BY trade_date ASC", (track,)).fetchall()
        ]
        buys_by_sym, sell_by_oid = cls._load_round_trip_order_maps(conn, track, arm_id)
        verified_count, distinct_entries, violations, used_buy_ids = 0, set(), [], set()
        for rt in rt_rows:
            entry_dt, err = cls._check_single_rt(rt, track, buys_by_sym, sell_by_oid, used_buy_ids, slippage_envelope_bps, sess_dates)
            if err is not None:
                violations.append(err)
            elif entry_dt is not None:
                distinct_entries.add(entry_dt)
                verified_count += 1
        return verified_count, len(distinct_entries), violations

    @staticmethod
    def _extract_gate_arrays(rows: Sequence[sqlite3.Row]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not rows:
            z = np.zeros(1, dtype=np.float64)
            return z, z, z
        return (
            np.asarray([float(r["r_chall"]) for r in rows], dtype=np.float64),
            np.asarray([float(r["r_null"]) for r in rows], dtype=np.float64),
            np.asarray([float(r["r_cash"]) for r in rows], dtype=np.float64),
        )

    @staticmethod
    def _compute_incumbent_lcb(inc_rows: Sequence[sqlite3.Row], seed: int) -> Optional[float]:
        if not inc_rows:
            return None
        uplift = _daily_log_growth_uplift(
            np.asarray([float(r["r_chall"]) for r in inc_rows], dtype=np.float64),
            np.asarray([float(r["r_inc"]) for r in inc_rows], dtype=np.float64),
        )
        lcb_vec, _, _ = _simultaneous_block_bootstrap_lcb(uplift[:, None], seed=seed)
        return float(lcb_vec[0])

    @staticmethod
    def _collect_gate_violations(
        tr: str, sessions_completed: int, effective_min: int, rt_count: int, effective_rt: int,
        distinct_entries: int, prov_failures: int, rt_violations: Sequence[str],
    ) -> List[str]:
        checks = (
            (prov_failures > 0, f"STALE_OR_MISSING_PROVENANCE_SESSIONS:{prov_failures}"),
            (sessions_completed < effective_min, f"INSUFFICIENT_SHADOW_SESSIONS:{sessions_completed}<{effective_min}"),
            (rt_count < effective_rt, f"INSUFFICIENT_ROUND_TRIPS:{rt_count}<{effective_rt}"),
            (tr == "A" and distinct_entries < effective_rt, f"INSUFFICIENT_DISTINCT_ENTRY_ROUND_TRIPS:{distinct_entries}<{effective_rt}"),
        )
        return [msg for failed, msg in checks if failed] + list(rt_violations)

    def evaluate_shadow_gate(
        self,
        challenger_id: str,
        *,
        track: str = "A",
        incumbent_id: str = "incumbent",
        min_sessions: Optional[int] = None,
        min_round_trips: Optional[int] = None,
        slippage_envelope_bps: float = DEFAULT_SLIPPAGE_ENVELOPE_BPS,
        dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
        pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
        n_trials: int = 1,
        trial_sr_variance: Optional[float] = None,
        seed: int = 42,
    ) -> ShadowGateResult:
        """Evaluate challenger on per-track short execution-parity gates (Track B: 5d+1RT, Track A: 10d+2 distinct RTs)."""
        tr = str(track or "A").strip().upper()
        effective_min = max(default_min_sessions_for_track(tr), int(min_sessions)) if min_sessions is not None else default_min_sessions_for_track(tr)
        effective_rt = max(default_min_round_trips_for_track(tr), int(min_round_trips)) if min_round_trips is not None else default_min_round_trips_for_track(tr)
        rows, inc_rows, mean_sbps, prov_failures = self._query_gate_inputs(tr, challenger_id, incumbent_id)
        with closing(self._connect()) as conn:
            rt_count, distinct_entries, rt_violations = self._verify_round_trips(conn, tr, challenger_id, slippage_envelope_bps=slippage_envelope_bps)
        sessions_completed = len(rows)
        violations = self._collect_gate_violations(
            tr, sessions_completed, effective_min, rt_count, effective_rt, distinct_entries, prov_failures, rt_violations,
        )
        r_chall, r_null, r_cash = self._extract_gate_arrays(rows)
        verdict = evaluate_candidate(
            {"shadow": r_chall}, {"shadow": r_null}, cash_returns={"shadow": r_cash},
            candidate_id=challenger_id, strategy_family=f"shadow_track_{tr}", feature_mode="live_shadow",
            n_trials=n_trials, trial_sr_variance=trial_sr_variance, dsr_threshold=dsr_threshold,
            pbo_threshold=pbo_threshold, seed=seed, constraint_violations=violations,
        )
        parity_ok = sessions_completed >= effective_min and rt_count >= effective_rt and (tr != "A" or distinct_entries >= effective_rt) and not rt_violations
        return ShadowGateResult(
            challenger_id=challenger_id, track=tr, sessions_completed=sessions_completed, min_sessions=effective_min,
            gate_passed=bool(verdict.promoted and parity_ok), verdict=verdict,
            vs_incumbent_lcb=self._compute_incumbent_lcb(inc_rows, seed), mean_shortfall_bps=mean_sbps,
            reject_reasons=list(verdict.reject_reasons), round_trips_completed=rt_count,
            min_round_trips=effective_rt, distinct_entry_sessions=distinct_entries, provenance_failures=prov_failures,
        )

    def _query_guardrail_rows(self, tr: str, arm_id: str) -> Tuple[List[sqlite3.Row], List[sqlite3.Row]]:
        with closing(self._connect()) as conn:
            nav_rows = conn.execute(
                """
                SELECT i.trade_date, i.daily_return AS r_inc, p.daily_return AS r_null, z.daily_return AS r_cash,
                       i.cash_balance, i.settle_quality, COALESCE(sp.provenance_valid, 1) AS prov_valid
                FROM shadow_daily_nav i
                JOIN shadow_daily_nav p ON i.trade_date = p.trade_date AND i.track = p.track AND p.arm_id = 'passive_null'
                JOIN shadow_daily_nav z ON i.trade_date = z.trade_date AND i.track = z.track AND z.arm_id = 'cash'
                LEFT JOIN shadow_session_provenance sp ON sp.trade_date = i.trade_date
                WHERE i.track = ? AND i.arm_id = ? ORDER BY i.trade_date ASC
                """,
                (tr, arm_id),
            ).fetchall()
            fill_rows = conn.execute(
                """
                SELECT trade_date,
                       SUM(shortfall_bps * COALESCE(NULLIF(amount, 0), 1.0)) / SUM(COALESCE(NULLIF(amount, 0), 1.0)) AS daily_sbps
                FROM shadow_orders
                WHERE track = ? AND arm_id = ? AND status = 'FILLED' AND shortfall_bps IS NOT NULL
                GROUP BY trade_date
                ORDER BY trade_date ASC
                """,
                (tr, arm_id),
            ).fetchall()
        return nav_rows, fill_rows

    def _persist_guardrail_breach(
        self, latest_dt: str, tr: str, arm_id: str, candidate_id: str, next_state: str,
        report: Any, risk_block: bool, e_vals: Dict[str, Any], ledger_db: Optional[Path],
    ) -> None:
        reason_txt = f"E_PROCESS_TRIGGERED:{','.join(report.triggered_streams)}" if report.demote else "STALE_OR_INVARIANT_RISK_BLOCK"
        with closing(self._connect(immediate=True)) as conn, conn:
            conn.execute(
                """
                INSERT INTO shadow_guardrail_events (
                    trade_date, track, arm_id, state, demote, risk_block,
                    triggered_streams, e_values_json, threshold, reason, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (latest_dt, tr, arm_id, next_state, 1 if report.demote else 0, 1 if risk_block else 0,
                 json.dumps(report.triggered_streams), json.dumps(e_vals, sort_keys=True), float(report.threshold), reason_txt, _now_iso_bjt()),
            )
        if report.demote and ledger_db is not None:
            TrialLedger(ledger_db).record_incumbent_state(
                tr, arm_id, candidate_id, "DEMOTED_SELL_ONLY",
                reason=reason_txt, details={"trade_date": latest_dt, "e_values": e_vals, "threshold": report.threshold},
            )

    @staticmethod
    def _guardrail_state_and_risk(latest: sqlite3.Row, demote: bool) -> Tuple[str, bool]:
        risk_block = bool(
            float(latest["cash_balance"]) < 0.0
            or str(latest["settle_quality"]) != "CLEAN"
            or int(latest["prov_valid"] or 0) == 0
        )
        next_state = "DEMOTED_SELL_ONLY" if demote else ("RISK_BLOCKED" if risk_block else "ACTIVE")
        return next_state, risk_block

    @staticmethod
    def _empty_guardrail_result(tr: str, arm_id: str, d: int, k: Optional[int], alpha: float) -> Dict[str, Any]:
        k_def = max(1, int(k or 1))
        return {
            "track": tr, "arm_id": arm_id, "demote": False, "risk_block": False,
            "state": "ACTIVE", "triggered_streams": [], "e_values": {},
            "threshold": 3.0 * d * (d + 1) * k_def * (k_def + 1) / alpha,
        }

    def evaluate_incumbent_guardrail(
        self,
        track: str,
        *,
        arm_id: str = "incumbent",
        candidate_id: str = "incumbent",
        ledger_db: Optional[Path] = None,
        envelope_cost_bps: float = 15.0,
        d: int = 1,
        k: Optional[int] = None,
        alpha: float = 0.01,
    ) -> Dict[str, Any]:
        """Run 3-stream sequential e-process guardrail on active Incumbent and demote fail-closed on breach."""
        tr = str(track or "A").strip().upper()
        nav_rows, fill_rows = self._query_guardrail_rows(tr, arm_id)
        if not nav_rows:
            return self._empty_guardrail_result(tr, arm_id, d, k, alpha)
        excess_cost = [(float(f["daily_sbps"]) - float(envelope_cost_bps)) / 10000.0 for f in fill_rows]
        report = compute_incumbent_e_process(
            [float(r["r_inc"]) for r in nav_rows], [float(r["r_null"]) for r in nav_rows],
            [float(r["r_cash"]) for r in nav_rows], excess_cost, d=d, k=k, alpha=alpha,
        )
        next_state, risk_block = self._guardrail_state_and_risk(nav_rows[-1], report.demote)
        e_vals = {name: {"e_value": sr.e_value, "max_e_value": sr.max_e_value, "triggered": sr.triggered} for name, sr in report.streams.items()}
        latest_dt = str(nav_rows[-1]["trade_date"])
        if report.demote or risk_block:
            self._persist_guardrail_breach(latest_dt, tr, arm_id, candidate_id, next_state, report, risk_block, e_vals, ledger_db)
        return {
            "track": tr, "arm_id": arm_id, "trade_date": latest_dt, "demote": report.demote, "risk_block": risk_block,
            "state": next_state, "triggered_streams": list(report.triggered_streams), "e_values": e_vals, "threshold": report.threshold,
        }
