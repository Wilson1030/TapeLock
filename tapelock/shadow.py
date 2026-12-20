"""60-trading-day sealed shadow arena and Tencent batch quote adapter."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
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

from tapelock.corp_actions import CorporateAction, apply_corporate_action_to_portfolio
from tapelock.corp_actions_feed import corp_actions_for_date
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
    e_process_threshold,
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
# Official EOD close quotes (closing-auction print) live in a separate window from the
# 14:40 order-provenance snapshot: settlement must never reuse 14:40 prices as the close.
EOD_CLOSE_WIN_START = "14:57:00"
_EOD_CAPTURE_END = "23:59:59"
MAX_EOD_QUOTE_AGE_SECONDS = 4 * 3600.0
PROVENANCE_KIND_ORDER_1440 = "order_1440"
PROVENANCE_KIND_EOD_CLOSE = "eod_close"
_PROVENANCE_STATUS_BY_KIND = {
    PROVENANCE_KIND_ORDER_1440: "VERIFIED_1440",
    PROVENANCE_KIND_EOD_CLOSE: "VERIFIED_EOD_CLOSE",
}
# Legacy mirrored bots are only skipped while the legacy table explicitly marks them dormant.
_MIRRORED_DORMANT_STATUSES = frozenset({"RETIRED", "ARCHIVED", "STOPPED", "PAUSED", "DISABLED", "INACTIVE"})
_MIN_CORE_ARM_EQUITY = Decimal("0.01")


# Wave 5 (4-model council lock): no Track A/B shadow promotion can be decided on fewer than 15
# independent paired sessions, so a 5-session Track B sample can never collapse the bootstrap.
MIN_PAIRED_SESSIONS_FOR_PROMOTION = 15


def default_min_sessions_for_track(track: str) -> int:
    base = TRACK_B_MIN_SHADOW_SESSIONS if str(track or "A").strip().upper() == "B" else TRACK_A_MIN_SHADOW_SESSIONS
    return max(int(base), MIN_PAIRED_SESSIONS_FOR_PROMOTION)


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


def is_eod_close_quote(q: Union[LiveQuote, QuoteBar, Mapping[str, Any]], trade_date: str) -> bool:
    """Return True when a quote carries an official closing-auction print for trade_date."""
    dt = normalize_date_str(trade_date)
    q_dt = _parse_iso_bjt_opt(_extract_quote_raw_ts(q))
    if q_dt is None:
        return False
    return q_dt.date().isoformat() == dt and q_dt.strftime("%H:%M:%S") >= EOD_CLOSE_WIN_START


def _eod_quote_age_error(q: Any, cap_dt: datetime, trade_date: str, max_age: float) -> Optional[str]:
    """Return a provenance failure status for one EOD settlement quote, or None when valid."""
    q_dt = _parse_iso_bjt_opt(_extract_quote_raw_ts(q))
    if q_dt is None:
        return "MISSING_QUOTE_TIMESTAMP"
    if q_dt.date().isoformat() != trade_date:
        return "EOD_QUOTE_DATE_MISMATCH"
    if q_dt.strftime("%H:%M:%S") < EOD_CLOSE_WIN_START:
        return "NOT_EOD_CLOSE_QUOTE"
    age = (cap_dt - q_dt).total_seconds()
    if age < -5.0 or age > float(max_age):
        return "STALE_QUOTE_AGE"
    return None


def _evaluate_eod_quotes_provenance(
    quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    trade_date: str,
    *,
    captured_at_bjt: Optional[str] = None,
    max_quote_age_sec: float = MAX_EOD_QUOTE_AGE_SECONDS,
) -> Dict[str, Any]:
    """Verify settlement quotes are official >=14:57 closing prints captured after the close."""
    eff_ts = _now_iso_bjt() if captured_at_bjt is None else captured_at_bjt
    cap_dt = _parse_iso_bjt_opt(eff_ts)
    if cap_dt is None:
        return _prov_fail("INVALID_CAPTURE_TIMESTAMP", str(eff_ts))
    cap_iso = cap_dt.isoformat(timespec="seconds")
    if cap_dt.date().isoformat() != trade_date:
        return _prov_fail("EOD_CAPTURE_DATE_MISMATCH", cap_iso)
    if cap_dt.strftime("%H:%M:%S") < EOD_CLOSE_WIN_START:
        return _prov_fail("EOD_CAPTURE_BEFORE_CLOSE", cap_iso)
    max_age = 0.0
    for checked, q in enumerate(quotes.values()):
        err = _eod_quote_age_error(q, cap_dt, trade_date, max_quote_age_sec)
        if err is not None:
            return _prov_fail(err, cap_iso, checked=checked)
        q_dt = _parse_iso_bjt_opt(_extract_quote_raw_ts(q))
        max_age = max(max_age, max(0.0, (cap_dt - q_dt).total_seconds()))
    checked = len(quotes)
    if checked == 0:
        return _prov_fail("EMPTY_QUOTES", cap_iso)
    return {
        "provenance_valid": True, "provenance_status": "VERIFIED_EOD_CLOSE",
        "captured_at": cap_iso, "max_quote_age_sec": max_age, "checked_count": checked,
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
    rule_id: str = ""
    logic_type: str = ""
    trail_pct: Optional[Decimal] = None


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
    pending_cash_div TEXT NOT NULL,
    entry_fee TEXT NOT NULL DEFAULT '0.00'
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
    rule_id TEXT NOT NULL DEFAULT '',
    logic_type TEXT NOT NULL DEFAULT '',
    trail_pct REAL,
    peak_price REAL,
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

CREATE TABLE IF NOT EXISTS redteam_challenges (
    challenge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    challenge_week TEXT NOT NULL DEFAULT '',
    track TEXT NOT NULL DEFAULT 'A',
    arm_id TEXT NOT NULL DEFAULT '',
    rule_id TEXT NOT NULL,
    direction TEXT NOT NULL DEFAULT 'TOP',
    challenge_text TEXT NOT NULL DEFAULT '',
    falsification_condition TEXT NOT NULL DEFAULT '',
    bot_choice TEXT NOT NULL DEFAULT 'PENDING',
    bot_rationale TEXT NOT NULL DEFAULT '',
    resolved_at TEXT NOT NULL DEFAULT '',
    resolution TEXT NOT NULL DEFAULT '',
    realized_pnl REAL,
    status TEXT NOT NULL DEFAULT 'OPEN'
);
CREATE INDEX IF NOT EXISTS idx_redteam_week ON redteam_challenges (challenge_week DESC, challenge_id DESC);

CREATE TABLE IF NOT EXISTS shadow_session_provenance (
    trade_date TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    provenance_status TEXT NOT NULL,
    provenance_valid INTEGER NOT NULL,
    max_quote_age_sec REAL,
    checked_count INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS anti_playbook_entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL DEFAULT '',
    arm_id TEXT NOT NULL DEFAULT '',
    candidate_id TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    lesson TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_anti_playbook_entries_update
BEFORE UPDATE ON anti_playbook_entries
BEGIN
    SELECT RAISE(ABORT, 'shadow ledger is append-only: UPDATE forbidden on anti_playbook_entries');
END;
CREATE TRIGGER IF NOT EXISTS forbid_anti_playbook_entries_delete
BEFORE DELETE ON anti_playbook_entries
BEGIN
    SELECT RAISE(ABORT, 'shadow ledger is append-only: DELETE forbidden on anti_playbook_entries');
END;

CREATE TABLE IF NOT EXISTS shadow_corp_action_applies (
    trade_date TEXT NOT NULL,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, track, arm_id, symbol)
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


def _rsi_safe_float(raw: Any, default: float = 0.0) -> float:
    try:
        val = float(raw if raw is not None else default)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _rsi_order_attr(order_row: Optional[sqlite3.Row], key: str) -> str:
    if order_row is None:
        return ""
    return str(order_row[key] or "").strip()


def _rsi_find_entry_order(
    sym: str, sell_oid: int, exit_ord: Optional[sqlite3.Row],
    buys_by_symbol: Mapping[str, Sequence[sqlite3.Row]],
) -> Optional[sqlite3.Row]:
    if exit_ord is None:
        return None
    entry: Optional[sqlite3.Row] = None
    for cand in buys_by_symbol.get(sym, ()):
        if int(cand["order_id"]) >= sell_oid:
            break
        entry = cand
    return entry


def _rsi_trade_attribution(
    rt: sqlite3.Row, order_by_id: Mapping[int, sqlite3.Row],
    buys_by_symbol: Mapping[str, Sequence[sqlite3.Row]],
) -> Tuple[str, str, float]:
    sell_oid = int(rt["sell_order_id"] or 0)
    exit_ord = order_by_id.get(sell_oid)
    entry_ord = _rsi_find_entry_order(str(rt["symbol"]), sell_oid, exit_ord, buys_by_symbol)
    rule_id = _rsi_order_attr(exit_ord, "rule_id") or _rsi_order_attr(entry_ord, "rule_id") or "untagged"
    logic = _rsi_order_attr(exit_ord, "logic_type") or _rsi_order_attr(entry_ord, "logic_type")
    return rule_id, logic, _rsi_safe_float(rt["net_pnl"])


def _rsi_accumulate_bucket(
    buckets: Dict[str, Dict[str, Any]], rule_id: str, logic: str, pnl: float
) -> None:
    b = buckets.setdefault(
        rule_id,
        {"closed_trades": 0, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0,
         "total_net_pnl": 0.0, "logic_types": set()},
    )
    b["closed_trades"] += 1
    b["total_net_pnl"] += pnl
    if pnl > 0:
        b["wins"] += 1
        b["gross_profit"] += pnl
    elif pnl < 0:
        b["losses"] += 1
        b["gross_loss"] += -pnl
    if logic:
        b["logic_types"].add(logic)


def _half_kelly_pct(win_rate: float, payoff: Optional[float], closed: int, min_trades: int = 5) -> Optional[float]:
    """Advisory read-only half-Kelly sizing reference (percent of equity); never caps orders."""
    if closed < max(1, int(min_trades)) or payoff is None or payoff <= 0.0 or win_rate <= 0.0:
        return None
    f_full = (win_rate * payoff - (1.0 - win_rate)) / payoff
    return round(max(0.0, f_full / 2.0) * 100.0, 2)


def _rsi_bucket_edge_stats(b: Mapping[str, Any], closed: int) -> Dict[str, Any]:
    wins, losses = int(b["wins"]), int(b.get("losses") or 0)
    gross_profit, gross_loss = float(b["gross_profit"]), float(b["gross_loss"])
    win_rate = round(wins / closed, 4) if closed else 0.0
    avg_win = round(gross_profit / wins, 4) if wins else 0.0
    avg_loss = round(gross_loss / losses, 4) if losses else 0.0
    payoff = round(avg_win / avg_loss, 4) if avg_loss > 0 else None
    return {"win_rate": win_rate, "avg_win": avg_win, "avg_loss": avg_loss, "payoff_ratio": payoff}


def _rsi_format_buckets(buckets: Mapping[str, Mapping[str, Any]], min_trades: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rule_id, b in buckets.items():
        closed = int(b["closed_trades"])
        gross_loss = float(b["gross_loss"])
        logic_types = sorted(b["logic_types"])
        edge = _rsi_bucket_edge_stats(b, closed)
        out.append({
            "rule_id": rule_id,
            "logic_type": logic_types[0] if logic_types else "",
            "logic_types": logic_types,
            "closed_trades": closed,
            "win_rate": edge["win_rate"],
            "avg_win": edge["avg_win"],
            "avg_loss": edge["avg_loss"],
            "payoff_ratio": edge["payoff_ratio"],
            "suggested_half_kelly_pct": _half_kelly_pct(edge["win_rate"], edge["payoff_ratio"], closed, min_trades),
            "sizing_advisory_only": True,
            "avg_net_pnl": round(float(b["total_net_pnl"]) / closed, 4) if closed else 0.0,
            "total_net_pnl": round(float(b["total_net_pnl"]), 2),
            "profit_factor": round(float(b["gross_profit"]) / gross_loss, 4) if gross_loss > 0 else None,
            "sample_ready": closed >= int(min_trades),
        })
    out.sort(key=lambda r: (-r["total_net_pnl"], -r["closed_trades"], r["rule_id"]))
    return out


def _load_regime_map_conn(conn: sqlite3.Connection) -> Dict[str, str]:
    """Read persisted daily market regime labels (intel_regime_daily) when available."""
    if not ShadowLedger._table_exists(conn, "intel_regime_daily"):
        return {}
    try:
        rows = conn.execute("SELECT trade_date, regime FROM intel_regime_daily ORDER BY trade_date ASC").fetchall()
    except sqlite3.OperationalError:
        return {}
    return {str(r["trade_date"])[:10]: str(r["regime"] or "").upper() for r in rows}


def _regime_label_for(regime_map: Mapping[str, str], dt: str) -> str:
    day = str(dt or "")[:10]
    if not regime_map or not day:
        return ""
    if day in regime_map:
        return regime_map[day]
    earlier = [d for d in regime_map if d <= day]
    return regime_map[max(earlier)] if earlier else ""


def _accumulate_regime_buckets(
    buckets: Dict[str, Dict[str, Dict[str, Any]]], rule_id: str, regime: str, pnl: float
) -> None:
    if regime not in ("RISK_ON", "RISK_OFF", "MIXED"):
        return
    bucket = "favorable" if regime == "RISK_ON" else "adverse"
    b = buckets.setdefault(rule_id, {}).setdefault(
        bucket, {"closed_trades": 0, "wins": 0, "total_net_pnl": 0.0}
    )
    b["closed_trades"] += 1
    b["total_net_pnl"] += pnl
    if pnl > 0:
        b["wins"] += 1


def _format_regime_breakdown(buckets: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    avg_by_bucket: Dict[str, float] = {}
    for bucket, b in buckets.items():
        closed = int(b["closed_trades"])
        avg = round(float(b["total_net_pnl"]) / closed, 4) if closed else 0.0
        avg_by_bucket[bucket] = avg
        out[bucket] = {
            "closed_trades": closed,
            "win_rate": round(int(b["wins"]) / closed, 4) if closed else 0.0,
            "total_net_pnl": round(float(b["total_net_pnl"]), 2),
            "avg_net_pnl": avg,
        }
    if "favorable" in out and "adverse" in out:
        out["favorable_minus_adverse_per_trade"] = round(avg_by_bucket["favorable"] - avg_by_bucket["adverse"], 4)
    return out


def _rsi_created_day(raw: Any) -> str:
    txt = str(raw or "").strip()
    if len(txt) >= 10 and txt[4:5] == "-" and txt[7:8] == "-":
        return txt[:10]
    return ""


def _rsi_in_window(dt: str, start: str, end: str) -> bool:
    return (not start or dt >= start) and (not end or dt < end)


def _rsi_playbook_series(
    nav_rows: Sequence[sqlite3.Row],
    passive_rows: Sequence[sqlite3.Row],
    trade_rows: Sequence[sqlite3.Row],
) -> Tuple[Dict[str, float], List[Tuple[str, float]], List[str]]:
    passive_by_date = {
        str(r["trade_date"])[:10]: _rsi_safe_float(r["daily_return"]) for r in passive_rows
    }
    nav_pairs = [(str(r["trade_date"])[:10], _rsi_safe_float(r["daily_return"])) for r in nav_rows]
    trade_dates = [str(r["trade_date"])[:10] for r in trade_rows]
    return passive_by_date, nav_pairs, trade_dates


def _rsi_playbook_window_stats(
    start: str, end: str,
    nav_pairs: Sequence[Tuple[str, float]],
    passive_by_date: Mapping[str, float],
    trade_dates: Sequence[str],
) -> Tuple[int, float, float, int]:
    in_window = [(dt, ret) for dt, ret in nav_pairs if _rsi_in_window(dt, start, end)]
    bot_growth, passive_growth = 1.0, 1.0
    for dt, ret in in_window:
        bot_growth *= 1.0 + ret
        passive_growth *= 1.0 + passive_by_date.get(dt, 0.0)
    cum_ret = bot_growth - 1.0
    excess = cum_ret - (passive_growth - 1.0)
    trades_count = sum(1 for dt in trade_dates if _rsi_in_window(dt, start, end))
    return len(in_window), cum_ret, excess, trades_count


def _lake_ohlc_source(con: Any, lake_path: Path) -> Optional[str]:
    tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
    if "fact_daily_bfq" in tables:
        return "fact_daily_bfq"
    part_dir = lake_path / "fact_daily_bfq"
    if not list(part_dir.glob("year=*/*.parquet")):
        return None
    return f"read_parquet('{(part_dir / 'year=*' / '*.parquet').as_posix()}', hive_partitioning=true)"


def _lake_ohlc_query(con: Any, src: str, syms: Sequence[str], start_dt: str, end_dt: str) -> List[Tuple[Any, ...]]:
    marks = ",".join("?" for _ in syms)
    return con.execute(
        f"SELECT code, CAST(trade_date AS VARCHAR), high, low, close FROM {src} "
        f"WHERE code IN ({marks}) AND LEFT(CAST(trade_date AS VARCHAR), 10) BETWEEN ? AND ? "
        "ORDER BY code, trade_date",
        [*syms, start_dt, end_dt],
    ).fetchall()


def _lake_ohlc_connect(lake_path: Path) -> Optional[Any]:
    try:
        import duckdb
        duck_path = lake_path / "ashare_lake.duckdb"
        if duck_path.exists():
            return duckdb.connect(str(duck_path), read_only=True)
        return duckdb.connect(":memory:")
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("xray lake open failed: %s", exc)
        return None


def _lake_ohlc_target(symbols: Sequence[str], lake_dir: Optional[Path]) -> Optional[Tuple[Path, List[str]]]:
    syms = [str(s).strip().lower() for s in symbols if str(s).strip()]
    if not syms:
        return None
    if lake_dir is None:
        return None
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        return None
    return lake_path, syms


def _ohlc_rows_to_map(rows: Sequence[Tuple[Any, ...]]) -> Dict[str, List[Tuple[str, float, float, float]]]:
    out: Dict[str, List[Tuple[str, float, float, float]]] = {}
    for code, trade_date, high, low, close in rows:
        px = _rsi_safe_float(close)
        if px > 0:
            out.setdefault(str(code).lower(), []).append(
                (str(trade_date)[:10], _rsi_safe_float(high, px), _rsi_safe_float(low, px), px)
            )
    return out


def _lake_ohlc_map(
    lake_dir: Optional[Path], symbols: Sequence[str], start_dt: str, end_dt: str,
) -> Dict[str, List[Tuple[str, float, float, float]]]:
    """Read-only (date, high, low, close) series per symbol from the lake; {} on any failure."""
    target = _lake_ohlc_target(symbols, lake_dir)
    if target is None:
        return {}
    lake_path, syms = target
    con = _lake_ohlc_connect(lake_path)
    if con is None:
        return {}
    try:
        src = _lake_ohlc_source(con, lake_path)
        rows = _lake_ohlc_query(con, src, syms, start_dt, end_dt) if src is not None else []
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("xray lake query failed: %s", exc)
        return {}
    finally:
        con.close()
    return _ohlc_rows_to_map(rows)


def _entry_order_dates(
    conn: sqlite3.Connection, track: str, arm_id: str,
) -> Dict[str, List[Tuple[int, str]]]:
    try:
        rows = conn.execute(
            "SELECT order_id, symbol, trade_date FROM shadow_orders "
            "WHERE track = ? AND arm_id = ? AND side = 'BUY' ORDER BY order_id ASC",
            (track, arm_id),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    out: Dict[str, List[Tuple[int, str]]] = {}
    for r in rows:
        out.setdefault(str(r["symbol"]), []).append((int(r["order_id"]), str(r["trade_date"])[:10]))
    return out


def _entry_date_before(buys: Sequence[Tuple[int, str]], sell_order_id: int) -> str:
    day = ""
    for oid, trade_date in buys:
        if oid < sell_order_id:
            day = trade_date
    return day


def _trade_excursion_stats(
    series: Sequence[Tuple[str, float, float, float]], entry_dt: str, exit_dt: str, entry_px: float,
) -> Tuple[Optional[float], Optional[float]]:
    window = [(d, h, l) for d, h, l, _ in series if entry_dt <= d <= exit_dt]
    if not window or entry_px <= 0.0:
        return None, None
    mfe = max(h for _, h, _ in window) / entry_px - 1.0
    mae = min(l for _, _, l in window) / entry_px - 1.0
    return mfe, mae


def _post_exit_5d_return(
    series: Sequence[Tuple[str, float, float, float]], exit_dt: str,
) -> Optional[float]:
    idx = next((i for i, (d, _, _, _) in enumerate(series) if d >= exit_dt), None)
    if idx is None or idx + 5 >= len(series):
        return None
    base_close = series[idx][3]
    return (series[idx + 5][3] / base_close - 1.0) if base_close > 0 else None


def _accumulate_exit_metrics(acc: Dict[str, Any], rt: sqlite3.Row, series: Sequence[Tuple[str, float, float, float]], entry_dt: str, exit_dt: str) -> None:
    qty = int(rt["qty"] or 0)
    entry_px = _rsi_safe_float(rt["entry_avg_cost"])
    if qty <= 0 or entry_px <= 0.0:
        return
    mfe, mae = _trade_excursion_stats(series, entry_dt, exit_dt, entry_px)
    realized_pct = _rsi_safe_float(rt["net_pnl"]) / (entry_px * qty)
    if mfe is not None:
        acc["mfe"].append(mfe)
        if mfe > 0.01:
            acc["capture"].append(realized_pct / mfe)
    if mae is not None:
        acc["mae"].append(mae)
    drift = _post_exit_5d_return(series, exit_dt)
    if drift is not None:
        acc["drift"].append(drift)


def _mean_or_none(vals: Sequence[float], digits: int = 4) -> Optional[float]:
    return round(float(sum(vals)) / len(vals), digits) if vals else None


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
        lake_dir: Optional[Path] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.slippage_rate = to_decimal(slippage_rate)
        self.participation_cap = to_decimal(participation_cap) if participation_cap is not None else None
        self.include_transfer_fee = bool(include_transfer_fee)
        self.lake_dir = Path(lake_dir) if lake_dir is not None else None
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
                self._ensure_columns(conn)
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

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection) -> None:
        """Additive, idempotent column migrations for arenas created by older builds."""
        migrations = (
            ("shadow_arms", "initial_equity", "TEXT NOT NULL DEFAULT '0.00'"),
            ("shadow_positions", "entry_fee", "TEXT NOT NULL DEFAULT '0.00'"),
            # Wave 5: immutable order attribution (which rule / which logic type produced it).
            ("shadow_orders", "rule_id", "TEXT NOT NULL DEFAULT ''"),
            ("shadow_orders", "logic_type", "TEXT NOT NULL DEFAULT ''"),
            # Wave 7B: TRAILING_STOP retrace fraction + ratcheted peak price.
            ("shadow_orders", "trail_pct", "REAL"),
            ("shadow_orders", "peak_price", "REAL"),
        )
        for table, column, ddl in migrations:
            cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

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
                    track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date,
                    pending_cash_div, entry_fee
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track, arm_id, canon, int(lot.qty), str(q4(lot.cost_price)),
                    lot.buy_date, lot.unlock_after_date, str(q2(lot.pending_cash_div)),
                    str(q2(lot.entry_fee)),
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

    @classmethod
    def _core_arm_reference_book(cls, conn: sqlite3.Connection, track: str, fallback: Decimal) -> Tuple[Decimal, Decimal]:
        """Return (reference cash, reference equity) used to seed a missing core arm on this track."""
        rows = conn.execute(
            """
            SELECT arm_id, arm_role, initial_cash, initial_equity FROM shadow_arms
            WHERE track = ? ORDER BY arm_id ASC
            """,
            (track,),
        ).fetchall()
        non_cash = [r for r in rows if str(r["arm_role"]) != "cash"]
        ref_equity = max((cls._arm_baseline_equity(r) for r in non_cash), default=Decimal("0.00"))
        if ref_equity < _MIN_CORE_ARM_EQUITY:
            ref_equity = fallback
        ref_cash = q2(non_cash[0]["initial_cash"]) if non_cash else ref_equity
        return (ref_cash if ref_cash > Decimal("0.00") else ref_equity), ref_equity

    def ensure_core_arms(
        self,
        *,
        started_date: Optional[str] = None,
        track_a_cash: Decimal = DEFAULT_TRACK_A_CAPITAL,
        track_b_cash: Decimal = TRACK_B_DEFAULT_CAPITAL,
    ) -> List[Tuple[str, str]]:
        """Idempotently seed any missing CORE_ARMS (incumbent/passive_null/cash) per track.

        `init_arena` is skipped whenever `list_arms()` is non-empty, which left migrated-only
        arenas without passive_null/cash baseline NAV series and blocked EOD promotion.
        Returns the (track, arm_id) pairs that were newly created.
        """
        defaults = {"A": to_decimal(track_a_cash), "B": to_decimal(track_b_cash)}
        created: List[Tuple[str, str]] = []
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for track in ("A", "B"):
                    have = {
                        str(r["arm_id"])
                        for r in conn.execute("SELECT arm_id FROM shadow_arms WHERE track = ?", (track,)).fetchall()
                    }
                    missing = [(aid, role) for aid, role in self.CORE_ARMS if aid not in have]
                    if not missing:
                        continue
                    ref_cash, ref_equity = self._core_arm_reference_book(conn, track, defaults.get(track, DEFAULT_TRACK_A_CAPITAL))
                    for arm_id, role in missing:
                        arm_cash = ref_equity if role == "cash" else ref_cash
                        self._insert_arm_and_lots(
                            conn, track, arm_id, role, arm_cash, arm_cash, ref_equity, (), started_date
                        )
                        created.append((track, arm_id))
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return created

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
                    entry_fee=q2(lr["entry_fee"] or "0.00"),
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
                        track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date,
                        pending_cash_div, entry_fee
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track, arm_id, sym, int(lot.qty), str(q4(lot.cost_price)),
                        lot.buy_date, lot.unlock_after_date, str(q2(lot.pending_cash_div)),
                        str(q2(lot.entry_fee)),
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
                    trail = getattr(spec, "trail_pct", None)
                    cur = conn.execute(
                        """
                        INSERT INTO shadow_orders (
                            trade_date, track, arm_id, symbol, side, order_type, qty,
                            expected_price, cond_low, cond_high, trail_pct, status, reason,
                            rule_id, logic_type, submitted_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)
                        """,
                        (
                            dt, track, arm_id, canon, spec.side.strip().upper(),
                            spec.order_type.strip().upper(), int(spec.qty),
                            float(spec.expected_price) if spec.expected_price is not None else None,
                            float(spec.cond_low) if spec.cond_low is not None else None,
                            float(spec.cond_high) if spec.cond_high is not None else None,
                            float(trail) if trail is not None else None,
                            spec.reason, getattr(spec, "rule_id", ""), getattr(spec, "logic_type", ""), now_ts,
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
                trail = getattr(spec, "trail_pct", None)
                conn.execute(
                    """
                    INSERT INTO shadow_orders (
                        trade_date, track, arm_id, symbol, side, order_type, qty,
                        expected_price, cond_low, cond_high, trail_pct, status, reason,
                        rule_id, logic_type, submitted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?)
                    """,
                    (
                        dt, track, arm_id, canon, spec.side.strip().upper(),
                        spec.order_type.strip().upper(), int(spec.qty),
                        float(exp_px) if exp_px is not None else None,
                        float(spec.cond_low) if spec.cond_low is not None else None,
                        float(spec.cond_high) if spec.cond_high is not None else None,
                        float(trail) if trail is not None else None,
                        spec.reason, getattr(spec, "rule_id", ""), getattr(spec, "logic_type", ""), now_ts,
                    ),
                )

    @staticmethod
    def _build_order_request(
        row: sqlite3.Row, dt: str, bot_id: str, sym: str, side: str, *, peak_override: Optional[Decimal] = None,
    ) -> OrderRequest:
        c_low = row["cond_low"]
        c_high = row["cond_high"]
        keys = row.keys() if hasattr(row, "keys") else ()
        trail_raw = row["trail_pct"] if "trail_pct" in keys else None
        peak_raw = peak_override if peak_override is not None else (row["peak_price"] if "peak_price" in keys else None)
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
            trail_pct=to_decimal(trail_raw) if trail_raw is not None else None,
            stop_price=to_decimal(peak_raw) if peak_raw is not None else None,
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
        *,
        peak_override: Optional[Decimal] = None,
    ) -> MatchDecision:
        oid = int(row["order_id"])
        sym = str(row["symbol"])
        side = str(row["side"]).upper()
        if (gate := self._precheck_order_gates(oid, sym, side, track, arm_role, current, q, stale_syms)) is not None:
            return gate
        assert q is not None
        req = self._build_order_request(row, dt, current.bot_id, sym, side, peak_override=peak_override)
        return try_match(
            req, q, current,
            participation_cap=self.participation_cap,
            slippage_rate=self.slippage_rate,
            include_transfer_fee=self.include_transfer_fee,
        )

    @staticmethod
    def _prev_peak(row: sqlite3.Row) -> Optional[Decimal]:
        keys = row.keys() if hasattr(row, "keys") else ()
        raw = row["peak_price"] if "peak_price" in keys else None
        return to_decimal(raw) if raw is not None else None

    @classmethod
    def _ratchet_trailing_peak(
        cls, conn: sqlite3.Connection, row: sqlite3.Row, q: Optional[QuoteBar],
    ) -> Optional[Decimal]:
        """Update the tracked peak for a TRAILING_STOP order (high-water mark only moves up)."""
        if q is None or str(row["order_type"]).upper() != "TRAILING_STOP":
            return None
        prev = cls._prev_peak(row)
        quote_high = q.high if q.high is not None else q.price
        candidates = [px for px in (prev, quote_high, q.price) if px is not None and px > Decimal("0")]
        if not candidates:
            return prev
        peak = max(candidates)
        if prev is not None and peak <= prev:
            return prev
        conn.execute("UPDATE shadow_orders SET peak_price = ? WHERE order_id = ?", (float(peak), int(row["order_id"])))
        return peak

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
            exp_fee = calc_fee(dec.amount, side, include_transfer_fee=self.include_transfer_fee, trade_date=dt)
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

    @staticmethod
    def _expire_orders(
        conn: sqlite3.Connection, dt: str, track: str, arm_id: str, *, status: str, reason: str,
    ) -> int:
        """Mark a leftover order state terminal so it can never leak across sessions."""
        where = "trade_date < ?" if status == "PENDING" else "trade_date = ?"
        cur = conn.execute(
            f"""
            UPDATE shadow_orders
            SET status = 'EXPIRED',
                reject_reason = CASE WHEN reject_reason IS NULL OR reject_reason = '' THEN ?
                                     ELSE reject_reason || '|' || ? END,
                settled_at = ?
            WHERE track = ? AND arm_id = ? AND status = ? AND {where}
            """,
            (reason, reason, _now_iso_bjt(), track, arm_id, status, dt),
        )
        return int(cur.rowcount or 0)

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
        # Stale PENDING leftovers from earlier sessions can never match a later day.
        self._expire_orders(conn, dt, track, arm_id, status="PENDING", reason="STALE_PENDING_EXPIRED")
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
            peak = self._ratchet_trailing_peak(conn, row, q)
            dec = self._evaluate_order_row(row, dt, track, arm_role, current, q, stale_syms, peak_override=peak)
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

        # Untriggered WAIT orders expire at EOD instead of lingering as open exposure.
        self._expire_orders(conn, dt, track, arm_id, status="WAIT", reason="EOD_UNTRIGGERED")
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
        corp_actions: Sequence[Tuple[str, CorporateAction]] = (),
    ) -> Tuple[float, Optional[float], int, int]:
        track, arm_id, arm_role = str(ar["track"]), str(ar["arm_id"]), str(ar["arm_role"])
        existing = self._fetch_existing_arm_settlement(conn, dt, track, arm_id)
        if existing is not None:
            return existing

        base_eq = self._arm_baseline_equity(ar)
        pf = self._load_portfolio(conn, track, arm_id)
        # Ex-rights/ex-dividend adjustments must land before order matching so lots, cash,
        # and pending_cash_div are consistent with the ex-date reference price. The guard
        # table keeps this idempotent with the premarket_0845 application.
        pf = self._apply_corp_actions_once(conn, dt, track, arm_id, pf, corp_actions)
        updated_pf, fills, rejects, mean_sbps = self._match_arm_orders(
            conn, dt, track, arm_id, arm_role, pf, quote_bars, stale_syms
        )
        nav_rec = settle_eod_nav(updated_pf, dt, closes, stale_close_prices=stale_closes, allow_missing=True)
        clean_nav = nav_rec.market_value is not None and nav_rec.total_equity is not None
        if clean_nav:
            mv_val = float(nav_rec.market_value)
            eq = float(nav_rec.total_equity)
        else:
            # avg_cost fallback keeps the book alive, but it is NOT a valid clean return.
            fallback_mv = self._fallback_market_value(updated_pf, closes, stale_closes)
            mv_val = float(fallback_mv)
            eq = float(q2(updated_pf.cash_balance + fallback_mv))
        prev_eq = self._prev_equity(conn, track, arm_id, dt, base_eq)
        daily_ret = ((eq / prev_eq - 1.0) if prev_eq > 0.0 else 0.0) if clean_nav else 0.0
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
        """Return True only for a migrated_bot arm the legacy table still marks dormant.

        The old guard skipped every migrated_bot without a post-migration local receipt/fill,
        which no arm could ever acquire while skipped (a live Catch-22 that froze 8/10 bots).
        """
        if arm_role != "migrated_bot":
            return False
        has_mig_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='migrated_bots'"
        ).fetchone() is not None
        if not has_mig_tbl:
            return False
        row = conn.execute(
            "SELECT status FROM migrated_bots WHERE track = ? AND arm_id = ?", (track, arm_id)
        ).fetchone()
        if row is None:
            return False
        return str(row["status"] or "").strip().upper() in _MIRRORED_DORMANT_STATUSES

    def _resolve_corp_actions(
        self,
        dt: str,
        corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]],
    ) -> Sequence[Tuple[str, CorporateAction]]:
        """Return the ex-date corporate actions for dt (explicit map wins over the lake feed)."""
        if corp_actions_by_date is not None:
            return list(corp_actions_by_date.get(dt, ()))
        if self.lake_dir is None:
            return ()
        try:
            return corp_actions_for_date(self.lake_dir, dt)
        except Exception as exc:  # pragma: no cover - lake outages must never block settlement
            logger.warning("Corp action feed unavailable for %s: %s", dt, exc)
            return ()

    @staticmethod
    def _apply_corp_actions_to_portfolio(
        pf: PortfolioState, corp_actions: Sequence[Tuple[str, CorporateAction]], dt: str,
    ) -> PortfolioState:
        out = pf
        for sym, action in corp_actions or ():
            if sym in out.positions:
                out = apply_corporate_action_to_portfolio(out, sym, action, dt)
        return out

    _CORP_ACTION_GUARD_SQL = """
        CREATE TABLE IF NOT EXISTS shadow_corp_action_applies (
            trade_date TEXT NOT NULL,
            track TEXT NOT NULL,
            arm_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            applied_at TEXT NOT NULL,
            PRIMARY KEY (trade_date, track, arm_id, symbol)
        )
    """

    @classmethod
    def _applied_corp_action_symbols(
        cls, conn: sqlite3.Connection, dt: str, track: str, arm_id: str
    ) -> set:
        conn.execute(cls._CORP_ACTION_GUARD_SQL)
        rows = conn.execute(
            "SELECT symbol FROM shadow_corp_action_applies WHERE trade_date = ? AND track = ? AND arm_id = ?",
            (dt, track, arm_id),
        ).fetchall()
        return {str(r["symbol"]) for r in rows}

    def _apply_corp_actions_once(
        self, conn: sqlite3.Connection, dt: str, track: str, arm_id: str, pf: PortfolioState,
        corp_actions: Sequence[Tuple[str, CorporateAction]],
    ) -> PortfolioState:
        """Idempotent corporate-action application guarded by ``shadow_corp_action_applies``."""
        todo = [
            (sym, action) for sym, action in (corp_actions or ())
            if sym in pf.positions and sym not in self._applied_corp_action_symbols(conn, dt, track, arm_id)
        ]
        if not todo:
            return pf
        out = self._apply_corp_actions_to_portfolio(pf, todo, dt)
        now = _now_iso_bjt()
        conn.executemany(
            "INSERT OR IGNORE INTO shadow_corp_action_applies (trade_date, track, arm_id, symbol, applied_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(dt, track, arm_id, sym, now) for sym, _ in todo],
        )
        return out

    def apply_corp_actions_for_date(
        self, dt: str, corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]] = None,
    ) -> int:
        """Apply ex-date corporate actions to every arm once (premarket_0845 hook)."""
        corp_actions = self._resolve_corp_actions(dt, corp_actions_by_date)
        if not corp_actions:
            return 0
        applied = 0
        with closing(self._connect()) as conn:
            with conn:
                arm_rows = conn.execute(
                    "SELECT track, arm_id FROM shadow_arms ORDER BY track ASC, arm_id ASC"
                ).fetchall()
                for ar in arm_rows:
                    track, arm_id = str(ar["track"]), str(ar["arm_id"])
                    pf = self._load_portfolio(conn, track, arm_id)
                    new_pf = self._apply_corp_actions_once(conn, dt, track, arm_id, pf, corp_actions)
                    if new_pf is not pf:
                        self._save_portfolio(conn, track, arm_id, new_pf)
                        applied += 1
        return applied

    def _execute_arms_tx(
        self,
        conn: sqlite3.Connection,
        dt: str,
        quote_bars: Mapping[str, QuoteBar],
        closes: Mapping[str, Decimal],
        snap_path_str: str,
        stale_syms: set,
        already_settled: bool,  # CHANGED
        corp_actions: Sequence[Tuple[str, CorporateAction]] = (),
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
                conn, dt, ar, quote_bars, closes, stale_closes, snap_path_str, stale_syms, corp_actions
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
        quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
        dt: str,
        *,
        is_closing_auction: bool = False,
    ) -> Tuple[Dict[str, QuoteBar], Dict[str, Decimal], set]:
        quote_bars: Dict[str, QuoteBar] = {}
        stale_syms: set = set()
        for sym, q in quotes.items():
            canon = normalize_main_board_symbol(sym)
            if not _quote_matches_trade_date(canon, q, dt):
                logger.warning("Rejecting stale-date quote for %s on session %s", canon, dt)
                stale_syms.add(canon)
                continue
            qb = _coerce_quote_bar(canon, q, dt)
            # Official EOD close prints fill CLOSING_AUCTION orders; 14:40 snapshots never do.
            quote_bars[canon] = replace(qb, is_closing_auction=True) if is_closing_auction else qb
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
        provenance_kind: str = PROVENANCE_KIND_ORDER_1440,
    ) -> Dict[str, Union[LiveQuote, Mapping[str, Any]]]:
        live_map = _quotes_to_live_map(quotes, dt)
        evaluator = (
            _evaluate_eod_quotes_provenance
            if provenance_kind == PROVENANCE_KIND_EOD_CLOSE else _evaluate_quotes_provenance
        )
        prov = evaluator(live_map, dt, captured_at_bjt=captured_at_bjt)
        if stale_syms and prov["provenance_valid"]:
            prov = {**prov, "provenance_valid": False, "provenance_status": "STALE_QUOTE_DATE"}
        # One-way door fix: an intraday UNVERIFIED row must be upgradable to a verified EOD
        # row, while a verified row is never silently downgraded by a later weak observation.
        conn.execute(
            """
            INSERT INTO shadow_session_provenance (
                trade_date, captured_at, provenance_status, provenance_valid,
                max_quote_age_sec, checked_count, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                captured_at = excluded.captured_at,
                provenance_status = excluded.provenance_status,
                provenance_valid = MAX(shadow_session_provenance.provenance_valid, excluded.provenance_valid),
                max_quote_age_sec = excluded.max_quote_age_sec,
                checked_count = excluded.checked_count,
                details_json = excluded.details_json
            WHERE excluded.provenance_valid >= shadow_session_provenance.provenance_valid
            """,
            (
                dt, str(prov.get("captured_at") or ""), str(prov.get("provenance_status") or "UNKNOWN"),
                1 if prov.get("provenance_valid") else 0, prov.get("max_quote_age_sec"),
                int(prov.get("checked_count") or 0), json.dumps({"stale_syms": sorted(stale_syms)}, sort_keys=True),
            ),
        )
        return live_map

    def _session_snapshot_path(
        self, dt: str, snapshot_dir: Optional[Path], existing_snap: Optional[str],
        live_map: Mapping[str, Any], captured_at_bjt: Optional[str], *, is_eod_close: bool,
    ) -> Optional[str]:
        """EOD settlement never overwrites the 14:40 order-provenance snapshot file."""
        if is_eod_close:
            snap_file = (Path(snapshot_dir) / f"{dt}.json") if snapshot_dir is not None else None
            return str(snap_file) if (snap_file is not None and snap_file.exists()) else existing_snap
        if snapshot_dir is None:
            return existing_snap
        return str(archive_1440_snapshot(live_map, dt, snapshot_dir, captured_at_bjt=captured_at_bjt))

    def run_shadow_session(
        self,
        trade_date: str,
        quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
        orders_by_arm: Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]] = None,
        *,
        snapshot_dir: Optional[Path] = None,
        captured_at_bjt: Optional[str] = None,
        provenance_kind: str = PROVENANCE_KIND_ORDER_1440,
        corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]] = None,
    ) -> ShadowSessionSummary:
        """Execute one idempotent daily shadow session across all registered arms."""
        dt = normalize_date_str(trade_date)
        is_eod_close = provenance_kind == PROVENANCE_KIND_EOD_CLOSE
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                already_settled, settled_arms, existing_snap = self._check_already_settled(conn, dt)
                if already_settled:
                    summary = self._load_settled_summary_tx(conn, dt, existing_snap)
                    conn.execute("COMMIT;")
                    return summary
                quote_bars, closes, stale_syms = self._build_session_quotes(
                    quotes, dt, is_closing_auction=is_eod_close
                )
                live_map = self._record_session_provenance_tx(
                    conn, dt, quotes, stale_syms, captured_at_bjt, provenance_kind
                )
                snap_path_str = self._session_snapshot_path(
                    dt, snapshot_dir, existing_snap, live_map, captured_at_bjt, is_eod_close=is_eod_close
                )
                if orders_by_arm:
                    self._insert_pre_orders_in_tx(conn, dt, orders_by_arm, quote_bars, settled_arms)
                corp_actions = self._resolve_corp_actions(dt, corp_actions_by_date)
                nav_out, shortfall_out, total_fills, total_rejects = self._execute_arms_tx(
                    conn, dt, quote_bars, closes, snap_path_str or "", stale_syms, False, corp_actions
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

    # ---- Wave 6: autonomous per-bot RSI attribution telemetry (purely informational) ----
    RSI_SAMPLE_READY_MIN_TRADES = 5

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (str(table),)
        ).fetchone() is not None

    @staticmethod
    def _load_rsi_scoreboard_inputs(
        conn: sqlite3.Connection, track: str, arm_id: str
    ) -> Optional[Tuple[List[sqlite3.Row], List[sqlite3.Row]]]:
        if not ShadowLedger._table_exists(conn, "shadow_realized_trades"):
            return None
        if not ShadowLedger._table_exists(conn, "shadow_orders"):
            return None
        try:
            trades = conn.execute(
                "SELECT * FROM shadow_realized_trades WHERE track = ? AND arm_id = ? "
                "ORDER BY trade_date ASC, trade_id ASC",
                (track, arm_id),
            ).fetchall()
            orders = conn.execute(
                "SELECT order_id, trade_date, symbol, side, rule_id, logic_type "
                "FROM shadow_orders WHERE track = ? AND arm_id = ? ORDER BY order_id ASC",
                (track, arm_id),
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        return trades, orders

    @staticmethod
    def _index_rsi_orders(
        orders: Sequence[sqlite3.Row],
    ) -> Tuple[Dict[int, sqlite3.Row], Dict[str, List[sqlite3.Row]]]:
        order_by_id: Dict[int, sqlite3.Row] = {int(o["order_id"]): o for o in orders}
        buys_by_symbol: Dict[str, List[sqlite3.Row]] = {}
        for o in orders:
            if str(o["side"]).strip().upper() == "BUY":
                buys_by_symbol.setdefault(str(o["symbol"]), []).append(o)
        return order_by_id, buys_by_symbol

    def _rule_scoreboard_conn(
        self, conn: sqlite3.Connection, track: str, arm_id: str
    ) -> List[Dict[str, Any]]:
        """Aggregate closed-trade edge per `rule_id`, joining realized trades with orders."""
        inputs = self._load_rsi_scoreboard_inputs(conn, track, arm_id)
        if inputs is None:
            return []
        trades, orders = inputs
        order_by_id, buys_by_symbol = self._index_rsi_orders(orders)
        regime_map = _load_regime_map_conn(conn)
        buckets: Dict[str, Dict[str, Any]] = {}
        regime_buckets: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for rt in trades:
            rule_id, logic, pnl = _rsi_trade_attribution(rt, order_by_id, buys_by_symbol)
            _rsi_accumulate_bucket(buckets, rule_id, logic, pnl)
            regime = _regime_label_for(regime_map, str(rt["trade_date"]))
            _accumulate_regime_buckets(regime_buckets, rule_id, regime, pnl)
        rules = _rsi_format_buckets(buckets, self.RSI_SAMPLE_READY_MIN_TRADES)
        for row in rules:
            row["regime_breakdown"] = _format_regime_breakdown(regime_buckets.get(row["rule_id"], {}))
        return rules

    def _realized_trades_conn(
        self, conn: sqlite3.Connection, track: str, arm_id: str
    ) -> List[sqlite3.Row]:
        if not self._table_exists(conn, "shadow_realized_trades"):
            return []
        try:
            return conn.execute(
                "SELECT * FROM shadow_realized_trades WHERE track = ? AND arm_id = ? "
                "ORDER BY trade_date ASC, trade_id ASC", (track, arm_id),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

    @staticmethod
    def _trade_spans(
        buys_by_sym: Mapping[str, Sequence[Tuple[int, str]]], trades: Sequence[sqlite3.Row],
    ) -> List[Tuple[sqlite3.Row, str, str]]:
        spans: List[Tuple[sqlite3.Row, str, str]] = []
        for rt in trades:
            exit_dt = str(rt["trade_date"])[:10]
            entry_dt = _entry_date_before(buys_by_sym.get(str(rt["symbol"]), ()), int(rt["sell_order_id"] or 0)) or exit_dt
            spans.append((rt, entry_dt, exit_dt))
        return spans

    def _exit_acc_conn(
        self, conn: sqlite3.Connection, track: str, arm_id: str, trades: Sequence[sqlite3.Row]
    ) -> Optional[Dict[str, List[float]]]:
        spans = self._trade_spans(_entry_order_dates(conn, track, arm_id), trades)
        symbols = sorted({str(t["symbol"]) for t in trades})
        earliest = min(min(entry_dt, exit_dt) for _, entry_dt, exit_dt in spans)
        last_exit = max(exit_dt for _, _, exit_dt in spans)
        start_dt = (date.fromisoformat(earliest) - timedelta(days=20)).isoformat()
        end_dt = (date.fromisoformat(last_exit) + timedelta(days=20)).isoformat()
        ohlc = _lake_ohlc_map(self.lake_dir, symbols, start_dt, end_dt)
        if not ohlc:
            return None
        acc: Dict[str, List[float]] = {"capture": [], "mfe": [], "mae": [], "drift": []}
        for rt, entry_dt, exit_dt in spans:
            sym = str(rt["symbol"])
            series = ohlc.get(sym) or ohlc.get(sym.lower())
            if series:
                _accumulate_exit_metrics(acc, rt, series, entry_dt, exit_dt)
        return acc

    def _exit_efficiency_conn(
        self, conn: sqlite3.Connection, track: str, arm_id: str
    ) -> Dict[str, Any]:
        """Wave 7B exit capture efficiency: MFE capture ratio, MAE and post-exit T+5 drift."""
        base: Dict[str, Any] = {
            "avg_mfe_capture_ratio": None, "avg_mfe_pct": None, "avg_mae_pct": None,
            "avg_post_exit_5d_return": None, "sample_size": 0, "premature_exit_flag": False,
            "gating": False, "note": "Read-only exit capture telemetry; never blocks orders.",
        }
        trades = self._realized_trades_conn(conn, track, arm_id) if self.lake_dir is not None else []
        if not trades:
            return base
        acc = self._exit_acc_conn(conn, track, arm_id, trades)
        if acc is None:
            return {**base, "note": "Lake OHLC unavailable; exit capture telemetry skipped."}
        capture = _mean_or_none(acc["capture"])
        drift = _mean_or_none(acc["drift"], 6)
        return {
            **base,
            "avg_mfe_capture_ratio": capture,
            "avg_mfe_pct": _mean_or_none(acc["mfe"]),
            "avg_mae_pct": _mean_or_none(acc["mae"]),
            "avg_post_exit_5d_return": drift,
            "sample_size": len(acc["mfe"]),
            "premature_exit_flag": bool(capture is not None and drift is not None and drift > 0.0 and capture < 0.5),
        }

    @staticmethod
    def _query_rsi_playbook_rows(
        conn: sqlite3.Connection, track: str, arm_id: str
    ) -> Optional[Tuple[List[sqlite3.Row], List[sqlite3.Row], List[sqlite3.Row], List[sqlite3.Row]]]:
        try:
            versions = conn.execute(
                "SELECT version, created_at FROM migrated_playbooks WHERE track = ? AND arm_id = ? "
                "ORDER BY version ASC", (track, arm_id),
            ).fetchall()
            nav_rows = conn.execute(
                "SELECT trade_date, daily_return FROM shadow_daily_nav "
                "WHERE track = ? AND arm_id = ? AND settle_quality = 'CLEAN' ORDER BY trade_date ASC",
                (track, arm_id),
            ).fetchall()
            passive_rows = conn.execute(
                "SELECT trade_date, daily_return FROM shadow_daily_nav "
                "WHERE track = ? AND arm_id = 'passive_null' AND settle_quality = 'CLEAN' ORDER BY trade_date ASC",
                (track,),
            ).fetchall()
            trade_rows = conn.execute(
                "SELECT trade_date FROM shadow_realized_trades WHERE track = ? AND arm_id = ? "
                "ORDER BY trade_date ASC", (track, arm_id),
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        return versions, nav_rows, passive_rows, trade_rows

    def _playbook_evolution_conn(
        self, conn: sqlite3.Connection, track: str, arm_id: str
    ) -> List[Dict[str, Any]]:
        """Attribute CLEAN daily NAV windows to each playbook version vs passive_null."""
        if not self._table_exists(conn, "migrated_playbooks") or not self._table_exists(conn, "shadow_daily_nav"):
            return []
        rows = self._query_rsi_playbook_rows(conn, track, arm_id)
        if rows is None:
            return []
        versions, nav_rows, passive_rows, trade_rows = rows
        if not versions:
            return []
        passive_by_date, nav_pairs, trade_dates = _rsi_playbook_series(nav_rows, passive_rows, trade_rows)
        bounds = [_rsi_created_day(r["created_at"]) for r in versions]
        entries: List[Dict[str, Any]] = []
        for i, r in enumerate(versions):
            start = bounds[i]
            end = bounds[i + 1] if i + 1 < len(bounds) else ""
            active, cum_ret, excess, trades_count = _rsi_playbook_window_stats(
                start, end, nav_pairs, passive_by_date, trade_dates
            )
            entries.append({
                "version": int(r["version"]),
                "created_at": str(r["created_at"] or ""),
                "active_days": active,
                "cum_return_during_version": round(cum_ret, 6),
                "excess_vs_passive_null": round(excess, 6),
                "trades_count": int(trades_count),
            })
        return entries[-10:]

    def get_bot_rsi_scoreboard(self, track: str, arm_id: str) -> Dict[str, Any]:
        """Return informational per-bot RSI telemetry: rule stats, playbook evolution, lessons."""
        tr = str(track or "A").strip().upper()
        aid = str(arm_id)
        with closing(self._connect()) as conn:
            rules = self._rule_scoreboard_conn(conn, tr, aid)
            evolution = self._playbook_evolution_conn(conn, tr, aid)
            exit_efficiency = self._exit_efficiency_conn(conn, tr, aid)
        lessons = self.list_anti_playbook_entries(track=tr, limit=20)
        return {
            "track": tr,
            "arm_id": aid,
            "rules": rules,
            "rule_scoreboard": rules,
            "playbook_evolution": evolution,
            "exit_efficiency": exit_efficiency,
            "anti_playbook_lessons": lessons,
            "sample_ready_min_trades": self.RSI_SAMPLE_READY_MIN_TRADES,
            "gating": False,
            "autonomy_note": "Informational telemetry only; never blocks, caps, or constrains trading.",
        }

    def get_arena_rsi_scoreboard(self, *, limit: int = 20) -> Dict[str, Any]:
        """Return per-arm RSI telemetry plus an arena-wide rule leaderboard for S1."""
        with closing(self._connect()) as conn:
            arms = conn.execute(
                "SELECT track, arm_id FROM shadow_arms ORDER BY track ASC, arm_id ASC"
            ).fetchall()
            arm_entries: List[Dict[str, Any]] = []
            leaderboard: List[Dict[str, Any]] = []
            for a in arms:
                tr, aid = str(a["track"]), str(a["arm_id"])
                rules = self._rule_scoreboard_conn(conn, tr, aid)
                evolution = self._playbook_evolution_conn(conn, tr, aid)
                arm_entries.append({
                    "track": tr, "arm_id": aid, "rules": rules, "playbook_evolution": evolution,
                })
                for r in rules:
                    leaderboard.append({"track": tr, "arm_id": aid, **r})
        lessons = self.list_anti_playbook_entries(limit=max(1, int(limit)))
        leaderboard.sort(
            key=lambda r: (
                -bool(r.get("sample_ready")),
                -float(r.get("total_net_pnl") or 0.0),
                -int(r.get("closed_trades") or 0),
                str(r.get("rule_id") or ""),
            )
        )
        return {
            "arms": arm_entries,
            "arena_rule_leaderboard": leaderboard,
            "anti_playbook_lessons": lessons,
            "sample_ready_min_trades": self.RSI_SAMPLE_READY_MIN_TRADES,
            "gating": False,
            "autonomy_note": "Informational telemetry only; never blocks, caps, or constrains trading.",
        }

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
        # Track B 1-day hold ban removed (Wave 4): the exit is validated by the price cap,
        # fee parity and slippage envelope below instead of a blanket T-1 restriction.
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
    def _compute_incumbent_lcb(inc_rows: Sequence[sqlite3.Row], seed: int, alpha: float = 0.05) -> Optional[float]:
        if not inc_rows:
            return None
        uplift = _daily_log_growth_uplift(
            np.asarray([float(r["r_chall"]) for r in inc_rows], dtype=np.float64),
            np.asarray([float(r["r_inc"]) for r in inc_rows], dtype=np.float64),
        )
        lcb_vec, _, _ = _simultaneous_block_bootstrap_lcb(uplift[:, None], alpha=float(alpha), seed=seed)
        return float(lcb_vec[0])

    @staticmethod
    def _gate_parity_ok(
        ctx: Mapping[str, Any], rt_count: int, distinct_entries: int, rt_violations: Sequence[str],
        paired_lcb: Optional[float], *, require_positive_lcb: bool,
    ) -> bool:
        """Parity + paired-LCB conjunction (all locks must hold for a promotion)."""
        parity_ok = (
            ctx["sessions_completed"] >= ctx["effective_min"]
            and rt_count >= ctx["effective_rt"]
            and (ctx["tr"] != "A" or distinct_entries >= ctx["effective_rt"])
            and not rt_violations
        )
        lcb_ok = (paired_lcb is not None and paired_lcb > 0.0) if require_positive_lcb else True
        return bool(parity_ok and lcb_ok)

    @classmethod
    def _gate_violation_list(
        cls, ctx: Mapping[str, Any], rt_count: int, distinct_entries: int, rt_violations: Sequence[str],
        inc_rows: Sequence[sqlite3.Row], paired_lcb: Optional[float], *, require_positive: bool,
    ) -> List[str]:
        violations = cls._collect_gate_violations(
            ctx["tr"], ctx["sessions_completed"], ctx["effective_min"], rt_count, ctx["effective_rt"],
            distinct_entries, ctx["prov_failures"], rt_violations,
        )
        violations.extend(cls._paired_incumbent_violations(
            inc_rows, paired_lcb, require_positive=require_positive,
        ))
        return violations

    @staticmethod
    def _paired_incumbent_violations(
        inc_rows: Sequence[sqlite3.Row], paired_lcb: Optional[float], *, require_positive: bool,
    ) -> List[str]:
        """Mandatory positive paired LCB vs the incumbent (fail-closed on missing/thin pairs)."""
        out: List[str] = []
        if len(inc_rows) < MIN_PAIRED_SESSIONS_FOR_PROMOTION:
            out.append(
                f"INSUFFICIENT_PAIRED_INCUMBENT_SESSIONS:{len(inc_rows)}<{MIN_PAIRED_SESSIONS_FOR_PROMOTION}"
            )
        if require_positive and (paired_lcb is None or float(paired_lcb) <= 0.0):
            shown = "MISSING" if paired_lcb is None else f"{float(paired_lcb):.6f}"
            out.append(f"NONPOSITIVE_PAIRED_INCUMBENT_LCB:{shown}")
        return out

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
        alpha: float = 0.05,
        require_positive_incumbent_lcb: bool = True,
    ) -> ShadowGateResult:
        """Evaluate challenger parity + paired-incumbent LCB locks (Wave 5: >=15 paired sessions)."""
        tr = str(track or "A").strip().upper()
        effective_min = max(default_min_sessions_for_track(tr), int(min_sessions)) if min_sessions is not None else default_min_sessions_for_track(tr)
        effective_rt = max(default_min_round_trips_for_track(tr), int(min_round_trips)) if min_round_trips is not None else default_min_round_trips_for_track(tr)
        rows, inc_rows, mean_sbps, prov_failures = self._query_gate_inputs(tr, challenger_id, incumbent_id)
        paired_lcb = self._compute_incumbent_lcb(inc_rows, seed, alpha=alpha)
        ctx = {
            "tr": tr, "effective_min": effective_min, "effective_rt": effective_rt,
            "sessions_completed": len(rows), "prov_failures": prov_failures,
        }
        with closing(self._connect()) as conn:
            rt_count, distinct_entries, rt_violations = self._verify_round_trips(conn, tr, challenger_id, slippage_envelope_bps=slippage_envelope_bps)
        sessions_completed = len(rows)
        violations = self._gate_violation_list(
            ctx, rt_count, distinct_entries, rt_violations, inc_rows, paired_lcb,
            require_positive=require_positive_incumbent_lcb,
        )
        r_chall, r_null, r_cash = self._extract_gate_arrays(rows)
        verdict = evaluate_candidate(
            {"shadow": r_chall}, {"shadow": r_null}, cash_returns={"shadow": r_cash},
            candidate_id=challenger_id, strategy_family=f"shadow_track_{tr}", feature_mode="live_shadow",
            n_trials=n_trials, trial_sr_variance=trial_sr_variance, dsr_threshold=dsr_threshold,
            pbo_threshold=pbo_threshold, alpha=alpha, seed=seed, constraint_violations=violations,
        )
        gate_ok = self._gate_parity_ok(
            ctx, rt_count, distinct_entries, rt_violations, paired_lcb,
            require_positive_lcb=require_positive_incumbent_lcb,
        )
        return ShadowGateResult(
            challenger_id=challenger_id, track=tr, sessions_completed=sessions_completed, min_sessions=effective_min,
            gate_passed=bool(verdict.promoted and gate_ok), verdict=verdict,
            vs_incumbent_lcb=paired_lcb, mean_shortfall_bps=mean_sbps,
            reject_reasons=list(verdict.reject_reasons), round_trips_completed=rt_count,
            min_round_trips=effective_rt, distinct_entry_sessions=distinct_entries, provenance_failures=prov_failures,
        )

    def _query_guardrail_rows(self, tr: str, arm_id: str) -> Tuple[List[sqlite3.Row], List[sqlite3.Row]]:
        with closing(self._connect()) as conn:
            nav_rows = conn.execute(
                """
                SELECT i.trade_date, i.daily_return AS r_inc, p.daily_return AS r_null, z.daily_return AS r_cash,
                       i.cash_balance, i.settle_quality,
                       COALESCE(sp.provenance_valid, 0) AS prov_valid  -- fail-closed when provenance is missing
                FROM shadow_daily_nav i
                JOIN shadow_daily_nav p ON i.trade_date = p.trade_date AND i.track = p.track AND p.arm_id = 'passive_null'
                JOIN shadow_daily_nav z ON i.trade_date = z.trade_date AND i.track = z.track AND z.arm_id = 'cash'
                LEFT JOIN shadow_session_provenance sp ON sp.trade_date = i.trade_date
                WHERE i.track = ? AND i.arm_id = ?
                  AND i.settle_quality = 'CLEAN' AND p.settle_quality = 'CLEAN' AND z.settle_quality = 'CLEAN'
                ORDER BY i.trade_date ASC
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
        if report.demote:
            # Wave 5: a demoted incumbent automatically feeds the anti-playbook lesson log.
            try:
                self.record_anti_playbook_entry(
                    latest_dt, track=tr, arm_id=arm_id, candidate_id=candidate_id,
                    source="e_process_guardrail", stage="DEMOTED_SELL_ONLY", reason=reason_txt,
                    lesson=f"Track {tr} incumbent demoted to sell-only after e-process breach ({reason_txt}); "
                           f"do not re-promote without a fresh lockbox cohort.",
                    details={"e_values": e_vals, "threshold": report.threshold},
                )
            except Exception:  # pragma: no cover - anti-playbook must never block settlement
                logger.warning("anti-playbook record failed for %s:%s", tr, arm_id)

    @staticmethod
    def _guardrail_state_and_risk(latest: sqlite3.Row, demote: bool) -> Tuple[str, bool]:
        risk_block = bool(
            float(latest["cash_balance"]) < 0.0
            or str(latest["settle_quality"]) != "CLEAN"
            or int(latest["prov_valid"] or 0) == 0
        )
        next_state = "DEMOTED_SELL_ONLY" if demote else ("RISK_BLOCKED" if risk_block else "ACTIVE")
        return next_state, risk_block

    _GUARDRAIL_BENCHMARKS: Tuple[str, ...] = ("passive_null", "cash")

    @staticmethod
    def _empty_guardrail_result(
        tr: str, arm_id: str, d: int, alpha: float,
        *, state: str = "UNMONITORED", risk_block: bool = True, reason: str = "",
    ) -> Dict[str, Any]:
        return {
            "track": tr, "arm_id": arm_id, "demote": False, "risk_block": bool(risk_block),
            "state": state, "triggered_streams": [], "e_values": {},
            "threshold": e_process_threshold(len(ShadowLedger._GUARDRAIL_BENCHMARKS) + 1, d, alpha),
            "reason": reason,
        }

    def _state_incumbent_arm(self, tr: str, ledger_db: Optional[Path], by_id: Mapping[str, Any]) -> Optional[str]:
        if ledger_db is None:
            return None
        try:
            st = TrialLedger(Path(ledger_db)).get_incumbent_state(tr)
        except Exception as exc:  # pragma: no cover - ledger outages must not hide the arena
            logger.debug("Incumbent state lookup failed for %s: %s", tr, exc)
            return None
        aid = str((st or {}).get("arm_id") or "").strip()
        if aid and (not by_id or aid in by_id):
            return aid
        return None

    def _arena_incumbent_arm(self, tr: str, by_id: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
        """Resolve the incumbent from shadow_arms roles, then strategy_arm_bindings."""
        if "incumbent" in by_id:
            return "incumbent", "SHADOW_ARMS_CORE"
        role_inc = sorted(aid for aid, a in by_id.items() if str(a.get("arm_role")) == "incumbent")
        if role_inc:
            return role_inc[0], "SHADOW_ARMS_ROLE"
        bound = self._bound_arm_for_track(tr, by_id)
        return (bound, "STRATEGY_ARM_BINDINGS") if bound else None

    def _resolve_incumbent_arm(
        self, tr: str, ledger_db: Optional[Path], requested_arm: str
    ) -> Tuple[Optional[str], str]:
        """Resolve the active incumbent arm for a track instead of assuming 'incumbent'."""
        by_id = {str(a["arm_id"]): a for a in self.list_arms() if str(a["track"]) == tr}
        if requested_arm != "incumbent" and requested_arm in by_id:
            return requested_arm, "REQUESTED_ARM"
        state_arm = self._state_incumbent_arm(tr, ledger_db, by_id)
        if state_arm:
            return state_arm, "TRACK_INCUMBENT_STATES"
        found = self._arena_incumbent_arm(tr, by_id)
        return found if found is not None else (None, "MISSING_INCUMBENT_ARM")

    def _bound_arm_for_track(self, tr: str, by_id: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
        with closing(self._connect()) as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='strategy_arm_bindings'"
            ).fetchone() is not None
            if not has_tbl:
                return None
            rows = conn.execute(
                "SELECT arm_id FROM strategy_arm_bindings WHERE track = ? ORDER BY bound_at DESC, arm_id ASC",
                (tr,),
            ).fetchall()
        for r in rows:
            aid = str(r["arm_id"])
            if aid in by_id:
                return aid
        return None

    def _missing_guardrail_arms(self, tr: str, incumbent_arm: Optional[str]) -> List[str]:
        have = {str(a["arm_id"]) for a in self.list_arms() if str(a["track"]) == tr}
        missing = [] if incumbent_arm else ["incumbent"]
        missing.extend(b for b in self._GUARDRAIL_BENCHMARKS if b not in have)
        return missing

    def _record_unmonitored_guardrail(
        self, tr: str, arm_id: str, reason: str, d: int, alpha: float,
    ) -> Dict[str, Any]:
        threshold = e_process_threshold(len(self._GUARDRAIL_BENCHMARKS) + 1, d, alpha)
        today = _now_iso_bjt()[:10]
        with closing(self._connect(immediate=True)) as conn, conn:
            last = conn.execute(
                "SELECT state, reason, recorded_at FROM shadow_guardrail_events WHERE track = ? "
                "ORDER BY event_id DESC LIMIT 1",
                (tr,),
            ).fetchone()
            already = (
                last is not None and str(last["state"]) == "UNMONITORED"
                and str(last["reason"]) == reason and str(last["recorded_at"])[:10] == today
            )
            if not already:
                conn.execute(
                    """
                    INSERT INTO shadow_guardrail_events (
                        trade_date, track, arm_id, state, demote, risk_block,
                        triggered_streams, e_values_json, threshold, reason, recorded_at
                    ) VALUES (?, ?, ?, 'UNMONITORED', 0, 1, '[]', '{}', ?, ?, ?)
                    """,
                    (today, tr, arm_id, float(threshold), reason, _now_iso_bjt()),
                )
        return self._empty_guardrail_result(
            tr, arm_id, d, alpha, state="UNMONITORED", risk_block=True, reason=reason
        )

    def _resolve_guardrail_target(
        self, tr: str, ledger_db: Optional[Path], arm_id: str,
    ) -> Tuple[str, str, List[str]]:
        """Return (arm_id, resolution source, missing arms); non-empty missing means fail closed."""
        resolved, source = self._resolve_incumbent_arm(tr, ledger_db, arm_id)
        missing = self._missing_guardrail_arms(tr, resolved)
        if resolved is None or missing:
            return (resolved or arm_id), source, (missing or ["incumbent"])
        return resolved, source, []

    @staticmethod
    def _guardrail_stream_arrays(
        nav_rows: Sequence[sqlite3.Row], fill_rows: Sequence[sqlite3.Row], envelope_cost_bps: float,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        return (
            [float(r["r_inc"]) for r in nav_rows],
            [float(r["r_null"]) for r in nav_rows],
            [float(r["r_cash"]) for r in nav_rows],
            [(float(f["daily_sbps"]) - float(envelope_cost_bps)) / 10000.0 for f in fill_rows],
        )

    @staticmethod
    def _guardrail_e_values(report: Any) -> Dict[str, Any]:
        return {
            name: {"e_value": sr.e_value, "max_e_value": sr.max_e_value, "triggered": sr.triggered}
            for name, sr in report.streams.items()
        }

    def _guardrail_payload(
        self, tr: str, arm_id: str, source: str, latest_dt: str, report: Any, next_state: str,
        risk_block: bool, e_vals: Mapping[str, Any],
    ) -> Dict[str, Any]:
        return {
            "track": tr, "arm_id": arm_id, "arm_source": source, "trade_date": latest_dt,
            "demote": report.demote, "risk_block": risk_block,
            "state": next_state, "triggered_streams": list(report.triggered_streams),
            "e_values": dict(e_vals), "threshold": report.threshold,
        }

    # ---- Wave 5: anti-playbook (negative lessons) -----------------------------------
    _ANTI_PLAYBOOK_DEFAULTS = {
        "trade_date": "date('now')",
    }

    def record_anti_playbook_entry(
        self,
        trade_date: str,
        *,
        track: str = "",
        arm_id: str = "",
        candidate_id: str = "",
        source: str = "",
        stage: str = "",
        reason: str = "",
        lesson: str = "",
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        """Append a negative lesson (L2/L3 failure or e-process demotion). Never updated."""
        with closing(self._connect(immediate=True)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anti_playbook_entries (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL, track TEXT NOT NULL DEFAULT '',
                    arm_id TEXT NOT NULL DEFAULT '', candidate_id TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '', lesson TEXT NOT NULL DEFAULT '',
                    details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
                )
                """
            )
            cur = conn.execute(
                """
                INSERT INTO anti_playbook_entries (
                    trade_date, track, arm_id, candidate_id, source, stage, reason, lesson,
                    details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trade_date)[:10], str(track or "").upper(), str(arm_id), str(candidate_id),
                    str(source), str(stage), str(reason), str(lesson),
                    json.dumps(dict(details or {}), sort_keys=True, ensure_ascii=False), _now_iso_bjt(),
                ),
            )
            return int(cur.lastrowid)

    def list_anti_playbook_entries(
        self, *, track: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='anti_playbook_entries'"
            ).fetchone()
            if tbl is None:
                return []
            if track:
                rows = conn.execute(
                    "SELECT * FROM anti_playbook_entries WHERE track = ? ORDER BY entry_id DESC LIMIT ?",
                    (str(track).strip().upper(), max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM anti_playbook_entries ORDER BY entry_id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["details"] = json.loads(str(item.pop("details_json") or "{}"))
            except Exception:
                item["details"] = {}
            out.append(item)
        return out

    # ---- Wave 5: prospective paired veto vs no-veto shadow arms ---------------------
    @staticmethod
    def _validate_paired_veto_request(
        track: str, veto_arm_id: str, no_veto_arm_id: str, starting_lots: Sequence[Tuple[str, Lot]],
    ) -> str:
        tr = str(track or "A").strip().upper()
        if tr not in ("A", "B"):
            raise ValueError(f"Unsupported track: {track!r}")
        if veto_arm_id == no_veto_arm_id:
            raise ValueError("veto and no-veto arms must have distinct arm ids")
        for sym, lot in starting_lots:
            if int(lot.qty) <= 0 or int(lot.qty) % 100 != 0:
                raise ValueError(f"Paired veto arms require integer 100-share lots: {sym} qty={lot.qty}")
        return tr

    def register_paired_veto_arms(
        self,
        *,
        track: str = "A",
        veto_arm_id: str = "veto",
        no_veto_arm_id: str = "no_veto",
        initial_cash: Optional[Decimal] = None,
        starting_lots: Sequence[Tuple[str, Lot]] = (),
        started_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create an identical twin arm pair (veto vs no-veto) for a prospective A/B test.

        Both arms get the same initial cash, the same integer 100-share lots and the same
        start date, so any later NAV difference is attributable to the veto rule alone.
        """
        tr = self._validate_paired_veto_request(track, veto_arm_id, no_veto_arm_id, starting_lots)
        cash = to_decimal(initial_cash) if initial_cash is not None else (
            TRACK_B_DEFAULT_CAPITAL if tr == "B" else DEFAULT_TRACK_A_CAPITAL
        )
        with closing(self._connect(immediate=True)) as conn, conn:
            created = self._ensure_paired_veto_arms_tx(
                conn, tr, cash, starting_lots, veto_arm_id, no_veto_arm_id, started_date,
            )
        return {
            "ok": True, "track": tr, "veto_arm_id": veto_arm_id, "no_veto_arm_id": no_veto_arm_id,
            "initial_cash": str(q2(cash)), "started_date": started_date, "created": created,
        }

    def _ensure_paired_veto_arms_tx(
        self, conn: sqlite3.Connection, tr: str, cash: Decimal, starting_lots: Sequence[Tuple[str, Lot]],
        veto_arm_id: str, no_veto_arm_id: str, started_date: Optional[str],
    ) -> int:
        existing = {
            str(r["arm_id"])
            for r in conn.execute("SELECT arm_id FROM shadow_arms WHERE track = ?", (tr,)).fetchall()
        }
        pairs = [(veto_arm_id, "paired_veto"), (no_veto_arm_id, "paired_no_veto")]
        for arm_id, role in pairs:
            if arm_id in existing:
                conn.execute(
                    "UPDATE shadow_arms SET arm_role = ? WHERE track = ? AND arm_id = ?", (role, tr, arm_id),
                )
        to_seed = [(arm_id, role) for arm_id, role in pairs if arm_id not in existing]
        if to_seed:
            self._seed_track_arms(conn, tr, cash, starting_lots, to_seed, started_date)
        return len(to_seed)

    @staticmethod
    def _paired_veto_bootstrap(
        rows: Sequence[sqlite3.Row], sessions: int, min_sessions: int, alpha: float, seed: int,
    ) -> Tuple[Optional[float], Optional[float], List[str]]:
        reasons: List[str] = []
        if sessions < int(min_sessions):
            reasons.append(f"INSUFFICIENT_PAIRED_SESSIONS:{sessions}<{int(min_sessions)}")
        lcb: Optional[float] = None
        mean_uplift: Optional[float] = None
        if rows:
            uplift = _daily_log_growth_uplift(
                np.asarray([float(r["r_veto"]) for r in rows], dtype=np.float64),
                np.asarray([float(r["r_no_veto"]) for r in rows], dtype=np.float64),
            )
            lcb_vec, mean_vec, _ = _simultaneous_block_bootstrap_lcb(uplift[:, None], alpha=float(alpha), seed=seed)
            lcb, mean_uplift = float(lcb_vec[0]), float(mean_vec[0])
        if lcb is None or lcb <= 0.0:
            reasons.append(f"NONPOSITIVE_PAIRED_VETO_LCB:{'MISSING' if lcb is None else f'{lcb:.6f}'}")
        return lcb, mean_uplift, reasons

    def evaluate_paired_veto_uplift(
        self,
        *,
        track: str = "A",
        veto_arm_id: str = "veto",
        no_veto_arm_id: str = "no_veto",
        min_sessions: int = MIN_PAIRED_SESSIONS_FOR_PROMOTION,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Paired block-bootstrap LCB of (veto - no_veto) daily log growth on shared sessions."""
        tr = str(track or "A").strip().upper()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT v.trade_date, v.daily_return AS r_veto, n.daily_return AS r_no_veto
                FROM shadow_daily_nav v
                JOIN shadow_daily_nav n
                  ON n.trade_date = v.trade_date AND n.track = v.track AND n.arm_id = ?
                WHERE v.track = ? AND v.arm_id = ?
                  AND v.settle_quality = 'CLEAN' AND n.settle_quality = 'CLEAN'
                ORDER BY v.trade_date ASC
                """,
                (no_veto_arm_id, tr, veto_arm_id),
            ).fetchall()
            round_trips = {
                arm: self._verify_round_trips(conn, tr, arm)[:2] for arm in (veto_arm_id, no_veto_arm_id)
            }
        sessions = len(rows)
        lcb, mean_uplift, reasons = self._paired_veto_bootstrap(rows, sessions, min_sessions, alpha, seed)
        return {
            "ok": True, "track": tr, "veto_arm_id": veto_arm_id, "no_veto_arm_id": no_veto_arm_id,
            "sessions": sessions, "min_sessions": int(min_sessions),
            "mean_log_growth_uplift": mean_uplift, "paired_lcb": lcb, "alpha": float(alpha),
            "round_trips": {arm: int(v[0]) for arm, v in round_trips.items()},
            "uplift_confirmed": bool(lcb is not None and lcb > 0.0 and not reasons),
            "reasons": reasons,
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
        arm_id, source, missing = self._resolve_guardrail_target(tr, ledger_db, arm_id)
        if missing:
            return self._record_unmonitored_guardrail(
                tr, arm_id, f"MISSING_INCUMBENT_OR_BENCHMARK_ARM:{','.join(missing)}", d, alpha
            )
        nav_rows, fill_rows = self._query_guardrail_rows(tr, arm_id)
        if not nav_rows:
            return self._record_unmonitored_guardrail(tr, arm_id, "NO_PAIRED_GUARDRAIL_NAV_ROWS", d, alpha)
        r_inc, r_null, r_cash, excess_cost = self._guardrail_stream_arrays(nav_rows, fill_rows, envelope_cost_bps)
        report = compute_incumbent_e_process(r_inc, r_null, r_cash, excess_cost, d=d, k=k, alpha=alpha)
        next_state, risk_block = self._guardrail_state_and_risk(nav_rows[-1], report.demote)
        e_vals = self._guardrail_e_values(report)
        latest_dt = str(nav_rows[-1]["trade_date"])
        if report.demote or risk_block:
            self._persist_guardrail_breach(latest_dt, tr, arm_id, candidate_id, next_state, report, risk_block, e_vals, ledger_db)
        return self._guardrail_payload(tr, arm_id, source, latest_dt, report, next_state, risk_block, e_vals)
