"""L1 Deterministic Closed-Schema Event Feature Factory with strict PIT guards."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from enum import Enum
import math
import re
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from tapelock.rules import (
    is_main_board_stock,
    next_cn_trading_day,
    normalize_date_str,
    normalize_main_board_symbol,
)

BJT = timezone(timedelta(hours=8))
SUBDAY_CUTOFF_HHMMSS = "14:40:00"
SUBDAY_CUTOFF_TIME = dt_time(14, 40, 0, 0)
MIDNIGHT_TIME = dt_time(0, 0, 0, 0)


class EventType(str, Enum):
    """Closed v1 event taxonomy for CNINFO announcements and corporate actions."""

    EARNINGS_REVISION = "EARNINGS_REVISION"
    BUYBACK = "BUYBACK"
    EQUITY_INCENTIVE = "EQUITY_INCENTIVE"
    STAKE_CHANGE = "STAKE_CHANGE"
    DIVIDEND_CALENDAR = "DIVIDEND_CALENDAR"
    MAJOR_CONTRACT = "MAJOR_CONTRACT"
    RISK_WARNING = "RISK_WARNING"
    UNLOCK_CALENDAR = "UNLOCK_CALENDAR"


EVENT_TYPES_ORDER: Tuple[EventType, ...] = tuple(EventType)


@dataclass(frozen=True)
class EventFeature:
    """Typed deterministic event feature record with strict PIT effective date."""

    code: str
    event_type: EventType
    direction: float
    magnitude: float
    effective_trade_date: str
    first_seen_ts: Optional[str]
    source_id: str
    ann_date: str = ""
    ann_ts: Optional[str] = None
    ts_precision: str = "DATE_ONLY"
    title: str = ""
    source_kind: str = "CNINFO"

    def __post_init__(self) -> None:
        if not (-1.0 <= float(self.direction) <= 1.0):
            raise ValueError(f"direction must be in [-1, 1], got {self.direction}")
        if float(self.magnitude) < 0.0 or not math.isfinite(float(self.magnitude)):
            raise ValueError(f"magnitude must be finite and >= 0, got {self.magnitude}")


_PCT_RANGE_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s*%?\s*(?:[-~至到]\s*([+-]?\d+(?:\.\d+)?)\s*%)"
)
_PCT_SINGLE_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(亿元|万元|亿|万)")
_PER_10_DIV_RE = re.compile(r"每\s*10\s*股派(?:发现金红利|现金|红利)?\s*(\d+(?:\.\d+)?)\s*元")
_PER_10_SHARE_RE = re.compile(r"每\s*10\s*股(?:转增|送红股|送转|送)\s*(\d+(?:\.\d+)?)\s*股")

_RISK_LIFT_RE = re.compile(r"(?:撤销|解除).*(?:风险警示|退市风险|其他风险警示|\*?ST)|摘帽")
_RISK_WARN_RE = re.compile(
    r"(?:风险提示|退市风险|其他风险警示|实施\s*\*?ST|被\s*\*?ST|立案调查|行政处罚|"
    r"证监会立案|违规担保|资金占用|交易异常波动|停牌核查|重大诉讼|警示函|强制退市)"
)
_UNLOCK_RE = re.compile(
    r"(?:限售股.*上市流通|限售股解禁|首发原股东限售股份|非公开发行限售股.*上市|股份解禁|解禁上市)"
)
_INCENTIVE_RE = re.compile(r"(?:股权激励|限制性股票|股票期权|员工持股计划)")
_INCENTIVE_NEG_RE = re.compile(r"(?:终止实施|终止股权激励|作废|注销部分|回购注销.*限制性股票)")
_BUYBACK_RE = re.compile(r"(?:回购股份|股份回购|回购公司股份|实施回购|回购进展|拟回购|集中竞价.*回购)")
_STAKE_POS_RE = re.compile(r"(?:增持|举牌|要约收购)")
_STAKE_NEG_RE = re.compile(r"(?:减持|清仓减持)")
_STAKE_NEUT_RE = re.compile(r"(?:权益变动)")
_EARNINGS_RE = re.compile(
    r"(?:业绩预告|业绩快报|业绩修正|业绩变动|扭亏|预增|预减|预盈|预亏|略增|略减|续盈|续亏|首亏|减亏|净利润)"
)
_EARNINGS_POS_RE = re.compile(r"(?:预增|略增|扭亏|续盈|减亏|预盈|上修|同比增长|大幅上升|增长)")
_EARNINGS_NEG_RE = re.compile(r"(?:预减|略减|预亏|首亏|续亏|下修|同比下降|大幅下降|亏损|下滑|下降)")
_DIVIDEND_RE = re.compile(r"(?:分红|派息|权益分派|利润分配|送转|转增|高送转|除权除息)")
_CONTRACT_RE = re.compile(r"(?:中标|重大合同|签署.*合同|签订.*协议|战略合作|项目中标|采购订单|大单|订单)")
_CONTRACT_NEG_RE = re.compile(r"(?:解除合同|终止合同|终止协议)")


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip()
    return None if (s == "" or s.lower() in ("none", "nan", "nat", "null")) else s


def _normalize_main_board_or_none(raw_code: Any) -> Optional[str]:
    code = _clean_opt_str(raw_code)
    if code is None:
        return None
    try:
        canon = normalize_main_board_symbol(code)
    except ValueError:
        return None
    return canon if is_main_board_stock(canon) else None


def _parse_bjt_datetime(ts_str: str) -> Tuple[str, dt_time]:
    """Parse an ISO/datetime string into (YYYY-MM-DD, datetime.time) in Asia/Shanghai (+08:00)."""
    raw = ts_str.strip().replace(" ", "T")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    dt_bjt = dt.replace(tzinfo=BJT) if dt.tzinfo is None else dt.astimezone(BJT)
    return dt_bjt.strftime("%Y-%m-%d"), dt_bjt.time().replace(tzinfo=None)


def _next_trading_day(dt_str: str, sorted_trading_dates: Sequence[str]) -> Optional[str]:
    """Next session after dt_str; synthesise beyond calendar coverage instead of dropping the row."""
    idx = bisect.bisect_right(sorted_trading_dates, dt_str)
    if idx < len(sorted_trading_dates):
        return sorted_trading_dates[idx]
    if not sorted_trading_dates and not dt_str:
        return None
    anchor = max(str(dt_str), str(sorted_trading_dates[-1])) if sorted_trading_dates else str(dt_str)
    return next_cn_trading_day(anchor)


def _parse_ts_pair(ts_str: Optional[str]) -> Optional[Tuple[str, dt_time]]:
    clean = _clean_opt_str(ts_str)
    return _parse_bjt_datetime(clean) if clean else None


def _parse_cutoff_time(cutoff_time_bjt: Union[str, dt_time]) -> dt_time:
    if isinstance(cutoff_time_bjt, dt_time):
        return cutoff_time_bjt.replace(tzinfo=None)
    return dt_time.fromisoformat(str(cutoff_time_bjt).strip()).replace(tzinfo=None)


def _collect_subday_pairs(
    ann_pair: Optional[Tuple[str, dt_time]],
    seen_pair: Optional[Tuple[str, dt_time]],
    prec: str,
) -> List[Tuple[str, dt_time]]:
    pairs: List[Tuple[str, dt_time]] = []
    if ann_pair is not None and (prec == "SUB_DAY" or ann_pair[1] != MIDNIGHT_TIME):
        pairs.append(ann_pair)
    if seen_pair is not None:
        pairs.append(seen_pair)
    return pairs


def _resolve_ts_candidates(
    ann_dt_clean: Optional[str],
    ann_pair: Optional[Tuple[str, dt_time]],
    seen_pair: Optional[Tuple[str, dt_time]],
    prec: str,
    sorted_td: Sequence[str],
    td_set: set,
    cutoff_time_bjt: Union[str, dt_time],
) -> List[Optional[str]]:
    candidates: List[Optional[str]] = []
    no_subday_ann = ann_pair is None or ann_pair[1] == MIDNIGHT_TIME
    is_date_only = prec == "DATE_ONLY" or (seen_pair is None and no_subday_ann)
    if is_date_only and ann_dt_clean is not None:
        candidates.append(_next_trading_day(ann_dt_clean, sorted_td))

    ts_pairs = _collect_subday_pairs(ann_pair, seen_pair, prec)
    if not ts_pairs:
        return candidates
    obs_date, obs_time = max(ts_pairs)
    cutoff_t = _parse_cutoff_time(cutoff_time_bjt)
    eff = obs_date if (obs_date in td_set and obs_time <= cutoff_t) else _next_trading_day(obs_date, sorted_td)
    candidates.append(eff)
    return candidates


def _coalesce_ann_date(
    ann_date: Optional[str],
    ann_pair: Optional[Tuple[str, dt_time]],
    seen_pair: Optional[Tuple[str, dt_time]],
) -> Optional[str]:
    ann_raw = _clean_opt_str(ann_date)
    if ann_raw is not None:
        return normalize_date_str(ann_raw)
    if ann_pair is not None:
        return ann_pair[0]
    return seen_pair[0] if seen_pair is not None else None


def _finalize_resolved_date(
    candidates: List[Optional[str]],
    existing_effective_trade_date: Optional[str],
    td_set: set,
) -> Optional[str]:
    if not candidates or any(c is None for c in candidates):
        return None
    resolved = max(c for c in candidates if c is not None)
    existing = _clean_opt_str(existing_effective_trade_date)
    if existing is None:
        return resolved
    ex_norm = normalize_date_str(existing)
    return ex_norm if (ex_norm in td_set and ex_norm > resolved) else resolved


def resolve_pit_effective_trade_date(
    *,
    ann_date: Optional[str],
    ann_ts: Optional[str],
    ts_precision: Optional[str],
    first_seen_ts: Optional[str],
    trading_dates: Sequence[str],
    existing_effective_trade_date: Optional[str] = None,
    cutoff_time_bjt: str = SUBDAY_CUTOFF_HHMMSS,
) -> Optional[str]:
    """Enforce strict PIT effective_trade_date resolution via dim_calendar trading_dates."""
    sorted_td = sorted(str(d) for d in trading_dates)
    if not sorted_td:
        return None
    prec = (_clean_opt_str(ts_precision) or "").upper()
    ann_pair, seen_pair = _parse_ts_pair(ann_ts), _parse_ts_pair(first_seen_ts)
    ann_dt = _coalesce_ann_date(ann_date, ann_pair, seen_pair)
    td_set = set(sorted_td)
    candidates = _resolve_ts_candidates(
        ann_dt, ann_pair, seen_pair, prec, sorted_td, td_set, cutoff_time_bjt
    )
    return _finalize_resolved_date(candidates, existing_effective_trade_date, td_set)


def _extract_pct_magnitude(text: str) -> Optional[float]:
    m_range = _PCT_RANGE_RE.search(text)
    if m_range:
        return min(10.0, 0.5 * (abs(float(m_range.group(1))) + abs(float(m_range.group(2)))) / 100.0)
    m_single = _PCT_SINGLE_RE.search(text)
    return min(10.0, abs(float(m_single.group(1))) / 100.0) if m_single else None


def _extract_amount_yi(text: str) -> Optional[float]:
    m = _AMOUNT_RE.search(text)
    if not m:
        return None
    val = float(m.group(1))
    scale = 10.0 if m.group(2).startswith("亿") else 100_000.0
    return min(10.0, max(0.0, val / scale))


def _amount_to_yi(val: float, unit: str) -> float:
    return val if str(unit).startswith("亿") else val / 10000.0


def extract_earnings_growth_midpoint_pct(title: str) -> Optional[float]:
    """Deterministic % growth midpoint from an earnings pre-announcement title (percent units)."""
    text = str(title or "")
    m_range = _PCT_RANGE_RE.search(text)
    if m_range:
        return round(0.5 * (abs(float(m_range.group(1))) + abs(float(m_range.group(2)))), 2)
    m_single = _PCT_SINGLE_RE.search(text)
    return round(abs(float(m_single.group(1))), 2) if m_single else None


def extract_buyback_amount_yi(title: str) -> Optional[float]:
    """Deterministic buyback amount midpoint in 亿元 (handles 不低于X亿元不超过Y亿元 ranges)."""
    vals = [_amount_to_yi(float(v), unit) for v, unit in _AMOUNT_RE.findall(str(title or ""))]
    vals = [v for v in vals if v > 0.0]
    if not vals:
        return None
    return round(0.5 * (min(vals) + max(vals)) if len(vals) > 1 else vals[0], 4)


def extract_cninfo_magnitude_meta(title: str) -> Dict[str, Any]:
    """Deterministic magnitude metadata for CNINFO earnings / buyback titles."""
    return {
        "growth_midpoint_pct": extract_earnings_growth_midpoint_pct(title),
        "buyback_amount_yi": extract_buyback_amount_yi(title),
    }


def _clamp_dir(val: float) -> float:
    return float(max(-1.0, min(1.0, val)))


def _directional_score(pos: bool, neg: bool) -> float:
    return 1.0 if (pos and not neg) else (-1.0 if (neg and not pos) else 0.0)


def _default_if_none(val: Optional[float], fallback: float) -> float:
    return float(val if val is not None else fallback)


def _match_incentive_or_risk(text: str) -> Optional[Tuple[EventType, float, float]]:
    if _INCENTIVE_RE.search(text):
        direction = -0.6 if _INCENTIVE_NEG_RE.search(text) else 0.8
        return EventType.EQUITY_INCENTIVE, _clamp_dir(direction), _default_if_none(_extract_pct_magnitude(text), 0.5)
    if _RISK_LIFT_RE.search(text):
        return EventType.RISK_WARNING, 1.0, 1.0
    if _RISK_WARN_RE.search(text):
        return EventType.RISK_WARNING, -1.0, 1.0
    return None


def _match_unlock_or_buyback(text: str) -> Optional[Tuple[EventType, float, float]]:
    if _UNLOCK_RE.search(text):
        return EventType.UNLOCK_CALENDAR, -1.0, _default_if_none(_extract_pct_magnitude(text), 0.5)
    if _BUYBACK_RE.search(text):
        amount_yi = extract_buyback_amount_yi(text)
        if amount_yi is not None:
            return EventType.BUYBACK, 1.0, float(min(10.0, amount_yi / 10.0))
        mag = _extract_amount_yi(text) or _extract_pct_magnitude(text)
        return EventType.BUYBACK, 1.0, _default_if_none(mag, 0.5)
    return None


def _match_stake_or_earnings(text: str) -> Optional[Tuple[EventType, float, float]]:
    if _STAKE_POS_RE.search(text) or _STAKE_NEG_RE.search(text) or _STAKE_NEUT_RE.search(text):
        direction = _directional_score(bool(_STAKE_POS_RE.search(text)), bool(_STAKE_NEG_RE.search(text)))
        return EventType.STAKE_CHANGE, direction, _default_if_none(_extract_pct_magnitude(text), 0.25)
    if _EARNINGS_RE.search(text):
        direction = _directional_score(bool(_EARNINGS_POS_RE.search(text)), bool(_EARNINGS_NEG_RE.search(text)))
        midpoint = extract_earnings_growth_midpoint_pct(text)
        if midpoint is not None:
            return EventType.EARNINGS_REVISION, direction, float(min(10.0, midpoint / 100.0))
        return EventType.EARNINGS_REVISION, direction, _default_if_none(_extract_pct_magnitude(text), 0.25)
    return None


def _match_dividend_or_contract(text: str) -> Optional[Tuple[EventType, float, float]]:
    if _DIVIDEND_RE.search(text):
        m_div, m_shr = _PER_10_DIV_RE.search(text), _PER_10_SHARE_RE.search(text)
        div_val = float(m_div.group(1)) / 10.0 if m_div else 0.0
        shr_val = float(m_shr.group(1)) / 10.0 if m_shr else 0.0
        total = div_val + shr_val
        return EventType.DIVIDEND_CALENDAR, 1.0, float(min(10.0, total if total > 0.0 else 0.25))
    if _CONTRACT_RE.search(text):
        direction = -1.0 if _CONTRACT_NEG_RE.search(text) else 1.0
        return EventType.MAJOR_CONTRACT, direction, _default_if_none(_extract_amount_yi(text), 0.5)
    return None


def classify_cninfo_title(title: str) -> Optional[Tuple[EventType, float, float]]:
    """Deterministically classify a CNINFO title into (EventType, direction, magnitude)."""
    text = str(title or "").strip()
    if not text:
        return None
    for matcher in (
        _match_incentive_or_risk,
        _match_unlock_or_buyback,
        _match_stake_or_earnings,
        _match_dividend_or_contract,
    ):
        res = matcher(text)
        if res is not None:
            return res
    return None


def parse_cninfo_row(
    row: Mapping[str, Any],
    trading_dates: Sequence[str],
    *,
    cutoff_time_bjt: str = SUBDAY_CUTOFF_HHMMSS,
) -> Optional[EventFeature]:
    """Parse a single CNINFO announcement row into an EventFeature with strict PIT guard."""
    canon_code = _normalize_main_board_or_none(row.get("code"))
    if canon_code is None:
        return None
    title = _clean_opt_str(row.get("title")) or ""
    classified = classify_cninfo_title(title)
    if classified is None:
        return None
    event_type, direction, magnitude = classified

    ann_date = _clean_opt_str(row.get("ann_date"))
    ann_ts = _clean_opt_str(row.get("ann_ts"))
    ts_precision = (_clean_opt_str(row.get("ts_precision")) or "DATE_ONLY").upper()
    first_seen_ts = _clean_opt_str(row.get("first_seen_ts"))
    eff_date = resolve_pit_effective_trade_date(
        ann_date=ann_date, ann_ts=ann_ts, ts_precision=ts_precision,
        first_seen_ts=first_seen_ts, trading_dates=trading_dates,
        existing_effective_trade_date=_clean_opt_str(row.get("effective_trade_date")),
        cutoff_time_bjt=cutoff_time_bjt,
    )
    if eff_date is None:
        return None

    source_id = _clean_opt_str(row.get("announcement_id")) or f"cninfo:{canon_code}:{ann_date or eff_date}:{title[:24]}"
    return EventFeature(
        code=canon_code, event_type=event_type, direction=direction, magnitude=magnitude,
        effective_trade_date=eff_date, first_seen_ts=first_seen_ts, source_id=source_id,
        ann_date=ann_date or eff_date, ann_ts=ann_ts, ts_precision=ts_precision,
        title=title, source_kind="CNINFO",
    )


def _pick_corp_anchor_date(row: Mapping[str, Any]) -> Optional[str]:
    for col in ("plan_announce_date", "record_date", "ex_date"):
        val = _clean_opt_str(row.get(col))
        if val is not None:
            return normalize_date_str(val)
    return None


def _finite_corp_number(row: Mapping[str, Any], key: str) -> float:
    """Coerce a corp-action ratio to a finite float; NaN/None/garbage collapse to 0.0.

    `float(nan or 0.0)` stays NaN because NaN is truthy, and `min(10.0, nan)` then silently
    returns 10.0, so every non-finite input must be rejected explicitly with math.isfinite.
    """
    raw = row.get(key)
    if raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) else 0.0


def parse_corp_action_row(
    row: Mapping[str, Any],
    trading_dates: Sequence[str],
) -> Optional[EventFeature]:
    """Map a fact_corp_actions row into a DIVIDEND_CALENDAR EventFeature with date-only T+1 PIT guard."""
    canon_code = _normalize_main_board_or_none(row.get("code"))
    if canon_code is None:
        return None

    cash_div = _finite_corp_number(row, "cash_div_per_share")
    bonus_sh = _finite_corp_number(row, "bonus_shares_per_share")
    trans_sh = _finite_corp_number(row, "transfer_shares_per_share")
    total_expansion = cash_div + bonus_sh + trans_sh
    anchor_date = _pick_corp_anchor_date(row)
    if not math.isfinite(total_expansion) or total_expansion <= 0.0 or anchor_date is None:
        return None

    eff_date = resolve_pit_effective_trade_date(
        ann_date=anchor_date, ann_ts=None, ts_precision="DATE_ONLY",
        first_seen_ts=None, trading_dates=trading_dates,
    )
    if eff_date is None:
        return None

    ex_dt = _clean_opt_str(row.get("ex_date")) or anchor_date
    magnitude = min(10.0, total_expansion)
    if not math.isfinite(magnitude):
        return None
    return EventFeature(
        code=canon_code, event_type=EventType.DIVIDEND_CALENDAR, direction=1.0,
        magnitude=float(magnitude),
        effective_trade_date=eff_date, first_seen_ts=None, source_id=f"corp:{canon_code}:{ex_dt}",
        ann_date=anchor_date, ann_ts=None, ts_precision="DATE_ONLY",
        title=f"corp_action cash={cash_div:.4f} bonus={bonus_sh:.4f} transfer={trans_sh:.4f}",
        source_kind="CORP_ACTION",
    )


def _append_unique_features(
    rows: Optional[Union[pd.DataFrame, Iterable[Mapping[str, Any]]]],
    parser_fn: Callable[[Mapping[str, Any]], Optional[EventFeature]],
    features: List[EventFeature],
    seen_keys: set,
) -> None:
    if rows is None:
        return
    records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows
    for row in records:
        feat = parser_fn(row)
        if feat is None:
            continue
        key = (feat.source_kind, feat.source_id, feat.code, feat.effective_trade_date)
        if key not in seen_keys:
            seen_keys.add(key)
            features.append(feat)


def extract_event_features(
    cninfo_rows: Optional[Union[pd.DataFrame, Iterable[Mapping[str, Any]]]] = None,
    corp_action_rows: Optional[Union[pd.DataFrame, Iterable[Mapping[str, Any]]]] = None,
    trading_dates: Sequence[str] = (),
    *,
    cutoff_time_bjt: str = SUBDAY_CUTOFF_HHMMSS,
) -> List[EventFeature]:
    """Deterministically convert CNINFO + corporate-action rows into sorted EventFeature records."""
    sorted_td = sorted(str(d) for d in trading_dates)
    features: List[EventFeature] = []
    seen_keys: set = set()
    _append_unique_features(
        cninfo_rows,
        lambda r: parse_cninfo_row(r, sorted_td, cutoff_time_bjt=cutoff_time_bjt),
        features,
        seen_keys,
    )
    _append_unique_features(
        corp_action_rows,
        lambda r: parse_corp_action_row(r, sorted_td),
        features,
        seen_keys,
    )
    features.sort(key=lambda f: (f.effective_trade_date, f.code, f.event_type.value, f.source_id))
    return features


def _apply_exponential_decay(panel: np.ndarray, halflife_days: float) -> np.ndarray:
    if halflife_days <= 0.0:
        return panel
    decay = math.exp(-math.log(2.0) / halflife_days)
    for ti in range(1, panel.shape[0]):
        panel[ti] = panel[ti] + decay * panel[ti - 1]
    return panel


def _accumulate_events(
    panel: np.ndarray,
    events: Sequence[EventFeature],
    date_idx: Mapping[str, int],
    code_idx: Mapping[str, int],
    type_idx: Mapping[EventType, int],
) -> None:
    for ev in events:
        ti = date_idx.get(ev.effective_trade_date)
        ci = code_idx.get(ev.code)
        ki = type_idx.get(ev.event_type)
        if ti is not None and ci is not None and ki is not None:
            panel[ti, ci, ki] += float(ev.direction) * float(ev.magnitude)


def build_event_feature_panel(
    events: Sequence[EventFeature],
    trade_dates: Sequence[str],
    codes: Sequence[str],
    *,
    halflife_days: float = 0.0,
) -> np.ndarray:
    """Build a (T, N, 8) float64 event tensor aligned strictly to effective_trade_date."""
    panel = np.zeros((len(trade_dates), len(codes), len(EVENT_TYPES_ORDER)), dtype=np.float64)
    if panel.shape[0] == 0 or panel.shape[1] == 0 or not events:
        return panel

    _accumulate_events(
        panel,
        events,
        {d: i for i, d in enumerate(trade_dates)},
        {c: j for j, c in enumerate(codes)},
        {et: k for k, et in enumerate(EVENT_TYPES_ORDER)},
    )
    return _apply_exponential_decay(panel, halflife_days)
