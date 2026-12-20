"""Resilient live market intelligence, CCTV policy briefings, market breadth, and postmortem store."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from html import unescape  # CHANGED
import json
import logging
import math
import re
import sqlite3
from pathlib import Path
from time import monotonic  # CHANGED
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlsplit  # CHANGED

from bs4 import BeautifulSoup  # CHANGED
import duckdb
import numpy as np
import pandas as pd
import requests

from tapelock.events import EventType, classify_cninfo_title
from tapelock.lake import (
    CNINFO_HEADERS,
    _fetch_symbol_cninfo_events,
    _preload_cninfo_org_ids,
)
from tapelock.rules import (
    ST_TEN_PCT_EFFECTIVE_DATE,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    parse_main_board_code,
)

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)

TENCENT_INDEX_URL = "https://qt.gtimg.cn/q=sh000001,sz399001,sh000300,sh000905"
WSCN_A_STOCK_URL = "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=a-stock-channel&client=pc&limit=20"
WSCN_GLOBAL_URL = "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=global-channel&client=pc&limit=15"
CCTV_XWLB_DAY_URL = "https://tv.cctv.com/lm/xwlb/day/{yyyymmdd}.shtml"

_INDEX_META: Tuple[Tuple[str, str], ...] = (
    ("sh000001", "上证指数"),
    ("sz399001", "深证成指"),
    ("sh000300", "沪深300"),
    ("sh000905", "中证500"),
)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}

_SECTOR_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("半导体/自主可控", ("芯片", "集成电路", "半导体", "光刻", "晶圆", "算力")),
    ("人工智能", ("人工智能", "大模型", "智能体", "算力网络", "数字经济")),
    ("高端制造/设备更新", ("设备更新", "工业母机", "高端装备", "制造业", "机器人")),
    ("新能源/绿色能源", ("新能源", "光伏", "储能", "风电", "特高压", "绿色转型")),
    ("内需消费", ("扩大内需", "消费品", "以旧换新", "文旅", "促消费")),
    ("医药健康", ("创新药", "生物医药", "医疗器械", "医保")),
    ("金融/资本市场", ("货币政策", "降准", "降息", "资本市场", "中长期资金", "市值管理")),
)

_POSITIVE_HINTS = ("支持", "扩大", "加快", "推进", "利好", "突破", "增长", "回升", "降准", "降息", "活跃", "鼓励")
_NEGATIVE_HINTS = ("收紧", "风险", "承压", "下跌", "萎缩", "违规", "处罚", "警示", "退市", "下行")

INTEL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS intel_news_briefing (
    briefing_key TEXT PRIMARY KEY,
    trade_date TEXT NOT NULL,
    published_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'CCTV',
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    sectors_json TEXT NOT NULL DEFAULT '[]',
    sentiment TEXT NOT NULL DEFAULT '政策观察',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intel_briefing_dt ON intel_news_briefing (trade_date DESC, published_at DESC);

CREATE TABLE IF NOT EXISTS intel_macro_flashes (
    flash_key TEXT PRIMARY KEY,
    trade_date TEXT NOT NULL,
    published_at TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'a-stock',
    source TEXT NOT NULL DEFAULT '宏观快讯',
    score INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intel_flashes_dt ON intel_macro_flashes (trade_date DESC, published_at DESC);

CREATE TABLE IF NOT EXISTS intel_market_pulse (
    trade_date TEXT PRIMARY KEY,
    indices_json TEXT NOT NULL DEFAULT '[]',
    total INTEGER NOT NULL DEFAULT 0,
    advancers INTEGER NOT NULL DEFAULT 0,
    decliners INTEGER NOT NULL DEFAULT 0,
    flat INTEGER NOT NULL DEFAULT 0,
    limit_up INTEGER NOT NULL DEFAULT 0,
    limit_down INTEGER NOT NULL DEFAULT 0,
    sentiment_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intel_audit_reviews (
    review_key TEXT PRIMARY KEY,
    report_date TEXT NOT NULL,
    report_type TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    content_md TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'TapeLock',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intel_reviews_dt ON intel_audit_reviews (report_date DESC, created_at DESC);

CREATE TABLE IF NOT EXISTS intel_trade_postmortems (
    postmortem_key TEXT PRIMARY KEY,
    trade_id INTEGER,
    bot_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    holding_days INTEGER NOT NULL DEFAULT 0,
    pnl_pct REAL NOT NULL DEFAULT 0.0,
    csi300_pct REAL,
    excess_pct REAL,
    mfe_pct REAL,
    mae_pct REAL,
    stop_breached INTEGER NOT NULL DEFAULT 0,
    limit_down_blocked INTEGER NOT NULL DEFAULT 0,
    exit_type TEXT NOT NULL DEFAULT '',
    attr_tag TEXT NOT NULL DEFAULT '',
    rule_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intel_pm_bot ON intel_trade_postmortems (bot_id, created_at DESC);

CREATE TABLE IF NOT EXISTS intel_cninfo_announcements (
    announcement_id TEXT PRIMARY KEY,
    code TEXT NOT NULL,
    stock_name TEXT NOT NULL DEFAULT '',
    ann_date TEXT NOT NULL,
    effective_trade_date TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL DEFAULT 'GENERAL',
    direction REAL NOT NULL DEFAULT 0.0,
    title TEXT NOT NULL,
    adjunct_url TEXT NOT NULL DEFAULT '',
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intel_cninfo_dt ON intel_cninfo_announcements (ann_date DESC, effective_trade_date DESC, code ASC);

CREATE TABLE IF NOT EXISTS intel_source_status (
    source TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    status TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    attempted_at TEXT NOT NULL,
    PRIMARY KEY (source, trade_date)
);

CREATE TABLE IF NOT EXISTS intel_lhb_daily (
    trade_date TEXT NOT NULL,
    code TEXT NOT NULL,
    stock_name TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    net_buy_amt REAL,
    buy_amt REAL,
    sell_amt REAL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, code, reason)
);
CREATE INDEX IF NOT EXISTS idx_intel_lhb_dt ON intel_lhb_daily (trade_date DESC, net_buy_amt DESC);

CREATE TABLE IF NOT EXISTS intel_margin_daily (
    trade_date TEXT NOT NULL,
    exchange TEXT NOT NULL,
    margin_balance REAL,
    margin_buy REAL,
    short_balance REAL,
    total_balance REAL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, exchange)
);

CREATE TABLE IF NOT EXISTS intel_regime_daily (
    trade_date TEXT PRIMARY KEY,
    regime TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intel_sector_strength (
    trade_date TEXT NOT NULL,
    sector TEXT NOT NULL,
    ret_5d REAL,
    rank INTEGER,
    limit_up_count INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, sector)
);

CREATE TABLE IF NOT EXISTS intel_auction_snapshots (
    trade_date TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    quotes_json TEXT NOT NULL DEFAULT '[]',
    stats_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
"""

_CNINFO_EVENT_LABELS: Dict[str, str] = {
    EventType.EARNINGS_REVISION.value: "L1 · 业绩变动",
    EventType.BUYBACK.value: "L1 · 股份回购",
    EventType.EQUITY_INCENTIVE.value: "L1 · 股权激励",
    EventType.STAKE_CHANGE.value: "L1 · 增减持变动",
    EventType.DIVIDEND_CALENDAR.value: "L1 · 分红派息",
    EventType.MAJOR_CONTRACT.value: "L1 · 重大合同",
    EventType.RISK_WARNING.value: "L1 · 风险警示",
    EventType.UNLOCK_CALENDAR.value: "L1 · 限售解禁",
    "EARNINGS": "L1 · 业绩披露",
    "GENERAL": "一般公告",
    "ANNOUNCEMENT": "一般公告",
}
_L1_EVENT_TYPES = frozenset(et.value for et in EventType) | {"EARNINGS"}


def cninfo_event_label(event_type: Any) -> str:
    """Return clean Simplified Chinese badge label for a CNINFO event_type."""
    key = str(event_type or "").strip().upper()
    return _CNINFO_EVENT_LABELS.get(key, key or "一般公告")


def cninfo_direction_label(direction: Any) -> str:
    """Return Simplified Chinese sentiment label (利好/利空/中性) for numeric direction."""
    try:
        val = float(direction or 0.0)
    except (TypeError, ValueError):
        val = 0.0
    if val > 0.0:
        return "利好"
    if val < 0.0:
        return "利空"
    return "中性"


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _resolve_l1_direction(raw_type: str, direction: Any, classified: Any) -> float:
    if direction is not None:
        return _safe_float(direction, 0.0)
    if classified is not None:
        return float(classified[1])
    return -1.0 if raw_type == EventType.RISK_WARNING.value else 0.0


def classify_cninfo_announcement(
    title: str,
    *,
    event_type: Any = None,
    direction: Any = None,
) -> Tuple[str, float, str, str, bool]:
    """Classify a CNINFO title via tapelock.events while keeping general announcements browsable."""
    raw_type = str(event_type or "").strip().upper()
    classified = classify_cninfo_title(str(title or ""))
    if classified is not None and raw_type not in _L1_EVENT_TYPES:
        ev_type, dir_val = classified[0].value, float(classified[1])
    elif raw_type in _L1_EVENT_TYPES:
        ev_type = raw_type
        dir_val = _resolve_l1_direction(raw_type, direction, classified)
    else:
        ev_type = "GENERAL" if raw_type in ("", "GENERAL", "ANNOUNCEMENT") else raw_type
        dir_val = _safe_float(direction, 0.0)
    clamped = max(-1.0, min(1.0, dir_val))
    return ev_type, clamped, cninfo_event_label(ev_type), cninfo_direction_label(clamped), ev_type in _L1_EVENT_TYPES


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


def _clean_text(raw: Any, max_len: int = 400) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) <= max_len:
        return txt
    return txt[: max_len - 1] + "…"


def _stable_key(*parts: Any) -> str:
    joined = "|".join(str(p or "") for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def _classify_sectors_and_sentiment(title: str, summary: str) -> Tuple[List[str], str]:
    blob = f"{title} {summary}"
    sectors = [name for name, kws in _SECTOR_KEYWORDS if any(kw in blob for kw in kws)]
    pos = sum(1 for kw in _POSITIVE_HINTS if kw in blob)
    neg = sum(1 for kw in _NEGATIVE_HINTS if kw in blob)
    if pos > neg:
        sentiment = "偏多"
    elif neg > pos:
        sentiment = "偏空"
    else:
        sentiment = "政策观察"
    return sectors[:4], sentiment


def ensure_intel_schema(conn: sqlite3.Connection) -> None:
    """Create intel_* tables idempotently inside an existing SQLite connection."""
    conn.executescript(INTEL_SCHEMA_SQL)


def _intel_ro_uri(resolved: Path) -> str:
    """Plain read-only URI: a WAL-mode live DB must keep reading its WAL frames."""
    return f"{resolved.as_uri()}?mode=ro"


def _connect_ro(db_path: Optional[Path]) -> Optional[sqlite3.Connection]:
    if db_path is None:
        return None
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        return None
    uri = _intel_ro_uri(resolved)
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_tencent_index_line(line: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    if "=" not in line or "~" not in line:
        return None
    lhs, rhs = line.split("=", 1)
    code = lhs.replace("v_", "").strip().lower()
    parts = rhs.strip().rstrip(";").strip('"').split("~")
    if len(parts) < 6:
        return None
    try:
        price, prev_close = float(parts[3]), float(parts[4])
    except (TypeError, ValueError):
        return None
    if price <= 0 or prev_close <= 0:
        return None
    return code, {
        "code": code,
        "name": parts[1].strip() or code,
        "last": round(price, 2),
        "prev_close": round(prev_close, 2),
        "pct": round((price - prev_close) / prev_close, 6),
    }


def _parse_tencent_indices_payload(payload: str) -> List[Dict[str, Any]]:
    by_code = dict(
        parsed for line in str(payload or "").splitlines() if (parsed := _parse_tencent_index_line(line)) is not None
    )
    return [{**by_code[code], "name": default_name} for code, default_name in _INDEX_META if code in by_code]


def fetch_tencent_indices(
    *,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> List[Dict[str, Any]]:
    """Fetch major A-share indices from Tencent qt.gtimg.cn with graceful offline fallback."""
    def _http_get(url: str, req_timeout: float) -> str:
        resp = requests.get(url, timeout=req_timeout, headers={**_DEFAULT_HEADERS, "Referer": "https://gu.qq.com/"})
        resp.raise_for_status()
        return resp.content.decode("gbk", errors="replace")

    fn = fetcher or _http_get
    try:
        raw = fn(TENCENT_INDEX_URL, float(timeout))
        return _parse_tencent_indices_payload(raw)
    except Exception as exc:
        logger.warning("Tencent indices fetch failed (offline fallback): %s", exc)
        return []


def _to_finite_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        cleaned = raw.strip().rstrip("%")
        if not cleaned or cleaned in ("--", "-", "nan", "NaN", "None", "null"):
            return None
        raw = cleaned
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _normalize_provider_symbol(raw: Any) -> Optional[str]:
    s = str(raw or "").strip().lower()
    if len(s) == 8 and s[:2] in ("sh", "sz") and s[2:].isdigit():
        s = f"{s[:2]}.{s[2:]}"
    try:
        canon = normalize_main_board_symbol(s)
    except ValueError:
        return None
    return canon if is_main_board_stock(canon) else None


def _extract_item_pct(it: Mapping[str, Any]) -> Optional[float]:
    if (pct_chg := _to_finite_float(it.get("pct_chg"))) is not None:
        return pct_chg
    if (pct := _to_finite_float(it.get("pct"))) is not None:
        return pct * 100.0
    price = _to_finite_float(it.get("price"))
    prev = _to_finite_float(it.get("prev_close"))
    if price is not None and prev is not None and prev > 0.0:
        return ((price - prev) / prev) * 100.0
    return None


def _is_valid_breadth_item(it: Mapping[str, Any]) -> bool:
    if it.get("is_suspended"):
        return False
    return _normalize_provider_symbol(it.get("symbol") or it.get("code")) is not None


def compute_main_board_breadth(
    items: Iterable[Mapping[str, Any]],
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute Main Board breadth & limit-up/down counts using bitemporal 2026-07-06 ST rules."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    st_thr = 9.8 if dt >= ST_TEN_PCT_EFFECTIVE_DATE else 4.8
    total = adv = dec = flat = lim_up = lim_dn = 0
    for it in items:
        if not _is_valid_breadth_item(it):
            continue
        pct_val = _extract_item_pct(it)
        if pct_val is None:
            continue
        total += 1
        adv += int(pct_val > 0)
        dec += int(pct_val < 0)
        flat += int(pct_val == 0)
        is_st = bool(it.get("is_st")) or ("ST" in str(it.get("name") or "").upper())
        thr = st_thr if is_st else 9.8
        lim_up += int(pct_val >= thr)
        lim_dn += int(pct_val <= -thr)
    return {"trade_date": dt, "total": total, "advancers": adv, "decliners": dec, "flat": flat, "limit_up": lim_up, "limit_down": lim_dn}


_AKSHARE_EXECUTOR: Optional[concurrent.futures.ThreadPoolExecutor] = None
_AKSHARE_EXECUTOR_LOCK = threading.Lock()


def _akshare_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Single shared worker so a hung AkShare call can never fan out leaked threads."""
    global _AKSHARE_EXECUTOR
    with _AKSHARE_EXECUTOR_LOCK:
        if _AKSHARE_EXECUTOR is None:
            _AKSHARE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="akshare-breadth"
            )
        return _AKSHARE_EXECUTOR


def _fetch_akshare_tx_rows(*, timeout: float = 8.0) -> List[Dict[str, Any]]:
    import akshare as ak  # type: ignore

    spot_tx = getattr(ak, "stock_zh_a_spot_tx", None)
    if spot_tx is None:
        return []
    fut = _akshare_executor().submit(spot_tx)
    try:
        df = fut.result(timeout=max(0.1, float(timeout)))
    except concurrent.futures.TimeoutError:
        fut.cancel()
        raise
    if df is None or df.empty:
        return []
    return [
        {"symbol": _normalize_provider_symbol(r.get("code")) or str(r.get("code") or ""), "name": str(r.get("name") or ""), "price": r.get("zxj"), "pct_chg": r.get("zdf")}
        for r in df.to_dict(orient="records")
    ]


def collect_market_breadth(
    trade_date: Optional[str] = None,
    *,
    items_fetcher: Optional[Callable[[], Sequence[Mapping[str, Any]]]] = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Collect Main Board breadth via Tencent/public non-push2 source with offline fallback."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    try:
        rows = list(items_fetcher()) if items_fetcher is not None else _fetch_akshare_tx_rows(timeout=timeout)
    except Exception as exc:
        logger.warning("Breadth fetch failed (timeout=%s): %s", timeout, exc)
        rows = []
    return compute_main_board_breadth(rows, trade_date=dt)


def _extract_cctv_entry(it: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(it, Mapping):
        return None
    title = _clean_text(it.get("title"), 120)
    if not title:
        return None
    raw_body = it.get("brief") or it.get("summary") or it.get("content")
    summary = _clean_text(raw_body, 260) or title
    pub = str(it.get("focus_date") or it.get("pubtime") or "")
    return {"title": title, "summary": summary, "published_at": pub, "source": "CCTV"}


def _parse_cctv_jsonp(raw_text: str) -> List[Dict[str, Any]]:
    m = re.search(r"\{.*\}", str(raw_text or "").strip(), flags=re.S)
    if not m:
        return []
    try:
        payload = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    data_box = payload.get("data") or {}
    items = data_box.get("list") or payload.get("list") or []
    return [row for it in items if (row := _extract_cctv_entry(it)) is not None]


# 播出日期 stamps only: an optional 新闻联播 edition marker followed by the machine-readable date
# (YYYYMMDD / YYYY-MM-DD) CCTV puts at the head of an episode title. A bare Chinese-style
# “2026年7月1日起实施…” is policy copy, not a broadcast stamp, so it only counts when an explicit
# 新闻联播 marker precedes it.
_CCTV_BROADCAST_PREFIX_RE = re.compile(
    r"^\s*(?:\[视频\]\s*)?(?:"
    r"(?:完整版\s*)?[《\[【]\s*新闻联播\s*[》\]】]\s*(?:[-:：·]\s*)?"
    r"|(?:完整版\s+)?新闻联播\s+(?:[-:：·]\s*)?"
    r")"
)
_CCTV_NUMERIC_DATE_RE = re.compile(
    r"^\s*(?:(\d{4})-(\d{1,2})-(\d{1,2})|(\d{4})(\d{2})(\d{2}))(?!\d)"
)
_CCTV_CN_DATE_RE = re.compile(r"^\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def _cctv_title_matches_date(title: str, dt: str) -> bool:  # CHANGED (Bug #17)
    """Reject a CCTV item only when its *broadcast-date prefix* contradicts `dt`.

    Policy headlines routinely mention other calendar dates (e.g. “2026年7月1日起实施…”); those
    are news content, not the broadcast date, so scanning the whole headline for dates dropped
    exactly the policy briefings we need. Only a leading 播出日期 stamp is authoritative.
    """
    text = str(title or "").strip()
    marker = _CCTV_BROADCAST_PREFIX_RE.match(text)
    rest = text[marker.end():] if marker is not None else text
    match = _CCTV_NUMERIC_DATE_RE.match(rest)
    if match is None and marker is not None:
        match = _CCTV_CN_DATE_RE.match(rest)
    if match is None:
        return True
    year, month, day = (int(part) for part in match.groups() if part is not None)
    return f"{year:04d}-{month:02d}-{day:02d}" == normalize_date_str(dt)


def _parse_cctv_xwlb_day_html(raw_html: str, dt: str) -> List[Dict[str, Any]]:
    date_path = "/" + dt.replace("-", "/") + "/"  # CHANGED
    out: List[Dict[str, Any]] = []
    for href, inner in re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', str(raw_html or ""), flags=re.I | re.S):
        try:  # CHANGED
            link = urlsplit(unescape(href))
        except ValueError:
            continue
        if link.scheme not in ("https", "http", "") or link.hostname != "tv.cctv.com" or not link.path.startswith(date_path):
            continue
        title_text = unescape(re.sub(r"<[^>]+>", " ", inner)).strip()  # CHANGED
        if not re.match(r"^(?:完整版\s+)?(?:[《\[【]新闻联播[》\]】]|新闻联播(?:\s|$))", title_text):
            continue
        if not _cctv_title_matches_date(title_text, dt):
            continue
        title = _clean_text(title_text, 120)
        out.append({"title": title, "summary": title, "published_at": f"{dt} 19:00", "program": "新闻联播", "source": "CCTV"})
    return out


def _is_cctv_clip_for_date(url: str, dt: str) -> bool:  # CHANGED
    link = urlsplit(url)
    date_path = "/" + dt.replace("-", "/") + "/"
    return (
        link.scheme == "https"
        and link.hostname == "tv.cctv.com"
        and link.path.startswith(date_path)
        and bool(re.fullmatch(r"VIDE[A-Za-z0-9]+\.shtml", link.path[len(date_path):]))
    )


def _cctv_clip_url(base: str, href: str, dt: str) -> Optional[str]:  # CHANGED
    try:
        url = urljoin(base, href)
        return url if _is_cctv_clip_for_date(url, dt) else None
    except ValueError:
        return None


def _request_cctv_clip(url: str, dt: str, timeout: float, deadline: float) -> Optional[requests.Response]:  # CHANGED
    # Two canonical redirects are enough for dated clips; validate before following.
    for hop in range(3):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise requests.Timeout("CCTV transcript scan budget exhausted")
        response = requests.get(url, timeout=min(timeout, remaining), headers=_DEFAULT_HEADERS, allow_redirects=False)
        if response.status_code not in (301, 302, 303, 307, 308):
            if response.status_code >= 400:
                raise requests.HTTPError(f"CCTV transcript HTTP {response.status_code}")
            return response if response.status_code == 200 and _is_cctv_clip_for_date(response.url, dt) else None
        target = _cctv_clip_url(url, response.headers.get("Location", ""), dt)
        if not target or hop == 2:
            return None
        url = target
    return None


def _fetch_cctv_transcript(url: str, dt: str, timeout: float, deadline: float) -> Optional[Dict[str, Any]]:  # CHANGED
    response = _request_cctv_clip(url, dt, timeout, deadline)
    if response is None:
        return None
    article = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
    title_node = article.find("h3") or article.select_one("div.tit")
    body_node = article.select_one("div.cnt_bd") or article.select_one("div.content_area")
    if title_node is None or body_node is None:
        return None
    title = title_node.get_text(" ", strip=True).removeprefix("[视频]").strip()
    summary = body_node.get_text(" ", strip=True)
    summary = re.sub(r"^(?:央视网消息)?[（(]新闻联播[）)]\s*[:：]\s*", "", summary)
    if not title or not summary or not _cctv_title_matches_date(title, dt):
        return None
    return {
        "title": title,
        "summary": summary,
        "published_at": f"{dt} 19:00",
        "program": "新闻联播",
    }


def _fetch_cctv_transcripts(
    raw_html: str, day_url: str, dt: str, timeout: float, deadline: float,
) -> Tuple[List[Mapping[str, Any]], Optional[str]]:  # CHANGED
    index = BeautifulSoup(raw_html, "html.parser")
    clips: Dict[str, None] = {}
    # The captured official index lists ten clips. Bound work on malformed indexes.
    for anchor in index.select("li a[href]"):
        label = anchor.get_text(" ", strip=True).removeprefix("完整版").strip()
        if label.startswith("[视频]") and _cctv_title_matches_date(label, dt):
            if url := _cctv_clip_url(day_url, anchor["href"], dt):  # CHANGED
                clips[url] = None
                if len(clips) == 20:
                    break
    rows: List[Mapping[str, Any]] = []
    error = None  # CHANGED
    for url in clips:
        if monotonic() >= deadline:  # CHANGED
            error = "CCTV transcript scan budget exhausted"
            break
        try:
            if row := _fetch_cctv_transcript(url, dt, timeout, deadline):  # CHANGED
                rows.append(row)
        except (requests.RequestException, ValueError) as exc:  # CHANGED
            # Requests can raise ValueError while parsing a malformed Location header.
            error = f"{type(exc).__name__}: {exc}"  # CHANGED
            logger.info("CCTV transcript unavailable for %s: %s", url, exc)
    return rows, error  # CHANGED


def _fetch_default_cctv_rows(dt: str, timeout: float) -> Tuple[List[Mapping[str, Any]], Optional[str]]:  # CHANGED
    url = CCTV_XWLB_DAY_URL.format(yyyymmdd=dt.replace("-", ""))
    try:
        timeout = float(timeout)  # CHANGED
        # Share the scan budget across the index, article attempts and redirects.
        deadline = monotonic() + 3 * timeout  # CHANGED
        resp = requests.get(url, timeout=timeout, headers=_DEFAULT_HEADERS, allow_redirects=False)  # CHANGED
        if resp.status_code == 404:
            return [], None
        if resp.status_code == 200:
            raw_html = resp.content.decode("utf-8", errors="replace")  # CHANGED
            rows, error = _fetch_cctv_transcripts(raw_html, url, dt, timeout, deadline)  # CHANGED
            rows = rows or _parse_cctv_xwlb_day_html(raw_html, dt)  # CHANGED
            return rows, _clean_text(error, 200) if error and not rows else None  # CHANGED
        day_err = f"HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("CCTV Xinwen Lianbo day feed fetch failed (offline fallback): %s", exc)
        day_err = f"{type(exc).__name__}: {exc}"
    return [], _clean_text(day_err, 200)


def _extract_item_date_prefix(pub_raw: Any) -> Optional[str]:
    txt = str(pub_raw or "").strip()
    if m := re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", txt):  # CHANGED
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    if m := re.match(r"(\d{4})(\d{2})(\d{2})(?!\d)", txt):  # CHANGED
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _is_valid_cctv_metadata(item: Mapping[str, Any], dt: str) -> bool:
    prog = str(item.get("program") or item.get("channel") or item.get("column") or "").strip()
    if prog.lower() not in ("新闻联播", "xwlb"):  # CHANGED
        return False
    pub_dates = [_extract_item_date_prefix(item[key]) for key in ("published_at", "date") if item.get(key)]  # CHANGED
    return bool(pub_dates) and all(pub_date == dt for pub_date in pub_dates)


def _resolve_cctv_sectors(item: Mapping[str, Any], default_sectors: List[str]) -> List[str]:
    raw_sectors = item.get("sectors")
    if isinstance(raw_sectors, (list, tuple)) and raw_sectors:
        return [str(s) for s in raw_sectors if s][:4]
    return default_sectors


def _normalize_cctv_item(item: Mapping[str, Any], dt: str) -> Optional[Dict[str, Any]]:
    if not _is_valid_cctv_metadata(item, dt):
        return None
    title = _clean_text(item.get("title"), 120)
    if not title:
        return None
    summary = _clean_text(item.get("summary") or item.get("body") or title, 260)
    default_sectors, sentiment = _classify_sectors_and_sentiment(title, summary)
    return {
        "trade_date": dt,
        "published_at": str(item.get("published_at") or f"{dt} 19:00"),
        "program": "新闻联播",
        "source": "CCTV",
        "title": title,
        "summary": summary,
        "sectors": _resolve_cctv_sectors(item, default_sectors),
        "sentiment": str(item["sentiment"]) if item.get("sentiment") else sentiment,
    }


def collect_cctv_briefing_with_status(
    trade_date: Optional[str] = None,
    *,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Collect CCTV briefings and distinguish upstream outage ('error') from empty ('empty') or 'ok'."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    fetch_err: Optional[str] = None
    if fetcher is not None:
        try:
            raw_items = list(fetcher(dt, float(timeout)) or ())
        except Exception as exc:
            logger.warning("CCTV fetcher failed for %s: %s", dt, exc)
            raw_items = []
            fetch_err = _clean_text(f"{type(exc).__name__}: {exc}", 200)
    else:
        raw_items, fetch_err = _fetch_default_cctv_rows(dt, timeout)  # CHANGED
    items = [norm for it in raw_items if (norm := _normalize_cctv_item(it, dt)) is not None]
    if items:
        return items, "ok", ""
    if fetch_err:
        return [], "error", fetch_err
    return [], "empty", ""


def collect_cctv_briefing(
    trade_date: Optional[str] = None,
    *,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Collect CCTV Xinwen Lianbo policy briefings via resilient public sources with offline fallback."""
    items, _status, _err = collect_cctv_briefing_with_status(trade_date, timeout=timeout, fetcher=fetcher)
    return items


def backfill_news_briefings(
    intel_db: Path,
    days: int = 14,
    end_date: Optional[str] = None,
    *,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Idempotently backfill recent calendar days of CCTV Xinwen Lianbo briefings into intel_db."""
    n_days = max(0, int(days))
    end_dt = normalize_date_str(end_date) if end_date else _today_bjt()
    store = IntelStore(Path(intel_db))
    if n_days == 0:
        return {
            "end_date": end_dt,
            "days": 0,
            "skipped_dates": [],
            "fetched_dates": [],
            "empty_dates": [],
            "items_inserted": 0,
        }
    with closing(store._connect()) as conn:
        existing_dates = {
            str(r[0]) for r in conn.execute("SELECT DISTINCT trade_date FROM intel_news_briefing").fetchall()
        }
    end_d = datetime.strptime(end_dt, "%Y-%m-%d").date()
    target_dates = [(end_d - timedelta(days=offset)).isoformat() for offset in range(n_days)]
    skipped_dates: List[str] = []
    fetched_dates: List[str] = []
    empty_dates: List[str] = []
    items_inserted = 0
    for dt in target_dates:
        if dt in existing_dates:
            skipped_dates.append(dt)
            continue
        items = collect_cctv_briefing(dt, timeout=timeout, fetcher=fetcher)
        if items:
            items_inserted += store.upsert_news_briefings(items, trade_date=dt)
            fetched_dates.append(dt)
        else:
            empty_dates.append(dt)
    return {
        "end_date": end_dt,
        "days": n_days,
        "skipped_dates": skipped_dates,
        "fetched_dates": fetched_dates,
        "empty_dates": empty_dates,
        "items_inserted": items_inserted,
    }


def _format_flash_pub_str(it: Mapping[str, Any]) -> str:
    pub_str = str(it.get("published_at") or "")
    if pub_str:
        return pub_str
    ts_raw = it.get("display_time")
    if isinstance(ts_raw, (int, float)) and ts_raw > 0:
        return datetime.fromtimestamp(float(ts_raw), BJT).strftime("%Y-%m-%d %H:%M")
    return ""


def _normalize_macro_flash(it: Mapping[str, Any], channel: str, dt: str) -> Optional[Dict[str, Any]]:
    raw_sum = it.get("content_text") or it.get("content") or it.get("summary")
    summary = _clean_text(raw_sum, 240)
    title = _clean_text(it.get("title"), 100) or summary[:80]
    if not title:
        return None
    pub_str = _format_flash_pub_str(it)
    eff_dt = pub_str[:10] if len(pub_str) >= 10 else dt
    return {
        "trade_date": eff_dt,
        "published_at": pub_str or f"{dt} 08:30",
        "channel": channel,
        "source": str(it.get("source") or "华尔街见闻"),
        "score": int(it.get("score") or 1),
        "title": title,
        "summary": summary or title,
    }


def _fetch_channel_flashes_checked(
    fn: Callable[[str, float], Dict[str, Any]], channel: str, url: str, timeout: float
) -> Tuple[List[Any], Optional[str]]:
    """Return (items, error) so callers can distinguish "no news" from "channel outage"."""
    try:
        payload = fn(url, float(timeout)) or {}
        return list((payload.get("data") or {}).get("items") or ()), None
    except Exception as exc:
        logger.warning("Macro flash fetch failed (%s): %s", channel, exc)
        return [], f"{channel}:{exc}"


def _fetch_channel_flashes(
    fn: Callable[[str, float], Dict[str, Any]], channel: str, url: str, timeout: float
) -> List[Any]:
    return _fetch_channel_flashes_checked(fn, channel, url, timeout)[0]


def _collect_channel_rows(
    fn: Callable[[str, float], Dict[str, Any]], dt: str, timeout: float,
) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Pull both WSCN channels, de-duplicating titles; also return per-channel outages."""
    rows: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()
    outages: List[str] = []
    channels = (("a-stock", WSCN_A_STOCK_URL), ("global", WSCN_GLOBAL_URL))
    for channel, url in channels:
        items, err = _fetch_channel_flashes_checked(fn, channel, url, timeout)
        if err is not None:
            outages.append(err)
        for it in items:
            if not isinstance(it, Mapping):
                continue
            norm = _normalize_macro_flash(it, channel, dt)
            if norm is not None and norm["title"] not in seen_titles:
                seen_titles.add(norm["title"])
                rows.append(norm)
    return rows, outages, len(channels)


def collect_macro_flashes(
    trade_date: Optional[str] = None,
    *,
    timeout: float = 8.0,
    limit: int = 20,
    fetcher: Optional[Callable[[str, float], Dict[str, Any]]] = None,
    raise_on_total_outage: bool = False,
) -> List[Dict[str, Any]]:
    """Collect public A-share & global macro flashes (zero Eastmoney push2) with offline fallback.

    ``raise_on_total_outage`` makes an all-channel failure raise instead of returning an empty
    list, so pollers can back off (the WSCN 300s outage path was previously unreachable).
    """
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()

    def _http_json(url: str, req_timeout: float) -> Dict[str, Any]:
        resp = requests.get(url, timeout=req_timeout, headers={**_DEFAULT_HEADERS, "Accept": "application/json"})
        resp.raise_for_status()
        return resp.json()

    fn = fetcher or _http_json
    rows, outages, channel_count = _collect_channel_rows(fn, dt, timeout)
    if raise_on_total_outage and len(outages) == channel_count and not rows:
        raise RuntimeError("WSCN total outage: " + "; ".join(outages))
    # Merge both channels on one timeline so a busy a-stock feed cannot push every global
    # flash past the limit (previously channel order decided what survived the cut).
    rows.sort(key=lambda r: str(r.get("published_at") or ""), reverse=True)
    return rows[: max(1, int(limit))]


@dataclass(frozen=True)
class IntelCollectionResult:
    """Summary of one intel collection & persistence run."""

    trade_date: str
    news_briefing_count: int
    macro_flashes_count: int
    indices_count: int
    breadth_total: int
    offline_fallback: bool
    cninfo_announcements_count: int = 0
    lhb_count: int = 0
    margin_count: int = 0


class IntelStore:
    """SQLite-backed store for CCTV briefings, macro flashes, market pulse, and audit reviews."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            ensure_intel_schema(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _upsert_one_briefing(
        self, conn: sqlite3.Connection, item: Mapping[str, Any], trade_date: Optional[str], now_ts: str
    ) -> int:
        title = _clean_text(item.get("title"), 120)
        if not title:
            return 0
        dt = normalize_date_str(str(item.get("trade_date") or trade_date or _today_bjt()))
        key = str(item.get("briefing_key") or _stable_key("cctv", dt, title))
        conn.execute(
            """
            INSERT INTO intel_news_briefing (
                briefing_key, trade_date, published_at, source, title, summary, sectors_json, sentiment, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(briefing_key) DO UPDATE SET
                published_at = excluded.published_at, summary = excluded.summary,
                sectors_json = excluded.sectors_json, sentiment = excluded.sentiment, updated_at = excluded.updated_at
            """,
            (
                key, dt, str(item.get("published_at") or f"{dt} 19:00"), str(item.get("source") or "CCTV"),
                title, _clean_text(item.get("summary") or title, 320),
                json.dumps(list(item.get("sectors") or []), ensure_ascii=False),
                str(item.get("sentiment") or "政策观察"), now_ts,
            ),
        )
        return 1

    def upsert_news_briefings(self, items: Sequence[Mapping[str, Any]], trade_date: Optional[str] = None) -> int:
        if not items:
            return 0
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            return sum(self._upsert_one_briefing(conn, item, trade_date, now_ts) for item in items)

    def _store_cctv_attempt(  # CHANGED
        self,
        trade_date: str,
        items: Sequence[Mapping[str, Any]],
        status: str,
        error: str,
    ) -> int:
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            item_count = sum(self._upsert_one_briefing(conn, item, trade_date, now_ts) for item in items)
            conn.execute(
                """
                INSERT INTO intel_source_status (source, trade_date, status, item_count, error, attempted_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, trade_date) DO UPDATE SET
                    status = excluded.status,
                    item_count = excluded.item_count,
                    error = excluded.error,
                    attempted_at = excluded.attempted_at
                """,
                ("cctv", trade_date, status, item_count, error, now_ts),
            )
        return item_count

    def collect_cctv(  # CHANGED
        self,
        trade_date: str,
        *,
        timeout: float = 8.0,
        fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None,
    ) -> int:
        dt = normalize_date_str(trade_date)
        items, status, error = collect_cctv_briefing_with_status(dt, timeout=timeout, fetcher=fetcher)
        return self._store_cctv_attempt(dt, items, status, error)

    @staticmethod
    def _record_source_status(
        conn: sqlite3.Connection, source: str, dt: str, status: str, count: int, error: str, now_ts: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO intel_source_status (source, trade_date, status, item_count, error, attempted_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, trade_date) DO UPDATE SET
                status = excluded.status, item_count = excluded.item_count,
                error = excluded.error, attempted_at = excluded.attempted_at
            """,
            (source, dt, status, int(count), error, now_ts),
        )

    def collect_lhb(  # Wave 7B
        self,
        trade_date: str,
        *,
        timeout: float = 8.0,
        fetcher: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Collect free Dragon-Tiger List rows with graceful offline fallback."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        rows = fetch_lhb_daily(dt, timeout=timeout, fetcher=fetcher)
        now_ts = _now_iso_bjt()
        status = "ok" if rows else "empty"
        try:
            with closing(self._connect()) as conn, conn:
                conn.executemany(
                    """
                    INSERT INTO intel_lhb_daily (
                        trade_date, code, stock_name, reason, net_buy_amt, buy_amt, sell_amt, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trade_date, code, reason) DO UPDATE SET
                        stock_name = excluded.stock_name, net_buy_amt = excluded.net_buy_amt,
                        buy_amt = excluded.buy_amt, sell_amt = excluded.sell_amt, fetched_at = excluded.fetched_at
                    """,
                    [
                        (dt, r["code"], r["stock_name"], r["reason"], r["net_buy_amt"],
                         r["buy_amt"], r["sell_amt"], now_ts)
                        for r in rows
                    ],
                )
                self._record_source_status(conn, "lhb", dt, status, len(rows), "", now_ts)
        except sqlite3.Error as exc:
            logger.warning("LHB persist failed for %s: %s", dt, exc)
            return {"ok": False, "trade_date": dt, "rows": 0, "status": "error", "error": str(exc)}
        return {"ok": True, "trade_date": dt, "rows": len(rows), "status": status}

    def collect_margin(  # Wave 7B
        self,
        trade_date: str,
        *,
        timeout: float = 8.0,
        fetcher: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Collect free margin-balance (两融余额) rows with graceful offline fallback."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        rows = fetch_margin_balance(dt, timeout=timeout, fetcher=fetcher)
        now_ts = _now_iso_bjt()
        status = "ok" if rows else "empty"
        try:
            with closing(self._connect()) as conn, conn:
                conn.executemany(
                    """
                    INSERT INTO intel_margin_daily (
                        trade_date, exchange, margin_balance, margin_buy, short_balance, total_balance, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trade_date, exchange) DO UPDATE SET
                        margin_balance = excluded.margin_balance, margin_buy = excluded.margin_buy,
                        short_balance = excluded.short_balance, total_balance = excluded.total_balance,
                        fetched_at = excluded.fetched_at
                    """,
                    [
                        (dt, r["exchange"], r["margin_balance"], r["margin_buy"],
                         r["short_balance"], r["total_balance"], now_ts)
                        for r in rows
                    ],
                )
                self._record_source_status(conn, "margin", dt, status, len(rows), "", now_ts)
        except sqlite3.Error as exc:
            logger.warning("Margin persist failed for %s: %s", dt, exc)
            return {"ok": False, "trade_date": dt, "rows": 0, "status": "error", "error": str(exc)}
        return {"ok": True, "trade_date": dt, "rows": len(rows), "status": status}

    def collect_market_extras(
        self, trade_date: str, *, timeout: float = 8.0,
        lhb_fetcher: Optional[Callable[[str], Any]] = None,
        margin_fetcher: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Collect both free LHB and margin feeds; a single feed outage never affects the other."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        lhb = self.collect_lhb(dt, timeout=timeout, fetcher=lhb_fetcher)
        margin = self.collect_margin(dt, timeout=timeout, fetcher=margin_fetcher)
        return {"trade_date": dt, "lhb": lhb, "margin": margin}

    def record_market_regime(self, trade_date: str, compass: Mapping[str, Any]) -> Dict[str, Any]:
        """Persist the daily 4-dim market regime compass (read by scoreboard regime attribution)."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        now_ts = _now_iso_bjt()
        payload = json.dumps(dict(compass), ensure_ascii=False, sort_keys=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO intel_regime_daily (trade_date, regime, score, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    regime = excluded.regime, score = excluded.score,
                    payload_json = excluded.payload_json, updated_at = excluded.updated_at
                """,
                (dt, str(compass.get("regime") or "UNKNOWN"), float(compass.get("score") or 0.0), payload, now_ts),
            )
        return {"ok": True, "trade_date": dt, "regime": str(compass.get("regime") or "UNKNOWN")}

    def record_sector_strength(self, trade_date: str, strength: Mapping[str, Any]) -> Dict[str, Any]:
        """Persist the daily sector-strength + limit-up ladder snapshot idempotently."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        now_ts = _now_iso_bjt()
        payload = json.dumps(dict(strength), ensure_ascii=False, sort_keys=True)
        sectors = list(strength.get("sectors") or [])
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM intel_sector_strength WHERE trade_date = ?", (dt,))
            conn.executemany(
                """
                INSERT INTO intel_sector_strength (
                    trade_date, sector, ret_5d, rank, limit_up_count, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (dt, str(s.get("sector") or "未分类"), float(s.get("ret_5d") or 0.0),
                     int(s.get("rank") or 0), int(s.get("limit_up_count") or 0), payload, now_ts)
                    for s in sectors
                ] or [(dt, "未分类", 0.0, 0, 0, payload, now_ts)],
            )
        return {"ok": True, "trade_date": dt, "sector_count": len(sectors)}

    def record_auction_snapshot(
        self, trade_date: str, quotes: Mapping[str, Any], *, captured_at: str = "",
    ) -> Dict[str, Any]:
        """Persist the 09:26 opening-auction snapshot (prices, gaps, volume surge stats)."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        snap = build_auction_snapshot(quotes, dt, captured_at=captured_at or _now_iso_bjt())
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO intel_auction_snapshots (trade_date, captured_at, quotes_json, stats_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    captured_at = excluded.captured_at, quotes_json = excluded.quotes_json,
                    stats_json = excluded.stats_json, updated_at = excluded.updated_at
                """,
                (dt, snap["captured_at"], json.dumps(snap["quotes"], ensure_ascii=False),
                 json.dumps(snap["stats"], ensure_ascii=False), now_ts),
            )
        return {"ok": True, **snap}

    def collect_market_structure(
        self, trade_date: str, lake_dir: Optional[Path], *, timeout: float = 8.0,
    ) -> Dict[str, Any]:
        """Compute + persist the daily regime compass and sector strength from lake daily bars."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        start = (datetime.fromisoformat(dt) - timedelta(days=120)).date().isoformat()
        daily = load_lake_daily_frame(lake_dir, start_date=start, end_date=dt)
        ind_map = load_lake_industry_map(lake_dir, daily_df=daily)
        if not ind_map and lake_dir is not None:
            ind_map = load_lake_industry_map(lake_dir)
        compass = compute_market_regime_compass(daily, dt)
        strength = compute_sector_strength(daily, dt, industry_map=ind_map)
        if not daily.empty:
            self.record_market_regime(dt, compass)
            self.record_sector_strength(dt, strength)
        return {"market_regime": compass, "sector_strength": strength}

    def _upsert_one_flash(
        self, conn: sqlite3.Connection, item: Mapping[str, Any], trade_date: Optional[str], now_ts: str
    ) -> int:
        title = _clean_text(item.get("title"), 120)
        if not title:
            return 0
        dt = normalize_date_str(str(item.get("trade_date") or trade_date or _today_bjt()))
        key = str(item.get("flash_key") or _stable_key("flash", dt, title))
        conn.execute(
            """
            INSERT INTO intel_macro_flashes (
                flash_key, trade_date, published_at, channel, source, score, title, summary, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(flash_key) DO UPDATE SET
                published_at = excluded.published_at, summary = excluded.summary,
                score = excluded.score, updated_at = excluded.updated_at
            """,
            (
                key, dt, str(item.get("published_at") or f"{dt} 08:30"), str(item.get("channel") or "a-stock"),
                str(item.get("source") or "华尔街见闻"), int(item.get("score") or 1), title,
                _clean_text(item.get("summary") or title, 280), now_ts,
            ),
        )
        return 1

    def upsert_macro_flashes(self, items: Sequence[Mapping[str, Any]], trade_date: Optional[str] = None) -> int:
        if not items:
            return 0
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            return sum(self._upsert_one_flash(conn, item, trade_date, now_ts) for item in items)

    @staticmethod
    def _opt_norm_date(raw: Any, fallback: str) -> str:
        txt = str(raw or "").strip()[:10]
        if not txt:
            return fallback
        try:
            return normalize_date_str(txt)
        except ValueError:
            return fallback

    @staticmethod
    def _first_str(item: Mapping[str, Any], keys: Sequence[str]) -> str:
        for k in keys:
            val = str(item.get(k) or "").strip()
            if val:
                return val
        return ""

    @staticmethod
    def _normalize_cninfo_params(item: Mapping[str, Any], now_ts: str) -> Optional[Tuple[Any, ...]]:
        title = _clean_text(item.get("title"), 240)
        code = _normalize_mb_code_or_none(IntelStore._first_str(item, ("code", "symbol", "code_6")))
        if not (title and code):
            return None
        ann_dt = IntelStore._opt_norm_date(IntelStore._first_str(item, ("ann_date", "trade_date", "published_at")), _today_bjt())
        eff_dt = IntelStore._opt_norm_date(item.get("effective_trade_date"), "")
        ann_id = str(item.get("announcement_id") or "").strip() or _stable_key("cninfo", code, ann_dt, title)
        ev_type, dir_val, _, _, _ = classify_cninfo_announcement(
            title, event_type=item.get("event_type"), direction=item.get("direction")
        )
        stock_name = _clean_text(IntelStore._first_str(item, ("stock_name", "name")), 40)
        adj_url = str(item.get("adjunct_url") or "").strip()
        safe_url = adj_url if adj_url.lower().startswith(("http://", "https://")) else ""
        return (ann_id, code, stock_name, ann_dt, eff_dt, ev_type, dir_val, title, safe_url, str(item.get("fetched_at") or now_ts))

    def _upsert_one_cninfo(self, conn: sqlite3.Connection, item: Mapping[str, Any], now_ts: str) -> int:
        params = self._normalize_cninfo_params(item, now_ts)
        if params is None:
            return 0
        conn.execute(
            """
            INSERT INTO intel_cninfo_announcements (
                announcement_id, code, stock_name, ann_date, effective_trade_date,
                event_type, direction, title, adjunct_url, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(announcement_id) DO UPDATE SET
                code = excluded.code,
                stock_name = CASE WHEN excluded.stock_name != '' THEN excluded.stock_name ELSE intel_cninfo_announcements.stock_name END,
                ann_date = excluded.ann_date,
                effective_trade_date = CASE WHEN excluded.effective_trade_date != '' THEN excluded.effective_trade_date ELSE intel_cninfo_announcements.effective_trade_date END,
                event_type = excluded.event_type,
                direction = excluded.direction,
                title = excluded.title,
                adjunct_url = CASE WHEN excluded.adjunct_url != '' THEN excluded.adjunct_url ELSE intel_cninfo_announcements.adjunct_url END,
                fetched_at = excluded.fetched_at
            """,
            params,
        )
        return 1

    def upsert_cninfo_announcements(self, items: Sequence[Mapping[str, Any]]) -> int:
        """Idempotently upsert CNINFO announcements keyed by announcement_id."""
        if not items:
            return 0
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            return sum(self._upsert_one_cninfo(conn, item, now_ts) for item in items)

    def upsert_market_pulse(
        self,
        trade_date: str,
        *,
        indices: Sequence[Mapping[str, Any]] = (),
        breadth: Optional[Mapping[str, Any]] = None,
        sentiment: Optional[Mapping[str, Any]] = None,
    ) -> None:
        dt = normalize_date_str(trade_date)
        b = breadth or {}
        now_ts = _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO intel_market_pulse (
                    trade_date, indices_json, total, advancers, decliners, flat,
                    limit_up, limit_down, sentiment_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    indices_json = CASE WHEN excluded.indices_json != '[]' THEN excluded.indices_json ELSE intel_market_pulse.indices_json END,
                    total = CASE WHEN excluded.total > 0 THEN excluded.total ELSE intel_market_pulse.total END,
                    advancers = CASE WHEN excluded.total > 0 THEN excluded.advancers ELSE intel_market_pulse.advancers END,
                    decliners = CASE WHEN excluded.total > 0 THEN excluded.decliners ELSE intel_market_pulse.decliners END,
                    flat = CASE WHEN excluded.total > 0 THEN excluded.flat ELSE intel_market_pulse.flat END,
                    limit_up = CASE WHEN excluded.total > 0 THEN excluded.limit_up ELSE intel_market_pulse.limit_up END,
                    limit_down = CASE WHEN excluded.total > 0 THEN excluded.limit_down ELSE intel_market_pulse.limit_down END,
                    sentiment_json = CASE WHEN excluded.sentiment_json != '{}' THEN excluded.sentiment_json ELSE intel_market_pulse.sentiment_json END,
                    updated_at = excluded.updated_at
                """,
                (
                    dt,
                    json.dumps(list(indices), ensure_ascii=False),
                    int(b.get("total") or 0),
                    int(b.get("advancers") or 0),
                    int(b.get("decliners") or 0),
                    int(b.get("flat") or 0),
                    int(b.get("limit_up") or 0),
                    int(b.get("limit_down") or 0),
                    json.dumps(dict(sentiment or {}), ensure_ascii=False),
                    now_ts,
                ),
            )

    def upsert_audit_review(
        self,
        *,
        report_date: str,
        report_type: str,
        title: str,
        content_md: str,
        summary: str = "",
        source: str = "TapeLock",
        review_key: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> str:
        dt = normalize_date_str(report_date)
        rtype = str(report_type or "daily").strip().lower()
        if rtype not in ("daily", "weekend", "postmortem"):
            raise ValueError(f"Unsupported report_type: {report_type!r}")
        clean_title = _clean_text(title, 140)
        if not clean_title:
            raise ValueError("Review title must be non-empty")
        clean_body = str(content_md or "").strip()
        if not clean_body:
            raise ValueError("Review content_md must be non-empty")
        clean_summary = _clean_text(summary or clean_body, 280)
        key = review_key or _stable_key("review", dt, rtype, clean_title)
        ts = created_at or _now_iso_bjt()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO intel_audit_reviews (
                    review_key, report_date, report_type, title, summary, content_md, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(review_key) DO UPDATE SET
                    title = excluded.title,
                    summary = excluded.summary,
                    content_md = excluded.content_md,
                    source = excluded.source
                """,
                (key, dt, rtype, clean_title, clean_summary, clean_body, source, ts),
            )
        return key

    def _collect_cninfo_if_configured(
        self,
        dt: str,
        *,
        timeout: float,
        shadow_db: Optional[Path],
        lake_dir: Optional[Path],
        cninfo_days: int,
        cninfo_fetcher: Optional[Callable[[Sequence[str], str, str], Sequence[Mapping[str, Any]]]],
    ) -> int:
        if shadow_db is None and lake_dir is None and cninfo_fetcher is None:
            return 0
        res = collect_cninfo_announcements(
            self.db_path, shadow_db=shadow_db, lake_dir=lake_dir,
            days=cninfo_days, end_date=dt, timeout=timeout, fetcher=cninfo_fetcher,
        )
        return int(res.get("items_upserted") or 0)

    def collect_all(
        self,
        trade_date: Optional[str] = None,
        *,
        timeout: float = 8.0,
        shadow_db: Optional[Path] = None,
        lake_dir: Optional[Path] = None,
        cninfo_days: int = 14,
        cctv_fetcher: Optional[Callable[[str, float], Sequence[Mapping[str, Any]]]] = None,
        macro_fetcher: Optional[Callable[[str, float], Dict[str, Any]]] = None,
        indices_fetcher: Optional[Callable[[str, float], str]] = None,
        breadth_fetcher: Optional[Callable[[], Sequence[Mapping[str, Any]]]] = None,
        cninfo_fetcher: Optional[Callable[[Sequence[str], str, str], Sequence[Mapping[str, Any]]]] = None,
        lhb_fetcher: Optional[Callable[[str], Any]] = None,
        margin_fetcher: Optional[Callable[[str], Any]] = None,
        extras: bool = False,
    ) -> IntelCollectionResult:
        """Collect CCTV briefings, macro flashes, indices, breadth, and CNINFO announcements idempotently."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        n_cctv = self.collect_cctv(dt, timeout=timeout, fetcher=cctv_fetcher)  # CHANGED
        macro_items = collect_macro_flashes(dt, timeout=timeout, fetcher=macro_fetcher)
        indices = fetch_tencent_indices(timeout=timeout, fetcher=indices_fetcher)
        breadth = collect_market_breadth(dt, items_fetcher=breadth_fetcher, timeout=timeout)

        n_macro = self.upsert_macro_flashes(macro_items, trade_date=dt)
        if indices or breadth.get("total", 0) > 0:
            self.upsert_market_pulse(dt, indices=indices, breadth=breadth)
        n_cninfo = self._collect_cninfo_if_configured(
            dt, timeout=timeout, shadow_db=shadow_db, lake_dir=lake_dir,
            cninfo_days=cninfo_days, cninfo_fetcher=cninfo_fetcher,
        )
        n_lhb, n_margin = self._collect_extras_if_enabled(
            dt, timeout=timeout, extras=extras, lhb_fetcher=lhb_fetcher, margin_fetcher=margin_fetcher,
        )
        has_any = any((n_cctv, macro_items, indices, breadth.get("total", 0) > 0, n_cninfo > 0, n_lhb > 0, n_margin > 0))  # CHANGED
        return IntelCollectionResult(
            trade_date=dt, news_briefing_count=n_cctv, macro_flashes_count=n_macro,
            indices_count=len(indices), breadth_total=int(breadth.get("total") or 0),
            offline_fallback=not has_any, cninfo_announcements_count=n_cninfo,
            lhb_count=n_lhb, margin_count=n_margin,
        )

    def _collect_extras_if_enabled(
        self, dt: str, *, timeout: float, extras: bool,
        lhb_fetcher: Optional[Callable[[str], Any]],
        margin_fetcher: Optional[Callable[[str], Any]],
    ) -> Tuple[int, int]:
        """Run free LHB + margin collection only when explicitly enabled or injected."""
        if not (extras or lhb_fetcher is not None or margin_fetcher is not None):
            return 0, 0
        res = self.collect_market_extras(dt, timeout=timeout, lhb_fetcher=lhb_fetcher, margin_fetcher=margin_fetcher)
        return int(res["lhb"].get("rows") or 0), int(res["margin"].get("rows") or 0)

    def poll_wscn_lives_incremental(
        self,
        trade_date: Optional[str] = None,
        *,
        timeout: float = 8.0,
        limit: int = 20,
        macro_fetcher: Optional[Callable[[str, float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Poll WallstreetCN real-time flashes incrementally; report net-new insertions for dashboard refresh."""
        dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
        try:
            items = collect_macro_flashes(
                dt, timeout=timeout, limit=limit, fetcher=macro_fetcher, raise_on_total_outage=True,
            )
        except Exception as exc:
            logger.warning("WallstreetCN live poll failed (backoff 300s): %s", exc)
            return {"ok": False, "added": 0, "changed": False, "next_delay_sec": 300.0, "offline_fallback": True}
        if not items:
            return {"ok": True, "added": 0, "changed": False, "next_delay_sec": 120.0, "offline_fallback": True}
        with closing(self._connect()) as conn:
            before = int(conn.execute("SELECT COUNT(*) FROM intel_macro_flashes").fetchone()[0])
        seen = self.upsert_macro_flashes(items, trade_date=dt)
        with closing(self._connect()) as conn:
            after = int(conn.execute("SELECT COUNT(*) FROM intel_macro_flashes").fetchone()[0])
        added = max(0, after - before)
        return {
            "ok": True,
            "fetched": seen,
            "added": added,
            "changed": added > 0,
            "next_delay_sec": 120.0,
            "offline_fallback": False,
        }


def _fetch_postmortem_inputs(
    conn: sqlite3.Connection, dt: str
) -> Tuple[List[sqlite3.Row], List[sqlite3.Row], int]:
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    nav_rows = (
        conn.execute(
            # Benchmarks (cash / passive_null) and MISSING_PRICE rows must never lead a
            # performance leaderboard: they are not tradable alpha.
            "SELECT track, arm_id, total_equity, daily_return, cum_return, total_fees "
            "FROM shadow_daily_nav WHERE trade_date = ? "
            "AND arm_id NOT IN ('cash', 'passive_null') "
            "AND COALESCE(settle_quality, 'CLEAN') != 'MISSING_PRICE' "
            "ORDER BY cum_return DESC",
            (dt,),
        ).fetchall()
        if "shadow_daily_nav" in tables
        else []
    )
    closed_rows = (
        conn.execute(
            "SELECT trade_id, track, arm_id, symbol, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl "
            "FROM shadow_realized_trades WHERE trade_date = ? ORDER BY trade_id ASC",
            (dt,),
        ).fetchall()
        if "shadow_realized_trades" in tables
        else []
    )
    orders_cnt = (
        int(conn.execute("SELECT COUNT(*) FROM shadow_orders WHERE trade_date = ? AND status = 'FILLED'", (dt,)).fetchone()[0])
        if "shadow_orders" in tables
        else 0
    )
    return nav_rows, closed_rows, orders_cnt


def _attribute_closed_rows(
    closed_rows: Sequence[sqlite3.Row], dt: str
) -> Tuple[Dict[str, int], float, float, List[Dict[str, Any]]]:
    attr_counts = {"LOGIC_WIN": 0, "LUCKY_WIN": 0, "GOOD_LOSS": 0, "LOGIC_FAIL": 0}
    total_net_pnl = 0.0
    total_fees = 0.0
    pm_rows: List[Dict[str, Any]] = []
    for row in closed_rows:
        net_pnl = float(row["net_pnl"] or 0.0)
        total_net_pnl += net_pnl
        total_fees += float(row["fee"] or 0.0) + float(row["dividend_tax"] or 0.0)
        basis = float(row["entry_avg_cost"] or 0.0) * max(1, int(row["qty"] or 0))
        tag = "LOGIC_WIN" if net_pnl > 0 else "LOGIC_FAIL"
        attr_counts[tag] += 1
        pm_rows.append(
            {
                "postmortem_key": _stable_key("shadow_pm", dt, row["trade_id"]),
                "trade_id": int(row["trade_id"]),
                "bot_id": f"{row['track']}:{row['arm_id']}",
                "symbol": str(row["symbol"]),
                "pnl_pct": round((net_pnl / basis) if basis > 0 else 0.0, 6),
                "attr_tag": tag,
                "rule_reason": "PROFIT_REALIZED" if net_pnl > 0 else "REALIZED_LOSS",
            }
        )
    return attr_counts, total_net_pnl, total_fees, pm_rows


def _persist_postmortem_rows(
    store: IntelStore, dt: str, pm_rows: Sequence[Mapping[str, Any]], title: str, summary: str, content_md: str
) -> str:
    now_ts = _now_iso_bjt()
    with closing(store._connect()) as conn, conn:
        for pm in pm_rows:
            conn.execute(
                """
                INSERT INTO intel_trade_postmortems (
                    postmortem_key, trade_id, bot_id, symbol, holding_days, pnl_pct, attr_tag, rule_reason, created_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(postmortem_key) DO UPDATE SET pnl_pct = excluded.pnl_pct, attr_tag = excluded.attr_tag
                """,
                (pm["postmortem_key"], pm["trade_id"], pm["bot_id"], pm["symbol"], pm["pnl_pct"], pm["attr_tag"], pm["rule_reason"], now_ts),
            )
    return store.upsert_audit_review(
        report_date=dt, report_type="daily", title=title, summary=summary,
        content_md=content_md, source="TapeLock", review_key=_stable_key("daily_postmortem", dt),
    )


def build_daily_postmortem_summary(
    db_path: Path,
    trade_date: str,
    *,
    persist: bool = True,
) -> Dict[str, Any]:
    """Build deterministic post-close trade attribution & daily audit review from ShadowLedger SQLite."""
    dt = normalize_date_str(trade_date)
    store = IntelStore(db_path)
    with closing(store._connect()) as conn:
        nav_rows, closed_rows, orders_cnt = _fetch_postmortem_inputs(conn, dt)
    attr_counts, total_net_pnl, total_fees, pm_rows = _attribute_closed_rows(closed_rows, dt)

    top_bot = f"{nav_rows[0]['track']}:{nav_rows[0]['arm_id']} ({float(nav_rows[0]['cum_return']):+.2%})" if nav_rows else "暂无净值"
    summary = f"{dt} 结算 {len(nav_rows)} 账户 | 成交委托 {orders_cnt} 笔 | 已平仓 {len(closed_rows)} 笔 (净盈亏 ¥{total_net_pnl:+,.2f}) | 领跑 {top_bot}"
    content_md = "\n".join([
        f"## {dt} 盘后结算与归因简报",
        f"- 结算账户数: {len(nav_rows)} 个",
        f"- 当日成交委托: {orders_cnt} 笔",
        f"- 当日平仓笔数: {len(closed_rows)} 笔 (净盈亏 ¥{total_net_pnl:+,.2f}, 交易费用 ¥{total_fees:,.2f})",
        f"- 领跑账户: {top_bot}",
        f"- 归因统计: 逻辑盈利 {attr_counts['LOGIC_WIN']} | 运气盈利 {attr_counts['LUCKY_WIN']} | 合规止损 {attr_counts['GOOD_LOSS']} | 逻辑失效 {attr_counts['LOGIC_FAIL']}",
    ])
    title = f"【每日盘后复盘 {dt}】"
    review_key = _persist_postmortem_rows(store, dt, pm_rows, title, summary, content_md) if persist else ""
    return {
        "trade_date": dt, "review_key": review_key, "title": title, "summary": summary, "content_md": content_md,
        "settled_arms": len(nav_rows), "filled_orders": orders_cnt, "closed_trades": len(closed_rows),
        "net_pnl": round(total_net_pnl, 2), "attr_counts": attr_counts,
    }


def _load_weekend_review_stats(
    conn: sqlite3.Connection, dt: str
) -> Tuple[List[sqlite3.Row], List[sqlite3.Row], List[sqlite3.Row]]:
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    navs = (
        conn.execute(
            "SELECT n.track, n.arm_id, n.cum_return, n.total_equity FROM shadow_daily_nav n "
            "JOIN (SELECT track, arm_id, MAX(trade_date) AS mdt FROM shadow_daily_nav WHERE trade_date <= ? GROUP BY track, arm_id) m "
            "ON m.track = n.track AND m.arm_id = n.arm_id AND m.mdt = n.trade_date "
            "WHERE n.arm_id NOT IN ('cash', 'passive_null') "
            "AND COALESCE(n.settle_quality, 'CLEAN') != 'MISSING_PRICE' "
            "ORDER BY n.cum_return DESC",
            (dt,),
        ).fetchall()
        if "shadow_daily_nav" in tables
        else []
    )
    closed = (
        conn.execute(
            "SELECT track, arm_id, symbol, net_pnl FROM shadow_realized_trades "
            "WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT 30",
            (dt,),
        ).fetchall()
        if "shadow_realized_trades" in tables
        else []
    )
    pbs = (
        conn.execute(
            "SELECT track, arm_id, model_name, latest_playbook_version, latest_playbook_md "
            "FROM migrated_bots WHERE latest_playbook_version > 0 ORDER BY track ASC, arm_id ASC"
        ).fetchall()
        if "migrated_bots" in tables
        else []
    )
    return navs, closed, pbs


def _build_weekend_minutes_body(
    dt: str, navs: Sequence[sqlite3.Row], closed: Sequence[sqlite3.Row], pbs: Sequence[sqlite3.Row]
) -> Tuple[str, str]:
    wins = sum(1 for r in closed if float(r["net_pnl"] or 0.0) > 0)
    total_net = sum(float(r["net_pnl"] or 0.0) for r in closed)
    lead = f"{navs[0]['track']}:{navs[0]['arm_id']} ({float(navs[0]['cum_return']):+.2%})" if navs else "暂无净值"
    lines = [
        f"## {dt} 周末复盘会纪要",
        f"- 参评策略账户: {len(navs)} 个 | 当前领跑: {lead}",
        f"- 近期平仓统计: {len(closed)} 笔 (胜率 {wins}/{max(1, len(closed))} | 净盈亏 ¥{total_net:+,.2f})",
        f"- 已归档策略心法: {len(pbs)} 份最新心法版本",
        "",
        "### 各账户心法要点",
    ]
    for p in pbs:
        snippet = _clean_text(p["latest_playbook_md"], 120) or "延续严格纪律执行"
        lines.append(f"- {p['track']}:{p['arm_id']} ({p['model_name']}, v{int(p['latest_playbook_version'])}): {snippet}")
    summary = f"{dt} 周末复盘会 | 领跑 {lead} | 近期平仓 {len(closed)} 笔 (净盈亏 ¥{total_net:+,.2f}) | 心法归档 {len(pbs)} 份"
    return summary, "\n".join(lines)


def build_weekend_review_summary(
    db_path: Path,
    trade_date: str,
    *,
    persist: bool = True,
) -> Dict[str, Any]:
    """Build scheduled weekend strategy review meeting minutes (周末复盘会) and bot playbook digest."""
    dt = normalize_date_str(trade_date)
    store = IntelStore(db_path)
    with closing(store._connect()) as conn:
        navs, closed, pbs = _load_weekend_review_stats(conn, dt)
    summary, content_md = _build_weekend_minutes_body(dt, navs, closed, pbs)
    title = f"【周末复盘会 {dt}】"
    review_key = ""
    if persist:
        review_key = store.upsert_audit_review(
            report_date=dt, report_type="weekend", title=title, summary=summary,
            content_md=content_md, source="TapeLock", review_key=_stable_key("weekend_review", dt),
        )
    return {
        "trade_date": dt, "review_key": review_key, "title": title, "summary": summary,
        "content_md": content_md, "arms_count": len(navs), "playbooks_count": len(pbs),
    }


def _safe_json_loads(raw: Any, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except Exception:
        return default


def _group_rows_by_trade_date(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        dt = str(row.get("trade_date") or "")
        if dt:
            grouped.setdefault(dt, []).append(dict(row))
    dates = sorted(grouped.keys(), reverse=True)
    return dates, {d: grouped[d] for d in dates}


def _row_to_briefing_dict(r: sqlite3.Row) -> Dict[str, Any]:
    return {
        "trade_date": str(r["trade_date"]),
        "published_at": str(r["published_at"]),
        "source": str(r["source"]),
        "title": str(r["title"]),
        "summary": str(r["summary"]),
        "sectors": list(_safe_json_loads(r["sectors_json"], [])),
        "sentiment": str(r["sentiment"]),
    }


def _read_intel_briefings_ro(
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14,
    cutoff_date: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_news_briefing" not in tables:
        return [], [], {}
    cutoff = cutoff_date or "9999-12-31"
    rows = conn.execute(
        "SELECT trade_date, published_at, source, title, summary, sectors_json, sentiment "
        "FROM intel_news_briefing WHERE trade_date <= ? AND trade_date IN ("
        "SELECT DISTINCT trade_date FROM intel_news_briefing WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?"
        ") ORDER BY trade_date DESC, published_at DESC",
        (cutoff, cutoff, max_dates),
    ).fetchall()
    all_items = [_row_to_briefing_dict(r) for r in rows]
    dates, by_date = _group_rows_by_trade_date(all_items)
    return all_items[:lim], dates, by_date


def _row_to_flash_dict(r: sqlite3.Row) -> Dict[str, Any]:
    return {
        "trade_date": str(r["trade_date"]),
        "published_at": str(r["published_at"]),
        "channel": str(r["channel"]),
        "source": str(r["source"]),
        "score": int(r["score"]),
        "title": str(r["title"]),
        "summary": str(r["summary"]),
    }


def _read_intel_flashes_ro(
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14,
    cutoff_date: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_macro_flashes" not in tables:
        return [], [], {}
    cutoff = cutoff_date or "9999-12-31"
    rows = conn.execute(
        "SELECT trade_date, published_at, channel, source, score, title, summary "
        "FROM intel_macro_flashes WHERE trade_date <= ? AND trade_date IN ("
        "SELECT DISTINCT trade_date FROM intel_macro_flashes WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?"
        ") ORDER BY trade_date DESC, published_at DESC",
        (cutoff, cutoff, max_dates),
    ).fetchall()
    all_items = [_row_to_flash_dict(r) for r in rows]
    dates, by_date = _group_rows_by_trade_date(all_items)
    return all_items[:lim], dates, by_date


def _row_to_pulse_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "trade_date": str(row["trade_date"]),
        "indices": list(_safe_json_loads(row["indices_json"], [])),
        "total": int(row["total"]),
        "advancers": int(row["advancers"]),
        "decliners": int(row["decliners"]),
        "flat": int(row["flat"]),
        "limit_up": int(row["limit_up"]),
        "limit_down": int(row["limit_down"]),
        "sentiment": dict(_safe_json_loads(row["sentiment_json"], {})),
        "updated_at": str(row["updated_at"]),
    }


def _read_intel_pulses_ro(
    conn: sqlite3.Connection, tables: set[str], trade_date: Optional[str], max_dates: int = 14
) -> Tuple[Dict[str, Any], List[str], Dict[str, Dict[str, Any]]]:
    if "intel_market_pulse" not in tables:
        return {}, [], {}
    rows = (
        conn.execute(
            "SELECT * FROM intel_market_pulse WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?",
            (trade_date, max_dates),
        ).fetchall()
        if trade_date
        else conn.execute("SELECT * FROM intel_market_pulse ORDER BY trade_date DESC LIMIT ?", (max_dates,)).fetchall()
    )
    if not rows:
        return {}, [], {}
    pulses = [_row_to_pulse_dict(r) for r in rows]
    dates = [p["trade_date"] for p in pulses]
    by_date = {p["trade_date"]: p for p in pulses}
    return pulses[0], dates, by_date


def _read_intel_reviews_ro(
    conn: sqlite3.Connection, tables: set[str], lim: int, cutoff_date: Optional[str] = None
) -> List[Dict[str, Any]]:
    if "intel_audit_reviews" not in tables:
        return []
    rows = conn.execute(
        "SELECT review_key, report_date, report_type, title, summary, content_md, source, created_at "
        "FROM intel_audit_reviews WHERE report_date <= ? ORDER BY report_date DESC, created_at DESC LIMIT ?",
        (cutoff_date or "9999-12-31", lim),
    ).fetchall()
    return [
        {"review_key": str(r["review_key"]), "trade_date": str(r["report_date"]), "date": str(r["report_date"]), "published_at": str(r["report_date"]),
         "report_type": str(r["report_type"]), "title": str(r["title"]), "summary": str(r["summary"]),
         "content_md": str(r["content_md"] or r["summary"] or ""), "source": str(r["source"]), "created_at": str(r["created_at"])}
        for r in rows
    ]


def _read_bot_playbooks_ro(conn: sqlite3.Connection, tables: set[str]) -> List[Dict[str, Any]]:
    if "migrated_bots" not in tables:
        return []
    rows = conn.execute(
        "SELECT track, arm_id, model_name, thinking_level, status, latest_playbook_version, latest_playbook_md, updated_at "
        "FROM migrated_bots ORDER BY track ASC, arm_id ASC"
    ).fetchall()
    return [
        {
            "track": str(r["track"]),
            "arm_id": str(r["arm_id"]),
            "book_key": f"{r['track']}:{r['arm_id']}",
            "model_name": str(r["model_name"]),
            "thinking_level": str(r["thinking_level"]),
            "status": str(r["status"]),
            "version": int(r["latest_playbook_version"] or 0),
            "content_md": str(r["latest_playbook_md"] or ""),
            "updated_at": str(r["updated_at"] or ""),
        }
        for r in rows
        if int(r["latest_playbook_version"] or 0) > 0 or str(r["latest_playbook_md"] or "").strip()
    ]


def _load_checkpoint_org_ids(checkpoint_path: Optional[Path]) -> Dict[str, str]:
    if checkpoint_path is None:
        return {}
    conn = _connect_ro(checkpoint_path)
    if conn is None:
        return {}
    try:
        with closing(conn):
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "cninfo_org_ids" not in tables:
                return {}
            rows = conn.execute("SELECT symbol, org_id FROM cninfo_org_ids").fetchall()
            return {
                str(r["symbol"]).strip(): str(r["org_id"]).strip()
                for r in rows
                if r["symbol"] and r["org_id"]
            }
    except sqlite3.Error:
        return {}


class _InMemoryOrgIdStore:
    """Lightweight read-only-preloaded orgId adapter compatible with tapelock.lake CNINFO helpers."""

    def __init__(self, checkpoint_path: Optional[Path] = None) -> None:
        self._org_ids: Dict[str, str] = _load_checkpoint_org_ids(checkpoint_path)

    def get_org_id(self, symbol: str) -> Optional[str]:
        return self._org_ids.get(str(symbol).strip())

    def save_org_id(self, symbol: str, org_id: str) -> None:
        sym, oid = str(symbol).strip(), str(org_id).strip()
        if sym and oid:
            self._org_ids[sym] = oid

    def save_org_ids(self, mapping: Mapping[str, str]) -> None:
        for sym, oid in mapping.items():
            self.save_org_id(sym, oid)


def _normalize_mb_code_or_none(raw: Any) -> Optional[str]:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        canon = normalize_main_board_symbol(txt)
    except ValueError:
        return None
    return canon if is_main_board_stock(canon) else None


_SHADOW_SYMBOL_SQL: Tuple[Tuple[str, str], ...] = (
    ("shadow_positions", "SELECT DISTINCT symbol FROM shadow_positions WHERE qty > 0"),
    ("shadow_orders", "SELECT DISTINCT symbol FROM (SELECT symbol FROM shadow_orders ORDER BY order_id DESC LIMIT 300)"),
    ("shadow_realized_trades", "SELECT DISTINCT symbol FROM (SELECT symbol FROM shadow_realized_trades ORDER BY trade_id DESC LIMIT 300)"),
)


def _query_shadow_symbols(shadow_db: Optional[Path]) -> List[str]:
    conn = _connect_ro(shadow_db)
    if conn is None:
        return []
    found: List[str] = []
    try:
        with closing(conn):
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tbl, sql in _SHADOW_SYMBOL_SQL:
                if tbl in tables:
                    found.extend(str(r[0]) for r in conn.execute(sql).fetchall() if r[0])
    except sqlite3.Error:
        return []
    return found


def _discover_active_cninfo_symbols(
    shadow_db: Optional[Path],
    explicit_symbols: Optional[Sequence[str]] = None,
) -> List[str]:
    raw_syms = [*(explicit_symbols or ()), *_query_shadow_symbols(shadow_db)]
    codes = {canon for raw in raw_syms if (canon := _normalize_mb_code_or_none(raw)) is not None}
    return sorted(codes)


def _fetch_dim_instrument_rows(lake_dir: Path) -> Sequence[Tuple[Any, ...]]:
    pq_path = lake_dir / "dim_instrument.parquet"
    duck_path = lake_dir / "ashare_lake.duckdb"
    if not (pq_path.exists() or duck_path.exists()):
        return ()
    con = duckdb.connect(":memory:") if pq_path.exists() else duckdb.connect(str(duck_path), read_only=True)
    try:
        src = "read_parquet(?)" if pq_path.exists() else "dim_instrument"
        params = [str(pq_path)] if pq_path.exists() else []
        cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}", params).fetchall()}
        if not {"code", "code_name"} <= cols:
            return ()
        return con.execute(f"SELECT code, code_name FROM {src}", params).fetchall()
    except Exception:
        return ()
    finally:
        con.close()


def _load_cninfo_symbol_names(lake_dir: Optional[Path]) -> Dict[str, str]:
    if lake_dir is None:
        return {}
    names: Dict[str, str] = {}
    for code, cname in _fetch_dim_instrument_rows(Path(lake_dir)):
        c_str, n_str = str(code or "").strip(), str(cname or "").strip()
        if c_str and n_str:
            names[c_str] = n_str
            names[c_str.split(".")[-1]] = n_str
    return names


def _read_calendar_from_con(con: duckdb.DuckDBPyConnection, src: str, params: Sequence[Any]) -> List[str]:
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}", list(params)).fetchall()}
    dt_col = "calendar_date" if "calendar_date" in cols else "trade_date"
    rows = con.execute(
        f"SELECT CAST({dt_col} AS VARCHAR) FROM {src} WHERE is_trading_day = 1 ORDER BY 1", list(params)
    ).fetchall()
    return [str(r[0])[:10] for r in rows if r[0]]


def _query_lake_calendar_dates(lake_dir: Optional[Path]) -> List[str]:
    if lake_dir is None:
        return []
    ldir = Path(lake_dir)
    cal_pq, duck_p = ldir / "dim_calendar.parquet", ldir / "ashare_lake.duckdb"
    if not (cal_pq.exists() or duck_p.exists()):
        return []
    con = duckdb.connect(":memory:") if cal_pq.exists() else duckdb.connect(str(duck_p), read_only=True)
    try:
        src, params = ("read_parquet(?)", [str(cal_pq)]) if cal_pq.exists() else ("dim_calendar", [])
        return _read_calendar_from_con(con, src, params)
    except Exception:
        return []
    finally:
        con.close()


def _build_cninfo_trading_dates(lake_dir: Optional[Path], start_dt: str, end_dt: str) -> List[str]:
    lake_dates = _query_lake_calendar_dates(lake_dir)
    if lake_dates:
        return lake_dates
    cur = datetime.strptime(start_dt, "%Y-%m-%d").date() - timedelta(days=20)
    end_d = datetime.strptime(end_dt, "%Y-%m-%d").date() + timedelta(days=20)
    out: List[str] = []
    while cur <= end_d:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _resolve_cninfo_row_name(row: Mapping[str, Any], code: str, name_map: Mapping[str, str]) -> str:
    for val in (row.get("stock_name"), name_map.get(code), name_map.get(code.split(".")[-1])):
        if val:
            return str(val)
    return ""


def _row_to_cninfo_entry(
    row: Mapping[str, Any], start_dt: str, end_dt: str, name_map: Mapping[str, str]
) -> Optional[Dict[str, Any]]:
    ann_dt = str(row.get("ann_date") or "")[:10]
    code = _normalize_mb_code_or_none(row.get("code"))
    title = _clean_text(row.get("title"), 240)
    if not (ann_dt and start_dt <= ann_dt <= end_dt and code and title):
        return None
    eff = str(row.get("effective_trade_date") or "")[:10]
    eff_clean = "" if eff.lower() in ("none", "nan", "nat") else eff
    return {
        "announcement_id": str(row.get("announcement_id") or "").strip(),
        "code": code,
        "stock_name": _resolve_cninfo_row_name(row, code, name_map),
        "ann_date": ann_dt,
        "effective_trade_date": eff_clean,
        "event_type": row.get("event_type"),
        "direction": row.get("direction"),
        "title": title,
        "adjunct_url": str(row.get("adjunct_url") or ""),
    }


def _df_to_cninfo_dicts(
    df: pd.DataFrame, start_dt: str, end_dt: str, name_map: Mapping[str, str]
) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    return [
        entry
        for row in df.to_dict("records")
        if (entry := _row_to_cninfo_entry(row, start_dt, end_dt, name_map)) is not None
    ]


def _read_fact_cninfo_rows(
    ldir: Path, active_symbols: Sequence[str], start_dt: str, end_dt: str, name_map: Mapping[str, str]
) -> List[Dict[str, Any]]:
    years = {start_dt[:4], end_dt[:4]}
    files = [p for p in sorted((ldir / "fact_cninfo_events").glob("year=*/*.parquet")) if any(f"year={y}" in str(p) for y in years)]
    if not files:
        return []
    out: List[Dict[str, Any]] = []
    con = duckdb.connect(":memory:")
    try:
        for p in files:
            sql = (
                "SELECT * FROM read_parquet(?) WHERE code IN (SELECT unnest(?)) AND CAST(ann_date AS VARCHAR) >= ? AND CAST(ann_date AS VARCHAR) <= ?"
                if active_symbols
                else "SELECT * FROM read_parquet(?) WHERE CAST(ann_date AS VARCHAR) >= ? AND CAST(ann_date AS VARCHAR) <= ? LIMIT 500"
            )
            params: List[Any] = [str(p), list(active_symbols), start_dt, end_dt] if active_symbols else [str(p), start_dt, end_dt]
            out.extend(_df_to_cninfo_dicts(con.execute(sql, params).df(), start_dt, end_dt, name_map))
    except Exception:
        pass
    finally:
        con.close()
    return out


def _read_staging_cninfo_rows(
    ldir: Path, active_symbols: Sequence[str], start_dt: str, end_dt: str, name_map: Mapping[str, str]
) -> List[Dict[str, Any]]:
    staging_dir = ldir / "_staging" / "cninfo_events"
    if not staging_dir.exists():
        return []
    paths = (
        [staging_dir / f"{code}.parquet" for code in active_symbols if (staging_dir / f"{code}.parquet").exists()]
        if active_symbols
        else sorted(staging_dir.glob("*.parquet"))[:200]
    )
    out: List[Dict[str, Any]] = []
    for p in paths:
        try:
            out.extend(_df_to_cninfo_dicts(pd.read_parquet(p), start_dt, end_dt, name_map))
        except Exception:
            continue
    return out


def _read_lake_cninfo_rows(
    lake_dir: Optional[Path],
    active_symbols: Sequence[str],
    start_dt: str,
    end_dt: str,
    name_map: Mapping[str, str],
) -> List[Dict[str, Any]]:
    if lake_dir is None:
        return []
    ldir = Path(lake_dir)
    if not ldir.exists():
        return []
    raw_items = [
        *_read_fact_cninfo_rows(ldir, active_symbols, start_dt, end_dt, name_map),
        *_read_staging_cninfo_rows(ldir, active_symbols, start_dt, end_dt, name_map),
    ]
    deduped: Dict[str, Dict[str, Any]] = {}
    for r in raw_items:
        deduped.setdefault(r["announcement_id"] or f"{r['code']}|{r['ann_date']}|{r['title']}", r)
    return list(deduped.values())


CNINFO_LIVE_DEADLINE_SECONDS = 90.0
CNINFO_LIVE_BREAKER_THRESHOLD = 3


def _fetch_cninfo_session_rows(
    http_session: requests.Session,
    active_symbols: Sequence[str],
    org_store: _InMemoryOrgIdStore,
    trading_dates: List[str],
    start_dt: str,
    end_dt: str,
    max_pages: int,
    name_map: Mapping[str, str],
    *,
    timeout: float = 8.0,
    deadline_seconds: float = CNINFO_LIVE_DEADLINE_SECONDS,
    breaker_threshold: int = CNINFO_LIVE_BREAKER_THRESHOLD,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    deadline = time.monotonic() + max(0.1, float(deadline_seconds))
    consecutive_timeouts = 0
    _preload_cninfo_org_ids(http_session, org_store)
    for code in active_symbols:
        if time.monotonic() > deadline:
            errors.append(f"DEADLINE_EXCEEDED:{deadline_seconds}s")
            break
        try:
            df = _fetch_symbol_cninfo_events(
                http_session, code, org_store, trading_dates,
                max_pages=max_pages, is_forward=True, se_date=f"{start_dt}~{end_dt}",
            )
            rows.extend(_df_to_cninfo_dicts(df, start_dt, end_dt, name_map))
            consecutive_timeouts = 0
        except (requests.Timeout, TimeoutError) as exc:
            consecutive_timeouts += 1
            errors.append(f"{code}:timeout:{exc}")
            if consecutive_timeouts >= max(1, int(breaker_threshold)):
                errors.append(f"CIRCUIT_BREAKER_OPEN:cninfo_live_timeouts={consecutive_timeouts}")
                break
        except Exception as exc:
            logger.warning("CNINFO live fetch failed for %s: %s", code, exc)
            errors.append(f"{code}:{exc}")
    return rows, errors


def _fetch_live_cninfo_rows(
    active_symbols: Sequence[str],
    start_dt: str,
    end_dt: str,
    lake_dir: Optional[Path],
    name_map: Mapping[str, str],
    *,
    max_pages: int = 3,
    session: Optional[requests.Session] = None,
    fetcher: Optional[Callable[[Sequence[str], str, str], Sequence[Mapping[str, Any]]]] = None,
    timeout: float = 8.0,
    deadline_seconds: float = CNINFO_LIVE_DEADLINE_SECONDS,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    if not active_symbols:
        return [], []
    if fetcher is not None:
        try:
            return _df_to_cninfo_dicts(pd.DataFrame(list(fetcher(active_symbols, start_dt, end_dt) or ())), start_dt, end_dt, name_map), []
        except Exception as exc:
            logger.warning("Custom CNINFO fetcher failed: %s", exc)
            return [], [f"custom:{exc}"]
    org_store = _InMemoryOrgIdStore((Path(lake_dir) / "ingest_checkpoint.sqlite") if lake_dir is not None else None)
    trading_dates = _build_cninfo_trading_dates(lake_dir, start_dt, end_dt)
    http_session = session or requests.Session()
    if session is None:
        http_session.headers.update(CNINFO_HEADERS)
    try:
        return _fetch_cninfo_session_rows(
            http_session, active_symbols, org_store, trading_dates, start_dt, end_dt, max_pages, name_map,
            timeout=timeout, deadline_seconds=deadline_seconds,
        )
    finally:
        if session is None:
            http_session.close()


def collect_cninfo_announcements(
    intel_db: Path,
    *,
    shadow_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    days: int = 14,
    end_date: Optional[str] = None,
    symbols: Optional[Sequence[str]] = None,
    timeout: float = 8.0,
    max_pages: int = 3,
    deadline_seconds: float = CNINFO_LIVE_DEADLINE_SECONDS,
    session: Optional[requests.Session] = None,
    fetcher: Optional[Callable[[Sequence[str], str, str], Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Discover active Main-Board symbols and collect recent CNINFO announcements into intel_db."""
    n_days = max(0, int(days))
    end_dt = normalize_date_str(end_date) if end_date else _today_bjt()
    store = IntelStore(Path(intel_db))
    if n_days == 0:
        return {
            "start_date": end_dt, "end_date": end_dt, "days": 0,
            "symbols_count": 0, "disk_rows": 0, "live_rows": 0, "items_upserted": 0, "errors": [],
        }
    start_dt = (datetime.strptime(end_dt, "%Y-%m-%d").date() - timedelta(days=n_days - 1)).isoformat()
    active_symbols = _discover_active_cninfo_symbols(shadow_db, symbols)
    name_map = _load_cninfo_symbol_names(lake_dir)
    disk_rows = _read_lake_cninfo_rows(lake_dir, active_symbols, start_dt, end_dt, name_map)
    live_rows, errors = _fetch_live_cninfo_rows(
        active_symbols, start_dt, end_dt, lake_dir, name_map,
        max_pages=max_pages, session=session, fetcher=fetcher,
        timeout=timeout, deadline_seconds=deadline_seconds,
    )
    merged_by_id: Dict[str, Dict[str, Any]] = {}
    for item in [*disk_rows, *live_rows]:
        key = item.get("announcement_id") or _stable_key("cninfo", item.get("code"), item.get("ann_date"), item.get("title"))
        merged_by_id[key] = item
    upserted = store.upsert_cninfo_announcements(list(merged_by_id.values()))
    return {
        "start_date": start_dt,
        "end_date": end_dt,
        "days": n_days,
        "symbols_count": len(active_symbols),
        "disk_rows": len(disk_rows),
        "live_rows": len(live_rows),
        "items_upserted": upserted,
        "errors": errors,
    }


def _row_to_cninfo_dict(r: sqlite3.Row) -> Dict[str, Any]:
    code = str(r["code"])
    _, code6 = parse_main_board_code(code) if "." in code else ("", code)
    ann_dt = str(r["ann_date"])
    title = str(r["title"])
    ev_type, dir_val, ev_lbl, dir_lbl, is_l1 = classify_cninfo_announcement(
        title, event_type=r["event_type"], direction=r["direction"]
    )
    return {
        "announcement_id": str(r["announcement_id"]),
        "code": code,
        "symbol": code,
        "code_6": code6,
        "stock_name": str(r["stock_name"] or ""),
        "name": str(r["stock_name"] or ""),
        "ann_date": ann_dt,
        "effective_trade_date": str(r["effective_trade_date"] or ""),
        "trade_date": ann_dt,
        "published_at": ann_dt,
        "event_type": ev_type,
        "event_label": ev_lbl,
        "direction": dir_val,
        "direction_label": dir_lbl,
        "is_l1": is_l1,
        "title": title,
        "adjunct_url": str(r["adjunct_url"] or ""),
        "source": "CNINFO",
        "fetched_at": str(r["fetched_at"] or ""),
    }


def _read_intel_cninfo_ro(
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14,
    cutoff_date: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_cninfo_announcements" not in tables:
        return [], [], {}
    cutoff = cutoff_date or "9999-12-31"
    rows = conn.execute(
        "SELECT announcement_id, code, stock_name, ann_date, effective_trade_date, "
        "event_type, direction, title, adjunct_url, fetched_at "
        "FROM intel_cninfo_announcements WHERE ann_date <= ? AND ann_date IN ("
        "SELECT DISTINCT ann_date FROM intel_cninfo_announcements WHERE ann_date <= ? ORDER BY ann_date DESC LIMIT ?"
        ") ORDER BY ann_date DESC, ABS(direction) DESC, code ASC, announcement_id DESC",
        (cutoff, cutoff, max_dates),
    ).fetchall()
    all_items = [_row_to_cninfo_dict(r) for r in rows]
    dates, by_date = _group_rows_by_trade_date(all_items)
    return all_items[:lim], dates, by_date


def _read_cctv_status_ro(
    conn: sqlite3.Connection, tables: set[str], trade_date: Optional[str], news_dates: Sequence[str]
) -> Dict[str, Any]:
    if "intel_source_status" not in tables:
        return {}
    row = None
    if trade_date:
        row = conn.execute(
            "SELECT trade_date, status, item_count, error, attempted_at FROM intel_source_status WHERE source = 'cctv' AND trade_date = ?",
            (trade_date,),
        ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT trade_date, status, item_count, error, attempted_at FROM intel_source_status WHERE source = 'cctv' ORDER BY attempted_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return {}
    return {
        "trade_date": str(row["trade_date"]),
        "status": str(row["status"]),
        "item_count": int(row["item_count"]),
        "error": str(row["error"]),
        "attempted_at": str(row["attempted_at"]),
        "last_success_date": str(news_dates[0]) if news_dates else "",
    }


# ---------------------------------------------------------------------------
# Wave 7B: lake market-structure analytics (regime compass, sector strength,
# limit-up ladder, portfolio risk xray) and free LHB / margin intel collectors.
# ---------------------------------------------------------------------------

LIMIT_UP_PCT_THRESHOLD = 0.098
_EARNINGS_MONTHS = frozenset({1, 4, 7, 10})
_LHB_COLUMN_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("code", ("代码", "code", "symbol", "股票代码")),
    ("stock_name", ("名称", "stock_name", "name", "股票名称")),
    ("reason", ("上榜原因", "解读", "reason", "上榜原因说明")),
    ("net_buy_amt", ("净买额", "龙虎榜净买额", "net_buy_amt")),
    ("buy_amt", ("买入额", "龙虎榜买入额", "buy_amt")),
    ("sell_amt", ("卖出额", "龙虎榜卖出额", "sell_amt")),
)
_MARGIN_COLUMN_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("margin_balance", ("融资余额", "margin_balance", "rzye")),
    ("margin_buy", ("融资买入额", "margin_buy", "rzmre")),
    ("short_balance", ("融券余额", "short_balance", "rqye")),
    ("total_balance", ("融资融券余额", "total_balance", "rzrqye")),
)


def _query_lake_daily_frame(
    con: duckdb.DuckDBPyConnection, lake_path: Path, start_date: Optional[str], end_date: Optional[str]
) -> pd.DataFrame:
    tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
    if "fact_daily_bfq" in tables:
        src = "fact_daily_bfq"
    else:
        part_dir = lake_path / "fact_daily_bfq"
        if not list(part_dir.glob("year=*/*.parquet")):
            return pd.DataFrame()
        src = f"read_parquet('{(part_dir / 'year=*' / '*.parquet').as_posix()}', hive_partitioning=true)"
    where: List[str] = []
    params: List[Any] = []
    if start_date:
        where.append("LEFT(CAST(trade_date AS VARCHAR), 10) >= ?")
        params.append(normalize_date_str(start_date))
    if end_date:
        where.append("LEFT(CAST(trade_date AS VARCHAR), 10) <= ?")
        params.append(normalize_date_str(end_date))
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    df = con.execute(f"SELECT * FROM {src}{clause} ORDER BY code, trade_date", params).df()
    if df.empty:
        return df
    df["code"] = df["code"].astype(str).str.strip().str.lower()
    df["trade_date"] = df["trade_date"].astype(str).str.slice(0, 10)
    return df


def load_lake_daily_frame(
    lake_dir: Optional[Path], *, start_date: Optional[str] = None, end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Read-only Main Board daily bars from DuckDB/Parquet lake; empty frame on any failure."""
    if lake_dir is None:
        return pd.DataFrame()
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        return pd.DataFrame()
    try:
        duck_path = lake_path / "ashare_lake.duckdb"
        con = duckdb.connect(str(duck_path), read_only=True) if duck_path.exists() else duckdb.connect(":memory:")
    except Exception as exc:
        logger.warning("Lake open failed for %s: %s", lake_path, exc)
        return pd.DataFrame()
    try:
        return _query_lake_daily_frame(con, lake_path, start_date, end_date)
    except Exception as exc:
        logger.warning("Lake daily query failed for %s: %s", lake_path, exc)
        return pd.DataFrame()
    finally:
        con.close()


def load_lake_instrument_frame(lake_dir: Optional[Path]) -> pd.DataFrame:
    """Read dim_instrument (code, code_name/name, optional industry) read-only; empty on failure."""
    if lake_dir is None:
        return pd.DataFrame()
    path = Path(lake_dir) / "dim_instrument.parquet"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        logger.warning("dim_instrument read failed: %s", exc)
        return pd.DataFrame()
    if "code" in df.columns:
        df["code"] = df["code"].astype(str).str.strip().str.lower()
    return df


def load_lake_industry_map(
    lake_dir: Optional[Path], *, daily_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Best-effort code -> industry label from daily bars or dim_instrument."""
    frame = daily_df if daily_df is not None else load_lake_instrument_frame(lake_dir)
    if frame is None or frame.empty or "industry" not in frame.columns or "code" not in frame.columns:
        return {}
    out: Dict[str, str] = {}
    for code, ind in zip(frame["code"].astype(str).str.lower(), frame["industry"].astype(str)):
        label = str(ind).strip()
        if label and label.lower() not in ("nan", "none"):
            out.setdefault(code, label)
    return out


def _clip_unit(val: float) -> float:
    return float(max(-1.0, min(1.0, val)))


def _prep_regime_frame(daily_df: pd.DataFrame, trade_date: Optional[str]) -> pd.DataFrame:
    df = daily_df.copy()
    df["code"] = df["code"].astype(str).str.strip().str.lower()
    df["trade_date"] = df["trade_date"].astype(str).str.slice(0, 10)
    if trade_date:
        df = df[df["trade_date"] <= normalize_date_str(trade_date)]
    for col in ("close", "preclose", "amount", "turn", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "close" not in df.columns:
        return pd.DataFrame()
    if "pct_chg" in df.columns:
        df["pct"] = pd.to_numeric(df["pct_chg"], errors="coerce") / 100.0
    elif "preclose" in df.columns:
        denom = df["preclose"].where(df["preclose"] > 0)
        df["pct"] = (df["close"] / denom - 1.0).fillna(0.0)
    else:
        df["pct"] = df.groupby("code")["close"].pct_change().fillna(0.0)
    return df.dropna(subset=["close"]).sort_values(["code", "trade_date"])


def _bucket_spread_5d(df: pd.DataFrame, metric_col: str, top_frac: float = 0.3) -> float:
    if metric_col not in df.columns or df.empty:
        return 0.0
    dates = sorted(df["trade_date"].unique())
    if len(dates) < 2:
        return 0.0
    liq = df.groupby("code")[metric_col].mean().dropna()
    if len(liq) < 4:
        return 0.0
    k = max(1, int(len(liq) * top_frac))
    ordered = liq.sort_values(ascending=False)
    sub = df[df["trade_date"].isin(dates[-5:])]
    high = float(sub[sub["code"].isin(ordered.index[:k])]["pct"].mean())
    low = float(sub[sub["code"].isin(ordered.index[-k:])]["pct"].mean())
    if math.isnan(high) or math.isnan(low):
        return 0.0
    return high - low


def _limit_up_stats(df: pd.DataFrame) -> Dict[str, float]:
    work = df[["code", "trade_date", "pct"]].sort_values(["code", "trade_date"]).copy()
    work["limit_up"] = work["pct"] >= LIMIT_UP_PCT_THRESHOLD
    work["next_pct"] = work.groupby("code")["pct"].shift(-1)
    work["next_limit_up"] = work.groupby("code")["limit_up"].shift(-1)
    dates = sorted(work["trade_date"].unique())
    latest = work[work["trade_date"] == dates[-1]]
    events = work[work["limit_up"] & work["next_pct"].notna()]
    premium = float(events["next_pct"].mean()) if len(events) else 0.0
    cont = float(events["next_limit_up"].eq(True).mean()) if len(events) else 0.0
    return {
        "limit_up_count": int(latest["limit_up"].sum()),
        "limit_up_next_day_premium": premium,
        "limit_up_continuation_rate": cont,
    }


def _turnover_percentile_60d(df: pd.DataFrame) -> float:
    if "amount" not in df.columns:
        return 0.5
    daily = df.groupby("trade_date")["amount"].sum().sort_index().tail(60)
    if len(daily) < 2:
        return 0.5
    vals = daily.to_numpy(dtype=np.float64)
    return float((vals <= vals[-1]).mean())


def _regime_score(dims: Mapping[str, float]) -> float:
    parts = (
        _clip_unit(float(dims.get("size_spread_5d", 0.0)) / 0.02),
        _clip_unit(float(dims.get("turnover_spread_5d", 0.0)) / 0.02),
        _clip_unit((float(dims.get("limit_up_continuation_rate", 0.0)) - 0.3) / 0.4),
        _clip_unit((float(dims.get("market_turnover_pct_60d", 0.5)) - 0.5) * 2.0),
    )
    return float(sum(parts) / len(parts))


def compute_market_regime_compass(
    daily_df: pd.DataFrame, trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic 4-dim Main Board style compass: size spread, turn/vol spread, limit-up
    continuation premium, and market turnover 60d percentile (no lookahead past trade_date)."""
    dt = normalize_date_str(trade_date) if trade_date else ""
    empty = {"trade_date": dt, "regime": "UNKNOWN", "score": 0.0, "favorable": False,
             "dimensions": {}, "notes": ["EMPTY_DAILY_FRAME"]}
    if daily_df is None or daily_df.empty:
        return empty
    df = _prep_regime_frame(daily_df, trade_date)
    if df.empty:
        return empty
    dims = {
        "size_spread_5d": _bucket_spread_5d(df, "amount"),
        "turnover_spread_5d": _bucket_spread_5d(df, "turn" if "turn" in df.columns else "volume"),
        **_limit_up_stats(df),
        "market_turnover_pct_60d": _turnover_percentile_60d(df),
    }
    score = round(_regime_score(dims), 4)
    regime = "RISK_ON" if score >= 0.2 else ("RISK_OFF" if score <= -0.2 else "MIXED")
    return {
        "trade_date": dt or str(df["trade_date"].max()),
        "regime": regime,
        "score": score,
        "favorable": regime == "RISK_ON",
        "dimensions": {k: round(float(v), 6) for k, v in dims.items()},
        "notes": [],
    }


def _attach_sector_labels(
    df: pd.DataFrame, industry_map: Optional[Mapping[str, str]]
) -> pd.DataFrame:
    col = df["industry"].astype(str).str.strip() if "industry" in df.columns else pd.Series("", index=df.index)
    mapped = df["code"].map(lambda c: str((industry_map or {}).get(str(c)) or ""))
    df["sector"] = col.where(col != "", mapped.where(mapped != "", "未分类"))
    return df


def _limit_up_ladder(df: pd.DataFrame) -> Dict[str, Any]:
    work = df[["code", "trade_date", "pct"]].sort_values(["code", "trade_date"]).copy()
    work["lu"] = work["pct"] >= LIMIT_UP_PCT_THRESHOLD
    streaks: List[int] = []
    prev_code, run = None, 0
    for code, is_lu in zip(work["code"], work["lu"]):
        if code != prev_code:
            prev_code, run = code, 0
        run = run + 1 if is_lu else 0
        streaks.append(run)
    work["streak"] = streaks
    dates = sorted(work["trade_date"].unique())
    cur = work[work["trade_date"] == dates[-1]]
    prev = work[work["trade_date"] == dates[-2]] if len(dates) >= 2 else work.iloc[0:0]
    one, two = int((cur["streak"] == 1).sum()), int((cur["streak"] == 2).sum())
    three = int((cur["streak"] >= 3).sum())
    prev_one, prev_two = int((prev["streak"] == 1).sum()), int((prev["streak"] == 2).sum())
    return {
        "limit_up_count": one + two + three, "one_board": one, "two_board": two,
        "three_plus_board": three,
        "promotion_1_to_2_rate": round(two / prev_one, 4) if prev_one else None,
        "promotion_2_to_3_rate": round(three / prev_two, 4) if prev_two else None,
        "max_consecutive_boards": int(work["streak"].max()) if len(work) else 0,
    }


def _sector_row_ret_5d(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values(["code", "trade_date"]).copy()
    work["ret_5_raw"] = work.groupby("code")["pct"].transform(
        lambda s: (1.0 + s).rolling(5, min_periods=1).apply(np.prod, raw=True) - 1.0
    )
    latest_date = str(work["trade_date"].max())
    latest = work[work["trade_date"] == latest_date]
    agg = latest.groupby("sector").agg(
        ret_5d=("ret_5_raw", "mean"),
        limit_up_count=("pct", lambda s: int((s >= LIMIT_UP_PCT_THRESHOLD).sum())),
        member_count=("code", "nunique"),
    ).reset_index()
    agg = agg.sort_values(["ret_5d", "sector"], ascending=[False, True]).reset_index(drop=True)
    agg["rank"] = range(1, len(agg) + 1)
    return agg


def compute_sector_strength(
    daily_df: pd.DataFrame, trade_date: Optional[str] = None,
    *, industry_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Daily Main Board sector relative strength, limit-up clustering, and 1->2->3 board ladder."""
    dt = normalize_date_str(trade_date) if trade_date else ""
    empty = {"trade_date": dt, "sectors": [], "limit_up_ladder": {}, "notes": ["EMPTY_DAILY_FRAME"]}
    if daily_df is None or daily_df.empty:
        return empty
    df = _prep_regime_frame(daily_df, trade_date)
    if df.empty:
        return empty
    df = _attach_sector_labels(df, industry_map)
    agg = _sector_row_ret_5d(df)
    sectors = [
        {"sector": str(r["sector"]), "rank": int(r["rank"]), "ret_5d": round(float(r["ret_5d"]), 6),
         "limit_up_count": int(r["limit_up_count"]), "member_count": int(r["member_count"])}
        for _, r in agg.iterrows()
    ]
    return {
        "trade_date": dt or str(df["trade_date"].max()),
        "sectors": sectors,
        "limit_up_ladder": _limit_up_ladder(df),
        "notes": [] if sectors and sectors[0]["sector"] != "未分类" else ["INDUSTRY_UNAVAILABLE"],
    }


def _minefield_hits(titles: Sequence[str], needles: Sequence[str]) -> int:
    return sum(1 for t in titles if any(k in t for k in needles))


def compute_report_season_minefield(trade_date: Optional[str], cninfo_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Flag Jan/Apr/Jul/Oct earnings windows and consecutive-loss / ST risk clusters."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    month = int(dt[5:7]) if len(dt) >= 7 else 0
    titles = [str(r.get("title") or "") for r in (cninfo_rows or ())]
    loss_n = _minefield_hits(titles, ("续亏", "连续亏损", "预亏", "首亏", "累计亏损"))
    st_n = _minefield_hits(titles, ("ST", "退市风险", "风险警示"))
    earnings_window = month in _EARNINGS_MONTHS
    warnings: List[str] = []
    if earnings_window:
        warnings.append(f"EARNINGS_WINDOW: {month:02d} 月为业绩预告/年报季报密集披露窗口，注意爆雷风险")
    if loss_n:
        warnings.append(f"CONSECUTIVE_LOSS_CLUSTER: {loss_n} 条亏损类公告")
    if st_n:
        warnings.append(f"ST_RISK_CLUSTER: {st_n} 条 ST/退市风险公告")
    return {"trade_date": dt, "earnings_window": earnings_window,
            "consecutive_loss_count": loss_n, "st_risk_count": st_n,
            "warnings": warnings, "gating": False}


def _returns_matrix(closes: pd.DataFrame) -> pd.DataFrame:
    return closes.pct_change().replace([np.inf, -np.inf], np.nan)


def _beta_vs_market(port_ret: pd.Series, mkt_ret: pd.Series) -> Optional[float]:
    joined = pd.concat([port_ret, mkt_ret], axis=1).dropna()
    if len(joined) < 5:
        return None
    var = float(joined.iloc[:, 1].var(ddof=0))
    if var <= 1e-12:
        return None
    cov = float(np.cov(joined.iloc[:, 0], joined.iloc[:, 1], ddof=0)[0, 1])
    return round(cov / var, 4)


def _avg_pairwise_corr(returns: pd.DataFrame) -> Optional[float]:
    if returns.shape[1] < 2:
        return None
    corr = returns.corr(min_periods=8).to_numpy(dtype=np.float64)
    iu = np.triu_indices_from(corr, k=1)
    vals = corr[iu]
    vals = vals[np.isfinite(vals)]
    return round(float(vals.mean()), 4) if vals.size else None


def _industry_concentration(norm: Mapping[str, float], ind_map: Mapping[str, str]) -> Dict[str, Any]:
    by_sector: Dict[str, float] = {}
    for sym, w in norm.items():
        sec = ind_map.get(sym, "未分类")
        by_sector[sec] = by_sector.get(sec, 0.0) + w
    top = max(by_sector.items(), key=lambda kv: kv[1])
    return {
        "top_sector": top[0], "top_weight_pct": round(top[1] * 100.0, 2),
        "hhi": round(sum(v * v for v in by_sector.values()), 4),
        "by_sector": {k: round(v * 100.0, 2) for k, v in sorted(by_sector.items(), key=lambda kv: -kv[1])},
    }


def _portfolio_beta(rets: pd.DataFrame, norm: Mapping[str, float], held: Sequence[str]) -> Optional[float]:
    if not held:
        return None
    port_ret = sum(rets[c].fillna(0.0) * norm[c] for c in held)
    return _beta_vs_market(port_ret, rets.mean(axis=1))


def _normalize_weight_map(positions: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, raw in (positions or {}).items():
        val = float(raw if raw is not None else 0.0)
        if val > 0.0:
            out[str(key)] = val
    return out


def _risk_lake_corr_beta(
    norm: Mapping[str, float], lake_dir: Optional[Path], dt: str,
) -> Optional[Dict[str, Any]]:
    start = (datetime.fromisoformat(dt) - timedelta(days=90)).date().isoformat()
    daily = load_lake_daily_frame(lake_dir, start_date=start, end_date=dt)
    if daily.empty:
        return None
    closes = daily.pivot_table(index="trade_date", columns="code", values="close", aggfunc="last").tail(30)
    rets = _returns_matrix(closes)
    held = [c for c in norm if c in rets.columns]
    return {
        "avg_pairwise_corr_20d": _avg_pairwise_corr(rets[held]),
        "portfolio_beta_vs_mainboard": _portfolio_beta(rets, norm, held),
        "sample_sessions": int(len(rets)),
    }


def compute_portfolio_risk_xray(
    positions: Mapping[str, float], lake_dir: Optional[Path], trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only hidden factor concentration: industry %, avg pairwise 20d corr, beta vs Main Board."""
    base: Dict[str, Any] = {"available": False, "gating": False,
                             "note": "Informational read-only telemetry; never blocks orders."}
    weights = _normalize_weight_map(positions)
    if not weights:
        return {**base, "reason": "NO_POSITIONS"}
    total = sum(weights.values())
    norm = {k: v / total for k, v in weights.items()}
    out: Dict[str, Any] = {
        **base, "industry_concentration": _industry_concentration(norm, load_lake_industry_map(lake_dir)),
        "avg_pairwise_corr_20d": None, "portfolio_beta_vs_mainboard": None,
    }
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    metrics = _risk_lake_corr_beta(norm, lake_dir, dt)
    if metrics is None:
        return {**out, "reason": "NO_LAKE_DATA"}
    return {**out, **metrics, "available": True}


# ---------------------------------------------------------------------------
# Wave 7B: free Dragon-Tiger List (龙虎榜) and margin balance (两融余额) intel.
# ---------------------------------------------------------------------------

def _bounded_akshare(fn_name: str, kwargs: Mapping[str, Any], timeout: float) -> pd.DataFrame:
    """Run an AkShare frame fetcher in the bounded executor (caller handles failures)."""
    def _run() -> pd.DataFrame:
        import akshare as ak  # local import keeps boot fast & optional
        fn = getattr(ak, fn_name, None)
        if fn is None:
            return pd.DataFrame()
        out = fn(**dict(kwargs))
        return out if isinstance(out, pd.DataFrame) else pd.DataFrame()

    fut = _akshare_executor().submit(_run)
    try:
        return fut.result(timeout=max(0.1, float(timeout)))
    except concurrent.futures.TimeoutError:
        fut.cancel()
        raise


def _pick_alias(row: Mapping[str, Any], aliases: Sequence[str]) -> Any:
    for key in aliases:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _finite_float_or_none(raw: Any) -> Optional[float]:
    val = _to_finite_float(raw)
    return None if val is None else float(val)


def _normalize_lhb_rows(raw: Any, day: str) -> List[Dict[str, Any]]:
    records = raw.to_dict("records") if isinstance(raw, pd.DataFrame) else list(raw or [])
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        raw_code = _pick_alias(rec, _LHB_COLUMN_ALIASES[0][1])
        try:
            code = normalize_main_board_symbol(str(raw_code))
        except ValueError:
            continue
        reason = _clean_text(_pick_alias(rec, _LHB_COLUMN_ALIASES[2][1]), 80)
        out[(code, reason)] = {
            "trade_date": day, "code": code,
            "stock_name": _clean_text(_pick_alias(rec, _LHB_COLUMN_ALIASES[1][1]), 40),
            "reason": reason,
            "net_buy_amt": _finite_float_or_none(_pick_alias(rec, _LHB_COLUMN_ALIASES[3][1])),
            "buy_amt": _finite_float_or_none(_pick_alias(rec, _LHB_COLUMN_ALIASES[4][1])),
            "sell_amt": _finite_float_or_none(_pick_alias(rec, _LHB_COLUMN_ALIASES[5][1])),
        }
    return list(out.values())


def fetch_lhb_daily(dt: str, *, timeout: float = 8.0, fetcher: Optional[Callable[[str], Any]] = None) -> List[Dict[str, Any]]:
    """Free 龙虎榜 rows for dt; bounded-timeout AkShare with graceful [] fallback."""
    day = normalize_date_str(dt)
    try:
        if fetcher is not None:
            raw = fetcher(day)
        else:
            raw = _bounded_akshare(
                "stock_lhb_detail_em",
                {"start_date": day.replace("-", ""), "end_date": day.replace("-", "")}, timeout,
            )
    except Exception as exc:
        logger.warning("LHB fetch unavailable for %s: %s", day, exc)
        return []
    return _normalize_lhb_rows(raw, day)


def _margin_exchange_rows(raw: Any, day: str, exchange: str) -> List[Dict[str, Any]]:
    records = raw.to_dict("records") if isinstance(raw, pd.DataFrame) else list(raw or [])
    out: List[Dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        row = {"trade_date": day, "exchange": exchange}
        for field, aliases in _MARGIN_COLUMN_ALIASES:
            row[field] = _finite_float_or_none(_pick_alias(rec, aliases))
        if any(row[f] is not None for f, _ in _MARGIN_COLUMN_ALIASES):
            out.append(row)
    return out


def _default_margin_rows(day: str, timeout: float) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    compact = day.replace("-", "")
    for exchange, fn_name, kwargs in (
        ("sse", "stock_margin_sse", {"start_date": compact, "end_date": compact}),
        ("szse", "stock_margin_szse", {"date": compact}),
    ):
        try:
            df = _bounded_akshare(fn_name, kwargs, timeout)
            rows.extend(_margin_exchange_rows(df, day, exchange))
        except Exception as exc:
            logger.warning("Margin balance %s fetch unavailable for %s: %s", exchange.upper(), day, exc)
    return rows


def fetch_margin_balance(dt: str, *, timeout: float = 8.0, fetcher: Optional[Callable[[str], Any]] = None) -> List[Dict[str, Any]]:
    """Free 两融余额 rows for dt; bounded-timeout AkShare with graceful [] fallback."""
    day = normalize_date_str(dt)
    try:
        return _normalize_margin_rows(fetcher(day) if fetcher is not None else _default_margin_rows(day, timeout), day)
    except Exception as exc:
        logger.warning("Margin balance fetch unavailable for %s: %s", day, exc)
        return []


def _normalize_margin_rows(raw: Any, day: str) -> List[Dict[str, Any]]:
    records = raw.to_dict("records") if isinstance(raw, pd.DataFrame) else list(raw or [])
    rows: List[Dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        exchange = str(_pick_alias(rec, ("exchange", "交易所", "market")) or "all").strip().lower()
        row: Dict[str, Any] = {"trade_date": day, "exchange": exchange}
        for field, aliases in _MARGIN_COLUMN_ALIASES:
            row[field] = _finite_float_or_none(_pick_alias(rec, aliases))
        if any(row[f] is not None for f, _ in _MARGIN_COLUMN_ALIASES):
            rows.append(row)
    return rows


def _auction_quote_entry(sym: str, q: Any) -> Optional[Dict[str, Any]]:
    getter = q.get if isinstance(q, Mapping) else (lambda k, d=None: getattr(q, k, d))
    price = _finite_float_or_none(getter("price", None))
    prev_close = _finite_float_or_none(getter("prev_close", None))
    if price is None or price <= 0:
        return None
    gap = (price / prev_close - 1.0) if (prev_close and prev_close > 0) else None
    return {
        "symbol": sym, "price": price, "prev_close": prev_close,
        "open": _finite_float_or_none(getter("open", None)),
        "high": _finite_float_or_none(getter("high", None)),
        "low": _finite_float_or_none(getter("low", None)),
        "volume": _finite_float_or_none(getter("volume", None)),
        "amount": _finite_float_or_none(getter("amount", None)),
        "gap_pct": round(gap, 6) if gap is not None else None,
    }


def _gap_stats(entries: Sequence[Mapping[str, Any]], gaps: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(gaps, dtype=np.float64) if gaps else np.asarray([], dtype=np.float64)
    has = bool(arr.size)
    return {
        "quote_count": len(entries),
        "avg_gap_pct": round(float(arr.mean()), 6) if has else None,
        "median_gap_pct": round(float(np.median(arr)), 6) if has else None,
        "max_gap_pct": round(float(arr.max()), 6) if has else None,
        "gap_up_count": int((arr > 0).sum()) if has else 0,
        "gap_down_count": int((arr < 0).sum()) if has else 0,
        "total_volume": float(sum(float(e["volume"] or 0.0) for e in entries)),
    }


def build_auction_snapshot(quotes: Mapping[str, Any], trade_date: str, *, captured_at: str = "") -> Dict[str, Any]:
    """Compact 09:26 opening-auction snapshot payload: prices, gaps, and volume stats."""
    entries = [e for sym, q in sorted((quotes or {}).items()) if (e := _auction_quote_entry(str(sym), q)) is not None]
    gaps = [e["gap_pct"] for e in entries if e["gap_pct"] is not None]
    return {"trade_date": normalize_date_str(trade_date), "captured_at": captured_at,
            "quotes": entries, "stats": _gap_stats(entries, gaps)}


# ---------------------------------------------------------------------------
# Wave 7B: read-only snapshot helpers for the new tables.
# ---------------------------------------------------------------------------

def _read_latest_date_rows_ro(
    conn: sqlite3.Connection, tables: set, table: str, dt: Optional[str], lim: int,
    order_col: str = "net_buy_amt DESC",
) -> List[Dict[str, Any]]:
    if table not in tables:
        return []
    if dt:
        row = conn.execute(f"SELECT MAX(trade_date) AS d FROM {table} WHERE trade_date <= ?", (dt,)).fetchone()
    else:
        row = conn.execute(f"SELECT MAX(trade_date) AS d FROM {table}").fetchone()
    latest = str(row["d"]) if row is not None and row["d"] else ""
    if not latest:
        return []
    rows = conn.execute(
        f"SELECT * FROM {table} WHERE trade_date = ? ORDER BY {order_col} LIMIT ?", (latest, lim)
    ).fetchall()
    return [dict(r) for r in rows]


def _read_json_metric_ro(conn: sqlite3.Connection, tables: set, table: str, dt: Optional[str]) -> Dict[str, Any]:
    if table not in tables:
        return {}
    if dt:
        row = conn.execute(f"SELECT * FROM {table} WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT 1", (dt,)).fetchone()
    else:
        row = conn.execute(f"SELECT * FROM {table} ORDER BY trade_date DESC LIMIT 1").fetchone()
    if row is None:
        return {}
    payload = _safe_json_loads(dict(row).get("payload_json"), {})
    return payload if isinstance(payload, dict) and payload else dict(row)


def _read_auction_snapshot_ro(conn: sqlite3.Connection, tables: set, dt: Optional[str]) -> Dict[str, Any]:
    if "intel_auction_snapshots" not in tables:
        return {}
    if dt:
        row = conn.execute("SELECT * FROM intel_auction_snapshots WHERE trade_date = ?", (dt,)).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM intel_auction_snapshots WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT 1",
                (dt,),
            ).fetchone()
    else:
        row = conn.execute("SELECT * FROM intel_auction_snapshots ORDER BY trade_date DESC LIMIT 1").fetchone()
    if row is None:
        return {}
    return {
        "trade_date": str(row["trade_date"]), "captured_at": str(row["captured_at"]),
        "quotes": _safe_json_loads(row["quotes_json"], []),
        "stats": _safe_json_loads(row["stats_json"], {}),
    }


def _read_wave7b_extras_ro(
    conn: sqlite3.Connection, tables: set, trade_date: Optional[str], lim: int,
) -> Dict[str, Any]:
    return {
        "lhb_daily": _read_latest_date_rows_ro(conn, tables, "intel_lhb_daily", trade_date, lim),
        "margin_balance": _read_latest_date_rows_ro(conn, tables, "intel_margin_daily", trade_date, lim, "exchange ASC"),
        "market_regime": _read_json_metric_ro(conn, tables, "intel_regime_daily", trade_date),
        "sector_strength": _read_json_metric_ro(conn, tables, "intel_sector_strength", trade_date),
        "auction_snapshot": _read_auction_snapshot_ro(conn, tables, trade_date),
    }


def load_intel_snapshot(
    db_path: Optional[Path],
    *,
    trade_date: Optional[str] = None,
    limit: int = 20,
    max_dates: int = 14,
) -> Dict[str, Any]:
    """Strictly read-only loader for CCTV briefings, macro flashes, market pulse, CNINFO, reviews, and playbooks."""
    empty: Dict[str, Any] = {
        "connected": False, "news_briefing": [], "macro_flashes": [],
        "market_pulse": {}, "audit_reviews": [], "postmortems": [], "bot_playbooks": [],
        "cninfo_announcements": [], "cninfo_by_date": {}, "cninfo_dates": [],
        "news_by_date": {}, "news_dates": [], "cctv_status": {},
        "macro_by_date": {}, "macro_dates": [],
        "pulse_by_date": {}, "pulse_dates": [],
        "lhb_daily": [], "margin_balance": [], "market_regime": {},
        "sector_strength": {}, "auction_snapshot": {},
    }
    conn = _connect_ro(db_path)
    if conn is None:
        return empty
    try:
        with closing(conn):
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if not any(t.startswith("intel_") or t == "migrated_bots" for t in tables):
                return empty
            lim = max(1, int(limit))
            n_dates = max(1, int(max_dates))
            news_items, news_dates, news_by_date = _read_intel_briefings_ro(conn, tables, lim, n_dates, trade_date)
            macro_items, macro_dates, macro_by_date = _read_intel_flashes_ro(conn, tables, lim, n_dates, trade_date)
            latest_pulse, pulse_dates, pulse_by_date = _read_intel_pulses_ro(conn, tables, trade_date, n_dates)
            cninfo_items, cninfo_dates, cninfo_by_date = _read_intel_cninfo_ro(conn, tables, lim, n_dates, trade_date)
            cctv_status = _read_cctv_status_ro(conn, tables, trade_date, news_dates)
            pms = (
                [dict(r) for r in conn.execute("SELECT * FROM intel_trade_postmortems ORDER BY created_at DESC LIMIT ?", (lim,)).fetchall()]
                if "intel_trade_postmortems" in tables
                else []
            )
            return {
                "connected": True,
                "news_briefing": news_items,
                "macro_flashes": macro_items,
                "market_pulse": latest_pulse,
                "audit_reviews": _read_intel_reviews_ro(conn, tables, lim, trade_date),
                "postmortems": pms,
                "bot_playbooks": _read_bot_playbooks_ro(conn, tables),
                "cninfo_announcements": cninfo_items,
                "cninfo_by_date": cninfo_by_date,
                "cninfo_dates": cninfo_dates,
                "news_by_date": news_by_date,
                "news_dates": news_dates,
                "cctv_status": cctv_status,
                "macro_by_date": macro_by_date,
                "macro_dates": macro_dates,
                "pulse_by_date": pulse_by_date,
                "pulse_dates": pulse_dates,
                **_read_wave7b_extras_ro(conn, tables, trade_date, lim),
            }
    except sqlite3.Error:
        return empty
