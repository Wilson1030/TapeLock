"""Resilient live market intelligence, CCTV policy briefings, market breadth, and postmortem store."""

from __future__ import annotations

import concurrent.futures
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


def _connect_ro(db_path: Optional[Path]) -> Optional[sqlite3.Connection]:
    if db_path is None:
        return None
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        return None
    uri = f"{resolved.as_uri()}?mode=ro"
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


def _fetch_akshare_tx_rows(*, timeout: float = 8.0) -> List[Dict[str, Any]]:
    import akshare as ak  # type: ignore

    spot_tx = getattr(ak, "stock_zh_a_spot_tx", None)
    if spot_tx is None:
        return []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(spot_tx)
    try:
        df = fut.result(timeout=max(0.1, float(timeout)))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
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


def _cctv_title_matches_date(title: str, dt: str) -> bool:  # CHANGED
    date_pattern = r"(?<!\d)(\d{4})(?:-(\d{1,2})-(\d{1,2})|年\s*(\d{1,2})月\s*(\d{1,2})日|(\d{2})(\d{2}))(?!\d)"
    for match in re.finditer(date_pattern, title):
        year, month, day = (int(part) for part in match.groups() if part is not None)
        if f"{year:04d}-{month:02d}-{day:02d}" != dt:
            return False
    return True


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


def _fetch_channel_flashes(
    fn: Callable[[str, float], Dict[str, Any]], channel: str, url: str, timeout: float
) -> List[Any]:
    try:
        payload = fn(url, float(timeout)) or {}
        return list((payload.get("data") or {}).get("items") or ())
    except Exception as exc:
        logger.warning("Macro flash fetch failed (%s): %s", channel, exc)
        return []


def collect_macro_flashes(
    trade_date: Optional[str] = None,
    *,
    timeout: float = 8.0,
    limit: int = 20,
    fetcher: Optional[Callable[[str, float], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Collect public A-share & global macro flashes (zero Eastmoney push2) with offline fallback."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()

    def _http_json(url: str, req_timeout: float) -> Dict[str, Any]:
        resp = requests.get(url, timeout=req_timeout, headers={**_DEFAULT_HEADERS, "Accept": "application/json"})
        resp.raise_for_status()
        return resp.json()

    fn = fetcher or _http_json
    rows: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()
    for channel, url in (("a-stock", WSCN_A_STOCK_URL), ("global", WSCN_GLOBAL_URL)):
        for it in _fetch_channel_flashes(fn, channel, url, timeout):
            if not isinstance(it, Mapping):
                continue
            norm = _normalize_macro_flash(it, channel, dt)
            if norm is not None and norm["title"] not in seen_titles:
                seen_titles.add(norm["title"])
                rows.append(norm)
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
        has_any = any((n_cctv, macro_items, indices, breadth.get("total", 0) > 0, n_cninfo > 0))  # CHANGED
        return IntelCollectionResult(
            trade_date=dt, news_briefing_count=n_cctv, macro_flashes_count=n_macro,
            indices_count=len(indices), breadth_total=int(breadth.get("total") or 0),
            offline_fallback=not has_any, cninfo_announcements_count=n_cninfo,
        )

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
            items = collect_macro_flashes(dt, timeout=timeout, limit=limit, fetcher=macro_fetcher)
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
            "SELECT track, arm_id, total_equity, daily_return, cum_return, total_fees "
            "FROM shadow_daily_nav WHERE trade_date = ? ORDER BY cum_return DESC",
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
            "ON m.track = n.track AND m.arm_id = n.arm_id AND m.mdt = n.trade_date ORDER BY n.cum_return DESC",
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
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_news_briefing" not in tables:
        return [], [], {}
    rows = conn.execute(
        "SELECT trade_date, published_at, source, title, summary, sectors_json, sentiment "
        "FROM intel_news_briefing WHERE trade_date IN ("
        "SELECT DISTINCT trade_date FROM intel_news_briefing ORDER BY trade_date DESC LIMIT ?"
        ") ORDER BY trade_date DESC, published_at DESC",
        (max_dates,),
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
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_macro_flashes" not in tables:
        return [], [], {}
    rows = conn.execute(
        "SELECT trade_date, published_at, channel, source, score, title, summary "
        "FROM intel_macro_flashes WHERE trade_date IN ("
        "SELECT DISTINCT trade_date FROM intel_macro_flashes ORDER BY trade_date DESC LIMIT ?"
        ") ORDER BY trade_date DESC, published_at DESC",
        (max_dates,),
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


def _read_intel_reviews_ro(conn: sqlite3.Connection, tables: set[str], lim: int) -> List[Dict[str, Any]]:
    if "intel_audit_reviews" not in tables:
        return []
    rows = conn.execute(
        "SELECT review_key, report_date, report_type, title, summary, content_md, source, created_at "
        "FROM intel_audit_reviews ORDER BY report_date DESC, created_at DESC LIMIT ?", (lim,)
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


def _fetch_cninfo_session_rows(
    http_session: requests.Session,
    active_symbols: Sequence[str],
    org_store: _InMemoryOrgIdStore,
    trading_dates: List[str],
    start_dt: str,
    end_dt: str,
    max_pages: int,
    name_map: Mapping[str, str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    _preload_cninfo_org_ids(http_session, org_store)
    for code in active_symbols:
        try:
            df = _fetch_symbol_cninfo_events(
                http_session, code, org_store, trading_dates,
                max_pages=max_pages, is_forward=True, se_date=f"{start_dt}~{end_dt}",
            )
            rows.extend(_df_to_cninfo_dicts(df, start_dt, end_dt, name_map))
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
            http_session, active_symbols, org_store, trading_dates, start_dt, end_dt, max_pages, name_map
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
    conn: sqlite3.Connection, tables: set[str], lim: int, max_dates: int = 14
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, List[Dict[str, Any]]]]:
    if "intel_cninfo_announcements" not in tables:
        return [], [], {}
    rows = conn.execute(
        "SELECT announcement_id, code, stock_name, ann_date, effective_trade_date, "
        "event_type, direction, title, adjunct_url, fetched_at "
        "FROM intel_cninfo_announcements WHERE ann_date IN ("
        "SELECT DISTINCT ann_date FROM intel_cninfo_announcements ORDER BY ann_date DESC LIMIT ?"
        ") ORDER BY ann_date DESC, ABS(direction) DESC, code ASC, announcement_id DESC",
        (max_dates,),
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
            news_items, news_dates, news_by_date = _read_intel_briefings_ro(conn, tables, lim, n_dates)
            macro_items, macro_dates, macro_by_date = _read_intel_flashes_ro(conn, tables, lim, n_dates)
            latest_pulse, pulse_dates, pulse_by_date = _read_intel_pulses_ro(conn, tables, trade_date, n_dates)
            cninfo_items, cninfo_dates, cninfo_by_date = _read_intel_cninfo_ro(conn, tables, lim, n_dates)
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
                "audit_reviews": _read_intel_reviews_ro(conn, tables, lim),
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
            }
    except sqlite3.Error:
        return empty
