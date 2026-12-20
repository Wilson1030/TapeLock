"""TapeLock terminal dashboard generator and read-only state loader."""  # CHANGED

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, field
import base64  # CHANGED
import gzip  # CHANGED
from hashlib import sha256  # CHANGED
from datetime import date, datetime, time as dt_time, timedelta, timezone  # CHANGED
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import logging
import os
from itertools import groupby  # CHANGED
import math
from pathlib import Path
import re
import socket
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence

import duckdb

from tapelock.intel import classify_cninfo_announcement, cninfo_direction_label, cninfo_event_label, load_intel_snapshot
from tapelock.rules import get_regime_schedule, q2  # CHANGED

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _esc(val: Any) -> str:
    """Escape any value for safe HTML insertion and strip NUL bytes."""
    s = "" if val is None else str(val)
    return html.escape(s.replace("\x00", ""), quote=True)


def _markdown_inline(text: str) -> str:  # CHANGED
    def format_span(match: re.Match[str]) -> str:
        if match[1] is not None:
            return f"<code>{match[1]}</code>"
        tag, content = ("strong", match[2]) if match[2] is not None else ("em", match[3])
        return f"<{tag}>{_markdown_inline(content)}</{tag}>"

    return re.sub(r"`([^`]+)`|\*\*(?=\S)(.+?)(?<=\S)\*\*|\*(?!\*)(?=\S)([^*]+?)(?<=\S)\*(?!\*)", format_span, text)


def _markdown_cells(line: str) -> list[str]:  # CHANGED
    return [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]


def _markdown_table(lines: list[str], start: int, headers: list[str]) -> tuple[str, int]:  # CHANGED
    head = "".join(f'<th scope="col">{_markdown_inline(cell)}</th>' for cell in headers)
    rows = []
    i = start + 2
    while i < len(lines) and "|" in lines[i]:
        cells = _markdown_cells(lines[i])
        cells = (cells + [""] * len(headers))[:len(headers)]
        rows.append("<tr>" + "".join(f"<td>{_markdown_inline(cell)}</td>" for cell in cells) + "</tr>")
        i += 1
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>', i


def _markdown_line(line: str) -> tuple[str, str]:  # CHANGED
    text = line.strip()
    heading = re.fullmatch(r"(#{1,4})\s+(.+)", text)
    if heading:
        return f"h{len(heading[1])}", re.sub(r"\s+#+$", "", heading[2])
    if re.fullmatch(r"-{3,}", text):
        return "hr", ""
    marker = re.fullmatch(r"([-+*]|\d+\.|&gt;)\s*(.*)", text)
    if marker and (marker[1] == "&gt;" or text[len(marker[1]):len(marker[1]) + 1].isspace()):
        tag = "blockquote" if marker[1] == "&gt;" else "ol" if marker[1].endswith(".") else "ul"
        return tag, marker[2]
    return ("p", text) if text else ("", "")


def _markdown_fence(lines: list[str], start: int, length: int) -> tuple[str, int]:  # CHANGED
    end = start + 1
    while end < len(lines) and not re.fullmatch(r"`{%d,}" % length, lines[end].strip()):
        end += 1
    code = "\n".join(lines[start + 1:end]).replace("\n", "&#10;")
    return f"<pre><code>{code}</code></pre>", end + 1


def _markdown_blocks(lines: list[str]) -> list[tuple[str, str]]:  # CHANGED
    blocks = []
    i = 0
    while i < len(lines):
        fence = re.fullmatch(r"\s*(`{3,})[^`]*", lines[i])
        if fence:
            code, i = _markdown_fence(lines, i, len(fence[1]))
            blocks.append(("html", code))
            continue
        if "|" in lines[i] and i + 1 < len(lines):
            headers, divider = _markdown_cells(lines[i]), _markdown_cells(lines[i + 1])
            if len(headers) == len(divider) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in divider):
                table, i = _markdown_table(lines, i, headers)
                blocks.append(("html", table))
                continue
        blocks.append(_markdown_line(lines[i]))
        i += 1
    return blocks


def _markdown_group_html(tag: str, values: list[str]) -> str:  # CHANGED
    if not tag:
        return ""
    if tag == "html":
        return "".join(values)
    if tag == "hr":
        return "<hr>" * len(values)
    content = [_markdown_inline(value) for value in values]
    if tag in {"ul", "ol"}:
        return f"<{tag}>" + "".join(f"<li>{value}</li>" for value in content) + f"</{tag}>"
    if tag in {"p", "blockquote"}:
        return f"<{tag}>" + "<br>".join(content) + f"</{tag}>"
    return "".join(f"<{tag}>{value}</{tag}>" for value in content)


def _render_markdown(text: str) -> str:  # CHANGED
    """Render dashboard Markdown with escaped input and fixed HTML tags."""
    groups = groupby(_markdown_blocks(_esc(text).splitlines()), key=lambda item: item[0])
    return "".join(_markdown_group_html(tag, [value for _, value in group]) for tag, group in groups)


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively coerce NaN/Infinity/None-ish leaves into JSON-safe values.

    ``json.dumps(..., allow_nan=False)`` raises on float NaN/Inf, so any value coming from
    pandas/numpy (NaN in a NAV row, inf sigma) must be normalized before serialization.
    """
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json_value(v) for v in obj]
    try:
        import numpy as _np  # local import: numpy is optional at import time
        if isinstance(obj, _np.generic):
            return _sanitize_json_value(obj.item())
        if isinstance(obj, _np.ndarray):
            return [_sanitize_json_value(v) for v in obj.tolist()]
    except Exception:
        pass
    if isinstance(obj, Decimal):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    return obj


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline <script> embedding (blocks </script> breakout XSS)."""
    raw = json.dumps(_sanitize_json_value(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("\x00", "")
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def compute_beijing_market_phase(now_bjt: Optional[datetime] = None) -> str:
    """Return Simplified Chinese China A-share market phase pill for Beijing time."""
    dt = now_bjt.astimezone(BJT) if now_bjt is not None else datetime.now(BJT)
    from tapelock.scheduler import is_ashare_trading_day

    if not is_ashare_trading_day(dt.strftime("%Y-%m-%d")):
        return "已收盘"
    t = dt.time().replace(tzinfo=None)
    if t < dt_time(9, 30):
        return "开盘前"
    if dt_time(14, 35) <= t <= dt_time(14, 57):
        return "14:40 执行窗口"
    if (dt_time(9, 30) <= t <= dt_time(11, 30)) or (dt_time(13, 0) <= t < dt_time(15, 0)):
        return "交易中"
    return "已收盘"


def _is_trading_day_bjt(
    dt: datetime,
    trading_calendar: Optional[Mapping[str, Any]],
    override: Optional[bool],
) -> bool:
    if override is not None:
        return bool(override)
    cal = trading_calendar or {}
    today_str = dt.strftime("%Y-%m-%d")
    cal_min, cal_max = str(cal.get("min") or ""), str(cal.get("max") or "")
    if cal_min and cal_max and cal_min <= today_str <= cal_max:
        return today_str in {str(d) for d in (cal.get("open") or ())}
    from tapelock.scheduler import is_ashare_trading_day

    return is_ashare_trading_day(today_str)


def compute_next_trigger_window_zh(
    now_bjt: Optional[datetime] = None,
    trading_calendar: Optional[Mapping[str, Any]] = None,
    is_trading_day_override: Optional[bool] = None,
) -> str:
    """Return '当前交易日 14:40' on an open A-share trading day before 14:40 BJT, else '下个交易日 14:40'."""
    dt = now_bjt.astimezone(BJT) if now_bjt is not None else datetime.now(BJT)
    is_trading = _is_trading_day_bjt(dt, trading_calendar, is_trading_day_override)
    before_cutoff = (dt.hour, dt.minute) < (14, 40)
    return "当前交易日 14:40" if (is_trading and before_cutoff) else "下个交易日 14:40"


def _default_regime_eras() -> List[Dict[str, Any]]:
    seen = set()
    eras: List[Dict[str, Any]] = []
    for row in get_regime_schedule():
        key = (row["event_type"], row["effective_from"], row["effective_to"])
        if key in seen:
            continue
        seen.add(key)
        up, dn = row["limit_up_pct"], row["limit_down_pct"]
        band = "无涨跌幅限制" if up is None else f"+{int(round(up * 100))}% / {int(round(dn * 100))}%"
        eras.append(
            {
                "event_type": row["event_type"],
                "effective_from": row["effective_from"],
                "effective_to": row["effective_to"],
                "band": band,
                "notes": row["notes"],
            }
        )
    return eras


@dataclass
class DashboardState:
    """Read-only snapshot. Shadow books are keyed by track and arm_id in tracks and positions."""  # CHANGED

    generated_at: str
    trade_date: str
    market_phase: str
    preview_0845: Optional[Dict[str, Any]] = None
    action_card_1440: Optional[Dict[str, Any]] = None
    shadow_summary: Dict[str, Any] = field(default_factory=dict)
    trial_ledger: Dict[str, Any] = field(default_factory=dict)
    lake_stats: Dict[str, Any] = field(default_factory=dict)
    market_pulse: Dict[str, Any] = field(default_factory=dict)
    research: Dict[str, Any] = field(default_factory=dict)  # CHANGED: Optional news, filings and audit archive.
    strategy_funnel: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def _sqlite_ro_uri(resolved: Path) -> str:
    """Plain read-only URI. NEVER pin ``immutable=1`` on a live database.

    Production ``shadow.db`` runs in WAL mode; an ``immutable=1`` reader ignores the WAL and
    can return stale (or torn) snapshots while a writer is committing. ``mode=ro`` alone lets
    SQLite read WAL frames normally. Sidecar-free behaviour for static snapshots is a property
    of the snapshot itself (journal_mode=DELETE), not of the reader.
    """
    return f"{resolved.as_uri()}?mode=ro"


def _connect_sqlite_ro(db_path: Optional[Path]) -> Optional[sqlite3.Connection]:
    if db_path is None:
        return None
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        return None
    uri = _sqlite_ro_uri(resolved)
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_shadow_nav_rows(
    nav_rows: Sequence[sqlite3.Row],
) -> tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], int]:
    nav_series: Dict[str, List[Dict[str, Any]]] = {}
    latest_map: Dict[str, Dict[str, Any]] = {}
    dates_a = set()
    for r in nav_rows:
        key = f"{r['track']}:{r['arm_id']}"
        if str(r["track"]) == "A":  # CHANGED
            dates_a.add(str(r["trade_date"]))
        if r["settle_quality"] == "MISSING_PRICE":  # CHANGED: The ledger stores cash in the equity column for this status.
            continue
        nav_series.setdefault(key, []).append(
            {
                "trade_date": str(r["trade_date"]), "total_equity": float(r["total_equity"]),
                "daily_return": float(r["daily_return"]), "net_log_nav": float(r["net_log_nav"]),
                "cum_return": float(r["cum_return"]), "settle_quality": str(r["settle_quality"]),
            }
        )
        latest_map[key] = {
            "total_equity": float(r["total_equity"]),
            "cum_return": float(r["cum_return"]),
            "cash_balance": float(r["cash_balance"]),
            "market_value": float(r["market_value"]),  # CHANGED
        }
    return nav_series, latest_map, len(dates_a)


def _load_migrated_bot_names(conn: sqlite3.Connection) -> Dict[tuple[str, str], str]:
    tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='migrated_bots'"
    ).fetchone()
    if tbl is None:
        return {}
    rows = conn.execute("SELECT track, arm_id, model_name FROM migrated_bots").fetchall()
    out: Dict[tuple[str, str], str] = {}
    for r in rows:
        aid = str(r["arm_id"])
        model = str(r["model_name"] or "").strip()
        out[(str(r["track"]), aid)] = f"{aid} · {model}" if model and model != aid else aid
    return out


def _load_legacy_sell_only_flags(conn: sqlite3.Connection) -> set[tuple[str, str, str]]:
    tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='migrated_position_flags'"
    ).fetchone()
    if tbl is None:
        return set()
    rows = conn.execute(
        "SELECT track, arm_id, symbol FROM migrated_position_flags WHERE sell_only_legacy = 1"
    ).fetchall()
    return {(str(r["track"]), str(r["arm_id"]), str(r["symbol"])) for r in rows}


def _assemble_shadow_tracks(
    arms: Sequence[sqlite3.Row],
    latest_map: Mapping[str, Mapping[str, Any]],
    bot_names: Optional[Mapping[tuple[str, str], str]] = None,
) -> Dict[str, Any]:
    tracks: Dict[str, Any] = {"A": {}, "B": {}}
    names = bot_names or {}
    for ar in arms:
        t, aid = str(ar["track"]), str(ar["arm_id"])
        latest = latest_map.get(f"{t}:{aid}")
        live_cash = float(ar["cash_balance"])
        init_cash = float(ar["initial_cash"])
        init_eq_raw = float(dict(ar).get("initial_equity") or 0.0)  # CHANGED
        init_eq = init_eq_raw if init_eq_raw > 0.0 else init_cash
        entry: Dict[str, Any] = {
            "arm_role": str(ar["arm_role"]),
            "initial_cash": init_cash,
            "initial_equity": init_eq,
            "started_date": str(ar["started_date"]),  # CHANGED
            "live_cash": live_cash,
            "total_equity": latest["total_equity"] if latest else live_cash,
            "cum_return": latest["cum_return"] if latest else 0.0,
            "cash_balance": latest["cash_balance"] if latest else live_cash,
            "market_value": latest["market_value"] if latest else 0.0,  # CHANGED
            "position_pct": 0.0,
        }
        if (t, aid) in names:
            entry["name"] = names[(t, aid)]
        tracks.setdefault(t, {})[aid] = entry
    return tracks


def _pick(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return default


def _summarize_lots(
    lots: Sequence[sqlite3.Row], ref_dt: str
) -> tuple[int, float, float, str, int]:
    qty = sum(p["qty"] for p in lots)
    cost = sum(p["qty"] * float(p["cost_price"]) for p in lots)
    buy_date = min(p["buy_date"] for p in lots)
    sellable = sum(
        p["qty"] for p in lots
        if p["buy_date"] <= ref_dt and p["unlock_after_date"] < ref_dt
    )
    return qty, cost, cost / qty, buy_date, sellable


# CHANGED: Consolidate lots only within the same strategy and symbol.
def _build_position_item(
    key: tuple[str, str, str], lots: Sequence[sqlite3.Row], quote: tuple[Optional[float], Optional[str]],
    ref_dt: str, reasons: Mapping[tuple[str, str, str, str], set[str]],
) -> Dict[str, Any]:
    track, arm, sym = key
    close, price_date = quote
    qty, cost, avg_cost, buy_date, sellable = _summarize_lots(lots, ref_dt)
    rationale = sorted({r for p in lots for r in reasons.get((*key, p["buy_date"]), ())})
    held = max(0, (date.fromisoformat(ref_dt) - date.fromisoformat(buy_date)).days)
    has_live = close is not None
    return {
        "track": track, "arm_id": arm, "symbol": sym, "name": sym,
        "qty": qty, "sellable_qty": sellable, "avg_cost": avg_cost, "live_price": close,
        "market_value": float(q2(qty * q2(close))) if has_live else None,  # CHANGED
        "unrealized_pnl": float(q2(qty * q2(close) - q2(cost))) if has_live else None,  # CHANGED
        "unrealized_pct": close / avg_cost - 1 if has_live and avg_cost > 0 else None,
        "holding_days": held, "buy_date": buy_date, "entry_reason": " · ".join(rationale), "price_date": price_date,
    }


def _collect_buy_reasons(orders: Sequence[sqlite3.Row]) -> Dict[tuple[str, str, str, str], set[str]]:
    reasons: Dict[tuple[str, str, str, str], set[str]] = {}
    for order in orders:
        if order["side"] == "BUY" and order["filled_qty"] > 0 and order["reason"]:
            key = (order["track"], order["arm_id"], order["symbol"], order["trade_date"])
            reasons.setdefault(key, set()).add(order["reason"])
    return reasons


def _account_valuation(equity: float, initial: float) -> Dict[str, Any]:  # CHANGED
    equity, baseline = q2(equity), q2(initial)
    pnl = equity - baseline
    ret = pnl / baseline if baseline > 0 else None
    return {
        "total_equity": float(equity), "net_pnl": float(pnl),
        "cum_return": float(ret) if ret is not None else None,
        "return_pct": float(round(ret * 100, 2)) if ret is not None else None,
    }


def _update_book_mark(  # CHANGED
    book: Dict[str, Any], items: Sequence[Dict[str, Any]], settled_date: str, last_fill: str,
) -> str:
    if any(p["market_value"] is None for p in items):
        if settled_date:
            return settled_date
        book.update(market_value=None, total_equity=None, cum_return=None, position_pct=None)
        return ""
    cash = q2(book["live_cash"])
    market = sum((q2(p["market_value"]) for p in items), q2(0))
    book.update(cash_balance=float(cash), market_value=float(market), total_equity=float(cash + market))
    return max(settled_date, last_fill, book["started_date"], *(p["price_date"] or "" for p in items))


def _append_book_mark(  # CHANGED
    points: List[Dict[str, Any]], metrics: Dict[str, Any], valued_on: str, initial: float,
) -> None:
    equity = metrics["total_equity"]
    if points and points[-1]["trade_date"] == valued_on:
        if points[-1]["total_equity"] == equity:
            return
        points.pop()
    base = points[-1]["total_equity"] if points else initial
    points.append(dict(metrics, trade_date=valued_on, settle_quality="BOOK_MARK",
                       daily_return=equity / base - 1 if base > 0 else 0.0,
                       net_log_nav=math.log(equity / initial) if equity > 0 and initial > 0 else None))


def _reconcile_book(  # CHANGED
    book: Dict[str, Any], items: Sequence[Dict[str, Any]], points: List[Dict[str, Any]], last_fill: str,
) -> None:
    initial = book["initial_equity"]
    for point in points:
        point.update(_account_valuation(point["total_equity"], initial))
    valued_on = _update_book_mark(book, items, points[-1]["trade_date"] if points else "", last_fill)
    if not valued_on:
        return
    metrics = _account_valuation(book["total_equity"], initial)
    equity, cash = metrics["total_equity"], book["cash_balance"]
    book.update(metrics, valuation_date=valued_on, cumulative_pnl=metrics["net_pnl"],
                position_pct=_deployed_ratio(equity, cash))
    _append_book_mark(points, metrics, valued_on, initial)
    for item in items:
        item["weight_pct"] = 100.0 * item["market_value"] / equity if equity > 0 and item["market_value"] is not None else None


def _annotate_position_weights(
    positions: Sequence[Dict[str, Any]], tracks: Mapping[str, Mapping[str, Any]],  # CHANGED
    nav_series: Dict[str, List[Dict[str, Any]]], orders: Sequence[sqlite3.Row],
) -> None:
    grouped_pos: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for item in positions:
        grouped_pos.setdefault((str(item["track"]), str(item["arm_id"])), []).append(item)
    fills: Dict[tuple[str, str], str] = {}  # CHANGED: Orders are newest first.
    for order in orders:
        if order["filled_qty"] > 0:
            fills.setdefault((order["track"], order["arm_id"]), order["trade_date"])
    for track, arms_map in tracks.items():
        if not isinstance(arms_map, Mapping):
            continue
        for arm, book in arms_map.items():
            if isinstance(book, dict):
                _reconcile_book(book, grouped_pos.get((track, arm), []), nav_series.setdefault(f"{track}:{arm}", []), fills.get((track, arm), ""))  # CHANGED


# CHANGED: Preserve complete blotter and attribution history for local date filters.
def _load_shadow_positions_and_closes(
    conn: sqlite3.Connection, tracks: Mapping[str, Mapping[str, Any]], trade_date_ref: str,
    orders: Sequence[sqlite3.Row], nav_series: Dict[str, List[Dict[str, Any]]],  # CHANGED
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    close_map = {r["symbol"]: (float(r["close_price"]), r["trade_date"])
                 for r in conn.execute("SELECT symbol, close_price, trade_date FROM shadow_last_closes")}
    reasons = _collect_buy_reasons(orders)
    pos_rows = conn.execute("SELECT track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date FROM shadow_positions WHERE qty > 0 ORDER BY track, arm_id, symbol")
    positions = [
        _build_position_item(key, list(lots), close_map.get(key[2], (None, None)), trade_date_ref, reasons)
        for key, lots in groupby(pos_rows, key=lambda p: (p["track"], p["arm_id"], p["symbol"]))
    ]
    legacy_flags = _load_legacy_sell_only_flags(conn)
    for item in positions:
        if (item["track"], item["arm_id"], item["symbol"]) in legacy_flags:
            item["sell_only"] = True
            item["risk_status"] = "只卖不买（非主板遗留）"
    _annotate_position_weights(positions, tracks, nav_series, orders)  # CHANGED
    realized_rows = conn.execute("""
        SELECT t.trade_date, t.track, t.arm_id, t.symbol, t.qty, t.entry_avg_cost,
               t.exit_price, t.gross_pnl, t.fee, t.dividend_tax, t.net_pnl, o.reason
        FROM shadow_realized_trades AS t LEFT JOIN shadow_orders AS o ON o.order_id = t.sell_order_id
        ORDER BY t.trade_date DESC, t.trade_id DESC
    """).fetchall()
    return positions, [dict(r) for r in realized_rows]


def _read_verified_session_dates(conn: sqlite3.Connection) -> set[str]:
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_session_provenance'").fetchone() is None:
            return set()
        rows = conn.execute("SELECT trade_date FROM shadow_session_provenance WHERE provenance_valid = 1").fetchall()
        return {str(r[0]) for r in rows}
    except sqlite3.Error:
        return set()


def _read_round_trip_counts(
    conn: sqlite3.Connection, arm_keys: Sequence[tuple[str, str]], verified_dates: set[str],
) -> tuple[Dict[str, int], Dict[str, int]]:
    from tapelock.shadow import ShadowLedger

    rt_by_arm: Dict[str, int] = {}
    dist_by_arm: Dict[str, int] = {}
    if not verified_dates:
        return rt_by_arm, dist_by_arm
    try:
        for tr, aid in arm_keys:
            if aid in ("cash", "passive_null"):
                continue
            rt_cnt, dist_cnt, _ = ShadowLedger._verify_round_trips(conn, tr, aid)
            key = f"{tr}:{aid}"
            rt_by_arm[key] = rt_cnt
            dist_by_arm[key] = dist_cnt
    except sqlite3.Error:
        pass
    return rt_by_arm, dist_by_arm


def _read_latest_guardrails(conn: sqlite3.Connection) -> Dict[str, Any]:
    guardrails: Dict[str, Any] = {}
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_guardrail_events'").fetchone() is None:
            return guardrails
        for tr in ("A", "B"):
            row = conn.execute("SELECT * FROM shadow_guardrail_events WHERE track = ? ORDER BY event_id DESC LIMIT 1", (tr,)).fetchone()
            if row is not None:
                guardrails[tr] = dict(row)
    except sqlite3.Error:
        pass
    return guardrails


def _summarize_track_gate(
    tr: str, arm_progress: Mapping[str, Mapping[str, int]],
) -> Dict[str, int]:
    t_sess = 5 if tr == "B" else 10
    t_rt = 1 if tr == "B" else 2
    arms = [v for k, v in arm_progress.items() if k.startswith(f"{tr}:")]
    if not arms:
        return {"sessions": 0, "target_sessions": t_sess, "round_trips": 0, "distinct_entries": 0, "target_round_trips": t_rt}
    best = max(arms, key=lambda v: (v["sessions"], v["distinct_entries"], v["round_trips"]))
    return {
        "sessions": best["sessions"], "target_sessions": t_sess,
        "round_trips": best["round_trips"], "distinct_entries": best["distinct_entries"],
        "target_round_trips": t_rt,
    }


def _read_shadow_track_gates(conn: sqlite3.Connection, nav_rows: Sequence[sqlite3.Row]) -> Dict[str, Any]:
    verified_dates = _read_verified_session_dates(conn)
    sess_by_arm: Dict[str, set[str]] = {}
    arm_keys: set[tuple[str, str]] = set()
    for r in nav_rows:
        tr, aid, dt = str(r["track"]), str(r["arm_id"]), str(r["trade_date"])
        if aid in ("cash", "passive_null"):
            continue
        arm_keys.add((tr, aid))
        if str(r["settle_quality"]) == "CLEAN" and dt in verified_dates:
            sess_by_arm.setdefault(f"{tr}:{aid}", set()).add(dt)
    rt_by_arm, dist_by_arm = _read_round_trip_counts(conn, sorted(arm_keys), verified_dates)
    arm_progress = {
        f"{tr}:{aid}": {
            "sessions": len(sess_by_arm.get(f"{tr}:{aid}", set())),
            "target_sessions": 5 if tr == "B" else 10,
            "round_trips": rt_by_arm.get(f"{tr}:{aid}", 0),
            "distinct_entries": dist_by_arm.get(f"{tr}:{aid}", 0),
            "target_round_trips": 1 if tr == "B" else 2,
        }
        for tr, aid in sorted(arm_keys)
    }
    return {
        "track_gates": {"A": _summarize_track_gate("A", arm_progress), "B": _summarize_track_gate("B", arm_progress)},
        "arm_progress": arm_progress,
        "guardrails": _read_latest_guardrails(conn),
    }


def _read_rule_leaderboard(conn: sqlite3.Connection, limit: int = 5) -> List[Dict[str, Any]]:
    """Read-only arena rule_id leaderboard ranked by excess PnL over the arena average trade."""
    try:
        has_rt = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_realized_trades'").fetchone()
        if has_rt is None:
            return []
        base = conn.execute("SELECT AVG(net_pnl) AS avg_pnl, COUNT(*) AS n FROM shadow_realized_trades").fetchone()
        avg_pnl = float(base["avg_pnl"] or 0.0) if base is not None else 0.0
        has_orders = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_orders'").fetchone()
        if has_orders is not None:
            rows = conn.execute(
                "SELECT COALESCE(NULLIF(o.rule_id, ''), 'untagged') AS rule_id, COUNT(*) AS closed_trades, "
                "SUM(rt.net_pnl) AS total_net_pnl FROM shadow_realized_trades rt "
                "LEFT JOIN shadow_orders o ON o.order_id = rt.sell_order_id GROUP BY 1"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT 'untagged' AS rule_id, COUNT(*) AS closed_trades, SUM(net_pnl) AS total_net_pnl FROM shadow_realized_trades"
            ).fetchall()
    except sqlite3.Error:
        return []
    board: List[Dict[str, Any]] = []
    for r in rows:
        closed = int(r["closed_trades"] or 0)
        total = float(r["total_net_pnl"] or 0.0)
        board.append({
            "rule_id": str(r["rule_id"] or "untagged"), "closed_trades": closed,
            "total_net_pnl": round(total, 2),
            "excess_pnl": round(total - closed * avg_pnl, 2),
        })
    board.sort(key=lambda r: (-r["excess_pnl"], -r["closed_trades"], r["rule_id"]))
    return board[: max(1, int(limit))]


def _read_shadow_snapshot(conn: sqlite3.Connection, trade_date_ref: str) -> Dict[str, Any]:
    conn.execute("BEGIN")
    arms = conn.execute("SELECT * FROM shadow_arms ORDER BY track, arm_id").fetchall()
    nav_rows = conn.execute("SELECT * FROM shadow_daily_nav ORDER BY trade_date ASC, track ASC, arm_id ASC").fetchall()
    orders = conn.execute("SELECT * FROM shadow_orders ORDER BY trade_date DESC, order_id DESC").fetchall()
    sb = conn.execute("SELECT AVG(shortfall_bps) AS avg_sbps FROM shadow_orders WHERE status = 'FILLED' AND shortfall_bps IS NOT NULL").fetchone()
    nav_series, latest_map, n_sessions = _parse_shadow_nav_rows(nav_rows)
    tracks = _assemble_shadow_tracks(arms, latest_map, _load_migrated_bot_names(conn))
    positions, closed = _load_shadow_positions_and_closes(conn, tracks, trade_date_ref, orders, nav_series)  # CHANGED
    gate_meta = _read_shadow_track_gates(conn, nav_rows)
    return {
        "connected": True, "sessions_completed": n_sessions, "min_sessions": 10,
        "tracks": tracks, "nav_series": nav_series,
        "mean_shortfall_bps": float(sb["avg_sbps"]) if sb and sb["avg_sbps"] is not None else None,
        "recent_orders": [dict(o) for o in orders],
        "positions": positions, "closed_trades": closed,
        "rule_leaderboard": _read_rule_leaderboard(conn),
        **gate_meta,
    }


def _load_shadow_summary(shadow_db: Optional[Path], trade_date_ref: str) -> Dict[str, Any]:  # CHANGED
    empty = {
        "connected": False, "sessions_completed": 0, "min_sessions": 10,
        "tracks": {}, "nav_series": {}, "mean_shortfall_bps": None, "recent_orders": [],
        "positions": [], "closed_trades": [],
        "rule_leaderboard": [],
        "track_gates": {
            "A": {"sessions": 0, "target_sessions": 10, "round_trips": 0, "distinct_entries": 0, "target_round_trips": 2},
            "B": {"sessions": 0, "target_sessions": 5, "round_trips": 0, "distinct_entries": 0, "target_round_trips": 1},
        },
        "arm_progress": {}, "guardrails": {},
    }
    conn = _connect_sqlite_ro(shadow_db)
    if conn is None:
        return empty
    try:
        with closing(conn):
            return _read_shadow_snapshot(conn, trade_date_ref)
    except sqlite3.Error:
        return empty


def _parse_trial_row(tr: sqlite3.Row, burned_cids: set) -> Dict[str, Any]:
    try:
        verdict_obj = json.loads(str(tr["verdict_json"] or "{}"))
    except json.JSONDecodeError:
        verdict_obj = {}
    cid = str(tr["candidate_id"])
    return {
        "trial_seq": int(tr["trial_seq"]),
        "candidate_id": cid,
        "strategy_family": str(tr["strategy_family"]),
        "feature_mode": str(tr["feature_mode"]),
        "sample_sr": float(tr["sample_sr"]),
        "j_pi": float(tr["j_pi"]),
        "dsr": float(tr["dsr"]),
        "pbo": float(tr["pbo"]) if tr["pbo"] is not None else None,
        "promoted": bool(tr["promoted"]),
        "lockbox_burned": cid in burned_cids,
        "reject_reasons": list(verdict_obj.get("reject_reasons") or []),
        "pairwise_lcb": dict(verdict_obj.get("pairwise_lcb") or {}),
        "created_at": str(tr["created_at"]),
    }


def _table_count_if(conn: sqlite3.Connection, tbls: set[str], name: str, where: str = "") -> int:
    if name not in tbls:
        return 0
    return int(conn.execute(f"SELECT COUNT(*) FROM {name} {where}").fetchone()[0])


def _read_track_inc_states(conn: sqlite3.Connection, tbls: set[str]) -> Dict[str, str]:
    if "track_incumbent_states" not in tbls:
        return {}
    out: Dict[str, str] = {}
    for tr in ("A", "B"):
        row = conn.execute("SELECT state FROM track_incumbent_states WHERE track = ? ORDER BY event_id DESC LIMIT 1", (tr,)).fetchone()
        if row is not None:
            out[tr] = str(row[0])
    return out


def _load_v2_ledger_meta(conn: sqlite3.Connection) -> Dict[str, Any]:
    tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    inc_states = _read_track_inc_states(conn, tbls)
    has_active_inc = "ACTIVE" in inc_states.values()
    iso = datetime.now(BJT).date().isocalendar()
    iso_wk = f"{iso.year}-W{iso.week:02d}"
    global_used = _table_count_if(conn, tbls, "trial_reservations", f"WHERE iso_year_week = '{iso_wk}' AND status = 'RESERVED'")
    return {
        "cohorts_sealed": _table_count_if(conn, tbls, "cohort_seals"),
        "cohorts_consumed": _table_count_if(conn, tbls, "cohort_consumptions"),
        "cohort_receipts_passed": _table_count_if(conn, tbls, "cohort_receipts", "WHERE passed = 1"),
        "incumbent_states": inc_states,
        "weekly_budget": {
            "iso_year_week": iso_wk,
            "mode": "steady_state" if has_active_inc else "bootstrap",
            "mode_zh": "稳态 1/3" if has_active_inc else "冷启动 2/6",
            "bot_cap": 1 if has_active_inc else 2,
            "global_cap": 3 if has_active_inc else 6,
            "global_used": global_used,
        },
    }


def _load_trial_ledger(ledger_db: Optional[Path]) -> Dict[str, Any]:
    empty = {
        "connected": False, "n_trials": 0, "promoted_count": 0, "trials": [],
        "lockbox_burns": [], "ablation": [],
        "cohorts_sealed": 0, "cohorts_consumed": 0, "cohort_receipts_passed": 0,
        "incumbent_states": {},
        "weekly_budget": {"mode": "bootstrap", "mode_zh": "冷启动 2/6", "bot_cap": 2, "global_cap": 6, "global_used": 0},
    }
    conn = _connect_sqlite_ro(ledger_db)
    if conn is None:
        return empty
    try:
        with closing(conn):
            total_trials = int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
            promoted_count = int(conn.execute("SELECT COUNT(*) FROM trials WHERE promoted = 1").fetchone()[0])
            trial_rows = conn.execute(
                "SELECT trial_seq, candidate_id, strategy_family, feature_mode, sample_sr, j_pi, dsr, pbo, promoted, verdict_json, created_at "
                "FROM trials ORDER BY trial_seq DESC LIMIT 100"
            ).fetchall()
            burn_rows = conn.execute(
                "SELECT strategy_family, candidate_id, lockbox_start, lockbox_end, lockbox_days, j_pi, dsr, promoted, burned_at "
                "FROM lockbox_burns ORDER BY burned_at DESC"
            ).fetchall()
            burned_cids = {str(b["candidate_id"]) for b in burn_rows}
            trials = [_parse_trial_row(tr, burned_cids) for tr in trial_rows]
            ablation_map: Dict[str, Dict[str, Any]] = {}
            for r in trials:
                ablation_map.setdefault(r["feature_mode"], {
                    "feature_mode": r["feature_mode"], "j_pi": r["j_pi"], "dsr": r["dsr"], "promoted": r["promoted"]
                })
            v2_meta = _load_v2_ledger_meta(conn)
            return {
                "connected": True, "n_trials": total_trials, "promoted_count": promoted_count,
                "trials": trials, "lockbox_burns": [dict(b) for b in burn_rows],
                "ablation": list(ablation_map.values()), **v2_meta,
            }
    except sqlite3.Error:
        return empty


def _read_checkpoint_meta(ck_path: Path, base: Dict[str, Any]) -> None:
    ck_conn = _connect_sqlite_ro(ck_path)
    if ck_conn is None:
        return
    try:
        with closing(ck_conn):
            meta = dict(ck_conn.execute(  # CHANGED
                "SELECT key, value FROM lake_meta WHERE key IN ('last_build_end_date', 'last_daily_date', 'last_daily_at')"
            ).fetchall())
            run_row = ck_conn.execute("SELECT status FROM build_runs ORDER BY run_id DESC LIMIT 1").fetchone()
            base["last_daily_date"] = meta.get("last_daily_date")  # CHANGED
            base["last_daily_at"] = meta.get("last_daily_at")
            base["last_sync_date"] = meta.get("last_daily_date") or meta.get("last_build_end_date")
            if run_row is not None:
                base["last_sync_status"] = str(run_row["status"])
    except sqlite3.Error:
        pass


def _read_duckdb_counts(con: duckdb.DuckDBPyConnection, views: set) -> Dict[str, int]:
    tbl_names = (
        "dim_instrument", "dim_calendar", "dim_regime_limits",
        "fact_daily_bfq", "fact_corp_actions", "fact_financials_pit", "fact_cninfo_events",
    )
    return {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] or 0) for t in tbl_names if t in views}


def _extract_calendar_window(rows: Sequence[tuple[Any, Any]]) -> Dict[str, Any]:
    dates: List[str] = []
    open_dates: List[str] = []
    for dt_raw, flag in rows:
        if not dt_raw:
            continue
        dt_str = str(dt_raw)
        dates.append(dt_str)
        if int(flag or 0) == 1:
            open_dates.append(dt_str)
    return {"min": dates[0], "max": dates[-1], "open": open_dates} if dates else {}


def _load_trading_calendar_window(
    con: duckdb.DuckDBPyConnection, src_sql: str, params: Sequence[Any], min_date: str,
) -> Dict[str, Any]:
    try:
        cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src_sql}", list(params)).fetchall()}
        if not {"calendar_date", "is_trading_day"} <= cols:
            return {}
        rows = con.execute(
            f"SELECT CAST(calendar_date AS VARCHAR), is_trading_day FROM {src_sql} "
            f"WHERE CAST(calendar_date AS VARCHAR) >= ? ORDER BY calendar_date",
            [*params, min_date],
        ).fetchall()
        return _extract_calendar_window(rows)
    except Exception:
        return {}


def _load_duckdb_calendar(con: duckdb.DuckDBPyConnection, base: Dict[str, Any], views: set[str], min_cal_date: str) -> None:
    if "dim_calendar" not in views or not min_cal_date or base.get("trading_calendar"):
        return
    cal = _load_trading_calendar_window(con, "dim_calendar", [], min_cal_date)
    if cal:
        base["trading_calendar"] = cal


def _read_duckdb_tables(con: duckdb.DuckDBPyConnection, base: Dict[str, Any], min_cal_date: str = "") -> None:
    views = {str(r[0]) for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
    counts = _read_duckdb_counts(con, views)
    base["table_counts"] = counts
    if "dim_instrument" in views:
        row = con.execute("SELECT COUNT(*), SUM(CASE WHEN status = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN status = 0 THEN 1 ELSE 0 END) FROM dim_instrument").fetchone()
        base["instruments_total"], base["active_count"], base["delisted_count"] = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
    span_tbl = "fact_daily_bfq" if counts.get("fact_daily_bfq", 0) > 0 else "dim_calendar"
    if counts.get(span_tbl, 0) > 0:
        date_col = {"fact_daily_bfq": "trade_date", "dim_calendar": "calendar_date"}[span_tbl]  # CHANGED
        span = con.execute(f"SELECT MIN({date_col}), MAX({date_col}) FROM {span_tbl}").fetchone()
        base["date_min"], base["date_max"] = str(span[0] or "1990-12-19"), str(span[1] or "—")
    _load_duckdb_calendar(con, base, views, min_cal_date)


def _build_symbol_name_dict(rows: Sequence[tuple[Any, ...]]) -> Dict[str, str]:
    names: Dict[str, str] = {}
    for row in rows:
        code = str(row[0] or "").strip()
        cname = str(row[-1] or "").strip()
        if not cname:
            continue
        if code:
            names[code] = cname
            names[code.split(".")[-1]] = cname
        if len(row) >= 3 and row[1]:
            names[str(row[1]).strip()] = cname
    return names


def _apply_instrument_names(
    names: Mapping[str, str],
    positions: Sequence[Dict[str, Any]],
    closed_trades: Sequence[Dict[str, Any]] = (),
    recent_orders: Sequence[Dict[str, Any]] = (),
) -> None:
    if not names:
        return
    for item in (*positions, *closed_trades, *recent_orders):
        sym = str(item.get("symbol") or "").strip()
        code6 = str(item.get("code_6") or sym.split(".")[-1]).strip()
        cur = str(item.get("name") or "").strip()
        if cur and cur not in (sym, code6):
            continue
        resolved = names.get(sym) or names.get(code6)
        if resolved:
            item["name"] = resolved


def _hydrate_position_names(
    con: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    positions: Sequence[Dict[str, Any]],
    closed_trades: Sequence[Dict[str, Any]] = (),
    recent_orders: Sequence[Dict[str, Any]] = (),
    research: Optional[Dict[str, Any]] = None,
) -> None:
    columns = {r[0] for r in con.execute("DESCRIBE dim_instrument").fetchall()}
    if not {"code", "code_name"} <= columns:
        return
    sel_cols = "code, symbol, code_name" if "symbol" in columns else "code, code_name"
    rows = con.execute(f"SELECT {sel_cols} FROM dim_instrument WHERE code IN (SELECT unnest(?))", [list(symbols)]).fetchall()
    resolved = _build_symbol_name_dict(rows)
    _apply_instrument_names(resolved, positions, closed_trades, recent_orders)
    if research is not None and resolved:
        sym_names = dict(_as_map(research.get("symbol_names")))
        sym_names.update(resolved)
        research["symbol_names"] = sym_names


def _collect_missing_name_keys(items: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    needed_syms: set[str] = set()
    needed_codes: set[str] = set()
    for item in items:
        sym = str(item.get("symbol") or "").strip()
        code6 = str(item.get("code_6") or sym.split(".")[-1]).strip()
        cur = str(item.get("name") or "").strip()
        if cur and cur not in (sym, code6):
            continue
        if sym:
            needed_syms.add(sym)
        if code6:
            needed_codes.add(code6)
    return needed_syms, needed_codes


def _query_parquet_instrument_names(pq_path: Path, syms: set[str], codes: set[str]) -> Dict[str, str]:
    con: Optional[duckdb.DuckDBPyConnection] = None
    try:
        con = duckdb.connect(":memory:")
        cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(pq_path)]).fetchall()}
        if not {"code", "code_name"} <= cols:
            return {}
        if "symbol" in cols:
            rows = con.execute(
                "SELECT code, symbol, code_name FROM read_parquet(?) WHERE code IN (SELECT unnest(?)) OR symbol IN (SELECT unnest(?))",
                [str(pq_path), sorted(syms), sorted(codes)],
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT code, code_name FROM read_parquet(?) WHERE code IN (SELECT unnest(?))",
                [str(pq_path), sorted(syms)],
            ).fetchall()
        return _build_symbol_name_dict(rows)
    except Exception:
        return {}
    finally:
        if con is not None:
            con.close()


def _hydrate_names_from_parquet(
    lake_dir: Path,
    positions: Sequence[Dict[str, Any]],
    closed_trades: Sequence[Dict[str, Any]] = (),
    research: Optional[Dict[str, Any]] = None,
    extra_symbols: Sequence[str] = (),
    recent_orders: Sequence[Dict[str, Any]] = (),
) -> None:
    pq_path = lake_dir / "dim_instrument.parquet"
    if not pq_path.exists():
        return
    syms, codes = _collect_missing_name_keys([*positions, *closed_trades, *recent_orders])
    for s in extra_symbols:
        s_str = str(s or "").strip()
        if s_str:
            syms.add(s_str)
            codes.add(s_str.split(".")[-1])
    if not syms and not codes:
        return
    resolved = _query_parquet_instrument_names(pq_path, syms, codes)
    _apply_instrument_names(resolved, positions, closed_trades, recent_orders)
    if research is not None and resolved:
        sym_names = dict(_as_map(research.get("symbol_names")))
        sym_names.update(resolved)
        research["symbol_names"] = sym_names


def _build_pit_cninfo_sql(columns: set[str], src_sql: str, has_symbols: bool) -> str:
    ann_id_sel = "CAST(announcement_id AS VARCHAR)" if "announcement_id" in columns else "''"
    adj_sel = "CAST(adjunct_url AS VARCHAR)" if "adjunct_url" in columns else "''"
    sym_clause = "code IN (SELECT unnest(?)) AND " if has_symbols else ""
    limit_sql = "" if has_symbols else " LIMIT 200"
    return (
        f"SELECT code, title, CAST(ann_date AS VARCHAR), CAST(ann_ts AS VARCHAR), "
        f"CAST(effective_trade_date AS VARCHAR), {ann_id_sel}, {adj_sel} "
        f"FROM {src_sql} WHERE {sym_clause}TRY_CAST(ann_date AS DATE) >= ? "
        f"AND TRY_CAST(effective_trade_date AS DATE) <= ? "
        f"AND TRY_CAST(ann_ts AS TIMESTAMPTZ) <= ? "
        f"AND (NULLIF(CAST(first_seen_ts AS VARCHAR), '') IS NULL OR TRY_CAST(first_seen_ts AS TIMESTAMPTZ) <= ?) "
        f"ORDER BY ann_ts DESC, code, title{limit_sql}"
    )


def _pit_row_to_dict(row: Tuple[Any, ...]) -> Dict[str, Any]:
    code, title, ann_dt, ts, eff, ann_id, adj_url = row
    return {
        "announcement_id": str(ann_id or "").strip(),
        "code": str(code),
        "symbol": str(code),
        "ann_date": str(ann_dt or "")[:10],
        "published_at": str(ts or ann_dt or ""),
        "effective_trade_date": str(eff or "")[:10],
        "title": str(title or ""),
        "adjunct_url": str(adj_url or ""),
        "source": "CNINFO",
        "summary": f"PIT 生效日期 {eff}",
    }


def _pit_cninfo_rows_from_duck(
    con: duckdb.DuckDBPyConnection,
    src_sql: str,
    src_params: Sequence[Any],
    symbols: Sequence[str],
    cutoff: datetime,
    days: int = 14,
) -> List[Dict[str, Any]]:
    columns = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src_sql}", list(src_params)).fetchall()}
    if not {"code", "title", "ann_date", "ann_ts", "first_seen_ts", "effective_trade_date"} <= columns:
        return []
    start_d = cutoff.date() - timedelta(days=max(0, days - 1))
    params: List[Any] = [*src_params, *([list(symbols)] if symbols else []), start_d, cutoff.date(), cutoff, cutoff]
    sql = _build_pit_cninfo_sql(columns, src_sql, bool(symbols))
    return [_pit_row_to_dict(r) for r in con.execute(sql, params).fetchall()]


def _query_pit_cninfo_events(
    con: duckdb.DuckDBPyConnection, symbols: Sequence[str], research: Dict[str, Any], cutoff: datetime,
    *, all_active: Sequence[str] = (),
) -> None:
    held_items = _pit_cninfo_rows_from_duck(con, "fact_cninfo_events", (), symbols, cutoff, days=14) if symbols else []
    if held_items:
        research["held_stock_announcements"] = [*_as_seq(research.get("held_stock_announcements")), *held_items]
    extra_syms = [s for s in all_active if s not in set(symbols)]
    extra_items = _pit_cninfo_rows_from_duck(con, "fact_cninfo_events", (), extra_syms, cutoff, days=14) if extra_syms else []
    all_items = [*held_items, *extra_items]
    if all_items:
        research["lake_cninfo_announcements"] = [*_as_seq(research.get("lake_cninfo_announcements")), *all_items]


def _collect_cninfo_parquet_paths(lake_dir: Path, active_symbols: Sequence[str], cutoff: datetime) -> List[Path]:
    years = {str(cutoff.year), str(cutoff.year - 1)}
    paths = [p for p in sorted((lake_dir / "fact_cninfo_events").glob("year=*/*.parquet")) if any(f"year={y}" in str(p) for y in years)]
    staging_dir = lake_dir / "_staging" / "cninfo_events"
    if not staging_dir.exists():
        return paths
    staged = (
        [staging_dir / f"{sym}.parquet" for sym in active_symbols if (staging_dir / f"{sym}.parquet").exists()]
        if active_symbols
        else sorted(staging_dir.glob("*.parquet"))[:100]
    )
    return [*paths, *staged]


def _load_staged_lake_cninfo(
    lake_dir: Path, active_symbols: Sequence[str], research: Dict[str, Any], cutoff: datetime
) -> None:
    if research.get("lake_cninfo_announcements"):
        return
    paths = _collect_cninfo_parquet_paths(lake_dir, active_symbols, cutoff)
    if not paths:
        return
    loaded: List[Dict[str, Any]] = []
    con = duckdb.connect(":memory:")
    try:
        for p in paths:
            loaded.extend(_pit_cninfo_rows_from_duck(con, "read_parquet(?)", [str(p)], active_symbols, cutoff, days=14))
    except Exception:
        loaded = []
    finally:
        con.close()
    if loaded:
        research["lake_cninfo_announcements"] = [*_as_seq(research.get("lake_cninfo_announcements")), *loaded]


# CHANGED: Use persisted stock names and point-in-time CNINFO filings where present.
def _collect_symbols(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {str(r["symbol"]) for r in rows if r.get("symbol")}


def _read_lake_holdings(
    con: duckdb.DuckDBPyConnection, counts: Mapping[str, int],
    positions: Sequence[Dict[str, Any]], research: Dict[str, Any], cutoff: datetime,
    closed_trades: Sequence[Dict[str, Any]] = (),
    recent_orders: Sequence[Dict[str, Any]] = (),
) -> None:
    pos_syms = _collect_symbols(positions)
    active_syms = sorted(pos_syms | _collect_symbols(closed_trades) | _collect_symbols(recent_orders))
    if "dim_instrument" in counts and active_syms:
        _hydrate_position_names(con, active_syms, positions, closed_trades, recent_orders, research=research)
    if counts.get("fact_cninfo_events") and active_syms:
        _query_pit_cninfo_events(con, sorted(pos_syms), research, cutoff, all_active=active_syms)


def _query_duckdb_lake_stats(
    duck_path: Path, base: Dict[str, Any], positions: Sequence[Dict[str, Any]],
    research: Dict[str, Any], cutoff: datetime,
    closed_trades: Sequence[Dict[str, Any]] = (),
    recent_orders: Sequence[Dict[str, Any]] = (),
) -> None:  # CHANGED
    con: Optional[duckdb.DuckDBPyConnection] = None
    try:
        con = duckdb.connect(str(duck_path), read_only=True)
        _read_duckdb_tables(con, base, min_cal_date=f"{cutoff.year - 1}-01-01")
        base["connected"] = True
        try:
            # Holdings hydration must never flip the lake connection badge to disconnected.
            _read_lake_holdings(con, base["table_counts"], positions, research, cutoff, closed_trades, recent_orders)
        except Exception:
            logger.warning("lake holdings hydration failed for %s", duck_path, exc_info=True)
        if base["last_sync_status"] == "未连接":
            base["last_sync_status"] = "健康"
    except Exception:
        base["connected"] = False
    finally:
        if con is not None:
            con.close()


def _hydrate_lake_cninfo_and_names(
    ldir: Path,
    positions: Sequence[Dict[str, Any]],
    closed_trades: Sequence[Dict[str, Any]],
    recent_orders: Sequence[Dict[str, Any]],
    research: Dict[str, Any],
    cutoff: datetime,
) -> None:
    active_syms = sorted(_collect_symbols(positions) | _collect_symbols(closed_trades) | _collect_symbols(recent_orders))
    _load_staged_lake_cninfo(ldir, active_syms, research, cutoff)
    cninfo_syms = [str(x.get("code") or x.get("symbol") or "") for x in _as_seq(research.get("cninfo_announcements"))]
    _hydrate_names_from_parquet(ldir, positions, closed_trades, research=research, extra_symbols=[*active_syms, *cninfo_syms], recent_orders=recent_orders)


def _load_calendar_from_parquet(ldir: Path, min_cal_date: str) -> Dict[str, Any]:
    pq_path = ldir / "dim_calendar.parquet"
    if not pq_path.exists():
        return {}
    con: Optional[duckdb.DuckDBPyConnection] = None
    try:
        con = duckdb.connect(":memory:")
        return _load_trading_calendar_window(con, "read_parquet(?)", [str(pq_path)], min_cal_date)
    except Exception:
        return {}
    finally:
        if con is not None:
            con.close()


def _load_lake_stats(
    lake_dir: Optional[Path], positions: Sequence[Dict[str, Any]], research: Dict[str, Any], cutoff: datetime,
    *, closed_trades: Sequence[Dict[str, Any]] = (), recent_orders: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:  # CHANGED
    base = {
        "connected": False, "lake_dir": str(lake_dir) if lake_dir else "",
        "instruments_total": 0, "active_count": 0, "delisted_count": 0,
        "date_min": "1990-12-19", "date_max": "—", "table_counts": {},
        "last_sync_date": None, "last_sync_status": "未连接", "regime_eras": _default_regime_eras(),
        "last_daily_date": None, "last_daily_at": None,  # CHANGED
    }
    if lake_dir is None:
        return base
    ldir = Path(lake_dir)
    _read_checkpoint_meta(ldir / "ingest_checkpoint.sqlite", base)
    duck_path = ldir / "ashare_lake.duckdb"
    if duck_path.exists():
        _query_duckdb_lake_stats(duck_path, base, positions, research, cutoff, closed_trades, recent_orders)  # CHANGED
    if not base.get("trading_calendar"):
        cal = _load_calendar_from_parquet(ldir, f"{cutoff.year - 1}-01-01")
        if cal:
            base["trading_calendar"] = cal
    _hydrate_lake_cninfo_and_names(ldir, positions, closed_trades, recent_orders, research, cutoff)
    base["today_ingested"] = base.get("last_daily_date") == cutoff.strftime("%Y-%m-%d")  # CHANGED
    return base


_KLINE_BAR_LIMIT = 90  # CHANGED


def _kline_num(val: Any, digits: int) -> Optional[float]:  # CHANGED
    """Round a lake value for JSON; non-finite values become None so NaN never reaches the page."""
    num = _opt_float(val)
    return round(num, digits) if num is not None and math.isfinite(num) else None


def _kline_symbol(code: Any) -> str:  # CHANGED
    """Resolve a 6-digit main-board code to the lake symbol form (mirrors the modal's exchange rule)."""
    digits = str(code or "").strip()
    return ("sh." if digits.startswith("6") else "sz.") + digits if re.fullmatch(r"\d{6}", digits) else ""


def _kline_bar(row: Sequence[Any]) -> Optional[Dict[str, Any]]:  # CHANGED
    """Shape one lake daily row into the bar contract consumed by buildKlineBars()."""
    close = _kline_num(row[5], 2)
    if close is None:
        return None
    prev = _kline_num(row[6], 2)
    pct = _kline_num(row[10], 6)
    pct = round(pct / 100.0, 6) if pct is not None else (round((close - prev) / prev, 6) if prev else None)
    amount = _kline_num(row[8], 0)
    vol = _kline_num(row[7], 0)
    return {
        "date": str(row[1]),
        "open": _kline_num(row[2], 2),
        "high": _kline_num(row[3], 2),
        "low": _kline_num(row[4], 2),
        "close": close,
        "prev": prev,
        "vol": int(vol) if vol is not None else 0,
        "amount": int(amount) if amount is not None else 0,
        "turn": _kline_num(row[9], 4),
        "pct": pct,
    }


def _load_kline_ohlcv(
    lake_dir: Path, symbols: Sequence[str], cutoff: datetime, *, limit: int = _KLINE_BAR_LIMIT,
) -> Dict[str, List[Dict[str, Any]]]:  # CHANGED
    """Read the latest <=limit daily bars per lake symbol, ascending, under the dashboard cutoff.

    Keys are the lake symbols (``sh.601225``) because the client already resolves a bare 6-digit
    code through its existing ``sh.``/``sz.`` lookups, so aliases would only duplicate payload.
    Returns ``{}`` (never raises) for a missing lake, legacy schema, or unreadable database.
    """
    wanted = sorted({str(sym) for sym in symbols if sym})
    duck_path = Path(lake_dir) / "ashare_lake.duckdb"
    if not wanted or not duck_path.exists():
        return {}
    con: Optional[duckdb.DuckDBPyConnection] = None
    try:
        con = duckdb.connect(str(duck_path), read_only=True)
        marks = ",".join("?" for _ in wanted)
        rows = con.execute(
            "SELECT code, trade_date, open, high, low, close, preclose, volume, amount, turn, pct_chg "
            f"FROM fact_daily_bfq WHERE trade_date <= ? AND close > 0 AND code IN ({marks}) "
            "QUALIFY row_number() OVER (PARTITION BY code ORDER BY trade_date DESC) <= ? "
            "ORDER BY code, trade_date",
            [cutoff.strftime("%Y-%m-%d"), *wanted, int(limit)],
        ).fetchall()
    except Exception:  # legacy lake schema / unreadable file: degrade to no candles, page still builds
        return {}
    finally:
        if con is not None:
            con.close()
    series: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        bar = _kline_bar(row)
        if bar is not None:
            series.setdefault(str(row[0]), []).append(bar)
    return series


def _attach_kline_ohlcv(state: DashboardState, lake_dir: Path, cutoff: datetime) -> None:  # CHANGED
    """Attach read-only lake daily bars for every stock-modal target reachable from the page."""
    codes = _modal_stock_codes(state)
    series = _load_kline_ohlcv(lake_dir, [_kline_symbol(code) for code in codes], cutoff)
    if not series:
        return
    pulse = dict(_as_map(state.market_pulse))
    pulse["ohlcv"] = series
    pulse["ohlcv_missing"] = [code for code in codes if _kline_symbol(code) not in series]
    state.market_pulse = pulse


def _load_connected_intel(shadow_db: Optional[Path], intel_db: Optional[Path], ref_date: str) -> Dict[str, Any]:
    primary = intel_db or shadow_db
    intel = load_intel_snapshot(primary, trade_date=ref_date, limit=500, max_dates=14)
    if shadow_db is None or primary == shadow_db:  # CHANGED
        return intel
    if not intel.get("connected") or not (intel.get("audit_reviews") and intel.get("bot_playbooks")):  # CHANGED
        shadow_intel = load_intel_snapshot(shadow_db, trade_date=ref_date, limit=500, max_dates=14)
        if not intel.get("connected"):
            return shadow_intel
        for key in ("audit_reviews", "bot_playbooks"):
            if not intel.get(key):
                intel[key] = shadow_intel[key]
    return intel


def _merge_intel_into_state(
    shadow_db: Optional[Path],
    intel_db: Optional[Path],
    ref_date: str,
    research: Dict[str, Any],
    market_pulse: Dict[str, Any],
) -> Dict[str, Any]:
    intel = _load_connected_intel(shadow_db, intel_db, ref_date)
    if not intel.get("connected"):
        return market_pulse
    for dst_keys, src_key in (
        (("news_briefing", "cctv_news"), "news_briefing"),
        (("macro_flashes", "macro_news"), "macro_flashes"),
        (("audit_reviews", "reviews"), "audit_reviews"),
        (("bot_playbooks",), "bot_playbooks"),
        (("cninfo_announcements",), "cninfo_announcements"),
        (("cninfo_by_date",), "cninfo_by_date"),
        (("cninfo_dates",), "cninfo_dates"),
        (("news_by_date",), "news_by_date"),
        (("news_dates",), "news_dates"),
        (("cctv_status",), "cctv_status"),
        (("macro_by_date",), "macro_by_date"),
        (("macro_dates",), "macro_dates"),
        (("pulse_by_date",), "pulse_by_date"),
        (("pulse_dates",), "pulse_dates"),
    ):
        if not intel.get(src_key):
            continue
        for dk in dst_keys:
            research.setdefault(dk, intel[src_key])
    if intel["market_pulse"] and not market_pulse:
        return dict(intel["market_pulse"])
    return market_pulse


def _load_queued_weekly_count(ledger_db: Optional[Path], shadow_db: Optional[Path], iso_wk: str) -> int:
    for db_path in (ledger_db, shadow_db):
        conn = _connect_sqlite_ro(db_path)
        if conn is None:
            continue
        try:
            with closing(conn):
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trial_reservations'"
                ).fetchone()
                if tbl is not None:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM trial_reservations WHERE iso_year_week = ? AND status = 'QUEUED'",
                        (iso_wk,),
                    ).fetchone()
                    return int(row[0] or 0) if row is not None else 0
        except sqlite3.Error:
            pass
    return 0


def _derive_funnel_stage(
    bindings: Sequence[Mapping[str, Any]],
    l2_entry: Optional[Mapping[str, Any]],
    l3_entry: Optional[Mapping[str, Any]],
) -> str:
    if any("incumbent" in str(b.get("arm_id") or "").lower() for b in bindings):
        return "ACTIVE_INCUMBENT"
    if bindings:
        return "SHADOW_CHALLENGER"
    if l3_entry is not None:
        return "L3_PASSED_UNBOUND" if l3_entry.get("passed") else "L3_REJECTED"
    if l2_entry is not None:
        return "L2_PASSED_WAIT_L3" if l2_entry.get("passed") else "L2_REJECTED"
    return "L1_L2_PENDING"


def _read_funnel_bindings(conn: sqlite3.Connection, tbls: set[str]) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    if "strategy_arm_bindings" not in tbls:
        return [], {}
    arm_bindings: List[Dict[str, Any]] = []
    by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for r in conn.execute("SELECT track, arm_id, strategy_id, reason, bound_at FROM strategy_arm_bindings").fetchall():
        item = {
            "track": str(r["track"]).upper(), "arm_id": str(r["arm_id"]),
            "strategy_id": str(r["strategy_id"]), "reason": str(r["reason"] or ""), "updated_at": str(r["bound_at"] or ""),
        }
        arm_bindings.append(item)
        by_sid.setdefault(item["strategy_id"], []).append(item)
    arm_bindings.sort(key=lambda b: (0 if b["track"] == "A" else 1, b["track"], b["arm_id"]))
    return arm_bindings, by_sid


def _read_funnel_evals(conn: sqlite3.Connection, tbls: set[str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    if "strategy_evaluations" not in tbls:
        return {}, {}
    l2_map: Dict[str, Dict[str, Any]] = {}
    l3_map: Dict[str, Dict[str, Any]] = {}
    rows = conn.execute("SELECT strategy_id, stage, passed, metrics_json, evaluated_at FROM strategy_evaluations ORDER BY eval_id ASC").fetchall()
    for r in rows:
        sid, stg = str(r["strategy_id"]), str(r["stage"])
        try:
            m = json.loads(str(r["metrics_json"] or "{}"))
        except Exception:
            m = {}
        entry = {"passed": bool(int(r["passed"])), "metrics": m if isinstance(m, dict) else {}, "evaluated_at": str(r["evaluated_at"] or "")}
        if stg in ("sandbox_l2", "L2_BACKTEST"):
            prev = l2_map.get(sid)
            # Never let a metrics-less later row wipe an earlier verdict's oos_days/metrics.
            if prev is None or entry["metrics"] or not prev["metrics"]:
                l2_map[sid] = entry
        elif stg in ("judge_l3", "L3_JUDGE"):
            prev = l3_map.get(sid)
            if prev is None or entry["metrics"] or not prev["metrics"]:
                l3_map[sid] = entry
    return l2_map, l3_map


def _first_positive_int(*candidates: Any) -> Optional[int]:
    for raw in candidates:
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = int(raw)
        except (TypeError, ValueError):
            continue
        if val > 0:
            return val
    return None


def _build_funnel_l2_dict(l2_e: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not l2_e:
        return {"evaluated": False, "passed": False, "ast_ok": None, "causality_ok": None, "permutation_ok": None, "oos_cum_return": None, "oos_days": None, "mean_sharpe": None, "dsr": None, "pbo": None, "evaluated_at": None}
    m = _as_map(l2_e.get("metrics"))
    cv = _as_map(m.get("cv_metrics"))
    oos_days = _first_positive_int(m.get("oos_days"), cv.get("oos_days"), m.get("days"), cv.get("days"))
    return {
        "evaluated": True, "passed": bool(l2_e["passed"]),
        "ast_ok": m.get("ast_ok"), "causality_ok": m.get("causality_ok"), "permutation_ok": m.get("permutation_ok"),
        "oos_cum_return": m.get("oos_cum_return", cv.get("cum_return")),
        "oos_days": oos_days,
        "mean_sharpe": m.get("mean_sharpe", cv.get("mean_sharpe")),
        "dsr": m.get("dsr"), "pbo": m.get("pbo"), "evaluated_at": l2_e["evaluated_at"],
    }


def _build_funnel_l3_dict(l3_e: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not l3_e:
        return {"judged": False, "promoted": False, "j_pi": None, "lockbox_window": None, "evaluated_at": None}
    m = _as_map(l3_e.get("metrics"))
    lb = m.get("lockbox_window")
    if not lb and m.get("lockbox_start") and m.get("lockbox_end"):
        lb = f"{m['lockbox_start']} ~ {m['lockbox_end']}"
    return {
        "judged": True, "promoted": bool(m.get("promoted", l3_e["passed"])),
        "j_pi": m.get("j_pi"), "lockbox_window": lb, "evaluated_at": l3_e["evaluated_at"],
    }


def _parse_tracks_json(raw: Any) -> List[str]:
    try:
        return list(json.loads(str(raw or '["A","B"]')))
    except Exception:
        return ["A", "B"]


_NON_BOT_SOURCES = frozenset({"", "seed", "custom", "research", "refiner", "manual"})
_SPECIALIST_BOT_NAMES = {"S1": "S1 · 复盘师"}


def _resolve_ab_ref(m_ab: re.Match[str], track: str, labels: Mapping[str, str]) -> str:
    tr = (m_ab.group(1) or track or m_ab.group(2)[0]).upper()
    code, model_raw = m_ab.group(2).upper(), (m_ab.group(3) or "").strip()
    if model_raw:
        return _bot_name(code, {"model_name": model_raw})
    return labels.get(f"{tr}:{code}") or _bot_name(code, {})


def _canonical_bot_label_from_ref(ref: str, *, track: str = "", labels: Optional[Mapping[str, str]] = None) -> str:
    """Resolve a bot reference like 'A:A3', 'A3 · glm-5.3-flash', or 'S1' into canonical display form."""
    text = re.sub(r"^bot:", "", str(ref or "").strip(), flags=re.IGNORECASE)
    if not text:
        return ""
    m_ab = re.fullmatch(r"(?:([AB]):)?([AB]\d+)(?:\s*·\s*(.+))?", text, re.IGNORECASE)
    if m_ab:
        return _resolve_ab_ref(m_ab, track, labels or {})
    m_sp = re.fullmatch(r"(S\d+)(?:\s*·\s*(.+))?", text, re.IGNORECASE)
    if m_sp:
        code, role = m_sp.group(1).upper(), (m_sp.group(2) or "").strip()
        return f"{code} · {role}" if role else _SPECIALIST_BOT_NAMES.get(code, code)
    return _display_bot_text(text, labels or {})


def _binding_bot_label(b: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    tr = str(b.get("track") or "A").upper()
    arm = str(b.get("arm_id") or "").strip()
    key = f"{tr}:{arm}"
    if re.fullmatch(r"(?:[AB]:)?(?:[AB]\d+|S\d+)", arm, re.IGNORECASE) or " · " in labels.get(key, ""):
        return labels.get(key) or _canonical_bot_label_from_ref(arm, track=tr, labels=labels)
    return ""


def _resolve_funnel_owner(
    source: str, bindings: Sequence[Mapping[str, Any]], labels: Mapping[str, str],
) -> Tuple[str, str]:
    """Return (owner_label, source_bot) for a strategy funnel candidate."""
    src = str(source or "").strip()
    if src.lower() not in _NON_BOT_SOURCES:
        resolved = _canonical_bot_label_from_ref(src, labels=labels)
        if resolved:
            return resolved, resolved
    for b in bindings:
        resolved = _binding_bot_label(b, labels)
        if resolved:
            return resolved, resolved
    return "系统种子策略", "系统种子策略"


def _build_funnel_candidate(
    r: sqlite3.Row,
    l2_e: Optional[Mapping[str, Any]],
    l3_e: Optional[Mapping[str, Any]],
    bindings: Sequence[Mapping[str, Any]],
    labels: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    sid = str(r["strategy_id"])
    src = str(r["source"] or "seed")
    b_list = sorted(bindings, key=lambda b: (0 if b["track"] == "A" else 1, b["track"], b["arm_id"]))
    owner_label, source_bot = _resolve_funnel_owner(src, b_list, labels or {})
    return {
        "strategy_id": sid, "name": str(r["name"] or sid), "description": str(r["description"] or ""),
        "source": src, "source_bot": source_bot, "owner_label": owner_label,
        "status": str(r["status"] or "CANDIDATE"),
        "tracks": _parse_tracks_json(r["tracks_json"]), "stage": _derive_funnel_stage(b_list, l2_e, l3_e),
        "bindings": b_list, "l2": _build_funnel_l2_dict(l2_e), "l3": _build_funnel_l3_dict(l3_e),
    }


def _build_weekly_quota(trial_ledger: Mapping[str, Any], ledger_db: Optional[Path], shadow_db: Optional[Path]) -> Dict[str, Any]:
    wb = _as_map(trial_ledger.get("weekly_budget"))
    iso = datetime.now(BJT).date().isocalendar()
    iso_wk = str(wb.get("iso_year_week") or f"{iso.year}-W{iso.week:02d}")
    return {
        "mode": str(wb.get("mode") or "bootstrap"), "global_used": int(wb.get("global_used") or 0),
        "global_cap": int(wb.get("global_cap") or 6), "bot_cap": int(wb.get("bot_cap") or 2),
        "queued_count": _load_queued_weekly_count(ledger_db, shadow_db, iso_wk),
    }


def _put_bot_label(labels: Dict[str, str], key: str, lbl: str) -> None:
    if key not in labels or " · " in lbl:
        labels[key] = lbl


def _collect_funnel_bot_labels(
    db_labels: Mapping[str, str],
    shadow_summary: Optional[Mapping[str, Any]],
    research: Optional[Mapping[str, Any]],
) -> Dict[str, str]:
    labels: Dict[str, str] = dict(db_labels)
    for track in ("A", "B"):
        for arm, book in _track_books_map(_as_map(shadow_summary), track).items():
            _put_bot_label(labels, f"{track}:{arm}", _bot_name(arm, book))
    for pb in _as_seq(_as_map(research).get("bot_playbooks")):
        if isinstance(pb, Mapping) and pb.get("arm_id"):
            arm = str(pb["arm_id"])
            _put_bot_label(labels, f'{pb.get("track") or "A"}:{arm}', _bot_name(arm, pb))
    return labels


def _load_funnel_db_labels(conn: sqlite3.Connection, extra_labels: Optional[Mapping[str, str]]) -> Dict[str, str]:
    db_labels = {
        f"{tr}:{arm}": _bot_name(arm, {"model_name": model})
        for (tr, arm), model in _load_migrated_bot_names(conn).items()
    }
    return {**db_labels, **(extra_labels or {})}


def _read_funnel_db(
    shadow_db: Optional[Path],
    extra_labels: Optional[Mapping[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    conn = _connect_sqlite_ro(shadow_db)
    if conn is None:
        return [], [], dict(extra_labels or {})
    try:
        with closing(conn):
            tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            arm_bindings, by_sid = _read_funnel_bindings(conn, tbls)
            if "strategy_registry" not in tbls:
                return [], arm_bindings, dict(extra_labels or {})
            merged_labels = _load_funnel_db_labels(conn, extra_labels)
            l2_map, l3_map = _read_funnel_evals(conn, tbls)
            s_rows = conn.execute(
                "SELECT strategy_id, name, description, tracks_json, source, status FROM strategy_registry ORDER BY created_at ASC, strategy_id ASC"
            ).fetchall()
            cands = [_build_funnel_candidate(r, l2_map.get(str(r["strategy_id"])), l3_map.get(str(r["strategy_id"])), by_sid.get(str(r["strategy_id"]), []), merged_labels) for r in s_rows]
            return cands, arm_bindings, merged_labels
    except sqlite3.Error:
        return [], [], dict(extra_labels or {})


def _load_strategy_funnel(
    shadow_db: Optional[Path],
    trial_ledger: Mapping[str, Any],
    ledger_db: Optional[Path] = None,
    *,
    shadow_summary: Optional[Mapping[str, Any]] = None,
    research: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    extra_labels = _collect_funnel_bot_labels({}, shadow_summary, research)
    cands, arm_bindings, merged_labels = _read_funnel_db(shadow_db, extra_labels)
    return {
        "candidates": cands,
        "weekly_quota": _build_weekly_quota(trial_ledger, ledger_db, shadow_db),
        "arm_bindings": arm_bindings,
        "bot_labels": merged_labels,
        "summary": {
            "total_candidates": len(cands),
            "l2_passed_count": sum(1 for c in cands if c["l2"].get("passed")),
            "shadow_active_count": sum(1 for c in cands if c["stage"] in ("SHADOW_CHALLENGER", "ACTIVE_INCUMBENT")),
        },
    }


def load_dashboard_state(
    *,
    shadow_db: Optional[Path] = None,
    ledger_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    intel_db: Optional[Path] = None,
    preview_0845: Optional[Mapping[str, Any]] = None,
    action_card_1440: Optional[Mapping[str, Any]] = None,
    trade_date: Optional[str] = None,
    market_phase: Optional[str] = None,
) -> DashboardState:
    """Read-only loader assembling DashboardState from SQLite (mode=ro) and DuckDB (read_only=True)."""
    now = datetime.now(BJT)
    dt = trade_date or now.strftime("%Y-%m-%d")
    phase = market_phase or compute_beijing_market_phase(now)
    try:  # CHANGED: Keep display-only dates compatible with older callers.
        reference = date.fromisoformat(dt)
    except ValueError:
        reference = now.date()
    shadow = _load_shadow_summary(shadow_db, reference.isoformat())
    research = dict(_as_map(_as_map(preview_0845).get("research")))
    market_pulse = _merge_intel_into_state(
        shadow_db, intel_db, reference.isoformat(), research, dict(_as_map(_as_map(preview_0845).get("market_pulse")))
    )
    cutoff = min(now, datetime.combine(reference, dt_time.max, tzinfo=BJT))
    lake = _load_lake_stats(
        lake_dir, shadow["positions"], research, cutoff,
        closed_trades=shadow["closed_trades"], recent_orders=shadow["recent_orders"],
    )
    trial_ledger_data = _load_trial_ledger(ledger_db)
    strategy_funnel = _load_strategy_funnel(
        shadow_db, trial_ledger_data, ledger_db=ledger_db, shadow_summary=shadow, research=research,
    )
    state = DashboardState(
        generated_at=now.isoformat(timespec="seconds"),
        trade_date=dt,
        market_phase=phase,
        preview_0845=dict(preview_0845) if preview_0845 else None,
        market_pulse=market_pulse,  # CHANGED
        research=research,  # CHANGED
        action_card_1440=dict(action_card_1440) if action_card_1440 else None,
        shadow_summary=shadow,  # CHANGED
        trial_ledger=trial_ledger_data,
        lake_stats=lake,  # CHANGED
        strategy_funnel=strategy_funnel,
    )
    if lake_dir is not None:  # CHANGED: read-only lake candles for the stock modal
        _attach_kline_ohlcv(state, Path(lake_dir), cutoff)
    return state


def _fmt_rmb(val: Any) -> str:
    if val is None:
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "—"
    return f"¥{num:,.2f}" if math.isfinite(num) else "—"


def _fmt_cn_turnover(val: Any) -> str:
    """Format RMB turnover using natural Chinese magnitude tiers (亿/千万/百万/万)."""
    if val is None or val == "":
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    sign = "−" if num < 0 else ""
    a = abs(num)
    if a >= 1e8:
        return f"{sign}¥{a / 1e8:.2f} 亿"
    if a >= 1e7:
        return f"{sign}¥{a / 1e7:.2f} 千万"
    if a >= 1e6:
        return f"{sign}¥{a / 1e6:.2f} 百万"
    if a >= 1e4:
        return f"{sign}¥{a / 1e4:.2f} 万"
    return f"{sign}¥{a:.0f}"


def _fmt_pct(val: Any, *, signed: bool = True) -> str:
    if val is None:
        return "—"
    try:
        num = float(val) * 100.0
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    return f"{num:+.2f}%" if signed else f"{num:.2f}%"


def _book_display_return(book: Mapping[str, Any]) -> Any:  # CHANGED
    percent = book.get("return_pct")
    return float(percent) / 100 if percent is not None else book.get("cum_return")


def _fmt_hurdle(val: Any) -> str:
    if val is None:
        return "2.05%"
    txt = f"{float(val) * 100.0:.3f}"
    return (txt[:-1] if txt.endswith("0") else txt) + "%"


def _pnl_class(val: Optional[float]) -> str:
    try:
        num = None if val is None else float(val)
    except (TypeError, ValueError):
        return "neutral"
    if num is None or not math.isfinite(num) or abs(num) < 1e-12:
        return "neutral"
    return "gain" if num > 0 else "loss"


def _as_map(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _as_seq(val: Any) -> Sequence[Any]:
    return val if isinstance(val, (list, tuple)) else ()


def _clamp_pct(num: float) -> float:
    return max(0.0, min(100.0, num))


def _track_label(track: Any) -> str:
    tr = str(track or "A").strip().upper()
    if tr == "A":
        return "A 轨"
    if tr == "B":
        return "B 轨"
    return f"{tr} 轨"


def _translate_event_type(ev: Any) -> str:
    raw = str(ev or "").strip()
    up = raw.upper()
    mapping = {
        "NORMAL": "常规主板",
        "ST": "风险警示 ST",
        "IPO_DAY1": "核准制首日",
        "IPO": "注册制新股",
        "DELISTING_DAY1": "退市整理首日",
        "RELISTING_DAY1": "恢复上市首日",
    }
    if up in mapping:
        return mapping[up]
    return cninfo_event_label(raw) if raw else "—"


def _display_brand(value: Any) -> str:  # CHANGED
    return re.sub(r"ashare_sim", "TapeLock", str(value or ""), flags=re.IGNORECASE)


def _translate_source(src: Any) -> str:
    raw = str(src or "").strip()
    mapping = {
        "CNINFO": "巨潮资讯",
        "CCTV": "央视财经",
        "WSCN": "华尔街见闻",
        "WALLSTREETCN": "华尔街见闻",
    }
    return mapping.get(raw.upper(), _display_brand(raw))  # CHANGED


def _translate_feature_mode(mode: Any) -> str:
    raw = str(mode or "").strip()
    mapping = {
        "combined": "全特征融合",
        "numeric_only": "纯量价特征",
        "event_only": "纯公告事件",
    }
    return mapping.get(raw.lower(), raw or "—")


def _translate_strategy_family(family: Any) -> str:
    raw = str(family or "").strip()
    mapping = {
        "event_mom_v3": "事件动量 v3",
        "mean_rev_v2": "均值回归 v2",
        "cninfo_drift": "公告漂移",
        "event_mom": "事件动量",
        "mom_v1": "动量策略 v1",
    }
    return mapping.get(raw.lower(), raw or "—")


# v6.4 Interactive Spatial Glass Edition — GitHub 2D->3D Click-to-Inspect + Optical Liquid Glass
# Apple Stocks macOS/visionOS x Linear x Stripe x @kitesmotion x @desdivj

_SESSION_WINDOWS = (
    ("00:00", "盘前"),
    ("09:15", "早盘竞价"),
    ("09:30", "早盘交易"),
    ("11:30", "午间休市"),
    ("13:00", "午盘交易"),
    ("14:57", "收盘竞价"),
    ("15:00", "等待结算"),
    ("15:30", "盘后归档"),
)
_SESSION_STATES = ("closed", "auction", "trading", "break", "trading", "auction", "break", "closed")


def _session_state_key(active_idx: int, phase_detail: str) -> str:
    if "竞价" in phase_detail or "执行窗口" in phase_detail:
        return "auction"
    if 0 <= active_idx < len(_SESSION_STATES):
        return _SESSION_STATES[active_idx]
    return "closed"

_BOT_NAMES_ZH = {
    "incumbent": "现任冠军·大资金",
    "challenger": "挑战者·大资金",
    "challenger-01": "挑战者01·大资金",
    "challenger_01": "挑战者01·大资金",
    "chall_1": "挑战者01·大资金",
    "challenger-02": "挑战者02·大资金",
    "challenger_02": "挑战者02·大资金",
    "chall_2": "挑战者02·大资金",
    "passive null": "主板被动基准",
    "passive_null": "主板被动基准",
    "cash": "纯现金基准",
    "micro-canary": "3000元极微轨",
    "micro_canary": "3000元极微轨",
}

_ORDER_TYPE_ZH = {"RANGE": "区间限价", "MARKET": "市价委托", "LIMIT": "限价委托"}
_ORDER_STATUS_ZH = {
    "FILLED": "已成交",
    "PARTIAL": "部分成交",
    "REJECTED": "已拒单",
    "CANCELLED": "已撤单",
    "PENDING": "待成交",
}

_LAKE_TABLE_ZH = {
    "fact_daily_bfq": "日线不复权行情主表",
    "fact_cninfo_events": "巨潮公告双时态表",
    "fact_financials_pit": "时点对齐财务指标表",
    "fact_corp_actions": "分红送转除权表",
    "dim_calendar": "主板交易日历表",
    "dim_instrument": "主板标的主档（含退市）",
    "dim_regime_limits": "涨跌停制度演进表",
}

_ERA_NOTES_ZH = {
    "Pre-price-limit era": "沪深开市初期无涨跌幅限制",
    "Standard Main Board +/-10%": "沪深主板普通股实施 ±10% 涨跌停",
    "Main Board ST/*ST +/-5%": "【历史旧规】1998-04-22 ~ 2026-07-05 主板风险警示（ST/*ST）曾实施 ±5%（2026-07-06 起已改为 ±10%）",
    "Main Board risk-warning +/-10% (Apr 24, 2026 CSRC/SSE/SZSE reform)": "主板风险警示（ST/*ST）现行涨跌幅为 ±10%（2026-07-06 起实施，与普通主板统一）",
    "Pre-registration Main Board IPO day-1 +44%/-36% cap": "核准制时期主板新股首日 +44% / -36% 限价",
    "Registration-era Main Board IPO first 5 trading days no price limit": "全面注册制主板新股前 5 个交易日不设涨跌幅限制",
    "First day of delisting arrangement period: no price limit": "退市整理期首日不设涨跌幅限制",
    "First day of relisting: no price limit": "重新上市首日不设涨跌幅限制",
}

_DEFAULT_INDICES = (
    {"name": "上证指数", "last": None, "pct": None},
    {"name": "深证成指", "last": None, "pct": None},
    {"name": "沪深300", "last": None, "pct": None},
    {"name": "主板指数", "last": None, "pct": None},
)

_REGIME_MILESTONES = (
    ("1990-12-19", "开市初期", "无涨跌幅限制", "沪深开市早期价格自由波动"),
    ("1996-12-16", "主板 ±10%", "T+1 / ±10%", "主板普通股全面实施 ±10% 涨跌停"),
    ("1998-04-22", "历史旧规 · ST ±5%", "旧规 ST ±5%", "历史旧规（1998-04-22 ~ 2026-07-05）：风险警示标的曾实行 ±5%，现已由 ±10% 替代"),
    ("2007-01-01", "时点对齐财报", "严格时点对齐", "新会计准则全市场季度报告按公告日对齐"),
    ("2023-04-10", "全面注册制", "新股前5日不设限", "主板新股上市前 5 个交易日不设涨跌幅限制"),
    ("2026-07-06", "现行规则 · ST ±10%", "主板 ST ±10%（现行）", "主板风险警示（ST/*ST）现行涨跌幅为 ±10%（2026-07-06 起实施，与普通主板统一）"),
)

GLOSSARY: Dict[str, Dict[str, str]] = {
    "DSR": {
        "what": "Deflated Sharpe Ratio（紧缩夏普比率），在扣除多重假设检验偏差与非正态收益偏度/峰度后评估真实超额信噪比的概率值。",
        "purpose": "在 L2 沙盒门禁中过滤因反复试错、参数挖掘产生的虚假高夏普策略。",
        "standard": "≥ 0.95 通过 L2 门禁；越接近 1.00 代表统计显著性越强，低于 0.95 直接拦截。",
    },
    "PBO": {
        "what": "Probability of Backtest Overfitting（回测过拟合概率），基于组合对称交叉验证测算样本内最优策略在样本外落入后半区的概率。",
        "purpose": "在 L2 沙盒阶段识别参数过拟合风险，防止仅适配历史噪音的策略进入 L3 盲测。",
        "standard": "越接近 0 越好；TapeLock 默认 L2 门禁要求 ≤ 0.50（至少 4 条独立真实策略且满足 8 个有效区块，否则置空不否决），高于 0.50 即判过拟合。",
    },
    "J(π)": {
        "what": "策略 π 相对基准（passive_null 与 incumbent）的配对净对数增长率下界，已扣除双边交易成本与滑点（用于旧版 L3 兼容校验及实时影子晋级比较）。",
        "purpose": "衡量样本外相对基准与现金的增量复合收益；新版 L3 盲测已改用单一可执行同轨基准的劣化 e-process 检验，不再以 J(π) > 0 作为新版锁箱前提。",
        "standard": "旧版 L3 记录与实时影子配对比较要求 J(π) > 0；新版 L3 盲测在 cap100_slip15 下仅检验单一基准劣化 e-process（α = 0.01）。",
    },
    "AST / 因果 / 置换": {
        "what": "L1 静态代码安全与信号合法性三联检：AST 语法树白名单审查、前缀因果性（无未来函数）校验与标的置换不变性检验。",
        "purpose": "在回测前零容忍拦截越权系统调用、未来信息泄露及依赖特定股票代码排序的伪信号。",
        "standard": "三项必须全部通过（✓）；任一项失败（✗）即直接拒绝，不计入后续回测与 L3 试错。",
    },
    "Purged Walk-Forward CV": {
        "what": "带清洗期（Purge）与隔离带（Embargo）的滚动前向交叉验证，在训练与验证切片间剔除重叠持仓窗口。",
        "purpose": "消除 A 股 T+1 与多日持仓周期下的跨期标签泄漏，给出可信的样本外收益与夏普分布。",
        "standard": "多折样本外累计收益与均值夏普稳定为正，且各折间方差受控、无单一极端年份驱动。",
    },
    "一次性盲测锁箱": {
        "what": "Single-burn Cohort Lockbox：恰为 60 个交易日严格封存的盲测窗口，只写不改（append-only），按 (strategy_family, track) 原子化一次性核销并保留全局窗口重叠保护。",
        "purpose": "防止对同一批样本外数据反复调参偷看或换哈希重放，保证 L3 晋级裁决的独立性与可审计性。",
        "standard": "新版 L3 在 cap100_slip15 下对单一可执行同轨基准执行劣化 e-process（α = 0.01，阈值 100.0，无 DSR/4×2 LCB，不造模拟滑点缺口流）；NO_TRADES 与 B 轨正向不可行证据不烧箱，旧版收据保留原版本校验。",
    },
    "每周配额": {
        "what": "按 ISO 自然周动态调节的 L3 盲测预算上限，区分冷启动期（2/6）与稳态期（1/3），且每批锁箱最多容纳 3 次试错。",
        "purpose": "在多 Bot 并发进化时控制全局多重检验膨胀速度，避免一周内耗尽稀缺的盲测锁箱批次。",
        "standard": "冷启动单策略 2 次/周、全局 6 次/周；进入稳态后收紧至单策略 1 次/周、全局 3 次/周，超出自动排队。",
    },
    "e-process": {
        "what": "任意时刻有效序贯检验：新版 L3 盲测使用单一基准劣化流（vs_benchmark，α = 0.01）；实时影子盘护栏保留三路监控流（vs_cash、vs_passive_null、excess_adverse_cost，α = 0.01）。",
        "purpose": "在 L3 盲测中判定策略是否相对同轨基准显著劣化，在影子/实盘中持续监测失效并触发自动降级保护。",
        "standard": "L3 单流阈值 100.0（未触发且轨迹完整有效方可绑入影子）；影子三流阈值 300.0（任一流突破即降级为 DEMOTED_SELL_ONLY）。",
    },
    "passive_null": {
        "what": "无 Alpha 的 A 股主板被动基准对照账户（A 轨多票流动性篮子；B 轨先过滤买价与涨停价 ≤ 29.50 元再按流动性取单槽，遵守相同 T+1 与涨跌停物理约束）。",
        "purpose": "作为同轨可执行零假设参照系，剥离市场 Beta 涨跌；新版 L3 在 cap100_slip15 下仅与该同轨基准进行劣化 e-process 比较。",
        "standard": "新版 L3 允许熊市相对跑赢但绝对收益为负；旧版 L3 与影子盘仍保留原配对比较规则。",
    },
    "incumbent / challenger": {
        "what": "现任冠军（incumbent）为当前主执行策略；影子挑战者（challenger）为通过 L3 后在影子盘并行赛马的候选策略。",
        "purpose": "实现零人工审批的影子盘双轨赛马与灰度替换，确保只有实盘执行一致且胜出的策略才能接管主仓。",
        "standard": "challenger 须完成规定交易日与闭环核验（B 轨 5 日 + 1 闭环 / A 轨 10 日 + 2 闭环）且净值胜出方可晋位。",
    },
    "夏普比率": {
        "what": "Sharpe Ratio，策略超额年化收益率与年化波动率之比，衡量承担单位总风险所获得的超额回报。",
        "purpose": "横向对比不同候选策略与实盘账户的风险调整后收益质量，避免高波动博弈。",
        "standard": "样本外与影子盘 > 1.0 属良好，> 1.5 属优秀；若 < 0.5 或显著低于样本内则触发衰减预警。",
    },
    "最大回撤": {
        "what": "Max Drawdown，统计期内策略净值从阶段最高点回落到后续最低点的最大幅度（含浮亏）。",
        "purpose": "衡量极端不利行情下的本金受损深度与资金曲线承受力，控制账户尾部风险。",
        "standard": "A 轨主仓位力争控制在 12% 以内，超过 15% 需重点复盘；影子盘单笔与组合均实时跟踪回撤。",
    },
    "Track A / Track B": {
        "what": "TapeLock 双轨影子验证体系：Track A 为 10 万元主探索资金池；Track B 为 3,000 元单槽极微实盘核验轨（买价 ≤ 29.50 元且计入 2.05% 成本门槛）。",
        "purpose": "兼顾多标的组合容量验证（Track A）与极小资金整手买入门槛下的真实摩擦检验（Track B）。",
        "standard": "A 轨需 10 个交易日 + 2 笔完整闭环；B 轨需 5 个交易日 + 1 笔完整闭环，且单票买价与最小佣金摩擦均不超限。",
    },
    "T+1": {
        "what": "A 股现货交易交收制度：当日买入的股份下一交易日方可卖出，当日可用可卖数量独立核算。",
        "purpose": "确保影子盘与回测引擎严格遵守 A 股隔日交割约束，杜绝日内高频回转的虚假收益。",
        "standard": "当日新买入仓位可卖数量必须为 0（显示 T+1 锁定），次日开盘后自动解锁为可卖。",
    },
    "滑点/容量压力测试": {
        "what": "在 L3 盲测中以 100%/50% 容量系数（cap100/050）交叉 15 bps/40 bps 滑点冲击（slip15/40）进行的极端摩擦压力矩阵。",
        "purpose": "检验策略对冲击成本与流动性萎缩的敏感度，淘汰仅在零摩擦或理想成交价下盈利的脆弱策略。",
        "standard": "在 cap050 × slip40 严苛压力下仍保持 J(π) > 0 且收益结构不崩塌方为稳健。",
    },
}

GLOSSARY_SECTIONS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    (
        "l1_l2",
        "L1/L2 沙盒门禁",
        ("AST / 因果 / 置换", "Purged Walk-Forward CV", "DSR", "PBO"),
    ),
    (
        "l3_risk",
        "L3 盲测锁箱与风控",
        ("一次性盲测锁箱", "J(π)", "每周配额", "滑点/容量压力测试", "e-process", "passive_null", "incumbent / challenger"),
    ),
    (
        "live_physics",
        "实盘收益与交易物理",
        ("Track A / Track B", "T+1", "夏普比率", "最大回撤"),
    ),
)


def _glossary_term(label: str, key: str, *, cls: str = "") -> str:
    """Render an inline glossary trigger button with dotted underline and subtle ? pill."""
    if key not in GLOSSARY:
        return _esc(label)
    extra = f" {cls}" if cls else ""
    return (
        f'<button type="button" class="glossary-trig{extra}" '
        f'data-glossary-key="{_esc(key)}" aria-haspopup="dialog" '
        f'aria-label="查看指标说明：{_esc(key)}">'
        f'<span class="glossary-lbl">{_esc(label)}</span>'
        f'<span class="glossary-q" aria-hidden="true">?</span>'
        f'</button>'
    )


def _match_bot_alias(candidate: str) -> Optional[str]:
    low = candidate.lower()
    if low in _BOT_NAMES_ZH:
        return _BOT_NAMES_ZH[low]
    if low.startswith(("challenger", "chall_")):
        digits = "".join(ch for ch in low if ch.isdigit())
        if digits:
            return f"挑战者{digits.zfill(2)}·大资金"
    return None


_MODEL_NAMES = ("GLM 5.3 Flash", "Mimo V2.6 Pro", "Gemini 4 Neon", "Gemini 4 Hydrogen", "Deepseek V4 Flash")  # CHANGED


def _canonical_model_name(model: str) -> str:  # CHANGED
    compact = re.sub(r"[\s-]+", "", model).lower()
    for name in _MODEL_NAMES:
        if name.replace(" ", "").lower() == compact:
            return name
    return " ".join(word.capitalize() for word in model.split())


def _bot_name(arm: str, book: Mapping[str, Any]) -> str:
    code = str(arm or "").strip().rsplit(":", 1)[-1]  # CHANGED
    raw = str(book.get("model_name") or book.get("name") or "").strip()  # CHANGED
    if re.fullmatch(r"[AB]\d+", code, re.IGNORECASE):  # CHANGED
        code = code.upper()
        model = re.sub(rf"^(?:[AB]:)?{code}(?:\s*·\s*|$)", "", raw, flags=re.IGNORECASE)
        model = _canonical_model_name(model)
        return f"{code} · {model}" if model else code
    for candidate in (raw, code):  # CHANGED
        matched = _match_bot_alias(candidate)
        if matched:
            return matched
    return raw or code or "未标注策略"  # CHANGED


def _arm_slot_base_label(arm: str) -> Optional[str]:
    """Return the canonical Chinese slot title for incumbent/challenger arena arms, else None."""
    low = str(arm or "").strip().rsplit(":", 1)[-1].lower()
    if low == "incumbent":
        return "现任冠军"
    if low == "challenger":
        return "挑战者"
    if low.startswith(("challenger", "chall_")):
        digits = "".join(ch for ch in low if ch.isdigit())
        return f"挑战者{digits.zfill(2)}" if digits else "挑战者"
    return None


def _funnel_binding_index(
    state: DashboardState,
) -> tuple[Dict[tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    funnel = _as_map(state.strategy_funnel)
    bindings_by_key: Dict[tuple[str, str], Dict[str, Any]] = {}
    for b in _as_seq(funnel.get("arm_bindings")):
        if not isinstance(b, Mapping):
            continue
        tr = str(b.get("track") or "A").strip().upper()
        arm = re.sub(r"^(?:[AB]):", "", str(b.get("arm_id") or "").strip(), flags=re.IGNORECASE)
        if arm:
            bindings_by_key[(tr, arm)] = dict(b)
    cands_by_id = {
        str(c["strategy_id"]): dict(c)
        for c in _as_seq(funnel.get("candidates"))
        if isinstance(c, Mapping) and c.get("strategy_id")
    }
    return bindings_by_key, cands_by_id, {str(k): str(v) for k, v in _as_map(funnel.get("bot_labels")).items()}


def _resolve_strategy_owner_label(
    cand: Optional[Mapping[str, Any]],
    binding: Mapping[str, Any],
    labels: Mapping[str, str],
) -> str:
    """Resolve canonical owner bot label for a bound strategy."""
    if cand and cand.get("owner_label"):
        return str(cand["owner_label"]).strip()
    owner, _ = _resolve_funnel_owner(str((cand or {}).get("source") or ""), [binding], labels)
    return owner


def _format_arena_slot_label(
    track: str,
    arm: str,
    binding: Optional[Mapping[str, Any]],
    cands_by_id: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
) -> Optional[str]:
    base = _arm_slot_base_label(arm)
    if base is None:
        return None
    if not binding:
        return f"{base}（空缺 · 待 L3 晋升）"
    sid = str(binding.get("strategy_id") or "").strip()
    cand = cands_by_id.get(sid)
    strat_disp = str((cand or {}).get("name") or sid).strip() or sid
    owner = _resolve_strategy_owner_label(cand, binding, labels)
    return f"{base} · {strat_disp}（{owner}）"


def _has_binding_context(state: DashboardState) -> bool:
    return bool(state.strategy_funnel) or bool(_as_map(state.shadow_summary).get("connected"))


def _collect_playbook_labels(state: DashboardState, labels: Dict[str, str]) -> None:
    for playbook in _as_seq(_as_map(state.research).get("bot_playbooks")):
        if not isinstance(playbook, Mapping) or not playbook.get("arm_id"):
            continue
        arm = str(playbook["arm_id"])
        key = f'{playbook.get("track") or "A"}:{arm}'
        label = _bot_name(arm, playbook)
        if key not in labels or " · " in label:
            labels[key] = label


def _apply_arena_slot_labels(state: DashboardState, labels: Dict[str, str]) -> None:
    bindings_by_key, cands_by_id, _ = _funnel_binding_index(state)
    for tr, arm in bindings_by_key:
        labels.setdefault(f"{tr}:{arm}", _bot_name(arm, {}))
    for key in list(labels):
        if ":" not in key:
            continue
        tr, arm = key.split(":", 1)
        slot_lbl = _format_arena_slot_label(tr, arm, bindings_by_key.get((tr, arm)), cands_by_id, labels)
        if slot_lbl is not None:
            labels[key] = slot_lbl


def _dashboard_bot_labels(state: DashboardState) -> Dict[str, str]:  # CHANGED
    _, _, funnel_labels = _funnel_binding_index(state)
    labels: Dict[str, str] = dict(funnel_labels)
    sh = _as_map(state.shadow_summary)
    for track in ("A", "B"):
        for arm, book in _track_books_map(sh, track).items():
            labels[f"{track}:{arm}"] = _bot_name(arm, book)
    for k in _as_map(sh.get("nav_series")):
        if ":" in k and k not in labels:
            labels[k] = _bot_name(k.split(":", 1)[1], {})
    _collect_playbook_labels(state, labels)
    if _has_binding_context(state):
        _apply_arena_slot_labels(state, labels)
    return labels


def _row_bot_label(row: Mapping[str, Any], labels: Mapping[str, str]) -> str:  # CHANGED
    arm = str(row.get("arm_id") or "")
    return labels.get(f'{row.get("track") or "A"}:{arm}') or _bot_name(arm, row)


def _display_bot_text(value: Any, labels: Mapping[str, str]) -> str:  # CHANGED
    text = re.sub(r"\b[AB]:([AB]\d+)\b", r"\1", _display_brand(value), flags=re.IGNORECASE)
    models = {label.split(" · ", 1)[1] for label in labels.values() if " · " in label}
    for model in sorted(models | set(_MODEL_NAMES), key=len, reverse=True):
        pattern = r"[ \t-]*".join(re.escape(word) for word in model.split())
        text = re.sub(rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])", lambda _: model, text, flags=re.IGNORECASE)
    return text


def _deployed_ratio(equity: Any, cash: Any) -> float:
    if equity is None or cash is None or float(equity) <= 0.0:
        return 0.0
    return _clamp_pct(100.0 * (1.0 - float(cash) / float(equity)))


def _pt_ret_pct(pt: Mapping[str, Any]) -> float:
    raw = pt.get("cum_return")
    return float(raw if raw is not None else float(pt.get("nav", 1.0)) - 1.0) * 100.0


def _chart_value(pt: Mapping[str, Any], metric: str) -> float:
    return _pt_ret_pct(pt) if metric == "return" else float(pt[metric])


def _monotone_slopes(coords: Sequence[tuple[float, float]]) -> tuple[List[float], List[float]]:
    n = len(coords)
    dx = [coords[i + 1][0] - coords[i][0] for i in range(n - 1)]
    sec = [(coords[i + 1][1] - coords[i][1]) / dx[i] if abs(dx[i]) > 1e-9 else 0.0 for i in range(n - 1)]
    m = [
        sec[0],
        *[
            2.0 * sec[i - 1] * sec[i] / (sec[i - 1] + sec[i]) if sec[i - 1] * sec[i] > 0.0 else 0.0
            for i in range(1, n - 1)
        ],
        sec[-1],
    ]
    for i, s in enumerate(sec):
        if abs(s) <= 1e-12:
            m[i] = m[i + 1] = 0.0
            continue
        hypot = ((m[i] / s) ** 2 + (m[i + 1] / s) ** 2) ** 0.5
        if hypot > 3.0:
            scale = 3.0 / hypot
            m[i], m[i + 1] = m[i] * scale, m[i + 1] * scale
    return dx, m


def _svg_n(val: float) -> str:
    txt = f"{val:.1f}"
    return txt[:-2] if txt.endswith(".0") else txt


def _smooth_bezier_path(coords: Sequence[tuple[float, float]]) -> str:
    """Build a monotone-clamped smooth cubic Bezier SVG path with relative segments."""
    n = len(coords)
    if n == 0:
        return ""
    if n == 1:
        return f"M{_svg_n(coords[0][0])},{_svg_n(coords[0][1])}"
    if n == 2:
        (x0, y0), (x1, y1) = coords
        dx, dy = x1 - x0, y1 - y0
        hx = _svg_n(dx * 0.5)
        return f"M{_svg_n(x0)},{_svg_n(y0)}c{hx},0 {hx},{_svg_n(dy)} {_svg_n(dx)},{_svg_n(dy)}"
    dx, m = _monotone_slopes(coords)
    parts = [f"M{_svg_n(coords[0][0])},{_svg_n(coords[0][1])}"]
    for i in range(n - 1):
        h = dx[i] / 3.0
        step_x = coords[i + 1][0] - coords[i][0]
        step_y = coords[i + 1][1] - coords[i][1]
        parts.append(
            f"c{_svg_n(h)},{_svg_n(m[i] * h)} "
            f"{_svg_n(step_x - h)},{_svg_n(step_y - m[i + 1] * h)} {_svg_n(step_x)},{_svg_n(step_y)}"
        )
    return "".join(parts)


def _pick_track_a_fallback(track_a: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    ranked_a = sorted(
        ((k, _as_map(v)) for k, v in track_a.items() if k not in ("passive_null", "cash")),
        key=lambda kv: (-float(kv[1].get("cum_return") or 0.0), kv[0]),
    )
    return ranked_a[0] if ranked_a else ("incumbent", {})


def _is_challenger_arm(arm: str) -> bool:
    base = _arm_slot_base_label(arm)
    return base is not None and base != "现任冠军"


def _find_challenger_entry(
    track_a: Mapping[str, Any],
    arms: Mapping[str, Any],
    bound_arms: Optional[set[str]] = None,
) -> tuple[str, Mapping[str, Any]]:
    bound = bound_arms or set()
    challengers = [(str(k), _as_map(v)) for k, v in track_a.items() if _is_challenger_arm(str(k))]
    if challengers:
        challengers.sort(
            key=lambda kv: (0 if kv[0] in bound else 1, -float(kv[1].get("cum_return") or 0.0), kv[0])
        )
        return challengers[0]
    if "A:challenger" in arms:
        return "challenger", _as_map(arms.get("A:challenger"))
    return "challenger", {}


def _find_challenger_book(track_a: Mapping[str, Any], arms: Mapping[str, Any]) -> Mapping[str, Any]:
    return _find_challenger_entry(track_a, arms)[1]


def _has_real_nav_history(nav_map: Mapping[str, Any], key: str) -> bool:
    pts = _as_seq(nav_map.get(key))
    real_pts = [
        p for p in pts
        if isinstance(p, Mapping) and str(p.get("settle_quality") or "").upper() != "BOOK_MARK"
    ]
    return len(real_pts) > 1


def _real_track_a_arms(track_a: Mapping[str, Any], nav_map: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in track_a.items():
        if k in ("incumbent", "passive_null", "cash"):
            continue
        if _has_real_nav_history(nav_map, f"A:{k}"):
            out[k] = v
    return out


def _resolve_incumbent_arm(
    track_a: Mapping[str, Any], arms: Mapping[str, Any], nav_map: Mapping[str, Any],
) -> tuple[str, Mapping[str, Any]]:
    inc = _as_map(track_a.get("incumbent") or arms.get("A:incumbent"))
    if not track_a:
        return "incumbent", inc
    if not inc:
        return _pick_track_a_fallback(track_a)
    if not _has_real_nav_history(nav_map, "A:incumbent"):
        real_a = _real_track_a_arms(track_a, nav_map)
        if real_a:
            return _pick_track_a_fallback(real_a)
    return "incumbent", inc


def _extract_shadow_overview(sh: Mapping[str, Any], bound_arms: Optional[set[str]] = None) -> Dict[str, Any]:
    raw_sess = sh.get("sessions_completed")
    sessions = int(raw_sess if raw_sess is not None else sh.get("sessions", 0))
    min_sess = int(sh.get("min_sessions") or sh.get("gate_target") or 10)
    track_gates = _as_map(sh.get("track_gates"))
    gate_a = _as_map(track_gates.get("A"))
    gate_b = _as_map(track_gates.get("B"))
    track_a = _as_map(_as_map(sh.get("tracks")).get("A"))
    arms = _as_map(sh.get("arms"))
    inc_key, inc = _resolve_incumbent_arm(track_a, arms, _as_map(sh.get("nav_series")))
    null_arm = _as_map(track_a.get("passive_null") or arms.get("A:passive_null"))
    chall_key, chall_book = _find_challenger_entry(track_a, arms, bound_arms=bound_arms)
    return {
        "sessions": sessions,
        "min_sess": min_sess,
        "sessions_a": int(gate_a.get("sessions", sessions)),
        "target_a": int(gate_a.get("target_sessions", 10)),
        "rt_a": int(gate_a.get("round_trips", 0)),
        "distinct_a": int(gate_a.get("distinct_entries", 0)),
        "target_rt_a": int(gate_a.get("target_round_trips", 2)),
        "sessions_b": int(gate_b.get("sessions", 0)),
        "target_b": int(gate_b.get("target_sessions", 5)),
        "rt_b": int(gate_b.get("round_trips", 0)),
        "target_rt_b": int(gate_b.get("target_round_trips", 1)),
        "inc": inc,
        "inc_key": f"A:{inc_key}",
        "null": null_arm,
        "chall_key": f"A:{chall_key}",
        "chall": chall_book,
    }


def _active_session_info(state: DashboardState) -> tuple[int, str]:
    hhmm = state.generated_at[11:16] if len(state.generated_at) >= 16 else "14:40"
    try:
        weekday = date.fromisoformat(state.trade_date).weekday()
    except ValueError:
        weekday = 7
    if state.market_pulse.get("is_trading_day") is False or weekday >= 5:
        return -1, state.market_phase
    active = max((i for i, (start, _) in enumerate(_SESSION_WINDOWS) if start <= hhmm), default=0)
    start, lbl = _SESSION_WINDOWS[active]
    end = _SESSION_WINDOWS[active + 1][0] if active + 1 < len(_SESSION_WINDOWS) else "24:00"
    return active, f"{lbl} {start}–{end}"


def _mini_spark_svg(
    pct: Optional[float], seed_txt: str, series: Any = None, *, width: int = 30, height: int = 12, css_cls: str = "ticker-spark"
) -> str:
    if isinstance(series, (list, tuple)) and len(series) >= 2:
        vals = [float(v) for v in series[-12:]]
    else:
        bias = max(-1.0, min(1.0, float(pct or 0.0) * 16.0))
        h = sum(ord(ch) for ch in seed_txt)
        wave = (0.0, 0.24, -0.14, 0.40, 0.16, 0.66, 1.0)
        vals = [w * bias + (((h + i * 19) % 7) - 3) * 0.035 for i, w in enumerate(wave)]
    lo, hi = min(vals), max(vals)
    pad_x, pad_y = 1.5, 2.0
    usable_w, usable_h = max(4.0, width - pad_x * 2), max(4.0, height - pad_y * 2)
    step = usable_w / (len(vals) - 1)
    if hi - lo < 1e-6:
        coords = [(pad_x + step * i, height * 0.5) for i in range(len(vals))]
    else:
        span = max(hi - lo, 1e-4)
        coords = [(pad_x + step * i, (height - pad_y) - usable_h * (v - lo) / span) for i, v in enumerate(vals)]
    return (
        f'<svg viewBox="0 0 {width} {height}" class="{css_cls} {_pnl_class(pct)}" aria-hidden="true">'
        f'<path d="{_smooth_bezier_path(coords)}"/></svg>'
    )


def _render_progress_arc(sessions: int, target: int) -> str:
    pct = max(0.0, min(1.0, sessions / max(1, target)))
    r = 42.0
    circ = 2.0 * 3.1415926535 * r
    offset = circ * (1.0 - pct)
    return (
        f'<svg viewBox="0 0 100 100" shape-rendering="geometricPrecision" class="progress-arc" aria-hidden="true">'
        f'<circle cx="50" cy="50" r="42" class="arc-track"/>'
        f'<circle cx="50" cy="50" r="42" class="arc-fill" stroke-dasharray="{circ:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 50 50)"/>'
        f'<text x="50" y="51" text-anchor="middle" dominant-baseline="central" class="arc-label num">{int(round(pct * 100))}%</text>'
        f'</svg>'
    )


def _ticker_index_items(state: DashboardState) -> List[Dict[str, Any]]:
    indices = _as_seq(_as_map(state.market_pulse).get("indices")) or _DEFAULT_INDICES
    return [
        {"code": "", "name": idx.get("name") or "指数", "price": idx.get("last"), "pct": idx.get("pct"), "spark": idx.get("spark")}
        for idx in indices[:4]
    ]


_COMMON_STOCK_NAMES = {
    "600519": "贵州茅台", "600030": "中信证券", "600036": "招商银行", "601318": "中国平安",
    "000858": "五粮液", "600900": "长江电力", "002415": "海康威视", "601398": "工商银行",
    "601166": "兴业银行", "000001": "平安银行", "600276": "恒瑞医药", "601899": "紫金矿业",
    "000333": "美的集团", "600887": "伊利股份", "601225": "陕西煤业", "000034": "神州数码",
    "600487": "亨通光电", "600489": "中金黄金", "603019": "中科曙光", "603799": "华友钴业",
    "002156": "通富微电", "600570": "恒生电子", "603986": "兆易创新", "600522": "中天科技",
    "601179": "中国西电", "000938": "紫光股份", "000977": "浪潮信息", "002050": "三花智控",
    "600601": "方正科技", "600026": "中远海能", "600547": "山东黄金", "600988": "赤峰黄金",
    "601138": "工业富联", "601688": "华泰证券", "603119": "浙江荣泰", "603236": "移远通信",
    "603893": "瑞芯微", "000603": "盛达资源", "002077": "大港股份", "002185": "华天科技",
    "002463": "沪电股份", "002475": "立讯精密", "002716": "湖南白银", "002815": "崇达技术",
}


def _merge_symbol_names_map(lookup: Dict[str, str], raw_map: Mapping[str, Any]) -> None:
    for k, v in raw_map.items():
        ks, vs = str(k or "").strip(), str(v or "").strip()
        if ks and vs and vs != ks:
            lookup[ks] = vs
            lookup[ks.split(".")[-1]] = vs


def _merge_symbol_names_from_items(lookup: Dict[str, str], items: Sequence[Any]) -> None:
    for item in items:
        if not isinstance(item, Mapping):
            continue
        sym = str(item.get("symbol") or "").strip()
        code = str(item.get("code_6") or sym.split(".")[-1]).strip()
        nm = str(item.get("name") or "").strip()
        if not nm or nm in (sym, code):
            continue
        if sym:
            lookup[sym] = nm
        if code:
            lookup[code] = nm


def _build_stock_name_lookup(state: DashboardState) -> Dict[str, str]:
    lookup: Dict[str, str] = dict(_COMMON_STOCK_NAMES)
    _merge_symbol_names_map(lookup, _as_map(_as_map(state.research).get("symbol_names")))
    card = _as_map(state.action_card_1440)
    sources: List[Any] = [
        *_as_seq(_as_map(state.shadow_summary).get("positions")),
        *_as_seq(_as_map(state.shadow_summary).get("closed_trades")),
        *_as_seq(_as_map(state.shadow_summary).get("recent_orders")),
        *_as_seq(_as_map(state.market_pulse).get("watchlist")),
        *_as_seq(_as_map(state.preview_0845).get("sell_only_holdings")),
        *_as_seq(card.get("sell_steps")),
        *_as_seq(card.get("buy_steps")),
    ]
    _merge_symbol_names_from_items(lookup, sources)
    return lookup


def _resolve_stock_name(raw_name: Any, sym: str, code: str, lookup: Mapping[str, str]) -> str:
    nm = str(raw_name or "").strip()
    if nm and nm not in (sym, code):
        return nm
    return lookup.get(sym) or lookup.get(code) or code or sym


def _ticker_held_items(state: DashboardState, lookup: Mapping[str, str]) -> tuple[List[Dict[str, Any]], set[str]]:
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for pos in _as_seq(state.shadow_summary.get("positions")):
        sym = str(pos.get("symbol") or pos.get("code_6") or "")
        code = str(pos.get("code_6") or sym.split(".")[-1])
        if not code or code in seen:
            continue
        seen.add(code)
        items.append({
            "code": code, "name": _resolve_stock_name(pos.get("name"), sym, code, lookup),
            "price": _pick(pos, "live_price", "avg_cost"), "pct": pos.get("unrealized_pct"), "spark": pos.get("spark"),
        })
    return items, seen


# Symbol-only watchlist seeds. Wave 4 removed the fabricated prices/percentages that used to be
# rendered as if they were live quotes; a code without a real quote shows an em dash instead.
_DEFAULT_WATCHLIST = (
    ("600519", "贵州茅台"),
    ("600030", "中信证券"),
    ("600036", "招商银行"),
    ("601318", "中国平安"),
    ("000858", "五粮液"),
    ("600900", "长江电力"),
    ("002415", "海康威视"),
    ("601398", "工商银行"),
    ("601166", "兴业银行"),
    ("000001", "平安银行"),
    ("600276", "恒瑞医药"),
    ("601899", "紫金矿业"),
    ("000333", "美的集团"),
    ("600887", "伊利股份"),
)


def _ticker_watchlist_items(state: DashboardState, seen: set[str], lookup: Mapping[str, str]) -> List[Dict[str, Any]]:
    extra: List[Dict[str, Any]] = []
    mp_watch = _as_seq(_as_map(state.market_pulse).get("watchlist"))
    for w in mp_watch:
        sym = str(w.get("symbol") or w.get("code_6") or "")
        code = str(w.get("code_6") or sym.split(".")[-1])
        if code and code not in seen:
            seen.add(code)
            extra.append({
                "code": code, "name": _resolve_stock_name(w.get("name"), sym, code, lookup),
                "price": _pick(w, "live_price", "price", "last"), "pct": w.get("pct"), "spark": w.get("spark"),
            })
    for code, name in _DEFAULT_WATCHLIST:
        if len(seen) >= 14:
            break
        if code not in seen:
            seen.add(code)
            # No fabricated quote: price/pct stay empty until a real quote exists.
            extra.append({"code": code, "name": name, "price": None, "pct": None, "spark": None})
    return extra


def _ticker_stock_items(state: DashboardState) -> List[Dict[str, Any]]:
    lookup = _build_stock_name_lookup(state)
    items, seen = _ticker_held_items(state, lookup)
    card = _as_map(state.action_card_1440)
    for step in (*_as_seq(card.get("sell_steps")), *_as_seq(card.get("buy_steps"))):
        sym = str(step.get("symbol") or step.get("code_6") or "")
        code = str(step.get("code_6") or sym.split(".")[-1])
        if code and code not in seen:
            seen.add(code)
            items.append({
                "code": code, "name": _resolve_stock_name(step.get("name"), sym, code, lookup),
                "price": step.get("ref_price"), "pct": step.get("pct"), "spark": None,
            })
    items.extend(_ticker_watchlist_items(state, seen, lookup))
    return items


def _modal_stock_codes(state: DashboardState) -> List[str]:  # CHANGED
    """Every 6-digit code that can open the stock modal: ticker/search, holdings, blotter, events."""
    codes: List[str] = []
    seen: set[str] = set()

    def add(raw: Any, symbol: Any = "") -> None:
        sym = str(symbol or "").strip().lower()
        digits = str(raw or "").strip() or (sym.partition(".")[2] if "." in sym else "")
        if re.fullmatch(r"\d{6}", digits) and digits not in seen:
            seen.add(digits)
            codes.append(digits)

    for item in _ticker_stock_items(state):
        add(item.get("code"))
    sh = _as_map(state.shadow_summary)
    # Closed trades render as plain text (no modal button), so they are candle targets only when a
    # position, blotter row or event already makes them reachable elsewhere in this union.
    for row in (*_as_seq(sh.get("positions")), *_as_seq(sh.get("recent_orders"))):
        add(row.get("code_6"), row.get("symbol"))
    res = _as_map(state.research)
    for row in _as_seq(res.get("held_stock_announcements")):
        add(row.get("code_6") or row.get("code"), row.get("symbol"))
    event_dates, events_by_date = _build_events_by_date(state)
    for event_date in event_dates:
        for row in events_by_date[event_date]:
            add(row.get("code_6") or row.get("code"), row.get("symbol"))
    return codes


def _ticker_item_attrs(code: str, name: str, val: Any, pct: Optional[float]) -> tuple[str, str, str]:
    if not code:
        return "", 'data-ticker-index="1"', f"查看 {name} 市场脉搏"
    px_attr = f"{float(val):.4f}" if val is not None else ""
    pct_attr = f"{pct:.6f}" if pct is not None else ""
    attr = f'data-ticker-code="{_esc(code)}" data-stock-name="{_esc(name)}" data-stock-px="{px_attr}" data-stock-pct="{pct_attr}"'
    return f'<span class="ticker-code mono">{_esc(code)}</span>', attr, f"查看 {code} {name} 日K线与数据详情"


def _render_ticker_item(it: Mapping[str, Any]) -> str:
    code, name, val = str(it.get("code") or ""), str(it.get("name") or ""), it.get("price")
    px = "—" if val is None else (f"¥{float(val):,.2f}" if code else f"{float(val):,.2f}")
    pct = _opt_float(it.get("pct"))
    spark = _mini_spark_svg(pct, code or name, it.get("spark"), width=38, height=15, css_cls="ticker-spark")
    code_html, attr, aria = _ticker_item_attrs(code, name, val, pct)
    return (
        f'<button type="button" class="ticker-item" {attr} aria-label="{_esc(aria)}">'
        f'{code_html}<span class="ticker-name">{_esc(name)}</span>'
        f'<span class="ticker-px num">{_esc(px)}</span>'
        f'<span class="ticker-pct num {_pnl_class(pct)}">{_esc(_fmt_pct(pct))}</span>{spark}</button>'
    )


def _render_ticker_strip(state: DashboardState) -> str:
    items = [*_ticker_index_items(state), *_ticker_stock_items(state)]
    group_html = "".join(_render_ticker_item(it) for it in items)
    return (
        f'<div class="ticker-strip" role="region" aria-label="实时行情滚动条">'
        f'<div class="ticker-track">'
        f'<div class="ticker-group">{group_html}</div>'
        f'<div class="ticker-group" aria-hidden="true">{group_html}</div>'
        f'</div></div>'
    )


def _render_pulse_indices_grid(indices: Sequence[Mapping[str, Any]]) -> str:
    cells = []
    for idx in indices[:4]:
        last_val = f"{float(idx['last']):,.2f}" if idx.get("last") is not None else "—"
        pct = float(idx["pct"]) if idx.get("pct") is not None else None
        cells.append(
            f'<div class="pop-idx-item"><span class="pop-idx-name">{_esc(idx.get("name"))}</span>'
            f'<strong class="pop-idx-val num">{_esc(last_val)}</strong>'
            f'<span class="pop-idx-pct num {_pnl_class(pct)}">{_esc(_fmt_pct(pct))}</span></div>'
        )
    return "".join(cells)


def _render_session_steps(active_idx: int) -> str:
    cells = []
    for i, (start, label) in enumerate(_SESSION_WINDOWS):
        end = _SESSION_WINDOWS[i + 1][0] if i + 1 < len(_SESSION_WINDOWS) else "24:00"
        cur = ' aria-current="step"' if i == active_idx else ""
        st = _SESSION_STATES[i]
        cells.append(
            f'<span class="session-step" data-start="{start}" data-session-state="{st}"{cur}>'
            f'<strong><i class="step-dot" aria-hidden="true"></i>{label}</strong><small class="mono">{start}–{end}</small></span>'
        )
    return "".join(cells)


def _pulse_breadth_fields(mp: Mapping[str, Any]) -> tuple[float, str, str, str, str]:
    adv, dec = mp.get("advancers"), mp.get("decliners")
    adv_num, dec_num = int(adv or 0), int(dec or 0)
    has_bd = adv is not None or dec is not None
    adv_pct = _clamp_pct(100.0 * adv_num / max(1, adv_num + dec_num)) if has_bd else 50.0
    adv_txt, dec_txt = (f"涨 {adv_num:,}", f"跌 {dec_num:,}") if has_bd else ("涨 —", "跌 —")
    lim_up, lim_dn = mp.get("limit_up"), mp.get("limit_down")
    has_lim = lim_up is not None or lim_dn is not None
    limits = f"涨停 {int(lim_up or 0)} / 跌停 {int(lim_dn or 0)}" if has_lim else "涨停 — / 跌停 —"
    return adv_pct, f"{adv_txt} / {dec_txt}", limits, adv_txt, dec_txt


def _pulse_summary_from_map(state: DashboardState, mp: Mapping[str, Any]) -> Dict[str, Any]:
    indices = _as_seq(mp.get("indices")) or _DEFAULT_INDICES
    adv_pct, breadth, limits, adv_txt, dec_txt = _pulse_breadth_fields(mp)
    lead = indices[0]
    fallback_dt = str(mp.get("trade_date") or state.trade_date)
    return {
        "indices": indices,
        "lead_short": str(lead.get("name") or "上证").replace("指数", ""),
        "lead_pct": float(lead["pct"]) if lead.get("pct") is not None else None,
        "adv_pct": adv_pct,
        "adv_txt": adv_txt,
        "dec_txt": dec_txt,
        "breadth": breadth,
        "limits": limits,
        "broken": _fmt_pct(_pick(mp, "broken_board_rate", "broken_limit_up_rate"), signed=False),
        "ts": str(_pick(mp, "updated_at", default=f"{fallback_dt} {state.generated_at[11:16]}".strip())),
        "holiday": str(mp.get("is_trading_day") is False).lower(),
    }


def _pulse_summary_fields(state: DashboardState) -> Dict[str, Any]:
    return _pulse_summary_from_map(state, _as_map(state.market_pulse))


def _render_breadth_segments(adv_pct: float) -> str:
    up_w = _clamp_pct(adv_pct)
    dn_w = _clamp_pct(100.0 - up_w)
    up_seg = f'<i class="bd-up" style="flex:{up_w:.1f} 1 0%"></i>' if up_w > 0.4 else ""
    dn_seg = f'<i class="bd-down" style="flex:{dn_w:.1f} 1 0%"></i>' if dn_w > 0.4 else ""
    return f"{up_seg}{dn_seg}"


def _render_breadth_ring_svg(adv_pct: float) -> str:
    circ = 2.0 * 3.1415926535 * 42.0
    gap = 17.5
    usable = circ - 2.0 * gap
    up_len = max(7.0, min(usable - 7.0, usable * (_clamp_pct(adv_pct) / 100.0)))
    dn_len = max(7.0, usable - up_len)
    dn_off = -(up_len + gap)
    pct_num = int(round(_clamp_pct(adv_pct)))
    return (
        f'<svg class="breadth-ring-svg" width="30" height="30" viewBox="0 0 100 100" shape-rendering="geometricPrecision" aria-hidden="true">'
        f'<circle cx="50" cy="50" r="42" class="ring-track"/>'
        f'<g transform="rotate(-90 50 50)">'
        f'<circle cx="50" cy="50" r="42" class="ring-arc-up" stroke-dasharray="{up_len:.2f} {circ:.2f}" stroke-dashoffset="0"/>'
        f'<circle cx="50" cy="50" r="42" class="ring-arc-dn" stroke-dasharray="{dn_len:.2f} {circ:.2f}" stroke-dashoffset="{dn_off:.2f}"/>'
        f'</g>'
        f'<text x="50" y="51" text-anchor="middle" dominant-baseline="central" class="ring-pct num">{pct_num}</text>'
        f'</svg>'
    )


def _render_pulse_popover_and_trigger(state: DashboardState) -> str:
    p = _pulse_summary_fields(state)
    bd_segs = _render_breadth_segments(p["adv_pct"])
    trig_title = f'{p["lead_short"]} {_fmt_pct(p["lead_pct"])} · {p["breadth"]}'
    return f"""
    <div class="pulse-anchor">
      <button type="button" id="pulse-trigger" class="pulse-trigger" aria-expanded="false" aria-controls="pulse-popover" aria-label="市场广度：{_esc(trig_title)}，点击展开市场脉搏" title="{_esc(trig_title)}">
        <span class="pulse-pill-content">
          <span class="pulse-trig-idx">{_esc(p["lead_short"])} <strong class="num {_pnl_class(p["lead_pct"])}">{_esc(_fmt_pct(p["lead_pct"]))}</strong></span>
          <span class="pulse-sep" aria-hidden="true">·</span>
          <span class="pulse-bd-stack">
            <span class="pulse-trig-bd num"><span class="bd-txt-up">{_esc(p["adv_txt"])}</span><span class="bd-slash"> / </span><span class="bd-txt-down">{_esc(p["dec_txt"])}</span></span>
            <span class="mini-breadth" aria-hidden="true">{bd_segs}</span>
          </span>
          <svg class="chev-ico" width="13" height="13" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </span>
        <span class="pulse-ring-content" aria-hidden="true">{_render_breadth_ring_svg(p["adv_pct"])}</span>
      </button>
    </div>"""


def _is_lake_sync_running(sync_status: str) -> bool:
    up = sync_status.upper()
    return "RUNNING" in up or "IN_PROGRESS" in up or "回填" in sync_status


def _is_lake_date_current(lk: Mapping[str, Any], latest_dt: str, trade_date: str) -> bool:
    if "last_daily_date" in lk:  # CHANGED
        return bool(lk.get("today_ingested"))
    if lk.get("today_ingested"):
        return True
    return bool(latest_dt and trade_date and latest_dt >= str(trade_date))


def _resolve_lake_ingest_badge(state: DashboardState) -> tuple[str, str, str, str]:
    """Return (dot_css_class, kpi_status_text, popover_status_text, latest_trade_date)."""
    lk = state.lake_stats or {}
    sync_status = str(lk.get("last_sync_status") or "未连接")
    latest_dt = str(lk.get("last_daily_date") or lk.get("date_max") or lk.get("last_sync_date") or "").strip().replace("—", "")  # CHANGED
    latest_clean = latest_dt or "—"
    if _is_lake_date_current(lk, latest_dt, state.trade_date):
        return "dot-green", "今日已入库", f"已入库 ({latest_clean})", latest_clean
    if _is_lake_sync_running(sync_status):  # CHANGED
        return "dot-blue", "回填中", "回填中", latest_clean
    return "dot-amber", "待盘后入库", "待盘后同步", latest_clean


def _render_pulse_popover(state: DashboardState) -> str:
    pulse_dates, pulse_by_date = _build_pulse_by_date(state)
    cur_dt = pulse_dates[0] if pulse_dates else state.trade_date
    active_mp = pulse_by_date.get(cur_dt, state.market_pulse) if pulse_dates else state.market_pulse
    p = _pulse_summary_from_map(state, _as_map(active_mp))
    active_idx, _ = _active_session_info(state)
    bd_segs = _render_breadth_segments(p["adv_pct"])
    dot_cls, _, pop_ingest_txt, _ = _resolve_lake_ingest_badge(state)
    switcher = _render_date_switcher(
        "pulse",
        "pulse-date-select",
        pulse_dates,  # CHANGED
        selected=cur_dt,
        today=state.trade_date,  # CHANGED
        aria_label="选择市场脉搏日期",
    )
    return f"""
    <div id="pulse-popover" class="pulse-popover" role="dialog" aria-label="市场脉搏与北京时间交易日程" hidden>
      <div class="pop-head">
        <div class="pop-head-title"><strong>市场脉搏</strong><span class="muted mono" id="pulse-meta-ts">{_esc(state.market_phase)} · {_esc(p["ts"])} 北京时间</span></div>
        {switcher}
      </div>
      <div class="pop-indices" id="pulse-indices-grid">{_render_pulse_indices_grid(p["indices"])}</div>
      <div class="pop-breadth-row" id="pulse-breadth-row">
        <div class="pop-breadth-meta"><span class="num" id="pulse-breadth-text">{_esc(p["breadth"])}</span><span class="muted num" id="pulse-limits-text">{_esc(p["limits"])} · 炸板率 {p["broken"]}</span></div>
        <div class="pop-breadth-bar" id="pulse-breadth-bar" aria-hidden="true">{bd_segs}</div>
      </div>
      <div class="pulse-history-list" id="pulse-history-list" hidden></div>
      <div class="pop-divider"></div>
      <div class="pop-subhead"><span>北京时间交易日程</span><span class="mono muted">{_esc(state.trade_date)}</span></div>
      <div class="session-grid" data-market-date="{_esc(state.trade_date)}" data-holiday="{p["holiday"]}" aria-label="北京时间交易日程">{_render_session_steps(active_idx)}</div>
      <div class="pop-foot-ingest"><span class="lake-status-sub"><i class="lake-health-dot {dot_cls}" aria-hidden="true"></i>今日行情入库</span><strong class="mono">{_esc(pop_ingest_txt)}</strong></div>
    </div>"""


def _render_nav_search() -> str:
    return """
          <div id="nav-search-wrap" class="nav-search-wrap">
            <div class="nav-search-shell">
              <button id="cmd-trigger" type="button" class="nav-search-btn" aria-expanded="false" aria-controls="cmd-dropdown" aria-label="搜索股票、策略或视图" title="搜索 (Ctrl+K / /)">
                <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7.2" cy="7.2" r="4.6" stroke="currentColor" stroke-width="1.55"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.55" stroke-linecap="round"/></svg>
              </button>
              <input id="cmd-input" class="nav-search-input" type="search" autocomplete="off" spellcheck="false" placeholder="&#x2005;搜索代码 / 名称 / 策略…" aria-label="搜索股票、策略或页面" tabindex="-1" />
              <kbd id="search-esc-hint" class="search-esc-hint mono" aria-hidden="true">Esc</kbd>
            </div>
            <div id="cmd-dropdown" class="cmd-dropdown" role="dialog" aria-label="快捷搜索结果" hidden>
              <div id="cmd-list" class="cmd-list" role="listbox" aria-label="搜索结果"></div>
              <div class="cmd-foot muted"><span>↑↓ 选择 · Enter 打开</span><span class="mono">Esc 收起</span></div>
            </div>
          </div>"""


def _render_nav_bar(state: DashboardState) -> str:
    active_idx, phase_detail = _active_session_info(state)
    parts = phase_detail.split(" ", 1)
    phase_lbl, phase_time = parts[0], (parts[1] if len(parts) > 1 else "")
    s_key = _session_state_key(active_idx, phase_detail)
    time_html = f'<span class="live-time mono">{_esc(phase_time)}</span>' if phase_time else ""
    tabs_spec = (
        ("tab-action", "view-action", "执行总览", True),
        ("tab-holdings", "view-holdings", "各策略持仓", False),
        ("tab-shadow", "view-shadow", "影子盘核验", False),
        ("tab-ledger", "view-ledger", "进化台账", False),
        ("tab-lake", "view-lake", "历史行情库", False),
    )
    base_tabs = "".join(
        f'<button id="{tid}" type="button" class="tab-btn" role="tab" '
        f'aria-selected="{"true" if sel else "false"}" aria-controls="{vid}">{lbl}</button>'
        for tid, vid, lbl, sel in tabs_spec
    )
    return f"""
    <header class="nav-bar" role="banner">
      <div class="nav-inner">
        <div class="nav-brand">
          <span class="brand-mark" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 20 20" fill="none"><path d="M5.2 4.2v2.2m0 5.6v3.2" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" opacity="0.55"/><rect x="3.6" y="6.4" width="3.2" height="5.6" rx="1.1" fill="currentColor" opacity="0.52"/><path d="M10 3.2v2.3m0 6.1v3.8" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" opacity="0.78"/><rect x="8.4" y="5.5" width="3.2" height="6.1" rx="1.1" fill="currentColor" opacity="0.82"/><path d="M14.8 2.4v2.1m0 6.4v4.1" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><rect x="13.2" y="4.5" width="3.2" height="6.4" rx="1.1" fill="currentColor"/><path d="M3 16.8h14" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" opacity="0.32"/></svg></span>
          <span class="brand-name">TapeLock</span>
          <span class="nav-vsep" aria-hidden="true"></span>
          <button type="button" id="live-status-btn" class="live-status" data-session-state="{s_key}" aria-label="交易状态：{_esc(phase_lbl)}，点击查看全天 8 时段状态" title="点击查看 8 时段交易状态说明"><i class="live-dot" aria-hidden="true"></i><span class="live-phase">{_esc(phase_lbl)}</span>{time_html}</button>
          <span id="sync-ts" hidden>{_esc(state.trade_date)} · {_esc(state.generated_at)}</span>
        </div>
        <nav class="nav-tabs" role="tablist" aria-label="终端页面">
          <span class="nav-tab-pill" aria-hidden="true"></span>{base_tabs}
        </nav>
        <div class="nav-actions">
          {_render_nav_search()}
          {_render_pulse_popover_and_trigger(state)}
          <button type="button" id="nav-glossary-btn" class="icon-btn glossary-nav-btn" data-glossary-modal-open aria-label="打开指标说明" title="指标说明">
            <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="8" cy="8" r="6.2" stroke="currentColor" stroke-width="1.4"/><path d="M6.4 6.2a1.7 1.7 0 0 1 3.2.7c0 1.1-1.6 1.4-1.6 2.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="11.8" r="0.8" fill="currentColor"/></svg>
            <span class="theme-text">指标说明</span>
          </button>
          <button id="theme-toggle" type="button" class="icon-btn" aria-label="切换浅色外观" title="切换浅色外观">
            <svg class="theme-icon icon-sun" width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="3" stroke="currentColor" stroke-width="1.45"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"/></svg>
            <svg class="theme-icon icon-moon" width="16" height="16" viewBox="0 0 16 16" fill="none"><path d="M13.2 10.2A5.6 5.6 0 0 1 5.8 2.8a5.8 5.8 0 1 0 7.4 7.4Z" stroke="currentColor" stroke-width="1.45" stroke-linejoin="round"/></svg>
            <span class="theme-text">浅色</span>
          </button>
        </div>
      </div>
    </header>"""


def _hero_short_name(key: str) -> str:
    _, arm = key.split(":", 1)
    return _bot_name(arm, {}).replace("·大资金", "")


def _hero_active_series(
    nav_map: Mapping[str, Sequence[Mapping[str, Any]]], metric: str
) -> List[tuple[str, str, str, Sequence[Mapping[str, Any]]]]:
    series = _filter_shadow_series(nav_map, metric)
    non_cash = [item for item in series if item[2] != "series-cash"]
    return non_cash or series


def _hero_multi_geom(
    active: Sequence[tuple[str, str, str, Sequence[Mapping[str, Any]]]], metric: str
) -> tuple[List[str], Dict[str, float]]:
    dates = sorted({pt["trade_date"] for _, _, _, pts in active for pt in pts})
    all_vals = [_chart_value(pt, metric) for _, _, _, pts in active for pt in pts]
    if metric != "total_equity":
        all_vals.append(0.0)
    v_min, v_max = min(all_vals), max(all_vals)
    pad = max(0.25 if metric == "return" else 500.0, (v_max - v_min) * 0.12)
    geom = {
        "lo": v_min - pad, "span": (v_max - v_min) + 2.0 * pad,
        "pad_l": 4.0, "pad_t": 14.0, "plot_w": 914.0, "plot_h": 176.0, "svg_w": 980.0, "svg_h": 224.0,
    }
    return dates, geom


def _render_hero_axes(dates: Sequence[str], g: Mapping[str, float], metric: str) -> str:
    parts = []
    for k in range(4):
        y = g["pad_t"] + g["plot_h"] * k / 3.0
        tv = g["lo"] + g["span"] * (1.0 - k / 3.0)
        lbl = f"{tv:+.1f}%" if metric == "return" else f"¥{tv:,.0f}"
        parts.append(
            f'<line x1="{g["pad_l"]:.1f}" y1="{y:.2f}" x2="{g["pad_l"] + g["plot_w"]:.1f}" y2="{y:.2f}" class="chart-grid"/>'
            f'<text x="{g["svg_w"] - 4:.1f}" y="{y + 3.5:.2f}" text-anchor="end" class="chart-axis num">{lbl}</text>'
        )
    if metric != "total_equity" and g["lo"] < 0.0 < (g["lo"] + g["span"]):
        zy = g["pad_t"] + g["plot_h"] * (1.0 - (0.0 - g["lo"]) / g["span"])
        parts.append(f'<line x1="{g["pad_l"]:.1f}" y1="{zy:.2f}" x2="{g["pad_l"] + g["plot_w"]:.1f}" y2="{zy:.2f}" class="chart-zero"/>')
    n_pts = len(dates)
    for idx in sorted({round((n_pts - 1) * k / 3.0) for k in range(4)}):
        tx = g["pad_l"] + g["plot_w"] * (idx / max(1, n_pts - 1))
        anchor = "start" if idx == 0 else ("end" if idx == n_pts - 1 else "middle")
        parts.append(f'<text x="{tx:.2f}" y="{g["svg_h"] - 6:.1f}" text-anchor="{anchor}" class="chart-axis date-tick mono">{_esc(dates[idx])}</text>')
    return "".join(parts)


def _render_hero_series_parts(
    item: tuple[str, str, str, Sequence[Mapping[str, Any]]], focus_key: str,
    date_idx: Mapping[str, int], g: Mapping[str, float], metric: str,
) -> tuple[str, str, str]:
    key, _, cls, pts = item
    s_pts = sorted(pts, key=lambda p: p["trade_date"])
    focused = key == focus_key
    short = _hero_short_name(key)
    last_val = _chart_value(s_pts[-1], metric)
    last_txt = f"{last_val:+.2f}%" if metric == "return" else f"¥{last_val:,.0f}"
    pill = (
        f'<button type="button" class="hero-legend-pill{" focused" if focused else ""}" '
        f'data-hero-series="{_esc(key)}" data-series-cls="{cls}" aria-pressed="{"true" if focused else "false"}">'
        f'<i class="legend-swatch {cls}"></i><span>{_esc(short)}</span><strong class="num">{_esc(last_txt)}</strong></button>'
    )
    denom = max(1, len(date_idx) - 1)
    coords = [
        (g["pad_l"] + g["plot_w"] * (date_idx[pt["trade_date"]] / denom),
         g["pad_t"] + g["plot_h"] * (1.0 - (_chart_value(pt, metric) - g["lo"]) / g["span"]))
        for pt in s_pts
    ]
    line_d = _smooth_bezier_path(coords)
    base_y = g["pad_t"] + g["plot_h"]
    f_cls = " focused" if focused else ""
    area_d = f"{line_d} L{coords[-1][0]:.1f},{base_y:.1f} L{coords[0][0]:.1f},{base_y:.1f} Z" if focused else ""
    lx = coords[-1][0]  # CHANGED
    draw_cls = " draw-curve" if focused or cls in ("series-inc", "series-c1") else ""
    curve_grp = (
        f'<g class="hero-series-group {cls}{f_cls}" data-hero-group="{_esc(key)}" data-x0="{coords[0][0]:.1f}" data-x1="{lx:.1f}">'
        f'<path d="{line_d}" class="hero-series-line {cls}{draw_cls}"/></g>'  # CHANGED
    )
    return pill, area_d, curve_grp


def _pick_hero_focus(
    valid: Sequence[tuple[str, str, str, Sequence[Mapping[str, Any]]]],
    preferred_key: Optional[str] = None,
) -> tuple[str, str]:
    if preferred_key:
        for item in valid:
            if item[0] == preferred_key:
                return item[0], item[2]
    for item in valid:
        if item[0] == "A:incumbent":
            return item[0], item[2]
    return valid[0][0], valid[0][2]


def _render_hero_chart_svg(
    nav_map: Mapping[str, Sequence[Mapping[str, Any]]],
    metric: str,
    *,
    preferred_focus: Optional[str] = None,
) -> str:
    hidden = " hidden" if metric != "return" else ""
    valid = [item for item in _hero_active_series(nav_map, metric) if len(item[3]) >= 2]
    if not valid:
        return f'<div class="hero-chart-pane empty-state" data-hero-metric="{metric}"{hidden}>至少需要两个交易日的净值数据以绘制权益曲线。</div>'
    focus_key, _ = _pick_hero_focus(valid, preferred_focus)
    return f'<div class="hero-chart-pane" data-hero-metric="{_esc(metric)}" data-hero-focus="{_esc(preferred_focus or focus_key)}" data-lazy-chart="1"{hidden}></div>'


def _render_band_bar(
    ref: float, lo: float, hi: float, abort_px: Optional[float] = None, *, side: str = "buy"
) -> str:
    has_abort = abort_px is not None and abort_px > 0
    lo_pos, hi_pos = (10.0, 74.0) if has_abort else (10.0, 90.0)
    frac = max(0.0, min(1.0, (ref - lo) / (hi - lo))) if hi > lo else 0.5
    ref_pos = lo_pos + (hi_pos - lo_pos) * frac
    zone_w = hi_pos - lo_pos
    abort_dot = ""
    readout = f"参考 ¥{ref:.2f} · 区间 ¥{lo:.2f}–{hi:.2f}"
    if has_abort:
        ab_pos = 90.0 if abort_px >= hi else _clamp_pct(lo_pos + zone_w * max(0.0, (abort_px - lo) / max(hi - lo, 0.01)))
        abort_dot = f'<i class="band-abort" style="left:{ab_pos:.1f}%" title="高开撤单 &gt;{abort_px:.2f}"></i>'
        readout = f"参考 ¥{ref:.2f} · 高开撤单 &gt;¥{abort_px:.2f}"
    return (
        f'<div class="band-wrap {side}" aria-label="限价带 {lo:.2f} 到 {hi:.2f}">'
        f'<div class="band-track">'
        f'<span class="band-zone" style="left:{lo_pos:.1f}%;width:{zone_w:.1f}%"></span>'
        f'<i class="band-dot" style="left:{ref_pos:.1f}%"></i>{abort_dot}'
        f'<span class="band-readout num" style="left:{ref_pos:.1f}%">{readout}</span>'
        f'</div>'
        f'<div class="band-labels num"><span>低 {lo:.2f}</span><span>参考 {ref:.2f}</span><span>高 {hi:.2f}</span></div>'
        f'</div>'
    )


def _render_copy_all_btn(sells: Sequence[Mapping[str, Any]], buys: Sequence[Mapping[str, Any]]) -> str:
    texts = [str(x["broker_text"]) for x in [*sells, *buys] if x.get("broker_text")]
    return f'<button type="button" class="btn-subtle copy-btn" data-copy="{_esc(chr(10).join(texts))}">复制全部执行单</button>' if texts else ""


def _render_sell_exec_row(s: Mapping[str, Any]) -> str:
    band = s.get("limit_band") or [0, 0]
    lo, hi, ref = float(band[0]), float(band[1]), float(s.get("ref_price", 0))
    shares = int(s.get("shares", 0))
    odd = " · 零股清仓" if (s.get("odd_lot") or shares % 100 != 0) else ""
    code = str(s.get("code_6", ""))
    return (
        f'<div class="exec-row"><div class="exec-row-top">'
        f'<span class="dir-tag sell">01 先卖</span>'
        f'<button type="button" class="stock-link exec-stock-btn mono code-text" data-stock-modal="{_esc(code)}" data-stock-px="{ref:.4f}">{_esc(code)}</button>'
        f'<span class="exec-qty num">{shares:,} 股{odd}</span>'
        f'<button type="button" class="copy-inline copy-btn" data-copy="{_esc(s.get("broker_text", ""))}">复制</button></div>'
        f'{_render_band_bar(ref, lo, hi, side="sell")}'
        f'<div class="exec-meta num"><span>释放 T+0 {_esc(_fmt_rmb(s.get("expected_freed_t0_cash")))}</span>'
        f'<span class="muted">费用 {_esc(_fmt_rmb(s.get("est_fee")))}</span></div></div>'
    )


def _render_buy_exec_row(b: Mapping[str, Any]) -> str:
    band = b.get("limit_band") or [0, 0]
    lo, hi, ref = float(band[0]), float(band[1]), float(b.get("ref_price", 0))
    abort_px = float(b.get("gap_abort_price", 0))
    code = str(b.get("code_6", ""))
    return (
        f'<div class="exec-row"><div class="exec-row-top">'
        f'<span class="dir-tag buy">02 后买</span>'
        f'<button type="button" class="stock-link exec-stock-btn mono code-text" data-stock-modal="{_esc(code)}" data-stock-px="{ref:.4f}">{_esc(code)}</button>'
        f'<span class="exec-qty num">{int(b.get("shares", 0)):,} 股（{int(b.get("lots", 0))} 手）</span>'
        f'<button type="button" class="copy-inline copy-btn" data-copy="{_esc(b.get("broker_text", ""))}">复制</button></div>'
        f'{_render_band_bar(ref, lo, hi, abort_px, side="buy")}'
        f'<div class="exec-meta num"><span>高开撤单 &gt;{_esc(f"{abort_px:.2f}")}</span>'
        f'<span class="muted">费用 {_esc(_fmt_rmb(b.get("est_fee")))}</span></div></div>'
    )


def _format_hurdle_status(alpha: Optional[float], hurdle: float, passed: bool) -> tuple[str, str, str]:
    if alpha is None:
        return "—", "门槛覆盖 —", "今日无候选信号"
    cov_pct = int(round(100.0 * max(0.0, alpha) / max(hurdle, 1e-6)))
    diff_pct = (alpha - hurdle) * 100.0
    diff_lbl = f"超出 {diff_pct:+.3f}% · 达标" if passed else f"距门槛 {diff_pct:+.3f}% · 观望"
    return f"{alpha * 100.0:+.3f}%", f"门槛覆盖 {cov_pct}%", diff_lbl


def _micro_hurdle_metrics(tb_chk: Mapping[str, Any]) -> Dict[str, Any]:
    raw_h, raw_a = tb_chk.get("required_hurdle"), tb_chk.get("predicted_alpha")
    hurdle = 0.0205 if raw_h is None else float(raw_h)
    alpha = None if raw_a is None else float(raw_a)
    alpha_num = alpha or 0.0
    scale_top = max(hurdle * 1.32, alpha_num * 1.15, 0.03)
    passed = alpha is not None and alpha >= hurdle
    alpha_txt, cov_lbl, diff_lbl = _format_hurdle_status(alpha, hurdle, passed)
    return {
        "alpha_txt": alpha_txt, "hurdle_txt": _fmt_hurdle(raw_h),
        "hurdle_pos": _clamp_pct(100.0 * hurdle / scale_top),
        "alpha_pct": _clamp_pct(100.0 * max(0.0, alpha_num) / scale_top),
        "fill_cls": ("sub", "pass")[passed], "diff_cls": ("muted", "gain")[passed],
        "cov_lbl": cov_lbl, "diff_lbl": diff_lbl,
    }


def _track_books_map(sh: Mapping[str, Any], track: str) -> Dict[str, Mapping[str, Any]]:
    books: Dict[str, Mapping[str, Any]] = {}
    for arm, book in _as_map(_as_map(sh.get("tracks")).get(track)).items():
        if arm not in ("cash", "passive_null") and isinstance(book, Mapping):
            books[str(arm)] = book
    prefix = f"{track}:"
    for key, book in _as_map(sh.get("arms")).items():
        if key.startswith(prefix) and isinstance(book, Mapping):
            arm = key.split(":", 1)[1]
            if arm not in ("cash", "passive_null"):
                books.setdefault(arm, book)
    return books


def _snapshot_ret_eq(book: Mapping[str, Any], last_pt: Mapping[str, Any], eq: Any) -> tuple[Any, Any]:
    ret = book.get("cum_return")
    if ret is None and last_pt:
        ret = last_pt.get("cum_return")
        if ret is None and last_pt.get("nav") is not None:
            ret = float(last_pt["nav"]) - 1.0
    if eq is None and last_pt:
        eq = last_pt.get("total_equity")
    return ret, eq


def _build_bot_snapshot(
    track: str, arm: str, book: Mapping[str, Any],
    positions: Sequence[Mapping[str, Any]], nav_map: Mapping[str, Any],
) -> Dict[str, Any]:
    held = _arm_held_positions(positions, track, arm)
    eq, cash, exp_pct = _resolve_live_book_equity_and_exposure(positions, track, arm, book)
    pts = _as_seq(nav_map.get(f"{track}:{arm}"))
    last_pt = pts[-1] if pts and isinstance(pts[-1], Mapping) else {}
    ret, eq = _snapshot_ret_eq(book, last_pt, eq)
    return {
        "series_key": f"{track}:{arm}",
        "arm_id": arm,
        "name": _bot_name(arm, book),
        "equity": None if eq is None else float(eq),
        "cash": None if cash is None else float(cash),
        "cum_return": None if ret is None else float(ret),
        "return_pct": book.get("return_pct"),  # CHANGED
        "position_pct": 0.0 if exp_pct is None else float(exp_pct),
        "holding_count": len(held),
        "can_focus": len(pts) >= 2,
    }


def _collect_track_bot_snapshots(sh: Mapping[str, Any], track: str, *, limit: int = 3) -> List[Dict[str, Any]]:
    books = _track_books_map(sh, track)
    positions = _as_seq(sh.get("positions"))
    nav_map = _as_map(sh.get("nav_series"))
    items = [_build_bot_snapshot(track, arm, book, positions, nav_map) for arm, book in books.items()]
    items.sort(key=lambda x: (x["cum_return"] is None, -(x["cum_return"] or 0.0), -(x["equity"] or 0.0), x["arm_id"]))
    return items[:limit]


def _render_micro_bot_rows(bots: Sequence[Mapping[str, Any]], empty_text: str) -> str:
    if not bots:
        return f'<div class="micro-bot-empty muted">{_esc(empty_text)}</div>'
    rows: List[str] = []
    for idx, b in enumerate(bots, 1):
        ret = _book_display_return(b)  # CHANGED
        ret_cls = _pnl_class(ret)
        pos_pct = float(b.get("position_pct") or 0.0)
        hold_n = int(b.get("holding_count") or 0)
        meta_txt = f"仓 {pos_pct:.0f}% · {hold_n} 持仓"
        can_focus = bool(b.get("can_focus"))
        tag = "button" if can_focus else "div"
        t_attr = ' type="button"' if can_focus else ""
        focus_attr = (
            f' data-micro-focus="{_esc(b["series_key"])}" aria-pressed="false" title="点击在左侧主图聚焦该策略"'
            if can_focus
            else ""
        )
        rows.append(
            f'<{tag}{t_attr} class="micro-bot-row"{focus_attr}>'
            f'<span class="micro-bot-rank num">{idx}</span>'
            f'<span class="micro-bot-name">{_esc(b["name"])}</span>'
            f'<span class="micro-bot-nav num">{_esc(_fmt_rmb(b.get("equity")))}</span>'
            f'<span class="micro-bot-ret num {ret_cls}">{_esc(_fmt_pct(ret))}</span>'
            f'<span class="micro-bot-pos num muted">{_esc(meta_txt)}</span>'
            f'</{tag}>'
        )
    return "".join(rows)


def _render_track_b_micro_pane(
    tb: Mapping[str, Any], tb_chk: Mapping[str, Any], ov: Mapping[str, Any], b_bots: Sequence[Mapping[str, Any]],
) -> str:
    has_b_pos = any(int(b.get("holding_count") or 0) > 0 for b in b_bots)
    default_status = "持仓运行中 · 今日无操作" if has_b_pos else "100% 现金 / 今日无操作"
    tb_status = str(tb_chk.get("status_zh") or default_status)
    max_px = float(tb_chk.get("max_price_rmb", 29.50))
    hm = _micro_hurdle_metrics(tb_chk)
    active_cls = "" if bool(tb_chk.get("idle", True)) else " active"
    b_eq = b_bots[0]["equity"] if b_bots else tb.get("equity")  # CHANGED
    rows_html = _render_micro_bot_rows(b_bots, "极微探索账户待命中 · 达标后自动跟踪。")
    gate_txt = f'{ov["sessions_b"]}/{ov["target_b"]} 日 · ≥{ov["target_rt_b"]} 闭环（已闭环 {ov["rt_b"]}）'
    return f"""
        <div class="micro-track-pane" data-micro-pane="B" hidden>
          <div class="micro-equity-row">
            <span class="micro-equity num">{_esc(_fmt_rmb(b_eq))}</span>
            <div class="micro-equity-meta">
              <span class="status-tag{active_cls}">{_esc(tb_status)}</span>
              <span class="muted num">股价上限 ≤ ¥{max_px:.2f}</span>
            </div>
          </div>
          <div class="hurdle-box">
            <div class="hurdle-head num"><span>预测超额 Alpha <strong class="ink">{_esc(hm["alpha_txt"])}</strong></span><span class="muted">费率门槛 <strong class="hurdle-ref">{_esc(hm["hurdle_txt"])}</strong></span></div>
            <div class="hurdle-track" aria-label="预测 Alpha 与费率门槛对比">
              <div class="hurdle-clip"><span class="hurdle-zone" style="left:{hm["hurdle_pos"]:.1f}%"></span><span class="hurdle-fill {hm["fill_cls"]}" style="width:{hm["alpha_pct"]:.1f}%"></span></div>
              <i class="hurdle-tick" style="left:{hm["hurdle_pos"]:.1f}%" title="费率门槛 {_esc(hm["hurdle_txt"])}"></i>
            </div>
            <div class="hurdle-foot num"><span class="hurdle-pill">{_esc(hm["cov_lbl"])}</span><span class="{hm["diff_cls"]}">{_esc(hm["diff_lbl"])}</span></div>
          </div>
          <div class="micro-sub-block">
            <div class="micro-sub-head"><span>B 轨活跃探索榜</span><span class="micro-gate-pill num">{_esc(gate_txt)}</span></div>
            <div class="micro-bot-list">{rows_html}</div>
          </div>
        </div>"""


def _guardrail_state_label_zh(state: Any) -> str:
    """Human label for the guardrail state, distinguishing fail-closed UNMONITORED from demotion."""
    st = str(state or "ACTIVE").strip().upper()
    if st == "ACTIVE":
        return "e-process 正常"
    if st == "UNMONITORED":
        return "护栏未监控(缺基准臂)"
    if st == "RISK_BLOCKED":
        return "风险阻断(数据异常)"
    return "护栏只卖降级"


def _render_track_a_micro_pane(
    sh: Mapping[str, Any], ta: Mapping[str, Any], ov: Mapping[str, Any], a_bots: Sequence[Mapping[str, Any]],
) -> str:
    a_lead = a_bots[0] if a_bots else None
    a_eq = a_lead["equity"] if a_lead else _pick(ta, "equity", default=_pick(ov["inc"], "total_equity", "equity"))  # CHANGED
    a_cash = a_lead["cash"] if a_lead else _pick(ta, "cash", default=_pick(ov["inc"], "cash_balance", "live_cash", "cash"))  # CHANGED
    sbps = sh.get("mean_shortfall_bps")
    slip_txt = f"实测滑点 {float(sbps):+.2f} bps · 包络 ≤ 15 bps" if sbps is not None else "滑点包络 ≤ 15 bps"
    guard_a = _as_map(_as_map(sh.get("guardrails")).get("A"))
    guard_ok = str(guard_a.get("state") or "ACTIVE") == "ACTIVE"
    guard_lbl = _guardrail_state_label_zh(guard_a.get("state"))
    guard_cls = " pass" if guard_ok else " active"
    tgt_a = max(1, int(ov.get("target_a", 10)))
    sess_a = int(ov.get("sessions_a", 0))
    prog_pct = _clamp_pct(100.0 * sess_a / tgt_a)
    rows_html = _render_micro_bot_rows(a_bots, "暂无 A 轨运行中策略快照。")
    return f"""
        <div class="micro-track-pane" data-micro-pane="A">
          <div class="micro-equity-row">
            <span class="micro-equity num">{_esc(_fmt_rmb(a_eq))}</span>
            <div class="micro-equity-meta">
              <span class="status-tag{guard_cls}">{_esc(guard_lbl)}</span>
              <span class="muted num">{_esc(slip_txt)}</span>
            </div>
          </div>
          <div class="micro-envelope-box">
            <div class="hurdle-head num"><span>A 轨核验进度 <strong class="ink">{sess_a}/{tgt_a} 日</strong></span><span class="muted">闭环 <strong class="hurdle-ref">{ov["rt_a"]}/{ov["target_rt_a"]}</strong> · ≥{ov["target_rt_a"]} 闭环</span></div>
            <div class="hurdle-track" aria-label="A 轨实盘核验进度">
              <div class="hurdle-clip"><span class="hurdle-fill" style="width:{prog_pct:.1f}%"></span></div>
            </div>
            <div class="hurdle-foot num"><span class="hurdle-pill">可用现金 {_esc(_fmt_rmb(a_cash))}</span><span class="muted">10 日且 ≥2 闭环准入</span></div>
          </div>
          <div class="micro-sub-block">
            <div class="micro-sub-head"><span>A 轨 Top 3 领跑快照</span><span class="muted">点击聚焦主图</span></div>
            <div class="micro-bot-list">{rows_html}</div>
          </div>
        </div>"""


def _render_micro_panel(
    tb: Mapping[str, Any], tb_chk: Mapping[str, Any], *, state: Optional[DashboardState] = None,
) -> str:
    sh = _as_map(state.shadow_summary) if state is not None else {}
    ta = _as_map(_as_map(state.action_card_1440).get("track_a_summary")) if state is not None else {}
    ov = _extract_shadow_overview(sh)
    b_bots = _collect_track_bot_snapshots(sh, "B", limit=3)
    a_bots = _collect_track_bot_snapshots(sh, "A", limit=3)
    if state is not None:  # CHANGED
        labels = _dashboard_bot_labels(state)
        for bot in a_bots + b_bots:
            bot["name"] = labels.get(bot["series_key"], bot["name"])
    b_sub = f'极微探索 · {ov["sessions_b"]}/{ov["target_b"]} 日'
    a_sub = f'主轨核验 · {ov["sessions_a"]}/{ov["target_a"]} 日'
    return f"""
      <section class="surface micro-panel" data-micro-panel aria-label="A 轨与 B 轨双轨面板">
        <div class="panel-head compact">
          <div class="micro-head-title">
            <h2 id="micro-panel-title">A 轨 · 大资金主轨</h2>
            <span class="sub-note num" id="micro-panel-sub">{_esc(a_sub)}</span>
          </div>
          <div class="seg-mini micro-track-seg" data-micro-track-seg role="group" aria-label="切换 A 轨与 B 轨快照">
            <span class="seg-mini-pill" aria-hidden="true"></span>
            <button type="button" class="seg-mini-btn active" data-micro-track="A" data-micro-title="A 轨 · 大资金主轨" data-micro-sub="{_esc(a_sub)}" aria-pressed="true">A 轨</button>
            <button type="button" class="seg-mini-btn" data-micro-track="B" data-micro-title="B 轨 · 3,000 元极微账户" data-micro-sub="{_esc(b_sub)}" aria-pressed="false">B 轨</button>
          </div>
        </div>
        {_render_track_a_micro_pane(sh, ta, ov, a_bots)}
        {_render_track_b_micro_pane(tb, tb_chk, ov, b_bots)}
      </section>"""


def _format_standby_recent_row(o: Mapping[str, Any], lookup: Mapping[str, str], labels: Mapping[str, str]) -> str:  # CHANGED
    sym = str(o.get("symbol") or "")
    code = str(o.get("code_6") or sym.split(".")[-1])
    sname = _resolve_stock_name(o.get("name"), sym, code, lookup)
    side_raw = str(o.get("side") or "").upper()
    side_cls, side_lbl = ("sell", "卖出") if side_raw == "SELL" else ("buy", "买入")
    px_val = _pick(o, "exec_price", "fill_price", "expected_price")
    px_txt = f"¥{float(px_val):.2f}" if px_val is not None else "—"
    arm_lbl = _row_bot_label(o, labels).replace("·大资金", "")  # CHANGED
    dt = str(o.get("trade_date") or "")
    return (
        f'<div class="exec-recent-row"><span class="dir-tag {side_cls}">{_esc(side_lbl)}</span>'
        f'<button type="button" class="stock-link exec-recent-name" data-stock-modal="{_esc(code)}" data-stock-name="{_esc(sname)}" data-symbol="{_esc(sym)}">{_esc(sname)}</button>'
        f'<span class="exec-recent-bot muted">{_esc(arm_lbl)}</span>'
        f'<span class="exec-recent-px num">{_esc(px_txt)}</span><span class="exec-recent-dt mono muted">{_esc(dt[5:] if len(dt) == 10 else dt)}</span></div>'
    )


def _filter_standby_orders(state: DashboardState) -> List[Mapping[str, Any]]:
    raw_orders: List[Mapping[str, Any]] = []
    for o in _as_seq(_as_map(state.shadow_summary).get("recent_orders")):
        if isinstance(o, Mapping) and str(o.get("arm_id") or "") not in ("cash", "passive_null"):
            raw_orders.append(o)
    preferred = [o for o in raw_orders if str(o.get("status") or "").upper() in ("FILLED", "PENDING", "WAIT")]
    return preferred or raw_orders


def _render_standby_recent_feed(
    state: DashboardState, orders: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    feed_orders = list(orders) if orders is not None else _filter_standby_orders(state)[:20]
    if not feed_orders:
        return '<div class="exec-recent-empty muted">暂无近期成交流水 · 盘中委托与成交将实时回填于此。</div>'
    lookup = _build_stock_name_lookup(state)
    labels = _dashboard_bot_labels(state)  # CHANGED
    return "".join(_format_standby_recent_row(o, lookup, labels) for o in feed_orders)  # CHANGED


def _standby_exec_meta(sh: Mapping[str, Any], tl: Mapping[str, Any], tb_chk: Mapping[str, Any]) -> Dict[str, Any]:
    tb_status = str(tb_chk.get("status_zh") or "")
    has_pos = bool(_as_seq(sh.get("positions"))) or ("维持持仓" in tb_status)
    wb = _as_map(tl.get("weekly_budget"))
    cohorts_passed = int(tl.get("cohort_receipts_passed") or 0)
    return {
        "ov": _extract_shadow_overview(sh),
        "status_head": "当前无调仓信号 · 保持现有持仓" if has_pos else "当前无调仓信号 · 100% 现金待命",
        "status_tone": "hold" if has_pos else "cash",
        "wb_txt": f'{wb.get("mode_zh") or "冷启动 2/6"} ({int(wb.get("global_used") or 0)}/{int(wb.get("global_cap") or 6)})',
        "a_stage1": "Stage 1 已认证" if cohorts_passed > 0 else "Stage 1 待锁盒",
    }


def _standby_next_trigger_window(state: DashboardState) -> str:
    now_bjt: Optional[datetime] = None
    if state.generated_at:
        try:
            now_bjt = datetime.fromisoformat(str(state.generated_at))
            if now_bjt.tzinfo is None:
                now_bjt = now_bjt.replace(tzinfo=BJT)
        except ValueError:
            now_bjt = None
    dt = now_bjt.astimezone(BJT) if now_bjt is not None else datetime.now(BJT)
    mp = _as_map(state.market_pulse)
    override: Optional[bool] = None
    if dt.strftime("%Y-%m-%d") == str(state.trade_date or "") and mp.get("is_trading_day") is not None:
        override = bool(mp.get("is_trading_day"))
    cal = _as_map(_as_map(state.lake_stats).get("trading_calendar"))
    return compute_next_trigger_window_zh(dt, cal, is_trading_day_override=override)


def _render_standby_exec_card(state: DashboardState, tb_chk: Mapping[str, Any]) -> str:
    meta = _standby_exec_meta(_as_map(state.shadow_summary), _as_map(state.trial_ledger), tb_chk)
    ov = meta["ov"]
    recent_orders = _filter_standby_orders(state)[:20]
    recent_html = _render_standby_recent_feed(state, recent_orders)
    recent_cue = f"近 {len(recent_orders)} 笔 · 可下滑" if recent_orders else "实盘 / 影子盘成交快照"
    next_win = _standby_next_trigger_window(state)
    return (
        f'<div class="exec-standby-card">'
        f'<div class="exec-standby-head">'
        f'<span class="standby-dot {meta["status_tone"]}" aria-hidden="true"></span>'
        f'<div><strong class="standby-title">{_esc(meta["status_head"])}</strong>'
        f'<span class="standby-sub">{_esc(meta["a_stage1"])} · 门禁闭环核验运行中</span></div>'
        f'</div>'
        f'<div class="exec-standby-grid num">'
        f'<div class="exec-standby-cell"><span class="muted">下次触发窗口</span><strong id="next-trigger-window" data-next-trigger-window>{_esc(next_win)}</strong></div>'
        f'<div class="exec-standby-cell"><span class="muted">A 轨准入进度</span><strong>{ov["sessions_a"]}/{ov["target_a"]} 日 · 闭环 {ov["rt_a"]}/{ov["target_rt_a"]}</strong></div>'
        f'<div class="exec-standby-cell"><span class="muted">本周 L3 预算</span><strong>{_esc(meta["wb_txt"])}</strong></div>'
        f'</div>'
        f'<div class="exec-recent-box">'
        f'<div class="exec-recent-head"><span>最近动态</span><span class="muted num">{_esc(recent_cue)}</span></div>'
        f'<div class="exec-recent-feed"><div class="exec-recent-track">{recent_html}</div></div>'  # CHANGED
        f'</div>'
        f'</div>'
    )


def _render_command_rail(
    sells: Sequence[Mapping[str, Any]], buys: Sequence[Mapping[str, Any]], tb: Mapping[str, Any], tb_chk: Mapping[str, Any],
    state: Optional[DashboardState] = None,
) -> str:
    rows = [*(_render_sell_exec_row(s) for s in sells), *(_render_buy_exec_row(b) for b in buys)]
    body = "".join(rows) or (
        _render_standby_exec_card(state, tb_chk)
        if state is not None
        else f'<div class="empty-inline">今日 14:40 无调仓委托（{_esc(str(tb_chk.get("status_zh") or "100% 现金 / 今日无操作"))}）。</div>'
    )
    return f"""
    <aside class="command-rail" aria-label="14:40 执行与双轨账户">
      <section class="surface exec-panel">
        <div class="panel-head"><div><h2>14:40 每日执行单</h2><span class="sub-note num">先卖 {len(sells)} · 后买 {len(buys)}</span></div>{_render_copy_all_btn(sells, buys)}</div>
        <div class="exec-list">{body}</div>
      </section>
      {_render_micro_panel(tb, tb_chk, state=state)}
    </aside>"""


def _resolve_hero_net_pnl(inc_pts: Sequence[Any], equity: Any, inc: Mapping[str, Any]) -> str:
    net_pnl = inc.get("cumulative_pnl")  # CHANGED
    initial = _pick(inc, "initial_equity", "initial_cash")  # CHANGED
    if net_pnl is None and equity is not None and initial is not None:  # CHANGED
        net_pnl = _account_valuation(equity, initial)["net_pnl"]
    if net_pnl is None and inc_pts and isinstance(inc_pts[-1], Mapping):  # CHANGED
        net_pnl = inc_pts[-1].get("net_pnl")
    if net_pnl is None:
        return ""
    sign = "+" if float(net_pnl) >= 0 else "−"
    return f"{sign}¥{abs(float(net_pnl)):,.2f}"


def _arm_held_positions(positions: Sequence[Mapping[str, Any]], track: str, arm: str) -> List[Mapping[str, Any]]:
    return [p for p in positions if isinstance(p, Mapping) and str(p.get("track") or "A") == track and str(p.get("arm_id") or "") == arm]


def _resolve_live_book_equity_and_exposure(
    positions: Sequence[Mapping[str, Any]], track: str, arm: str, book: Mapping[str, Any], fallback_eq: Any = None,
) -> tuple[Any, Any, Any]:
    if "total_equity" in book:  # CHANGED: The loaded ledger has already valued the book.
        return book["total_equity"], _pick(book, "cash_balance", "live_cash", "cash"), book.get("position_pct")
    held = _arm_held_positions(positions, track, arm)
    cash = _pick(book, "live_cash", "cash_balance", "cash")
    if held and cash is not None:
        live_mv = sum(float(p.get("market_value") or 0.0) for p in held)
        eq = float(cash) + live_mv
        return eq, cash, (_clamp_pct(100.0 * live_mv / eq) if eq > 0.0 else 0.0)
    eq = _pick(book, "equity", default=fallback_eq)  # CHANGED
    exp = book.get("position_pct")
    if exp is None and eq and cash is not None:
        exp = _deployed_ratio(eq, cash)
    return eq, cash, exp


def _extract_hero_metrics(state: DashboardState) -> Dict[str, Any]:
    card, sh, tl = _as_map(state.action_card_1440), _as_map(state.shadow_summary), _as_map(state.trial_ledger)
    ta, ov = _as_map(card.get("track_a_summary")), _extract_shadow_overview(sh)
    inc, inc_key = ov["inc"], str(ov.get("inc_key") or "A:incumbent")
    inc_tr, inc_arm = inc_key.split(":", 1) if ":" in inc_key else ("A", "incumbent")
    equity, cash, exp_num = _resolve_live_book_equity_and_exposure(_as_seq(sh.get("positions")), inc_tr, inc_arm, inc, _pick(ta, "equity"))
    if cash is None:
        cash = _pick(ta, "cash")
    nav_map = _as_map(sh.get("nav_series"))
    inc_pts = _as_seq(nav_map.get(inc_key))
    sbps = sh.get("mean_shortfall_bps")
    arm_prog = _as_map(_as_map(sh.get("arm_progress")).get(inc_key))
    guard_a = _as_map(_as_map(sh.get("guardrails")).get("A"))
    return {
        "equity": equity, "cash": cash, "ret": _book_display_return(inc), "inc_key": inc_key,  # CHANGED
        "net_pnl_str": _resolve_hero_net_pnl(inc_pts, equity, inc),
        "exp_str": f"{float(exp_num):.1f}%" if exp_num is not None else "—",
        "exp_w": f"{float(exp_num):.1f}%" if exp_num is not None else "0%",
        "sessions": int(arm_prog.get("sessions", ov["sessions_a"])),
        "target": max(1, int(arm_prog.get("target_sessions", ov["target_a"]))),
        "round_trips": int(arm_prog.get("round_trips", ov["rt_a"])),
        "target_round_trips": int(arm_prog.get("target_round_trips", ov["target_rt_a"])),
        "cohorts_passed": int(tl.get("cohort_receipts_passed") or 0),
        "guard_state": str(guard_a.get("state") or "ACTIVE"),
        "slippage": f"{float(sbps):+.2f} bps" if sbps is not None else "—",
        "inc_pts": inc_pts, "bench_pts": _as_seq(nav_map.get("A:passive_null")),
    }


def _render_hero_kpis(m: Mapping[str, Any]) -> str:
    s1_txt = "Stage 1 已封存" if int(m.get("cohorts_passed") or 0) > 0 else "Stage 1 待封存"
    guard_txt = "e-process 正常" if m.get("guard_state", "ACTIVE") == "ACTIVE" else "护栏只卖降级"
    stage_sub = f'{s1_txt} · 闭环 {int(m.get("round_trips", 0))}/{int(m.get("target_round_trips", 2))} 次 · {guard_txt}'
    return f"""
        <div class="hero-kpis">
          <div class="hkpi"><span class="hkpi-label">可用现金</span><strong class="hkpi-val num" id="hero-kpi-cash">{_esc(_fmt_rmb(m["cash"]))}</strong><span class="hkpi-sub">T+0 可动用余额</span></div>
          <div class="hkpi"><span class="hkpi-label">当前仓位</span><strong class="hkpi-val num" id="hero-kpi-pos">{m["exp_str"]}</strong><div class="hkpi-bar"><i id="hero-kpi-pos-bar" style="width:{m["exp_w"]}"></i></div></div>
          <div class="hkpi hkpi-arc">
            <div><span class="hkpi-label" id="hero-kpi-stage-label">A 轨实盘核验 (Stage 2)</span><strong class="hkpi-val num" id="hero-kpi-stage-val">{m["sessions"]}<span class="hkpi-denom"> / {m["target"]} 天</span></strong><span class="hkpi-sub" id="hero-kpi-stage-sub">{_esc(stage_sub)}</span></div>
            <span id="hero-kpi-stage-arc">{_render_progress_arc(m["sessions"], m["target"])}</span>
          </div>
          <div class="hkpi"><span class="hkpi-label">平均执行滑点</span><strong class="hkpi-val num">{_esc(m["slippage"])}</strong><span class="hkpi-sub">14:40 实盘快照基准</span></div>
        </div>"""


def _filter_metric_points(pts: Sequence[Mapping[str, Any]], metric: str) -> List[Mapping[str, Any]]:
    ordered = sorted(pts, key=lambda x: x["trade_date"])
    return [p for p in ordered if metric == "return" or p.get(metric) is not None]


def _hero_focus_label(state: DashboardState, inc_key: str, labels: Mapping[str, str]) -> str:
    resolved = labels.get(inc_key) or _hero_short_name(inc_key)
    if inc_key == "A:incumbent":
        return f"全部策略 · {resolved}视角" if _has_binding_context(state) else "全部策略 · A 轨现任冠军视角"
    return f"全部策略 · {resolved}"


def _exec_track_leader(tracks: Mapping[str, Any], tr: str) -> Dict[str, Any]:
    arms = _as_map(_as_map(tracks).get(tr))
    best_arm, best_ret = "", None
    for aid, info in arms.items():
        try:
            ret = float(_as_map(info).get("cum_return"))
        except (TypeError, ValueError):
            continue
        if best_ret is None or ret > best_ret:
            best_arm, best_ret = str(aid), ret
    return {"arm_id": best_arm, "leader": f"{tr}:{best_arm}" if best_arm else "",
            "cum_return": round(best_ret, 6) if best_ret is not None else None}


def _exec_guardrail_alerts(guardrails: Mapping[str, Any]) -> List[str]:
    alerts: List[str] = []
    for tr in ("A", "B"):
        st = str(_as_map(guardrails.get(tr)).get("state") or "").upper()
        if st and st != "ACTIVE":
            alerts.append(f"TRACK_{tr}_GUARDRAIL:{st}")
    return alerts


def _exec_funnel_counts(cands: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    l3_passed = sum(1 for c in cands if _as_map(_as_map(c).get("l3")).get("passed"))
    synth = sum(1 for c in cands if str(_as_map(c).get("source") or "").lower() not in ("", "seed", "seeds"))
    return {"l3_passed": l3_passed, "s1_synthesized_candidates": synth}


def _exec_funnel_status(state: DashboardState) -> Dict[str, Any]:
    funnel = _as_map(state.strategy_funnel)
    summary = _as_map(funnel.get("summary"))
    cands = _as_seq(funnel.get("candidates"))
    alerts = _exec_guardrail_alerts(_as_map(_as_map(state.shadow_summary).get("guardrails")))
    counts = _exec_funnel_counts(cands)
    total = int(summary.get("total_candidates") or len(cands))
    if total == 0:
        alerts.append("FUNNEL_IDLE_NO_CANDIDATES")
    return {"status": "GREEN" if not alerts else "AMBER",
            "l2_passed": int(summary.get("l2_passed_count") or 0),
            "l3_passed": counts["l3_passed"], "candidates_total": total,
            "s1_synthesized_candidates": counts["s1_synthesized_candidates"], "alerts": alerts}


def _build_exec_daily_card(state: DashboardState) -> Dict[str, Any]:
    """Wave 7B 30-second executive daily card: 4 compact high-signal metrics."""
    sh = _as_map(state.shadow_summary)
    tracks = _as_map(sh.get("tracks"))
    a, b = _exec_track_leader(tracks, "A"), _exec_track_leader(tracks, "B")
    board = _as_seq(sh.get("rule_leaderboard"))
    top = _as_map(board[0]) if board else {}
    funnel = _exec_funnel_status(state)
    alerts = list(funnel["alerts"])
    for tr_name, lead in (("A", a), ("B", b)):
        if lead["arm_id"] and lead["cum_return"] is not None and lead["cum_return"] <= -0.05:
            alerts.append(f"TRACK_{tr_name}_LEADER_DRAWDOWN:{lead['cum_return']:.2%}")
    for note in _as_seq(_as_map(state.action_card_1440).get("notes")):
        text = str(note)
        if "STALE_QUOTE_DATE" in text or "PROMOTION_GATE_REJECTED" in text:
            alerts.append(text)
    return {"trade_date": state.trade_date, "track_a": a, "track_b": b,
            "top_rule_id": dict(top) if top else None, "funnel": funnel,
            "alerts": alerts[:8], "gating": False}


def _exec_track_chip(track: str, lead: Mapping[str, Any]) -> str:
    arm = str(lead.get("arm_id") or "")
    name = _bot_name(arm, {}).replace("·大资金", "") if arm else "—"
    ret = lead.get("cum_return")
    cls = _pnl_class(ret)
    return (
        f'<span class="exec-track-item">'
        f'<span class="exec-track-tag">{track}</span>'
        f'<span class="exec-track-name">{_esc(name)}</span>'
        f'<span class="exec-track-ret num {cls}">{_esc(_fmt_pct(ret))}</span>'
        f'</span>'
    )


def _render_exec_daily_card(state: DashboardState) -> str:
    card = _build_exec_daily_card(state)
    a, b, funnel = card["track_a"], card["track_b"], card["funnel"]
    top = _as_map(card["top_rule_id"])
    status = str(funnel.get("status") or "GREEN").upper()
    is_ok = status == "GREEN"
    pill_cls = "ok" if is_ok else "warn"
    pill_txt = "正常" if is_ok else "需关注"
    funnel_txt = "运行正常" if is_ok else "存在告警"
    if top:
        excess = float(top.get("excess_pnl") or 0.0)
        exc_cls = _pnl_class(excess)
        top_html = (
            f'<span class="exec-rule-id mono">{_esc(top.get("rule_id"))}</span>'
            f'<span class="exec-rule-pnl num {exc_cls}">超额 {excess:+.2f}</span>'
        )
    else:
        top_html = '<span class="muted">暂无闭环交易</span>'
    alerts = card["alerts"]
    alerts_full = "；".join(alerts) if alerts else "无异常"
    alerts_txt = "；".join(alerts[:2]) if alerts else "无异常"
    alert_cls = "exec-note is-warn" if alerts else "exec-note"
    tracks_html = (
        f'{_exec_track_chip("A", a)}'
        f'<span class="exec-sep" aria-hidden="true">·</span>'
        f'{_exec_track_chip("B", b)}'
    )
    return (
        f'<section id="exec-daily-card" class="surface exec-daily-card" aria-label="30秒高管每日卡" data-status="{_esc(status)}">'
        '<div class="exec-head">'
        '<div class="exec-head-left">'
        '<h2 class="exec-title">每日速览</h2>'
        f'<span class="soft-tag exec-status-pill {pill_cls}"><i class="exec-dot" aria-hidden="true"></i>{pill_txt}</span>'
        '</div>'
        f'<span class="exec-date mono">{_esc(state.trade_date)}</span>'
        '</div>'
        '<div class="exec-grid">'
        f'<div class="exec-metric" data-metric="track-leaders"><span class="exec-label">双轨领跑</span><div class="exec-value exec-tracks">{tracks_html}</div><span class="{alert_cls}" title="{_esc(alerts_full)}">{_esc(alerts_txt)}</span></div>'
        f'<div class="exec-metric" data-metric="top-rule"><span class="exec-label">最佳心法条款</span><div class="exec-value exec-rule">{top_html}</div></div>'
        f'<div class="exec-metric" data-metric="funnel"><span class="exec-label">漏斗与护栏</span><span class="exec-value exec-funnel-val {pill_cls}">{funnel_txt}</span><span class="exec-note num">L2 通过 {funnel["l2_passed"]} · L3 通过 {funnel["l3_passed"]}</span></div>'
        f'<div class="exec-metric" data-metric="s1-candidates"><span class="exec-label">S1 合成候选</span><span class="exec-value num exec-count">{funnel["s1_synthesized_candidates"]}<span class="exec-unit">个策略</span></span></div>'
        '</div></section>'
    )


def _render_hero_section(state: DashboardState) -> str:
    card = _as_map(state.action_card_1440)
    m = _extract_hero_metrics(state)
    nav_map = _as_map(_as_map(state.shadow_summary).get("nav_series"))
    ret_cls = _pnl_class(m["ret"])
    amt_html = f'<span class="hero-delta-amt num {ret_cls}"{" hidden" if not m["net_pnl_str"] else ""}>{_esc(m["net_pnl_str"])}</span>'  # CHANGED
    inc_key = str(m.get("inc_key") or "A:incumbent")
    labels = _dashboard_bot_labels(state)  # CHANGED
    focus_lbl = _hero_focus_label(state, inc_key, labels)  # CHANGED
    hero_charts = "".join(_render_hero_chart_svg(nav_map, k, preferred_focus="ALL") for k in ("return", "net_pnl", "total_equity"))
    hero_meta = _esc(json.dumps([[k, labels.get(k) or _hero_short_name(k), cls] for k, _, cls, _ in _hero_active_series(nav_map, "return")], ensure_ascii=False, separators=(",", ":")))  # CHANGED
    rail = _render_command_rail(
        _as_seq(card.get("sell_steps")), _as_seq(card.get("buy_steps")),
        _as_map(card.get("track_b_summary")), _as_map(card.get("track_b_check")),
        state=state,
    )
    return f"""
    <div class="hero-grid">
      <section class="surface portfolio-stage" data-hero-meta="{hero_meta}" data-default-key="{_esc(inc_key)}" aria-label="全策略权益与现任冠军总览">
        <div class="stage-top">
          <div class="stage-identity">
            <div class="stage-context"><span>实盘执行台</span><span class="dot-sep">·</span><span id="hero-focus-name">{_esc(focus_lbl)}</span><span class="dot-sep">·</span><span class="mono">{_esc(state.trade_date)}</span><span class="dot-sep">·</span><span>{_esc(state.market_phase)}</span></div>
            <div class="hero-figure-row"><h1 class="hero-equity num" id="hero-focus-equity">{_esc(_fmt_rmb(m["equity"]))}</h1></div>
            <div class="hero-delta-row"><span class="hero-delta num {ret_cls}" id="hero-focus-ret">{_esc(_fmt_pct(m["ret"]))}</span>{amt_html}<span class="hero-delta-note">总净值 · 分轨两阶段影子核验</span></div>
          </div>
          <div class="hero-controls">
            <div class="seg-mini" data-hero-metrics role="group" aria-label="主图指标">
              <span class="seg-mini-pill" aria-hidden="true"></span>
              <button type="button" class="seg-mini-btn active" data-hero-chart="return" aria-pressed="true">收益率%</button>
              <button type="button" class="seg-mini-btn" data-hero-chart="net_pnl" aria-pressed="false">净盈亏¥</button>
              <button type="button" class="seg-mini-btn" data-hero-chart="total_equity" aria-pressed="false">总权益¥</button>
            </div>
          </div>
        </div>
        <div class="hero-chart-box">{hero_charts}</div>
        {_render_hero_kpis(m)}
      </section>
      {rail}
    </div>"""


def _strategy_groups(sh: Mapping[str, Any]) -> list[tuple[tuple[str, str], Mapping[str, Any], list]]:
    books = {tuple(key.split(":", 1)): value for key, value in _as_map(sh.get("arms")).items() if ":" in key}
    books.update({(str(track), str(arm)): value for track, arms in _as_map(sh.get("tracks")).items() for arm, value in _as_map(arms).items()})
    grouped: Dict[tuple[str, str], list] = {}
    for position in _as_seq(sh.get("positions")):
        key = (str(position.get("track", "A")), str(position.get("arm_id") or ""))
        books.setdefault(key, {})
        grouped.setdefault(key, []).append(position)

    def rank(key: tuple[str, str]) -> tuple:
        ret = _as_map(books[key]).get("cum_return")
        return (ret is None, -float(ret or 0), *key)

    return [(key, _as_map(books[key]), grouped.get(key, [])) for key in sorted(books, key=rank)]


def _position_risk(pos: Mapping[str, Any], sym: str, code: str, sell_only_syms: set) -> tuple[bool, str]:
    if bool(pos.get("sell_only")) or sym in sell_only_syms or code in sell_only_syms:
        return True, "只卖不买"
    default_risk = "T+1 锁定" if pos.get("sellable_qty") == 0 else "正常持仓"
    return False, str(pos.get("risk_status") or default_risk)


def _clip_reason_text(val: Any, max_len: int = 90) -> str:
    txt = str(val or "").strip()
    return txt if len(txt) <= max_len else (txt[: max_len - 1] + "…")


# --- Wave 4 static-build payload caps -------------------------------------------------
# The standalone HTML must stay under 512 KB; these caps bound the largest client payload
# sections (review bodies, playbooks, macro flashes, OHLCV bars, blotter rationale text).
STATIC_MAX_REVIEWS = 6
STATIC_MAX_REVIEW_CHARS = 4200
STATIC_MAX_REVIEW_TOTAL_CHARS = 30000
STATIC_MAX_PLAYBOOK_CHARS = 12000
STATIC_MAX_MACRO_DATES = 14
STATIC_MAX_MACRO_ITEMS = 40
STATIC_MAX_OHLCV_SYMBOLS = 40
STATIC_MAX_OHLCV_BARS = 90
STATIC_MAX_BLOTTER_RATIONALE_CHARS = 80
STATIC_MAX_BLOTTER_ROWS = 240
STATIC_MAX_CLOSED_ROWS = 120


def _position_provenance(pos: Mapping[str, Any]) -> str:
    reason = _pick(pos, "entry_reason", "rationale", "reason")
    source = _translate_source(_pick(pos, "event_source", "source"))
    joined = " · ".join(str(v) for v in (reason, source) if v)
    return _clip_reason_text(joined, 38) or "—"


def _filter_sell_only_syms(sell_only: Sequence[Mapping[str, Any]], track: str, arm: str) -> set[str]:
    return {
        str(h.get("symbol") or h.get("code_6") or "")
        for h in sell_only
        if (not h.get("track") or h["track"] == track) and (not h.get("arm_id") or h["arm_id"] == arm)
    }


def _render_strategy_row(
    index: int, track: str, arm: str, name: str, book: Mapping[str, Any],
    holdings: Sequence[Mapping[str, Any]], nav_series: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    nav, _, exp_val = _resolve_live_book_equity_and_exposure(holdings, track, arm, book)
    exposure = f"{float(exp_val):.1f}%" if exp_val is not None else "—"
    ret = _book_display_return(book)  # CHANGED
    count = len({p.get("symbol") or p.get("code_6") for p in holdings})
    pts = _as_seq(nav_series.get(f"{track}:{arm}"))
    spark_vals = [_pt_ret_pct(p) for p in sorted(pts, key=lambda x: x["trade_date"])] if len(pts) >= 2 else None
    spark = _mini_spark_svg(ret, f"{track}:{arm}", spark_vals, width=48, height=18, css_cls="strat-spark")
    return f"""
    <button type="button" class="strat-row" data-pos-filter="{index}" data-series-key="{_esc(f'{track}:{arm}')}" aria-pressed="false">
      <div class="strat-main">
        <div class="strat-title"><strong>{_esc(name)}</strong><span class="track-tag">{_esc(_track_label(track))}</span></div>
        <div class="strat-meta num">仓位 {exposure} · 持仓 {count} 只</div>
      </div>
      <div class="strat-spark-col">{spark}</div>
      <div class="strat-nums num"><strong class="strat-eq">{_esc(_fmt_rmb(nav))}</strong><span class="strat-ret {_pnl_class(ret)}">{_esc(_fmt_pct(ret))}</span></div>
    </button>"""


def _format_pos_cells(pos: Mapping[str, Any]) -> Dict[str, str]:
    sellable, weight, days, pnl = pos.get("sellable_qty"), pos.get("weight_pct"), pos.get("holding_days"), pos.get("unrealized_pnl")
    return {
        "sellable": f"{int(sellable):,}" if sellable is not None else "—",
        "weight": f"{float(weight):.1f}%" if weight is not None else "—",
        "days": f"{int(days)} 天" if days is not None else "—",
        "pnl": f"{'+' if float(pnl) >= 0 else '−'}¥{abs(float(pnl)):,.2f}" if pnl is not None else "—",
        "cost_est": " · 成本估值" if pos.get("live_price") is None and pos.get("market_value") is not None else "",
    }


def _pos_modal_attrs(pos: Mapping[str, Any]) -> tuple[str, str]:
    px = _pick(pos, "live_price", "avg_cost")
    pct_val = pos.get("unrealized_pct")
    return (f"{float(px):.4f}" if px is not None else ""), (f"{float(pct_val):.6f}" if pct_val is not None else "")


def _render_position_row(pos: Mapping[str, Any], index: int, track: str, name: str, sell_only_syms: set) -> str:
    sym = str(_pick(pos, "symbol", "code_6", default=""))
    code = str(pos.get("code_6") or sym.split(".")[-1])
    stock = pos.get("name")
    stock_lbl = stock if stock and stock != sym else "—"
    is_so, risk = _position_risk(pos, sym, code, sell_only_syms)
    c, (px_attr, pct_attr) = _format_pos_cells(pos), _pos_modal_attrs(pos)
    mv_val, pnl_val, days_val = float(pos.get("market_value") or 0.0), float(pos.get("unrealized_pnl") or 0.0), int(pos.get("holding_days") or 0)
    return (
        f'<tr data-book="{index}" data-code="{_esc(code)}" data-mv="{mv_val:.2f}" data-pnl="{pnl_val:.2f}" data-days="{days_val}" data-risk="{int(is_so)}">'
        f'<td data-label="策略账户"><strong class="cell-primary">{_esc(name)}</strong><small class="cell-sub">{_esc(_track_label(track))}</small></td>'
        f'<td data-label="股票"><button type="button" class="stock-link tbl-stock-btn" data-stock-modal="{_esc(code)}" data-stock-name="{_esc(stock_lbl)}" data-stock-px="{px_attr}" data-stock-pct="{pct_attr}"><code class="mono code-text">{_esc(code)}</code><small class="cell-sub">{_esc(stock_lbl)}</small></button></td>'
        f'<td data-label="持仓 / T+1可卖" class="num tr-right">{int(pos.get("qty", 0)):,}<small class="cell-sub">可卖 {c["sellable"]}</small></td>'
        f'<td data-label="成本 / 现价" class="num tr-right">{_fmt_rmb(pos.get("avg_cost"))}<small class="cell-sub" title="{_esc(pos.get("price_date"))}">{_fmt_rmb(pos.get("live_price"))}</small></td>'
        f'<td data-label="市值 / 仓位" class="num tr-right">{_fmt_rmb(pos.get("market_value"))}<small class="cell-sub">{c["weight"]}{c["cost_est"]}</small></td>'
        f'<td data-label="浮动盈亏" class="num tr-right {_pnl_class(pos.get("unrealized_pnl"))}"><strong>{c["pnl"]}</strong><small>{_fmt_pct(pos.get("unrealized_pct"))}</small></td>'
        f'<td data-label="持有" class="num tr-right">{c["days"]}</td>'
        f'<td data-label="开仓依据" class="wrap-cell muted">{_esc(_position_provenance(pos))}</td>'
        f'<td data-label="风控"><span class="risk-pill{" flagged" if is_so else ""}">{_esc(risk)}</span></td></tr>'
    )


def _render_master_detail_holdings(state: DashboardState, table_id: str) -> str:
    sh = _as_map(state.shadow_summary)
    nav_map = _as_map(sh.get("nav_series"))
    sell_only = _as_seq(_as_map(state.preview_0845).get("sell_only_holdings"))
    strat_rows, pos_rows = [], []
    groups = _strategy_groups(sh)
    labels = _dashboard_bot_labels(state)  # CHANGED
    for index, ((track, arm), book, holdings) in enumerate(groups):
        name = labels.get(f"{track}:{arm}") or _bot_name(arm, book)  # CHANGED
        strat_rows.append(_render_strategy_row(index, track, arm, name, book, holdings, nav_map))
        symbols = _filter_sell_only_syms(sell_only, track, arm)
        pos_rows.extend(_render_position_row(pos, index, track, name, symbols) for pos in holdings)
    return f"""
    <div class="explorer-grid" data-holdings>
      <aside class="surface strat-rail" aria-label="策略榜单">
        <div class="panel-head">
          <div><h2>策略榜单</h2><span class="sub-note num">{len(groups)} 账户 · 按累计收益排序</span></div>
          <button type="button" class="filter-chip active" data-pos-filter="all" aria-pressed="true">全部策略</button>
        </div>
        <div class="strat-list">{"" if table_id == "all-positions-tbody" else ("".join(strat_rows) or '<div class="empty-inline">暂无策略账本。</div>')}</div>
      </aside>
      <section class="surface holdings-pane" aria-label="持仓明细表">
        <div class="panel-head">
          <div><h2>各策略持仓明细</h2><span class="sub-note" data-active-book-label>全部策略 · 按账户与标的汇总</span></div>
          <div class="holdings-head-tools">
            <div class="seg-mini" data-holdings-quick-filter role="group" aria-label="持仓快捷筛选">
              <span class="seg-mini-pill" aria-hidden="true"></span>
              <button type="button" class="seg-mini-btn active" data-hqf="all" aria-pressed="true">全部</button>
              <button type="button" class="seg-mini-btn" data-hqf="gain" aria-pressed="false">盈利</button>
              <button type="button" class="seg-mini-btn" data-hqf="loss" aria-pressed="false">亏损</button>
              <button type="button" class="seg-mini-btn" data-hqf="risk" aria-pressed="false">风控关注</button>
            </div>
            <output class="count-tag num" aria-live="polite">{len(pos_rows)} 条</output>
          </div>
        </div>
        <div class="table-wrap holdings-scroll">
          <table class="data-table holdings-table">
            <thead><tr>
              <th>策略账户</th><th>代码 / 名称</th><th class="tr-right">持仓 / {_glossary_term("T+1", "T+1")} 可卖</th><th class="tr-right">成本 / 现价</th>
              <th class="tr-right"><button type="button" class="sort-th-btn" data-sort-col="mv">市值 / 仓位<i class="sort-ind" aria-hidden="true"></i></button></th>
              <th class="tr-right"><button type="button" class="sort-th-btn" data-sort-col="pnl">浮动盈亏 (¥ / %)<i class="sort-ind" aria-hidden="true"></i></button></th>
              <th class="tr-right"><button type="button" class="sort-th-btn" data-sort-col="days">持有<i class="sort-ind" aria-hidden="true"></i></button></th>
              <th>开仓依据 / 来源</th><th>风控状态</th>
            </tr></thead>
            <tbody id="{table_id}">{"" if (table_id == "all-positions-tbody" or len(pos_rows) > 8) else "".join(pos_rows)}<tr data-empty{" hidden" if pos_rows else ""}><td colspan="9" class="empty-cell">当前筛选条件下无持仓。</td></tr></tbody>
          </table>
        </div>
      </section>
    </div>"""


def _render_reviews_list(entries: Sequence[Mapping[str, Any]], empty: str) -> str:
    if not entries:
        return f'<div class="empty-inline">{_esc(empty)}</div>'
    rows: List[str] = []
    for idx, e in enumerate(entries):
        dt = _pick(e, "published_at", "date", default="")
        rev_dt = _extract_iso_date(_pick(e, "trade_date", "date", "published_at"))
        src = _translate_source(e.get("source"))
        rtype = str(e.get("report_type") or "").lower()
        tag = "周末复盘" if rtype == "weekend" else "全文阅读"
        rows.append(
            f'<button type="button" class="digest-row review-row-btn" data-review-idx="{idx}" data-review-date="{_esc(rev_dt)}">'
            f'<div class="review-row-main"><span class="digest-date mono muted">{_esc(dt)}</span>'
            f'<span class="digest-title">{_esc(_display_brand(e.get("title")))}</span>'  # CHANGED
            f'<span class="digest-src">{_esc(src)} · {_esc(tag)}</span></div>'
            f'<small class="review-summary-hint muted">{_esc(_clip_reason_text(_display_brand(_pick(e, "summary", "body", default="—")), 100))}</small>'  # CHANGED
            f'</button>'
        )
    return "".join(rows)


def _render_digest_list(entries: Sequence[Mapping[str, Any]], empty: str) -> str:
    if not entries:
        return f'<div class="empty-inline">{_esc(empty)}</div>'
    return "".join(
        f'<details class="digest-row"><summary>'
        f'<span class="digest-date mono muted">{_esc(_pick(e, "published_at", "date", default=""))}</span>'
        f'<span class="digest-title">{_esc(e.get("title"))}</span>'
        f'<span class="digest-src">{_esc(_translate_source(e.get("source")))}</span>'
        f'</summary><p>{_esc(_pick(e, "summary", "body", default="—"))}</p></details>'
        for e in entries
    )


def _safe_cninfo_url(raw: Any) -> str:
    url = str(raw or "").strip()
    return url if url.lower().startswith(("http://", "https://")) else ""


def _add_row_stock_name(names: Dict[str, str], row: Any) -> None:
    if not isinstance(row, Mapping):
        return
    sym = str(row.get("symbol") or "").strip()
    code6 = str(row.get("code_6") or sym.split(".")[-1]).strip()
    nm = str(row.get("name") or "").strip()
    if not nm or nm in (sym, code6):
        return
    for key in (sym, code6):
        if key:
            names.setdefault(key, nm)


def _resolve_cninfo_name_map(state: DashboardState) -> Dict[str, str]:
    res, sh = _as_map(state.research), _as_map(state.shadow_summary)
    names: Dict[str, str] = {str(k): str(v) for k, v in _as_map(res.get("symbol_names")).items() if k and v}
    for row in (*_as_seq(sh.get("positions")), *_as_seq(sh.get("closed_trades"))):
        _add_row_stock_name(names, row)
    return names


def _resolve_item_stock_name(item: Mapping[str, Any], raw_code: str, code6: str, name_map: Mapping[str, str]) -> str:
    candidate = _pick(item, "stock_name", "name", default="") or name_map.get(raw_code) or name_map.get(code6) or ""
    clean = str(candidate).strip()
    return "" if clean in (raw_code, code6) else clean


def _normalize_dashboard_cninfo_item(
    item: Mapping[str, Any], fallback_date: str, name_map: Mapping[str, str]
) -> Optional[Dict[str, Any]]:
    title = str(item.get("title") or "").strip()
    raw_code = str(_pick(item, "code", "symbol", "code_6", default="")).strip()
    code6 = str(item.get("code_6") or raw_code.split(".")[-1]).strip()
    ann_dt = _extract_iso_date(_pick(item, "ann_date", "trade_date", "published_at", "effective_trade_date"), fallback_date)
    if not (title and (raw_code or code6) and ann_dt):
        return None
    ev_type, dir_val, ev_lbl, dir_lbl, is_l1 = classify_cninfo_announcement(
        title, event_type=item.get("event_type"), direction=item.get("direction")
    )
    canon = raw_code or code6
    return {
        "announcement_id": str(item.get("announcement_id") or "").strip(),
        "code": canon, "symbol": canon, "code_6": code6,
        "stock_name": _resolve_item_stock_name(item, raw_code, code6, name_map),
        "ann_date": ann_dt,
        "effective_trade_date": _extract_iso_date(item.get("effective_trade_date"), ""),
        "published_at": str(item.get("published_at") or ann_dt),
        "event_type": ev_type, "event_label": ev_lbl,
        "direction": dir_val, "direction_label": dir_lbl, "is_l1": is_l1,
        "title": title, "adjunct_url": _safe_cninfo_url(item.get("adjunct_url")), "source": "CNINFO",
    }


def _merge_cninfo_record(existing: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for fld in ("announcement_id", "stock_name", "adjunct_url", "effective_trade_date"):
        if not existing.get(fld) and incoming.get(fld):
            existing[fld] = incoming[fld]
    if not existing.get("is_l1") and incoming.get("is_l1"):
        for fld in ("event_type", "event_label", "direction", "direction_label", "is_l1"):
            existing[fld] = incoming[fld]


def _collect_event_buckets(state: DashboardState) -> List[Any]:
    res, prev = _as_map(state.research), _as_map(state.preview_0845)
    by_date_rows = [row for lst in _as_map(res.get("cninfo_by_date")).values() for row in _as_seq(lst)]
    return [
        *_as_seq(prev.get("overnight_events")),
        *_as_seq(res.get("cninfo_announcements")),
        *by_date_rows,
        *_as_seq(res.get("lake_cninfo_announcements")),
        *_as_seq(res.get("held_stock_announcements")),
    ]


def _insert_or_merge_event(
    norm: Dict[str, Any], entries: List[Dict[str, Any]],
    id_to_idx: Dict[str, int], sig_to_idx: Dict[tuple[str, str, str], int],
) -> None:
    ann_id = norm["announcement_id"]
    sig = (norm["code_6"], norm["ann_date"], norm["title"])
    idx = id_to_idx.get(ann_id) if ann_id else None
    if idx is None:
        idx = sig_to_idx.get(sig)
    if idx is not None:
        _merge_cninfo_record(entries[idx], norm)
        if ann_id:
            id_to_idx.setdefault(ann_id, idx)
        return
    idx = len(entries)
    entries.append(norm)
    if ann_id:
        id_to_idx[ann_id] = idx
    sig_to_idx[sig] = idx


def _build_events_by_date(state: DashboardState, *, max_dates: int = 14) -> tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    name_map = _resolve_cninfo_name_map(state)
    entries: List[Dict[str, Any]] = []
    id_to_idx: Dict[str, int] = {}
    sig_to_idx: Dict[tuple[str, str, str], int] = {}
    for raw in _collect_event_buckets(state):
        if isinstance(raw, Mapping) and (norm := _normalize_dashboard_cninfo_item(raw, state.trade_date, name_map)) is not None:
            _insert_or_merge_event(norm, entries, id_to_idx, sig_to_idx)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for ev in entries:
        grouped.setdefault(ev["ann_date"], []).append(ev)
    dates = sorted(grouped.keys(), reverse=True)[:max_dates]
    for d in dates:
        grouped[d].sort(key=lambda e: (not e["is_l1"], -abs(float(e["direction"] or 0.0)), e["code_6"], e["title"]))
    return dates, {d: grouped[d] for d in dates}


def _event_stock_html(c6: str, sname: str) -> str:
    if not c6:
        return f'<span>{_esc(sname or "—")}</span>'
    name_span = f'<span class="ann-stock-name">{_esc(sname)}</span>' if sname else ""
    return (
        f'<button type="button" class="stock-link ann-stock-btn" data-stock-modal="{_esc(c6)}" data-stock-name="{_esc(sname)}">'
        f'<code class="mono code-text">{_esc(c6)}</code>{name_span}</button>'
    )


def _event_title_html(url: str, title: str) -> str:
    if not url:
        return f'<span class="ann-title-full">{_esc(title)}</span>'
    return f'<a class="ann-link" href="{_esc(url)}" target="_blank" rel="noopener noreferrer">{_esc(title)}<span class="ann-ext-ico" aria-hidden="true">↗</span></a>'


def _render_one_event_row(ev: Mapping[str, Any], active_date: str) -> str:
    c6, sname = str(ev.get("code_6", "")), str(ev.get("stock_name", ""))
    ann_dt = str(ev.get("ann_date", ""))
    row_hidden = " hidden" if (active_date and ann_dt != active_date) else ""
    url, title = _safe_cninfo_url(ev.get("adjunct_url")), str(ev.get("title", ""))
    return (
        f'<tr class="event-row" data-ann-date="{_esc(ann_dt)}"{row_hidden}>'
        f'<td>{_event_stock_html(c6, sname)}</td>'
        f'<td class="mono num ann-date-cell">{_esc(ann_dt)}</td>'
        f'<td class="ann-type-cell">{_event_badges_html(ev)}</td>'  # CHANGED
        f'<td class="wrap-cell ann-title-cell">{_event_title_html(url, title)}</td></tr>'
    )


def _event_badges_html(ev: Mapping[str, Any]) -> str:  # CHANGED
    l1_cls = " ann-l1" if ev.get("is_l1") else ""
    ev_lbl = str(ev.get("event_label") or _translate_event_type(ev.get("event_type")))
    dir_lbl = str(ev.get("direction_label") or cninfo_direction_label(ev.get("direction")))
    dir_cls = _pnl_class(ev.get("direction"))
    return (f'<div class="ann-badges"><span class="soft-tag{l1_cls}">{_esc(ev_lbl)}</span>'
            f'<span class="ann-dir-pill {dir_cls}">{_esc(dir_lbl)}</span></div>')


def _render_events_rows(events: Sequence[Mapping[str, Any]], *, active_date: str = "") -> str:
    empty_hidden = " hidden" if events else ""
    empty_row = f'<tr data-empty{empty_hidden}><td colspan="4" class="empty-cell">暂无隔夜 L1 与近期巨潮公告事件。</td></tr>'
    if not events:
        return empty_row
    return "".join(_render_one_event_row(ev, active_date) for ev in events) + empty_row


def _render_sell_only_list(sell_only: Sequence[Mapping[str, Any]]) -> str:
    if not sell_only:
        return '<li class="muted empty-inline">无触发只卖不买规则的持仓。</li>'
    return "".join(
        f'<li class="flag-row"><span class="flag-badge"><i class="flag-dot" aria-hidden="true"></i>只卖不买</span>'
        f'<code class="mono code-text">{_esc(h.get("code_6"))}</code>'
        f'<span class="muted">({_esc(h.get("symbol"))})</span>'
        f'<span class="flag-qty num">{int(h.get("qty", 0)):,} 股</span>'
        f'<span class="flag-reason">{_esc(h.get("reason"))}</span></li>'
        for h in sell_only
    )


def _is_cctv_entry(entry: Mapping[str, Any]) -> bool:
    src = str(entry.get("source") or "").upper()
    title = str(entry.get("title") or "")
    return "CCTV" in src or "央视" in src or "新闻联播" in src or "新闻联播" in title


def _mapping_entries(seq: Any, *, only_cctv: bool = False) -> List[Mapping[str, Any]]:
    return [x for x in _as_seq(seq) if isinstance(x, Mapping) and (not only_cctv or _is_cctv_entry(x))]


def _extract_cctv_briefings(state: DashboardState) -> List[Mapping[str, Any]]:
    res, prev = _as_map(state.research), _as_map(state.preview_0845)
    buckets = (
        (res.get("cctv_news"), False), (res.get("news_briefing"), False),
        (prev.get("cctv_news"), False), (prev.get("news_briefing"), False),
        (res.get("macro_news"), True), (prev.get("events"), True),
    )
    for bucket, cctv_only in buckets:
        items = _mapping_entries(bucket, only_cctv=cctv_only)
        if items:
            return items
    return []


def _cctv_sentiment_meta(raw: Any) -> tuple[str, str]:
    txt = str(raw or "").strip()
    if any(k in txt for k in ("偏多", "利好", "积极", "提振", "催化")):
        return "tone-up", txt
    if any(k in txt for k in ("偏空", "利空", "承压", "谨慎", "风险")):
        return "tone-down", txt
    return "tone-neutral", txt or "政策观察"


def _render_cctv_card(item: Mapping[str, Any]) -> str:
    tone_cls, tone_lbl = _cctv_sentiment_meta(_pick(item, "sentiment", "tone", "bias"))
    ts = str(_pick(item, "published_at", "time", "date", default="19:00"))
    sectors = [str(s) for s in _as_seq(_pick(item, "sectors", "tags", "catalysts")) if s]
    tags_html = "".join(f'<span class="cctv-tag">{_esc(t)}</span>' for t in sectors[:4])
    summary = str(_pick(item, "summary", "body", "detail", default="—"))
    return (
        f'<details class="cctv-card">'
        f'<summary class="cctv-summary">'
        f'<div class="cctv-meta"><span class="cctv-tone {tone_cls}">{_esc(tone_lbl)}</span>'
        f'<span class="cctv-ts mono muted">{_esc(ts)}</span></div>'
        f'<strong class="cctv-title">{_esc(item.get("title") or "政策要点")}</strong>'
        f'{f"<div class=\"cctv-tags\">{tags_html}</div>" if tags_html else ""}'
        f'<span class="cctv-expand-hint">展开摘要</span>'
        f'</summary>'
        f'<p class="cctv-body">{_esc(summary)}</p>'
        f'</details>'
    )


def _extract_iso_date(raw: Any, fallback: str = "") -> str:
    m = re.match(r"(\d{4}-\d{2}-\d{2})", str(raw or "").strip())
    return m.group(1) if m else fallback


def _group_explicit_buckets(explicit_map: Any, fallback_date: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    if not isinstance(explicit_map, Mapping):
        return grouped
    for raw_dt, bucket in explicit_map.items():
        dt = _extract_iso_date(raw_dt, fallback_date)
        entries = [dict(x) for x in _as_seq(bucket) if isinstance(x, Mapping)]
        if dt and entries:
            grouped.setdefault(dt, []).extend(entries)
    return grouped


def _group_feed_by_date(
    items: Sequence[Any], explicit_map: Any, fallback_date: str, *, max_dates: int = 14
) -> tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    grouped = _group_explicit_buckets(explicit_map, fallback_date)
    if not grouped:
        for it in items:
            dt = _extract_iso_date(_pick(it, "trade_date", "date", "published_at"), fallback_date) if isinstance(it, Mapping) else ""
            if dt:
                grouped.setdefault(dt, []).append(dict(it))
    dates = sorted(grouped.keys(), reverse=True)[:max_dates]
    return dates, {d: grouped[d] for d in dates}


def _build_news_by_date(state: DashboardState) -> tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    res, prev = _as_map(state.research), _as_map(state.preview_0845)
    explicit = res.get("news_by_date") or prev.get("news_by_date")
    return _group_feed_by_date(_extract_cctv_briefings(state), explicit, state.trade_date, max_dates=14)


def _build_macro_by_date(state: DashboardState) -> tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    res = _as_map(state.research)
    items = _mapping_entries(res.get("macro_news") or res.get("macro_flashes"))
    return _group_feed_by_date(items, res.get("macro_by_date"), state.trade_date, max_dates=14)


def _merge_pulse_map(grouped: Dict[str, Dict[str, Any]], src: Any, fallback_date: str) -> None:
    if not isinstance(src, Mapping):
        return
    for raw_dt, obj in src.items():
        if not isinstance(obj, Mapping):
            continue
        dt = _extract_iso_date(obj.get("trade_date") or raw_dt, fallback_date)
        if dt:
            grouped[dt] = {**dict(obj), "trade_date": dt}


def _build_pulse_by_date(state: DashboardState) -> tuple[List[str], Dict[str, Dict[str, Any]]]:
    res, mp = _as_map(state.research), _as_map(state.market_pulse)
    grouped: Dict[str, Dict[str, Any]] = {}
    _merge_pulse_map(grouped, res.get("pulse_by_date"), state.trade_date)
    _merge_pulse_map(grouped, mp.get("history"), state.trade_date)
    if any(mp.get(k) is not None for k in ("indices", "advancers", "decliners", "limit_up", "limit_down", "total")):
        mp_dt = _extract_iso_date(_pick(mp, "trade_date", "updated_at"), state.trade_date)
        if mp_dt:
            grouped.setdefault(mp_dt, {**dict(mp), "trade_date": mp_dt})
    dates = sorted(grouped.keys(), reverse=True)[:14]
    return dates, {d: grouped[d] for d in dates}


_DATE_MODE_FLAGS = {
    "today": {"today_act": " active", "all_act": "", "cal_act": "", "today_press": "true", "all_press": "false"},
    "all": {"today_act": "", "all_act": " active", "cal_act": "", "today_press": "false", "all_press": "true"},
    "date": {"today_act": "", "all_act": "", "cal_act": " active", "today_press": "false", "all_press": "false"},
    "empty": {"today_act": "", "all_act": "", "cal_act": "", "today_press": "false", "all_press": "false"},
}


def _date_switcher_view_state(
    dates: Sequence[str], selected: str, today: str  # CHANGED
) -> Dict[str, str]:
    latest_dt = today or next(iter(dates), "")  # CHANGED
    if not latest_dt:
        return {"latest": "", "cur": "", "label": "暂无日期", "disabled": " disabled", **_DATE_MODE_FLAGS["empty"]}
    cur_val = selected if selected in dates or selected in ("", latest_dt) else latest_dt  # CHANGED
    mode = "all" if not cur_val else ("today" if cur_val == latest_dt else "date")
    label = cur_val.replace("-", "/") if cur_val else "选择日期"
    return {"latest": latest_dt, "cur": cur_val, "label": label, "disabled": "", **_DATE_MODE_FLAGS[mode]}


def _render_date_switcher(
    key: str,
    select_id: str,
    dates: Sequence[str],
    *,
    selected: str = "",
    today: str,  # CHANGED
    aria_label: str = "选择日期",
) -> str:
    st = _date_switcher_view_state(dates, selected, today)  # CHANGED
    dis = st["disabled"]
    return (
        f'<div class="date-switcher date-toolbar" data-date-switcher="{_esc(key)}" data-include-all="1" data-value="{_esc(st["cur"])}" data-today="{_esc(st["latest"])}" role="group" aria-label="{_esc(aria_label)}">'  # CHANGED
        f'<div class="seg-mini">'
        f'<span class="seg-mini-pill" aria-hidden="true"></span>'
        f'<button type="button" class="seg-mini-btn{st["today_act"]}" data-ds-mode="today" aria-pressed="{st["today_press"]}"{dis}>当日</button>'
        f'<button type="button" class="seg-mini-btn{st["all_act"]}" data-ds-mode="all" aria-pressed="{st["all_press"]}"{dis}>全部</button>'
        f'</div>'
        f'<button type="button" id="{_esc(select_id)}" class="date-pick-btn ds-pick-btn{st["cal_act"]}" data-ds-trigger data-value="{_esc(st["cur"])}" aria-expanded="false" aria-controls="shared-date-popover" aria-label="{_esc(aria_label)}"{dis}>'
        f'<svg class="cal-ico" width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="2" y="3.2" width="12" height="10.8" rx="2.4" stroke="currentColor" stroke-width="1.4"/><path d="M2 6.5h12M5.5 1.8v2.4M10.5 1.8v2.4" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>'
        f'<span class="ds-pick-label mono num" data-ds-label>{_esc(st["label"])}</span>'
        f'</button>'
        f'</div>'
    )


def _render_shared_date_popover() -> str:
    return """
    <div id="shared-date-popover" class="date-popover shared-date-popover" role="dialog" aria-label="日历日期选择器" hidden>
      <div class="cal-head">
        <button type="button" class="cal-nav-btn" data-shared-cal-nav="-1" aria-label="上个月">‹</button>
        <strong id="shared-cal-month-lbl" class="cal-month-lbl num">—</strong>
        <button type="button" class="cal-nav-btn" data-shared-cal-nav="1" aria-label="下个月">›</button>
      </div>
      <div class="cal-weekdays" aria-hidden="true"><span>一</span><span>二</span><span>三</span><span>四</span><span>五</span><span>六</span><span>日</span></div>
      <div class="cal-grid" id="shared-cal-grid" role="grid" aria-label="月历日期网格"></div>
      <div class="cal-quick" id="shared-cal-quick">
        <button type="button" class="cal-quick-btn" data-shared-cal-quick="all" hidden>全部日期</button>
        <button type="button" class="cal-quick-btn" data-shared-cal-quick="latest">最新日期</button>
        <button type="button" class="cal-quick-btn" data-shared-cal-quick="prev">前一日</button>
        <button type="button" class="cal-quick-btn" data-shared-cal-quick="first">最早日期</button>
      </div>
    </div>"""


def _cctv_revision(state: DashboardState) -> str:  # CHANGED
    dates, by_date = _build_news_by_date(state)
    content = json.dumps((state.trade_date, dates, by_date), sort_keys=True, default=str)  # CHANGED
    return sha256(content.encode("utf-8")).hexdigest()


def _render_cctv_briefing_panel(state: DashboardState) -> str:
    news_dates, news_by_date = _build_news_by_date(state)
    cur_dt = news_dates[0] if news_dates else ""
    items = news_by_date.get(cur_dt, []) if cur_dt else []
    empty_text = "当前日期暂无新闻联播要点。"  # CHANGED
    cards_html = "".join(_render_cctv_card(it) for it in items) if items else f'<div class="empty-inline">{_esc(empty_text)}</div>'
    badge = f"共 {len(items)} 条 · 可下滑阅读" if items else "0 条要点"
    switcher = _render_date_switcher("cctv", "cctv-date-select", news_dates, selected=cur_dt, today=state.trade_date, aria_label="选择新闻联播日期")  # CHANGED
    return f"""
      <section class="surface cctv-panel" aria-label="新闻联播政策情报">
        <div class="panel-head">
          <div><h2>新闻联播 · 政策情报</h2><span class="sub-note">央视晚间政策主线与行业催化要点 · 点击卡片展开摘要</span></div>
          <div class="panel-head-tools">{switcher}<span class="count-tag num" id="cctv-count">{badge}</span></div>
        </div>
        <div class="cctv-grid" id="cctv-grid">{cards_html}</div>
      </section>"""


def _render_events_panel(state: DashboardState, prev: Mapping[str, Any], dates: Sequence[str], events_by_date: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:  # CHANGED
    sell_only = _as_seq(prev.get("sell_only_holdings"))
    cur_ev_dt = state.trade_date if state.trade_date in dates or not dates else dates[0]  # CHANGED
    all_events = [ev for d in dates for ev in events_by_date.get(d, ())]  # CHANGED
    shown_cnt = len(events_by_date.get(cur_ev_dt, ())) if cur_ev_dt else 0
    events_sw = _render_date_switcher("events", "events-date-select", dates, selected=cur_ev_dt, today=state.trade_date, aria_label="选择公告日期")  # CHANGED
    events_badge = f"共 {shown_cnt} 条 · 可下滑阅读" if shown_cnt else "0 条"
    return (
        f'<section class="surface intel-panel">'
        f'<div class="panel-head"><div><h2>08:45 盘前风控与隔夜 L1 公告</h2>'
        f'<span class="sub-note num" id="events-summary-sub" data-sell-only="{len(sell_only)}">只卖不买 {len(sell_only)} 项 · 公告 {shown_cnt} 条</span></div>'
        f'<div class="panel-head-tools">{events_sw}<span class="count-tag num" id="events-count">{events_badge}</span></div></div>'
        f'<ul class="flag-list">{_render_sell_only_list(sell_only)}</ul>'
        f'<div class="table-wrap compact-pad" id="events-table-wrap"><table class="data-table ann-table">'
        f'<thead><tr><th>代码 / 名称</th><th>公告日期</th><th>类型 / 方向</th><th>公告标题</th></tr></thead>'
        f'<tbody id="events-tbody">{_render_events_rows(all_events, active_date=cur_ev_dt)}</tbody></table></div>'
        f'</section>'
    )


def _render_action_view(state: DashboardState, reviews: Sequence[Mapping[str, Any]], event_dates: Sequence[str], events_by_date: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:  # CHANGED
    prev = _as_map(state.preview_0845)
    macro_dates, macro_by_date = _build_macro_by_date(state)
    cur_macro_dt = macro_dates[0] if macro_dates else ""
    macro = macro_by_date.get(cur_macro_dt, []) if cur_macro_dt else []
    review_dates = sorted({dt for r in reviews if (dt := _extract_iso_date(_pick(r, "trade_date", "date", "published_at")))}, reverse=True)
    macro_cue = f"共 {len(macro)} 条 · 可下滑阅读" if macro else "0 条"
    rev_cue = f"共 {len(reviews)} 篇 · 可下滑阅读" if reviews else "0 篇"
    intel_total = len(macro) + len(reviews)
    intel_badge = f"共 {intel_total} 条 · 可下滑阅读" if intel_total else "0 条"
    macro_sw = _render_date_switcher("macro", "macro-date-select", macro_dates, selected=cur_macro_dt, today=state.trade_date, aria_label="选择宏观快讯日期")  # CHANGED
    review_sw = _render_date_switcher("review", "review-date-select", review_dates, selected="", today=state.trade_date, aria_label="选择复盘归档日期")  # CHANGED
    return f"""
    <section id="view-action" class="view-panel active" role="tabpanel" aria-labelledby="tab-action">
      {_render_hero_section(state)}
      {_render_master_detail_holdings(state, "positions-tbody")}
      {_render_cctv_briefing_panel(state)}
      <div class="intel-grid">
        {_render_events_panel(state, prev, event_dates, events_by_date)}
        <section class="surface intel-panel">
          <div class="panel-head"><div><h2>宏观快讯与审计复盘</h2><span class="sub-note num" id="intel-summary-sub">快讯 {len(macro)} 条 · 复盘 {len(reviews)} 篇</span></div><span class="count-tag num" id="intel-total-count">{intel_badge}</span></div>
          <div class="digest-split">
            <div class="digest-col"><div class="sub-label-row"><div class="sub-label"><span>宏观与政策快讯</span><span class="sub-count num" id="macro-count">{macro_cue}</span></div>{macro_sw}</div><div class="digest-scroll digest-macro-scroll" id="macro-list">{_render_digest_list(macro, "暂无宏观政策与巨潮公告快讯。")}</div></div>
            <div class="digest-divider" aria-hidden="true"></div>
            <div class="digest-col"><div class="sub-label-row"><div class="sub-label"><span>每日 / 每周审计与复盘</span><span class="sub-count num" id="review-count">{rev_cue}</span></div>{review_sw}</div><div class="digest-scroll digest-review-scroll" id="review-list">{_render_reviews_list(reviews, "暂无审计及复盘归档。")}</div></div>
          </div>
        </section>
      </div>
    </section>"""


def _render_held_event(ev: Mapping[str, Any], holders: Mapping[int, str], selected: str) -> str:  # CHANGED
    day = str(ev["ann_date"])
    hidden = " hidden" if selected and day != selected else ""
    url, title = _safe_cninfo_url(ev["adjunct_url"]), _esc(ev["title"])  # CHANGED
    books = " ".join(str(index) for index in holders)  # CHANGED
    chips = "".join(f'<span class="held-ann-chip">{_esc(label)}</span>' for label in sorted(set(holders.values())))  # CHANGED
    title_html = f'<span class="held-ann-title-text">{title}</span>'  # CHANGED
    source = ""  # CHANGED
    if url:  # CHANGED
        attrs = f'href="{_esc(url)}" target="_blank" rel="noopener noreferrer"'  # CHANGED
        title_html = f'<a class="ann-link" {attrs}>{title_html}<span aria-hidden="true">↗</span></a>'  # CHANGED
        source = f'<a class="held-ann-source" {attrs} aria-label="查看原文：{title}">原文 ↗</a>'  # CHANGED
    return (
        f'<li class="held-ann-row" data-ann-date="{_esc(day)}" data-ann-books="{books}"{hidden}>'  # CHANGED
        f'<div class="held-ann-stock">{_event_stock_html(ev["code_6"], ev["stock_name"])}</div>'  # CHANGED
        f'<div class="held-ann-content">{title_html}<div class="held-ann-bots">{chips}</div></div>'  # CHANGED
        f'{_event_badges_html(ev)}<div class="held-ann-date">'  # CHANGED
        f'<time class="mono num" datetime="{_esc(day)}">{_esc(day)}</time>{source}</div></li>'  # CHANGED
    )


def _held_bot_labels_by_stock(state: DashboardState) -> Dict[str, Dict[int, str]]:  # CHANGED
    labels = _dashboard_bot_labels(state)
    holders: Dict[str, Dict[int, str]] = {}  # CHANGED
    for index, (_, _, positions) in enumerate(_strategy_groups(_as_map(state.shadow_summary))):  # CHANGED
        for pos in positions:  # CHANGED
            code = str(pos.get("code_6") or pos.get("symbol") or "").split(".")[-1]  # CHANGED
            if code and float(pos.get("qty", 1) or 0) > 0:  # CHANGED
                holders.setdefault(code, {})[index] = _row_bot_label(pos, labels)  # CHANGED
    return holders


def _render_held_events_panel(state: DashboardState, events_by_date: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:  # CHANGED
    holders = _held_bot_labels_by_stock(state)
    held_rows = [ev for entries in events_by_date.values() for ev in entries if ev["code_6"] in holders]
    dates = list(dict.fromkeys(ev["ann_date"] for ev in held_rows))
    selected = state.trade_date if state.trade_date in dates else next(iter(dates), state.trade_date)  # CHANGED
    switcher = _render_date_switcher("held-events", "held-events-date-select", dates, selected=selected, today=state.trade_date, aria_label="选择持仓股公告日期")
    rows = "".join(_render_held_event(ev, holders[ev["code_6"]], selected) for ev in held_rows)
    count = sum(ev["ann_date"] == selected for ev in held_rows)
    columns_hidden, empty_hidden = ("", " hidden") if count else (" hidden", "")  # CHANGED
    return f"""
      <section class="surface held-ann-panel" aria-labelledby="held-events-title">
        <!-- CHANGED: align the disclosure header and columns with the holdings panel. -->
        <div class="panel-head">
          <div><h2 id="held-events-title">持仓股公告</h2><span class="sub-note" id="held-events-sub">当前持仓标的 · 巨潮官方信披同步</span></div>
          <div class="panel-head-tools">{switcher}<output class="count-tag num" id="held-events-count" aria-live="polite">{count} 条</output></div>
        </div>
        <div class="held-ann-scroll">
          <div class="held-ann-columns" aria-hidden="true"{columns_hidden}><span>标的</span><span>公告标题与关联持仓</span><span>类型与情绪</span><span>披露日期</span></div>
          <ul class="held-ann-list" id="held-events-list">{rows}
            <li class="held-ann-empty" data-empty{empty_hidden}>{_esc(selected)} 暂无持仓股公告</li>
          </ul>
        </div>
      </section>"""


def _render_holdings_view(state: DashboardState, events_by_date: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:  # CHANGED
    return f"""
    <section id="view-holdings" class="view-panel" role="tabpanel" aria-labelledby="tab-holdings" hidden>
      <div class="page-head"><h1>各策略持仓</h1><span class="page-meta mono">多策略独立账本 · {_esc(state.trade_date)}</span></div>
      {_render_master_detail_holdings(state, "all-positions-tbody")}
      {_render_held_events_panel(state, events_by_date)}
    </section>"""


def _series_role_class(key: str, challenger_rank: int, *, track_b_seen: bool = False) -> str:
    track, arm = key.split(":", 1)
    low = arm.lower()
    if track == "A" and low == "incumbent":
        return "series-inc"
    if low == "passive_null":
        return "series-bench"
    if low == "cash":
        return "series-cash"
    if (track == "B" or "micro" in low) and not track_b_seen:
        return "series-b"
    return f"series-c{(challenger_rank % 10) + 1}"


def _pick_shadow_series(
    nav_series: Mapping[str, Sequence[Mapping[str, Any]]],
    labels: Optional[Mapping[str, str]] = None,
) -> List[tuple[str, str, str, Sequence[Mapping[str, Any]]]]:
    order_rank = {"A:incumbent": 0, "A:passive_null": 8, "A:cash": 9}
    ordered = sorted(
        (k for k in nav_series if ":" in k and nav_series[k]),
        key=lambda k: (order_rank[k], k) if k in order_rank else (1 if k.startswith("A:") else 5, k),
    )
    result: List[tuple[str, str, str, Sequence[Mapping[str, Any]]]] = []
    c_idx, track_b_seen = 0, False
    lbl_map = labels or {}
    for k in ordered:
        track, arm = k.split(":", 1)
        cls = _series_role_class(k, c_idx, track_b_seen=track_b_seen)
        track_b_seen = track_b_seen or cls == "series-b"
        c_idx += int(cls.startswith("series-c"))
        result.append((k, f"{lbl_map.get(k) or _bot_name(arm, {})} · {_track_label(track)}", cls, nav_series[k]))
    return result


def _shadow_chart_geom(
    active: Sequence[tuple[str, str, str, Sequence[Mapping[str, Any]]]], metric: str
) -> tuple[List[str], Dict[str, float]]:
    dates = sorted({pt["trade_date"] for _, _, _, pts in active for pt in pts})
    values = [_chart_value(pt, metric) for _, _, _, pts in active for pt in pts]
    if metric != "total_equity":
        values.append(0.0)
    low, high = min(values), max(values)
    pad = max(0.25 if metric == "return" else 500.0, (high - low) * 0.1)
    geom = {"pad_l": 64.0, "pad_t": 18.0, "plot_w": 1196.0, "plot_h": 278.0, "v_min": low - pad, "span": high - low + 2.0 * pad}
    return dates, geom


def _render_shadow_series_item(
    key: str, lbl: str, cls: str, pts: Sequence[Mapping[str, Any]],
    date_idx: Mapping[str, int], geom: Mapping[str, float], metric: str,
) -> tuple[str, str, str]:
    s_pts = sorted(pts, key=lambda p: p["trade_date"])
    last_val = _chart_value(s_pts[-1], metric)
    last_txt = f"{last_val:+.2f}%" if metric == "return" else f"¥{last_val:,.0f}"
    legend = (
        f'<button type="button" class="legend-pill" data-series="{_esc(key)}" data-series-cls="{cls}" aria-pressed="false">'
        f'<i class="legend-swatch {cls}"></i><span>{_esc(lbl)}</span><strong class="legend-val num">{_esc(last_txt)}</strong></button>'
    )
    denom = len(date_idx) - 1
    coords = [
        (geom["pad_l"] + geom["plot_w"] * (date_idx[pt["trade_date"]] / denom if denom > 0 else 0.5),
         geom["pad_t"] + geom["plot_h"] * (1.0 - (_chart_value(pt, metric) - geom["v_min"]) / geom["span"]))
        for pt in s_pts
    ]
    if len(coords) == 1:
        x, y = coords[0]
        return legend, "", f'<g class="series-group" data-series-group="{_esc(key)}"><circle class="chart-series {cls}" cx="{x:.2f}" cy="{y:.2f}" r="3.4"/></g>'
    line_d = _smooth_bezier_path(coords)
    base_y = geom["pad_t"] + geom["plot_h"]
    area_html = (
        f'<path d="{line_d} L{coords[-1][0]:.2f},{base_y:.2f} L{coords[0][0]:.2f},{base_y:.2f} Z" '
        f'class="chart-area {cls}" data-series-area="{_esc(key)}" fill="url(#shadow-grad-{_esc(metric)})"/>'
        if cls == "series-c1" else ""
    )
    draw_cls = " draw-curve" if cls in ("series-inc", "series-c1") else ""
    lx, ly = coords[-1]
    svg_group = f'<g class="series-group" data-series-group="{_esc(key)}"><path class="chart-series {cls}{draw_cls}" d="{line_d}"/><circle class="chart-end {cls}" cx="{lx:.2f}" cy="{ly:.2f}" r="3.4"/></g>'
    return legend, area_html, svg_group


def _render_shadow_axes(dates: Sequence[str], geom: Mapping[str, float], metric: str) -> str:
    axes = []
    for i in range(5):
        y = geom["pad_t"] + geom["plot_h"] * i / 4.0
        val = geom["v_min"] + geom["span"] * (1.0 - i / 4.0)
        lbl = f"{val:+.1f}%" if metric == "return" else f"¥{val:,.0f}"
        axes.append(
            f'<line x1="{geom["pad_l"]:.1f}" y1="{y:.2f}" x2="{geom["pad_l"] + geom["plot_w"]:.1f}" y2="{y:.2f}" class="chart-grid"/>'
            f'<text x="{geom["pad_l"] - 12:.1f}" y="{y + 4:.2f}" text-anchor="end" class="chart-axis num">{lbl}</text>'
        )
    if metric != "total_equity" and geom["v_min"] < 0.0 < (geom["v_min"] + geom["span"]):
        zy = geom["pad_t"] + geom["plot_h"] * (1.0 - (0.0 - geom["v_min"]) / geom["span"])
        axes.append(f'<line x1="{geom["pad_l"]:.1f}" y1="{zy:.2f}" x2="{geom["pad_l"] + geom["plot_w"]:.1f}" y2="{zy:.2f}" class="chart-zero"/>')
    x_span = len(dates) - 1
    for idx in sorted({round(x_span * i / 4) for i in range(5)}):
        x = geom["pad_l"] + geom["plot_w"] * (idx / x_span if x_span > 0 else 0.5)
        axes.append(f'<text x="{x:.2f}" y="324" text-anchor="middle" class="chart-axis date-tick mono">{_esc(dates[idx])}</text>')
    return "".join(axes)


def _filter_shadow_series(
    nav_series: Mapping[str, Sequence[Mapping[str, Any]]], metric: str
) -> List[tuple[str, str, str, Sequence[Mapping[str, Any]]]]:
    filtered = {k: _filter_metric_points(pts, metric) for k, pts in nav_series.items()}
    return _pick_shadow_series(filtered)


def _render_shadow_svg(nav_series: Mapping[str, Sequence[Mapping[str, Any]]], metric: str) -> str:
    active = _filter_shadow_series(nav_series, metric)
    hidden = " hidden" if metric != "return" else ""
    if not active:
        return f'<div class="empty-state chart-empty" data-metric="{metric}"{hidden}>暂无该指标的净值记录。</div>'
    return f'<div class="shadow-chart-pane" data-metric="{_esc(metric)}" data-shadow-focus="ALL" data-lazy-chart="1"{hidden}></div>'


# CHANGED: Pack structured rationale and fee breakdown fields for full-width expandable cards.
def _fee_breakdown_fields(row: Mapping[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    comm = float(_pick(row, "commission", "fee_rmb", "fee", default=0.0))
    stamp = float(row.get("stamp_duty") or 0.0)
    transfer = float(row.get("transfer_fee") or 0.0)
    div_t = float(row.get("dividend_tax") or 0.0)
    fee_label = "佣金" if row.get("commission") is not None else "执行费用"
    total_fee = f"{comm + stamp + transfer + div_t:.2f}"
    comm_txt = f"¥{comm:.2f}"
    stamp_txt = _fmt_rmb(row.get("stamp_duty"))
    transfer_txt = _fmt_rmb(row.get("transfer_fee"))
    div_txt = f"¥{div_t:.2f}"
    fees_summary = f"{fee_label} {comm_txt} · 印花税 {stamp_txt} · 过户费 {transfer_txt} · 红利税 {div_txt}"
    return total_fee, fee_label, comm_txt, stamp_txt, transfer_txt, div_txt, fees_summary


def _order_fee_detail(o: Mapping[str, Any]) -> tuple[str, ...]:
    total_fee, fee_label, comm_txt, stamp_txt, transfer_txt, div_txt, fees_summary = _fee_breakdown_fields(o)
    rationale = _clip_reason_text(
        _pick(o, "rationale", "reason", default=""), STATIC_MAX_BLOTTER_RATIONALE_CHARS
    ) or "—"
    reject = str(o.get("reject_reason") or "").strip()
    ot_raw = str(o.get("order_type") or "")
    order_type = _ORDER_TYPE_ZH.get(ot_raw.upper(), ot_raw or "—")
    low, high = o.get("cond_low"), o.get("cond_high")
    band = f" · {_fmt_rmb(low)}–{_fmt_rmb(high)}" if low is not None and high is not None else ""
    return (
        total_fee, _esc(rationale), _esc(f"{order_type}{band}"), _esc(reject),
        fee_label, comm_txt, stamp_txt, transfer_txt, div_txt, fees_summary,
    )


def _order_side_status(o: Mapping[str, Any]) -> tuple[str, str, str, str]:
    side_raw = str(o.get("side") or "").upper()
    status_raw = str(o.get("status") or "")
    return ("sell" if side_raw == "SELL" else "buy"), {"SELL": "卖出", "BUY": "买入"}.get(side_raw, side_raw or "—"), status_raw, _ORDER_STATUS_ZH.get(status_raw.upper(), status_raw or "—")


def _pack_order_row(
    o: Mapping[str, Any], labels: Mapping[str, str], lookup: Optional[Mapping[str, str]] = None,
) -> tuple[str, ...]:  # CHANGED
    dt = str(o.get("trade_date") or "")
    px_val, sbps_val = _pick(o, "exec_price", "fill_price"), o.get("shortfall_bps")
    filled, qty = int(o.get("filled_qty") or 0), int(_pick(o, "qty", "filled_qty", default=0))
    side_cls, side_txt, status_raw, status_txt = _order_side_status(o)
    sym = str(o.get("symbol") or "")
    code6 = str(o.get("code_6") or sym.split(".")[-1]).strip()
    sname = _resolve_stock_name(o.get("name"), sym, code6, lookup or {})
    return (
        _esc(dt), _esc(status_raw), _esc(_row_bot_label(o, labels)),  # CHANGED
        _esc(_track_label(o.get("track", "A"))), _esc(sym), side_cls, _esc(side_txt),
        f"{filled:,} / {qty:,}", f"¥{float(px_val):.2f}" if px_val is not None else "—",
        f"{float(sbps_val):+.2f}" if sbps_val is not None else "—", _esc(status_txt),
        *_order_fee_detail(o), _esc(code6), _esc(sname),
    )


def _closed_ret_pct(c: Mapping[str, Any]) -> Any:
    ret_pct = c.get("return_pct")
    if ret_pct is None and c.get("entry_avg_cost") and c.get("exit_price"):
        return float(c["exit_price"]) / max(float(c["entry_avg_cost"]), 1e-6) - 1.0
    return ret_pct


def _closed_fee_detail(c: Mapping[str, Any]) -> tuple[str, ...]:  # CHANGED
    total_fee, fee_label, comm_txt, stamp_txt, transfer_txt, div_txt, fees_summary = _fee_breakdown_fields(c)
    rationale = _clip_reason_text(_pick(c, "rationale", "reason", default=""), 360) or "—"
    entry_px, exit_px = c.get("entry_avg_cost"), c.get("exit_price")
    meta = f"建仓 ¥{float(entry_px):.2f} → 卖出 ¥{float(exit_px):.2f}" if entry_px is not None and exit_px is not None else "已平仓归因"
    return total_fee, _esc(rationale), _esc(meta), fee_label, comm_txt, stamp_txt, transfer_txt, div_txt, fees_summary


def _pack_closed_row(c: Mapping[str, Any], labels: Mapping[str, str]) -> tuple[str, ...]:  # CHANGED
    dt = str(_pick(c, "trade_date", "exit_date", default=""))
    dates = f"{_esc(c['entry_date'])} &rarr; {_esc(dt)}" if c.get("entry_date") else _esc(dt)
    days = f"{int(c['holding_days'])} 天" if c.get("holding_days") is not None else "—"
    net_pnl = float(c.get("net_pnl", 0.0))
    return (
        _esc(dt), str(net_pnl), dates, _esc(c.get("symbol")), _esc(c.get("name") or ""), days,
        _pnl_class(net_pnl), f"{net_pnl:+,.2f}", _esc(_fmt_pct(_closed_ret_pct(c))),
        _pnl_class(c.get("benchmark_excess_pct")), _esc(_fmt_pct(c.get("benchmark_excess_pct"))),
        _esc(_fmt_pct(c.get("mfe_pct"))), _esc(_fmt_pct(c.get("mae_pct"))),
        _esc(_row_bot_label(c, labels)), _esc(_track_label(c.get("track", "A"))),  # CHANGED
        *_closed_fee_detail(c),
    )


def _shadow_slot_prefixes(
    ov: Mapping[str, Any], labels: Optional[Mapping[str, str]], has_binding_context: bool,
) -> tuple[str, str]:
    lbl_map = labels or {}
    inc_key, chall_key = str(ov.get("inc_key") or "A:incumbent"), str(ov.get("chall_key") or "A:challenger")
    inc_lbl = lbl_map.get(inc_key) or ("现任冠军（空缺 · 待 L3 晋升）" if has_binding_context else "")
    chall_lbl = lbl_map.get(chall_key) or ("挑战者（空缺 · 待 L3 晋升）" if has_binding_context else "")
    return (f"{inc_lbl} · " if inc_lbl else ""), (f"{chall_lbl} · " if chall_lbl else "")


def _render_shadow_kpi_strip(
    sh: Mapping[str, Any],
    tl: Optional[Mapping[str, Any]] = None,
    *,
    labels: Optional[Mapping[str, str]] = None,
    has_binding_context: bool = False,
    bound_arms: Optional[set[str]] = None,
) -> str:
    ov = _extract_shadow_overview(sh, bound_arms=bound_arms)
    sessions_a, target_a = ov["sessions_a"], max(1, ov["target_a"])
    sessions_b, target_b = ov["sessions_b"], max(1, ov["target_b"])
    sbps = sh.get("mean_shortfall_bps")
    inc_a, chall_a, null_a = ov["inc"], ov["chall"], ov["null"]
    inc_sub_slot, chall_sub_slot = _shadow_slot_prefixes(ov, labels, has_binding_context)
    guardrails = _as_map(sh.get("guardrails"))
    ga_state = str(_as_map(guardrails.get("A")).get("state") or "ACTIVE")
    gb_state = str(_as_map(guardrails.get("B")).get("state") or "ACTIVE")
    guard_zh = "e-process 全轨正常" if (ga_state == "ACTIVE" and gb_state == "ACTIVE") else f"触发降级保护 (A:{ga_state} / B:{gb_state})"
    wb_zh = str(_as_map(_as_map(tl).get("weekly_budget")).get("mode_zh") or "冷启动 2/6")
    return f"""
      <div class="surface kpi-strip cols-4">
        <div class="strip-item strip-arc">
          <div><span class="hkpi-label">分轨影子盘进度 (Stage 2)</span><strong class="strip-val num">A {sessions_a}/{target_a} · B {sessions_b}/{target_b}</strong><span class="hkpi-sub">B 轨闭环 {ov["rt_b"]}/{ov["target_rt_b"]} · A 轨闭环 {ov["rt_a"]}/{ov["target_rt_a"]}</span></div>
          {_render_progress_arc(sessions_a, target_a)}
        </div>
        <div class="strip-item"><span class="hkpi-label">{_glossary_term("现任冠军", "incumbent / challenger")} · {_glossary_term("A 轨", "Track A / Track B")}</span><strong class="strip-val num">{_esc(_fmt_rmb(_pick(inc_a, "total_equity", "equity")))}</strong><span class="hkpi-sub num {_pnl_class(inc_a.get('cum_return'))}">{_esc(inc_sub_slot)}累计 {_esc(_fmt_pct(inc_a.get('cum_return')))} · {_esc(guard_zh)}</span></div>
        <div class="strip-item"><span class="hkpi-label">{_glossary_term("领跑挑战者", "incumbent / challenger")} · A 轨</span><strong class="strip-val num">{_esc(_fmt_rmb(_pick(chall_a, "total_equity", "equity")))}</strong><span class="hkpi-sub num {_pnl_class(chall_a.get('cum_return'))}">{_esc(chall_sub_slot)}{_esc(_fmt_pct(chall_a.get('cum_return')))} · {_glossary_term("主板基准", "passive_null")} {_esc(_fmt_pct(null_a.get('cum_return')))}</span></div>
        <div class="strip-item"><span class="hkpi-label">{_glossary_term("平均滑点", "滑点/容量压力测试")} / {_glossary_term("周预算", "每周配额")}</span><strong class="strip-val num">{_esc(f"{float(sbps):+.2f} bps" if sbps is not None else "—")}</strong><span class="hkpi-sub">14:40 快照 · 预算 {_esc(wb_zh)}</span></div>
      </div>"""


def _render_shadow_tables(orders: Sequence[Mapping[str, Any]], closed: Sequence[Mapping[str, Any]], today: str) -> str:  # CHANGED
    order_dates = sorted({dt for o in orders if (dt := _extract_iso_date(o.get("trade_date")))}, reverse=True)
    closed_dates = sorted({dt for c in closed if (dt := _extract_iso_date(_pick(c, "trade_date", "exit_date")))}, reverse=True)
    order_sw = _render_date_switcher("blotter", "blotter-date-select", order_dates, today=today, aria_label="筛选委托流水日期")  # CHANGED
    closed_sw = _render_date_switcher("closed", "closed-date-select", closed_dates, today=today, aria_label="筛选已平仓归因日期")  # CHANGED
    order_rows = f'<tr data-empty{" hidden" if orders else ""}><td colspan="9" class="empty-cell">所选日期暂无委托或成交。</td></tr>'  # CHANGED
    closed_rows = f'<tr data-empty{" hidden" if closed else ""}><td colspan="8" class="empty-cell">所选日期暂无已平仓记录。</td></tr>'  # CHANGED
    return f"""
      <section class="surface table-panel">
        <div class="panel-head"><h2>委托与成交流水</h2><div class="panel-head-tools">{order_sw}<span class="count-tag num" id="blotter-count">{len(orders)} 笔</span></div></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>日期</th><th>策略账户</th><th>股票名称</th><th>方向</th><th class="tr-right">成交 / 委托量</th><th class="tr-right">成交价</th><th class="tr-right">滑点 (bps)</th><th>状态</th><th>理由 / 税费明细</th></tr></thead><tbody id="blotter-tbody">{order_rows}</tbody></table></div>
      </section>
      <section class="surface table-panel">
        <div class="panel-head"><h2>已平仓交易归因</h2><div class="panel-head-tools">{closed_sw}<span class="count-tag num" id="closed-count">{len(closed)} 笔</span></div></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>持有区间</th><th>标的</th><th class="tr-right">持有</th><th class="tr-right">净盈亏 / %</th><th class="tr-right">超额收益</th><th class="tr-right">最大浮盈 / {_glossary_term("回撤", "最大回撤")}</th><th>策略账户</th><th>归因 / 税费明细</th></tr></thead><tbody id="closed-tbody">{closed_rows}</tbody></table></div>
      </section>"""


def _opt_float(val: Any) -> Optional[float]:
    return None if val is None else float(val)


def _index_day_orders(orders: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:  # CHANGED
    by_day: Dict[str, Dict[str, Any]] = {}
    for o in orders:
        if f"{o.get('track')}:{o.get('arm_id')}" != key or not o.get("filled_qty"):  # CHANGED
            continue
        dt = str(o.get("trade_date") or "")
        if not dt:
            continue
        rec = by_day.setdefault(dt, {"count": 0, "top_sym": "", "slip": None})
        rec["count"] += 1
        if not rec["top_sym"]:
            rec["top_sym"] = str(o.get("symbol") or "")
            rec["slip"] = _opt_float(o.get("shortfall_bps"))
    return by_day


def _skyline_day_pnl(i: int, eq: Optional[float], prev_eq: Optional[float], pnl: Optional[float], prev_pnl: float) -> Optional[float]:
    if eq is not None and prev_eq is not None:
        return eq - prev_eq
    if pnl is not None and i > 0:
        return pnl - prev_pnl
    return pnl


def _skyline_day_entry(
    i: int, pt: Mapping[str, Any], prev: tuple[float, Optional[float], float],
    day_orders: Mapping[str, Mapping[str, Any]], bench_map: Mapping[str, float],
) -> tuple[Dict[str, Any], tuple[float, Optional[float], float]]:
    prev_cum, prev_eq, prev_pnl = prev
    dt = str(pt.get("trade_date") or "")
    raw_cum = pt.get("cum_return")
    cum = float(raw_cum) if raw_cum is not None else float(pt.get("nav", 1.0)) - 1.0
    eq, pnl, raw_dr = _opt_float(pt.get("total_equity")), _opt_float(pt.get("net_pnl")), _opt_float(pt.get("daily_return"))
    dr = raw_dr if raw_dr is not None else (((1.0 + cum) / max(1e-6, 1.0 + prev_cum) - 1.0) if i > 0 else cum)
    od, bench_cum = day_orders.get(dt) or {}, bench_map.get(dt)
    entry = {
        "trade_date": dt, "daily_return": dr, "daily_pnl": _skyline_day_pnl(i, eq, prev_eq, pnl, prev_pnl),
        "total_equity": eq, "cum_return": cum, "excess": None if bench_cum is None else (cum - bench_cum),
        "orders": int(od.get("count", 0)), "top_sym": str(od.get("top_sym") or ""), "slip": od.get("slip"),
    }
    return entry, (cum, eq, prev_pnl if pnl is None else pnl)


def _derive_skyline_days(sh: Mapping[str, Any]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    nav_map = _as_map(sh.get("nav_series"))
    key = _extract_shadow_overview(sh)["inc_key"]  # CHANGED
    pts = sorted(_as_seq(nav_map.get(key)), key=lambda p: str(p.get("trade_date") or ""))  # CHANGED
    bench_map = {
        str(p.get("trade_date") or ""): float(p["cum_return"]) if p.get("cum_return") is not None else float(p.get("nav", 1.0)) - 1.0
        for p in _as_seq(nav_map.get("A:passive_null"))
    }
    day_orders = _index_day_orders(_as_seq(sh.get("recent_orders")), key)  # CHANGED
    days: List[Dict[str, Any]] = []
    prev: tuple[float, Optional[float], float] = (0.0, None, 0.0)
    offset = max(0, len(pts) - 60)  # CHANGED
    if offset:
        _, prev = _skyline_day_entry(0, pts[offset - 1], prev, day_orders, bench_map)
    for i, pt in enumerate(pts[offset:], offset):  # CHANGED
        entry, prev = _skyline_day_entry(i, pt, prev, day_orders, bench_map)
        days.append(entry)
    return days, _summarize_skyline_stats(days, prev[0] if pts else None)


def _summarize_skyline_stats(days: Sequence[Mapping[str, Any]], cum_ret: Optional[float]) -> Dict[str, Any]:
    win_days, best_ret, cur_streak, max_streak = 0, None, 0, 0
    for d in days:
        r = float(d["daily_return"])
        best_ret = r if best_ret is None else max(best_ret, r)
        is_win = r > 1e-6
        win_days += int(is_win)
        cur_streak = cur_streak + 1 if is_win else 0
        max_streak = max(max_streak, cur_streak)
    max_abs = max([abs(float(d["daily_return"])) for d in days] + [0.012])
    return {
        "completed": len(days), "win_days": win_days, "best_ret": best_ret,
        "max_streak": max_streak, "cum_ret": cum_ret, "max_abs": max_abs,
    }


_UP_TIERS = ((0.0095, "up-4"), (0.005, "up-3"), (0.002, "up-2"))
_DN_TIERS = ((-0.006, "dn-3"), (-0.0025, "dn-2"))


def _skyline_tier_and_height(ret: float, max_abs: float) -> tuple[str, str, int]:
    if abs(ret) <= 1e-5:
        return "flat", "m-0", 8
    ratio = min(1.0, abs(ret) / max(max_abs, 1e-4))
    height = int(round(12 + 64 * (ratio ** 0.85)))
    mono = "m-4" if ratio >= 0.76 else ("m-3" if ratio >= 0.50 else ("m-2" if ratio >= 0.25 else "m-1"))
    if ret > 0:
        return next((lbl for thr, lbl in _UP_TIERS if ret >= thr), "up-1"), mono, height
    return next((lbl for thr, lbl in _DN_TIERS if ret <= thr), "dn-1"), mono, height


def _derive_skyline_year_slots(days: Sequence[Mapping[str, Any]]) -> List[Optional[Dict[str, Any]]]:
    slots: List[Optional[Dict[str, Any]]] = [None] * 200  # CHANGED: Undated history has no valuation.
    for j in range(60):
        if j < len(days):
            slots.append({**dict(days[j]), "sealed_day": j + 1})
        else:
            slots.append(None)
    return slots


def _pack_skyline_record(day: Mapping[str, Any], tier: str) -> Dict[str, Any]:
    ret, dpnl, dt = float(day["daily_return"]), day.get("daily_pnl"), str(day["trade_date"])
    s_day = int(day.get("sealed_day") or 0)
    pnl_txt = f"{'+' if float(dpnl) >= 0 else '−'}¥{abs(float(dpnl)):,.2f}" if dpnl is not None else "—"  # CHANGED
    exc_txt = _fmt_pct(day.get("excess")) if day.get("excess") is not None else "—"
    rec: Dict[str, Any] = {
        "d": dt, "sd": s_day, "t": tier, "r": f"{ret * 100.0:+.2f}%",
        "p": pnl_txt, "n": _fmt_rmb(day.get("total_equity")), "e": exc_txt,
        "o": int(day.get("orders", 0)),
    }
    sym = str(day.get("top_sym") or "")
    if sym:
        rec["s"] = sym
    slip = day.get("slip")
    if slip is not None:
        rec["sl"] = f"{float(slip):+.2f} bps"
    return rec


def _render_skyline_cell(idx: int, day: Optional[Mapping[str, Any]], max_abs: float) -> Optional[Dict[str, Any]]:
    if day is None:
        return None
    tier, mono_tier, height = _skyline_tier_and_height(float(day["daily_return"]), max_abs)
    rec = _pack_skyline_record(day, tier)
    rec["m"] = mono_tier
    rec["h"] = height
    return rec


def _skyline_col_label(
    slots: Sequence[Optional[Mapping[str, Any]]], col: int, prev_m: str, last_lbl_col: int, marked_pending: bool
) -> tuple[str, str, int, bool]:
    slot = slots[col * 5] if col * 5 < len(slots) else None
    dt = str(slot["trade_date"]) if slot else ""
    mm = dt[5:7] if len(dt) >= 7 else ""
    if col - last_lbl_col < 3:
        return "", prev_m, last_lbl_col, marked_pending
    if mm and mm != prev_m:
        return f"{int(mm)}月", mm, col, marked_pending
    if not dt and not marked_pending:
        return "待交易", prev_m, col, True
    return "", prev_m, last_lbl_col, marked_pending


def _render_skyline_months(slots: Sequence[Optional[Mapping[str, Any]]]) -> List[str]:
    labels: List[str] = []
    prev_m, last_lbl_col, marked_pending = "", -99, False
    for col in range(52):
        lbl, prev_m, last_lbl_col, marked_pending = _skyline_col_label(slots, col, prev_m, last_lbl_col, marked_pending)
        labels.append(lbl)
    return labels


def _render_skyline_detail_panel() -> str:
    return """
          <aside class="glass-inspector sky-detail-panel" id="skyline-detail" aria-label="单日收益与执行详情" hidden>
            <div class="insp-head">
              <div><strong class="mono" id="sky-det-date">—</strong><span class="muted num" id="sky-det-day">第 — 交易日</span></div>
              <div class="insp-head-acts">
                <button type="button" class="step-btn" data-sky-step="-1" aria-label="上一交易日" title="上一交易日 (←)">‹</button>
                <button type="button" class="step-btn" data-sky-step="1" aria-label="下一交易日" title="下一交易日 (→)">›</button>
                <button type="button" class="btn-subtle" data-sky-back>返回 2D</button>
              </div>
            </div>
            <div class="insp-hero-row num">
              <div class="insp-big-box"><span class="muted">当日收益</span><strong class="insp-big" id="sky-det-ret">—</strong></div>
              <div class="insp-big-box"><span class="muted">当日盈亏</span><strong class="insp-mid" id="sky-det-pnl">—</strong></div>
            </div>
            <div class="insp-grid num">
              <div class="insp-kv"><span class="muted">累计净值</span><strong id="sky-det-nav">—</strong></div>
              <div class="insp-kv"><span class="muted">超额主板基准</span><strong id="sky-det-excess">—</strong></div>
              <div class="insp-kv"><span class="muted">成交笔数</span><strong id="sky-det-orders">—</strong></div>
              <div class="insp-kv"><span class="muted">主力标的 / 滑点</span><strong class="mono" id="sky-det-exec">—</strong></div>
            </div>
            <div class="insp-regime"><span class="muted">市场制度</span><span id="sky-det-regime">—</span></div>
          </aside>"""


def _render_skyline_controls() -> str:
    return """
            <div class="sky-controls">
              <div class="seg-mini sky-palette-seg" data-sky-palette-toggle role="group" aria-label="热力图配色模式">
                <span class="seg-mini-pill" aria-hidden="true"></span>
                <button type="button" class="seg-mini-btn active" data-sky-palette="pnl" aria-pressed="true">红绿盈亏</button>
                <button type="button" class="seg-mini-btn" data-sky-palette="mono" aria-pressed="false">单色热度</button>
              </div>
              <div class="sky-zoom-pill num" role="group" aria-label="热力图缩放控制">
                <button type="button" class="sky-zbtn" data-sky-zoom="out" aria-label="缩小">−</button>
                <button type="button" class="sky-zbtn sky-zpct" id="sky-zoom-readout" data-sky-zoom="reset" title="重置缩放">100%</button>
                <button type="button" class="sky-zbtn" data-sky-zoom="in" aria-label="放大">+</button>
              </div>
              <div class="seg-mini sky-angle-seg" id="sky-angle-seg" data-sky-angle-toggle role="group" aria-label="3D 视角切换" hidden>
                <span class="seg-mini-pill" aria-hidden="true"></span>
                <button type="button" class="seg-mini-btn active" data-sky-angle="iso" aria-pressed="true">等轴视角</button>
                <button type="button" class="seg-mini-btn" data-sky-angle="top" aria-pressed="false">全景俯瞰</button>
              </div>
              <div class="seg-mini" data-skyline-toggle role="group" aria-label="热力图维度切换">
                <span class="seg-mini-pill" aria-hidden="true"></span>
                <button type="button" class="seg-mini-btn active" data-sky-mode="2d" aria-pressed="true">2D 平面</button>
                <button type="button" class="seg-mini-btn" data-sky-mode="3d" aria-pressed="false">3D 天际线</button>
              </div>
            </div>"""


def _render_skyline_footer(completed: int) -> str:
    return (
        f'<div class="sky-foot">'
        f'<span class="muted">52 周 × 5 交易日 · 滚轮缩放 · 键盘 ← / → 逐日检视 · 封闭窗口 {completed}/60</span>'
        f'<div class="sky-legend sky-legend-mono" aria-label="单色热度图例"><span class="sky-leg-lbl">少</span>'
        f'<i class="sky-swatch m-0" title="持平"></i><i class="sky-swatch m-1"></i><i class="sky-swatch m-2"></i><i class="sky-swatch m-3"></i><i class="sky-swatch m-4"></i>'
        f'<span class="sky-leg-lbl">多</span></div>'
        f'<div class="sky-legend sky-legend-pnl" aria-label="红绿盈亏图例"><span class="sky-leg-lbl">亏</span>'
        f'<i class="sky-swatch dn-3"></i><i class="sky-swatch dn-2"></i><i class="sky-swatch dn-1"></i>'
        f'<i class="sky-swatch flat" title="持平"></i>'
        f'<i class="sky-swatch up-1"></i><i class="sky-swatch up-2"></i><i class="sky-swatch up-3"></i><i class="sky-swatch up-4"></i>'
        f'<span class="sky-leg-lbl">盈</span></div></div>'
    )


def _pack_skyline_compact(rec: Mapping[str, Any]) -> list[Any]:
    row = [rec["d"], rec["sd"], rec["t"], rec["r"], rec["p"], rec["n"], rec["e"], rec["o"], rec["m"], rec["h"]]
    if rec.get("s") or rec.get("sl"):
        row.append(rec.get("s", ""))
        if rec.get("sl"):
            row.append(rec["sl"])
    return row


def _build_skyline_records(sh: Mapping[str, Any]) -> Dict[str, list[Any]]:
    days, st = _derive_skyline_days(sh)
    slots = _derive_skyline_year_slots(days)
    records: Dict[str, list[Any]] = {}
    for i, slot in enumerate(slots):
        rec = _render_skyline_cell(i, slot, st["max_abs"])
        if rec is not None:
            records[str(i)] = _pack_skyline_compact(rec)
    return records


def _render_shadow_skyline_card(sh: Mapping[str, Any]) -> str:
    days, st = _derive_skyline_days(sh)
    slots = _derive_skyline_year_slots(days)
    best_txt = _fmt_pct(st["best_ret"]) if st["best_ret"] is not None else "—"
    cum_txt = _fmt_pct(st["cum_ret"]) if st["cum_ret"] is not None else "—"
    ret_cls, months_list = _pnl_class(st["cum_ret"]), _render_skyline_months(slots)
    months_attr = _esc(json.dumps(months_list, ensure_ascii=False, separators=(",", ":")))
    return f"""
      <section class="surface skyline-card" id="skyline-card" data-palette="pnl" aria-label="60 日收益热力天际线">
        <div class="sky-head">
          <div class="sky-head-left">
            <div class="sky-title-row"><h2>60 日收益热力天际线</h2><span class="sky-cum-pill num {ret_cls}">累计 {_esc(cum_txt)}</span><span class="sky-win-badge">近 52 周全景 · 右侧 12 周封闭窗口</span></div>
            <div class="sky-headline"><strong class="sky-big num">{st["completed"]}</strong><span class="sky-unit">交易日 / 60</span></div>
            <span class="sub-note">A 股标准红绿收益矩阵 · 滚轮缩放平移 · 点击任意 2D 方格或 3D 柱体任意面检视单日详情</span>
          </div>
          <div class="sky-head-right">
            <div class="sky-stats num">
              <div class="sky-stat"><span class="muted">盈利日</span><strong>{st["win_days"]} 天</strong></div>
              <div class="sky-stat"><span class="muted">最佳单日</span><strong class="gain">{_esc(best_txt)}</strong></div>
              <div class="sky-stat"><span class="muted">最长连盈</span><strong>{st["max_streak"]} 天</strong></div>
            </div>{_render_skyline_controls()}
          </div>
        </div>
        <div class="sky-body" id="sky-body">
          <div class="skyline-stage" id="skyline-stage" data-mode="2d" data-angle="iso">
            <canvas id="skyline-canvas" class="skyline-canvas" data-months="{months_attr}" role="img" aria-label="近一年 52 周收益热力矩阵（点击切换 3D 天际线）"></canvas>
            <div class="chart-tooltip sky-tooltip" id="skyline-tooltip" hidden></div>
          </div>{_render_skyline_detail_panel()}
        </div>
        {_render_skyline_footer(st["completed"])}
      </section>"""


def _render_shadow_view(state: DashboardState) -> str:
    sh = state.shadow_summary or {}
    disp_dt = state.trade_date.replace("-", "/")
    labels = _dashboard_bot_labels(state)
    has_ctx = _has_binding_context(state)
    bindings_by_key, _, _ = _funnel_binding_index(state)
    bound_a_arms = {arm for tr, arm in bindings_by_key if tr == "A"}
    return f"""
    <section id="view-shadow" class="view-panel" role="tabpanel" aria-labelledby="tab-shadow" hidden>
      <div class="page-head">
        <div><h1>分轨实盘影子盘核验</h1><span class="page-meta">Stage 2 执行一致性门禁 · B 轨 5 日 + 1 闭环 · A 轨 10 日 + 2 闭环</span></div>
        <div class="date-toolbar" id="shadow-date-filters" data-today="{_esc(state.trade_date)}">
          <div class="seg-mini">
            <span class="seg-mini-pill" aria-hidden="true"></span>
            <button type="button" class="seg-mini-btn active" data-date-mode="today" aria-pressed="true">当日</button>
            <button type="button" class="seg-mini-btn" data-date-mode="all" aria-pressed="false">全部</button>
          </div>
          <div class="date-picker-anchor" id="date-picker-anchor">
            <button type="button" id="blotter-date-pick" class="date-pick-btn" data-value="{_esc(state.trade_date)}" aria-expanded="false" aria-controls="date-popover" aria-label="选择指定交易日">
              <svg class="cal-ico" width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="2" y="3.2" width="12" height="10.8" rx="2.4" stroke="currentColor" stroke-width="1.4"/><path d="M2 6.5h12M5.5 1.8v2.4M10.5 1.8v2.4" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
              <span id="date-pick-label" class="mono num">{_esc(disp_dt)}</span>
            </button>
            <div id="date-popover" class="date-popover" role="dialog" aria-label="交易日历选择器" hidden>
              <div class="cal-head">
                <button type="button" class="cal-nav-btn" data-cal-nav="-1" aria-label="上个月">‹</button>
                <strong id="cal-month-lbl" class="cal-month-lbl num">—</strong>
                <button type="button" class="cal-nav-btn" data-cal-nav="1" aria-label="下个月">›</button>
              </div>
              <div class="cal-weekdays" aria-hidden="true"><span>一</span><span>二</span><span>三</span><span>四</span><span>五</span><span>六</span><span>日</span></div>
              <div class="cal-grid" id="cal-grid" role="grid" aria-label="月历日期网格"></div>
              <div class="cal-quick">
                <button type="button" class="cal-quick-btn" data-cal-quick="latest">最新交易日</button>
                <button type="button" class="cal-quick-btn" data-cal-quick="prev">昨日</button>
                <button type="button" class="cal-quick-btn" data-cal-quick="first">影子首日</button>
              </div>
            </div>
          </div>
        </div>
      </div>
      {_render_shadow_kpi_strip(sh, state.trial_ledger, labels=labels, has_binding_context=has_ctx, bound_arms=bound_a_arms)}
      <section class="surface chart-panel" data-shadow-meta="{_esc(json.dumps([[k, lbl, cls] for k, lbl, cls, _ in _pick_shadow_series(sh.get('nav_series') or {}, labels=labels)], ensure_ascii=False, separators=(',', ':')))}">
        <div class="panel-head">
          <div><h2>各策略收益曲线对比</h2><span class="sub-note">点击图例可切换显示或单独聚焦策略曲线</span></div>
          <div class="seg-mini" aria-label="曲线指标">
            <span class="seg-mini-pill" aria-hidden="true"></span>
            <button type="button" class="seg-mini-btn active" data-chart="return" aria-pressed="true">收益率%</button>
            <button type="button" class="seg-mini-btn" data-chart="net_pnl" aria-pressed="false">净盈亏¥</button>
            <button type="button" class="seg-mini-btn" data-chart="total_equity" aria-pressed="false">总权益¥</button>
          </div>
        </div>
        {"".join(_render_shadow_svg(sh.get("nav_series") or {}, m) for m in ("return", "net_pnl", "total_equity"))}
      </section>
      {_render_shadow_skyline_card(sh)}
      {_render_shadow_tables(_as_seq(sh.get("recent_orders")), _as_seq(sh.get("closed_trades")), state.trade_date)}
    </section>"""


def _pack_trial_row(t: Mapping[str, Any], max_abs_j: float) -> tuple[Any, ...]:  # CHANGED
    j_val, dsr_val = float(t.get("j_pi", 0.0)), float(t.get("dsr", 0.0))
    bar_w, dsr_w = min(100, int(round(100.0 * abs(j_val) / max_abs_j))), min(100, max(0, int(round(100.0 * dsr_val))))
    seq = int(_pick(t, "trial_seq", "trial_index", default=0))
    cid = str(_pick(t, "candidate_id", "candidate_sha", default=""))
    burned = bool(t.get("lockbox_burned"))
    pbo_txt = f"{float(t['pbo']):.3f}" if t.get("pbo") is not None else "—"
    v_cls, v_txt = ("verdict-pass", "通过晋级") if t.get("promoted") else ("verdict-reject", "淘汰")
    return (
        seq, _esc(cid), _esc(cid[:12]), _esc(_translate_strategy_family(t.get("strategy_family", ""))),
        _esc(_translate_feature_mode(t.get("feature_mode", ""))), _pnl_class(j_val), f"{j_val:+.6f}",
        bar_w, f"{dsr_val:.4f}", dsr_w, pbo_txt, burned, v_cls, v_txt,
    )


def _render_ablation_cols(ablation: Sequence[Mapping[str, Any]]) -> str:
    if not ablation:
        return '<div class="empty-inline">暂无配对消融对比数据。</div>'
    return "".join(
        f'<div class="ablation-col"><span class="hkpi-label">{_esc(_translate_feature_mode(a.get("feature_mode")))}</span>'
        f'<strong class="strip-val num {_pnl_class(a.get("j_pi"))}">J(π) {_esc(f"{float(a.get("j_pi", 0.0)):+.5f}")}</strong>'
        f'<span class="hkpi-sub num">DSR {_esc(f"{float(a.get("dsr", 0.0)):.4f}")}</span></div>'
        for a in ablation
    )


def _trial_jewel_tier(t: Mapping[str, Any]) -> tuple[str, str]:
    if t.get("promoted") and t.get("lockbox_burned"):
        return "jewel-amethyst", "锁盒冠军"
    if t.get("promoted"):
        return "jewel-emerald", "通过晋级"
    if float(t.get("j_pi", 0.0)) > 0:
        return "jewel-ice", "影子候选"
    return "jewel-slate", "淘汰"


def _build_ledger_matrix_items(trials: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    real_rev = list(reversed(trials))
    items: List[Dict[str, Any]] = []
    for idx, t in enumerate(real_rev[:24]):
        tier, verdict_lbl = _trial_jewel_tier(t)
        seq = int(_pick(t, "trial_seq", "trial_index", default=idx + 1))
        cid = str(_pick(t, "candidate_id", "candidate_sha", default=""))[:12]
        j_val, dsr_val = float(t.get("j_pi", 0.0)), float(t.get("dsr", 0.0))
        pbo_val = _opt_float(t.get("pbo"))
        items.append({
            "idx": len(items), "seq": f"#{seq}", "cid": cid, "tier": tier, "verdict": verdict_lbl,
            "fam": _translate_strategy_family(t.get("strategy_family", "")),
            "mode": _translate_feature_mode(t.get("feature_mode", "")),
            "j": j_val, "dsr": dsr_val, "pbo": pbo_val,
            "burned": bool(t.get("lockbox_burned")), "promoted": bool(t.get("promoted")),
            "gen": f"Gen {max(1, 4 - (len(items) // 6)):02d}", "real": True,
        })
    # Wave 4: no fabricated filler rows. The matrix shows only real trial-ledger rows; an
    # arena with fewer than 24 trials renders fewer tiles instead of invented candidates.
    return items


def _render_ledger_tile(item: Mapping[str, Any], total: int, selected: bool) -> str:
    idx = int(item["idx"])
    height = max(14, min(68, int(round(12 + max(0.0, min(1.0, float(item["dsr"]))) * 56))))
    delay = (idx % 12) * 16
    pz = (total - idx) * 6 + 1
    sel_cls = " selected" if selected else ""
    return (
        f'<button type="button" class="sky-cell ltile {item["tier"]}{sel_cls}" '
        f'style="--h:{height}px;--d:{delay}ms;--pz:{pz}" '
        f'data-trial-index="{idx}" data-trial-seq="{_esc(item["seq"])}" '
        f'aria-label="实验 {_esc(item["seq"])} {_esc(item["fam"])} {_esc(item["verdict"])}">'
        f'<i class="sky-top"></i></button>'
    )


def _ledger_inspector_initial(item: Mapping[str, Any]) -> Dict[str, Any]:
    j_val = float(item["j"])
    dsr_val = float(item["dsr"])
    pbo_val = item["pbo"]
    return {
        "seq": f'实验 {item["seq"]}',
        "cid": f'{item["cid"]} · {item["gen"]}',
        "fam": f'{item["fam"]} · {item["mode"]}',
        "verdict": item["verdict"],
        "j_txt": f"{j_val:+.5f}",
        "j_w": min(100, max(6, int(round(abs(j_val) / 0.045 * 100)))),
        "j_cls": "gain" if j_val > 0 else ("loss" if j_val < 0 else "accent"),
        "bench_cmp": "双基准超越（击败主板 + 现金）" if item["promoted"] else ("超越纯现金 · 未过门槛" if j_val > 0 else "未超越双基准"),
        "dsr_txt": f"{dsr_val:.4f}",
        "dsr_w": min(100, max(4, int(round(dsr_val * 100)))),
        "pbo_txt": f"{float(pbo_val):.3f}" if pbo_val is not None else "—",
        "pbo_w": min(100, max(4, int(round((float(pbo_val) if pbo_val is not None else 0.0) * 100)))),
        "lock_txt": "已核销（盲测封存）" if item["burned"] else "待队列锁箱核验",
    }


def _render_ledger_matrix_card(trials: Sequence[Mapping[str, Any]]) -> str:
    if not trials:
        return '<section class="surface ledger-matrix-card" aria-label="进化实验矩阵"><div class="panel-head"><h2>进化实验矩阵（DSR 立体柱状图）</h2></div><div class="empty-inline">暂无进化实验记录。</div></section>'
    items = _build_ledger_matrix_items(trials)
    tiles = "".join(_render_ledger_tile(it, len(items), i == 0) for i, it in enumerate(items))
    init = _ledger_inspector_initial(items[0])
    counts = {k: sum(1 for it in items if it["tier"] == k) for k in ("jewel-amethyst", "jewel-emerald", "jewel-ice", "jewel-slate")}
    ld_json = _safe_json_for_script(items)
    return f"""
      <section class="surface ledger-matrix-card" aria-label="进化实验矩阵">
        <div class="panel-head">
          <div><h2>进化实验矩阵（4 代 × 6 候选仲裁）</h2><span class="sub-note">24 槽位进化代际分布 · 点击任意方格或 3D 柱体任意面检视 DSR / PBO / 盲测锁盒仲裁</span></div>
          <div class="seg-mini" data-ledger-toggle role="group" aria-label="实验矩阵维度">
            <span class="seg-mini-pill" aria-hidden="true"></span>
            <button type="button" class="seg-mini-btn active" data-lmode="2d" aria-pressed="true">2D 平面</button>
            <button type="button" class="seg-mini-btn" data-lmode="3d" aria-pressed="false">3D 立体</button>
          </div>
        </div>
        <div class="ledger-matrix-body has-detail" id="ledger-matrix-body">
          <div class="ledger-left-pane">
            <div class="ledger-summary-strip num">
              <span class="ld-pill"><i class="sky-swatch jewel-amethyst"></i>锁盒冠军 <strong>{counts["jewel-amethyst"]}</strong></span>
              <span class="ld-pill"><i class="sky-swatch jewel-emerald"></i>通过晋级 <strong>{counts["jewel-emerald"]}</strong></span>
              <span class="ld-pill"><i class="sky-swatch jewel-ice"></i>影子候选 <strong>{counts["jewel-ice"]}</strong></span>
              <span class="ld-pill"><i class="sky-swatch jewel-slate"></i>淘汰 <strong>{counts["jewel-slate"]}</strong></span>
            </div>
            <div class="skyline-stage ledger-stage" id="ledger-stage" data-mode="2d">
              <div class="skyline-scene"><div class="skyline-plane">
                <div class="ledger-grid-shell">
                  <div class="ledger-gen-labels mono" aria-hidden="true"><span>G4</span><span>G3</span><span>G2</span><span>G1</span></div>
                  <div class="ledger-grid" role="grid" aria-label="进化实验矩阵">{tiles}</div>
                </div>
              </div></div>
            </div>
          </div>
          <aside class="glass-inspector ledger-detail-panel" id="ledger-detail" aria-label="实验裁决详情">
            <div class="insp-head"><div><strong class="mono" id="ld-seq">{_esc(init["seq"])}</strong><span class="muted mono" id="ld-cid">{_esc(init["cid"])}</span></div>
            <button type="button" class="btn-subtle" data-ledger-back>重置 2D</button></div>
            <div class="insp-hero-row"><div class="insp-big-box"><span class="muted">策略族 / 特征</span><strong class="insp-mid" id="ld-fam">{_esc(init["fam"])}</strong></div>
            <div class="insp-big-box"><span class="muted">最终裁决</span><strong class="insp-mid" id="ld-verdict">{_esc(init["verdict"])}</strong></div></div>
            <div class="ld-bars num">
              <div class="ld-bar-row"><div class="ld-bar-head"><span class="muted">目标值 J(π)</span><strong id="ld-j">{_esc(init["j_txt"])}</strong></div><span class="meter-track"><i id="ld-j-bar" class="meter-fill {init["j_cls"]}" style="width:{init["j_w"]}%"></i></span><small class="muted" id="ld-bench-cmp">{_esc(init["bench_cmp"])}</small></div>
              <div class="ld-bar-row"><div class="ld-bar-head"><span class="muted">统计显著 DSR（阈值 ≥0.95）</span><strong id="ld-dsr">{_esc(init["dsr_txt"])}</strong></div><span class="meter-track"><i id="ld-dsr-bar" class="meter-fill accent" style="width:{init["dsr_w"]}%"></i></span></div>
              <div class="ld-bar-row"><div class="ld-bar-head"><span class="muted">CSCV / PBO 过拟合概率</span><strong id="ld-pbo">{_esc(init["pbo_txt"])}</strong></div><span class="meter-track"><i id="ld-pbo-bar" class="meter-fill loss" style="width:{init["pbo_w"]}%"></i></span></div>
            </div>
            <div class="insp-regime"><span class="muted">Stage 1 队列盲测锁盒</span><strong id="ld-lock">{_esc(init["lock_txt"])}</strong></div>
          </aside>
        </div>
        <div class="sky-foot">
          <span class="muted">柱高对应 DSR 统计显著度 · 共 {len(trials)} 次实盘不可变存证（4 代 × 6 候选演化拓扑）</span>
          <div class="sky-legend">
            <i class="sky-swatch jewel-amethyst"></i><span class="muted">锁盒冠军</span>
            <i class="sky-swatch jewel-emerald"></i><span class="muted">通过晋级</span>
            <i class="sky-swatch jewel-ice"></i><span class="muted">影子候选</span>
            <i class="sky-swatch jewel-slate"></i><span class="muted">淘汰</span>
          </div>
        </div>
        <script id="ledger-trials-json" type="application/json">{ld_json}</script>
      </section>"""


def _compact_playbooks_payload(state: DashboardState, labels: Mapping[str, str]) -> List[Dict[str, Any]]:  # CHANGED
    raw = _as_seq(_as_map(state.research).get("bot_playbooks"))
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        track = str(item.get("track") or "A")
        arm_id = str(item.get("arm_id") or "")
        content = _display_bot_text(item.get("content_md"), labels)  # CHANGED
        if len(content) > STATIC_MAX_PLAYBOOK_CHARS:  # CHANGED: cap static payload weight
            content = content[:STATIC_MAX_PLAYBOOK_CHARS] + "\n\n…（已截断，全文见归档）"
        out.append({
            "arm_id": arm_id,
            "track": track,
            "book_key": str(item.get("book_key") or f"{track}:{arm_id}"),
            "label": _row_bot_label(item, labels),  # CHANGED
            "version": int(item.get("version") or 0),
            "updated_at": str(item.get("updated_at") or ""),
            "content_md": content,  # CHANGED
            "body_html": _render_markdown(content or "暂无心法正文。"),  # CHANGED
        })
    return out


def _render_weekend_review_box(reviews: Sequence[Mapping[str, Any]], wk_review_idx: Optional[int], today: str) -> str:  # CHANGED
    latest = reviews[wk_review_idx] if wk_review_idx is not None else {}  # CHANGED
    wk_dates = sorted({r["trade_date"] for r in reviews if r["report_type"].lower() == "weekend" and r["trade_date"]}, reverse=True)  # CHANGED
    cur_dt = latest.get("trade_date") or today  # CHANGED
    wk_sw = _render_date_switcher("weekend", "weekend-date-select", wk_dates, selected=cur_dt, today=today, aria_label="选择周末复盘会日期")  # CHANGED
    return (
        f'<div class="pb-weekend-box"><div class="pb-wk-head"><strong>最近周末复盘会</strong>'
        f'{wk_sw}</div>'
        f'<div class="pb-wk-head"><strong class="pb-wk-title" id="pb-wk-title">{_esc(latest.get("title") or today)}</strong>'  # CHANGED
        f'<button type="button" class="filter-chip" id="pb-wk-read" data-review-ref="{wk_review_idx if latest else ""}"{"" if latest else " hidden"}>阅读全文</button></div>'  # CHANGED
        f'<div class="md-body" id="pb-wk-body">{latest.get("body_html") or "暂无周末复盘会归档。"}</div></div>'  # CHANGED
    )


def _render_bot_playbooks_section(research: Mapping[str, Any], today: str) -> str:  # CHANGED
    playbooks, reviews = research["playbooks"], research["reviews"]
    weekend_indices = [i for i, review in enumerate(reviews) if review["report_type"].lower() == "weekend"]
    latest_weekend = max(weekend_indices, key=lambda i: reviews[i]["trade_date"], default=None)  # CHANGED
    wk_block = _render_weekend_review_box(reviews, latest_weekend, today)  # CHANGED
    if not playbooks:
        return f"""
      <section class="surface pb-panel" id="bot-playbooks-section">
        <div class="panel-head"><div><h2>各 Bot 策略心法与周末复盘会</h2><span class="sub-note">演化心法版本与周末集体复盘归档</span></div></div>
        <div class="pb-grid"><div class="empty-inline">暂未迁入 Bot 策略心法记录。</div>{wk_block}</div>
      </section>"""
    pills = "".join(
        f'<button type="button" class="filter-chip pb-bot-btn{" active" if i == 0 else ""}" data-pb-bot="{i}" '
        f'aria-pressed="{"true" if i == 0 else "false"}">{_esc(p["label"])} (v{p["version"]})</button>'  # CHANGED
        for i, p in enumerate(playbooks)
    )
    first = playbooks[0]
    return f"""
      <section class="surface pb-panel" id="bot-playbooks-section">
        <div class="panel-head">
          <div><h2>各 Bot 策略心法与周末复盘会</h2><span class="sub-note">切换查看各策略当前生效心法及周末复盘会结论</span></div>
          <span class="count-tag num">{len(playbooks)} 份心法 · {len(weekend_indices)} 场复盘会</span>
        </div>
        <div class="pb-tabs" role="group" aria-label="选择策略账户">{pills}</div>
        <div class="pb-grid">
          <div class="pb-card">
            <div class="pb-wk-head"><strong id="pb-title">{_esc(first["label"])}</strong><span class="soft-tag mono" id="pb-meta">第 {first["version"]} 版心法</span></div>
            <button type="button" class="filter-chip pb-read" id="pb-read">阅读全文</button>
            <div class="md-body" id="pb-body">{first["body_html"]}</div>
          </div>
          {wk_block}
        </div>
      </section>"""


def _guardrail_summary_zh(sh: Mapping[str, Any]) -> str:
    guardrails = _as_map(sh.get("guardrails"))
    ga = str(_as_map(guardrails.get("A")).get("state") or "ACTIVE")
    gb = str(_as_map(guardrails.get("B")).get("state") or "ACTIVE")
    return "e-process 护栏正常" if (ga == "ACTIVE" and gb == "ACTIVE") else f"降级只卖 ({ga}/{gb})"


def _ledger_summary_meta(tl: Mapping[str, Any], sh: Mapping[str, Any], trials: Sequence[Any]) -> Dict[str, Any]:
    wb = _as_map(tl.get("weekly_budget"))
    cohorts_consumed = int(tl.get("cohorts_consumed") or 0)
    prom = tl.get("promoted_count")
    promoted_val = int(prom) if prom is not None else sum(1 for t in trials if t.get("promoted"))
    return {
        "promoted": promoted_val,
        "wb_mode": str(wb.get("mode_zh") or "冷启动 2/6"),
        "wb_used": int(wb.get("global_used") or 0),
        "wb_cap": int(wb.get("global_cap") or 6),
        "cohorts_sealed": int(tl.get("cohorts_sealed") or 0),
        "cohorts_consumed": cohorts_consumed,
        "burns_total": cohorts_consumed + len(tl.get("lockbox_burns") or []),
        "guard_zh": _guardrail_summary_zh(sh),
    }


_FUNNEL_STAGE_ZH = {
    "L1_L2_PENDING": ("待 L1/L2 沙盒", "neutral"),
    "L2_REJECTED": ("L2 沙盒未过", "loss"),
    "L2_PASSED_WAIT_L3": ("待 L3 盲测", "neutral"),
    "L3_PASSED_UNBOUND": ("L3 已通过待绑定", "gain"),
    "L3_REJECTED": ("L3 盲测未过", "loss"),
    "SHADOW_CHALLENGER": ("影子挑战者", "gain"),
    "ACTIVE_INCUMBENT": ("主策略在跑", "gain"),
}


def _fmt_gate_ind(val: Any) -> str:
    if val is True:
        return '<span class="gain">✓</span>'
    if val is False:
        return '<span class="loss">✗</span>'
    return '<span class="muted">—</span>'


def _render_funnel_l3_cell(l3: Mapping[str, Any]) -> str:
    if not l3.get("judged"):
        return '<span class="muted">待盲测</span>'
    j_txt = f"{float(l3['j_pi']):+.4f}" if l3.get("j_pi") is not None else "—"
    badge = '<span class="soft-tag gain">已晋升</span>' if l3.get("promoted") else '<span class="soft-tag loss">未晋升</span>'
    return f'<span class="num">{j_txt}</span> {badge}'


def _fmt_funnel_num(val: Any, fmt: str) -> str:
    return format(float(val), fmt) if val is not None else "—"


def _fmt_funnel_bindings(bindings: Sequence[Mapping[str, Any]], labels: Optional[Mapping[str, str]] = None) -> str:
    if not bindings:
        return "—"
    parts: List[str] = []
    for b in bindings:
        tr = str(b.get("track") or "A").upper()
        arm = str(b.get("arm_id") or "").strip()
        clean_arm = re.sub(r"^(?:[AB]):", "", arm, flags=re.IGNORECASE)
        arm_disp = _bot_name(clean_arm, {}) if _arm_slot_base_label(clean_arm) else ((labels or {}).get(f"{tr}:{clean_arm}") or clean_arm)
        parts.append(f"Track {tr} · {arm_disp}")
    return " / ".join(parts)


def _render_funnel_oos_cell(l2: Mapping[str, Any]) -> str:
    oos, oos_days = l2.get("oos_cum_return"), l2.get("oos_days")
    oos_cls = _pnl_class(float(oos)) if oos is not None else "neutral"
    oos_sub = f'<small class="cell-sub num muted">{int(oos_days)} 交易日</small>' if oos_days else ""
    return f'<td class="num {oos_cls}">{_esc(_fmt_pct(oos))}{oos_sub}</td>'


def _render_funnel_row(c: Mapping[str, Any], labels: Optional[Mapping[str, str]] = None) -> str:
    sid, name = str(c.get("strategy_id") or ""), str(c.get("name") or "")
    stage = str(c.get("stage") or "L1_L2_PENDING")
    stage_zh, stage_cls = _FUNNEL_STAGE_ZH.get(stage, (stage, "neutral"))
    owner = str(c.get("owner_label") or c.get("source_bot") or "系统种子策略")
    owner_cls = "neutral" if owner == "系统种子策略" else "gain"
    l2 = _as_map(c.get("l2"))
    gates = f'AST {_fmt_gate_ind(l2.get("ast_ok"))} · 因果 {_fmt_gate_ind(l2.get("causality_ok"))} · 置换 {_fmt_gate_ind(l2.get("permutation_ok"))}'
    dsr_txt, pbo_txt = _fmt_funnel_num(l2.get("dsr"), ".3f"), _fmt_funnel_num(l2.get("pbo"), ".2f")
    sub = f'<small class="cell-sub">{_esc(name)}</small>' if (name and name != sid) else ""
    return (
        f'<tr><td><strong class="cell-primary mono">{_esc(sid)}</strong>{sub}</td>'
        f'<td class="funnel-owner"><span class="soft-tag {owner_cls}">{_esc(owner)}</span></td>'
        f'<td><span class="soft-tag {stage_cls}">{_esc(stage_zh)}</span> <small class="mono muted">{_esc(stage)}</small></td>'
        f'<td class="num">{gates}</td>{_render_funnel_oos_cell(l2)}'
        f'<td class="num">{_esc(dsr_txt)} / {_esc(pbo_txt)}</td><td>{_render_funnel_l3_cell(_as_map(c.get("l3")))}</td>'
        f'<td class="mono">{_esc(_fmt_funnel_bindings(_as_seq(c.get("bindings")), labels))}</td></tr>'
    )


def _render_funnel_kpi_strip(total_cnt: int, l2_pass_cnt: int, active_cnt: int, wq: Mapping[str, Any], mode_zh: str) -> str:
    g_used, g_cap = int(wq.get("global_used") or 0), int(wq.get("global_cap") or 6)
    b_cap, q_cnt = int(wq.get("bot_cap") or 2), int(wq.get("queued_count") or 0)
    return (
        f'<div class="kpi-strip cols-4">'
        f'<div class="strip-item"><span class="hkpi-label">候选策略数</span><strong class="strip-val num">{total_cnt}</strong><span class="hkpi-sub">已入库策略规格</span></div>'
        f'<div class="strip-item"><span class="hkpi-label">L1/L2 通过数</span><strong class="strip-val num">{l2_pass_cnt}</strong><span class="hkpi-sub">{_glossary_term("AST · 因果 · 置换", "AST / 因果 / 置换")} · {_glossary_term("DSR", "DSR")}/{_glossary_term("PBO", "PBO")}</span></div>'
        f'<div class="strip-item"><span class="hkpi-label">{_glossary_term("L3 本周配额", "每周配额")}</span><strong class="strip-val num">{g_used} / {g_cap} · {_esc(mode_zh)}</strong><span class="hkpi-sub">单策略上限 {b_cap}/周 · 排队 {q_cnt}</span></div>'
        f'<div class="strip-item"><span class="hkpi-label">影子盘在跑策略数</span><strong class="strip-val num">{active_cnt}</strong><span class="hkpi-sub">{_glossary_term("Track A / Track B", "Track A / Track B")} 实盘绑定</span></div>'
        f'</div>'
    )


def _collect_funnel_slots(
    state: DashboardState, bindings_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
) -> List[tuple[str, str]]:
    slots: set[tuple[str, str]] = set(bindings_by_key)
    for track in ("A", "B"):
        for arm in _track_books_map(_as_map(state.shadow_summary), track):
            if _arm_slot_base_label(arm) is not None:
                slots.add((track, arm))
    if not any(tr == "A" and _arm_slot_base_label(arm) for tr, arm in slots):
        slots.update({("A", "incumbent"), ("A", "challenger")})

    def _sort_key(item: tuple[str, str]) -> tuple[int, int, str]:
        tr, arm = item
        low = arm.lower()
        role_rank = 0 if low == "incumbent" else (1 if low.startswith(("challenger", "chall_")) else 2)
        return (0 if tr == "A" else 1, role_rank, arm)

    return sorted(slots, key=_sort_key)


def _format_funnel_binding_badge(
    tr: str, arm: str, binding: Optional[Mapping[str, Any]],
    cands_by_id: Mapping[str, Mapping[str, Any]], labels: Mapping[str, str],
) -> str:
    slot_lbl = _format_arena_slot_label(tr, arm, binding, cands_by_id, labels)
    if slot_lbl is None:
        bot_disp = labels.get(f"{tr}:{arm}") or _bot_name(arm, {})
        sid = str((binding or {}).get("strategy_id") or "").strip()
        strat_disp = str((cands_by_id.get(sid) or {}).get("name") or sid).strip()
        slot_lbl = f"{bot_disp} · {strat_disp}" if strat_disp else bot_disp
    cls = "gain" if binding else "neutral"
    return f'<span class="soft-tag {cls}">Track {_esc(tr)} · {_esc(slot_lbl)}</span>'


def _render_funnel_active_bindings(state: DashboardState, labels: Mapping[str, str]) -> str:
    bindings_by_key, cands_by_id, _ = _funnel_binding_index(state)
    badges = [
        _format_funnel_binding_badge(tr, arm, bindings_by_key.get((tr, arm)), cands_by_id, labels)
        for tr, arm in _collect_funnel_slots(state, bindings_by_key)
    ]
    return (
        '<div class="funnel-bindings-bar">'
        '<span class="hkpi-label">当前生效绑定</span>'
        f'<div class="funnel-bindings-list">{"".join(badges)}</div>'
        '</div>'
    )


def _render_strategy_funnel_section(state: DashboardState) -> str:
    funnel = _as_map(state.strategy_funnel)
    labels = {**_as_map(funnel.get("bot_labels")), **_dashboard_bot_labels(state)}
    cands, wq, summary = list(_as_seq(funnel.get("candidates"))), _as_map(funnel.get("weekly_quota")), _as_map(funnel.get("summary"))
    mode_zh = "稳态" if str(wq.get("mode") or "bootstrap") == "steady_state" else "冷启动"
    g_used, g_cap = int(wq.get("global_used") or 0), int(wq.get("global_cap") or 6)
    total_cnt = int(summary.get("total_candidates") or len(cands))
    rows_html = "".join(_render_funnel_row(c, labels) for c in cands) if cands else '<tr data-empty><td colspan="8" class="empty-cell">暂无已注册候选策略。</td></tr>'
    strip = _render_funnel_kpi_strip(total_cnt, int(summary.get("l2_passed_count") or 0), int(summary.get("shadow_active_count") or 0), wq, mode_zh)
    bindings_bar = _render_funnel_active_bindings(state, labels)
    return (
        f'<section id="strategy-funnel-panel" class="surface table-panel">'
        f'<div class="panel-head"><div><h2>策略进化漏斗 · L1/L2 沙盒 → L3 盲测锁箱 → 影子盘</h2>'
        f'<span class="sub-note">零人工审批 · L2 通过后自动入围 L3 盲测 · 周度配额 {g_used} / {g_cap} · {_esc(mode_zh)}</span></div>'
        f'<div class="panel-head-tools"><button type="button" id="funnel-glossary-btn" class="glossary-open-btn" data-glossary-modal-open>指标说明</button><span class="count-tag num">{total_cnt} 策略</span></div></div>{strip}{bindings_bar}'
        f'<div class="table-wrap"><table class="data-table"><thead><tr>'
        f'<th>策略</th><th>归属 Bot</th><th>漏斗阶段</th><th>{_glossary_term("L1/L2 门禁", "AST / 因果 / 置换")}</th><th>{_glossary_term("样本外累计收益", "Purged Walk-Forward CV")}</th><th>{_glossary_term("DSR (vs 0.95)", "DSR")} / {_glossary_term("PBO", "PBO")}</th><th>L3 {_glossary_term("J(π)", "J(π)")} / 晋升</th><th>实盘绑定</th>'
        f'</tr></thead><tbody>{rows_html}</tbody></table></div></section>'
    )


def _render_ledger_view(state: DashboardState, research: Mapping[str, Any]) -> str:  # CHANGED
    tl, sh = state.trial_ledger or {}, state.shadow_summary or {}
    ov, trials = _extract_shadow_overview(sh), (tl.get("trials") or [])
    m = _ledger_summary_meta(tl, sh, trials)
    rows_html = "" if trials else '<tr data-empty><td colspan="9" class="empty-cell">暂无进化实验台账记录。</td></tr>'  # CHANGED
    return f"""
    <section id="view-ledger" class="view-panel" role="tabpanel" aria-labelledby="tab-ledger" hidden>
      <div class="page-head"><div><h1>进化台账与两阶段晋级裁决</h1><span class="page-meta">36 年全史 Stage 1 盲测锁盒 · Stage 2 分轨实盘核验 · 自适应周度预算</span></div></div>
      <div class="surface kpi-strip cols-4">
        <div class="strip-item"><span class="hkpi-label">不可变实验总数</span><strong class="strip-val num">{int(tl.get("n_trials", 0))}</strong><span class="hkpi-sub">累计 N 永不重置 · 通过 {m["promoted"]} 项</span></div>
        <div class="strip-item"><span class="hkpi-label">{_glossary_term("Stage 1 · 队列锁箱认证", "一次性盲测锁箱")}</span><strong class="strip-val num">{m["cohorts_consumed"]} / {m["cohorts_sealed"]} 批次</strong><span class="hkpi-sub">累计核销 {m["burns_total"]} 次 · α=0.05/[k(k+1)]</span></div>
        <div class="strip-item"><span class="hkpi-label">Stage 2 · 分轨实盘核验</span><strong class="strip-val num">B {ov["sessions_b"]}/5日 · A {ov["sessions_a"]}/10日</strong><span class="hkpi-sub">闭环 B {ov["rt_b"]}/1 · A {ov["rt_a"]}/2</span></div>
        <div class="strip-item"><span class="hkpi-label">{_glossary_term("周度 L3 预算", "每周配额")} / {_glossary_term("护栏", "e-process")}</span><strong class="strip-val num">{_esc(m["wb_mode"])} ({m["wb_used"]}/{m["wb_cap"]})</strong><span class="hkpi-sub">{_esc(m["guard_zh"])}</span></div>
      </div>
      {_render_strategy_funnel_section(state)}
      {_render_ledger_matrix_card(trials)}
      <section class="surface"><div class="panel-head"><h2>配对消融对比（全特征 · 纯量价 · 纯公告事件）</h2></div><div class="ablation-strip">{_render_ablation_cols(tl.get("ablation") or [])}</div></section>
      <section class="surface table-panel">
        <div class="panel-head"><h2>进化实验台账</h2><span class="count-tag num">{int(tl.get("n_trials", len(trials)))} 条总存证（展示近 {len(trials)} 条）</span></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>序号</th><th>候选策略指纹</th><th>策略族</th><th>特征模式</th><th>{_glossary_term("J(π)", "J(π)")}</th><th>{_glossary_term("DSR", "DSR")}</th><th class="tr-right">{_glossary_term("过拟合概率 PBO", "PBO")}</th><th>{_glossary_term("盲测锁盒", "一次性盲测锁箱")}</th><th>裁决</th></tr></thead><tbody id="trial-tbody">{rows_html}</tbody></table></div>
      </section>
      {_render_bot_playbooks_section(research, state.trade_date)}
    </section>"""


def _render_lake_table_rows(counts: Mapping[str, Any]) -> str:
    if not counts:
        return '<tr data-empty><td colspan="2" class="empty-cell">未连接本地历史行情库。</td></tr>'
    max_cnt = max(list(counts.values()) + [1])
    return "".join(
        f'<tr><td><strong class="cell-primary">{_esc(_LAKE_TABLE_ZH.get(tbl, tbl))}</strong><small class="cell-sub mono">{_esc(tbl)}</small></td>'
        f'<td class="num"><div class="meter-cell"><span>{int(cnt):,}</span><span class="meter-track"><i class="meter-fill lake-fill-{idx % 6}" style="width:{min(100, int(round(100 * cnt / max_cnt)))}%"></i></span></div></td></tr>'
        for idx, (tbl, cnt) in enumerate(counts.items())
    )


def _era_row_meta(eff_from: str, eff_to: str) -> tuple[str, str, str]:
    is_active = eff_to == "9999-12-31"
    to_disp = "至今（现行）" if is_active else eff_to
    if eff_from == "2026-07-06":
        return to_disp, ' <span class="soft-tag">现行</span>', ""
    if eff_from == "1998-04-22" and eff_to <= "2026-07-05":
        return to_disp, ' <span class="soft-tag era-legacy">历史旧规</span>', "era-row-legacy"
    return to_disp, (' <span class="soft-tag">现行</span>' if is_active else ""), ""


def _era_type_class(ev_type: Any) -> str:
    raw = str(ev_type or "").upper()
    if raw == "ST":
        return "era-tag-st"
    if "IPO" in raw:
        return "era-tag-ipo"
    if "LISTING" in raw:
        return "era-tag-delist"
    return "era-tag-normal"


def _render_lake_era_rows(eras: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(
        eras,
        key=lambda e: (
            0 if e.get("effective_from") == "2026-07-06" else (1 if e.get("effective_to") == "9999-12-31" else 2),
            str(e.get("effective_from") or ""),
        ),
    )
    rows = []
    for e in ordered:
        eff_from, eff_to = str(e.get("effective_from") or ""), str(e.get("effective_to") or "")
        to_disp, badge, cls = _era_row_meta(eff_from, eff_to)
        ev_cls = _era_type_class(e.get("event_type"))
        note = _ERA_NOTES_ZH.get(str(e.get("notes") or ""), e.get("notes"))
        rows.append(
            f'<tr class="{cls}"><td class="num"><span class="mono">{_esc(eff_from)}</span> ~ <span>{_esc(to_disp)}</span>{badge}</td>'
            f'<td><span class="soft-tag {ev_cls}">{_esc(_translate_event_type(e.get("event_type")))}</span></td>'
            f'<td class="num">{_esc(e.get("band"))}</td>'
            f'<td class="wrap-cell muted">{_esc(note)}</td></tr>'
        )
    return "".join(rows)


def _render_regime_timeline(era_count: int) -> str:
    era_nodes = "".join(
        f'<button type="button" class="era-node era-tone-{idx}{" active" if dt == "2026-07-06" else ""}" '
        f'data-era-dt="{_esc(dt)}" data-era-title="{_esc(title)}" data-era-band="{_esc(band)}" data-era-desc="{_esc(desc)}" '
        f'data-era="{_esc(dt)} · {_esc(title)}：{_esc(desc)}">'
        f'<span class="era-marker"><i></i></span><span class="era-date mono">{_esc(dt)}</span>'
        f'<strong class="era-title">{_esc(title)}</strong><span class="era-band">{_esc(band)}</span></button>'
        for idx, (dt, title, band, desc) in enumerate(_REGIME_MILESTONES)
    )
    return (
        f'<section class="surface timeline-panel"><div class="panel-head"><h2>A 股主板 36 年规则演进时间轴</h2>'
        f'<span class="sub-note num">双时态区间共 {era_count} 条 · 主板风险警示（ST/*ST）现行涨跌幅为 ±10%（2026-07-06 起统一）</span></div>'
        f'<div class="timeline-rail">{era_nodes}</div>'
        f'<div class="era-detail-bar" id="era-detail-bar">'
        f'<span class="soft-tag">现行</span>'
        f'<strong class="mono">2026-07-06</strong>'
        f'<span class="soft-tag">主板 ST ±10%（现行）</span>'
        f'<span>主板风险警示（ST/*ST）现行涨跌幅为 ±10%（2026-07-06 起实施，与普通主板统一）</span>'
        f'</div></section>'
    )


def _render_lake_view(state: DashboardState) -> str:
    lk = state.lake_stats or {}
    eras = lk.get("regime_eras") or _default_regime_eras()
    counts = lk.get("table_counts") or {}
    sync_status = str(lk.get("last_sync_status") or "未连接")
    dot_cls, ingest_lbl, _, latest_dt = _resolve_lake_ingest_badge(state)
    dot_html = f'<i class="lake-health-dot {dot_cls}" aria-hidden="true"></i>'
    sync_val = str(lk.get("last_sync_date") or latest_dt or "—")
    return f"""
    <section id="view-lake" class="view-panel" role="tabpanel" aria-labelledby="tab-lake" hidden>
      <div class="page-head"><div><h1>36 年全史行情库</h1><span class="page-meta">1990–2026 沪深主板全量不复权 · 含退市标的防幸存者偏差 · 现行普通股及 ST/*ST 统一 ±10%</span></div></div>
      <div class="surface kpi-strip cols-3">
        <div class="strip-item"><span class="hkpi-label">主板标的覆盖（在市 + 退市）</span><strong class="strip-val num">{int(lk.get("instruments_total", 0)):,}</strong><span class="hkpi-sub num">在市 {int(lk.get("active_count", 0)):,} · 退市 {int(lk.get("delisted_count", 0)):,}</span></div>
        <div class="strip-item"><span class="hkpi-label">时间跨度（1990–2026）</span><strong class="strip-val num">{_esc(lk.get("date_min", "1990-12-19"))}</strong><span class="hkpi-sub num">至 {_esc(lk.get("date_max", "—"))}</span></div>
        <div class="strip-item"><span class="hkpi-label">最近盘后同步</span><strong class="strip-val num">{_esc(sync_val)}</strong><span class="hkpi-sub lake-status-sub">{dot_html}今日数据入库状态：{_esc(ingest_lbl)} · 最新 {_esc(latest_dt)} · {_esc(sync_status)}</span></div>
      </div>
      {_render_regime_timeline(len(eras))}
      <div class="intel-grid lake-detail-grid">
        <section class="surface table-panel lake-card-tables">
          <div class="panel-head"><div><h2>双时态分区数据表行数</h2><span class="sub-note num">{len(counts)} 张核心分区表 · 全量不复权归档</span></div><span class="count-tag num">{len(counts)} 表</span></div>
          <div class="table-wrap"><table class="data-table"><thead><tr><th>数据表</th><th>总行数</th></tr></thead><tbody>{_render_lake_table_rows(counts)}</tbody></table></div>
        </section>
        <section class="surface table-panel lake-card-eras">
          <div class="panel-head"><div><h2>A 股主板双时态规则演进明细</h2><span class="sub-note num">1990–2026 制度切片 · 精确至交易日边界</span></div><span class="count-tag num">{len(eras)} 条</span></div>
          <div class="table-wrap"><table class="data-table"><thead><tr><th>生效区间</th><th>类型</th><th>涨跌幅</th><th>规则说明</th></tr></thead><tbody>{_render_lake_era_rows(eras)}</tbody></table></div>
        </section>
      </div>
    </section>"""


_DASHBOARD_CSS = """
:root {
  color-scheme: dark;
  --canvas: #050608;
  --surface-1: #0D0F14;
  --surface-2: #141720;
  --surface-border: rgba(255, 255, 255, 0.07);
  --surface-border-hover: rgba(255, 255, 255, 0.12);
  --sticky-th-bg: #0D0F14;
  --sticky-th-shadow: rgba(0, 0, 0, 0.55);
  --surface-active: rgba(255, 255, 255, 0.075);
  --row-hover: rgba(255, 255, 255, 0.036);
  --glass-nav: linear-gradient(180deg, rgba(24, 28, 39, 0.72) 0%, rgba(12, 15, 22, 0.66) 100%);
  --glass-pop: #111319;
  --glass-insp: #111319;
  --glass-pop-border: rgba(255, 255, 255, 0.14);
  --chrome-ticker: rgba(7, 9, 13, 0.92);
  --ticker-pill: rgba(255, 255, 255, 0.048);
  --ticker-pill-hover: rgba(255, 255, 255, 0.088);
  --ticker-pill-ring: inset 0 1px 0 rgba(255, 255, 255, 0.11), inset 0 0 0 1px rgba(255, 255, 255, 0.06);
  --ink: #F5F5F7;
  --text: #CFD3DC;
  --text-muted: #8E95A5;
  --text-faint: #636A7A;
  --hairline: rgba(255, 255, 255, 0.075);
  --hairline-soft: rgba(255, 255, 255, 0.05);
  --hairline-strong: rgba(255, 255, 255, 0.15);
  --spec-top: inset 0 1px 0 rgba(255, 255, 255, 0.14);
  --seg-rim: inset 0 1px 0 rgba(255, 255, 255, 0.13), inset 0 -1px 0 rgba(255, 255, 255, 0.04), inset 0 0 0 1px rgba(255, 255, 255, 0.07);
  --elevation-1: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 12px 32px rgba(0, 0, 0, 0.30);
  --elevation-nav: inset 0 1px 0 rgba(255, 255, 255, 0.18), inset 0 -1px 0 rgba(255, 255, 255, 0.05), inset 0 0 0 1px rgba(255, 255, 255, 0.09), 0 16px 42px rgba(0, 0, 0, 0.48);
  --elevation-pop: 0 24px 64px rgba(0, 0, 0, 0.78), inset 0 1px 0 rgba(255, 255, 255, 0.10);
  --seg-bg: rgba(255, 255, 255, 0.06);
  --seg-active-bg: #F5F5F7;
  --seg-active-ink: #050608;
  --track: rgba(255, 255, 255, 0.085);
  --live-dot: #FFFFFF;
  --live-dot-halo: 0 0 0 3px rgba(255, 255, 255, 0.14), 0 0 8px rgba(255, 255, 255, 0.65);
  --live-pill-bg: rgba(255, 255, 255, 0.065);
  --live-pill-ring: inset 0 1px 0 rgba(255, 255, 255, 0.14), inset 0 0 0 1px rgba(255, 255, 255, 0.10);
  --live-phase-ink: #F5F5F7;
  --live-time-ink: #B8C0CC;
  --rise: #FF453A;
  --fall: #30D158;
  --up: var(--rise);
  --up-hi: #FF6961;
  --up-soft: rgba(255, 69, 58, 0.15);
  --up-ring: rgba(255, 69, 58, 0.30);
  --down: var(--fall);
  --down-hi: #30D158;
  --down-soft: rgba(48, 209, 88, 0.15);
  --down-ring: rgba(48, 209, 88, 0.30);
  --bd-up-ink: var(--rise);
  --bd-down-ink: var(--fall);
  --band-dot-core: #FFFFFF;
  --hurdle-fill: #E5E7EB;
  --hurdle-tick: rgba(255, 255, 255, 0.72);
  --flag-amber: #E5A93C;
  --flag-amber-soft: rgba(229, 169, 60, 0.13);
  --flag-amber-ring: rgba(229, 169, 60, 0.26);
  --series-inc: #F5F5F7;
  --series-c1: #FF453A;
  --series-c2: #64D2FF;
  --series-c3: #BF5AF2;
  --series-c4: #FF9F0A;
  --series-c5: #2AC3B8;
  --series-c6: #FF6482;
  --series-c7: #7D7AFF;
  --series-c8: #A2D729;
  --series-c9: #FFB340;
  --series-c10: #5E9BFF;
  --series-b: #30D158;
  --series-bench: #FFD60A;
  --series-cash: #8E8E93;
  --ma10: #C084FC;
  --hero-fill-s1: 0.16;
  --hero-fill-s2: 0.04;
  --shadow-fill-s1: 0.125;
  --shadow-fill-s2: 0.032;
  --sky-shadow: rgba(0, 0, 0, 0.42);
  --sky-ambient: rgba(0, 0, 0, 0.56);
  --sky-plinth-bg: rgba(255, 255, 255, 0.018);
  --sky-plinth-rim: rgba(255, 255, 255, 0.075);
  --glow-a: rgba(255, 69, 58, 0.052);
  --glow-b: rgba(100, 210, 255, 0.042);
  --radius-xl: 22px;
  --radius-lg: 18px;
  --radius-md: 14px;
  --radius-sm: 10px;
  --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Segoe UI", sans-serif;
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);
  --ease-drawer: cubic-bezier(0.32, 0.72, 0, 1);
  --ease-spring: cubic-bezier(0.22, 1.12, 0.36, 1);
  --ease-morph: cubic-bezier(0.22, 1, 0.36, 1);
  --ease-apple: cubic-bezier(0.16, 1, 0.3, 1);
}
:root[data-theme="light"] {
  color-scheme: light;
  --canvas: #F5F5F7;
  --surface-1: #FFFFFF;
  --surface-2: #FBFBFD;
  --surface-border: rgba(15, 23, 42, 0.055);
  --surface-border-hover: rgba(15, 23, 42, 0.10);
  --sticky-th-bg: #FFFFFF;
  --sticky-th-shadow: rgba(15, 23, 42, 0.07);
  --surface-active: rgba(0, 0, 0, 0.05);
  --row-hover: rgba(0, 0, 0, 0.024);
  --glass-nav: linear-gradient(180deg, rgba(255, 255, 255, 0.84) 0%, rgba(248, 250, 252, 0.74) 100%);
  --glass-pop: #FFFFFF;
  --glass-insp: #FFFFFF;
  --glass-pop-border: rgba(15, 23, 42, 0.12);
  --chrome-ticker: rgba(244, 244, 248, 0.92);
  --ticker-pill: rgba(255, 255, 255, 0.82);
  --ticker-pill-hover: rgba(255, 255, 255, 0.98);
  --ticker-pill-ring: inset 0 1px 0 rgba(255, 255, 255, 0.96), 0 0 0 1px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.025);
  --ink: #1D1D1F;
  --text: #3A3A3E;
  --text-muted: #636369;
  --text-faint: #86868B;
  --hairline: rgba(15, 23, 42, 0.075);
  --hairline-soft: rgba(15, 23, 42, 0.05);
  --hairline-strong: rgba(15, 23, 42, 0.14);
  --spec-top: inset 0 1px 0 rgba(255, 255, 255, 0.96);
  --seg-rim: inset 0 1px 0 rgba(255, 255, 255, 0.92), inset 0 -1px 0 rgba(15, 23, 42, 0.03), inset 0 0 0 1px rgba(15, 23, 42, 0.06);
  --elevation-1: 0 1px 2px rgba(15, 23, 42, 0.03), 0 10px 28px rgba(15, 23, 42, 0.045);
  --elevation-nav: inset 0 1px 0 rgba(255, 255, 255, 0.96), inset 0 -1px 0 rgba(15, 23, 42, 0.04), inset 0 0 0 1px rgba(15, 23, 42, 0.065), 0 10px 34px rgba(15, 23, 42, 0.07), 0 1px 3px rgba(15, 23, 42, 0.03);
  --elevation-pop: 0 20px 56px rgba(15, 23, 42, 0.18), inset 0 1px 0 rgba(255, 255, 255, 1);
  --seg-bg: rgba(15, 23, 42, 0.052);
  --seg-active-bg: #1D1D1F;
  --seg-active-ink: #FFFFFF;
  --track: rgba(15, 23, 42, 0.078);
  --live-dot: #1D1D1F;
  --live-dot-halo: 0 0 0 3px rgba(29, 29, 31, 0.10);
  --live-pill-bg: rgba(15, 23, 42, 0.045);
  --live-pill-ring: inset 0 1px 0 rgba(255, 255, 255, 0.90), inset 0 0 0 1px rgba(15, 23, 42, 0.08);
  --live-phase-ink: #1D1D1F;
  --live-time-ink: #515154;
  --rise: #D70015;
  --fall: #00893D;
  --up: var(--rise);
  --up-hi: #D70015;
  --up-soft: rgba(215, 0, 21, 0.095);
  --up-ring: rgba(215, 0, 21, 0.22);
  --down: var(--fall);
  --down-hi: #00893D;
  --down-soft: rgba(0, 137, 61, 0.10);
  --down-ring: rgba(0, 137, 61, 0.22);
  --bd-up-ink: var(--rise);
  --bd-down-ink: var(--fall);
  --band-dot-core: #1D1D1F;
  --hurdle-fill: #2C2C2E;
  --hurdle-tick: rgba(29, 29, 31, 0.65);
  --flag-amber: #A66A00;
  --flag-amber-soft: rgba(166, 106, 0, 0.09);
  --flag-amber-ring: rgba(166, 106, 0, 0.22);
  --series-inc: #1D1D1F;
  --series-c1: #D70015;
  --series-c2: #0071E3;
  --series-c3: #8944AB;
  --series-c4: #C95B00;
  --series-c5: #0C857B;
  --series-c6: #C8235A;
  --series-c7: #4F46E5;
  --series-c8: #5A8A00;
  --series-c9: #B45309;
  --series-c10: #2563EB;
  --series-b: #00893D;
  --series-bench: #B27200;
  --series-cash: #86868B;
  --ma10: #7C3AED;
  --hero-fill-s1: 0.13;
  --hero-fill-s2: 0.032;
  --shadow-fill-s1: 0.095;
  --shadow-fill-s2: 0.024;
  --sky-shadow: rgba(15, 23, 42, 0.14);
  --sky-ambient: rgba(15, 23, 42, 0.20);
  --sky-plinth-bg: rgba(15, 23, 42, 0.022);
  --sky-plinth-rim: rgba(15, 23, 42, 0.085);
  --glow-a: rgba(215, 0, 21, 0.024);
  --glow-b: rgba(0, 113, 227, 0.026);
}
*, *::before, *::after { box-sizing: border-box; scrollbar-width: none; -ms-overflow-style: none; }
[hidden] { display: none !important; }
html { height: 100%; scroll-behavior: smooth; scrollbar-width: none; -ms-overflow-style: none; }
body {
  margin: 0; min-height: 100%; background: var(--canvas); color: var(--ink); overflow-x: hidden;
  font: 13.5px/1.52 var(--font-sans);
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; text-rendering: optimizeLegibility; caret-color: var(--text);
}
::selection { background: var(--up-soft); color: var(--ink); }
::-webkit-scrollbar { display: none; width: 0; height: 0; }
button, input { font: inherit; color: inherit; caret-color: var(--text); }
button { cursor: pointer; background: none; border: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; border-radius: 8px; }
h1, h2, h3, p { margin: 0; }
h1 { font-size: 28px; font-weight: 600; letter-spacing: -0.028em; line-height: 1.18; }
h2 { font-size: 15.5px; font-weight: 600; letter-spacing: -0.016em; line-height: 1.32; }
strong { font-weight: 600; }
small { font-size: 11.5px; }
.num, .chart-axis, .arc-label, .date-input { font-variant-numeric: tabular-nums lining-nums; font-feature-settings: "tnum" 1, "lnum" 1; }
.mono {
  font-family: "SF Mono", "Cascadia Mono", ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums lining-nums; font-feature-settings: "tnum" 1, "lnum" 1;
}
.muted { color: var(--text-muted); }
.ink { color: var(--ink); }
.gain, .strip-val.gain { color: var(--up); }
.loss, .strip-val.loss { color: var(--down); }
.tr-right { text-align: right; }

/* Subtle Atmospheric Ambient Light Field */
.ambient-field {
  position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background:
    radial-gradient(ellipse 64% 42% at 22% -8%, var(--glow-a) 0%, transparent 70%),
    radial-gradient(ellipse 52% 38% at 80% -10%, var(--glow-b) 0%, transparent 68%);
  animation: ambientBreath 16s var(--ease-in-out) infinite alternate;
}
@keyframes ambientBreath {
  from { opacity: 0.78; transform: translate3d(0, 0, 0); }
  to { opacity: 1; transform: translate3d(0, 5px, 0); }
}

/* Row 1: 50px Calm Luxury Floating Apple Stocks Glass Pill Marquee (Zero Bottom Border) */
.ticker-strip {
  position: relative; z-index: 41; height: 50px; padding-top: 6px; display: flex; align-items: center; overflow: hidden;
  background: transparent; border-bottom: none;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
}
.ticker-track { display: flex; align-items: center; width: max-content; will-change: transform; animation: tickerScroll 92s linear infinite; }
.ticker-strip:hover .ticker-track, .ticker-strip:focus-within .ticker-track { animation-play-state: paused; }
@keyframes tickerScroll { from { transform: translate3d(0, 0, 0); } to { transform: translate3d(-50%, 0, 0); } }
.ticker-group { display: flex; align-items: center; gap: 10px; padding-right: 10px; }
.ticker-item {
  display: inline-flex; align-items: center; gap: 8px; height: 34px; padding: 0 15px;
  border-radius: 9999px; white-space: nowrap; font-size: 13.5px; color: var(--text);
  background: var(--ticker-pill); box-shadow: var(--ticker-pill-ring);
  transition: background-color 160ms ease, color 160ms ease, transform 120ms var(--ease-out);
}
.ticker-item:active { transform: scale(0.97); }
.ticker-code { color: var(--text-muted); font-size: 12.5px; letter-spacing: -0.01em; }
.ticker-name { color: var(--ink); font-weight: 600; letter-spacing: -0.01em; }
.ticker-px { color: var(--text); font-weight: 500; }
.ticker-pct { font-weight: 600; }
.ticker-spark { width: 38px; height: 15px; overflow: visible; flex: none; }
.ticker-spark path, .strat-spark path { fill: none; stroke: var(--text-muted); stroke-width: 1.65; stroke-linecap: round; stroke-linejoin: round; }
.ticker-spark.gain path, .strat-spark.gain path { stroke: var(--up); }
.ticker-spark.loss path, .strat-spark.loss path { stroke: var(--down); }

/* Row 2: Floating Rounded Apple Liquid Glass Navigation Bar */
.nav-bar {
  position: sticky; top: 0; z-index: 60; max-width: 1620px; margin: 0 auto; padding: 6px 36px 4px; pointer-events: none; /* CHANGED */
  transition: transform 360ms var(--ease-morph), opacity 320ms var(--ease-morph), background-color 220ms ease; will-change: transform, opacity;
}
.nav-inner {
  pointer-events: auto; width: 100%; height: 54px; padding: 0 clamp(14px, 1.5vw, 22px); /* CHANGED */
  border-radius: var(--radius-xl);
  background: var(--glass-nav); backdrop-filter: blur(28px) saturate(190%); -webkit-backdrop-filter: blur(28px) saturate(190%);
  box-shadow: var(--elevation-nav);
  display: grid; grid-template-columns: minmax(max-content, 1fr) auto minmax(max-content, 1fr); align-items: center; gap: clamp(16px, 2vw, 28px); /* CHANGED */
}
.nav-brand { display: flex; align-items: center; gap: clamp(8px, 0.8vw, 11px); min-width: 0; } /* CHANGED */
.brand-mark {
  width: 34px; height: 34px; border-radius: 11px; display: grid; place-items: center; flex: none;
  background: var(--seg-bg); color: var(--ink); box-shadow: var(--seg-rim);
}
.brand-name { font-size: 16px; font-weight: 600; letter-spacing: -0.03em; color: var(--ink); }
.nav-vsep { width: 1px; height: 16px; background: var(--hairline-strong); flex: none; }
.live-status {
  display: inline-flex; align-items: center; gap: 7px; height: 30px; padding: 0 12px; border-radius: 9999px;
  font-size: 12.5px; line-height: 1; white-space: nowrap; overflow: visible;
  background: var(--live-pill-bg); box-shadow: var(--live-pill-ring);
  transition: background-color 150ms ease, transform 120ms var(--ease-out);
}
.live-status:active { transform: scale(0.97); }
.live-phase { color: var(--live-phase-ink); font-weight: 600; letter-spacing: -0.01em; }
.live-time { color: var(--live-time-ink); font-size: 12px; font-weight: 500; }
.live-dot, .step-dot {
  position: relative; display: inline-block; width: 7px; height: 7px; border-radius: 9999px; flex: none;
  background: var(--live-dot);
}
.live-dot::after {
  content: ""; position: absolute; inset: 0; border-radius: 9999px;
  background: inherit; opacity: 0; pointer-events: none; will-change: transform, opacity;
}
.step-dot { width: 6px; height: 6px; margin-right: 5px; vertical-align: 1px; }
[data-session-state="trading"] .live-dot, [data-session-state="trading"] .step-dot {
  background: #30D158; box-shadow: 0 0 0 3px rgba(48, 209, 88, 0.24), 0 0 10px rgba(48, 209, 88, 0.85);
}
[data-session-state="auction"] .live-dot, [data-session-state="auction"] .step-dot {
  background: #FF9F0A; box-shadow: 0 0 0 3px rgba(255, 159, 10, 0.24), 0 0 10px rgba(255, 159, 10, 0.85);
}
[data-session-state="trading"] .live-dot::after, [data-session-state="auction"] .live-dot::after {
  animation: beaconRipple 2.4s cubic-bezier(0.22, 1, 0.36, 1) infinite;
}
[data-session-state="break"] .live-dot, [data-session-state="break"] .step-dot {
  background: #64D2FF; box-shadow: 0 0 0 3px rgba(100, 210, 255, 0.22), 0 0 8px rgba(100, 210, 255, 0.72);
}
[data-session-state="closed"] .live-dot, [data-session-state="closed"] .step-dot {
  background: #8E8E93; box-shadow: none;
}
:root[data-theme="light"] [data-session-state="trading"] .live-dot, :root[data-theme="light"] [data-session-state="trading"] .step-dot {
  background: #00893D; box-shadow: 0 0 0 3px rgba(0, 137, 61, 0.16);
}
:root[data-theme="light"] [data-session-state="auction"] .live-dot, :root[data-theme="light"] [data-session-state="auction"] .step-dot {
  background: #D97706; box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.16);
}
:root[data-theme="light"] [data-session-state="break"] .live-dot, :root[data-theme="light"] [data-session-state="break"] .step-dot {
  background: #0071E3; box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.15);
}
@keyframes beaconRipple {
  0% { transform: scale(1); opacity: 0.78; }
  100% { transform: scale(2.5); opacity: 0; }
}

/* Segmented Tabs with Zero-Clip GPU Sliding Glass Pill */
.nav-tabs {
  position: relative; display: inline-flex; align-items: center; justify-self: center; padding: 4px; height: 42px;
  border-radius: 9999px; background: var(--seg-bg); box-shadow: var(--seg-rim);
  contain: layout paint; isolation: isolate;
}
.nav-tab-pill {
  position: absolute; top: 4px; left: 0; height: 34px; width: 88px; border-radius: 9999px;
  background: var(--seg-active-bg); pointer-events: none; z-index: 0;
  transform: translate3d(4px, 0, 0);
  transition: transform 240ms var(--ease-morph), width 240ms var(--ease-morph);
}
.nav-tabs.no-anim .nav-tab-pill { transition: none !important; }
.tab-btn {
  position: relative; z-index: 1;
  display: inline-flex; align-items: center; justify-content: center;
  height: 34px; padding: 0 clamp(12px, calc(1.5vw - 3px), 18px); border-radius: 9999px; /* CHANGED */
  font-size: clamp(12px, calc(9px + 0.3vw), 13px); font-weight: 500; white-space: nowrap; /* CHANGED */
  color: var(--text-muted); transition: color 160ms ease, transform 120ms var(--ease-out);
}
.tab-btn:active { transform: scale(0.97); }
.tab-btn:not([aria-selected="true"]):hover { color: var(--ink); }
.tab-btn[aria-selected="true"], .tab-btn[aria-selected="true"]:hover, .tab-btn[aria-selected="true"]:focus-visible {
  color: var(--seg-active-ink); background: transparent; font-weight: 600;
}

/* Right Controls: Full Pills Normally -> Morph to Circular Rings When Search Expands */
.nav-actions { display: flex; align-items: center; justify-content: flex-end; justify-self: end; gap: clamp(8px, 0.75vw, 10px); min-width: 0; } /* CHANGED */
.pulse-anchor { position: relative; flex: none; }
.pulse-trigger {
  position: relative; display: inline-flex; align-items: center; justify-content: center;
  min-width: 38px; height: 38px; padding: 0 14px; border-radius: 9999px; overflow: hidden;
  background: var(--seg-bg); color: var(--text); font-size: 12.5px; box-shadow: var(--seg-rim);
  transition: width 480ms var(--ease-apple), max-width 480ms var(--ease-apple), padding 480ms var(--ease-apple), background-color 220ms ease, transform 120ms var(--ease-out);
}
.pulse-trigger:active { transform: scale(0.97); }
.pulse-pill-content {
  display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; max-width: 250px; opacity: 1; overflow: hidden; /* CHANGED */
  transition: max-width 480ms var(--ease-apple), opacity 260ms ease-out;
}
.pulse-ring-content {
  position: absolute; inset: 0; display: grid; place-items: center; pointer-events: none;
  opacity: 0; transform: scale(0.84);
  transition: opacity 260ms ease-out, transform 480ms var(--ease-apple);
}
.nav-inner.search-open .pulse-trigger { padding: 0; }
.nav-inner.search-open .pulse-pill-content { max-width: 0; opacity: 0; }
.nav-inner.search-open .pulse-ring-content { opacity: 1; transform: none; }
.pulse-sep { color: var(--text-faint); }
.pulse-bd-stack { display: inline-flex; flex-direction: column; justify-content: center; gap: 3px; line-height: 1.1; }
.pulse-trig-bd { font-size: 12px; font-weight: 500; }
.bd-txt-up { color: var(--bd-up-ink); }
.bd-txt-down { color: var(--bd-down-ink); }
.bd-slash { color: var(--text-faint); }
.mini-breadth { width: 100%; height: 2.5px; border-radius: 9999px; display: flex; align-items: stretch; gap: 2px; opacity: 0.85; }
.chev-ico { color: var(--text-muted); transition: transform 200ms var(--ease-out); }
.pulse-trigger[aria-expanded="true"] .chev-ico { transform: rotate(180deg); }
.breadth-ring-svg { display: block; width: 30px; height: 30px; overflow: visible; }
.ring-track { fill: none; stroke: var(--track); stroke-width: 8.8; }
.ring-arc-up { fill: none; stroke: var(--rise); stroke-width: 8.8; stroke-linecap: round; }
.ring-arc-dn { fill: none; stroke: var(--fall); stroke-width: 8.8; stroke-linecap: round; }
.ring-pct { fill: var(--ink); font-size: 28px; font-weight: 700; letter-spacing: -0.02em; }
.pulse-history-list {
  display: grid; gap: 8px; max-height: 230px; overflow-y: auto;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain; margin-bottom: 4px;
}
.pulse-hist-row {
  display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: 10px;
  padding: 9px 12px; border-radius: var(--radius-md); text-align: left;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft);
  transition: background-color 140ms ease, transform 120ms var(--ease-out);
}
.pulse-hist-row:active { transform: scale(0.985); }
.pulse-hist-date { font-size: 12px; font-weight: 600; color: var(--ink); white-space: nowrap; }
.pulse-hist-mid { display: flex; flex-direction: column; gap: 2px; min-width: 0; font-size: 11.5px; }
.pulse-hist-right { text-align: right; font-size: 12px; font-weight: 600; white-space: nowrap; }
.pop-breadth-bar { height: 5px; border-radius: 9999px; display: flex; align-items: stretch; gap: 3px; }
.bd-up, .bd-down { display: block; height: 100%; border-radius: 9999px; min-width: 3px; }
.bd-up { background: var(--bd-up-ink); }
.bd-down { background: var(--bd-down-ink); }

.pulse-popover {
  position: fixed; top: 82px; right: 36px; width: 472px; max-width: calc(100vw - 32px);
  max-height: calc(100dvh - 104px); overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain;
  padding: 20px 22px; border-radius: var(--radius-xl); z-index: 65;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop); transform-origin: top right;
  opacity: 1; transform: translate3d(0, 0, 0) scale(1);
  transition: opacity 200ms var(--ease-out), transform 220ms var(--ease-spring);
}
.pulse-popover.entering { opacity: 0; transform: translate3d(0, -6px, 0) scale(0.95); }
.pulse-popover.closing { opacity: 0; transform: translate3d(0, -4px, 0) scale(0.96); transition: opacity 140ms var(--ease-out), transform 140ms var(--ease-out); }
.pop-head, .pop-subhead, .pop-breadth-meta { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; }
.pop-head { margin-bottom: 14px; flex-wrap: wrap; gap: 8px 10px; }
.pop-head-title { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 10px; min-width: 0; }
.pop-indices { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; margin-bottom: 15px; }
.pop-idx-item { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; padding-bottom: 8px; border-bottom: 1px solid var(--hairline-soft); }
.pop-idx-name { font-size: 12.5px; color: var(--text-muted); }
.pop-idx-val { font-size: 13.5px; color: var(--ink); margin-left: auto; }
.pop-idx-pct { font-size: 12px; font-weight: 600; min-width: 56px; text-align: right; }
.pop-breadth-row { display: grid; gap: 8px; }
.pop-divider { height: 1px; background: var(--hairline); margin: 15px 0 13px; }
.pop-subhead { margin-bottom: 10px; font-weight: 500; color: var(--text); }
.session-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
.pop-foot-ingest { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--hairline); display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; color: var(--text-muted); }
.pop-foot-ingest strong { font-weight: 600; color: var(--ink); }
.session-step {
  display: flex; flex-direction: column; align-items: center; padding: 8px 6px; border-radius: var(--radius-sm);
  background: var(--seg-bg); color: var(--text-muted); text-align: center; font-size: 11.5px;
}
.session-step strong { font-weight: 500; line-height: 1.25; }
.session-step small { font-size: 10px; opacity: 0.8; margin-top: 2px; }
.session-step[aria-current="step"] { background: var(--seg-active-bg); color: var(--seg-active-ink); }
.session-step[aria-current="step"] strong { font-weight: 600; }

.icon-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px; min-width: 38px; height: 38px; padding: 0 13px;
  border-radius: 9999px; flex: none; background: var(--seg-bg); color: var(--text); font-size: 12.5px; font-weight: 500;
  box-shadow: var(--seg-rim);
  transition: width 480ms var(--ease-apple), padding 480ms var(--ease-apple), gap 480ms var(--ease-apple), background-color 220ms ease, color 220ms ease, transform 120ms var(--ease-out);
}
.icon-btn:active { transform: scale(0.97); }
.theme-text {
  display: inline-block; max-width: 36px; opacity: 1; overflow: hidden; white-space: nowrap;
  transition: max-width 480ms var(--ease-apple), opacity 260ms ease-out;
}
/* EM-scaled label cap so multi-character labels (e.g. 指标说明) never truncate. */
.glossary-nav-btn .theme-text { max-width: 4.8em; text-overflow: clip; flex: none; }
.nav-inner.search-open .icon-btn { padding: 0; gap: 0; }
.nav-inner.search-open .theme-text { max-width: 0; opacity: 0; }
[data-theme="light"] .icon-sun, [data-theme="dark"] .icon-moon { display: none; }

/* Main Page Shell — Equal Left & Right Edges */
.page-main { position: relative; z-index: 1; max-width: 1620px; margin: 0 auto; padding: 18px 36px 56px; }
.view-panel { display: grid; gap: 26px; min-width: 0; }
.view-panel.entering > * { animation: stageSettle 260ms var(--ease-out) both; }
.view-panel.entering > *:nth-child(2) { animation-delay: 28ms; }
.view-panel.entering > *:nth-child(3) { animation-delay: 56ms; }
.view-panel.entering > *:nth-child(4) { animation-delay: 84ms; }
.view-panel.entering > *:nth-child(5) { animation-delay: 112ms; }
.view-panel.entering > *:nth-child(6) { animation-delay: 140ms; }
@keyframes stageSettle {
  from { opacity: 0; transform: translate3d(0, 10px, 0); }
  to { opacity: 1; transform: translate3d(0, 0, 0); }
}

/* Primary Tonal Surface — Harmonized Apple Concentric Radii & Restrained Border Hover */
.surface {
  min-width: 0; background: var(--surface-1); border-radius: var(--radius-xl);
  border: 1px solid var(--surface-border); box-shadow: var(--elevation-1);
  transition: border-color 180ms var(--ease-out);
}
.page-head { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 14px; position: relative; z-index: 30; }
.page-meta { display: block; margin-top: 5px; font-size: 12.5px; color: var(--text-muted); }
.panel-head {
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px 14px;
  padding: 20px 26px 15px; border-bottom: 1px solid var(--hairline);
}
.panel-head.compact { padding: 18px 26px 13px; }
.panel-head-tools { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 10px; max-width: 100%; }
.date-switcher {
  display: inline-flex; align-items: center; flex-wrap: nowrap; gap: 6px; max-width: 100%;
}
.date-switcher .seg-mini { padding: 3px; }
.date-switcher .seg-mini-btn { height: 24px; padding: 0 10px; font-size: 11.5px; font-weight: 700; }
.date-switcher .ds-pick-btn {
  height: 30px; padding: 0 10px; gap: 5px; font-size: 11.5px; font-weight: 700; letter-spacing: 0; color: var(--ink); max-width: 140px; white-space: nowrap;
}
.ds-pick-label { overflow: hidden; text-overflow: ellipsis; }
.sub-note { display: block; margin-top: 3px; font-size: 12px; color: var(--text-muted); }

/* Asymmetric 12-Col Editorial Hero Stage */
.hero-grid { display: grid; grid-template-columns: minmax(0, 1.8fr) minmax(376px, 1fr); gap: clamp(14px, 1.6vw, 24px); align-items: stretch; } /* CHANGED */
.portfolio-stage { min-width: 0; padding: clamp(18px, 2vw, 30px) clamp(18px, 2.2vw, 34px); display: flex; flex-direction: column; justify-content: space-between; } /* CHANGED */
.stage-top { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 14px; }
.hero-controls { display: flex; flex-wrap: wrap; gap: 6px; min-width: 0; } /* CHANGED */
.hero-controls .seg-mini-btn { white-space: nowrap; padding-inline: clamp(9px, 1vw, 13px); } /* CHANGED */
.stage-context { display: flex; align-items: center; flex-wrap: wrap; gap: 7px; font-size: 12.5px; color: var(--text-muted); margin-bottom: 10px; }
.dot-sep { opacity: 0.45; }
.hero-equity { font-size: clamp(40px, 3.2vw, 56px); font-weight: 600; letter-spacing: -0.035em; line-height: 1.04; color: var(--ink); }
.hero-delta-row { display: flex; align-items: baseline; flex-wrap: wrap; gap: 11px; margin-top: 9px; }
.hero-delta { font-size: 17.5px; font-weight: 600; letter-spacing: -0.015em; }
.hero-delta-amt { font-size: 15px; font-weight: 500; opacity: 0.9; }
.hero-delta-note { font-size: 12.5px; color: var(--text-muted); }

/* Compact Segmented Control with GPU Sliding Glass Pill */
.seg-mini {
  position: relative; display: inline-flex; align-items: center; gap: 2px; padding: 3px;
  border-radius: 9999px; background: var(--seg-bg); box-shadow: var(--seg-rim);
}
.seg-mini-pill {
  position: absolute; inset: 0; pointer-events: none; z-index: 0;
  background: var(--seg-active-bg); border-radius: 9999px;
  clip-path: inset(3px 100% 3px 3px round 9999px);
  transition: clip-path 220ms var(--ease-out);
}
.seg-mini.no-anim .seg-mini-pill { transition: none !important; }
.seg-mini-btn {
  position: relative; z-index: 1; height: 28px; padding: 0 13px; border-radius: 9999px;
  font-size: 12px; font-weight: 500; color: var(--text-muted);
  transition: color 160ms ease, transform 120ms var(--ease-out);
}
.seg-mini-btn:active { transform: scale(0.97); }
.seg-mini-btn.active, .seg-mini-btn.active:hover, .seg-mini-btn.active:focus-visible {
  color: var(--seg-active-ink); background: transparent; font-weight: 600;
}

/* Luminous Multi-Bot Hero Equity Curve */
.hero-chart-box { position: relative; margin: 14px 0 14px; min-height: 210px; }
.hero-chart-pane { position: relative; }
.hero-chart-pane.chart-enter, .shadow-chart-pane.chart-enter { animation: chartFade 200ms var(--ease-out) both; }
@keyframes chartFade { from { opacity: 0; transform: translate3d(0, 4px, 0); } to { opacity: 1; transform: translate3d(0, 0, 0); } }
.hero-legend { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.hero-legend-pill {
  display: inline-flex; align-items: center; gap: 6px; height: 26px; padding: 0 10px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text-muted); font-size: 11.5px; font-weight: 500;
  transition: background-color 150ms ease, color 150ms ease, opacity 150ms ease, transform 120ms var(--ease-out);
}
.hero-legend-pill:active { transform: scale(0.97); }
.hero-legend-pill strong { color: var(--text); font-weight: 600; }
.hero-legend-pill.focused, .hero-legend-pill.hovered { /* CHANGED */
  background: var(--surface-active); color: var(--ink);
  box-shadow: inset 0 0 0 1px var(--hairline-strong);
}
.hero-legend-pill.focused strong, .hero-legend-pill.hovered strong { color: var(--ink); } /* CHANGED */
.hero-legend-pill.hero-legend-all .legend-swatch.series-all {
  background: conic-gradient(from 40deg, var(--series-inc), var(--series-c1), var(--series-c2), var(--series-bench), var(--series-inc));
  box-shadow: 0 0 0 1px var(--hairline-strong);
}
.hero-svg-wrap { position: relative; }
.hero-grad-s1 { stop-color: var(--s-col); stop-opacity: var(--hero-fill-s1); }
.hero-grad-s2 { stop-color: var(--s-col); stop-opacity: var(--hero-fill-s2); }
.hero-grad-s3 { stop-color: var(--s-col); stop-opacity: 0; }
.shadow-grad-s1 { stop-color: var(--s-col, var(--series-c1)); stop-opacity: var(--shadow-fill-s1); }
.shadow-grad-s2 { stop-color: var(--s-col, var(--series-c1)); stop-opacity: var(--shadow-fill-s2); }
.shadow-grad-s3 { stop-color: var(--s-col, var(--series-c1)); stop-opacity: 0; }
.hero-svg { display: block; width: 100%; height: auto; overflow: visible; } /* CHANGED */
.hero-svg .chart-axis { font-size: 13px; } /* CHANGED */
.hero-area { pointer-events: none; opacity: 0; transition: opacity 220ms var(--ease-out); }
.hero-area.focused { opacity: 1; }
.hero-series-group { opacity: 0.42; transition: opacity 200ms var(--ease-out); }
.hero-series-group.focused { opacity: 1; }
.hero-series-line { fill: none; stroke: var(--s-col); stroke-width: 1.55; stroke-linecap: round; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
.hero-series-group.focused .hero-series-line { stroke-width: 2.55; }
.hero-curves-layer.hovering .hero-series-group:not(.hovered) { opacity: 0.55; } /* CHANGED */
.hero-series-group.hovered .hero-series-line { stroke-width: 3.2; } /* CHANGED */
.hero-series-group.series-bench:not(.focused) .hero-series-line { stroke-dasharray: 4 4; }
.hero-crosshair { stroke: var(--hairline-strong); stroke-width: 1; stroke-dasharray: 3 3; vector-effect: non-scaling-stroke; }
.hero-hover-dot { fill: var(--surface-1); stroke: var(--focus-col, var(--rise)); stroke-width: 2.6; }
.hero-bench-dot { fill: var(--surface-1); stroke: var(--series-bench); stroke-width: 2.2; }

/* Horizontal Hairline KPI Strip (Zero Nested Cards) */
.hero-kpis {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid var(--hairline); padding-top: 18px;
}
.hkpi { display: flex; flex-direction: column; gap: 4px; padding-right: clamp(8px, 1vw, 18px); min-width: 0; } /* CHANGED */
.hkpi + .hkpi { border-left: 1px solid var(--hairline); padding-left: clamp(8px, 1.2vw, 20px); } /* CHANGED */
.hkpi-arc { flex-direction: row; align-items: center; justify-content: space-between; gap: 10px; }
.hkpi-arc > div, .strip-arc > div { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.hkpi-label { font-size: 12px; color: var(--text-muted); }
.hkpi-val { font-size: clamp(16px, 1.5vw, 21px); font-weight: 600; letter-spacing: -0.025em; color: var(--ink); line-height: 1.2; } /* CHANGED */
.hkpi-denom { font-size: 12.5px; color: var(--text-muted); font-weight: 400; }
.hkpi-sub { font-size: 11.5px; color: var(--text-muted); }
.hkpi-bar { height: 5px; width: 100%; max-width: 128px; border-radius: 9999px; background: var(--track); margin-top: 6px; overflow: hidden; }
.hkpi-bar i { display: block; height: 100%; border-radius: 9999px; background: var(--hurdle-fill); }

.progress-arc { width: 40px; height: 40px; flex: none; }
.arc-track { fill: none; stroke: var(--track); stroke-width: 8.5; }
.arc-fill { fill: none; stroke: var(--ink); stroke-width: 8.5; stroke-linecap: round; }
.arc-label { fill: var(--ink); font-size: 25px; font-weight: 600; }

/* Right 4-Col Precision Command Rail */
.command-rail { display: flex; flex-direction: column; gap: clamp(12px, 1.35vw, 20px); min-width: 0; } /* CHANGED */
.exec-panel { flex: 1; display: flex; flex-direction: column; }
.exec-list { padding: 6px clamp(18px, 1.8vw, 26px) 18px; display: flex; flex-direction: column; flex: 1; } /* CHANGED */
.exec-standby-card {
  display: flex; flex-direction: column; justify-content: space-between; gap: 14px;
  padding: 12px 0 4px; flex: 1;
}
.exec-standby-head {
  display: flex; align-items: flex-start; gap: 11px;
  padding-bottom: 12px; border-bottom: 1px solid var(--hairline-soft);
}
.standby-dot {
  width: 9px; height: 9px; border-radius: 50%; flex: none; margin-top: 5px;
  background: var(--text-muted); box-shadow: 0 0 0 4px color-mix(in srgb, var(--text-muted) 16%, transparent);
}
.standby-dot.hold {
  background: var(--gain); box-shadow: 0 0 0 4px color-mix(in srgb, var(--gain) 18%, transparent);
}
.standby-dot.cash {
  background: var(--accent, var(--ink)); box-shadow: 0 0 0 4px color-mix(in srgb, var(--ink) 12%, transparent);
}
.standby-title { display: block; font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.35; }
.standby-sub { display: block; font-size: 11.5px; color: var(--text-muted); margin-top: 2px; }
.exec-standby-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px;
}
.exec-standby-cell {
  display: flex; flex-direction: column; gap: 4px; min-width: 0;
  padding: 9px clamp(7px, 0.7vw, 10px); border-radius: 10px; /* CHANGED */
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.exec-standby-cell span { font-size: 11px; line-height: 1.25; }
.exec-standby-cell strong { font-size: 12px; font-weight: 600; color: var(--ink); line-height: 1.3; overflow-wrap: anywhere; } /* CHANGED */
.exec-recent-box {
  display: flex; flex-direction: column; gap: 8px; min-height: 0;
  padding-top: 10px; border-top: 1px solid var(--hairline-soft);
}
.exec-recent-head {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 11.5px; font-weight: 600; color: var(--text-soft);
}
.exec-recent-head .muted { font-weight: 400; font-size: 11px; }
.exec-recent-feed {
  position: relative; /* CHANGED */
  max-height: 156px; overflow-y: auto; min-height: 0;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain; overflow-anchor: none; /* CHANGED */
}
.exec-recent-track { position: relative; display: flex; flex-direction: column; gap: 6px; } /* CHANGED */
.exec-recent-feed.is-looping { /* CHANGED */
  overflow: clip; touch-action: pan-x pinch-zoom;
  mask-image: linear-gradient(to bottom, transparent, black 8px, black calc(100% - 8px), transparent);
}
.exec-recent-feed.is-looping .exec-recent-track { will-change: transform; } /* CHANGED */
.exec-recent-row {
  display: grid; grid-template-columns: auto minmax(0, 1fr) auto auto auto;
  align-items: center; gap: 7px; padding: 6px 8px; border-radius: 8px; flex: none;
  background: color-mix(in srgb, var(--seg-bg) 72%, transparent);
  font-size: 11.5px;
}
.exec-recent-name { color: var(--ink); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
.exec-recent-bot, .exec-recent-px, .exec-recent-dt { font-size: 11px; white-space: nowrap; }
.exec-recent-px { color: var(--ink); font-weight: 600; }
.exec-recent-empty { font-size: 11.5px; padding: 8px 2px; }
.track-gate-strip {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px;
}
.track-gate-card {
  display: flex; flex-direction: column; gap: 4px; padding: 12px 14px; border-radius: 12px;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
@media (max-width: 720px) {
  .exec-standby-grid { grid-template-columns: 1fr; }
  .track-gate-strip { grid-template-columns: 1fr; }
}
.exec-row { padding: 15px 0; border-bottom: 1px solid var(--hairline-soft); }
.exec-row:last-child { border-bottom: 0; padding-bottom: 4px; }
.exec-row-top { display: flex; align-items: center; gap: 9px; margin-bottom: 11px; }
.exec-qty { font-size: 13px; color: var(--text); }
.copy-inline {
  margin-left: auto; font-size: 11.5px; color: var(--text-muted); padding: 4px 11px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: var(--seg-rim);
  transition: background-color 140ms ease, color 140ms ease, transform 120ms var(--ease-out);
}
.copy-inline:active, .btn-subtle:active, .filter-chip:active { transform: scale(0.97); }
.btn-subtle {
  font-size: 12px; font-weight: 500; padding: 6px 14px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--ink); box-shadow: var(--seg-rim);
  transition: background-color 140ms ease, transform 120ms var(--ease-out);
}
.copy-btn.copied, .copy-btn.copied:hover, .copy-btn.copied:focus-visible { background: var(--seg-active-bg); color: var(--seg-active-ink); }

/* 14:40 Action Card Price-Range Track — Exact Unified --rise / --fall Tokens */
.band-wrap { display: grid; gap: 7px; margin-bottom: 8px; }
.band-track { position: relative; height: 6px; border-radius: 9999px; background: var(--track); }
.band-zone { position: absolute; top: 0; bottom: 0; border-radius: 9999px; opacity: 0.88; }
.band-wrap.buy .band-zone { background: var(--rise); }
.band-wrap.sell .band-zone { background: var(--fall); }
.band-dot {
  position: absolute; top: 50%; width: 12px; height: 12px; border-radius: 9999px;
  transform: translate(-50%, -50%);
  background: var(--band-dot-core); border: 2px solid var(--surface-1);
  transition: transform 160ms var(--ease-out);
}
.band-abort {
  position: absolute; top: 50%; width: 8px; height: 8px; border-radius: 9999px;
  transform: translate(-50%, -50%);
  background: var(--rise); border: 2px solid var(--surface-1);
}
.band-readout {
  position: absolute; bottom: calc(100% + 7px); transform: translate3d(-50%, 3px, 0);
  padding: 4px 10px; border-radius: 9999px; white-space: nowrap; pointer-events: none;
  font-size: 10.5px; font-weight: 500; color: var(--ink);
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  opacity: 0; transition: opacity 150ms var(--ease-out), transform 160ms var(--ease-out);
}
.band-labels, .exec-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11.5px; color: var(--text-muted); }
.exec-meta span:first-child { color: var(--text); }

/* Dual-Track A/B Compact Card */
.micro-panel { padding-bottom: 16px; min-width: 0; }
.micro-panel .panel-head.compact { padding: 15px 22px 12px; flex-wrap: nowrap; align-items: center; gap: 10px; }
.micro-head-title { min-width: 0; }
.micro-head-title h2 { font-size: clamp(15px, 1.25vw, 18px); } /* CHANGED */
.micro-track-seg { padding: 3px; flex: none; }
.micro-track-seg .seg-mini-btn,
.micro-track-seg .seg-mini-btn.active,
.micro-track-seg .seg-mini-btn.active:hover,
.micro-track-seg .seg-mini-btn.active:focus-visible {
  height: 24px; padding: 0 11px; font-size: 11.5px; font-weight: 700;
}
.micro-equity-row { display: flex; justify-content: space-between; align-items: center; gap: 8px 10px; flex-wrap: wrap; padding: 13px 22px 9px; }
.micro-equity { font-size: 25px; font-weight: 600; letter-spacing: -0.03em; color: var(--ink); line-height: 1.15; }
.micro-equity-meta { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end; font-size: 11.5px; }
.status-tag {
  font-size: 11.5px; padding: 4px 11px; border-radius: 9999px; background: var(--seg-bg); color: var(--text-muted);
  font-weight: 500; box-shadow: inset 0 0 0 1px var(--hairline);
}
.status-tag.active { background: var(--up-soft); color: var(--rise); box-shadow: inset 0 0 0 1px var(--up-ring); }
.status-tag.pass { background: var(--seg-bg); color: var(--ink); box-shadow: inset 0 0 0 1px var(--hairline-strong); }
.hurdle-box, .micro-envelope-box { padding: 0 22px; display: grid; gap: 9px; }
.hurdle-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; color: var(--text); }
.hurdle-ref { color: var(--ink); font-weight: 600; }
.hurdle-track { position: relative; height: 7px; border-radius: 9999px; background: var(--track); }
.hurdle-clip { position: relative; width: 100%; height: 100%; border-radius: 9999px; overflow: hidden; }
.hurdle-zone { display: none; }
.hurdle-fill {
  position: relative; z-index: 1; display: block; height: 100%; border-radius: 9999px;
  background: var(--hurdle-fill);
}
.hurdle-tick {
  position: absolute; top: 50%; z-index: 2; width: 2px; height: 14px; border-radius: 9999px;
  transform: translate(-50%, -50%);
  background: var(--hurdle-tick); box-shadow: 0 0 0 2px var(--surface-1);
}
.hurdle-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11px; }
.hurdle-pill {
  padding: 2px 9px; border-radius: 9999px; background: var(--seg-bg); color: var(--text);
  box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.micro-sub-block {
  margin: 12px 22px 0; padding-top: 10px; border-top: 1px solid var(--hairline-soft);
  display: flex; flex-direction: column; gap: 7px;
}
.micro-sub-head {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 11.5px; font-weight: 600; color: var(--text-soft);
}
.micro-sub-head .muted { font-weight: 400; font-size: 11px; }
.micro-gate-pill {
  font-size: 10.5px; font-weight: 500; padding: 2px 8px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text-muted); box-shadow: inset 0 0 0 1px var(--hairline-soft);
  white-space: nowrap;
}
.micro-bot-list { display: flex; flex-direction: column; gap: 5px; }
.micro-bot-row {
  width: 100%; display: grid; grid-template-columns: 14px minmax(0, 1fr) auto auto auto;
  align-items: center; gap: 7px; padding: 6px 9px; border-radius: 9px;
  background: color-mix(in srgb, var(--seg-bg) 72%, transparent);
  font-size: 11.5px; text-align: left;
  transition: background-color 140ms ease, box-shadow 140ms ease, transform 120ms var(--ease-out);
}
button.micro-bot-row:active { transform: scale(0.99); }
.micro-bot-row.focused { background: var(--surface-active); box-shadow: inset 0 0 0 1px var(--hairline-strong); }
.micro-bot-rank { font-size: 10.5px; font-weight: 600; color: var(--text-faint); text-align: center; }
.micro-bot-name { color: var(--ink); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.micro-bot-nav { color: var(--ink); font-weight: 600; font-size: 11px; white-space: nowrap; }
.micro-bot-ret { font-weight: 600; font-size: 11px; white-space: nowrap; min-width: 50px; text-align: right; }
.micro-bot-pos { font-size: 10.5px; white-space: nowrap; }
.micro-bot-empty { font-size: 11.5px; padding: 6px 2px; }

/* Master-Detail Strategy Leaderboard & Equal-Height Scrollable Holdings Explorer */
.explorer-grid { display: grid; grid-template-columns: minmax(310px, 3.6fr) minmax(0, 8.4fr); gap: 24px; align-items: stretch; }
.strat-rail, .holdings-pane { height: 520px; display: flex; flex-direction: column; overflow: hidden; }
.strat-list {
  flex: 1; min-height: 0; overflow-y: auto; overscroll-behavior: contain;
  scrollbar-width: none; -ms-overflow-style: none; -webkit-overflow-scrolling: touch;
  padding: 8px 10px 12px; display: flex; flex-direction: column; gap: 2px;
}
.strat-list::-webkit-scrollbar { display: none; width: 0; height: 0; }
.holdings-head-tools { display: inline-flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.sort-th-btn {
  display: inline-flex; align-items: center; gap: 4px; color: inherit; font: inherit;
  padding: 2px 4px; margin: -2px -4px; border-radius: 6px; transition: color 140ms ease;
}
.sort-th-btn.active { color: var(--ink); font-weight: 600; }
.sort-ind { display: inline-block; width: 10px; font-style: normal; font-size: 10px; opacity: 0.45; }
.sort-ind::before { content: "⇅"; }
.sort-th-btn[data-sort-dir="desc"] .sort-ind { opacity: 1; }
.sort-th-btn[data-sort-dir="desc"] .sort-ind::before { content: "↓"; }
.sort-th-btn[data-sort-dir="asc"] .sort-ind { opacity: 1; }
.sort-th-btn[data-sort-dir="asc"] .sort-ind::before { content: "↑"; }

/* Circular Icon-Only Search Button -> Smooth Inline Pill Expansion (Zero Overlap) + High-Opacity Frosted Dropdown */
.nav-search-wrap {
  position: relative; width: 38px; min-width: 38px; height: 38px; flex: 0 0 auto; z-index: 95;
  transition: width 480ms var(--ease-apple);
}
.nav-search-wrap.expanded { width: 250px; }
.nav-search-shell {
  width: 100%; height: 38px; border-radius: 9999px;
  background: var(--seg-bg); border: 1px solid transparent; box-shadow: var(--seg-rim);
  display: flex; align-items: center; overflow: hidden;
  transition: background-color 320ms var(--ease-apple), border-color 320ms var(--ease-apple), box-shadow 320ms var(--ease-apple);
}
.nav-search-wrap.expanded .nav-search-shell {
  background: var(--glass-pop); border-color: var(--glass-pop-border); box-shadow: var(--elevation-pop);
}
.nav-search-wrap.expanded .nav-search-shell:focus-within {
  background: #171A23; border-color: rgba(255, 255, 255, 0.28);
  box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.06), var(--elevation-pop);
}
:root[data-theme="light"] .nav-search-wrap.expanded .nav-search-shell:focus-within {
  background: #FFFFFF; border-color: rgba(15, 23, 42, 0.26);
  box-shadow: 0 0 0 3px rgba(15, 23, 42, 0.05), var(--elevation-pop);
}
.nav-search-btn {
  width: 36px; height: 36px; border-radius: 50%; flex: none; display: grid; place-items: center;
  color: var(--text); transition: color 140ms ease, transform 120ms var(--ease-out);
}
.nav-search-btn:active { transform: scale(0.97); }
.nav-search-input {
  flex: 1; min-width: 0; opacity: 0; border: 0; background: transparent; color: var(--ink);
  caret-color: rgba(255, 255, 255, 0.62);
  font: inherit; font-size: 13px; outline: none; padding: 0; pointer-events: none;
  transition: opacity 260ms ease-out;
}
:root[data-theme="light"] .nav-search-input { caret-color: rgba(29, 29, 31, 0.52); }
.nav-search-input:focus-visible { outline: none; }
.nav-search-wrap.expanded .nav-search-input { opacity: 1; padding: 0 6px 0 4px; pointer-events: auto; }
.nav-search-input::placeholder { color: var(--text); opacity: 0.48; }
.search-esc-hint {
  flex: none; font-size: 10px; line-height: 1; border-radius: 6px;
  background: var(--seg-bg); color: var(--text-muted); box-shadow: inset 0 0 0 1px var(--hairline);
  max-width: 0; padding: 0; margin: 0; opacity: 0; overflow: hidden; cursor: pointer;
  transition: opacity 200ms ease-out, max-width 220ms var(--ease-morph), padding 220ms var(--ease-morph), margin 220ms var(--ease-morph);
}
.nav-search-wrap.expanded .nav-search-shell:focus-within .search-esc-hint {
  opacity: 0.86; max-width: 36px; padding: 3px 6px; margin-right: 9px;
}
.cmd-dropdown {
  position: absolute; top: calc(100% + 10px); right: 0; left: auto; width: 348px; z-index: 96;
  border-radius: 20px; overflow: hidden;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  transform-origin: top right; transform: translate3d(0, 0, 0) scale(1); opacity: 1;
  transition: transform 280ms var(--ease-apple) 60ms, opacity 280ms ease-out 60ms;
}
.cmd-dropdown.entering { transform: translate3d(0, -4px, 0) scale(0.97); opacity: 0; }
.cmd-dropdown.closing { transform: translate3d(0, -4px, 0) scale(0.97); opacity: 0; transition: transform 180ms var(--ease-out) 0ms, opacity 160ms ease-out 0ms; }
.strat-row {
  display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; gap: 12px;
  padding: 12px 14px; border-radius: var(--radius-md); text-align: left; width: 100%;
  border-bottom: 1px solid var(--hairline-soft);
  transition: background-color 150ms ease, transform 120ms var(--ease-out);
}
.strat-row:last-child { border-bottom: 0; }
.strat-row:active { transform: scale(0.97); }
.strat-row.active { background: var(--surface-active); border-bottom-color: transparent; }
.strat-main { min-width: 0; }
.strat-title { display: flex; align-items: center; gap: 6px; font-size: 13.5px; color: var(--ink); }
.strat-title strong { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track-tag { font-size: 10.5px; padding: 2px 7px; border-radius: 9999px; background: var(--seg-bg); color: var(--text-muted); flex: none; }
.strat-meta { font-size: 11.5px; color: var(--text-muted); margin-top: 3px; }
.strat-spark { width: 48px; height: 18px; overflow: visible; display: block; }
.strat-nums { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
.strat-eq { font-size: 13.5px; color: var(--ink); }
.strat-ret { font-size: 12px; font-weight: 600; }

.filter-chip {
  font-size: 12px; font-weight: 500; padding: 5px 13px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text-muted); box-shadow: var(--seg-rim);
  transition: background-color 150ms ease, color 150ms ease, transform 120ms var(--ease-out);
}
.filter-chip.active, .filter-chip.active:hover, .filter-chip.active:focus-visible { background: var(--seg-active-bg); color: var(--seg-active-ink); font-weight: 600; box-shadow: none; }
.count-tag { font-size: 12px; color: var(--text-muted); padding: 4px 11px; border-radius: 9999px; background: var(--seg-bg); }

/* Clean Airy Borderless Data Tables (ZERO Boxed Rows) */
.table-wrap { max-width: 100%; overflow-x: auto; padding: 6px 26px 18px; }
.table-wrap.compact-pad { padding-top: 0; }
.table-wrap.holdings-scroll {
  flex: 1; min-height: 0; overflow-y: auto; overflow-x: auto;
  padding: 0 26px 16px; position: relative;
}
.data-table { width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }
.data-table.holdings-table { border-collapse: separate; border-spacing: 0; }
.data-table thead th {
  font-size: 11.5px; font-weight: 500; color: var(--text-muted); white-space: nowrap; letter-spacing: 0.01em;
  padding: 11px 10px; border-bottom: 1px solid var(--hairline);
}
.table-wrap.holdings-scroll .data-table.holdings-table thead th {
  position: sticky; top: 0; z-index: 20; background: var(--sticky-th-bg);
  backdrop-filter: none; -webkit-backdrop-filter: none;
  padding-top: 12px; padding-bottom: 11px;
  border-bottom: 1px solid var(--hairline);
  box-shadow: 0 1px 0 var(--hairline), 0 8px 16px -6px var(--sticky-th-shadow);
}
.data-table thead th:first-child { padding-left: 0; }
.data-table thead th:last-child { padding-right: 0; }
.data-table tbody td {
  padding: 14px 10px; border-bottom: 1px solid var(--hairline-soft); vertical-align: middle;
  transition: background-color 130ms ease;
}
.data-table tbody td:first-child { padding-left: 0; }
.data-table tbody td:last-child { padding-right: 0; }
.data-table tbody tr:last-child td { border-bottom: 0; }
.data-table tbody tr.row-flash td { background: var(--surface-active); }
.cell-primary { display: block; color: var(--ink); font-weight: 500; }
.cell-sub { display: block; color: var(--text-muted); margin-top: 2px; }
td.gain small, td.loss small { color: inherit; opacity: 0.9; display: block; margin-top: 2px; }
.code-text { font-size: 12.5px; color: var(--ink); font-weight: 500; }
.wrap-cell { white-space: normal; overflow-wrap: anywhere; max-width: 260px; }
.ann-stock-btn { display: inline-flex; align-items: center; gap: 6px; text-align: left; white-space: nowrap; }
.ann-stock-name { font-size: 12.5px; color: var(--text); font-weight: 500; }
.ann-date-cell { font-size: 12px; color: var(--text-muted); white-space: nowrap; }
.ann-badges { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 4px; }
.soft-tag.ann-l1 { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
.ann-dir-pill { display: inline-flex; align-items: center; font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 9999px; background: var(--seg-bg); color: var(--text-muted); white-space: nowrap; }
.ann-dir-pill.gain { background: var(--up-soft); color: var(--up); }
.ann-dir-pill.loss { background: var(--down-soft); color: var(--down); }
.ann-link { color: var(--ink); text-decoration: none; font-weight: 500; transition: color 140ms ease; }
.ann-link:hover { color: var(--accent); text-decoration: underline; }
.ann-ext-ico { font-size: 11px; margin-left: 4px; color: var(--text-muted); }
.ann-title-full { color: var(--text); line-height: 1.48; }
/* CHANGED: disclosure columns share the same tracks inside the scroll container. */
.held-ann-scroll {
  max-height: 460px; overflow-y: auto; overscroll-behavior: contain;
  scrollbar-width: thin; scrollbar-color: var(--hairline-strong) transparent;
  border-radius: 0 0 var(--radius-xl) var(--radius-xl);
}
.held-ann-list { margin: 0; padding: 0; list-style: none; }
.held-ann-columns, .held-ann-row {
  display: grid; grid-template-columns: 148px minmax(0, 1fr) 160px 104px;
  align-items: center; column-gap: 16px; padding-inline: 18px;
}
.held-ann-columns {
  position: sticky; top: 0; z-index: 1; padding-block: 8px; color: var(--text-muted);
  font-size: 11.5px; background: var(--sticky-th-bg); border-bottom: 1px solid var(--hairline);
}
.held-ann-columns span:nth-child(3) { text-align: center; }
.held-ann-columns span:last-child { text-align: right; }
.held-ann-row { padding-block: 14px; transition: background-color 150ms ease; }
.held-ann-row:not([hidden]) ~ .held-ann-row { border-top: 1px solid var(--hairline-soft); }
.held-ann-row:hover, .held-ann-row:focus-within { background: var(--row-hover); }
.held-ann-stock .ann-stock-btn { flex-direction: column; align-items: flex-start; gap: 2px; white-space: normal; }
.held-ann-stock .code-text { font-weight: 700; }
.held-ann-stock .ann-stock-name { color: var(--text-muted); overflow-wrap: anywhere; }
.held-ann-content { min-width: 0; font-size: 14px; font-weight: 500; }
.held-ann-content .ann-link { display: inline-flex; align-items: baseline; gap: 5px; max-width: 100%; }
.held-ann-content .ann-link:hover { color: var(--ink); }
.held-ann-content .ann-link > span[aria-hidden] { color: var(--text-muted); font-size: 11px; flex: none; }
.held-ann-title-text {
  display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2;
  overflow: hidden; overflow-wrap: anywhere; line-height: 1.45;
}
.held-ann-bots { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.held-ann-chip {
  border: 1px solid var(--hairline); border-radius: 999px; background: var(--seg-bg);
  color: var(--text-muted); font-size: 11px; padding: 1px 7px; overflow-wrap: anywhere;
}
.held-ann-row .ann-badges { flex-direction: row; justify-content: center; align-items: center; }
.held-ann-row .soft-tag.ann-l1 { background: var(--seg-bg); color: var(--text); }
:root[data-theme="light"] .held-ann-row .ann-dir-pill.gain { color: #b90019; }
:root[data-theme="light"] .held-ann-row .ann-dir-pill.loss { color: #006c31; }
.held-ann-date { display: grid; justify-items: end; gap: 3px; font-size: 12px; color: var(--text-muted); }
.held-ann-source { color: var(--text-muted); font-size: 11px; text-decoration: none; transition: color 150ms ease; }
.held-ann-row:hover .held-ann-source, .held-ann-source:focus-visible { color: var(--ink); text-decoration: underline; }
.held-ann-empty {
  display: flex; align-items: center; justify-content: center; gap: 8px;
  padding: 44px 16px; text-align: center; font-size: 13px; color: var(--text-muted);
}
.held-ann-empty::before { content: ""; width: 6px; height: 6px; flex: none; border-radius: 50%; background: currentColor; }
@media (max-width: 768px) {
  .held-ann-columns, .held-ann-source { display: none; }
  .held-ann-row {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    grid-template-areas: "stock date" "stock badges" "content content"; gap: 4px 10px; padding-inline: 16px;
  }
  .held-ann-stock { grid-area: stock; }
  .held-ann-content { grid-area: content; margin-top: 5px; }
  .held-ann-row .ann-badges { grid-area: badges; justify-content: end; }
  .held-ann-date { grid-area: date; }
}
.empty-cell, .empty-state, .empty-inline { color: var(--text-muted); text-align: center; padding: 24px 12px; font-size: 13px; }

/* Semantic Tags & Status Dots */
.dir-tag, .risk-pill {
  display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500; white-space: nowrap;
}
.dir-tag::before, .risk-pill::before { content: ""; width: 6.5px; height: 6.5px; border-radius: 9999px; background: var(--text-muted); flex: none; }
.dir-tag.buy { color: var(--up); }
.dir-tag.buy::before { background: var(--up); box-shadow: 0 0 0 2.5px var(--up-soft); }
.dir-tag.sell { color: var(--down); }
.dir-tag.sell::before { background: var(--down); box-shadow: 0 0 0 2.5px var(--down-soft); }
.risk-pill { color: var(--text); }
.risk-pill.flagged { color: var(--up); font-weight: 600; }
.risk-pill.flagged::before { background: var(--up); box-shadow: 0 0 0 2.5px var(--up-soft); }
.soft-tag {
  display: inline-block; font-size: 11.5px; padding: 3px 9px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text); white-space: nowrap; box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.soft-tag.burned { background: var(--up-soft); color: var(--up); box-shadow: inset 0 0 0 1px var(--up-ring); }
.verdict-tag { display: inline-block; font-size: 11.5px; font-weight: 600; padding: 3px 10px; border-radius: 9999px; white-space: nowrap; }
.verdict-pass { background: var(--up-soft); color: var(--up); box-shadow: inset 0 0 0 1px var(--up-ring); }
.verdict-reject { background: var(--seg-bg); color: var(--text-muted); box-shadow: inset 0 0 0 1px var(--hairline-soft); }

/* CCTV 新闻联播 · 政策情报 Panel */
.cctv-panel { display: flex; flex-direction: column; min-height: 0; }
.cctv-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  flex: 1 1 auto; min-height: 0; max-height: 340px;
  overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain;
  padding: 6px 10px 10px;
}
.cctv-grid .empty-inline { grid-column: 1 / -1; }
.cctv-card {
  min-width: 0; padding: 16px 18px; border-radius: var(--radius-md); position: relative;
  transition: background-color 150ms ease;
}
.cctv-card + .cctv-card::before {
  content: ""; position: absolute; left: 0; top: 16px; bottom: 16px; width: 1px; background: var(--hairline-soft);
}
.cctv-card:nth-child(3n+1)::before { display: none; }
.cctv-summary {
  cursor: pointer; list-style: none; display: flex; flex-direction: column; gap: 9px;
}
.cctv-summary::-webkit-details-marker { display: none; }
.cctv-meta { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.cctv-tone {
  display: inline-flex; align-items: center; font-size: 11px; font-weight: 600; padding: 2.5px 9px;
  border-radius: 9999px; white-space: nowrap;
}
.cctv-tone.tone-up { background: var(--up-soft); color: var(--up); box-shadow: inset 0 0 0 1px var(--up-ring); }
.cctv-tone.tone-down { background: var(--down-soft); color: var(--down); box-shadow: inset 0 0 0 1px var(--down-ring); }
.cctv-tone.tone-neutral { background: var(--seg-bg); color: var(--text); box-shadow: inset 0 0 0 1px var(--hairline); }
.cctv-ts { font-size: 11px; }
.cctv-title { font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.42; letter-spacing: -0.01em; overflow-wrap: anywhere; white-space: normal; }
.cctv-tags { display: flex; flex-wrap: wrap; gap: 6px; }
.cctv-tag {
  font-size: 11px; padding: 2px 8px; border-radius: 9999px; background: var(--seg-bg); color: var(--text-muted);
  box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.cctv-expand-hint { font-size: 11px; color: var(--text-faint); }
.cctv-card[open] .cctv-expand-hint { display: none; }
.cctv-body {
  margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--hairline-soft);
  font-size: 12.5px; color: var(--text); line-height: 1.58; white-space: pre-wrap; overflow-wrap: anywhere;
}

/* Lower Band: Intelligence & Pre-Market Audit (Strictly Aligned Equal Height) */
.intel-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px; align-items: stretch; }
.intel-grid > .surface, .intel-panel { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.intel-grid > .surface > .table-wrap, .intel-panel > .table-wrap {
  flex: 1 1 auto; min-height: 0; max-height: 460px; overflow-y: auto; overflow-x: auto;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain;
}
.lake-detail-grid .data-table tbody td { padding: 13px 10px; }
#view-lake, #view-lake h1, #view-lake h2, #view-lake th, #view-lake td, #view-lake .era-title, #view-lake .era-detail-bar { font-family: var(--font-sans); }
.lake-fill-0 { background: linear-gradient(90deg, #0A84FF, #64D2FF); }
.lake-fill-1 { background: linear-gradient(90deg, #248A3D, #30D158); }
.lake-fill-2 { background: linear-gradient(90deg, #D70015, #FF5A52); }
.lake-fill-3 { background: linear-gradient(90deg, #D97706, #FF9F0A); }
.lake-fill-4 { background: linear-gradient(90deg, #7C5FD4, #A78BFA); }
.lake-fill-5 { background: linear-gradient(90deg, #6366F1, #818CF8); }
.lake-status-sub { display: inline-flex; align-items: center; gap: 6px; }
.lake-health-dot {
  width: 6.5px; height: 6.5px; border-radius: 9999px; flex: none;
  background: #30D158; box-shadow: 0 0 0 3px rgba(48, 209, 88, 0.18);
}
.lake-health-dot.dot-amber { background: #FF9F0A; box-shadow: 0 0 0 3px rgba(255, 159, 10, 0.18); }
.lake-health-dot.dot-blue { background: #64D2FF; box-shadow: 0 0 0 3px rgba(100, 210, 255, 0.18); }
:root[data-theme="light"] .lake-health-dot { background: #00893D; box-shadow: 0 0 0 3px rgba(0, 137, 61, 0.14); }
:root[data-theme="light"] .lake-health-dot.dot-amber { background: #B45309; box-shadow: 0 0 0 3px rgba(180, 83, 9, 0.14); }
:root[data-theme="light"] .lake-health-dot.dot-blue { background: #0071E3; box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.14); }
.era-tone-0 { --era-color: #64D2FF; --era-glow: rgba(100, 210, 255, 0.22); }
.era-tone-1 { --era-color: #FF9F0A; --era-glow: rgba(255, 159, 10, 0.22); }
.era-tone-2 { --era-color: #FF6B63; --era-glow: rgba(255, 107, 99, 0.22); }
.era-tone-3 { --era-color: #A78BFA; --era-glow: rgba(167, 139, 250, 0.22); }
.era-tone-4 { --era-color: #30D158; --era-glow: rgba(48, 209, 88, 0.22); }
.era-tone-5 { --era-color: #0A84FF; --era-glow: rgba(10, 132, 255, 0.22); }
.soft-tag.era-tag-st { background: rgba(255, 159, 10, 0.12); color: #FF9F0A; }
.soft-tag.era-tag-ipo { background: rgba(167, 139, 250, 0.13); color: #A78BFA; }
.soft-tag.era-tag-delist { background: rgba(255, 107, 99, 0.13); color: #FF6B63; }
.soft-tag.era-tag-normal { background: rgba(100, 210, 255, 0.11); color: #64D2FF; }
:root[data-theme="light"] .soft-tag.era-tag-st { background: rgba(180, 83, 9, 0.10); color: #B45309; }
:root[data-theme="light"] .soft-tag.era-tag-ipo { background: rgba(109, 66, 217, 0.10); color: #6D42D9; }
:root[data-theme="light"] .soft-tag.era-tag-delist { background: rgba(215, 0, 21, 0.10); color: #D70015; }
:root[data-theme="light"] .soft-tag.era-tag-normal { background: rgba(0, 113, 227, 0.10); color: #0071E3; }
.flag-list {
  list-style: none; margin: 0; padding: 10px 26px 8px;
  min-height: 0; max-height: 200px; overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain;
}
.flag-row { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 10px; padding: 11px 0; border-bottom: 1px solid var(--hairline-soft); font-size: 13px; color: var(--text); }
.flag-row:last-child { border-bottom: 0; }
.flag-badge {
  display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 500; padding: 2.5px 9px;
  border-radius: 9999px; background: var(--flag-amber-soft); color: var(--flag-amber);
  box-shadow: inset 0 0 0 1px var(--flag-amber-ring); white-space: nowrap;
}
.flag-dot { width: 5.5px; height: 5.5px; border-radius: 9999px; background: var(--flag-amber); flex: none; }
.flag-qty { color: var(--text); font-weight: 500; }
.flag-reason { color: var(--text-muted); font-size: 12.5px; font-weight: 400; margin-left: auto; line-height: 1.45; }
.digest-split { flex: 1 1 auto; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 1px minmax(0, 1fr); gap: 18px; padding: 15px 26px 22px; }
.digest-col { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.digest-divider { width: 1px; align-self: stretch; background: var(--hairline-strong); }
.digest-scroll {
  flex: 1 1 auto; min-height: 0; max-height: 460px; overflow-y: auto;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain; padding-right: 4px;
}
.digest-wrap {
  flex: 1 1 auto; min-height: 0; max-height: 460px; overflow-y: auto;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain; padding: 8px 26px 18px;
}
.sub-label-row {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
  gap: 6px 8px; margin-bottom: 7px; flex: none;
}
.sub-label {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  font-size: 11.5px; font-weight: 600; color: var(--text-muted); margin-bottom: 0; flex: none;
}
.sub-count { font-size: 11px; font-weight: 500; color: var(--text-faint); white-space: nowrap; }
.digest-row { border-bottom: 1px solid var(--hairline-soft); padding: 10px 0; }
.digest-row:last-child { border-bottom: 0; }
.digest-row summary { cursor: pointer; display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 8px; font-size: 13px; list-style: none; }
.digest-row summary::-webkit-details-marker { display: none; }
.digest-date { font-size: 11.5px; }
.digest-title { color: var(--ink); font-weight: 500; min-width: 0; overflow-wrap: anywhere; white-space: normal; }
.digest-src { font-size: 11px; color: var(--text-muted); margin-left: auto; }
.digest-row p { padding: 8px 0 2px; font-size: 12.5px; color: var(--text); line-height: 1.58; white-space: pre-wrap; overflow-wrap: anywhere; }

/* Unified Hairline KPI Strip (Shadow, Ledger, Lake) */
.kpi-strip { display: grid; padding: 22px 28px; }
.kpi-strip.cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.kpi-strip.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.strip-item { display: flex; flex-direction: column; gap: 4px; padding-right: 20px; min-width: 0; }
.strip-item + .strip-item { border-left: 1px solid var(--hairline); padding-left: 22px; }
.strip-arc { flex-direction: row; align-items: center; justify-content: space-between; gap: 12px; }
.strip-val { font-size: 25px; font-weight: 600; letter-spacing: -0.03em; color: var(--ink); line-height: 1.18; }

/* Compact 30-Second Executive Daily Strip */
.exec-daily-card { margin-bottom: 16px; }
.exec-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 11px 24px; border-bottom: 1px solid var(--hairline-soft);
}
.exec-head-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
.exec-title { font-size: 12.5px; font-weight: 600; letter-spacing: 0.01em; color: var(--text-muted); line-height: 1.3; }
.exec-status-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px;
  font-size: 11px; font-weight: 500; line-height: 1.4;
}
.exec-status-pill.ok { color: var(--text); }
.exec-status-pill.warn {
  background: var(--flag-amber-soft); color: var(--flag-amber);
  box-shadow: inset 0 0 0 1px var(--flag-amber-ring);
}
.exec-dot { width: 5.5px; height: 5.5px; border-radius: 50%; flex: none; background: var(--ink); opacity: 0.72; }
.exec-status-pill.warn .exec-dot { background: var(--flag-amber); opacity: 1; }
.exec-date { font-size: 11.5px; color: var(--text-faint); white-space: nowrap; }
.exec-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); padding: 16px 24px; }
.exec-metric { display: flex; flex-direction: column; gap: 5px; padding-right: 18px; min-width: 0; }
.exec-metric + .exec-metric { border-left: 1px solid var(--hairline); padding-left: 20px; }
.exec-metric:last-child { padding-right: 0; }
.exec-label { font-size: 11.5px; font-weight: 500; color: var(--text-muted); line-height: 1.3; }
.exec-value { font-size: 16px; font-weight: 600; letter-spacing: -0.02em; color: var(--ink); line-height: 1.3; min-width: 0; }
.exec-tracks { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 8px; font-size: 14px; }
.exec-track-item { display: inline-flex; align-items: baseline; gap: 4px; min-width: 0; }
.exec-track-tag {
  font-size: 10.5px; font-weight: 600; color: var(--text-muted);
  padding: 1px 5px; border-radius: 5px; background: var(--seg-bg);
  box-shadow: inset 0 0 0 1px var(--hairline-soft); line-height: 1.35;
}
.exec-track-name { font-size: 12.5px; font-weight: 500; color: var(--text); max-width: 78px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.exec-track-ret { font-size: 14px; font-weight: 600; white-space: nowrap; }
.exec-sep { color: var(--text-faint); font-weight: 400; }
.exec-rule { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 8px; }
.exec-rule-id { font-size: 14px; font-weight: 600; color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
.exec-rule-pnl { font-size: 13px; font-weight: 600; white-space: nowrap; }
.exec-funnel-val.warn { color: var(--flag-amber); }
.exec-count { font-size: 20px; letter-spacing: -0.03em; line-height: 1.15; }
.exec-unit { font-size: 12px; font-weight: 500; color: var(--text-muted); margin-left: 5px; letter-spacing: 0; }
.exec-note { font-size: 11.5px; color: var(--text-faint); line-height: 1.35; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.exec-note.is-warn { color: var(--flag-amber); }

/* Shadow Arena Multi-Strategy Luminous Chart & Custom Apple Glass Date Picker */
.date-toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
.date-toolbar .seg-mini-btn, .date-toolbar .seg-mini-btn.active, .date-toolbar .seg-mini-btn.active:hover, .date-toolbar .seg-mini-btn.active:focus-visible { font-weight: 700; }
.date-picker-anchor { position: relative; }
.date-pick-btn {
  display: inline-flex; align-items: center; gap: 8px; height: 34px; padding: 0 13px;
  border-radius: 9999px; background: var(--seg-bg); color: var(--ink); font-size: 12.5px; font-weight: 700; letter-spacing: 0;
  box-shadow: var(--seg-rim); transition: background-color 150ms ease, color 150ms ease, transform 120ms var(--ease-out);
}
.date-pick-btn:active { transform: scale(0.97); }
.date-switcher .ds-pick-btn.active, .date-pick-btn.active, .date-switcher .ds-pick-btn.active:hover, .date-pick-btn.active:hover, .date-switcher .ds-pick-btn.active:focus-visible, .date-pick-btn.active:focus-visible {
  background: var(--seg-active-bg); color: var(--seg-active-ink); box-shadow: none; font-weight: 700;
}
.date-pick-btn:disabled { cursor: default; opacity: 1; color: var(--ink); font-weight: 700; }
.ds-pick-label, #date-pick-label {
  font-family: "SF Mono", "Cascadia Mono", ui-monospace, Consolas, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Segoe UI", sans-serif;
  font-weight: 700; letter-spacing: 0; color: inherit;
  font-variant-numeric: tabular-nums lining-nums; font-feature-settings: "tnum" 1, "lnum" 1;
}
.cal-ico { flex: none; opacity: 0.85; }
.date-popover {
  position: absolute; top: calc(100% + 10px); right: 0; width: 292px; max-width: calc(100vw - 24px);
  padding: 16px; border-radius: 20px; z-index: 70;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  transform-origin: top right; opacity: 1; transform: translate3d(0, 0, 0) scale(1);
  transition: opacity 180ms var(--ease-out), transform 180ms var(--ease-out);
}
.date-popover.entering { opacity: 0; transform: translate3d(0, -4px, 0) scale(0.95); }
.date-popover.closing { opacity: 0; transform: translate3d(0, -4px, 0) scale(0.95); transition: opacity 140ms var(--ease-out), transform 140ms var(--ease-out); }
.shared-date-popover { position: fixed; top: 0; left: 0; right: auto; z-index: 80; }
.cal-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.cal-month-lbl { font-size: 13.5px; font-weight: 600; color: var(--ink); }
.cal-nav-btn {
  width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
  background: var(--seg-bg); color: var(--text); font-size: 15px; box-shadow: var(--seg-rim);
  transition: background-color 140ms ease, color 140ms ease, transform 120ms var(--ease-out);
}
.cal-nav-btn:active { transform: scale(0.97); }
.cal-weekdays {
  display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; margin-bottom: 6px;
  text-align: center; font-size: 11px; color: var(--text-faint); font-weight: 500;
}
.cal-grid { display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; }
.cal-day {
  position: relative; height: 32px; border-radius: 9999px; display: grid; place-items: center;
  font-size: 12px; font-weight: 500; color: var(--ink); font-variant-numeric: tabular-nums lining-nums;
  transition: background-color 130ms ease, color 130ms ease, transform 110ms var(--ease-out);
}
.cal-day:active:not(:disabled) { transform: scale(0.97); }
.cal-day.cal-out { opacity: 0.28; }
.cal-day.cal-weekend, .cal-day.cal-unavailable { opacity: 0.30; cursor: default; color: var(--text-muted); }
.cal-day.is-today:not(.selected) { box-shadow: inset 0 0 0 1px var(--hairline-strong); }
.cal-day.has-data::after {
  content: ""; position: absolute; bottom: 3px; width: 3.5px; height: 3.5px; border-radius: 50%;
  background: var(--rise); opacity: 0.85;
}
.cal-day.selected, .cal-day.selected:hover, .cal-day.selected:focus-visible { background: var(--seg-active-bg); color: var(--seg-active-ink); font-weight: 600; }
.cal-quick {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--hairline-soft);
}
.cal-quick-btn {
  flex: 1; height: 27px; padding: 0 6px; border-radius: 9999px; font-size: 11px; font-weight: 500;
  background: var(--seg-bg); color: var(--text); box-shadow: inset 0 0 0 1px var(--hairline-soft);
  transition: background-color 140ms ease, color 140ms ease, transform 120ms var(--ease-out);
}
.cal-quick-btn:active { transform: scale(0.97); }
.cal-quick-btn.active, .cal-quick-btn.active:hover, .cal-quick-btn.active:focus-visible { background: var(--seg-active-bg); color: var(--seg-active-ink); box-shadow: none; font-weight: 600; }
.chart-legend { display: flex; flex-wrap: wrap; gap: 8px; padding: 15px 26px 4px; }
.legend-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 6px 13px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text-muted); font-size: 12px; font-weight: 500;
  transition: opacity 160ms ease, background-color 150ms ease, color 150ms ease, box-shadow 150ms ease, transform 120ms var(--ease-out);
}
.legend-pill:active { transform: scale(0.97); }
.legend-pill.active, .legend-pill.focused {
  background: var(--surface-active); color: var(--ink);
  box-shadow: inset 0 0 0 1px var(--hairline-strong);
}
.legend-pill.active .legend-val, .legend-pill.focused .legend-val { color: var(--ink); }
.shadow-chart-pane:not([data-shadow-focus="ALL"]) .legend-pill:not(.active):not(.legend-pill-all) { opacity: 0.56; }
.legend-swatch { width: 11px; height: 3.5px; border-radius: 9999px; background: var(--s-col); flex: none; }
.legend-swatch.series-all {
  background: conic-gradient(from 40deg, var(--series-inc), var(--series-c1), var(--series-c2), var(--series-bench), var(--series-inc));
  box-shadow: 0 0 0 1px var(--hairline-strong);
}
.legend-swatch.series-cash { background: transparent; border-top: 2px dashed var(--series-cash); height: 0; }
.legend-val { color: var(--text); font-weight: 600; font-size: 12px; }

.svg-chart-wrap { position: relative; padding: 6px 20px 20px; }
.svg-chart { display: block; width: 100%; height: auto; max-height: 368px; overflow: visible; }
.chart-grid { stroke: var(--hairline-soft); stroke-width: 1; vector-effect: non-scaling-stroke; }
.chart-zero { stroke: var(--hairline-strong); stroke-width: 1; stroke-dasharray: 4 4; vector-effect: non-scaling-stroke; }
.chart-axis { fill: var(--text-muted); font-size: 11.5px; }
.chart-crosshair { fill: none; stroke: var(--hairline-strong); stroke-width: 1; stroke-dasharray: 3 3; vector-effect: non-scaling-stroke; }
.series-group, .chart-area { transition: opacity 180ms var(--ease-out); }
.series-group.muted-series { opacity: 0.06; pointer-events: none; }
.chart-area.muted-series { opacity: 0; pointer-events: none; }
.series-group.focused-series .chart-series { stroke-width: 2.7; }
.chart-series { fill: none; stroke: var(--s-col); stroke-width: 2.1; stroke-linecap: round; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
circle.chart-series { fill: var(--s-col); stroke: none; }
.chart-area { stroke: none; pointer-events: none; }
.chart-end { fill: var(--s-col); stroke: var(--surface-1); stroke-width: 2; }

.series-inc { --s-col: var(--series-inc); stroke-width: 2.3; }
.series-c1 { --s-col: var(--series-c1); stroke-width: 2.55; }
.series-c2 { --s-col: var(--series-c2); stroke-width: 1.95; }
.series-c3 { --s-col: var(--series-c3); stroke-width: 1.95; }
.series-c4 { --s-col: var(--series-c4); stroke-width: 1.95; }
.series-c5 { --s-col: var(--series-c5); stroke-width: 1.95; }
.series-c6 { --s-col: var(--series-c6); stroke-width: 1.95; }
.series-c7 { --s-col: var(--series-c7); stroke-width: 1.95; }
.series-c8 { --s-col: var(--series-c8); stroke-width: 1.95; }
.series-c9 { --s-col: var(--series-c9); stroke-width: 1.95; }
.series-c10 { --s-col: var(--series-c10); stroke-width: 1.95; }
.series-b { --s-col: var(--series-b); stroke-width: 1.95; }
.series-bench { --s-col: var(--series-bench); stroke-width: 1.85; }
.series-cash { --s-col: var(--series-cash); stroke-width: 1.4; stroke-dasharray: 4 4; }

.chart-tooltip {
  position: absolute; z-index: 6; top: 0; left: 0; min-width: 204px; max-width: calc(100% - 28px);
  padding: 13px 15px; border-radius: var(--radius-md); pointer-events: none;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop); font-size: 12px; color: var(--ink);
  opacity: 0; transition: opacity 150ms var(--ease-out); will-change: transform, opacity;
}
.chart-tooltip.visible { opacity: 1; }
.tip-head {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  margin-bottom: 9px; padding-bottom: 6px; border-bottom: 1px solid var(--hairline);
}
.tip-date { font-weight: 600; margin-bottom: 7px; padding-bottom: 6px; border-bottom: 1px solid var(--hairline); }
.tip-compare { display: grid; gap: 7px; }
.tip-compare-row { display: flex; align-items: center; gap: 9px; }
.tip-bar { width: 3px; height: 28px; border-radius: 9999px; background: var(--s-col); flex: none; }
.tip-body { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.tip-lbl { font-size: 11px; color: var(--text-muted); line-height: 1.2; }
.tip-val { font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.25; }
.tip-delta-pill {
  margin-left: auto; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 9999px; white-space: nowrap;
}
.tip-delta-pill.gain { background: var(--up-soft); color: var(--rise); }
.tip-delta-pill.loss { background: var(--down-soft); color: var(--fall); }
.tip-delta-pill.neutral { background: var(--seg-bg); color: var(--text-muted); }
.tip-other { margin-top: 8px; padding-top: 7px; border-top: 1px solid var(--hairline-soft); display: grid; gap: 3px; }
.tip-row { display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 2px 0; }
.tip-name { display: inline-flex; align-items: center; gap: 6px; color: var(--text); }
.tip-dot { width: 7.5px; height: 7.5px; border-radius: 9999px; background: var(--s-col); flex: none; }

/* 60-Day Contribution Heatmap <-> 3D Architectural Skyline (@kitesmotion / @desdivj) */
.skyline-card { overflow: visible; }
.sky-head {
  display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 16px 24px;
  padding: 24px 28px 18px; border-bottom: 1px solid var(--hairline);
}
.sky-head-left { display: flex; flex-direction: column; gap: 4px; }
.sky-title-row { display: flex; align-items: center; gap: 10px; }
.sky-cum-pill {
  font-size: 11.5px; font-weight: 600; padding: 2px 9px; border-radius: 9999px; background: var(--seg-bg);
}
.sky-cum-pill.gain { background: var(--up-soft); color: var(--rise); }
.sky-cum-pill.loss { background: var(--down-soft); color: var(--fall); }
.sky-headline { display: flex; align-items: baseline; gap: 8px; margin-top: 2px; }
.sky-big { font-size: 32px; font-weight: 600; letter-spacing: -0.035em; line-height: 1.08; color: var(--ink); }
.sky-unit { font-size: 13px; color: var(--text-muted); font-weight: 500; }
.sky-head-right { display: flex; align-items: center; flex-wrap: wrap; gap: 18px; }
.sky-stats { display: flex; align-items: center; gap: 18px; }
.sky-stat { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; }
.sky-stat strong { font-size: 15px; font-weight: 600; color: var(--ink); letter-spacing: -0.02em; }
.sky-stat strong.gain { color: var(--rise); }

.sky-body, .ledger-matrix-body {
  display: grid; grid-template-columns: minmax(0, 1fr); align-items: center; gap: 20px;
}
.sky-body.has-detail, .ledger-matrix-body.has-detail {
  grid-template-columns: minmax(0, 1fr) 360px; padding-right: 26px;
}
.sky-controls { display: inline-flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.sky-win-badge {
  font-size: 11px; color: var(--text-muted); padding: 2.5px 9px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft); white-space: nowrap;
}
.sky-zoom-pill {
  display: inline-flex; align-items: center; height: 32px; padding: 3px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: var(--seg-rim); gap: 1px;
}
.sky-zbtn {
  height: 26px; min-width: 26px; padding: 0 7px; border-radius: 9999px; font-size: 12px;
  color: var(--text-muted); display: inline-flex; align-items: center; justify-content: center;
  transition: background-color 140ms ease, color 140ms ease;
}
.sky-zpct { min-width: 44px; font-size: 11.5px; font-weight: 500; color: var(--text); }
.skyline-stage {
  position: relative; display: flex; align-items: stretch; justify-content: center;
  height: 224px; padding: 12px 24px 12px; overflow: visible; touch-action: none;
}
.skyline-stage.zoomed { cursor: grab; }
.skyline-stage.dragging { cursor: grabbing; }
.skyline-stage[data-mode="3d"] { height: 356px; padding: 10px 16px 12px; }
.skyline-canvas { width: 100%; height: 100%; display: block; cursor: pointer; }
.skyline-stage.zoomed .skyline-canvas { cursor: grab; }
.skyline-stage.dragging .skyline-canvas { cursor: grabbing; }
.skyline-scene {
  width: auto; perspective: 1380px; perspective-origin: 50% 44%;
  display: flex; align-items: center; justify-content: center;
  will-change: transform;
}
.skyline-plane {
  width: auto; transform-style: preserve-3d;
  transform: rotateX(0deg) rotateZ(0deg) scale(1) translate3d(0, 0, 0);
  will-change: transform;
  transition: transform 400ms var(--ease-out);
}
.ledger-grid::before {
  content: ""; position: absolute; inset: 0; border-radius: 10px; pointer-events: none; opacity: 0;
  background: var(--sky-plinth-bg);
  box-shadow: inset 0 0 0 1px var(--sky-plinth-rim), -8px 10px 28px var(--sky-ambient);
  transition: opacity 320ms var(--ease-out);
}
.ledger-stage[data-mode="3d"] .ledger-grid::before { opacity: 1; }
.sky-cell {
  position: relative; width: 100%; aspect-ratio: 1 / 1; height: auto;
  z-index: var(--pz, 1); --sz: 0.001;
  transform-style: preserve-3d; padding: 0; border: 0; background: transparent; cursor: pointer;
}
.sky-base {
  position: absolute; inset: 0; border-radius: 2px;
  background: var(--sky-shadow); opacity: 0; pointer-events: none;
  transform: translate3d(-2px, 3px, -0.5px);
  transition: opacity 280ms var(--ease-out) var(--d);
}
.sky-top {
  position: absolute; inset: 0; width: 100%; height: 100%; box-sizing: border-box;
  border-radius: 4px; pointer-events: auto; cursor: pointer;
  background: linear-gradient(135deg, var(--sky-cap-hi) 0%, var(--sky-top) 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20), inset 0 0 0 1px rgba(255, 255, 255, 0.05);
  backface-visibility: hidden;
  transform: translateZ(calc(var(--h) * var(--sz)));
  transition: transform 360ms var(--ease-out) var(--d), opacity 200ms var(--ease-out);
}
.ledger-stage[data-mode="3d"] .sky-top {
  border-radius: 0;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24), inset 1px 0 0 rgba(255, 255, 255, 0.12);
}
.ledger-stage[data-mode="3d"] .ltile.selected .sky-top {
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.42);
  filter: brightness(1.22) saturate(1.06);
}
.sky-front {
  position: absolute; left: 0; bottom: 0; width: 100%; height: var(--h);
  border-radius: 0; pointer-events: none; backface-visibility: hidden;
  background: linear-gradient(180deg, var(--sky-front) 0%, var(--sky-base-col) 100%);
  box-shadow: inset 1px 0 0 rgba(255, 255, 255, 0.14);
  transform-origin: bottom center;
  transform: rotateX(-90deg) scaleY(var(--sz)); opacity: 0;
  transition: transform 360ms var(--ease-out) var(--d), opacity 240ms var(--ease-out) var(--d);
}
.sky-left {
  position: absolute; left: 0; top: 0; width: var(--h); height: 100%;
  border-radius: 0; pointer-events: none; backface-visibility: hidden;
  background: linear-gradient(90deg, var(--sky-base-col) 0%, var(--sky-left) 100%);
  box-shadow: inset -1px 0 0 rgba(255, 255, 255, 0.10);
  transform-origin: left center;
  transform: rotateY(-90deg) scaleX(var(--sz)); opacity: 0;
  transition: transform 360ms var(--ease-out) var(--d), opacity 240ms var(--ease-out) var(--d);
}
.sky-right {
  position: absolute; right: 0; top: 0; width: var(--h); height: 100%;
  border-radius: 0; pointer-events: none; backface-visibility: hidden;
  background: linear-gradient(270deg, var(--sky-base-col) 0%, var(--sky-left) 100%);
  transform-origin: right center;
  transform: rotateY(90deg) scaleX(var(--sz)); opacity: 0;
  transition: transform 360ms var(--ease-out) var(--d), opacity 240ms var(--ease-out) var(--d);
}
.ledger-stage[data-mode="3d"] .ltile,
.ledger-stage[data-mode="3d"] .ltile .sky-top,
.ledger-stage[data-mode="3d"] .ltile .sky-front,
.ledger-stage[data-mode="3d"] .ltile .sky-left,
.ledger-stage[data-mode="3d"] .ltile .sky-right {
  pointer-events: auto;
  cursor: pointer;
}

/* Solid Opaque Inspector Panels & Structured 4-Gen Evolution Matrix */
.glass-inspector {
  margin: 18px 0; padding: 20px 22px; border-radius: var(--radius-lg);
  background: var(--glass-insp); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  display: flex; flex-direction: column; gap: 14px;
  animation: inspSlide 240ms var(--ease-out) both;
}
@keyframes inspSlide { from { opacity: 0; transform: translate3d(10px, 0, 0) scale(0.98); } to { opacity: 1; transform: translate3d(0, 0, 0) scale(1); } }
.insp-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--hairline); }
.insp-head > div:first-child { display: flex; flex-direction: column; gap: 2px; }
.insp-head-acts { display: inline-flex; align-items: center; gap: 5px; }
.step-btn {
  width: 26px; height: 26px; border-radius: 9999px; display: grid; place-items: center;
  background: var(--seg-bg); color: var(--text); font-size: 14px; line-height: 1;
  box-shadow: inset 0 0 0 1px var(--hairline-soft);
  transition: background-color 140ms ease, color 140ms ease;
}
.insp-head strong { font-size: 15px; color: var(--ink); }
.insp-head span { font-size: 11.5px; }
.insp-hero-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.insp-big-box { display: flex; flex-direction: column; gap: 3px; font-size: 11.5px; }
.insp-big { font-size: 24px; font-weight: 600; letter-spacing: -0.03em; line-height: 1.15; }
.insp-mid { font-size: 14px; font-weight: 600; color: var(--ink); line-height: 1.35; }
.insp-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 14px;
  padding-top: 12px; border-top: 1px solid var(--hairline-soft);
}
.insp-kv { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; }
.insp-kv strong { font-size: 13px; color: var(--ink); font-weight: 600; }
.insp-regime {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  padding-top: 10px; border-top: 1px solid var(--hairline-soft); font-size: 11.5px; color: var(--text);
}

/* Evolution Ledger 2D <-> 3D 4-Generation Matrix + Side-by-Side Trial Arbitration */
.ledger-matrix-body.has-detail { grid-template-columns: minmax(0, 1.18fr) minmax(340px, 1fr); padding: 0 26px 4px; gap: 24px; }
.ledger-left-pane { display: flex; flex-direction: column; gap: 14px; padding: 18px 0; min-width: 0; }
.ledger-summary-strip { display: flex; flex-wrap: wrap; gap: 8px; }
.ld-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft); font-size: 11.5px; color: var(--text-muted);
}
.ld-pill strong { color: var(--ink); font-weight: 600; }
.ledger-stage { --sky-w: 40px; --sky-gap: 10px; min-height: 224px; padding: 12px 16px; border-radius: var(--radius-lg); background: var(--surface-2); box-shadow: inset 0 0 0 1px var(--hairline-soft); }
.ledger-stage .skyline-scene, .ledger-stage .skyline-plane { width: auto; }
.ledger-stage .sky-cell { width: var(--sky-w); height: var(--sky-w); aspect-ratio: auto; }
.ledger-stage[data-mode="3d"] { --sky-w: 32px; --sky-gap: 9px; min-height: 276px; padding: 48px 16px 28px; }
.ledger-grid-shell { display: flex; align-items: center; gap: 12px; transform-style: preserve-3d; }
.ledger-gen-labels { display: grid; grid-template-rows: repeat(4, var(--sky-w)); gap: var(--sky-gap); font-size: 11px; color: var(--text-faint); align-items: center; pointer-events: none; }
.ledger-grid {
  position: relative; display: grid; grid-template-columns: repeat(6, var(--sky-w)); grid-template-rows: repeat(4, var(--sky-w)); gap: var(--sky-gap);
  transform-style: preserve-3d; border-radius: 10px; padding: 0;
}
.ledger-stage[data-mode="3d"] .ledger-grid { padding: 12px 14px; }
.ld-bars { display: flex; flex-direction: column; gap: 11px; padding-top: 10px; border-top: 1px solid var(--hairline-soft); }
.ld-bar-row { display: flex; flex-direction: column; gap: 4px; font-size: 11.5px; }
.ld-bar-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.ld-bar-head strong { font-size: 13px; color: var(--ink); font-weight: 600; }
.ltile:active, .sky-zbtn:active, .step-btn:active, .sm-ma-toggle:active, .sort-th-btn:active, .sm-close:active { transform: scale(0.97); }
.trial-row { cursor: pointer; }
.trial-row.selected-trial td { background: var(--surface-active); }
.ltile.jewel-amethyst, .sky-swatch.jewel-amethyst { --sky-cap-hi: #C0A7FC; --sky-top: #9E82F4; --sky-front: #7C5FD4; --sky-left: #5940A8; --sky-base-col: #24194A; }
.ltile.jewel-emerald, .sky-swatch.jewel-emerald { --sky-cap-hi: #3EB592; --sky-top: #2E9E7E; --sky-front: #195244; --sky-left: #0E3028; --sky-base-col: #071915; }
.ltile.jewel-ice, .sky-swatch.jewel-ice { --sky-cap-hi: #88DFFF; --sky-top: #5AC4F4; --sky-front: #3597C8; --sky-left: #226D95; --sky-base-col: #102D40; }
.ltile.jewel-slate, .sky-swatch.jewel-slate { --sky-cap-hi: #647082; --sky-top: #4B5565; --sky-front: #38414F; --sky-left: #272E38; --sky-base-col: #151920; }
:root[data-theme="light"] .ltile.jewel-amethyst, :root[data-theme="light"] .sky-swatch.jewel-amethyst { --sky-cap-hi: #A580FA; --sky-top: #8459F0; --sky-front: #6D42D9; --sky-left: #522EB3; --sky-base-col: #DCD3FA; }
:root[data-theme="light"] .ltile.jewel-emerald, :root[data-theme="light"] .sky-swatch.jewel-emerald { --sky-cap-hi: #48AE91; --sky-top: #349B7E; --sky-front: #21735C; --sky-left: #154D3E; --sky-base-col: #CBE4DC; }
:root[data-theme="light"] .ltile.jewel-ice, :root[data-theme="light"] .sky-swatch.jewel-ice { --sky-cap-hi: #2B8FF2; --sky-top: #0071E3; --sky-front: #005AB6; --sky-left: #004388; --sky-base-col: #CCE2F9; }
:root[data-theme="light"] .ltile.jewel-slate, :root[data-theme="light"] .sky-swatch.jewel-slate { --sky-cap-hi: #9AA6B8; --sky-top: #7E8B9E; --sky-front: #657285; --sky-left: #4C586B; --sky-base-col: #DDE3EC; }

/* GitHub / @desdivj Monochromatic Coral-Vermilion Luminance Ramp (Default) */
.skyline-card[data-palette="mono"] .sky-legend-pnl { display: none; }
.skyline-card[data-palette="pnl"] .sky-legend-mono { display: none; }
.skyline-card[data-palette="mono"] .sky-cell.m-0, .sky-swatch.m-0 { --sky-cap-hi: #252730; --sky-top: #1E2028; --sky-front: #161820; --sky-left: #101218; --sky-base-col: #090A0E; }
.skyline-card[data-palette="mono"] .sky-cell.m-1, .sky-swatch.m-1 { --sky-cap-hi: #663532; --sky-top: #552B28; --sky-front: #3E1F1D; --sky-left: #2B1514; --sky-base-col: #160B0A; }
.skyline-card[data-palette="mono"] .sky-cell.m-2, .sky-swatch.m-2 { --sky-cap-hi: #A84A3E; --sky-top: #923D32; --sky-front: #6D2B23; --sky-left: #4B1D17; --sky-base-col: #240D0B; }
.skyline-card[data-palette="mono"] .sky-cell.m-3, .sky-swatch.m-3 { --sky-cap-hi: #E66249; --sky-top: #D14F38; --sky-front: #9C3625; --sky-left: #6A2217; --sky-base-col: #300F0A; }
.skyline-card[data-palette="mono"] .sky-cell.m-4, .sky-swatch.m-4 { --sky-cap-hi: #FF825C; --sky-top: #FF6347; --sky-front: #CB3F29; --sky-left: #872517; --sky-base-col: #3D100A; }
:root[data-theme="light"] .skyline-card[data-palette="mono"] .sky-cell.m-0, :root[data-theme="light"] .sky-swatch.m-0 { --sky-cap-hi: #EAECEF; --sky-top: #E0E3E8; --sky-front: #C9CDD6; --sky-left: #B1B7C2; --sky-base-col: #EBECEF; }
:root[data-theme="light"] .skyline-card[data-palette="mono"] .sky-cell.m-1, :root[data-theme="light"] .sky-swatch.m-1 { --sky-cap-hi: #FCDFD8; --sky-top: #FAD2C9; --sky-front: #EBB3A7; --sky-left: #D49082; --sky-base-col: #F7EAE7; }
:root[data-theme="light"] .skyline-card[data-palette="mono"] .sky-cell.m-2, :root[data-theme="light"] .sky-swatch.m-2 { --sky-cap-hi: #F9B29F; --sky-top: #F79F88; --sky-front: #E27A62; --sky-left: #BF5943; --sky-base-col: #F3DFDA; }
:root[data-theme="light"] .skyline-card[data-palette="mono"] .sky-cell.m-3, :root[data-theme="light"] .sky-swatch.m-3 { --sky-cap-hi: #F67C5E; --sky-top: #F26444; --sky-front: #D24729; --sky-left: #A63119; --sky-base-col: #EED0C8; }
:root[data-theme="light"] .skyline-card[data-palette="mono"] .sky-cell.m-4, :root[data-theme="light"] .sky-swatch.m-4 { --sky-cap-hi: #FF6242; --sky-top: #F04624; --sky-front: #C92F14; --sky-left: #961E0A; --sky-base-col: #E7C2BA; }

/* Refined Apple A-Share Crimson & Jade-Emerald Ramp (Default 2D + 3D) */
.sky-cell.up-4, .sky-swatch.up-4 { --sky-cap-hi: #FF6B63; --sky-top: #FF453A; --sky-front: #D92B24; --sky-left: #9E1B16; --sky-base-col: #420B09; }
.sky-cell.up-3, .sky-swatch.up-3 { --sky-cap-hi: #FA5C52; --sky-top: #E63B32; --sky-front: #BC2520; --sky-left: #881814; --sky-base-col: #380A08; }
.sky-cell.up-2, .sky-swatch.up-2 { --sky-cap-hi: #D9534B; --sky-top: #C23B34; --sky-front: #992420; --sky-left: #6E1714; --sky-base-col: #2B0908; }
.sky-cell.up-1, .sky-swatch.up-1 { --sky-cap-hi: #9F3E3B; --sky-top: #8A2F2C; --sky-front: #6D1E1C; --sky-left: #4E1312; --sky-base-col: #1E0706; }
.sky-cell.dn-3, .sky-swatch.dn-3 { --sky-cap-hi: #48D68D; --sky-top: #2BB871; --sky-front: #18824D; --sky-left: #0F5834; --sky-base-col: #072617; }
.sky-cell.dn-2, .sky-swatch.dn-2 { --sky-cap-hi: #39AD73; --sky-top: #22925B; --sky-front: #13683E; --sky-left: #0C472A; --sky-base-col: #061E12; }
.sky-cell.dn-1, .sky-swatch.dn-1 { --sky-cap-hi: #2B8258; --sky-top: #1B6C45; --sky-front: #104E30; --sky-left: #093520; --sky-base-col: #04160D; }
.sky-cell.flat, .sky-swatch.flat { --sky-cap-hi: #3D4452; --sky-top: #303642; --sky-front: #222731; --sky-left: #171B22; --sky-base-col: #0F1218; }
.sky-cell.upcoming { --sky-cap-hi: rgba(255, 255, 255, 0.044); --sky-top: rgba(255, 255, 255, 0.04); }
.sky-cell.upcoming .sky-top { box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.07); }

/* Refined Apple A-Share Crimson & Jade-Emerald (Light, Unified 2D + 3D) */
:root[data-theme="light"] .sky-cell.up-4, :root[data-theme="light"] .sky-swatch.up-4 { --sky-cap-hi: #FF554A; --sky-top: #E62920; --sky-front: #C41412; --sky-left: #910B0A; --sky-base-col: #F2D2D0; }
:root[data-theme="light"] .sky-cell.up-3, :root[data-theme="light"] .sky-swatch.up-3 { --sky-cap-hi: #FF7870; --sky-top: #F24E45; --sky-front: #D12D27; --sky-left: #A31A16; --sky-base-col: #F5DCDA; }
:root[data-theme="light"] .sky-cell.up-2, :root[data-theme="light"] .sky-swatch.up-2 { --sky-cap-hi: #FFA09A; --sky-top: #FA7E77; --sky-front: #DE5650; --sky-left: #B53833; --sky-base-col: #F8E6E5; }
:root[data-theme="light"] .sky-cell.up-1, :root[data-theme="light"] .sky-swatch.up-1 { --sky-cap-hi: #FFC9C6; --sky-top: #FFB3AF; --sky-front: #EB8D89; --sky-left: #C96965; --sky-base-col: #FBF0EF; }
:root[data-theme="light"] .sky-cell.dn-3, :root[data-theme="light"] .sky-swatch.dn-3 { --sky-cap-hi: #2CC877; --sky-top: #0E9F58; --sky-front: #007A3D; --sky-left: #00572B; --sky-base-col: #CDEBE0; }
:root[data-theme="light"] .sky-cell.dn-2, :root[data-theme="light"] .sky-swatch.dn-2 { --sky-cap-hi: #66D79D; --sky-top: #45BC80; --sky-front: #26965E; --sky-left: #177043; --sky-base-col: #DDF1E7; }
:root[data-theme="light"] .sky-cell.dn-1, :root[data-theme="light"] .sky-swatch.dn-1 { --sky-cap-hi: #A5E8C6; --sky-top: #8CD9B2; --sky-front: #64B88E; --sky-left: #47946E; --sky-base-col: #ECF7F1; }
:root[data-theme="light"] .sky-cell.flat, :root[data-theme="light"] .sky-swatch.flat { --sky-cap-hi: #DCE0E8; --sky-top: #CED4DE; --sky-front: #B8C0CC; --sky-left: #9FA8B6; --sky-base-col: #E8ECF2; }
:root[data-theme="light"] .sky-cell.upcoming { --sky-cap-hi: rgba(15, 23, 42, 0.045); --sky-top: rgba(15, 23, 42, 0.04); }
:root[data-theme="light"] .sky-cell.upcoming .sky-top { box-shadow: inset 0 0 0 1px rgba(15, 23, 42, 0.075); }

.sky-foot {
  display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px 18px;
  padding: 14px 28px 20px; border-top: 1px solid var(--hairline-soft); font-size: 11.5px;
}
.sky-legend { display: inline-flex; align-items: center; gap: 5px; line-height: 1; }
.sky-leg-lbl { font-size: 11px; color: var(--text-muted); font-weight: 500; padding: 0 2px; }
.sky-swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; background: var(--sky-top); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.12); }
:root[data-theme="light"] .sky-swatch { box-shadow: inset 0 0 0 1px rgba(15, 23, 42, 0.10); }
.sky-tooltip { min-width: 168px; padding: 9px 12px; z-index: 45; }

.rationale-action-cell { white-space: nowrap; }
.rationale-toggle {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 9999px;
  background: var(--seg-bg); color: var(--text); font-size: 12px; font-weight: 500;
  box-shadow: var(--seg-rim); white-space: nowrap;
  transition: background-color 140ms ease, color 140ms ease, transform 120ms var(--ease-out);
}
.rationale-toggle:not([aria-expanded="true"]):hover { background: var(--surface-active); color: var(--ink); }
.rationale-toggle:active { transform: scale(0.97); }
.rationale-toggle[aria-expanded="true"], .rationale-toggle[aria-expanded="true"]:hover, .rationale-toggle[aria-expanded="true"]:focus-visible {
  background: var(--seg-active-bg); color: var(--seg-active-ink); box-shadow: none; font-weight: 600;
}
.rationale-amt { font-size: 11.5px; color: var(--text-muted); }
.rationale-toggle[aria-expanded="true"] .rationale-amt { color: var(--seg-active-ink); opacity: 0.84; }
.rationale-chev { flex: none; opacity: 0.72; transition: transform 180ms var(--ease-out); }
.rationale-toggle[aria-expanded="true"] .rationale-chev { transform: rotate(180deg); opacity: 1; }
.data-table tbody tr.date-row.rationale-open td { border-bottom-color: transparent; background: var(--row-hover); }
.data-table tbody tr.rationale-subrow td.rationale-cell {
  padding: 4px 0 16px !important; border-bottom: 1px solid var(--hairline-soft); background: transparent !important;
}
.data-table tbody tr.rationale-subrow:hover td.rationale-cell { background: transparent !important; }
.rationale-card {
  display: grid; grid-template-columns: minmax(0, 1.75fr) minmax(260px, 1fr); gap: 16px 20px;
  padding: 16px 18px; border-radius: 14px; background: var(--surface-2);
  border: 1px solid var(--hairline); box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}
:root[data-theme="light"] .rationale-card { box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9); }
.rationale-zone { display: flex; flex-direction: column; gap: 9px; min-width: 0; }
.rationale-fees-zone { padding-left: 18px; border-left: 1px solid var(--hairline-soft); }
.rationale-zone-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px 10px; }
.rationale-zone-title { font-size: 11.5px; font-weight: 600; color: var(--ink); letter-spacing: 0.01em; }
.rationale-meta-pill {
  font-size: 11px; color: var(--text-muted); padding: 2px 8px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.rationale-prose {
  font-size: 12.5px; line-height: 1.65; color: var(--text); max-width: 74ch;
  overflow-wrap: anywhere; white-space: normal;
}
.rationale-reject {
  font-size: 12px; line-height: 1.5; color: var(--rise); padding: 6px 10px; border-radius: 8px; background: var(--up-soft);
}
.rationale-fee-total { font-size: 12.5px; font-weight: 600; color: var(--ink); }
.rationale-fee-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.fee-chip {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 7px 10px; border-radius: 10px; background: var(--surface-1);
  border: 1px solid var(--hairline-soft); font-size: 12px;
}
.fee-k { color: var(--text-muted); font-size: 11.5px; white-space: nowrap; }
.fee-v { color: var(--ink); font-weight: 600; text-align: right; font-variant-numeric: tabular-nums lining-nums; }

/* Ledger Ablation & Meters */
.ablation-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); padding: 20px 28px 24px; }
.ablation-col { display: flex; flex-direction: column; gap: 4px; padding-right: 20px; }
.ablation-col + .ablation-col { border-left: 1px solid var(--hairline); padding-left: 22px; }
.meter-cell { display: grid; gap: 6px; min-width: 100px; }
.meter-track { height: 5px; border-radius: 9999px; background: var(--track); overflow: hidden; display: block; }
.meter-fill { display: block; height: 100%; border-radius: 9999px; background: var(--ink); box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22); }
.meter-fill.gain { background: linear-gradient(90deg, var(--up), var(--up-hi)); }
.meter-fill.loss { background: linear-gradient(90deg, var(--down), var(--down-hi)); }
.meter-fill.accent { background: var(--hurdle-fill); }

/* Lake 36-Year Regime Timeline */
.timeline-rail {
  position: relative; display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px;
  padding: 20px 26px 12px;
}
.era-node {
  display: flex; flex-direction: column; align-items: flex-start; gap: 5px; padding: 13px 15px;
  border-radius: var(--radius-md); text-align: left;
  transition: background-color 150ms ease, transform 120ms var(--ease-out);
}
.era-node:active { transform: scale(0.97); }
.era-node.active { background: var(--surface-active); }
.era-marker { display: flex; align-items: center; width: 100%; gap: 8px; margin-bottom: 2px; }
.era-marker i { width: 8px; height: 8px; border-radius: 9999px; background: var(--era-color, var(--text-faint)); flex: none; transition: box-shadow 180ms ease; }
.era-marker::after { content: ""; flex: 1; height: 1px; background: var(--hairline); }
.era-node:last-child .era-marker::after { display: none; }
.era-node.active .era-marker i { background: var(--era-color, var(--up)); box-shadow: 0 0 0 4px var(--era-glow, var(--up-soft)); }
.era-date { font-size: 11.5px; color: var(--text-muted); }
.era-title { font-size: 13.5px; color: var(--ink); }
.era-band { font-size: 11.5px; color: var(--text-muted); }
.era-detail-bar {
  margin: 4px 26px 22px; padding: 13px 18px; border-radius: var(--radius-md);
  background: var(--seg-bg); font-size: 12.5px; color: var(--text);
  display: flex; align-items: center; flex-wrap: wrap; gap: 8px 10px;
}
.era-detail-bar.era-pop { animation: eraCalloutPop 220ms var(--ease-out) both; }
@keyframes eraCalloutPop { from { opacity: 0; transform: translate3d(0, 5px, 0); } to { opacity: 1; transform: translate3d(0, 0, 0); } }
.era-legacy { opacity: 0.72; }
.era-row-legacy td { opacity: 0.76; }

/* Clickable Stock Symbols & Apple Liquid Glass K-Line Modal */
.stock-link {
  text-align: left; display: inline-flex; flex-direction: column; align-items: flex-start;
  border-radius: 8px; transition: color 140ms ease, background-color 140ms ease;
}
.tbl-stock-btn { padding: 3px 6px; margin: -3px -6px; }
.exec-stock-btn { padding: 2px 7px; margin: -2px -4px; flex-direction: row; align-items: center; }
.review-row-btn { width: 100%; text-align: left; display: flex; flex-direction: column; gap: 3px; padding: 10px 8px; border-bottom: 1px solid var(--hairline-soft); background: transparent; color: var(--text); cursor: pointer; transition: background-color 140ms ease; border-radius: 8px; }
.review-row-main { width: 100%; display: flex; align-items: center; gap: 10px; }
.review-summary-hint { font-size: 12px; overflow-wrap: anywhere; white-space: normal; max-width: 100%; }
.review-row-btn:hover { background: var(--surface-active); }
.review-row-btn .digest-title { flex: 1 1 auto; min-width: 0; white-space: normal; overflow-wrap: anywhere; font-weight: 500; }
.review-modal-backdrop { position: fixed; inset: 0; z-index: 125; display: grid; place-items: center; padding: 24px; background: rgba(4, 6, 10, 0.72); }
:root[data-theme="light"] .review-modal-backdrop { background: rgba(15, 23, 42, 0.36); }
.review-modal { width: min(820px, 100%); max-height: min(86vh, 760px); overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain; border-radius: 22px; padding: 24px 28px; display: flex; flex-direction: column; gap: 14px; background: #11151E; color: var(--ink); border: 1px solid var(--surface-border-hover); box-shadow: var(--elevation-pop); }
:root[data-theme="light"] .review-modal { background: #FFFFFF; }
.rm-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; border-bottom: 1px solid var(--hairline); padding-bottom: 12px; }
.rm-head h2 { margin: 4px 0 0; font-size: 19px; line-height: 1.35; }
/* CHANGED: typography shared by playbooks and reviews. */
.md-body { min-width: 0; overflow-wrap: anywhere; font-size: 13.5px; line-height: 1.65; color: var(--text); }
.md-body > * { margin: 0 0 .85em; }
.md-body > :last-child { margin-bottom: 0; }
.md-body :is(h1, h2, h3, h4) { color: var(--ink); line-height: 1.35; margin: 1em 0 .45em; }
.md-body > :first-child { margin-top: 0; }
.md-body h1 { font-size: 1.42em; }
.md-body h2 { font-size: 1.24em; }
.md-body h3 { font-size: 1.12em; }
.md-body h4 { font-size: 1em; }
.md-body strong { color: var(--ink); }
.md-body :is(ul, ol) { padding-inline-start: 1.5em; }
.md-body li + li { margin-top: .2em; }
.md-body blockquote { border-inline-start: 1px solid var(--hairline); padding-inline-start: .85em; }
.md-body hr { border: 0; border-top: 1px solid var(--hairline); }
.md-body code { font-size: .92em; padding: .12em .3em; border-radius: 4px; background: var(--seg-bg); }
.md-body pre { white-space: pre-wrap; padding: .65em .8em; border-radius: 8px; background: var(--seg-bg); }
.md-body pre code { padding: 0; background: transparent; }
.md-body table { width: 100%; table-layout: fixed; border-collapse: collapse; }
.md-body :is(th, td) { position: static; padding: .36em .55em; border: 1px solid var(--hairline); white-space: normal; vertical-align: top; }
.md-body th { background: var(--seg-bg); color: var(--ink); }
.pb-read { align-self: flex-start; }
.pb-tabs { display: flex; flex-wrap: wrap; gap: 8px; padding: 14px 26px 4px; }
.pb-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 16px; padding: 14px 26px 24px; }
.pb-card, .pb-weekend-box { background: var(--surface-2); border: 1px solid var(--hairline); border-radius: var(--radius-lg); padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; min-height: 0; max-height: 380px; overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain; }
.pb-wk-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--hairline-soft); padding-bottom: 8px; }
.pb-wk-title { font-size: 13.5px; font-weight: 600; color: var(--ink); }
@media (max-width: 900px) { .pb-grid { grid-template-columns: minmax(0, 1fr); } } /* CHANGED */
.stock-modal-backdrop {
  position: fixed; inset: 0; z-index: 120; display: grid; place-items: center; padding: 24px;
  background: rgba(4, 6, 10, 0.56); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  opacity: 1; transition: opacity 220ms var(--ease-out);
}
:root[data-theme="light"] .stock-modal-backdrop { background: rgba(15, 23, 42, 0.26); }
.stock-modal-backdrop.entering, .stock-modal-backdrop.closing { opacity: 0; }
.stock-modal {
  width: min(920px, 100%); max-height: min(90vh, 840px); overflow-y: auto;
  border-radius: 24px; padding: 24px 26px 26px; display: flex; flex-direction: column; gap: 18px;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  transform: translate3d(0, 0, 0) scale(1);
  transition: transform 240ms var(--ease-out), opacity 220ms var(--ease-out);
}
.stock-modal-backdrop.entering .stock-modal, .stock-modal-backdrop.closing .stock-modal {
  transform: translate3d(0, 14px, 0) scale(0.975); opacity: 0;
}
.sm-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
.sm-id { display: flex; flex-direction: column; gap: 6px; }
.sm-title-row { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.sm-title-row h2 { margin: 0; font-size: 21px; font-weight: 600; color: var(--ink); letter-spacing: -0.02em; }
.sm-code { font-size: 12.5px; color: var(--text); padding: 2.5px 9px; border-radius: 9999px; background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft); }
.sm-board { font-size: 11px; color: var(--text-muted); padding: 2px 8px; border-radius: 9999px; background: var(--seg-bg); }
.sm-price-row { display: flex; align-items: baseline; gap: 11px; flex-wrap: wrap; }
.sm-price { font-size: 30px; font-weight: 600; letter-spacing: -0.035em; color: var(--ink); line-height: 1.08; }
.sm-pct { font-size: 14px; font-weight: 600; padding: 3px 10px; border-radius: 9999px; background: var(--seg-bg); }
.sm-pct.gain { background: var(--up-soft); color: var(--rise); box-shadow: inset 0 0 0 1px var(--up-ring); }
.sm-pct.loss { background: var(--down-soft); color: var(--fall); box-shadow: inset 0 0 0 1px var(--down-ring); }
.sm-date { font-size: 12px; }
.sm-head-right { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; max-width: 100%; }
.sm-ktag { font-size: 11.5px; color: var(--text-muted); padding: 5px 11px; border-radius: 9999px; background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft); }
.sm-reset-btn {
  font-size: 11.5px; color: var(--text); padding: 5px 11px; border-radius: 9999px;
  background: var(--seg-bg); box-shadow: var(--seg-rim);
  transition: background-color 150ms ease, color 150ms ease, opacity 150ms ease, transform 120ms var(--ease-out);
}
.sm-reset-btn:active { transform: scale(0.97); }
.sm-reset-btn.is-default { color: var(--text-muted); opacity: 0.72; }
.sm-close {
  width: 34px; height: 34px; border-radius: 9999px; display: grid; place-items: center;
  background: var(--seg-bg); color: var(--text); box-shadow: var(--seg-rim);
  transition: background-color 150ms ease, color 150ms ease, transform 120ms var(--ease-out);
}
.sm-close:active { transform: scale(0.95); }
.sm-quotes {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px;
  padding: 13px 16px; border-radius: var(--radius-md); background: var(--seg-bg);
  box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.sm-q { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; }
.sm-q strong { font-size: 13.5px; font-weight: 600; color: var(--ink); }
.sm-chart-card {
  border-radius: var(--radius-lg); padding: 14px 16px 12px;
  background: var(--surface-2); box-shadow: inset 0 0 0 1px var(--hairline-soft);
}
.sm-chart-bar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; font-size: 11.5px; }
.sm-ma-legend { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 8px; color: var(--text-muted); }
.sm-ma-toggle {
  display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; color: var(--text-muted);
  padding: 3px 9px; border-radius: 9999px; background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline-soft);
  opacity: 0.48; transition: opacity 150ms ease, background-color 150ms ease;
}
.sm-ma-toggle.active { opacity: 1; color: var(--text); }
.sm-ma-toggle strong { color: var(--ink); font-weight: 600; }
.sm-ma-dot { width: 10px; height: 2.5px; border-radius: 9999px; display: inline-block; }
.sm-ma-dot.ma5 { background: var(--series-bench); }
.sm-ma-dot.ma10 { background: var(--ma10); }
.sm-ma-dot.ma20 { background: var(--series-c2); }
.k-ma.off { opacity: 0; }
.sm-kline-wrap { position: relative; width: 100%; }
.sm-kline-svg { width: 100%; height: auto; display: block; cursor: crosshair; touch-action: none; user-select: none; }
.sm-kline-svg.dragging { cursor: grabbing; }
.k-grid { stroke: var(--hairline-soft); stroke-width: 1; }
.k-sep { stroke: var(--hairline); stroke-width: 1; stroke-dasharray: 3 4; }
.k-wick { stroke-width: 1.25; stroke-linecap: round; }
.k-wick.up, .k-body.up { stroke: var(--rise); fill: var(--rise); }
.k-wick.dn, .k-body.dn { stroke: var(--fall); fill: var(--fall); }
.k-vol.up { fill: var(--rise); opacity: 0.36; }
.k-vol.dn { fill: var(--fall); opacity: 0.36; }
.k-ma { fill: none; stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; pointer-events: none; }
.k-ma5 { stroke: var(--series-bench); opacity: 0.9; }
.k-ma10 { stroke: var(--ma10); opacity: 0.92; }
.k-ma20 { stroke: var(--series-c2); opacity: 0.9; }
.k-cross { stroke: var(--hairline-strong); stroke-width: 1; stroke-dasharray: 3 3; pointer-events: none; }
.k-axis { fill: var(--text-faint); font-size: 10.5px; font-variant-numeric: tabular-nums lining-nums; }
.sm-tooltip { min-width: 224px; }
.sm-lower-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.sm-subcard {
  border-radius: var(--radius-md); padding: 14px 16px; background: var(--surface-2);
  box-shadow: inset 0 0 0 1px var(--hairline-soft); display: flex; flex-direction: column; gap: 10px;
}
.sm-subhead { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; color: var(--ink); padding-bottom: 8px; border-bottom: 1px solid var(--hairline-soft); }
.sm-list { display: flex; flex-direction: column; gap: 8px; flex: 1 1 auto; min-height: 0; max-height: 260px; overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain; }
.sm-hold-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12.5px; padding: 7px 0; border-bottom: 1px solid var(--hairline-soft); }
.sm-hold-row:last-child { border-bottom: 0; padding-bottom: 0; }
.sm-hold-left, .sm-hold-right { display: flex; flex-direction: column; gap: 2px; }
.sm-hold-right { align-items: flex-end; text-align: right; }
.sm-note-item { display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; padding: 7px 0; border-bottom: 1px solid var(--hairline-soft); overflow-wrap: anywhere; white-space: normal; }
.sm-note-item:last-child { border-bottom: 0; padding-bottom: 0; }
.sm-note-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11px; }
.sm-empty { color: var(--text-muted); font-size: 12.5px; padding: 8px 0; line-height: 1.5; }

/* Apple Liquid Glass Search Results & Copy Toast */
.cmd-list { max-height: 340px; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 2px; }
.cmd-group-lbl { font-size: 11px; color: var(--text-faint); padding: 7px 10px 4px; font-weight: 500; }
.cmd-item {
  width: 100%; display: flex; justify-content: space-between; align-items: center; gap: 12px;
  padding: 9px 12px; border-radius: 12px; text-align: left; font-size: 13px; color: var(--text);
  transition: background-color 120ms ease, color 120ms ease;
}
.cmd-item.selected { background: var(--surface-active); color: var(--ink); }
.cmd-item-left { display: inline-flex; align-items: center; gap: 9px; min-width: 0; }
.cmd-item-left strong { color: var(--ink); font-weight: 600; }
.cmd-item-sub { font-size: 11.5px; color: var(--text-muted); }
.cmd-foot {
  display: flex; justify-content: space-between; align-items: center; padding: 10px 18px;
  border-top: 1px solid var(--hairline-soft); font-size: 11px;
}
.glass-toast {
  position: fixed; left: 50%; bottom: 28px; z-index: 150;
  display: inline-flex; align-items: center; gap: 8px; padding: 10px 18px; border-radius: 9999px;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop); color: var(--ink); font-size: 13px; font-weight: 500;
  transform: translate3d(-50%, 0, 0) scale(1); opacity: 1;
  transition: transform 280ms var(--ease-out), opacity 220ms var(--ease-out);
}
.glass-toast.entering, .glass-toast.closing { transform: translate3d(-50%, 14px, 0) scale(0.96); opacity: 0; }
.glass-toast::before { content: "✓"; font-size: 12px; font-weight: 700; color: var(--ink); }

/* Pointer-Gated Hover Interactions */
@media (hover: hover) and (pointer: fine) {
  .surface:hover { border-color: var(--surface-border-hover); }
  .ticker-item:hover { background-color: var(--ticker-pill-hover); color: var(--ink); }
  .tab-btn:not([aria-selected="true"]):hover, .seg-mini-btn:not(.active):hover { color: var(--ink); }
  .pulse-trigger:hover, .icon-btn:hover, .btn-subtle:hover, .copy-inline:not(.copied):hover, .filter-chip:not(.active):hover, .legend-pill:not(.active):hover, .hero-legend-pill:not(.focused):hover, .sm-close:hover, .sm-reset-btn:hover, .step-btn:hover, .live-status:hover, .sky-zbtn:hover, .date-pick-btn:not(.active):not(:disabled):hover, .cal-nav-btn:hover, .cal-quick-btn:not(.active):not(:disabled):hover, .pulse-hist-row:hover {
    background-color: var(--surface-active); color: var(--ink);
  }
  .shadow-chart-pane:not([data-shadow-focus="ALL"]) .legend-pill:not(.active):hover { opacity: 1; }
  .cal-day:not(:disabled):not(.selected):hover { background-color: var(--surface-active); }
  .nav-search-btn:hover { color: var(--ink); }
  .nav-search-wrap:not(.expanded) .nav-search-shell:hover { background-color: var(--surface-active); }
  .sort-th-btn:hover { color: var(--ink); }
  .stock-link:hover { background-color: var(--surface-active); }
  .stock-link:hover .code-text { text-decoration: underline; text-underline-offset: 3px; }
  .ledger-stage[data-mode="3d"] .ltile:hover .sky-top {
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.34); filter: brightness(1.14);
  }
  .band-wrap:hover .band-dot { transform: translate(-50%, -50%) scale(1.18); }
  .band-wrap:hover .band-readout { opacity: 1; transform: translate3d(-50%, 0, 0); }
  .strat-row:not(.active):hover, .era-node:not(.active):hover, .cctv-card:hover { background-color: var(--row-hover); }
  button.micro-bot-row:not(.focused):hover { background-color: var(--surface-active); }
  .data-table tbody tr:not([data-empty]):hover td { background-color: var(--row-hover); }
}

/* Responsive Breakpoints */
@media (max-width: 1280px) {
  .nav-bar { padding-inline: 20px; } /* CHANGED */
  .nav-search-wrap.expanded { width: 220px; }
  .page-main { padding-inline: 20px; }
  .explorer-grid { grid-template-columns: 1fr; }
  .strat-rail { height: auto; }
  .holdings-pane { height: 520px; }
  .strat-list { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; max-height: 220px; overflow-y: auto; }
  .strat-row { border-bottom: 0; }
  .cctv-grid { grid-template-columns: 1fr; max-height: 420px; }
  .cctv-card:nth-child(3n+1)::before { display: block; }
  .cctv-card:first-child::before { display: none; }
  .cctv-card + .cctv-card::before { left: 16px; right: 16px; top: 0; bottom: auto; width: auto; height: 1px; }
  .sky-body.has-detail, .ledger-matrix-body.has-detail { grid-template-columns: 1fr; padding-right: 0; }
  .skyline-stage { height: 190px; padding: 8px 14px; }
  .skyline-stage[data-mode="3d"] { height: 312px; padding: 10px 14px; }
  .glass-inspector { margin: 0 18px 18px; }
  .timeline-rail { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (min-width: 1024px) and (max-width: 1366px) { /* CHANGED */
  .nav-inner { grid-template-columns: max-content auto max-content; justify-content: space-between; }
}
@media (min-width: 1024px) and (max-width: 1500px) { /* CHANGED */
  .tab-btn { padding-inline: clamp(11px, 1.05vw, 14px); }
  .pulse-trigger, .icon-btn { padding-inline: 10px; }
  .pulse-pill-content { gap: 6px; }
  .pulse-trig-bd { font-size: 11.5px; }
}
@media (min-width: 1024px) and (max-width: 1200px) { /* CHANGED */
  .live-time, .pulse-sep, .pulse-bd-stack { display: none; }
  .live-status, .pulse-trigger, .icon-btn { padding-inline: 9px; font-size: 12px; }
  .pulse-pill-content, .icon-btn { gap: 5px; }
  .nav-actions { transition: min-width 480ms var(--ease-apple); }
  .nav-inner.search-open .nav-actions { min-width: 304px; }
}
@media (max-width: 950px) { /* CHANGED */
  .hero-grid { grid-template-columns: minmax(0, 1fr); }
  .command-rail { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); }
}
@media (min-width: 951px) and (max-width: 1100px) { /* CHANGED */
  .micro-bot-row { gap: 5px; }
  .micro-bot-name { white-space: normal; overflow-wrap: anywhere; }
  .hkpi-arc { gap: 5px; }
  .hkpi-arc .progress-arc { width: 30px; height: 30px; }
}
@media (width < 1024px) { /* CHANGED */
  .nav-bar { padding: 10px 16px 4px; }
  .nav-inner { height: auto; grid-template-columns: minmax(0, 1fr) auto; padding: 10px 16px; gap: 10px; border-radius: 20px; }
  .nav-brand { grid-row: 1; grid-column: 1; }
  .nav-actions { grid-row: 1; grid-column: 2; gap: 8px; }
  .nav-tabs { grid-row: 2; grid-column: 1 / -1; justify-self: center; max-width: 100%; overflow-x: auto; scrollbar-width: none; }
  .nav-tabs::-webkit-scrollbar { display: none; }
  .live-time { display: none; } /* CHANGED */
  .tab-btn { padding-inline: 13px; font-size: 12.5px; } /* CHANGED */
}
@media (width: 1024px) { .nav-bar { padding-inline: 18px; } } /* CHANGED */
@media (max-width: 1024px) {
  .page-main { padding: 16px 18px 44px; }
  .intel-grid, .digest-split { grid-template-columns: minmax(0, 1fr); }
  .digest-divider { width: auto; height: 1px; margin: 2px 0; }
  .digest-col, .intel-panel { min-width: 0; min-height: 0; }
  .strat-list { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .skyline-stage { height: 168px; padding: 6px 10px; }
  .skyline-stage[data-mode="3d"] { height: 280px; padding: 8px 10px; }
}
@media (max-width: 1359px) {
  .nav-bar.scrolled .nav-inner {
    background-color: rgba(14, 15, 18, 0.94); background-image: none;
    -webkit-backdrop-filter: saturate(180%) blur(20px); backdrop-filter: saturate(180%) blur(20px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16), 0 12px 32px rgba(0, 0, 0, 0.56);
  }
  :root[data-theme="light"] .nav-bar.scrolled .nav-inner {
    background-color: rgba(255, 255, 255, 0.94); background-image: none;
    border-bottom: 1px solid rgba(15, 23, 42, 0.14);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.98), 0 10px 30px rgba(15, 23, 42, 0.11), 0 1px 3px rgba(15, 23, 42, 0.05);
  }
}
@media (max-width: 768px) {
  .nav-bar { padding: calc(8px + env(safe-area-inset-top, 0px)) 12px 6px; }
  .nav-bar.scrolled {
    background: linear-gradient(180deg, rgba(5, 6, 8, 0.94) 0%, rgba(5, 6, 8, 0.78) 68%, transparent 100%);
  }
  :root[data-theme="light"] .nav-bar.scrolled {
    background: linear-gradient(180deg, rgba(245, 245, 247, 0.94) 0%, rgba(245, 245, 247, 0.78) 68%, transparent 100%);
  }
  .nav-inner {
    background-color: rgba(14, 15, 18, 0.94); background-image: none;
    -webkit-backdrop-filter: saturate(180%) blur(20px); backdrop-filter: saturate(180%) blur(20px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
  }
  :root[data-theme="light"] .nav-inner {
    background-color: rgba(255, 255, 255, 0.94); background-image: none;
    border-bottom: 1px solid rgba(15, 23, 42, 0.10);
  }
  .table-wrap, .holdings-scroll { -webkit-overflow-scrolling: touch; }
  .cctv-grid, .digest-scroll, .digest-wrap, .intel-panel > .table-wrap { max-height: 420px; }
  .rationale-card {
    position: sticky; left: 0; width: min(100%, calc(100vw - 56px));
    grid-template-columns: 1fr; gap: 14px; padding: 14px;
  }
  .rationale-fees-zone { padding-left: 0; border-left: 0; padding-top: 12px; border-top: 1px solid var(--hairline-soft); }
}
@media (max-width: 680px) {
  .ticker-strip { height: 44px; padding-top: 4px; }
  .ticker-item { height: 30px; padding: 0 12px; font-size: 12.5px; }
  .nav-search-wrap { width: 34px; min-width: 34px; height: 34px; }
  .nav-search-shell { height: 34px; }
  .nav-search-btn { width: 32px; height: 32px; }
  .nav-search-wrap.expanded { width: min(214px, calc(100vw - 166px)); }
  .nav-inner:has(.nav-search-wrap.expanded) .brand-name { display: none; }
  .search-esc-hint { display: none; }
  .cmd-dropdown { right: -96px; left: auto; width: calc(100vw - 24px); max-width: 406px; transform-origin: top center; }
  .sky-win-badge { display: none; }
  .sm-quotes { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; padding: 12px; }
  .sm-lower-grid { grid-template-columns: 1fr; }
  .stock-modal-backdrop, .review-modal-backdrop { padding: 12px; }
  .stock-modal, .review-modal { width: 100%; max-width: calc(100vw - 24px); max-height: 85dvh; overflow-y: auto; padding: 16px; border-radius: 20px; }
  .sm-close { width: 38px; height: 38px; flex: none; }
  .sm-ktag { max-width: 100%; font-size: 11px; }
  .sm-price { font-size: 26px; }
  .rm-head h2 { font-size: 16.5px; }
  .pulse-popover { width: auto; max-width: none; max-height: calc(100dvh - 110px); overflow-y: auto; padding: 16px; border-radius: 20px; }
  .pop-head, .pop-breadth-meta, .pop-foot-ingest { flex-wrap: wrap; gap: 4px 10px; }
  .pop-indices { grid-template-columns: 1fr; gap: 8px; }
  .session-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .date-popover { position: fixed; left: 12px; right: 12px; width: auto; max-width: 360px; margin: 0 auto; max-height: 82dvh; overflow-y: auto; transform-origin: top center; }
  .nav-bar { padding: calc(8px + env(safe-area-inset-top, 0px)) 12px 6px; }
  .nav-inner { padding: 10px 12px; gap: 9px; }
  .brand-mark { width: 30px; height: 30px; border-radius: 9px; }
  .pulse-trigger, .icon-btn { width: 34px; min-width: 34px; height: 34px; padding: 0; gap: 0; }
  .pulse-pill-content, .theme-text { display: none; }
  .pulse-ring-content { opacity: 1; transform: none; }
  .breadth-ring-svg { width: 26px; height: 26px; }
  .ledger-matrix-body.has-detail { grid-template-columns: minmax(0, 1fr); padding: 0 16px 16px; gap: 14px; }
  .ledger-left-pane { padding: 14px 0 4px; }
  .ledger-stage { --sky-w: 28px; --sky-gap: 7px; overflow-x: auto; -webkit-overflow-scrolling: touch; min-height: 170px; padding: 12px; }
  .ledger-stage[data-mode="3d"] { --sky-w: 22px; --sky-gap: 6px; min-height: 220px; padding: 32px 10px 20px; }
  .glass-inspector { margin: 0; padding: 16px; }
  .insp-hero-row { grid-template-columns: 1fr; gap: 10px; }
  .nav-tabs { justify-self: stretch; width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 2px; overflow-x: auto; -webkit-overflow-scrolling: touch; scrollbar-width: none; height: auto; padding: 3px; }
  .nav-tabs::-webkit-scrollbar { display: none; }
  .nav-tab-pill { display: none; }
  .tab-btn { flex: 1 0 auto; height: 32px; padding: 0 9px; font-size: 11.5px; }
  .tab-btn[aria-selected="true"], .tab-btn[aria-selected="true"]:hover, .tab-btn[aria-selected="true"]:focus-visible {
    background: var(--seg-active-bg); color: var(--seg-active-ink); font-weight: 600;
  }
  .live-status, .nav-vsep { display: none; }
  .page-main { padding: 14px 12px 40px; }
  .surface { border-radius: 20px; }
  .portfolio-stage { padding: 18px 16px; }
  .hero-equity { font-size: clamp(32px, 9vw, 42px); }
  .hero-chart-box { min-height: 110px; margin: 14px 0 12px; }
  .kpi-strip { padding: 16px; }
  .exec-head { padding: 10px 16px; }
  .exec-grid { padding: 14px 16px; }
  .strip-val { font-size: clamp(18px, 4.8vw, 22px); overflow-wrap: anywhere; }
  .hkpi-val { font-size: 18.5px; }
  .hero-kpis, .kpi-strip.cols-4, .kpi-strip.cols-3, .ablation-strip, .exec-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 16px; }
  .hkpi + .hkpi, .strip-item + .strip-item, .ablation-col + .ablation-col, .exec-metric + .exec-metric { border-left: 0; padding-left: 0; }
  .exec-metric { padding-right: 0; }
  .command-rail { grid-template-columns: 1fr; }
  .strat-list { grid-template-columns: 1fr; max-height: 240px; overflow-y: auto; }
  .holdings-pane { height: auto; max-height: 540px; }
  .panel-head, .panel-head.compact { padding: 14px 16px 12px; }
  .date-switcher .seg-mini-btn { padding: 0 9px; font-size: 11px; }
  .date-switcher .ds-pick-btn { max-width: 126px; font-size: 11px; padding: 0 8px; gap: 4px; }
  .exec-list, .micro-equity-row, .hurdle-box, .micro-envelope-box, .digest-split, .digest-wrap, .flag-list, .pb-tabs, .pb-grid { padding-inline: 16px; }
  .micro-panel .panel-head.compact { padding: 14px 16px 12px; }
  .micro-sub-block { margin: 11px 16px 0; }
  .micro-bot-row { gap: 5px; padding: 6px 7px; font-size: 11px; }
  .ablation-strip { padding: 16px; }
  .review-row-main { flex-wrap: wrap; gap: 4px 8px; }
  .table-wrap, .holdings-scroll { padding: 4px 16px 14px; }
  .table-wrap .data-table td.mono:not(.wrap-cell) { white-space: nowrap; }
  .ann-stock-btn { flex-direction: column; align-items: flex-start; gap: 1px; }
  .ann-badges { flex-direction: column; align-items: flex-start; gap: 3px; }
  .ann-title-cell { min-width: 140px; }
  .holdings-table thead { clip-path: inset(50%); position: absolute; width: 1px; height: 1px; overflow: hidden; }
  .holdings-table, .holdings-table tbody { display: block; }
  .holdings-table tr { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 12px 0; border-bottom: 1px solid var(--hairline); }
  .holdings-table td { display: block; padding: 2px 0 !important; border: 0 !important; text-align: left !important; }
  .holdings-table td[data-label]::before { content: attr(data-label); display: block; font-size: 10.5px; color: var(--text-muted); margin-bottom: 2px; }
  .holdings-table .empty-cell { grid-column: 1 / -1; }
  .timeline-rail { grid-template-columns: repeat(2, minmax(0, 1fr)); padding: 14px 16px 8px; }
  .era-detail-bar { margin: 4px 16px 16px; }
  .sky-head { padding: 16px 16px 14px; gap: 12px; }
  .sky-stats { flex-wrap: wrap; gap: 12px 16px; }
  .sky-foot { padding: 12px 16px 14px; }
  .skyline-stage { height: 156px; padding: 6px 8px; }
  .skyline-stage[data-mode="3d"] { height: 240px; padding: 8px 8px; }
  .holdings-head-tools .seg-mini { display: none; }
  .chart-axis { font-size: 14px; }
}
@media (max-width: 430px) {
  .tab-btn { padding: 0 6px; font-size: 11px; }
}
/* Dual Floating Vertical Glass Side Rails (>= 1360px Scrolled Mode, Fixed 52px Pill + Crisp Floating Tooltips) + Centered Spotlight Modal */
.side-rail {
  position: fixed; top: 50%; z-index: 44; width: 52px; padding: 7px 0; border-radius: 9999px;
  display: flex; flex-direction: column; align-items: center; gap: 6px; overflow: visible;
  background: var(--glass-nav); backdrop-filter: blur(28px) saturate(190%); -webkit-backdrop-filter: blur(28px) saturate(190%);
  box-shadow: var(--elevation-nav); opacity: 0; pointer-events: none;
  transition: transform 420ms var(--ease-morph), opacity 300ms var(--ease-morph), background-color 220ms ease, box-shadow 220ms ease;
}
.side-rail:hover, .side-rail:focus-within { z-index: 50; }
.side-rail-left { left: 22px; transform: translate3d(-24px, -50%, 0); }
.side-rail-right { right: 22px; transform: translate3d(24px, -50%, 0); }
.rail-active-pill {
  position: absolute; left: 7px; top: 7px; width: 38px; height: 38px; border-radius: 9999px;
  background: var(--seg-active-bg); pointer-events: none; z-index: 0;
  transition: transform 280ms var(--ease-morph);
}
.side-rail.no-anim .rail-active-pill { transition: none !important; }
.rail-btn {
  position: relative; z-index: 1; width: 38px; height: 38px; border-radius: 9999px;
  display: grid; place-items: center; color: var(--text-muted);
  transition: color 160ms ease, background-color 160ms ease, box-shadow 160ms ease, transform 120ms var(--ease-out);
}
.rail-btn:active { transform: scale(0.94); }
.rail-ico {
  width: 20px; height: 20px; display: grid; place-items: center;
  transition: transform 180ms var(--ease-morph);
}
.rail-btn:not([aria-selected="true"]):hover, .rail-btn:not([aria-selected="true"]):focus-visible {
  z-index: 3; color: var(--ink); background-color: var(--surface-active);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22);
}
.rail-btn[aria-selected="true"], .rail-btn[aria-selected="true"]:hover, .rail-btn[aria-selected="true"]:focus-visible {
  color: var(--seg-active-ink); background: transparent; box-shadow: none;
}
.rail-btn:not(.rail-breadth-orb):not(.rail-top-orb):hover .rail-ico, .rail-btn:not(.rail-breadth-orb):not(.rail-top-orb):focus-visible .rail-ico { transform: scale(1.12); }
.rail-breadth-orb .rail-ico, .rail-top-orb .rail-ico { width: 34px; height: 34px; }
.rail-breadth-orb .breadth-ring-svg { width: 34px; height: 34px; }
.rail-top-orb { overflow: visible; }
.rail-top-ring {
  position: absolute; left: 50%; top: 50%; width: 34px; height: 34px;
  pointer-events: none; transform: translate(-50%, -50%);
}
.rail-top-track { fill: none; stroke: var(--track); stroke-width: 2.8; }
.rail-top-arc {
  fill: none; stroke: var(--ink); stroke-width: 2.8;
  stroke-linecap: round; opacity: 0.92;
}
.rail-top-orb:hover .rail-top-arc, .rail-top-orb:focus-visible .rail-top-arc { opacity: 1; }
.rail-tip {
  position: absolute; top: 50%; left: calc(100% + 12px);
  padding: 6px 12px; border-radius: 9999px; white-space: nowrap;
  font-size: 12px; font-weight: 500; line-height: 1.25; color: var(--ink);
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  opacity: 0; pointer-events: none; z-index: 4;
  transform: translate3d(-6px, -50%, 0);
  transition: opacity 160ms var(--ease-morph), transform 160ms var(--ease-morph);
}
.side-rail-right .rail-tip { left: auto; right: calc(100% + 12px); transform: translate3d(6px, -50%, 0); }
.rail-btn:hover .rail-tip, .rail-btn:focus-visible .rail-tip {
  opacity: 1; transform: translate3d(0, -50%, 0);
}
.spot-backdrop {
  position: fixed; inset: 0; z-index: 120; display: grid; place-items: start center;
  padding-top: min(17vh, 140px); background: rgba(5, 6, 8, 0.56);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  opacity: 1; transition: opacity 220ms var(--ease-out);
}
.spot-backdrop.entering, .spot-backdrop.closing { opacity: 0; }
.spot-modal {
  width: min(580px, calc(100vw - 32px)); border-radius: 22px; overflow: hidden;
  background: var(--glass-pop); border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  transform: translate3d(0, 0, 0) scale(1); transition: transform 240ms var(--ease-out), opacity 200ms ease-out;
}
.spot-backdrop.entering .spot-modal, .spot-backdrop.closing .spot-modal { transform: translate3d(0, -8px, 0) scale(0.96); }
.spot-bar { display: flex; align-items: center; gap: 10px; padding: 14px 18px; border-bottom: 1px solid var(--hairline); color: var(--text-muted); }
.spot-input {
  flex: 1; min-width: 0; border: 0; background: transparent; color: var(--ink); font: inherit; font-size: 14.5px; outline: none;
  caret-color: rgba(255, 255, 255, 0.62);
}
:root[data-theme="light"] .spot-input { caret-color: rgba(29, 29, 31, 0.52); }
.spot-input::placeholder { color: var(--text); opacity: 0.48; }
.spot-esc {
  font-size: 10.5px; padding: 3px 8px; border-radius: 7px; background: var(--seg-bg); color: var(--text-muted);
  box-shadow: inset 0 0 0 1px var(--hairline); cursor: pointer;
}
.spot-list { max-height: min(380px, 54vh); overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 2px; }
.glossary-trig {
  appearance: none; background: none; border: 0; padding: 0; margin: 0; font: inherit; color: inherit;
  display: inline-flex; align-items: center; gap: 4px; cursor: help; vertical-align: baseline; text-align: inherit;
}
.glossary-lbl { border-bottom: 1px dotted var(--text-muted); transition: border-color 150ms ease, color 150ms ease; }
.glossary-q {
  display: inline-grid; place-items: center; width: 14px; height: 14px; border-radius: 9999px;
  font-size: 9.5px; font-weight: 600; line-height: 1; color: var(--text-muted);
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline); flex-shrink: 0;
  transition: color 150ms ease, background-color 150ms ease, box-shadow 150ms ease;
}
.glossary-trig:hover .glossary-lbl, .glossary-trig:focus-visible .glossary-lbl { color: var(--ink); border-bottom-color: var(--ink); }
.glossary-trig:hover .glossary-q, .glossary-trig:focus-visible .glossary-q { color: var(--ink); box-shadow: inset 0 0 0 1px var(--surface-border-hover); }
.glossary-open-btn {
  appearance: none; font: inherit; font-size: 11.5px; font-weight: 500; color: var(--text);
  padding: 5px 11px; border-radius: 9999px; border: 0; cursor: pointer;
  background: var(--seg-bg); box-shadow: inset 0 0 0 1px var(--hairline);
  transition: background-color 150ms ease, color 150ms ease, box-shadow 150ms ease;
}
.glossary-open-btn:hover, .glossary-open-btn:focus-visible { color: var(--ink); box-shadow: inset 0 0 0 1px var(--surface-border-hover); }
.glossary-nav-btn { width: auto; padding-inline: 10px; gap: 6px; white-space: nowrap; }
.glossary-popover {
  position: fixed; z-index: 145; width: min(340px, calc(100vw - 24px));
  max-height: calc(100vh - 24px); overflow-y: auto; box-sizing: border-box;
  padding: 14px 16px; border-radius: 16px;
  background: var(--glass-pop); color: var(--ink);
  border: 1px solid var(--glass-pop-border); box-shadow: var(--elevation-pop);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
}
.gp-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--hairline-soft); }
.gp-title { font-size: 13px; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
.gp-close {
  appearance: none; background: var(--seg-bg); border: 0; width: 22px; height: 22px; border-radius: 9999px;
  color: var(--text-muted); font-size: 14px; line-height: 1; cursor: pointer; display: grid; place-items: center;
}
.gp-close:hover { color: var(--ink); }
.gp-dl { margin: 10px 0 0; display: flex; flex-direction: column; gap: 8px; }
.gp-row { display: flex; flex-direction: column; gap: 2px; }
.gp-row dt { font-size: 10.5px; font-weight: 600; color: var(--text-muted); letter-spacing: 0.02em; }
.gp-row dd { margin: 0; font-size: 12px; line-height: 1.5; color: var(--text); }
.glossary-modal-backdrop {
  position: fixed; inset: 0; z-index: 130; display: grid; place-items: center; padding: 24px;
  background: rgba(4, 6, 10, 0.72); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
}
:root[data-theme="light"] .glossary-modal-backdrop { background: rgba(15, 23, 42, 0.36); }
.glossary-modal {
  width: min(920px, 100%); max-height: min(88vh, 800px); max-height: min(88dvh, 800px); overflow: hidden;
  border-radius: 22px; padding: 0; display: flex; flex-direction: column;
  background: #11151E; color: var(--ink); border: 1px solid var(--surface-border-hover); box-shadow: var(--elevation-pop);
}
:root[data-theme="light"] .glossary-modal { background: #FFFFFF; }
.glossary-modal .rm-head { flex: 0 0 auto; padding: 22px 28px 14px; }
.glossary-modal .rm-head > div { min-width: 0; }
.glossary-modal .rm-head h2 { overflow-wrap: anywhere; }
.gm-body {
  flex: 1 1 auto; min-height: 0; overflow-y: auto; overflow-x: hidden; -webkit-overflow-scrolling: touch;
  overscroll-behavior: contain; display: flex; flex-direction: column; gap: 20px; padding: 18px 28px 24px;
  scrollbar-width: thin; scrollbar-color: var(--surface-border-hover) transparent;
}
.gm-body::-webkit-scrollbar { display: block; width: 8px; height: 8px; }
.gm-body::-webkit-scrollbar-thumb { background: var(--surface-border-hover); border-radius: 9999px; }
.gm-body::-webkit-scrollbar-track { background: transparent; }
.gm-body:focus:not(:focus-visible) { outline: none; }
.gm-section { display: flex; flex-direction: column; gap: 10px; }
.gm-sec-title { margin: 0; font-size: 13px; font-weight: 600; color: var(--ink); letter-spacing: 0.01em; padding-bottom: 6px; border-bottom: 1px solid var(--hairline); }
.gm-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(260px, 100%), 1fr)); gap: 12px; align-items: start; }
.gm-card {
  background: var(--surface-2); border: 1px solid var(--hairline); border-radius: 14px;
  padding: 13px 15px; display: flex; flex-direction: column; gap: 8px; min-width: 0;
}
.gm-card-title { font-size: 13px; font-weight: 600; color: var(--ink); overflow-wrap: anywhere; }
.gm-dl { margin: 0; display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.gm-dl dt { font-size: 10.5px; font-weight: 600; color: var(--text-muted); }
.gm-dl dd { margin: 0; font-size: 12px; line-height: 1.5; color: var(--text); overflow-wrap: anywhere; }
.gm-foot {
  flex: 0 0 auto; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px 12px;
  padding: 10px 28px 14px; border-top: 1px solid var(--hairline-soft); font-size: 11px; color: var(--text-muted);
}
.funnel-owner .soft-tag { white-space: nowrap; }
.funnel-bindings-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 10px 18px; border-top: 1px solid var(--hairline-soft); border-bottom: 1px solid var(--hairline-soft); }
.funnel-bindings-list { display: flex; flex-wrap: wrap; gap: 8px; }
@media (max-width: 720px) {
  .glossary-modal-backdrop { padding: 12px; }
  .glossary-modal { width: 100%; max-width: calc(100vw - 24px); max-height: 85vh; max-height: 85dvh; border-radius: 20px; }
  .glossary-modal .rm-head { padding: 16px 16px 12px; }
  .gm-body { padding: 14px 16px 18px; gap: 16px; }
  .gm-grid { grid-template-columns: 1fr; }
  .gm-foot { padding: 10px 16px 12px; }
}
@media (min-width: 1360px) {
  .page-main { max-width: 1580px; padding-inline: clamp(56px, 5vw, 92px); } /* CHANGED */
  body.scrolled-dock .nav-bar { transform: translateY(-120%) scale(0.96); opacity: 0; pointer-events: none; }
  body.scrolled-dock .side-rail-left,
  body.scrolled-dock .side-rail-right { opacity: 1; pointer-events: auto; transform: translate3d(0, -50%, 0); }
}
@media (min-width: 1440px) { /* CHANGED */
  .nav-bar { max-width: 1580px; padding-inline: clamp(56px, 5vw, 92px); }
}
@media (max-width: 1359px) { .side-rail { display: none !important; } }
@media (prefers-reduced-transparency: reduce) {
  :root { --glass-nav: #0D0F14; --glass-pop: #0D0F14; --glass-insp: #0D0F14; --sticky-th-bg: #0D0F14; }
  :root[data-theme="light"] { --glass-nav: #FFFFFF; --glass-pop: #FFFFFF; --glass-insp: #FFFFFF; --sticky-th-bg: #FFFFFF; }
  .nav-inner, .side-rail, .spot-backdrop, .pulse-popover, .chart-tooltip, .glass-inspector, .stock-modal, .stock-modal-backdrop, .cmd-dropdown, .date-popover, .glass-toast { backdrop-filter: none; -webkit-backdrop-filter: none; }
}
@media (prefers-reduced-motion: reduce) {
  .ambient-field, .live-dot, .live-dot::after { animation: none; }
  .ticker-track { animation: none; }
  .ticker-strip { overflow-x: auto; -webkit-mask-image: none; mask-image: none; }
  .ticker-group[aria-hidden="true"] { display: none; }
  .view-panel.entering > *, .hero-chart-pane.chart-enter, .shadow-chart-pane.chart-enter, .era-detail-bar.era-pop { animation: none; }
  .skyline-plane, .sky-top, .sky-front, .sky-left, .sky-right, .sky-base { transition-delay: 0ms !important; }
  *, *::before, *::after { transition-duration: 0.01ms !important; }
}
"""

_DASHBOARD_JS = """
(async function () {
  const root = document.documentElement;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // CHANGED: Uncompressed documents can still supply plain JSON.
  const payload = document.querySelector("#tapelock-state-json");
  let stateText = payload.textContent;
  if (payload.dataset.encoding === "gzip-base64") {
    const bytes = Uint8Array.from(atob(stateText), ch => ch.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    stateText = await new Response(stream).text();
  }
  const state = JSON.parse(stateText);
  function botDisplayLabel(track, arm) { // CHANGED
    const raw = String(arm || "");
    const code = raw.split(":").pop();
    return state.bot_labels?.[(track || "A") + ":" + raw] || smBotLabels[code.toLowerCase().replace(/-/g, "_")] || code || "未标注策略";
  }
  if (state.styles) document.querySelector("#tapelock-styles").textContent = state.styles; // CHANGED
  // CHANGED: Expand escaped display tuples before binding date and trial controls.
  function mountRows(name, renderRow) {
    const [count, columns] = state.tables[name];
    const rows = Array.from({ length: count }, (_, i) =>
      columns.map(([values, indices]) => values[indices[i]]));
    const body = document.getElementById(name + "-tbody");
    body.insertAdjacentHTML("afterbegin", rows.map(renderRow).join(""));
  }
  function renderFeeGrid(feeLabel, commTxt, stampTxt, transferTxt, divTxt) {
    return `<div class="rationale-fee-grid num">
      <div class="fee-chip"><span class="fee-k">${feeLabel}</span><strong class="fee-v">${commTxt}</strong></div>
      <div class="fee-chip"><span class="fee-k">印花税</span><strong class="fee-v">${stampTxt}</strong></div>
      <div class="fee-chip"><span class="fee-k">过户费</span><strong class="fee-v">${transferTxt}</strong></div>
      <div class="fee-chip"><span class="fee-k">红利税</span><strong class="fee-v">${divTxt}</strong></div>
    </div>`;
  }
  mountRows("blotter", ([date, status, account, track, symbol, sideClass, side, qty, price, slip, label, total, reason, meta, reject, feeLabel, commTxt, stampTxt, transferTxt, divTxt, _feesSummary, code, name]) =>
    `<tr class="date-row" data-trade-date="${date}" data-status="${status}">
      <td class="mono muted">${date}</td>
      <td><strong class="cell-primary">${account}</strong><small class="cell-sub">${track}</small></td>
      <td><button type="button" class="stock-link tbl-stock-btn" data-stock-modal="${code}" data-stock-name="${name}" data-symbol="${symbol}">${name}</button></td>
      <td><span class="dir-tag ${sideClass}">${side}</span></td>
      <td class="num tr-right">${qty}</td><td class="num tr-right">${price}</td><td class="num tr-right">${slip}</td>
      <td><span class="soft-tag">${label}</span></td>
      <td class="rationale-action-cell"><button type="button" class="rationale-toggle" aria-expanded="false"><span>理由与税费</span><span class="rationale-amt num">¥${total}</span><svg class="rationale-chev" width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg></button></td></tr>
    <tr class="rationale-subrow" hidden><td colspan="9" class="rationale-cell"><div class="rationale-card">
      <div class="rationale-zone rationale-prose-zone"><div class="rationale-zone-head"><span class="rationale-zone-title">交易理由 / 策略依据</span><span class="rationale-meta-pill mono num">${meta}</span></div><p class="rationale-prose">${reason}</p>${reject ? `<p class="rationale-reject">${reject}</p>` : ""}</div>
      <div class="rationale-zone rationale-fees-zone"><div class="rationale-zone-head"><span class="rationale-zone-title">税费明细</span><span class="rationale-fee-total num">合计 ¥${total}</span></div>${renderFeeGrid(feeLabel, commTxt, stampTxt, transferTxt, divTxt)}</div>
    </div></td></tr>`);
  mountRows("closed", ([date, net, interval, symbol, name, days, pnlClass, pnl, ret, excessClass, excess, mfe, mae, account, track, total, reason, meta, feeLabel, commTxt, stampTxt, transferTxt, divTxt]) =>
    `<tr class="date-row" data-trade-date="${date}" data-net="${net}">
      <td class="mono muted">${interval}</td>
      <td><code class="mono code-text">${symbol}</code> <span class="muted">${name}</span></td>
      <td class="num tr-right">${days}</td>
      <td class="num tr-right ${pnlClass}"><strong>${pnl}</strong><small>${ret}</small></td>
      <td class="num tr-right ${excessClass}">${excess}</td>
      <td class="num tr-right"><span class="gain">${mfe}</span> / <span class="loss">${mae}</span></td>
      <td><strong class="cell-primary">${account}</strong><small class="cell-sub">${track}</small></td>
      <td class="rationale-action-cell"><button type="button" class="rationale-toggle" aria-expanded="false"><span>归因与税费</span><span class="rationale-amt num">¥${total}</span><svg class="rationale-chev" width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg></button></td></tr>
    <tr class="rationale-subrow" hidden><td colspan="8" class="rationale-cell"><div class="rationale-card">
      <div class="rationale-zone rationale-prose-zone"><div class="rationale-zone-head"><span class="rationale-zone-title">平仓归因 / 策略依据</span><span class="rationale-meta-pill mono num">${meta}</span></div><p class="rationale-prose">${reason}</p></div>
      <div class="rationale-zone rationale-fees-zone"><div class="rationale-zone-head"><span class="rationale-zone-title">税费明细</span><span class="rationale-fee-total num">合计 ¥${total}</span></div>${renderFeeGrid(feeLabel, commTxt, stampTxt, transferTxt, divTxt)}</div>
    </div></td></tr>`);
  mountRows("trial", ([seq, id, shortId, family, mode, pnlClass, j, jWidth, dsr, dsrWidth, pbo, burned, verdictClass, verdict]) =>
    `<tr class="trial-row" data-trial-row-seq="#${seq}" tabindex="0" title="点击检视实验 #${seq} 详情">
      <td class="num muted">#${seq}</td><td><code class="mono code-text" title="${id}">${shortId}</code></td>
      <td><strong>${family}</strong></td><td><span class="soft-tag">${mode}</span></td>
      <td class="num ${pnlClass}"><div class="meter-cell"><span>${j}</span><span class="meter-track"><i class="meter-fill ${pnlClass}" style="width:${jWidth}%"></i></span></div></td>
      <td class="num"><div class="meter-cell"><span>${dsr}</span><span class="meter-track"><i class="meter-fill accent" style="width:${dsrWidth}%"></i></span></div></td>
      <td class="num tr-right">${pbo}</td>
      <td><span class="soft-tag${burned ? " burned" : ""}">${burned ? "已核销" : "未启封"}</span></td>
      <td><span class="verdict-tag ${verdictClass}">${verdict}</span></td></tr>`);
  const rawNav = state.shadow_summary && state.shadow_summary.nav_series;
  const navDates = (state.shadow_summary && state.shadow_summary.nav_dates) || [];
  if (rawNav) {
    Object.keys(rawNav).forEach(k => {
      const arr = rawNav[k];
      if (Array.isArray(arr) && arr.length && Array.isArray(arr[0])) {
        rawNav[k] = arr.map(r => {
          const dt = typeof r[0] === "number" ? (navDates[r[0]] || "") : r[0];
          const pt = { trade_date: dt };
          if (r[1] !== null && r[1] !== undefined) pt.cum_return = r[1];
          if (r[2] !== null && r[2] !== undefined) pt.net_pnl = r[2];
          if (r[3] !== null && r[3] !== undefined) pt.total_equity = r[3];
          return pt;
        });
      }
    });
  }
  const currency = new Intl.NumberFormat("zh-CN", { style: "currency", currency: "CNY", currencyDisplay: "narrowSymbol" });

  // Theme Toggle (Full Pill Normally -> Circular Ring When Search Expands + Right Side Rail Sync)
  const navInner = document.querySelector(".nav-inner");
  const themeBtn = document.querySelector("#theme-toggle");
  const railThemeBtn = document.querySelector("#rail-theme-btn");
  function applyTheme(theme) {
    root.dataset.theme = theme;
    const lbl = theme === "dark" ? "切换浅色外观" : "切换深色外观";
    const txt = themeBtn.querySelector(".theme-text");
    if (txt) txt.textContent = theme === "dark" ? "浅色" : "深色";
    themeBtn.setAttribute("aria-label", lbl);
    themeBtn.setAttribute("title", lbl);
    if (railThemeBtn) {
      railThemeBtn.setAttribute("aria-label", lbl);
      const rt = railThemeBtn.querySelector(".rail-tip");
      if (rt) rt.textContent = theme === "dark" ? "切换浅色" : "切换深色";
    }
  }
  let savedTheme;
  try { savedTheme = localStorage.getItem("tapelock_theme"); } catch {}
  applyTheme(savedTheme === "light" ? "light" : "dark");
  themeBtn.addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("tapelock_theme", next); } catch {}
    if (typeof scheduleSkyDraw === "function") scheduleSkyDraw();
  });

  // GPU Sliding Glass Pill for Segmented Controls (.seg-mini)
  const segContainers = [...document.querySelectorAll(".seg-mini")];
  function syncSegPill(container, immediate) {
    if (!container) return;
    const pill = container.querySelector(".seg-mini-pill");
    const active = container.querySelector(".seg-mini-btn.active");
    if (!pill) return;
    if (!active) { pill.style.clipPath = "inset(3px 100% 3px 3px round 9999px)"; return; }
    if (active.offsetWidth === 0) return;
    if (immediate) container.classList.add("no-anim");
    const totalW = container.offsetWidth;
    const left = active.offsetLeft;
    const right = Math.max(3, totalW - (left + active.offsetWidth));
    pill.style.clipPath = "inset(3px " + right + "px 3px " + left + "px round 9999px)";
    if (immediate) { pill.getBoundingClientRect(); container.classList.remove("no-anim"); }
  }
  function syncAllSegPills(immediate) {
    segContainers.forEach(c => syncSegPill(c, immediate));
  }

  // Top Tabs with Zero-Clip GPU Sliding Pill
  const navTabs = document.querySelector(".nav-tabs");
  const navPill = document.querySelector(".nav-tab-pill");
  const tabBtns = [...document.querySelectorAll(".tab-btn")];
  const viewPanels = [...document.querySelectorAll(".view-panel")];

  let lastPillLeft = -1, lastPillWidth = -1;
  function syncTabClip(immediate) {
    if (!navTabs || !navPill) return;
    const active = tabBtns.find(b => b.getAttribute("aria-selected") === "true");
    if (!active || active.offsetWidth === 0) return;
    const left = active.offsetLeft;
    const width = active.offsetWidth;
    if (Math.abs(left - lastPillLeft) < 0.5 && Math.abs(width - lastPillWidth) < 0.5) return;
    lastPillLeft = left;
    lastPillWidth = width;
    if (immediate) navTabs.classList.add("no-anim");
    navPill.style.width = width + "px";
    navPill.style.transform = "translate3d(" + left + "px, 0, 0)";
    if (immediate) { void navPill.offsetWidth; navTabs.classList.remove("no-anim"); }
  }

  function animateSvgDraw(scope) {
    if (reduced || !scope || scope.hidden) return;
    scope.querySelectorAll(".draw-curve").forEach(path => {
      const svg = path.ownerSVGElement;
      if (!svg || svg.closest("[hidden]") || typeof path.getTotalLength !== "function") return;
      const len = path.getTotalLength();
      if (!len || !isFinite(len)) return;
      path.style.transition = "none";
      path.style.strokeDasharray = (len + 4) + " " + (len + 4);
      path.style.strokeDashoffset = String(len + 4);
      path.getBoundingClientRect();
      path.style.transition = "stroke-dashoffset 280ms cubic-bezier(0.23, 1, 0.32, 1)";
      path.style.strokeDashoffset = "0";
      const cleanup = () => {
        path.style.strokeDasharray = "";
        path.style.strokeDashoffset = "";
        path.style.transition = "";
      };
      path.addEventListener("transitionend", cleanup, { once: true });
      setTimeout(cleanup, 340);
    });
  }

  let tabEnterTimer = 0;
  const railLeft = document.querySelector("#rail-left");
  const railRight = document.querySelector("#rail-right");
  const railActivePill = document.querySelector(".rail-active-pill");
  const railTabBtns = [...document.querySelectorAll(".rail-btn[data-rail-tab]")];
  function syncRailPill(immediate) {
    if (!railLeft || !railActivePill) return;
    const activeRb = railTabBtns.find(b => b.getAttribute("aria-selected") === "true") || railTabBtns[0];
    if (!activeRb) return;
    if (immediate) railLeft.classList.add("no-anim");
    const y = Math.max(0, activeRb.offsetTop - 7);
    railActivePill.style.transform = "translate3d(0," + y + "px,0)";
    if (immediate) { railActivePill.getBoundingClientRect(); railLeft.classList.remove("no-anim"); }
  }
  function switchTab(targetBtn, instant) {
    const targetId = targetBtn.getAttribute("aria-controls");
    tabBtns.forEach(b => b.setAttribute("aria-selected", String(b === targetBtn)));
    railTabBtns.forEach(rb => rb.setAttribute("aria-selected", String(rb.dataset.railTab === targetBtn.id)));
    clearTimeout(tabEnterTimer);
    viewPanels.forEach(panel => {
      const show = panel.id === targetId;
      panel.hidden = !show;
      panel.classList.toggle("active", show);
      panel.classList.remove("entering");
      if (show && !instant && !reduced) {
        void panel.offsetWidth;
        panel.classList.add("entering");
        tabEnterTimer = setTimeout(() => panel.classList.remove("entering"), 450);
      }
      if (show) {
        if (panel.id === "view-shadow" && typeof shadowPanes !== "undefined") {
          shadowPanes.forEach(sp => { if (!sp.hidden) ensureShadowPaneHydrated(sp); });
        }
        animateSvgDraw(panel);
        panel.querySelectorAll(".seg-mini").forEach(c => syncSegPill(c, true));
        if (panel.id === "view-shadow" && typeof resizeSkyCanvas === "function") {
          requestAnimationFrame(() => resizeSkyCanvas());
        }
      }
    });
    syncTabClip(Boolean(instant));
    syncRailPill(Boolean(instant));
    if (typeof scheduleScrollRing === "function") scheduleScrollRing();
  }
  tabBtns.forEach(btn => btn.addEventListener("click", () => switchTab(btn, false)));
  railTabBtns.forEach(rb => rb.addEventListener("click", () => {
    const btn = document.querySelector("#" + rb.dataset.railTab);
    if (btn) switchTab(btn, false);
  }));
  navTabs.addEventListener("keydown", e => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const cur = tabBtns.findIndex(b => b.getAttribute("aria-selected") === "true");
    const next = tabBtns[(cur + (e.key === "ArrowRight" ? 1 : -1) + tabBtns.length) % tabBtns.length];
    next.focus();
    switchTab(next, true);
  });
  window.addEventListener("resize", () => {
    syncTabClip(true);
    syncAllSegPills(true);
    if (typeof navSearchWrap !== "undefined" && navSearchWrap && navSearchWrap.classList.contains("expanded")) {
      closeCmd();
      clearSearchClusterLock();
    }
  });
  if (typeof ResizeObserver === "function") {
    const navRo = new ResizeObserver(() => syncTabClip(true));
    if (navTabs) navRo.observe(navTabs);
  }
  syncTabClip(true);
  syncRailPill(true);
  syncAllSegPills(true);
  requestAnimationFrame(() => { syncTabClip(true); syncRailPill(true); syncAllSegPills(true); animateSvgDraw(document.querySelector("#view-action")); });

  // Scroll-Driven Dual Floating Glass Side Rails with Hysteresis (>= 1360px)
  let isDocked = false;
  const pulseBtn = document.querySelector("#pulse-trigger");
  const pulsePop = document.querySelector("#pulse-popover");
  const liveStatusBtn = document.querySelector("#live-status-btn");
  const railLiveBtn = document.querySelector("#rail-live-btn");
  const railBreadthBtn = document.querySelector("#rail-breadth-btn");
  let popCloseTimer = 0, pulseAnchorEl = pulseBtn;
  function positionPulsePopover(anchor) {
    if (!pulsePop) return;
    const inRail = Boolean(anchor && anchor.closest("#rail-right"));
    if (window.innerWidth <= 680) {
      const navBox = navInner ? navInner.getBoundingClientRect() : null;
      pulsePop.style.left = "12px";
      pulsePop.style.right = "12px";
      pulsePop.style.top = (navBox ? navBox.bottom + 8 : 74).toFixed(1) + "px";
      pulsePop.style.transformOrigin = "top center";
      return;
    }
    pulsePop.style.left = "";
    if (inRail || isDocked) {
      const ref = (anchor && anchor.getBoundingClientRect()) || (railRight && railRight.getBoundingClientRect());
      const rrBox = railRight && railRight.getBoundingClientRect();
      const h = Math.min(pulsePop.offsetHeight || 430, window.innerHeight - 36);
      const cy = ref ? (ref.top + ref.height * 0.5) : (window.innerHeight * 0.5);
      pulsePop.style.right = ((rrBox ? Math.max(86, window.innerWidth - rrBox.left + 12) : 86)).toFixed(1) + "px";
      pulsePop.style.top = Math.max(18, Math.min(window.innerHeight - h - 18, cy - h * 0.5)).toFixed(1) + "px";
      pulsePop.style.transformOrigin = "right center";
    } else {
      const ref = (anchor || pulseBtn).getBoundingClientRect();
      pulsePop.style.right = Math.max(16, window.innerWidth - ref.right).toFixed(1) + "px";
      pulsePop.style.top = (ref.bottom + 12).toFixed(1) + "px";
      pulsePop.style.transformOrigin = "top right";
    }
  }
  let closeSharedDatePop = null;
  function setPulseOpen(open, anchor) {
    clearTimeout(popCloseTimer);
    if (anchor) pulseAnchorEl = anchor;
    pulseBtn.setAttribute("aria-expanded", String(open));
    if (open) {
      pulsePop.classList.remove("closing");
      pulsePop.classList.add("entering");
      pulsePop.hidden = false;
      positionPulsePopover(pulseAnchorEl);
      pulsePop.querySelectorAll(".seg-mini").forEach(c => syncSegPill(c, true));
      requestAnimationFrame(() => pulsePop.classList.remove("entering"));
    } else if (!pulsePop.hidden) {
      if (typeof closeSharedDatePop === "function") closeSharedDatePop("pulse");
      if (reduced) { pulsePop.hidden = true; return; }
      pulsePop.classList.add("closing");
      popCloseTimer = setTimeout(() => { pulsePop.hidden = true; pulsePop.classList.remove("closing"); }, 145);
    }
  }
  [pulseBtn, liveStatusBtn, railLiveBtn, railBreadthBtn].filter(Boolean).forEach(trig => {
    trig.addEventListener("click", e => {
      e.stopPropagation();
      const willOpen = pulsePop.hidden || pulsePop.classList.contains("closing") || pulseAnchorEl !== trig;
      setPulseOpen(willOpen, trig);
    });
  });
  document.addEventListener("click", e => {
    const trigs = [pulseBtn, liveStatusBtn, railLiveBtn, railBreadthBtn].filter(Boolean);
    const sharedEl = document.querySelector("#shared-date-popover");
    if (!pulsePop.hidden && !pulsePop.contains(e.target) && !(sharedEl && sharedEl.contains(e.target)) && !trigs.some(t => t.contains(e.target))) setPulseOpen(false);
  });
  document.addEventListener("keydown", e => {
    const sharedEl = document.querySelector("#shared-date-popover");
    if (e.key === "Escape" && !pulsePop.hidden && !(sharedEl && !sharedEl.hidden)) { setPulseOpen(false); (pulseAnchorEl || pulseBtn).focus(); }
  });

  // Interactive Stock K-Line & Data Modal (Apple Liquid Glass)
  const smBack = document.querySelector("#stock-modal-backdrop");
  const smDialog = document.querySelector("#stock-modal");
  const smClose = document.querySelector("#sm-close");
  const smSvg = document.querySelector("#sm-kline-svg");
  const smWrap = document.querySelector("#sm-kline-wrap");
  const smTip = document.querySelector("#sm-tooltip");
  const smOhlcBar = document.querySelector("#sm-ohlc-bar");
  const SVG_NS = smSvg ? smSvg.namespaceURI : "";
  let smCloseTimer = 0;
  let smReturnFocus = null;
  const smBotLabels = { incumbent: "现任冠军·大资金", challenger_01: "挑战者01·大资金", challenger_02: "挑战者02·大资金", passive_null: "主板被动基准", cash: "纯现金基准", micro_canary: "3000元极微轨" };
  function smCodeOf(v) { return String(v || "").split(".").pop(); }
  function formatCnTurnover(val) {
    if (val == null || val === "") return "—";
    const num = Number(val);
    if (!Number.isFinite(num)) return "—";
    const sign = num < 0 ? "−" : "";
    const a = Math.abs(num);
    if (a >= 1e8) return sign + "¥" + (a / 1e8).toFixed(2) + " 亿";
    if (a >= 1e7) return sign + "¥" + (a / 1e7).toFixed(2) + " 千万";
    if (a >= 1e6) return sign + "¥" + (a / 1e6).toFixed(2) + " 百万";
    if (a >= 1e4) return sign + "¥" + (a / 1e4).toFixed(2) + " 万";
    return sign + "¥" + a.toFixed(0);
  }
  function normalizeKlineBars(raw) {
    return raw.map((b, i) => {
      const close = Number(b.close);
      const open = Number(b.open ?? close);
      const high = Number(b.high ?? Math.max(open, close));
      const low = Number(b.low ?? Math.min(open, close));
      const prev = b.prev != null ? Number(b.prev) : (i > 0 ? Number(raw[i - 1].close) : open);
      const vol = Number(b.vol ?? b.volume ?? 100000);
      const amount = b.amount != null ? Number(b.amount) : (b.turnover != null ? Number(b.turnover) : vol * close);
      const pct = b.pct != null ? Number(b.pct) : (close - prev) / Math.max(0.01, prev);
      const turn = b.turn != null ? Number(b.turn) : null;
      return { date: String(b.date || ""), open, high, low, close, prev, vol, amount, pct, turn };
    });
  }
  function buildKlineBars(code) { // CHANGED
    const bars = state.market_pulse?.ohlcv;
    const provided = bars?.[code] || bars?.["sh." + code] || bars?.["sz." + code];
    return Array.isArray(provided) ? normalizeKlineBars(provided.slice(-90)) : [];
  }
  function calcMA(bars, period) {
    return bars.map((_, i) => {
      const start = Math.max(0, i - period + 1);
      let s = 0;
      for (let j = start; j <= i; j++) s += bars[j].close;
      return s / (i - start + 1);
    });
  }
  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }
  let smFullBars = [];
  let smFullMa5 = [];
  let smFullMa10 = [];
  let smFullMa20 = [];
  let smViewStart = 0;
  let smViewEnd = 0;
  let smShowMa5 = true;
  let smShowMa10 = true;
  let smShowMa20 = true;
  let smKlineRaf = 0;
  let smRenderCtx = null;
  let smHoverClient = null;
  const smStatusEl = document.querySelector("#sm-kline-status");
  const smResetBtn = document.querySelector("#sm-kline-reset");
  const smMaBtns = [...document.querySelectorAll("[data-kline-ma]")];
  const smDrag = { active: false, startX: 0, startVS: 0, startVE: 0 };
  const smPinch = { active: false, startDist: 0, startVS: 0, startSpan: 0, midRatio: 0.5 };
  function getKlineWindow() {
    const n = smFullBars.length;
    if (!n) return [0, 0];
    const minBars = Math.min(10, n);
    let sIdx = Math.max(0, Math.round(smViewStart));
    let eIdx = Math.min(n, Math.round(smViewEnd));
    if (eIdx - sIdx < minBars) {
      const mid = Math.round((smViewStart + smViewEnd) * 0.5);
      sIdx = Math.max(0, Math.min(n - minBars, mid - Math.floor(minBars / 2)));
      eIdx = Math.min(n, sIdx + minBars);
    }
    return [sIdx, eIdx];
  }
  function setMaLegendValues(v5, v10, v20) {
    const setText = (id, v) => { const el = document.querySelector("#" + id); if (el) el.textContent = v; };
    setText("sm-ma5", v5?.toFixed(2) ?? "—"); // CHANGED
    setText("sm-ma10", v10?.toFixed(2) ?? "—"); // CHANGED
    setText("sm-ma20", v20?.toFixed(2) ?? "—"); // CHANGED
  }
  function hideKlineHover() {
    smHoverClient = null;
    if (smRenderCtx) {
      smRenderCtx.crossV.style.display = "none";
      smRenderCtx.crossH.style.display = "none";
      const lastIdx = smRenderCtx.bars.length - 1;
      if (lastIdx >= 0) setMaLegendValues(smRenderCtx.ma5[lastIdx], smRenderCtx.ma10[lastIdx], smRenderCtx.ma20[lastIdx]);
    }
    if (smTip) { smTip.classList.remove("visible"); smTip.hidden = true; }
  }
  function updateKlineHover(clientX, clientY) {
    if (!smSvg || !smRenderCtx || !smRenderCtx.bars.length) return;
    const { bars, ma5, ma10, ma20, xs, yOf, crossV, crossH, W } = smRenderCtx;
    const rect = smSvg.getBoundingClientRect();
    const svgX = ((clientX - rect.left) / Math.max(1, rect.width)) * W;
    let best = 0, dist = Infinity;
    xs.forEach((x, i) => { const d = Math.abs(x - svgX); if (d < dist) { dist = d; best = i; } });
    const b = bars[best], cx = xs[best], cy = yOf(b.close);
    crossV.setAttribute("x1", cx.toFixed(1)); crossV.setAttribute("x2", cx.toFixed(1)); crossV.style.display = "";
    crossH.setAttribute("y1", cy.toFixed(1)); crossH.setAttribute("y2", cy.toFixed(1)); crossH.style.display = "";
    setMaLegendValues(ma5[best], ma10[best], ma20[best]);
    const pctS = (b.pct >= 0 ? "+" : "") + (b.pct * 100).toFixed(2) + "%";
    if (smOhlcBar) smOhlcBar.textContent = b.date + "  开 " + b.open.toFixed(2) + "  高 " + b.high.toFixed(2) + "  低 " + b.low.toFixed(2) + "  收 " + b.close.toFixed(2) + " (" + pctS + ")";
    if (smTip && smWrap) {
      smTip.textContent = "";
      const hd = document.createElement("div"); hd.className = "tip-head";
      const d1 = document.createElement("strong"); d1.className = "mono"; d1.textContent = b.date;
      const d2 = document.createElement("strong"); d2.className = b.pct >= 0 ? "gain num" : "loss num"; d2.textContent = pctS;
      hd.append(d1, d2); smTip.append(hd);
      [
        ["开盘 / 收盘", b.open.toFixed(2) + " / " + b.close.toFixed(2)],
        ["最高 / 最低", b.high.toFixed(2) + " / " + b.low.toFixed(2)],
        ["MA5 / MA10 / MA20", ma5[best].toFixed(2) + " / " + ma10[best].toFixed(2) + " / " + ma20[best].toFixed(2)],
        ["成交额", formatCnTurnover(b.amount != null ? b.amount : b.vol * b.close)],
        ["成交量", (b.vol / 10000).toFixed(1) + " 万股"]
      ].forEach(([k, v]) => {
        const r = document.createElement("div"); r.className = "tip-row num";
        const lk = document.createElement("span"); lk.className = "muted"; lk.textContent = k;
        const lv = document.createElement("strong"); lv.textContent = v;
        r.append(lk, lv); smTip.append(r);
      });
      smTip.hidden = false;
      const [tx, ty] = computeTipPos(smWrap, smTip, cx, W, cy, 276);
      smTip.style.transform = "translate3d(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px,0)";
      smTip.classList.add("visible");
    }
  }
  function renderKlineSvg(bars, ma5, ma10, ma20, sIdx, eIdx) {
    if (!smSvg || !bars.length) return;
    smSvg.textContent = "";
    const W = 820, padL = 56, padR = 16, padT = 14, priceH = 168, volTop = 198, volH = 54, plotW = W - padL - padR;
    let minP = Infinity, maxP = -Infinity, maxV = 1;
    bars.forEach((b, i) => {
      minP = Math.min(minP, b.low, ma5[i], ma10[i], ma20[i]);
      maxP = Math.max(maxP, b.high, ma5[i], ma10[i], ma20[i]);
      maxV = Math.max(maxV, b.vol || 1);
    });
    const span = Math.max(0.05, maxP - minP);
    const pLo = minP - span * 0.08, pHi = maxP + span * 0.08, pSpan = pHi - pLo;
    const yOf = p => padT + priceH * (1 - (p - pLo) / pSpan);
    const step = plotW / bars.length;
    const bodyW = Math.max(3.5, Math.min(28, step * 0.62));
    for (let i = 0; i <= 4; i++) {
      const y = padT + (priceH * i) / 4;
      const val = pHi - (pSpan * i) / 4;
      smSvg.append(svgEl("line", { x1: padL, y1: y.toFixed(1), x2: W - padR, y2: y.toFixed(1), class: "k-grid" }));
      const t = svgEl("text", { x: padL - 8, y: (y + 3.5).toFixed(1), "text-anchor": "end", class: "k-axis" });
      t.textContent = val.toFixed(2);
      smSvg.append(t);
    }
    smSvg.append(svgEl("line", { x1: padL, y1: volTop - 6, x2: W - padR, y2: volTop - 6, class: "k-sep" }));
    const vLbl = svgEl("text", { x: padL - 8, y: volTop + 10, "text-anchor": "end", class: "k-axis" });
    vLbl.textContent = "量";
    smSvg.append(vLbl);
    const xs = bars.map((_, i) => padL + step * (i + 0.5));
    bars.forEach((b, i) => {
      const x = xs[i], isUp = b.close >= b.open, cls = isUp ? "up" : "dn";
      const yH = yOf(b.high), yL = yOf(b.low), yO = yOf(b.open), yC = yOf(b.close);
      smSvg.append(svgEl("line", { x1: x.toFixed(1), y1: yH.toFixed(1), x2: x.toFixed(1), y2: yL.toFixed(1), class: "k-wick " + cls }));
      const top = Math.min(yO, yC), bh = Math.max(1.8, Math.abs(yC - yO));
      smSvg.append(svgEl("rect", { x: (x - bodyW / 2).toFixed(1), y: top.toFixed(1), width: bodyW.toFixed(1), height: bh.toFixed(1), rx: 1.2, class: "k-body " + cls, "data-bar-date": b.date }));
      const vh = Math.max(2, (b.vol / maxV) * volH);
      smSvg.append(svgEl("rect", { x: (x - bodyW / 2).toFixed(1), y: (volTop + volH - vh).toFixed(1), width: bodyW.toFixed(1), height: vh.toFixed(1), rx: 1, class: "k-vol " + cls }));
    });
    const maPath = arr => arr.map((v, i) => (i === 0 ? "M" : "L") + xs[i].toFixed(1) + "," + yOf(v).toFixed(1)).join(" ");
    smSvg.append(svgEl("path", { d: maPath(ma5), class: "k-ma k-ma5" + (smShowMa5 ? "" : " off") }));
    smSvg.append(svgEl("path", { d: maPath(ma10), class: "k-ma k-ma10" + (smShowMa10 ? "" : " off") }));
    smSvg.append(svgEl("path", { d: maPath(ma20), class: "k-ma k-ma20" + (smShowMa20 ? "" : " off") }));
    [...new Set([0, Math.floor(bars.length / 3), Math.floor((bars.length * 2) / 3), bars.length - 1])].forEach(idx => {
      const t = svgEl("text", { x: xs[idx].toFixed(1), y: 269, "text-anchor": "middle", class: "k-axis mono" });
      t.textContent = bars[idx].date.slice(5);
      smSvg.append(t);
    });
    const crossV = svgEl("line", { x1: 0, y1: padT, x2: 0, y2: volTop + volH, class: "k-cross", style: "display:none" });
    const crossH = svgEl("line", { x1: padL, y1: 0, x2: W - padR, y2: 0, class: "k-cross", style: "display:none" });
    smSvg.append(crossV, crossH);
    smSvg.dataset.visibleBars = String(bars.length);
    smSvg.dataset.viewStart = String(sIdx);
    smSvg.dataset.viewEnd = String(eIdx);
    setMaLegendValues(ma5[ma5.length - 1], ma10[ma10.length - 1], ma20[ma20.length - 1]);
    smRenderCtx = { bars, ma5, ma10, ma20, xs, yOf, crossV, crossH, W };
  }
  function renderCurrentKline() {
    if (!smFullBars.length) return;
    const [sIdx, eIdx] = getKlineWindow();
    const bars = smFullBars.slice(sIdx, eIdx);
    const ma5Slice = smFullMa5.slice(sIdx, eIdx);
    const ma10Slice = smFullMa10.slice(sIdx, eIdx);
    const ma20Slice = smFullMa20.slice(sIdx, eIdx);
    if (smStatusEl) {
      smStatusEl.textContent = "显示 " + bars.length + " / " + smFullBars.length + " 日 · 滚轮缩放 / 拖动平移";
    }
    if (smResetBtn) {
      const defSpan = Math.min(30, smFullBars.length);
      const isDef = sIdx === Math.max(0, smFullBars.length - defSpan) && eIdx === smFullBars.length;
      smResetBtn.classList.toggle("is-default", isDef);
    }
    renderKlineSvg(bars, ma5Slice, ma10Slice, ma20Slice, sIdx, eIdx);
    if (smHoverClient && !smDrag.active) updateKlineHover(smHoverClient.x, smHoverClient.y);
  }
  function scheduleKlineDraw() {
    if (smKlineRaf) return;
    smKlineRaf = requestAnimationFrame(() => {
      smKlineRaf = 0;
      renderCurrentKline();
    });
  }
  function resetKlineView() {
    const n = smFullBars.length;
    if (!n) return;
    const defSpan = Math.min(30, n);
    smViewStart = Math.max(0, n - defSpan);
    smViewEnd = n;
    renderCurrentKline();
  }
  function klineRatioFromClientX(clientX) {
    if (!smSvg) return 0.5;
    const rect = smSvg.getBoundingClientRect();
    if (!rect.width || (clientX === 0 && rect.left > 0)) return 0.5;
    const svgX = ((clientX - rect.left) / rect.width) * 820;
    return Math.max(0, Math.min(1, (svgX - 56) / 748));
  }
  function zoomKlineAt(scale, ratio) {
    const n = smFullBars.length;
    if (n <= 10) return;
    const minSpan = Math.min(10, n);
    const oldSpan = smViewEnd - smViewStart;
    const newSpan = Math.max(minSpan, Math.min(n, oldSpan * scale));
    const anchor = smViewStart + ratio * oldSpan;
    let nextStart = anchor - ratio * newSpan;
    let nextEnd = nextStart + newSpan;
    if (nextStart < 0) { nextStart = 0; nextEnd = newSpan; }
    if (nextEnd > n) { nextEnd = n; nextStart = Math.max(0, n - newSpan); }
    smViewStart = nextStart;
    smViewEnd = nextEnd;
    scheduleKlineDraw();
  }
  if (smWrap && smSvg) {
    smWrap.addEventListener("wheel", e => {
      if (!smFullBars.length) return;
      e.preventDefault();
      e.stopPropagation();
      const mult = e.deltaMode === 1 ? 32 : e.deltaMode === 2 ? 300 : 1;
      const raw = (Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX) * mult;
      if (!raw) return;
      const scale = Math.exp(Math.max(-1.2, Math.min(1.2, raw * 0.0022)));
      zoomKlineAt(scale, klineRatioFromClientX(e.clientX));
    }, { passive: false });
    smSvg.addEventListener("pointerdown", e => {
      if (e.pointerType === "touch" || e.button !== 0 || !smFullBars.length) return;
      smDrag.active = true;
      smDrag.startX = e.clientX;
      smDrag.startVS = smViewStart;
      smDrag.startVE = smViewEnd;
      smSvg.classList.add("dragging");
      try { smSvg.setPointerCapture(e.pointerId); } catch {}
    });
    smSvg.addEventListener("pointermove", e => {
      if (smDrag.active && e.pointerType !== "touch") {
        const dx = e.clientX - smDrag.startX;
        if (Math.abs(dx) > 3 && smTip) { smTip.classList.remove("visible"); smTip.hidden = true; }
        const rect = smSvg.getBoundingClientRect();
        const plotPx = Math.max(1, rect.width * (748 / 820));
        const span = smDrag.startVE - smDrag.startVS;
        const n = smFullBars.length;
        let nextStart = smDrag.startVS - (dx / plotPx) * span;
        if (nextStart < 0) nextStart = 0;
        if (nextStart + span > n) nextStart = Math.max(0, n - span);
        smViewStart = nextStart;
        smViewEnd = nextStart + span;
        scheduleKlineDraw();
        return;
      }
      if (smDrag.active) return;
      smHoverClient = { x: e.clientX, y: e.clientY };
      updateKlineHover(e.clientX, e.clientY);
    });
    const endDrag = e => {
      if (!smDrag.active) return;
      smDrag.active = false;
      smSvg.classList.remove("dragging");
      try { smSvg.releasePointerCapture(e.pointerId); } catch {}
    };
    smSvg.addEventListener("pointerup", endDrag);
    smSvg.addEventListener("pointercancel", endDrag);
    smSvg.addEventListener("pointerleave", () => { if (!smDrag.active) hideKlineHover(); });
    smSvg.addEventListener("dblclick", e => { e.preventDefault(); resetKlineView(); });
    smSvg.addEventListener("touchstart", e => {
      if (!smFullBars.length) return;
      if (e.touches.length === 2) {
        const t0 = e.touches[0], t1 = e.touches[1];
        smPinch.active = true;
        smPinch.startDist = Math.max(10, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
        smPinch.startVS = smViewStart;
        smPinch.startSpan = smViewEnd - smViewStart;
        smPinch.midRatio = klineRatioFromClientX((t0.clientX + t1.clientX) * 0.5);
      } else if (e.touches.length === 1) {
        smPinch.active = false;
        smDrag.active = true;
        smDrag.startX = e.touches[0].clientX;
        smDrag.startVS = smViewStart;
        smDrag.startVE = smViewEnd;
      }
    }, { passive: true });
    smSvg.addEventListener("touchmove", e => {
      if (!smFullBars.length) return;
      const n = smFullBars.length;
      if (smPinch.active && e.touches.length === 2) {
        e.preventDefault();
        const t0 = e.touches[0], t1 = e.touches[1];
        const dist = Math.max(10, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
        const newSpan = Math.max(Math.min(10, n), Math.min(n, smPinch.startSpan * (smPinch.startDist / dist)));
        const anchor = smPinch.startVS + smPinch.midRatio * smPinch.startSpan;
        let nextStart = anchor - smPinch.midRatio * newSpan;
        if (nextStart < 0) nextStart = 0;
        if (nextStart + newSpan > n) nextStart = Math.max(0, n - newSpan);
        smViewStart = nextStart;
        smViewEnd = nextStart + newSpan;
        scheduleKlineDraw();
      } else if (smDrag.active && e.touches.length === 1) {
        e.preventDefault();
        const dx = e.touches[0].clientX - smDrag.startX;
        const rect = smSvg.getBoundingClientRect();
        const plotPx = Math.max(1, rect.width * (748 / 820));
        const span = smDrag.startVE - smDrag.startVS;
        let nextStart = smDrag.startVS - (dx / plotPx) * span;
        if (nextStart < 0) nextStart = 0;
        if (nextStart + span > n) nextStart = Math.max(0, n - span);
        smViewStart = nextStart;
        smViewEnd = nextStart + span;
        scheduleKlineDraw();
      }
    }, { passive: false });
    smSvg.addEventListener("touchend", e => {
      if (e.touches.length < 2) smPinch.active = false;
      if (e.touches.length === 0) smDrag.active = false;
    });
  }
  if (smResetBtn) smResetBtn.addEventListener("click", resetKlineView);
  smMaBtns.forEach(btn => btn.addEventListener("click", () => {
    const which = btn.dataset.klineMa;
    const on = !btn.classList.contains("active");
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
    if (which === "5") smShowMa5 = on;
    else if (which === "10") smShowMa10 = on;
    else smShowMa20 = on;
    const pathEl = smSvg && smSvg.querySelector(".k-ma" + which);
    if (pathEl) pathEl.classList.toggle("off", !on);
  }));
  function closeStockModal() {
    if (!smBack || smBack.hidden) return;
    clearTimeout(smCloseTimer);
    if (smKlineRaf) { cancelAnimationFrame(smKlineRaf); smKlineRaf = 0; }
    if (reduced) { smBack.hidden = true; }
    else {
      smBack.classList.add("closing");
      smCloseTimer = setTimeout(() => { smBack.hidden = true; smBack.classList.remove("closing"); }, 190);
    }
    if (smReturnFocus && typeof smReturnFocus.focus === "function") smReturnFocus.focus();
  }
  function openStockModal(code, hint) {
    if (!smBack || !code) return;
    clearTimeout(smCloseTimer);
    smReturnFocus = document.activeElement;
    const sh = state.shadow_summary || {}, prev845 = state.preview_0845 || {}, res = state.research || {};
    const positions = (sh.positions || []).filter(p => smCodeOf(p.symbol || p.code_6) === code);
    const firstPos = positions[0] || {};
    const name = (hint && hint.name && hint.name !== "—") ? hint.name : (firstPos.name || code);
    smFullBars = buildKlineBars(code); // CHANGED
    smFullMa5 = calcMA(smFullBars, 5);
    smFullMa10 = calcMA(smFullBars, 10);
    smFullMa20 = calcMA(smFullBars, 20);
    const n = smFullBars.length;
    const defSpan = Math.min(30, n);
    smViewStart = Math.max(0, n - defSpan);
    smViewEnd = n;
    smHoverClient = null;
    const last = smFullBars[n - 1];
    const exch = code.startsWith("6") ? "上交所主板" : "深交所主板";
    const setT = (id, v) => { const el = document.querySelector("#" + id); if (el) el.textContent = v; };
    setT("sm-title", name);
    setT("sm-code", (code.startsWith("6") ? "sh." : "sz.") + code);
    setT("sm-board", exch);
    const mark = firstPos.live_price ?? last?.close; // CHANGED
    const priceDate = firstPos.price_date ?? last?.date;
    const barDate = last?.date ?? null;
    const quotesMatchDate = Boolean(last) && barDate === priceDate; // undated strip fields must share the header date
    const markChange = last?.date === priceDate && last?.close === mark ? last?.pct : null;
    setT("sm-price", mark != null ? currency.format(Number(mark)) : "—");
    const pctEl = document.querySelector("#sm-pct");
    if (pctEl) {
      pctEl.textContent = markChange == null ? "—" : formatSignedPct(markChange * 100);
      pctEl.className = "sm-pct " + (markChange == null ? "neutral" : markChange >= 0 ? "gain" : "loss");
    }
    setT("sm-date", priceDate ? priceDate + " · 主板/风险警示(ST) ±10%" : "—");
    for (const [id, field] of [["open", "open"], ["high", "high"], ["low", "low"], ["prev", "prev"]]) {
      setT("sm-" + id, quotesMatchDate && last[field] != null ? last[field].toFixed(2) : "—");
    }
    setT("sm-amt", quotesMatchDate ? formatCnTurnover(last.amount) : "—");
    setT("sm-turn", quotesMatchDate && last.turn != null ? Number(last.turn).toFixed(2) + "%" : "—");
    if (last) {
      if (smOhlcBar) smOhlcBar.textContent = last.date + "  开 " + last.open.toFixed(2) + "  高 " + last.high.toFixed(2) + "  低 " + last.low.toFixed(2) + "  收 " + last.close.toFixed(2);
      renderCurrentKline();
    } else {
      smRenderCtx = null;
      if (smSvg) { smSvg.textContent = ""; smSvg.dataset.visibleBars = "0"; }
      if (smTip) smTip.hidden = true;
      if (smStatusEl) smStatusEl.textContent = "暂无历史行情";
      if (smOhlcBar) smOhlcBar.textContent = "暂无历史行情";
      setMaLegendValues(null, null, null);
    }
    const holdBox = document.querySelector("#sm-holdings");
    if (holdBox) {
      holdBox.textContent = "";
      setT("sm-hold-cnt", positions.length + " 账户");
      if (!positions.length) {
        const e = document.createElement("div"); e.className = "sm-empty";
        e.textContent = "当前策略账本未持有该标的（观察池 / 14:40 执行候选监控）。";
        holdBox.append(e);
      } else {
        positions.forEach(p => {
          const r = document.createElement("div"); r.className = "sm-hold-row";
          r.dataset.seriesKey = p.track + ":" + p.arm_id; // CHANGED
          const l = document.createElement("div"); l.className = "sm-hold-left";
          const bName = document.createElement("strong"); bName.textContent = botDisplayLabel(p.track, p.arm_id); // CHANGED
          const qtySub = document.createElement("span"); qtySub.className = "muted num";
          qtySub.textContent = (p.track === "B" ? "B 轨" : "A 轨") + " · 持仓 " + Number(p.qty || 0).toLocaleString() + " 股 · 成本 ¥" + Number(p.avg_cost || 0).toFixed(2);
          l.append(bName, qtySub);
          const rt = document.createElement("div"); rt.className = "sm-hold-right num";
          const pnl = p.unrealized_pnl, up = pnl >= 0; // CHANGED
          const pnlEl = document.createElement("strong");
          pnlEl.className = pnl == null ? "neutral" : up ? "gain" : "loss";
          pnlEl.textContent = pnl == null ? "—" : (up ? "+" : "−") + currency.format(Math.abs(pnl));
          const pctSub = document.createElement("span");
          pctSub.className = pnlEl.className;
          pctSub.textContent = p.unrealized_pct == null ? "—" : formatSignedPct(p.unrealized_pct * 100);
          rt.append(pnlEl, pctSub);
          r.append(l, rt); holdBox.append(r);
        });
      }
    }
    const noteBox = document.querySelector("#sm-notes");
    if (noteBox) {
      noteBox.textContent = "";
      const notes = [];
      const seenNotes = new Set();
      (prev845.sell_only_holdings || []).filter(f => smCodeOf(f.symbol || f.code_6) === code).forEach(f => {
        notes.push({ tag: "08:45 风控", ts: state.trade_date, title: "只卖不买：" + (f.reason || "盘前风控触发"), warn: true, dirLbl: "", url: "" });
      });
      [...(prev845.overnight_events || []), ...(res.cninfo_announcements || []), ...(res.held_stock_announcements || [])]
        .filter(ev => smCodeOf(ev.symbol || ev.code || ev.code_6) === code)
        .sort((a, b) => String(b.ann_date || b.published_at || "").localeCompare(String(a.ann_date || a.published_at || "")))
        .forEach(ev => {
          const tsVal = String(ev.ann_date || ev.published_at || state.trade_date || "").slice(0, 16);
          const ttVal = String(ev.title || ev.event_type || "公告披露");
          const sig = tsVal.slice(0, 10) + "|" + ttVal;
          if (seenNotes.has(sig)) return;
          seenNotes.add(sig);
          const dirNum = Number(ev.direction || 0);
          notes.push({
            tag: ev.event_label || ev.source || "巨潮资讯",
            ts: tsVal,
            title: ttVal,
            warn: dirNum < 0,
            dirLbl: ev.direction_label || (dirNum > 0 ? "利好" : (dirNum < 0 ? "利空" : "")),
            url: /^https?:\\/\\//i.test(String(ev.adjunct_url || "")) ? String(ev.adjunct_url) : "",
          });
        });
      setT("sm-note-cnt", notes.length + " 条");
      if (!notes.length) {
        const e = document.createElement("div"); e.className = "sm-empty";
        e.textContent = "近期无重大 CNINFO 负面风险披露，沪深主板及风险警示（ST/*ST）现行涨跌幅统一 ±10%。";
        noteBox.append(e);
      } else {
        notes.forEach(n => {
          const item = document.createElement("div"); item.className = "sm-note-item";
          const hd = document.createElement("div"); hd.className = "sm-note-head";
          const tg = document.createElement("span"); tg.className = n.warn ? "flag-badge" : "soft-tag"; tg.textContent = n.tag;
          hd.append(tg);
          if (n.dirLbl && n.dirLbl !== "中性") {
            const dp = document.createElement("span");
            dp.className = "ann-dir-pill " + (n.warn ? "loss" : "gain");
            dp.textContent = n.dirLbl;
            hd.append(dp);
          }
          const ts = document.createElement("span"); ts.className = "muted mono"; ts.textContent = n.ts;
          hd.append(ts);
          let tt;
          if (n.url) {
            tt = document.createElement("a");
            tt.className = "ann-link";
            tt.href = n.url;
            tt.target = "_blank";
            tt.rel = "noopener noreferrer";
            tt.textContent = n.title + " ↗";
          } else {
            tt = document.createElement("span");
            tt.textContent = n.title;
          }
          item.append(hd, tt); noteBox.append(item);
        });
      }
    }
    smBack.classList.remove("closing");
    smBack.classList.add("entering");
    smBack.hidden = false;
    requestAnimationFrame(() => { smBack.classList.remove("entering"); });
    if (smClose) smClose.focus();
  }
  if (smClose) smClose.addEventListener("click", closeStockModal);
  if (smBack) smBack.addEventListener("click", e => { if (e.target === smBack) closeStockModal(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && smBack && !smBack.hidden) closeStockModal(); });

  // Ticker Click -> Open Stock K-Line Modal (or Market Pulse for Indices)
  document.querySelectorAll(".ticker-item").forEach(btn => {
    btn.addEventListener("click", () => {
      const code = btn.dataset.tickerCode;
      if (!code) { setPulseOpen(true); return; }
      openStockModal(code, { name: btn.dataset.stockName, px: btn.dataset.stockPx, pct: btn.dataset.stockPct });
    });
  });
  // Holdings Table, 3D Position Stack & 14:40 Action Card Stock Click -> Open Stock K-Line Modal
  document.addEventListener("click", e => {
    const btn = e.target.closest("[data-stock-modal]");
    if (!btn) return;
    openStockModal(btn.dataset.stockModal, { name: btn.dataset.stockName, px: btn.dataset.stockPx, pct: btn.dataset.stockPct });
  });

  // Floating Tooltip Placement Helper
  function computeTipPos(wrap, tip, svgX, svgW, svgY, svgH) {
    const w = wrap.clientWidth || 600;
    const h = wrap.clientHeight || 220;
    const tipW = tip.offsetWidth || 208;
    const tipH = tip.offsetHeight || 110;
    const px = (svgX / svgW) * w;
    const py = (svgY / svgH) * h;
    const tx = px > w * 0.56 ? Math.max(8, px - tipW - 18) : Math.min(w - tipW - 8, px + 18);
    const ty = Math.max(8, Math.min(h - tipH - 8, py - tipH * 0.45));
    return [tx, ty];
  }

  // Hero Metric Toggle, Multi-Bot Focus Sync & @desdivj Floating Comparison Tooltip
  const heroBtns = [...document.querySelectorAll("[data-hero-chart]")];
  const heroPanes = [...document.querySelectorAll("[data-hero-metric]")];
  const clearHeroInspect = new Map(); // CHANGED
  const heroSeg = document.querySelector("[data-hero-metrics]");
  const heroPlot = { width: 760, height: 246, padL: 4, padT: 14, plotH: 208 }; // CHANGED
  const navSeries = state.shadow_summary?.nav_series || {};
  const tracksMeta = state.shadow_summary?.tracks || {};
  const armProgMeta = state.shadow_summary?.arm_progress || {};
  const guardMeta = state.shadow_summary?.guardrails || {};
  const stageEl = document.querySelector(".portfolio-stage");
  const defaultFocusKey = stageEl?.dataset.defaultKey || "A:incumbent";
  const heroNameEl = document.querySelector("#hero-focus-name");
  const heroEqEl = document.querySelector("#hero-focus-equity");
  const heroRetEl = document.querySelector("#hero-focus-ret");
  const heroAmtEl = document.querySelector(".hero-delta-amt");
  const heroKpiCashEl = document.querySelector("#hero-kpi-cash");
  const heroKpiPosEl = document.querySelector("#hero-kpi-pos");
  const heroKpiPosBar = document.querySelector("#hero-kpi-pos-bar");
  const heroKpiStageLbl = document.querySelector("#hero-kpi-stage-label");
  const heroKpiStageVal = document.querySelector("#hero-kpi-stage-val");
  const heroKpiStageSub = document.querySelector("#hero-kpi-stage-sub");
  const heroKpiStageArc = document.querySelector("#hero-kpi-stage-arc");

  function formatSignedPct(val) {
    return (val >= 0 ? "+" : "") + val.toFixed(2) + "%";
  }

  function updateHeroHeader(seriesKey) {
    const isAllView = !seriesKey || seriesKey === "ALL";
    const effKey = (!isAllView && seriesKey.includes(":")) ? seriesKey : defaultFocusKey;
    if (!effKey || !effKey.includes(":")) return;
    const [tr, arm] = effKey.split(":");
    const book = tracksMeta[tr]?.[arm];
    const pts = (navSeries[effKey] || []).slice().sort((a, b) => a.trade_date.localeCompare(b.trade_date));
    const last = pts[pts.length - 1];
    const pill = document.querySelector('.hero-legend-pill[data-hero-series="' + CSS.escape(effKey) + '"]');
    const label = pill ? pill.querySelector("span").textContent : botDisplayLabel(tr, arm); // CHANGED
    if (heroNameEl) heroNameEl.textContent = isAllView ? ("全部策略 · " + label) : (tr + " 轨 " + label); // CHANGED

    const cashVal = book?.cash_balance ?? book?.live_cash ?? book?.cash; // CHANGED
    const eq = book?.total_equity ?? book?.equity ?? last?.total_equity; // CHANGED
    if (heroEqEl) heroEqEl.textContent = eq == null ? "—" : currency.format(Number(eq)); // CHANGED
    const rawRet = book?.cum_return ?? last?.cum_return; // CHANGED
    const ret = book?.return_pct ?? (rawRet == null ? NaN : rawRet * 100); // CHANGED
    if (heroRetEl) { // CHANGED
      heroRetEl.textContent = Number.isFinite(ret) ? formatSignedPct(ret) : "—";
      heroRetEl.className = "hero-delta num " + (!ret ? "neutral" : ret > 0 ? "gain" : "loss");
    }
    if (heroAmtEl) {
      const np = book?.cumulative_pnl ?? last?.net_pnl; // CHANGED
      if (np != null) {
        const nVal = Number(np);
        heroAmtEl.textContent = (nVal >= 0 ? "+" : "−") + currency.format(Math.abs(nVal));
        heroAmtEl.className = "hero-delta-amt num " + (Math.abs(nVal) < 1e-9 ? "neutral" : nVal > 0 ? "gain" : "loss");
        heroAmtEl.hidden = false;
      } else {
        heroAmtEl.hidden = true;
      }
    }
    if (heroKpiCashEl) heroKpiCashEl.textContent = cashVal != null ? currency.format(Number(cashVal)) : "—";
    let posPct = null;
    if (book?.position_pct != null) { // CHANGED
      posPct = Math.min(100, Math.max(0, Number(book.position_pct)));
    } else if (eq != null && Number(eq) > 0 && cashVal != null) {
      posPct = Math.min(100, Math.max(0, (100 * (Number(eq) - Number(cashVal))) / Number(eq)));
    }
    if (heroKpiPosEl) heroKpiPosEl.textContent = posPct != null ? posPct.toFixed(1) + "%" : "—";
    if (heroKpiPosBar) heroKpiPosBar.style.width = (posPct != null ? posPct.toFixed(1) : "0") + "%";

    const prog = armProgMeta[effKey] || {};
    const defTarget = tr === "B" ? 5 : 10;
    const defRt = tr === "B" ? 1 : 2;
    const sess = Number(prog.sessions ?? book?.sessions ?? 0);
    const tgt = Math.max(1, Number(prog.target_sessions ?? defTarget));
    const rts = Number(prog.round_trips ?? book?.round_trips ?? 0);
    const tgtRt = Math.max(1, Number(prog.target_round_trips ?? defRt));
    const cohortsPassed = Number(state.trial_ledger?.cohort_receipts_passed || 0);
    const gState = String((guardMeta[tr] || {}).state || "ACTIVE");
    if (heroKpiStageLbl) heroKpiStageLbl.textContent = tr + " 轨实盘核验 (Stage 2)";
    if (heroKpiStageVal) heroKpiStageVal.innerHTML = String(sess) + '<span class="hkpi-denom"> / ' + String(tgt) + " 天</span>";
    if (heroKpiStageSub) {
      heroKpiStageSub.textContent = (cohortsPassed > 0 ? "Stage 1 已封存" : "Stage 1 待封存")
        + " · 闭环 " + String(rts) + "/" + String(tgtRt) + " 次 · "
        + (gState === "ACTIVE" ? "e-process 正常" : "护栏只卖降级");
    }
    if (heroKpiStageArc) {
      const pctRatio = Math.min(1, Math.max(0, sess / tgt));
      const arcFill = heroKpiStageArc.querySelector(".arc-fill");
      const arcLbl = heroKpiStageArc.querySelector(".arc-label");
      if (arcFill) arcFill.setAttribute("stroke-dashoffset", ((1 - pctRatio) * 100).toFixed(2));
      if (arcLbl) arcLbl.textContent = Math.round(pctRatio * 100) + "%";
    }
  }

  function setHeroFocus(seriesKey) {
    if (!seriesKey) return;
    const isAll = seriesKey === "ALL";
    let matchedAny = false;
    heroPanes.forEach(pane => {
      if (pane.dataset.lazyChart) {
        pane.dataset.heroFocus = seriesKey;
        return;
      }
      const pills = [...pane.querySelectorAll(".hero-legend-pill")];
      if (!isAll && !pills.some(p => p.dataset.heroSeries === seriesKey)) return;
      matchedAny = true;
      clearHeroInspect.get(pane)?.(); // CHANGED
      pane.dataset.heroFocus = seriesKey;
      pills.forEach(p => {
        const on = p.dataset.heroSeries === seriesKey;
        p.classList.toggle("focused", on);
        p.setAttribute("aria-pressed", String(on));
      });
      pane.querySelectorAll("[data-hero-group]").forEach(g => {
        g.classList.toggle("focused", isAll || g.dataset.heroGroup === seriesKey);
      });
      const area = pane.querySelector("[data-hero-area-main]");
      const grad = pane.querySelector("linearGradient");
      if (isAll) {
        if (area) area.classList.remove("focused");
      } else {
        const grp = pane.querySelector('[data-hero-group="' + CSS.escape(seriesKey) + '"]');
        const activePill = pills.find(p => p.dataset.heroSeries === seriesKey);
        if (grp && area && grad && activePill) {
          const linePath = grp.querySelector(".hero-series-line");
          if (linePath) {
            const baseY = area.dataset.baseY || "190";
            area.setAttribute("d", linePath.getAttribute("d") + " L" + grp.dataset.x1 + "," + baseY + " L" + grp.dataset.x0 + "," + baseY + " Z");
          }
          area.classList.add("focused");
          grad.setAttribute("class", activePill.dataset.seriesCls || "series-inc");
        }
      }
    });
    document.querySelectorAll("[data-micro-focus]").forEach(btn => {
      const on = !isAll && btn.dataset.microFocus === seriesKey;
      btn.classList.toggle("focused", on);
      btn.setAttribute("aria-pressed", String(on));
    });
    if (matchedAny) updateHeroHeader(seriesKey);
  }

  function escH(s) {
    return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function monotoneBezierPath(coords) {
    const n = coords.length;
    if (!n) return "";
    if (n === 1) return "M" + coords[0][0].toFixed(1) + "," + coords[0][1].toFixed(1);
    if (n === 2) {
      const dx = coords[1][0] - coords[0][0], dy = coords[1][1] - coords[0][1], hx = (dx * 0.5).toFixed(1);
      return "M" + coords[0][0].toFixed(1) + "," + coords[0][1].toFixed(1) + "c" + hx + ",0 " + hx + "," + dy.toFixed(1) + " " + dx.toFixed(1) + "," + dy.toFixed(1);
    }
    const dx = [], sec = [];
    for (let i = 0; i < n - 1; i++) {
      const d = coords[i + 1][0] - coords[i][0];
      dx.push(d);
      sec.push(Math.abs(d) > 1e-9 ? (coords[i + 1][1] - coords[i][1]) / d : 0);
    }
    const m = [sec[0]];
    for (let i = 1; i < n - 1; i++) m.push(sec[i - 1] * sec[i] > 0 ? 2 * sec[i - 1] * sec[i] / (sec[i - 1] + sec[i]) : 0);
    m.push(sec[n - 2]);
    for (let i = 0; i < n - 1; i++) {
      const s = sec[i];
      if (Math.abs(s) <= 1e-12) { m[i] = 0; m[i + 1] = 0; continue; }
      const hyp = Math.hypot(m[i] / s, m[i + 1] / s);
      if (hyp > 3) { const sc = 3 / hyp; m[i] *= sc; m[i + 1] *= sc; }
    }
    let out = "M" + coords[0][0].toFixed(1) + "," + coords[0][1].toFixed(1);
    for (let i = 0; i < n - 1; i++) {
      const h = dx[i] / 3, sx = coords[i + 1][0] - coords[i][0], sy = coords[i + 1][1] - coords[i][1];
      out += "c" + h.toFixed(1) + "," + (m[i] * h).toFixed(1) + " " + (sx - h).toFixed(1) + "," + (sy - m[i + 1] * h).toFixed(1) + " " + sx.toFixed(1) + "," + sy.toFixed(1);
    }
    return out;
  }
  function chartPtVal(pt, metric) {
    return metric === "return" ? 100 * (pt.cum_return ?? ((pt.nav ?? 1) - 1)) : Number(pt[metric]);
  }
  // CHANGED: Size the gutter with the rendered labels, including wider currency values.
  function renderHeroYAxis(svg, metric, lo, span) {
    const { width, padL, padT, plotH } = heroPlot;
    const ticks = svgEl("g", {});
    for (let k = 0; k < 4; k++) {
      const y = padT + plotH * k / 3, tv = lo + span * (1 - k / 3);
      const label = svgEl("text", { x: width - 4, y: (y + 3.5).toFixed(2), "text-anchor": "end", class: "chart-axis num" });
      label.textContent = metric === "return" ? (tv >= 0 ? "+" : "") + tv.toFixed(1) + "%" : "¥" + Math.round(tv).toLocaleString("en-US");
      ticks.append(label);
    }
    svg.append(ticks);
    const plotEnd = ticks.getBBox().x - 12;
    const axisLine = (y, cls) => '<line x1="' + padL + '" y1="' + y.toFixed(2) + '" x2="' + plotEnd + '" y2="' + y.toFixed(2) + '" class="' + cls + '"/>';
    let grid = "";
    for (let k = 0; k < 4; k++) grid += axisLine(padT + plotH * k / 3, "chart-grid");
    if (metric !== "total_equity" && lo < 0 && lo + span > 0) {
      grid += axisLine(padT + plotH * (1 - (0 - lo) / span), "chart-zero");
    }
    return { plotW: plotEnd - padL, grid };
  }
  function buildHeroPaneSvg(pane) {
    const metric = pane.dataset.heroMetric;
    const stage = pane.closest(".portfolio-stage");
    const meta = stage ? JSON.parse(stage.dataset.heroMeta || "[]") : [];
    const active = meta.map(([k, name, cls]) => {
      const pts = (navSeries[k] || []).filter(p => metric === "return" || p[metric] != null).slice().sort((a, b) => a.trade_date.localeCompare(b.trade_date));
      return { k, name, cls, pts };
    }).filter(s => s.pts.length >= 2);
    if (!active.length) return; // CHANGED
    const dates = [...new Set(active.flatMap(s => s.pts.map(p => p.trade_date)))].sort();
    const dIdx = new Map(dates.map((d, i) => [d, i]));
    const vals = active.flatMap(s => s.pts.map(p => chartPtVal(p, metric)));
    if (metric !== "total_equity") vals.push(0);
    const vMin = Math.min(...vals), vMax = Math.max(...vals);
    const pad = Math.max(metric === "return" ? 0.25 : 500, (vMax - vMin) * 0.12);
    const { width, height, padL, padT, plotH } = heroPlot; // CHANGED
    const lo = vMin - pad, span = (vMax - vMin) + 2 * pad, baseY = padT + plotH; // CHANGED
    pane.innerHTML = '<div class="hero-legend" role="group" aria-label="点击聚焦单策略对比曲线或切换全部"></div><div class="hero-svg-wrap"><svg viewBox="0 0 ' + width + ' ' + height + '" class="hero-svg" role="img" tabindex="0" aria-label="全策略资金权益对比曲线，使用方向键逐日查看"></svg><div class="chart-tooltip hero-tooltip" hidden></div></div>'; // CHANGED
    const svg = pane.querySelector(".hero-svg"); // CHANGED
    const { plotW, grid } = renderHeroYAxis(svg, metric, lo, span); // CHANGED
    let focusKey = pane.dataset.heroFocus || "ALL";
    if (focusKey !== "ALL" && !active.some(s => s.k === focusKey)) focusKey = "ALL";
    const isAllFocus = focusKey === "ALL";
    let focusCls = isAllFocus ? active[0].cls : (active.find(s => s.k === focusKey) || active[0]).cls;
    let pillsHtml = '<button type="button" class="hero-legend-pill hero-legend-all' + (isAllFocus ? " focused" : "") + '" data-hero-series="ALL" data-series-cls="series-all" aria-pressed="' + isAllFocus + '"><i class="legend-swatch series-all"></i><span>全部</span></button>';
    let areaD = "", curvesHtml = "";
    const denom = Math.max(1, dates.length - 1);
    active.forEach((s, idx) => {
      const pillFocused = !isAllFocus && s.k === focusKey;
      const curveFocused = isAllFocus || s.k === focusKey;
      const lastV = chartPtVal(s.pts[s.pts.length - 1], metric);
      const lastTxt = metric === "return" ? formatSignedPct(lastV) : currency.format(lastV); // CHANGED
      pillsHtml += '<button type="button" class="hero-legend-pill' + (pillFocused ? " focused" : "") + '" data-hero-series="' + escH(s.k) + '" data-series-cls="' + s.cls + '" aria-pressed="' + pillFocused + '"><i class="legend-swatch ' + s.cls + '"></i><span>' + escH(s.name) + '</span><strong class="num">' + escH(lastTxt) + '</strong></button>';
      const coords = s.pts.map(p => [padL + plotW * (dIdx.get(p.trade_date) / denom), padT + plotH * (1 - (chartPtVal(p, metric) - lo) / span)]);
      const ld = monotoneBezierPath(coords), lx = coords[coords.length - 1][0]; // CHANGED
      if (pillFocused || (isAllFocus && idx === 0)) areaD = ld + " L" + lx.toFixed(2) + "," + baseY.toFixed(2) + " L" + coords[0][0].toFixed(2) + "," + baseY.toFixed(2) + " Z";
      const drawCls = curveFocused || s.cls === "series-inc" || s.cls === "series-c1" ? " draw-curve" : "";
      curvesHtml += '<g class="hero-series-group ' + s.cls + (curveFocused ? " focused" : "") + '" data-hero-group="' + escH(s.k) + '" data-x0="' + coords[0][0].toFixed(2) + '" data-x1="' + lx.toFixed(2) + '"><path class="hero-series-line ' + s.cls + drawCls + '" d="' + ld + '"/></g>'; // CHANGED
    });
    let axes = grid; // CHANGED
    [...new Set([0, 1, 2, 3].map(k => Math.round((dates.length - 1) * k / 3)))].forEach(idx => {
      const tx = padL + plotW * (idx / denom), anc = idx === 0 ? "start" : (idx === dates.length - 1 ? "end" : "middle");
      axes += '<text x="' + tx.toFixed(2) + '" y="' + (height - 6) + '" text-anchor="' + anc + '" class="chart-axis date-tick mono">' + escH(dates[idx]) + '</text>'; // CHANGED
    });
    const gid = "hero-grad-" + escH(metric);
    pane.querySelector(".hero-legend").innerHTML = pillsHtml; // CHANGED
    svg.insertAdjacentHTML("afterbegin", '<defs><linearGradient id="' + gid + '" class="' + focusCls + '" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" class="hero-grad-s1"/><stop offset="52%" class="hero-grad-s2"/><stop offset="100%" class="hero-grad-s3"/></linearGradient></defs><path d="' + areaD + '" fill="url(#' + gid + ')" class="hero-area' + (isAllFocus ? "" : " focused") + '" data-hero-area-main data-base-y="' + baseY + '"/>' + axes + '<g class="hero-curves-layer">' + curvesHtml + '</g><line class="hero-crosshair" y1="' + padT + '" y2="' + baseY + '" hidden/><circle class="hero-bench-dot" r="4.2" hidden/><circle class="hero-hover-dot" r="4.8" hidden/>'); // CHANGED
    if (dates.length > 1) wireHeroPane(pane, active, dates, lo, span, plotW); // CHANGED
  }
  function ensureHeroPaneHydrated(pane) {
    if (!pane || !pane.dataset.lazyChart) return;
    delete pane.dataset.lazyChart;
    buildHeroPaneSvg(pane); // CHANGED
  }

  heroBtns.forEach(btn => btn.addEventListener("click", () => {
    heroBtns.forEach(b => { b.classList.toggle("active", b === btn); b.setAttribute("aria-pressed", String(b === btn)); });
    syncSegPill(heroSeg, false);
    heroPanes.forEach(p => {
      const match = p.dataset.heroMetric === btn.dataset.heroChart;
      if (!match && !p.hidden) clearHeroInspect.get(p)?.(); // CHANGED
      p.hidden = !match;
      if (match) {
        ensureHeroPaneHydrated(p);
        if (!reduced) { p.classList.remove("chart-enter"); void p.offsetWidth; p.classList.add("chart-enter"); }
        animateSvgDraw(p);
      }
    });
  }));

  function wireHeroPane(pane, active, dates, lo, span, plotW) { // CHANGED
    const svg = pane.querySelector("svg");
    const wrap = pane.querySelector(".hero-svg-wrap");
    const metric = pane.dataset.heroMetric;
    const pills = [...pane.querySelectorAll(".hero-legend-pill[data-hero-series]")];
    pills.forEach(pill => pill.addEventListener("click", () => {
      const key = pill.dataset.heroSeries;
      const cur = pane.dataset.heroFocus || "ALL";
      if (key === "ALL") { setHeroFocus("ALL"); return; }
      setHeroFocus(cur === key ? "ALL" : key);
    }));

    const curves = svg.querySelector(".hero-curves-layer"); // CHANGED
    // CHANGED: Inspect the same data and scale used to draw the paths.
    const seriesList = active.map(({ k, name, cls, pts }, i) => ({
      key: k, name, cls, pill: pills[i + 1], group: curves.children[i],
      points: new Map(pts.map(pt => [pt.trade_date, pt])),
    }));
    const valOf = pt => chartPtVal(pt, metric); // CHANGED
    const { width, height, padL, padT, plotH } = heroPlot; // CHANGED
    const yOf = pt => padT + plotH * (1 - (valOf(pt) - lo) / span); // CHANGED
    const line = svg.querySelector(".hero-crosshair");
    const dot = svg.querySelector(".hero-hover-dot");
    const bDot = svg.querySelector(".hero-bench-dot");
    const tip = pane.querySelector(".hero-tooltip");
    let curX = padL, curY = padT, curBY = padT, targetX = padL, targetY = padT, targetBY = padT;
    let tipX = 12, tipY = 12, targetTipX = 12, targetTipY = 12, raf = 0, idx = dates.length - 1, hasBenchDot = false;

    // CHANGED: Keep the selected strategy separate from the transient inspection.
    let hovered = null, nextGroup = null;
    function setHovered(item) {
      if (item === hovered) return;
      if (hovered) {
        hovered.pill.classList.remove("hovered");
        hovered.group.classList.remove("hovered");
        curves.insertBefore(hovered.group, nextGroup);
      }
      hovered = item;
      curves.classList.toggle("hovering", Boolean(item));
      if (item) {
        nextGroup = item.group.nextElementSibling;
        item.pill.classList.add("hovered");
        item.group.classList.add("hovered");
        curves.append(item.group);
      }
      updateHeroHeader(item?.key || "ALL");
    }

    // CHANGED: Use render order for overlaps and retain the current curve on a tie.
    function nearestSeries(day, y) {
      let nearest = null, distance = Infinity;
      for (let i = seriesList.length - 1; i >= 0; i--) {
        const item = seriesList[i], point = item.points.get(day);
        if (!point) continue;
        const gap = Math.abs(yOf(point) - y);
        if (gap < distance || (gap === distance && item === hovered)) {
          nearest = item;
          distance = gap;
        }
      }
      return nearest;
    }

    function place(xVal, yVal, byVal, tx, ty) {
      line.setAttribute("x1", xVal.toFixed(2));
      line.setAttribute("x2", xVal.toFixed(2));
      dot.setAttribute("cx", xVal.toFixed(2));
      dot.setAttribute("cy", yVal.toFixed(2));
      if (hasBenchDot) {
        bDot.setAttribute("cx", xVal.toFixed(2));
        bDot.setAttribute("cy", byVal.toFixed(2));
      }
      tip.style.transform = "translate3d(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px,0)";
    }
    function damp() {
      curX += (targetX - curX) * 0.30;
      curY += (targetY - curY) * 0.30;
      curBY += (targetBY - curBY) * 0.30;
      tipX += (targetTipX - tipX) * 0.24;
      tipY += (targetTipY - tipY) * 0.24;
      place(curX, curY, curBY, tipX, tipY);
      if (Math.abs(targetX - curX) > 0.2 || Math.abs(targetY - curY) > 0.2 || Math.abs(targetTipX - tipX) > 0.3) {
        raf = requestAnimationFrame(damp);
      } else {
        place(targetX, targetY, targetBY, targetTipX, targetTipY);
        raf = 0;
      }
    }
    function makeCompareRow(item, deltaHtml) {
      const row = document.createElement("div");
      row.className = "tip-compare-row " + item.cls;
      const bar = document.createElement("i"); bar.className = "tip-bar";
      const body = document.createElement("div"); body.className = "tip-body";
      const lbl = document.createElement("span"); lbl.className = "tip-lbl"; lbl.textContent = item.name;
      const val = document.createElement("strong"); val.className = "tip-val num"; val.textContent = item.txt;
      body.append(lbl, val);
      row.append(bar, body);
      if (deltaHtml) row.append(deltaHtml);
      return row;
    }
    function inspect(candidate, pointerY, legendItem) { // CHANGED
      idx = Math.max(0, Math.min(dates.length - 1, candidate));
      const day = dates[idx];
      const focusKey = pane.dataset.heroFocus || "ALL";
      const allHover = focusKey === "ALL" && (legendItem || pointerY !== undefined); // CHANGED
      const focusItem = allHover ? (legendItem || nearestSeries(day, pointerY)) // CHANGED
        : (seriesList.find(s => s.key === focusKey) || seriesList.find(s => s.points.has(day))); // CHANGED
      if (focusKey === "ALL") setHovered(allHover ? focusItem : null); // CHANGED
      const benchItem = seriesList.find(s => s.key === "A:passive_null");
      const focusPt = focusItem.points.get(day);
      const benchPt = benchItem && benchItem.key !== focusItem.key ? benchItem.points.get(day) : null;
      if (!focusPt) return;

      const fVal = valOf(focusPt);
      targetX = padL + plotW * (idx / (dates.length - 1));
      targetY = yOf(focusPt); // CHANGED
      hasBenchDot = Boolean(benchPt);
      if (benchPt) {
        targetBY = yOf(benchPt); // CHANGED
        bDot.removeAttribute("hidden");
      } else {
        bDot.setAttribute("hidden", "");
      }
      dot.style.setProperty("--focus-col", getComputedStyle(focusItem.group).getPropertyValue("--s-col")); // CHANGED
      const wasHidden = line.hasAttribute("hidden");
      line.removeAttribute("hidden");
      dot.removeAttribute("hidden");

      const fmt = v => metric === "return" ? formatSignedPct(v) : currency.format(v);
      tip.textContent = "";
      const head = document.createElement("div");
      head.className = "tip-head";
      const dEl = document.createElement("strong"); dEl.className = "mono"; dEl.textContent = day;
      const sEl = document.createElement("span"); sEl.className = "muted num"; sEl.textContent = "第 " + (idx + 1) + " 交易日";
      head.append(dEl, sEl);
      tip.append(head);

      const cmp = document.createElement("div");
      cmp.className = "tip-compare";
      let deltaPill = null;
      if (benchPt) {
        const diff = fVal - valOf(benchPt);
        deltaPill = document.createElement("span");
        deltaPill.className = "tip-delta-pill num " + (Math.abs(diff) < 1e-6 ? "neutral" : diff > 0 ? "gain" : "loss");
        deltaPill.textContent = "超额 " + (metric === "return" ? formatSignedPct(diff) : (diff >= 0 ? "+" : "−") + currency.format(Math.abs(diff)));
      }
      cmp.append(makeCompareRow({ ...focusItem, txt: fmt(fVal) }, deltaPill));
      if (benchPt) cmp.append(makeCompareRow({ ...benchItem, txt: fmt(valOf(benchPt)) }, null));
      tip.append(cmp);

      const others = seriesList
        .filter(s => s.key !== focusItem.key && (!benchItem || s.key !== benchItem.key) && s.points.has(day))
        .map(s => ({ ...s, raw: valOf(s.points.get(day)) }))
        .sort((a, b) => b.raw - a.raw);
      if (others.length) {
        const box = document.createElement("div");
        box.className = "tip-other";
        others.forEach(item => {
          const r = document.createElement("div"); r.className = "tip-row num";
          const nm = document.createElement("span"); nm.className = "tip-name";
          const sw = document.createElement("i"); sw.className = "tip-dot " + item.cls;
          nm.append(sw, document.createTextNode(item.name));
          const vl = document.createElement("strong"); vl.textContent = fmt(item.raw);
          r.append(nm, vl);
          box.append(r);
        });
        tip.append(box);
      }

      tip.hidden = false;
      [targetTipX, targetTipY] = computeTipPos(wrap, tip, targetX, width, targetY, height); // CHANGED
      if (allHover || reduced || wasHidden) { // CHANGED
        if (raf) { cancelAnimationFrame(raf); raf = 0; } // CHANGED
        curX = targetX; curY = targetY; curBY = targetBY; tipX = targetTipX; tipY = targetTipY;
        place(targetX, targetY, targetBY, targetTipX, targetTipY);
      } else if (!raf) {
        raf = requestAnimationFrame(damp);
      }
      tip.classList.add("visible");
    }
    function clear() {
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      setHovered(null); // CHANGED
      line.setAttribute("hidden", ""); dot.setAttribute("hidden", ""); bDot.setAttribute("hidden", "");
      tip.classList.remove("visible"); tip.hidden = true;
    }
    // CHANGED: Clear transient focus on mode changes and inspect legend curves directly.
    clearHeroInspect.set(pane, clear);
    seriesList.forEach(item => {
      item.pill.addEventListener("pointerenter", e => {
        if (e.pointerType === "touch" || pane.dataset.heroFocus !== "ALL") return;
        inspect(dates.findLastIndex(day => item.points.has(day)), undefined, item);
      });
      item.pill.addEventListener("pointerleave", clear);
    });
    svg.addEventListener("pointermove", e => {
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      inspect(Math.round((pt.x - padL) / plotW * (dates.length - 1)), pt.y); // CHANGED
    });
    svg.addEventListener("pointerleave", clear);
    svg.addEventListener("pointercancel", clear); // CHANGED
    svg.addEventListener("blur", clear);
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") clear();
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      inspect(tip.hidden ? idx : idx + (e.key === "ArrowRight" ? 1 : -1));
    });
  }
  heroPanes.filter(pane => !pane.hidden).forEach(ensureHeroPaneHydrated); // CHANGED

  // CHANGED: Duplicate real rows once so the translated track can wrap without a seam.
  function observeRecentCycle(feed, track, rows, setCycle) {
    const copies = rows.map(row => {
      const clone = row.cloneNode(true);
      clone.setAttribute("aria-hidden", "true");
      clone.querySelector("button").tabIndex = -1;
      return clone;
    });
    const observer = new ResizeObserver(() => {
      if (!feed.clientHeight) return;
      const top = rows[0].getBoundingClientRect().top;
      const overflowing = rows.at(-1).getBoundingClientRect().bottom - top > feed.clientHeight;
      if (overflowing !== copies[0].isConnected) {
        if (overflowing) track.append(...copies);
        else copies.forEach(row => row.remove());
      }
      feed.classList.toggle("is-looping", overflowing);
      setCycle(overflowing ? copies[0].getBoundingClientRect().top - top : 0);
    });
    observer.observe(feed);
    observer.observe(track);
  }
  // CHANGED: Map a single-finger vertical drag to the same offset as auto-scroll.
  function wireRecentTouch(box, feed, drag, setTouching) {
    let y = null, dragging = false;
    box.addEventListener("touchstart", e => {
      y = e.targetTouches.length === 1 && feed.contains(e.target) && feed.classList.contains("is-looping") ? e.targetTouches[0].clientY : null;
      dragging = false;
      setTouching(true);
    }, { passive: true });
    feed.addEventListener("touchmove", e => {
      if (y === null || e.targetTouches.length !== 1) return;
      const next = e.targetTouches[0].clientY, delta = y - next;
      if (!dragging && Math.abs(delta) < 4) return;
      dragging = true;
      if (e.cancelable) e.preventDefault();
      y = next;
      drag(delta);
    }, { passive: false });
    ["touchend", "touchcancel"].forEach(event => box.addEventListener(event, e => {
      y = null;
      setTouching(e.targetTouches.length > 0);
    }, { passive: true }));
  }
  function autoScrollRecent(box) {
    const feed = box.querySelector(".exec-recent-feed"), track = feed.querySelector(".exec-recent-track"); // CHANGED
    const rows = [...track.querySelectorAll(".exec-recent-row")];
    if (reduced || rows.length < 2) return;
    let cycle = 0, offset = 0, wheel = 0, hovering = false, touching = false, keyboardFocus = false; // CHANGED
    let frame = 0, last = 0, resumeAt = 0;
    const pause = () => { resumeAt = performance.now() + 1000; };
    function paint(y) {
      offset = cycle ? ((y % cycle) + cycle) % cycle : 0;
      track.style.transform = cycle ? "translate3d(0, " + (-offset) + "px, 0)" : "";
    }
    observeRecentCycle(feed, track, rows, length => { cycle = length; paint(offset); });
    new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame);
      if (entry.isIntersecting) { last = 0; frame = requestAnimationFrame(tick); }
    }).observe(feed);
    box.addEventListener("pointerenter", e => { if (e.pointerType !== "touch") hovering = true; });
    box.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") hovering = keyboardFocus = false; });
    feed.addEventListener("wheel", e => {
      if (!cycle || e.ctrlKey || !e.deltaY) return;
      e.preventDefault();
      wheel += e.deltaY * (e.deltaMode === 1 ? rows[0].offsetHeight : e.deltaMode === 2 ? feed.clientHeight : 1);
      pause();
    }, { passive: false });
    wireRecentTouch(box, feed, delta => paint(offset + delta), active => { touching = active; wheel = 0; pause(); });
    feed.addEventListener("focusin", e => {
      keyboardFocus = e.target.matches(":focus-visible");
      if (!cycle || !keyboardFocus) return;
      const row = e.target.closest(".exec-recent-row");
      const top = row.offsetTop, bottom = top + row.offsetHeight;
      if (top < offset + 8 || bottom > offset + feed.clientHeight - 8) paint(Math.max(0, top - 8));
    });
    feed.addEventListener("focusout", () => { keyboardFocus = false; });
    function tick(now) {
      const elapsed = last ? Math.min(now - last, 50) : 0;
      if (cycle && wheel && elapsed) {
        const step = Math.abs(wheel) < 0.1 ? wheel : wheel * (1 - Math.exp(-elapsed / 45));
        wheel -= step;
        paint(offset + step);
      } else if (cycle && elapsed && !hovering && !touching && !keyboardFocus && now >= resumeAt) {
        paint(offset + elapsed * 0.016);
      }
      last = now;
      frame = requestAnimationFrame(tick);
    }
  }
  document.querySelectorAll(".exec-recent-box").forEach(autoScrollRecent);

  // Dual-Track (A / B) Micro-Panel Switcher & Hero Focus Sync
  const microPanel = document.querySelector("[data-micro-panel]");
  if (microPanel) {
    const microSeg = microPanel.querySelector("[data-micro-track-seg]");
    const microBtns = [...microPanel.querySelectorAll("[data-micro-track]")];
    const microPanes = [...microPanel.querySelectorAll("[data-micro-pane]")];
    const microTitleEl = microPanel.querySelector("#micro-panel-title");
    const microSubEl = microPanel.querySelector("#micro-panel-sub");
    const setMicroTrack = (tr, immediate) => {
      const target = tr === "B" ? "B" : "A"; // CHANGED
      microBtns.forEach(b => {
        const on = b.dataset.microTrack === target;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      });
      syncSegPill(microSeg, Boolean(immediate));
      microPanes.forEach(p => { p.hidden = p.dataset.microPane !== target; });
      const activeBtn = microBtns.find(b => b.dataset.microTrack === target);
      if (microTitleEl && activeBtn?.dataset.microTitle) microTitleEl.textContent = activeBtn.dataset.microTitle;
      if (microSubEl && activeBtn?.dataset.microSub) microSubEl.textContent = activeBtn.dataset.microSub;
    };
    microBtns.forEach(btn => btn.addEventListener("click", () => setMicroTrack(btn.dataset.microTrack, false)));
    microPanel.querySelectorAll("[data-micro-focus]").forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.microFocus;
        if (!key) return;
        const visiblePane = heroPanes.find(p => !p.hidden) || heroPanes[0];
        const cur = visiblePane?.dataset.heroFocus || "ALL";
        setHeroFocus(cur === key ? "ALL" : key);
      });
    });
  }

  // Silky Bottom-Center Glass Toast
  const toastEl = document.querySelector("#glass-toast");
  let toastTimer = 0, toastHideTimer = 0;
  function showGlassToast(msg) {
    if (!toastEl) return;
    clearTimeout(toastTimer); clearTimeout(toastHideTimer);
    toastEl.textContent = msg;
    toastEl.classList.remove("closing");
    toastEl.classList.add("entering");
    toastEl.hidden = false;
    requestAnimationFrame(() => toastEl.classList.remove("entering"));
    toastTimer = setTimeout(() => {
      if (reduced) { toastEl.hidden = true; return; }
      toastEl.classList.add("closing");
      toastHideTimer = setTimeout(() => { toastEl.hidden = true; toastEl.classList.remove("closing"); }, 220);
    }, 2200);
  }

  // Copy Execution Instructions + Glass Toast Feedback
  document.querySelectorAll(".copy-btn").forEach(btn => {
    const orig = btn.textContent;
    let timer;
    btn.addEventListener("click", async () => {
      let ok = false;
      try { await navigator.clipboard.writeText(btn.dataset.copy); ok = true; }
      catch {
        const ta = document.createElement("textarea");
        ta.value = btn.dataset.copy; ta.setAttribute("readonly", "");
        ta.style.cssText = "position:fixed;left:0;top:0;opacity:0";
        document.body.append(ta); ta.select();
        try { ok = document.execCommand("copy"); } catch {}
        ta.remove(); btn.focus();
      }
      btn.textContent = ok ? "已复制" : "复制失败";
      btn.classList.toggle("copied", ok);
      showGlassToast(ok ? (orig.includes("全部") ? "已复制全部 14:40 执行单" : "已复制执行指令") : "复制失败，请手动选取");
      clearTimeout(timer);
      timer = setTimeout(() => { btn.textContent = orig; btn.classList.remove("copied"); }, 1400);
    });
  });

  // Master-Detail Strategy Filter, Quick Filter Pills & Column Sorting (Synced across Overview & Holdings Tabs)
  function setPressed(btns, active) {
    btns.forEach(b => { b.classList.toggle("active", b === active); b.setAttribute("aria-pressed", String(b === active)); });
  }
  const actionHoldBody = document.querySelector("#positions-tbody");
  const mirrorHoldBody = document.querySelector("#all-positions-tbody");
  if (actionHoldBody && !actionHoldBody.querySelector("tr[data-book]") && Array.isArray(state?.shadow_summary?.positions) && state.shadow_summary.positions.length) {
    const emptyAct = actionHoldBody.querySelector("[data-empty]");
    const stratMap = {};
    document.querySelectorAll("#view-action .strat-row").forEach(btn => {
      const sk = btn.dataset.seriesKey || "";
      const nm = btn.querySelector(".strat-title strong")?.textContent || botDisplayLabel(...sk.split(":")); // CHANGED
      stratMap[sk] = { idx: btn.dataset.posFilter || "0", name: nm };
    });
    const sellOnlySet = new Set((state?.preview_0845?.sell_only_holdings || []).map(h => h.symbol || h.code_6 || ""));
    const fmtNum = v => Number(v || 0).toLocaleString("en-US");
    const fmtRmb = v => (v == null ? "—" : "¥" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
    const fmtPnl = v => (v == null ? "—" : (Number(v) >= 0 ? "+" : "−") + "¥" + Math.abs(Number(v)).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
    const fmtPct = v => (v == null ? "—" : (Number(v) >= 0 ? "+" : "") + (Number(v) * 100).toFixed(2) + "%");
    state.shadow_summary.positions.forEach(p => {
      const sk = (p.track || "A") + ":" + (p.arm_id || "");
      const bm = stratMap[sk] || { idx: "0", name: botDisplayLabel(p.track, p.arm_id) }; // CHANGED
      const code = p.code_6 || String(p.symbol || "").split(".").pop() || "";
      const stockLbl = (p.name && p.name !== p.symbol) ? p.name : "—";
      const isSo = Boolean(p.so || sellOnlySet.has(p.symbol) || sellOnlySet.has(code));
      const risk = isSo ? "只卖不买" : (p.risk_status || (p.sellable_qty === 0 ? "T+1 锁定" : "正常持仓"));
      const tr = document.createElement("tr");
      tr.dataset.book = bm.idx; tr.dataset.code = code;
      tr.dataset.mv = Number(p.market_value || 0).toFixed(2);
      tr.dataset.pnl = Number(p.unrealized_pnl || 0).toFixed(2);
      tr.dataset.days = String(p.holding_days || 0);
      tr.dataset.risk = isSo ? "1" : "0";
      const mkTd = (lbl, cls) => { const td = document.createElement("td"); td.dataset.label = lbl; if (cls) td.className = cls; return td; };
      const td0 = mkTd("策略账户"); const s0 = document.createElement("strong"); s0.className = "cell-primary"; s0.textContent = bm.name; const sm0 = document.createElement("small"); sm0.className = "cell-sub"; sm0.textContent = (p.track || "A") === "A" ? "主板大资金" : "小额实盘"; td0.append(s0, sm0);
      const td1 = mkTd("股票"); const b1 = document.createElement("button"); b1.type = "button"; b1.className = "stock-link tbl-stock-btn"; b1.dataset.stockModal = code; b1.dataset.stockName = stockLbl; const rpx = p.live_price != null ? p.live_price : p.avg_cost; if (rpx != null) b1.dataset.stockPx = Number(rpx).toFixed(4); if (p.unrealized_pct != null) b1.dataset.stockPct = Number(p.unrealized_pct).toFixed(6); const c1 = document.createElement("code"); c1.className = "mono code-text"; c1.textContent = code; const sm1 = document.createElement("small"); sm1.className = "cell-sub"; sm1.textContent = stockLbl; b1.append(c1, sm1); td1.append(b1);
      const td2 = mkTd("持仓 / T+1可卖", "num tr-right"); td2.append(document.createTextNode(fmtNum(p.qty))); const sm2 = document.createElement("small"); sm2.className = "cell-sub"; sm2.textContent = "可卖 " + (p.sellable_qty != null ? fmtNum(p.sellable_qty) : "—"); td2.append(sm2);
      const td3 = mkTd("成本 / 现价", "num tr-right"); td3.append(document.createTextNode(fmtRmb(p.avg_cost))); const sm3 = document.createElement("small"); sm3.className = "cell-sub"; if (p.price_date) sm3.title = p.price_date; sm3.textContent = fmtRmb(p.live_price); td3.append(sm3);
      const td4 = mkTd("市值 / 仓位", "num tr-right"); td4.append(document.createTextNode(fmtRmb(p.market_value))); const sm4 = document.createElement("small"); sm4.className = "cell-sub"; sm4.textContent = (p.weight_pct != null ? Number(p.weight_pct).toFixed(1) + "%" : "—") + (p.live_price == null && p.market_value != null ? " · 成本估值" : ""); td4.append(sm4);
      const pnlCls = p.unrealized_pnl == null ? "" : (Number(p.unrealized_pnl) > 0 ? "gain" : (Number(p.unrealized_pnl) < 0 ? "loss" : ""));
      const td5 = mkTd("浮动盈亏", "num tr-right" + (pnlCls ? " " + pnlCls : "")); const s5 = document.createElement("strong"); s5.textContent = fmtPnl(p.unrealized_pnl); const sm5 = document.createElement("small"); sm5.textContent = fmtPct(p.unrealized_pct); td5.append(s5, sm5);
      const td6 = mkTd("持有", "num tr-right"); td6.textContent = p.holding_days != null ? p.holding_days + " 天" : "—";
      const td7 = mkTd("开仓依据", "wrap-cell muted"); td7.textContent = p.prov || "—";
      const td8 = mkTd("风控"); const sp8 = document.createElement("span"); sp8.className = "risk-pill" + (isSo ? " flagged" : ""); sp8.textContent = risk; td8.append(sp8);
      tr.append(td0, td1, td2, td3, td4, td5, td6, td7, td8);
      actionHoldBody.insertBefore(tr, emptyAct);
    });
    if (emptyAct) emptyAct.hidden = Boolean(actionHoldBody.querySelector("tr[data-book]"));
  }
  if (actionHoldBody && mirrorHoldBody && !mirrorHoldBody.querySelector("tr[data-book]")) {
    const emptyHold = mirrorHoldBody.querySelector("[data-empty]");
    actionHoldBody.querySelectorAll("tr[data-book]").forEach(row => {
      mirrorHoldBody.insertBefore(row.cloneNode(true), emptyHold);
    });
    if (emptyHold) emptyHold.hidden = Boolean(mirrorHoldBody.querySelector("tr[data-book]"));
  }
  const actionStratList = document.querySelector("#view-action .strat-list");
  const mirrorStratList = document.querySelector("#view-holdings .strat-list");
  if (actionStratList && mirrorStratList && !mirrorStratList.querySelector(".strat-row")) {
    actionStratList.childNodes.forEach(node => mirrorStratList.appendChild(node.cloneNode(true)));
  }
  const explorers = [...document.querySelectorAll("[data-holdings]")];
  let activeBookFilter = "all";
  let syncHeldAnnouncements; // CHANGED
  let activeQuickFilter = "all";
  let activeSortCol = "";
  let activeSortDir = "";
  explorers.forEach(ex => {
    ex.querySelectorAll("tbody tr[data-book]").forEach((r, i) => { r.dataset.origIdx = String(i); });
  });
  function applyHoldingsView() {
    explorers.forEach(sec => {
      const tbody = sec.querySelector("tbody");
      const emptyRow = sec.querySelector("[data-empty]");
      const rows = [...sec.querySelectorAll("tbody tr[data-book]")];
      if (tbody) {
        const ordered = rows.slice().sort((a, b) => {
          if (!activeSortCol || !activeSortDir) return Number(a.dataset.origIdx) - Number(b.dataset.origIdx);
          const va = Number(a.dataset[activeSortCol] || 0), vb = Number(b.dataset[activeSortCol] || 0);
          return activeSortDir === "desc" ? vb - va : va - vb;
        });
        ordered.forEach(r => tbody.insertBefore(r, emptyRow));
      }
      let visible = 0;
      rows.forEach(r => {
        const matchBook = activeBookFilter === "all" || r.dataset.book === activeBookFilter;
        const pnl = Number(r.dataset.pnl || 0);
        const matchQuick = activeQuickFilter === "all"
          || (activeQuickFilter === "gain" && pnl > 0)
          || (activeQuickFilter === "loss" && pnl < 0)
          || (activeQuickFilter === "risk" && r.dataset.risk === "1");
        r.hidden = !(matchBook && matchQuick);
        if (!r.hidden) visible++;
      });
      if (emptyRow) emptyRow.hidden = visible > 0;
      const out = sec.querySelector("output");
      if (out) out.value = visible + " 条";
      const allBtns = [...sec.querySelectorAll("[data-pos-filter]")];
      const matched = allBtns.find(b => b.dataset.posFilter === activeBookFilter);
      setPressed(allBtns, matched);
      const qfSeg = sec.querySelector("[data-holdings-quick-filter]");
      const qfBtns = [...sec.querySelectorAll("[data-hqf]")];
      const qfMatch = qfBtns.find(b => b.dataset.hqf === activeQuickFilter);
      if (qfMatch) { setPressed(qfBtns, qfMatch); syncSegPill(qfSeg, false); }
      sec.querySelectorAll("[data-sort-col]").forEach(btn => {
        const isAct = btn.dataset.sortCol === activeSortCol && Boolean(activeSortDir);
        btn.classList.toggle("active", isAct);
        if (isAct) btn.dataset.sortDir = activeSortDir;
        else delete btn.dataset.sortDir;
      });
      const lbl = sec.querySelector("[data-active-book-label]");
      if (lbl) {
        const titleEl = matched && matched.querySelector(".strat-title strong");
        lbl.textContent = activeBookFilter === "all" ? "全部策略 · 按账户与标的汇总" : (titleEl ? titleEl.textContent + " · 独立持仓明细" : "当前策略持仓明细");
      }
    });
  }
  explorers.forEach(ex => {
    ex.querySelectorAll("[data-pos-filter]").forEach(btn => {
      btn.addEventListener("click", () => {
        const nextBook = btn.dataset.posFilter;
        activeBookFilter = (nextBook !== "all" && activeBookFilter === nextBook) ? "all" : nextBook;
        const seriesKey = btn.dataset.seriesKey;
        if (activeBookFilter === "all") setHeroFocus("ALL");
        else if (seriesKey) setHeroFocus(seriesKey);
        applyHoldingsView();
        syncHeldAnnouncements?.(); // CHANGED
      });
    });
    ex.querySelectorAll("[data-hqf]").forEach(btn => {
      btn.addEventListener("click", () => { activeQuickFilter = btn.dataset.hqf; applyHoldingsView(); });
    });
    ex.querySelectorAll("[data-sort-col]").forEach(btn => {
      btn.addEventListener("click", () => {
        const col = btn.dataset.sortCol;
        if (activeSortCol !== col) { activeSortCol = col; activeSortDir = "desc"; }
        else if (activeSortDir === "desc") { activeSortDir = "asc"; }
        else { activeSortCol = ""; activeSortDir = ""; }
        applyHoldingsView();
      });
    });
  });

  // Shadow Date Filter & Custom Apple Liquid Glass Calendar Popover
  const dateWrap = document.querySelector("#shadow-date-filters");
  const dateSeg = dateWrap.querySelector(".seg-mini");
  const dateBtns = [...dateWrap.querySelectorAll("[data-date-mode]")];
  const datePickBtn = document.querySelector("#blotter-date-pick");
  const datePickLbl = document.querySelector("#date-pick-label");
  const datePop = document.querySelector("#date-popover");
  const calGrid = document.querySelector("#cal-grid");
  const calMonthLbl = document.querySelector("#cal-month-lbl");
  const latestDate = dateWrap.dataset.today || state.trade_date || "2026-12-04";
  const tradingDateSet = new Set(); // CHANGED
  // CHANGED: Use the mounted history instead of embedding another copy of its dates.
  document.querySelectorAll("#blotter-tbody .date-row, #closed-tbody .date-row").forEach(row => {
    if (row.dataset.tradeDate) tradingDateSet.add(row.dataset.tradeDate);
  });
  const sortedTradeDates = [...tradingDateSet].sort();
  const firstShadowDate = sortedTradeDates[0] || latestDate;
  const prevTradeDate = sortedTradeDates.filter(d => d < latestDate).at(-1) || latestDate; // CHANGED
  let selectedCalDate = (datePickBtn && datePickBtn.dataset.value) || latestDate;
  let calViewYear = Number(selectedCalDate.slice(0, 4)) || 2026;
  let calViewMonth = (Number(selectedCalDate.slice(5, 7)) || 12) - 1;
  let datePopTimer = 0;

  function setDatePopOpen(open) {
    if (!datePop || !datePickBtn) return;
    clearTimeout(datePopTimer);
    datePickBtn.setAttribute("aria-expanded", String(open));
    if (open) {
      if (typeof closeSharedDatePop === "function") closeSharedDatePop();
      setPulseOpen(false);
      if (typeof closeCmd === "function") closeCmd();
      renderCalendar();
      if (window.innerWidth <= 680) {
        const bRect = datePickBtn.getBoundingClientRect();
        datePop.style.top = Math.max(72, Math.min(window.innerHeight - 360, bRect.bottom + 8)).toFixed(1) + "px";
      } else {
        datePop.style.top = "";
      }
      datePop.classList.remove("closing");
      datePop.classList.add("entering");
      datePop.hidden = false;
      requestAnimationFrame(() => datePop.classList.remove("entering"));
    } else if (!datePop.hidden) {
      if (reduced) { datePop.hidden = true; return; }
      datePop.classList.add("closing");
      datePopTimer = setTimeout(() => { datePop.hidden = true; datePop.classList.remove("closing"); }, 145);
    }
  }
  function renderCalendar() {
    if (!calGrid || !calMonthLbl) return;
    calMonthLbl.textContent = calViewYear + " 年 " + (calViewMonth + 1) + " 月";
    calGrid.textContent = "";
    const firstOfMonth = new Date(Date.UTC(calViewYear, calViewMonth, 1));
    const startOffset = (firstOfMonth.getUTCDay() + 6) % 7;
    const gridStart = new Date(Date.UTC(calViewYear, calViewMonth, 1 - startOffset));
    for (let i = 0; i < 42; i++) {
      const cur = new Date(gridStart.getTime() + i * 86400000);
      const iso = cur.toISOString().slice(0, 10);
      const inMonth = cur.getUTCMonth() === calViewMonth;
      const hasData = tradingDateSet.has(iso); // CHANGED
      const isToday = iso === latestDate; // CHANGED
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cal-day";
      if (!inMonth) btn.classList.add("cal-out");
      if (!hasData && !isToday) { btn.classList.add("cal-unavailable"); btn.disabled = true; } // CHANGED
      if (isToday) btn.classList.add("is-today"); // CHANGED
      if (hasData) btn.classList.add("has-data"); // CHANGED
      if (iso === selectedCalDate) btn.classList.add("selected");
      btn.dataset.calDate = iso;
      btn.textContent = String(cur.getUTCDate());
      btn.setAttribute("aria-label", iso + (hasData ? " 有数据" : " 无数据")); // CHANGED
      if (hasData || isToday) { // CHANGED
        btn.addEventListener("click", () => selectCalendarDate(iso));
      }
      calGrid.append(btn);
    }
  }
  function selectCalendarDate(iso) {
    selectedCalDate = iso;
    calViewYear = Number(iso.slice(0, 4)) || calViewYear;
    calViewMonth = (Number(iso.slice(5, 7)) - 1);
    if (datePickBtn) datePickBtn.dataset.value = iso;
    if (iso === latestDate) filterDate("today", dateBtns[0]);
    else filterDate("date", null);
    setDatePopOpen(false);
  }
  const sharedCalPop = document.querySelector("#shared-date-popover");
  const sharedCalGrid = document.querySelector("#shared-cal-grid");
  const sharedCalMonthLbl = document.querySelector("#shared-cal-month-lbl");
  const sharedCalAllBtn = document.querySelector('[data-shared-cal-quick="all"]');
  const sharedCalPrevBtn = document.querySelector('[data-shared-cal-quick="prev"]');
  const sharedCalFirstBtn = document.querySelector('[data-shared-cal-quick="first"]');
  let activeCalCtx = null;
  let sharedCalTimer = 0;

  function positionSharedCal() {
    if (!sharedCalPop || !activeCalCtx || !activeCalCtx.trig) return;
    const bRect = activeCalCtx.trig.getBoundingClientRect();
    if (window.innerWidth <= 680) {
      sharedCalPop.style.left = "";
      sharedCalPop.style.top = Math.max(72, Math.min(window.innerHeight - 360, bRect.bottom + 8)).toFixed(1) + "px";
      sharedCalPop.style.transformOrigin = "top center";
      return;
    }
    const popW = sharedCalPop.offsetWidth || 292;
    const popH = sharedCalPop.offsetHeight || 340;
    const left = Math.max(12, Math.min(window.innerWidth - popW - 12, bRect.right - popW));
    const roomBelow = window.innerHeight - bRect.bottom - 12;
    const placeAbove = roomBelow < popH && bRect.top > popH + 16;
    const top = placeAbove
      ? Math.max(12, bRect.top - popH - 8)
      : Math.max(12, Math.min(window.innerHeight - popH - 12, bRect.bottom + 8));
    sharedCalPop.style.left = left.toFixed(1) + "px";
    sharedCalPop.style.top = top.toFixed(1) + "px";
    sharedCalPop.style.transformOrigin = placeAbove ? "bottom right" : "top right";
  }

  function renderSharedCal() {
    if (!sharedCalGrid || !sharedCalMonthLbl || !activeCalCtx) return;
    const y = activeCalCtx.viewYear, m = activeCalCtx.viewMonth;
    sharedCalMonthLbl.textContent = y + " 年 " + (m + 1) + " 月";
    sharedCalGrid.textContent = "";
    const firstOfMonth = new Date(Date.UTC(y, m, 1));
    const startOffset = (firstOfMonth.getUTCDay() + 6) % 7;
    const gridStart = new Date(Date.UTC(y, m, 1 - startOffset));
    for (let i = 0; i < 42; i++) {
      const cur = new Date(gridStart.getTime() + i * 86400000);
      const iso = cur.toISOString().slice(0, 10);
      const inMonth = cur.getUTCMonth() === m;
      const hasData = activeCalCtx.dateSet.has(iso);
      const isToday = iso === activeCalCtx.today; // CHANGED
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cal-day";
      if (!inMonth) btn.classList.add("cal-out");
      if (!hasData && !isToday) { btn.classList.add("cal-unavailable"); btn.disabled = true; } // CHANGED
      if (hasData) btn.classList.add("has-data"); // CHANGED
      if (isToday) btn.classList.add("is-today"); // CHANGED
      if (iso === activeCalCtx.value) btn.classList.add("selected");
      btn.dataset.calDate = iso;
      btn.textContent = String(cur.getUTCDate());
      btn.setAttribute("aria-label", iso + (hasData ? " 有数据" : " 无数据"));
      if (hasData || isToday) { // CHANGED
        btn.addEventListener("click", () => {
          activeCalCtx.applyVal(iso);
          closeSharedCal();
        });
      }
      sharedCalGrid.append(btn);
    }
    if (sharedCalAllBtn) {
      sharedCalAllBtn.hidden = !activeCalCtx.includeAll;
      sharedCalAllBtn.classList.toggle("active", activeCalCtx.includeAll && !activeCalCtx.value);
    }
    if (sharedCalPrevBtn) sharedCalPrevBtn.disabled = activeCalCtx.dates.length < 2 && Boolean(activeCalCtx.value);
    if (sharedCalFirstBtn) sharedCalFirstBtn.disabled = !activeCalCtx.dates.length;
  }

  function closeSharedCal(onlyKey, restoreFocus) {
    if (!sharedCalPop || sharedCalPop.hidden) return;
    if (onlyKey && (!activeCalCtx || activeCalCtx.key !== onlyKey)) return;
    const prevTrig = activeCalCtx && activeCalCtx.trig;
    if (prevTrig) prevTrig.setAttribute("aria-expanded", "false");
    clearTimeout(sharedCalTimer);
    activeCalCtx = null;
    if (reduced) { sharedCalPop.hidden = true; if (restoreFocus && prevTrig) prevTrig.focus(); return; }
    sharedCalPop.classList.add("closing");
    sharedCalTimer = setTimeout(() => {
      sharedCalPop.hidden = true;
      sharedCalPop.classList.remove("closing");
      if (restoreFocus && prevTrig) prevTrig.focus();
    }, 145);
  }
  closeSharedDatePop = closeSharedCal;

  function openSharedCalFor(ctx) {
    if (!sharedCalPop || !ctx || !(ctx.today || ctx.dates.length)) return; // CHANGED
    clearTimeout(sharedCalTimer);
    if (activeCalCtx && activeCalCtx.trig && activeCalCtx.trig !== ctx.trig) {
      activeCalCtx.trig.setAttribute("aria-expanded", "false");
    }
    if (ctx.key !== "pulse") setPulseOpen(false);
    setDatePopOpen(false);
    const refIso = ctx.value || ctx.today || ctx.dates[0]; // CHANGED
    ctx.viewYear = Number(refIso.slice(0, 4)) || 2026;
    ctx.viewMonth = (Number(refIso.slice(5, 7)) || 12) - 1;
    activeCalCtx = ctx;
    if (ctx.trig) ctx.trig.setAttribute("aria-expanded", "true");
    renderSharedCal();
    sharedCalPop.classList.remove("closing");
    sharedCalPop.classList.add("entering");
    sharedCalPop.hidden = false;
    positionSharedCal();
    requestAnimationFrame(() => {
      positionSharedCal();
      sharedCalPop.classList.remove("entering");
    });
  }

  if (sharedCalPop) {
    sharedCalPop.addEventListener("click", e => e.stopPropagation());
    document.querySelectorAll("[data-shared-cal-nav]").forEach(btn => btn.addEventListener("click", () => {
      if (!activeCalCtx) return;
      const delta = Number(btn.dataset.sharedCalNav) || 0;
      activeCalCtx.viewMonth += delta;
      if (activeCalCtx.viewMonth < 0) { activeCalCtx.viewMonth = 11; activeCalCtx.viewYear--; }
      else if (activeCalCtx.viewMonth > 11) { activeCalCtx.viewMonth = 0; activeCalCtx.viewYear++; }
      renderSharedCal();
    }));
    document.querySelectorAll("[data-shared-cal-quick]").forEach(btn => btn.addEventListener("click", () => {
      if (!activeCalCtx || !activeCalCtx.dates.length) return;
      const q = btn.dataset.sharedCalQuick;
      const ds = activeCalCtx.dates;
      let target = ds[0];
      if (q === "all") target = "";
      else if (q === "first") target = ds[ds.length - 1];
      else if (q === "prev") {
        const idx = ds.indexOf(activeCalCtx.value);
        target = !activeCalCtx.value ? ds[0] : (idx >= 0 && idx < ds.length - 1 ? ds[idx + 1] : ds[ds.length - 1]);
      }
      activeCalCtx.applyVal(target);
      closeSharedCal();
    }));
    document.addEventListener("click", e => {
      if (!sharedCalPop.hidden && !sharedCalPop.contains(e.target) && !(activeCalCtx && activeCalCtx.trig && activeCalCtx.trig.contains(e.target))) {
        closeSharedCal();
      }
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && !sharedCalPop.hidden) closeSharedCal(null, true);
    });
    window.addEventListener("resize", () => { if (!sharedCalPop.hidden) positionSharedCal(); }, { passive: true });
    window.addEventListener("scroll", () => { if (!sharedCalPop.hidden) positionSharedCal(); }, { passive: true });
  }

  function bindDateSwitcher(key, dates, onChange) {
    const wrap = document.querySelector('[data-date-switcher="' + key + '"]');
    if (!wrap) return null;
    const seg = wrap.querySelector(".seg-mini");
    const todayBtn = wrap.querySelector('[data-ds-mode="today"]');
    const allBtn = wrap.querySelector('[data-ds-mode="all"]');
    const trig = wrap.querySelector("[data-ds-trigger]");
    const lbl = wrap.querySelector("[data-ds-label]");
    const today = wrap.dataset.today || state.trade_date || ""; // CHANGED
    const ctx = {
      key,
      wrap,
      trig,
      dates,
      dateSet: new Set(dates),
      today, // CHANGED
      includeAll: true,
      value: wrap.dataset.value || (trig ? trig.dataset.value || "" : ""),
      viewYear: 2026,
      viewMonth: 11,
      applyVal: null,
    };
    const renderTrigger = (val, immediate) => {
      ctx.value = val;
      wrap.dataset.value = val;
      const hasDates = Boolean(today || dates.length); // CHANGED
      const isAll = hasDates && !val;
      const isToday = Boolean(val && val === today); // CHANGED
      const isCustom = Boolean(hasDates && val && !isToday);
      if (todayBtn) {
        todayBtn.classList.toggle("active", isToday);
        todayBtn.setAttribute("aria-pressed", String(isToday));
      }
      if (allBtn) {
        allBtn.classList.toggle("active", isAll);
        allBtn.setAttribute("aria-pressed", String(isAll));
      }
      syncSegPill(seg, Boolean(immediate) || wrap.offsetWidth === 0);
      if (trig) {
        trig.dataset.value = val;
        trig.classList.toggle("active", isCustom);
      }
      if (lbl) lbl.textContent = !hasDates ? "暂无日期" : (val ? val.replace(/-/g, "/") : "选择日期");
    };
    let userPicked = false;
    const applyVal = (val, isUser) => {
      if (isUser) userPicked = true;
      renderTrigger(val, false);
      onChange(val);
    };
    ctx.applyVal = val => applyVal(val, true);
    if (todayBtn) todayBtn.addEventListener("click", () => {
      closeSharedCal();
      if (ctx.today) applyVal(ctx.today, true); // CHANGED
    });
    if (allBtn) allBtn.addEventListener("click", () => {
      closeSharedCal();
      applyVal("", true);
    });
    if (trig) trig.addEventListener("click", e => {
      e.stopPropagation();
      const sameOpen = sharedCalPop && !sharedCalPop.hidden && !sharedCalPop.classList.contains("closing") && activeCalCtx && activeCalCtx.trig === trig;
      if (sameOpen) closeSharedCal();
      else openSharedCalFor(ctx);
    });
    renderTrigger(ctx.value, true);
    return {
      setValue(val) {
        renderTrigger(val || "", true);
      },
      applyValue(val, isUser = false) { // CHANGED
        applyVal(val, isUser);
      },
      setDates(nextDates) {
        ctx.dates = Array.isArray(nextDates) ? [...nextDates] : [];
        ctx.dateSet = new Set(ctx.dates);
        if (activeCalCtx === ctx && sharedCalPop && !sharedCalPop.hidden) renderSharedCal();
      },
      setToday(nextToday) {
        ctx.today = nextToday || "";
        wrap.dataset.today = ctx.today;
        renderTrigger(ctx.value, true);
      },
      getValue() {
        return ctx.value;
      },
      getToday() {
        return ctx.today;
      },
      hasUserPicked() {
        return userPicked;
      },
    };
  }
  ["blotter", "closed"].forEach(name => {
    const tbody = document.querySelector("#" + name + "-tbody");
    if (!tbody) return;
    tbody.addEventListener("click", e => {
      const btn = e.target.closest(".rationale-toggle");
      if (!btn) return;
      const row = btn.closest("tr.date-row");
      const sub = row && row.nextElementSibling;
      if (!sub || !sub.classList.contains("rationale-subrow")) return;
      const open = btn.getAttribute("aria-expanded") !== "true";
      btn.setAttribute("aria-expanded", String(open));
      row.classList.toggle("rationale-open", open);
      sub.hidden = !open;
    });
  });
  const tableSwitchers = {};
  function filterTableByDate(name, target) {
    const tbody = document.querySelector("#" + name + "-tbody");
    if (!tbody) return;
    const rows = [...tbody.querySelectorAll(".date-row")];
    rows.forEach(r => {
      const isHidden = Boolean(target && r.dataset.tradeDate !== target);
      r.hidden = isHidden;
      const sub = r.nextElementSibling;
      if (sub && sub.classList.contains("rationale-subrow")) {
        const btn = r.querySelector(".rationale-toggle");
        const isOpen = !isHidden && btn && btn.getAttribute("aria-expanded") === "true";
        sub.hidden = !isOpen;
        if (isHidden && btn) {
          btn.setAttribute("aria-expanded", "false");
          r.classList.remove("rationale-open");
        }
      }
    });
    const visible = rows.filter(r => !r.hidden);
    const emptyEl = tbody.querySelector("[data-empty]");
    if (emptyEl) { // CHANGED
      emptyEl.hidden = visible.length > 0;
      emptyEl.firstElementChild.textContent = emptyDateMessage(target, name === "blotter" ? "暂无委托或成交。" : "暂无已平仓记录。");
    }
    const filled = visible.filter(r => r.dataset.status === "FILLED").length;
    const net = visible.reduce((sum, r) => sum + Number(r.dataset.net || 0), 0);
    const cntEl = document.querySelector("#" + name + "-count");
    if (cntEl) {
      cntEl.textContent = visible.length + " 笔 · " + (name === "blotter" ? filled + " 笔成交" : "净盈亏 " + currency.format(net));
    }
    const wrap = tbody.closest(".table-wrap");
    if (wrap) wrap.scrollTop = 0;
  }
  ["blotter", "closed"].forEach(name => {
    const tbody = document.querySelector("#" + name + "-tbody");
    const dates = tbody ? [...new Set([...tbody.querySelectorAll(".date-row")].map(r => r.dataset.tradeDate).filter(Boolean))].sort().reverse() : [];
    tableSwitchers[name] = bindDateSwitcher(name, dates, val => {
      setPressed(dateBtns, null);
      syncSegPill(dateSeg, false);
      if (datePickBtn) datePickBtn.classList.remove("active");
      filterTableByDate(name, val);
    });
  });
  function filterDate(mode, selected) {
    setPressed(dateBtns, selected);
    syncSegPill(dateSeg, false);
    if (datePickBtn) datePickBtn.classList.toggle("active", mode === "date");
    const target = mode === "today" ? latestDate : mode === "date" ? selectedCalDate : "";
    if (datePickLbl) datePickLbl.textContent = target ? target.replace(/-/g, "/") : "选择日期";
    ["blotter", "closed"].forEach(name => {
      filterTableByDate(name, target);
      if (tableSwitchers[name]) tableSwitchers[name].setValue(target);
    });
  }
  dateBtns.forEach(b => b.addEventListener("click", () => {
    setDatePopOpen(false);
    filterDate(b.dataset.dateMode, b);
  }));
  if (datePickBtn && datePop) {
    datePickBtn.addEventListener("click", e => {
      e.stopPropagation();
      setDatePopOpen(datePop.hidden || datePop.classList.contains("closing"));
    });
    datePop.addEventListener("click", e => e.stopPropagation());
    document.querySelectorAll("[data-cal-nav]").forEach(btn => btn.addEventListener("click", () => {
      const delta = Number(btn.dataset.calNav) || 0;
      calViewMonth += delta;
      if (calViewMonth < 0) { calViewMonth = 11; calViewYear--; }
      else if (calViewMonth > 11) { calViewMonth = 0; calViewYear++; }
      renderCalendar();
    }));
    document.querySelectorAll("[data-cal-quick]").forEach(btn => btn.addEventListener("click", () => {
      const q = btn.dataset.calQuick;
      selectCalendarDate(q === "first" ? firstShadowDate : q === "prev" ? prevTradeDate : latestDate);
    }));
    document.addEventListener("click", e => {
      if (!datePop.hidden && !datePop.contains(e.target) && !datePickBtn.contains(e.target)) setDatePopOpen(false);
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && !datePop.hidden) { setDatePopOpen(false); datePickBtn.focus(); }
    });
  }
  filterDate("today", dateBtns[0]);

  // Shadow Multi-Strategy Chart Metric Toggle, Hero-Style Click-to-Solo & Sorted Floating Crosshair Tooltip
  const shadowMetricBtns = [...document.querySelectorAll("[data-chart]")];
  const shadowMetricSeg = shadowMetricBtns[0] && shadowMetricBtns[0].closest(".seg-mini");
  const shadowPanes = [...document.querySelectorAll("[data-metric]")];
  const clearShadowInspect = new WeakMap();
  function applyShadowPaneFocus(pane, seriesKey) {
    const svg = pane.querySelector("svg");
    const legendBtns = [...pane.querySelectorAll(".legend-pill[data-series]")];
    if (!svg || !legendBtns.length) return;
    const isAll = !seriesKey || seriesKey === "ALL" || !legendBtns.some(b => b.dataset.series === seriesKey);
    const effKey = isAll ? "ALL" : seriesKey;
    clearShadowInspect.get(pane)?.();
    pane.dataset.shadowFocus = effKey;
    legendBtns.forEach(b => {
      const on = b.dataset.series === effKey;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    const curvesLayer = svg.querySelector(".curves-layer");
    svg.querySelectorAll("[data-series-group]").forEach(grp => {
      const k = grp.dataset.seriesGroup;
      const focused = !isAll && k === effKey;
      const muted = !isAll && k !== effKey;
      grp.classList.toggle("muted-series", muted);
      grp.classList.toggle("focused-series", focused);
      if (focused && curvesLayer) curvesLayer.appendChild(grp);
    });
    const grad = svg.querySelector("linearGradient");
    const activeBtn = legendBtns.find(b => b.dataset.series === effKey);
    if (grad) grad.setAttribute("class", isAll ? "series-c1" : (activeBtn?.dataset.seriesCls || "series-c1"));
    svg.querySelectorAll("[data-series-area]").forEach(area => {
      const k = area.dataset.seriesArea;
      const showArea = isAll ? area.classList.contains("series-c1") : k === effKey;
      area.classList.toggle("muted-series", !showArea);
    });
  }
  function setShadowFocus(seriesKey) {
    const target = seriesKey || "ALL";
    shadowPanes.forEach(pane => {
      if (pane.dataset.lazyChart) {
        pane.dataset.shadowFocus = target;
        return;
      }
      applyShadowPaneFocus(pane, target);
    });
  }
  function buildShadowPaneSvg(pane) {
    const metric = pane.dataset.metric;
    const panel = pane.closest(".chart-panel");
    const meta = panel ? JSON.parse(panel.dataset.shadowMeta || "[]") : [];
    const active = meta.map(([k, lbl, cls]) => {
      const pts = (navSeries[k] || []).filter(p => metric === "return" || p[metric] != null).slice().sort((a, b) => a.trade_date.localeCompare(b.trade_date));
      return { k, lbl: state.bot_labels?.[k] || lbl, cls, pts }; // CHANGED
    }).filter(s => s.pts.length > 0);
    if (!active.length) return false;
    const dates = [...new Set(active.flatMap(s => s.pts.map(p => p.trade_date)))].sort();
    const dIdx = new Map(dates.map((d, i) => [d, i]));
    const vals = active.flatMap(s => s.pts.map(p => chartPtVal(p, metric)));
    if (metric !== "total_equity") vals.push(0);
    const lo0 = Math.min(...vals), hi0 = Math.max(...vals);
    const pad = Math.max(metric === "return" ? 0.25 : 500, (hi0 - lo0) * 0.1), vMin = lo0 - pad, span = (hi0 - lo0) + 2 * pad;
    const padL = 64, padT = 18, plotW = 1196, plotH = 278, baseY = padT + plotH, denom = dates.length - 1;
    const rawFocus = pane.dataset.shadowFocus || "ALL";
    const focusKey = rawFocus !== "ALL" && active.some(s => s.k === rawFocus) ? rawFocus : "ALL";
    const isAllFocus = focusKey === "ALL";
    const focusCls = isAllFocus ? "series-c1" : ((active.find(s => s.k === focusKey) || active[0]).cls || "series-c1");
    pane.dataset.shadowFocus = focusKey;
    let legendHtml = '<button type="button" class="legend-pill legend-pill-all' + (isAllFocus ? " active" : "") + '" data-series="ALL" data-series-cls="series-all" aria-pressed="' + isAllFocus + '"><i class="legend-swatch series-all"></i><span>全部</span></button>';
    let areasHtml = "", curvesHtml = "";
    active.forEach(s => {
      const pillActive = !isAllFocus && s.k === focusKey;
      const muted = !isAllFocus && s.k !== focusKey;
      const grpCls = "series-group" + (muted ? " muted-series" : "") + (pillActive ? " focused-series" : "");
      const lastV = chartPtVal(s.pts[s.pts.length - 1], metric);
      const lastTxt = metric === "return" ? formatSignedPct(lastV) : currency.format(lastV); // CHANGED
      legendHtml += '<button type="button" class="legend-pill' + (pillActive ? " active" : "") + '" data-series="' + escH(s.k) + '" data-series-cls="' + s.cls + '" aria-pressed="' + pillActive + '"><i class="legend-swatch ' + s.cls + '"></i><span>' + escH(s.lbl) + '</span><strong class="legend-val num">' + escH(lastTxt) + '</strong></button>';
      const coords = s.pts.map(p => [padL + plotW * (denom > 0 ? dIdx.get(p.trade_date) / denom : 0.5), padT + plotH * (1 - (chartPtVal(p, metric) - vMin) / span)]);
      if (coords.length === 1) {
        curvesHtml += '<g class="' + grpCls + '" data-series-group="' + escH(s.k) + '"><circle class="chart-series ' + s.cls + '" cx="' + coords[0][0].toFixed(2) + '" cy="' + coords[0][1].toFixed(2) + '" r="3.4"/></g>';
        return;
      }
      const ld = monotoneBezierPath(coords), lx = coords[coords.length - 1][0], ly = coords[coords.length - 1][1];
      const showArea = isAllFocus ? s.cls === "series-c1" : s.k === focusKey;
      areasHtml += '<path d="' + ld + ' L' + lx.toFixed(2) + ',' + baseY.toFixed(2) + ' L' + coords[0][0].toFixed(2) + ',' + baseY.toFixed(2) + ' Z" class="chart-area ' + s.cls + (showArea ? "" : " muted-series") + '" data-series-area="' + escH(s.k) + '" fill="url(#shadow-grad-' + escH(metric) + ')"/>';
      const drawCls = s.cls === "series-inc" || s.cls === "series-c1" ? " draw-curve" : "";
      curvesHtml += '<g class="' + grpCls + '" data-series-group="' + escH(s.k) + '"><path class="chart-series ' + s.cls + drawCls + '" d="' + ld + '"/><circle class="chart-end ' + s.cls + '" cx="' + lx.toFixed(2) + '" cy="' + ly.toFixed(2) + '" r="3.4"/></g>';
    });
    let axes = "";
    for (let i = 0; i < 5; i++) {
      const y = padT + plotH * i / 4, tv = vMin + span * (1 - i / 4), lbl = metric === "return" ? (tv >= 0 ? "+" : "") + tv.toFixed(1) + "%" : "¥" + Math.round(tv).toLocaleString("en-US");
      axes += '<line x1="64.0" y1="' + y.toFixed(2) + '" x2="1260.0" y2="' + y.toFixed(2) + '" class="chart-grid"/><text x="52.0" y="' + (y + 4).toFixed(2) + '" text-anchor="end" class="chart-axis num">' + escH(lbl) + '</text>';
    }
    if (metric !== "total_equity" && vMin < 0 && vMin + span > 0) {
      const zy = padT + plotH * (1 - (0 - vMin) / span);
      axes += '<line x1="64.0" y1="' + zy.toFixed(2) + '" x2="1260.0" y2="' + zy.toFixed(2) + '" class="chart-zero"/>';
    }
    [...new Set([0, 1, 2, 3, 4].map(i => Math.round(Math.max(0, denom) * i / 4)))].forEach(idx => {
      const x = padL + plotW * (denom > 0 ? idx / denom : 0.5);
      axes += '<text x="' + x.toFixed(2) + '" y="324" text-anchor="middle" class="chart-axis date-tick mono">' + escH(dates[idx]) + '</text>';
    });
    pane.innerHTML = '<div class="chart-legend" role="group" aria-label="点击聚焦单策略对比曲线或切换全部">' + legendHtml + '</div><div class="svg-chart-wrap"><svg viewBox="0 0 1280 338" class="svg-chart" aria-label="各策略表现，使用方向键查看每日数据" role="img" tabindex="0"><defs><linearGradient id="shadow-grad-' + escH(metric) + '" class="' + focusCls + '" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" class="shadow-grad-s1"/><stop offset="48%" class="shadow-grad-s2"/><stop offset="100%" class="shadow-grad-s3"/></linearGradient></defs><g class="areas-layer">' + areasHtml + '</g>' + axes + '<g class="curves-layer">' + curvesHtml + '</g><path class="chart-crosshair" hidden/></svg><div class="chart-tooltip" hidden></div></div>';
    return true;
  }
  function ensureShadowPaneHydrated(pane) {
    if (!pane || !pane.dataset.lazyChart) return;
    delete pane.dataset.lazyChart;
    if (buildShadowPaneSvg(pane)) {
      wireShadowPane(pane);
      applyShadowPaneFocus(pane, pane.dataset.shadowFocus || "ALL");
    }
  }
  shadowMetricBtns.forEach(btn => btn.addEventListener("click", () => {
    setPressed(shadowMetricBtns, btn);
    syncSegPill(shadowMetricSeg, false);
    shadowPanes.forEach(p => {
      const match = p.dataset.metric === btn.dataset.chart;
      if (!match && !p.hidden) clearShadowInspect.get(p)?.();
      p.hidden = !match;
      if (match) {
        ensureShadowPaneHydrated(p);
        if (!reduced) { p.classList.remove("chart-enter"); void p.offsetWidth; p.classList.add("chart-enter"); }
        animateSvgDraw(p);
      }
    });
  }));

  function wireShadowPane(pane) {
    const svg = pane.querySelector("svg");
    const wrap = pane.querySelector(".svg-chart-wrap");
    if (!svg || !wrap) return;
    const metric = pane.dataset.metric;
    const tip = pane.querySelector(".chart-tooltip");
    const line = svg.querySelector(".chart-crosshair");
    const legendBtns = [...pane.querySelectorAll(".legend-pill[data-series]")];

    legendBtns.forEach(btn => btn.addEventListener("click", () => {
      const key = btn.dataset.series;
      const cur = pane.dataset.shadowFocus || "ALL";
      if (key === "ALL") { setShadowFocus("ALL"); return; }
      setShadowFocus(cur === key ? "ALL" : key);
    }));

    const series = legendBtns
      .filter(btn => btn.dataset.series && btn.dataset.series !== "ALL")
      .map(btn => ({
        key: btn.dataset.series,
        cls: btn.dataset.seriesCls,
        name: btn.querySelector("span").textContent,
        points: new Map(
          (navSeries[btn.dataset.series] || [])
            .filter(pt => metric === "return" || pt[metric] != null)
            .map(pt => [pt.trade_date, pt])
        ),
      }));
    const dates = [...new Set(series.flatMap(s => [...s.points.keys()]))].sort();
    let idx = 0, curX = 64, targetX = 64, tipX = 18, tipY = 14, targetTipX = 18, targetTipY = 14, raf = 0;

    function place(xVal, tx, ty) {
      line.setAttribute("d", "M" + xVal.toFixed(2) + " 18V296");
      tip.style.transform = "translate3d(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px,0)";
    }
    function damp() {
      curX += (targetX - curX) * 0.28;
      tipX += (targetTipX - tipX) * 0.24;
      tipY += (targetTipY - tipY) * 0.24;
      place(curX, tipX, tipY);
      if (Math.abs(targetX - curX) > 0.18 || Math.abs(targetTipX - tipX) > 0.3) raf = requestAnimationFrame(damp);
      else { place(targetX, targetTipX, targetTipY); raf = 0; }
    }
    function inspect(candidate) {
      if (!dates.length) return;
      idx = Math.max(0, Math.min(dates.length - 1, candidate));
      targetX = 64 + 1196 * (dates.length === 1 ? 0.5 : idx / (dates.length - 1));
      const wasHidden = line.hasAttribute("hidden");
      line.removeAttribute("hidden");
      const day = dates[idx];
      const focusKey = pane.dataset.shadowFocus || "ALL";
      tip.textContent = "";
      const head = document.createElement("div");
      head.className = "tip-date mono";
      head.textContent = day;
      tip.append(head);
      const ranked = series
        .filter(s => (focusKey === "ALL" || s.key === focusKey) && s.points.has(day))
        .map(s => {
          const pt = s.points.get(day);
          const raw = metric === "return" ? 100 * (pt.cum_return ?? ((pt.nav ?? 1) - 1)) : Number(pt[metric]);
          return { ...s, raw, txt: metric === "return" ? (raw >= 0 ? "+" : "") + raw.toFixed(2) + "%" : currency.format(raw) };
        })
        .sort((a, b) => b.raw - a.raw);
      if (!ranked.length) {
        const emptyRow = document.createElement("div");
        emptyRow.className = "tip-row";
        const nm = document.createElement("span");
        nm.className = "tip-name";
        nm.textContent = "当日无该策略净值";
        emptyRow.append(nm);
        tip.append(emptyRow);
      } else {
        ranked.forEach(item => {
          const row = document.createElement("div");
          row.className = "tip-row num";
          const nm = document.createElement("span");
          nm.className = "tip-name";
          const dot = document.createElement("i");
          dot.className = "tip-dot " + item.cls;
          nm.append(dot, document.createTextNode(item.name));
          const val = document.createElement("strong");
          val.textContent = item.txt;
          row.append(nm, val);
          tip.append(row);
        });
      }
      tip.hidden = false;
      [targetTipX, targetTipY] = computeTipPos(wrap, tip, targetX, 1280, 72, 338);
      if (reduced || wasHidden) {
        curX = targetX; tipX = targetTipX; tipY = targetTipY;
        place(targetX, targetTipX, targetTipY);
      } else if (!raf) {
        raf = requestAnimationFrame(damp);
      }
      tip.classList.add("visible");
    }
    function clear() {
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      line.setAttribute("hidden", ""); tip.classList.remove("visible"); tip.hidden = true;
    }
    clearShadowInspect.set(pane, clear);
    svg.addEventListener("pointermove", e => {
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      inspect(Math.round((pt.x - 64) / 1196 * (dates.length - 1)));
    });
    svg.addEventListener("pointerleave", clear);
    svg.addEventListener("blur", clear);
    svg.addEventListener("keydown", e => {
      if (e.key === "Escape") clear();
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      inspect(tip.hidden ? idx : idx + (e.key === "ArrowRight" ? 1 : -1));
    });
  }
  shadowPanes.forEach(pane => { if (!pane.dataset.lazyChart) { wireShadowPane(pane); applyShadowPaneFocus(pane, pane.dataset.shadowFocus || "ALL"); } });

  // 52-Week 60fps HiDPI Canvas 2D <-> 3D Architectural Skyline Engine (All Faces Clickable)
  const skyCard = document.querySelector("#skyline-card");
  const skyBody = document.querySelector("#sky-body");
  const skyStage = document.querySelector("#skyline-stage");
  const skyCanvas = document.querySelector("#skyline-canvas");
  const skyCtx = skyCanvas ? skyCanvas.getContext("2d") : null;
  const skyTip = document.querySelector("#skyline-tooltip");
  const skyDetail = document.querySelector("#skyline-detail");
  const skySeg = document.querySelector("[data-skyline-toggle]");
  const skyBtns = [...document.querySelectorAll("[data-sky-mode]")];
  const skyPaletteSeg = document.querySelector("[data-sky-palette-toggle]");
  const skyPaletteBtns = [...document.querySelectorAll("[data-sky-palette]")];
  const skyAngleSeg = document.querySelector("#sky-angle-seg");
  const skyAngleBtns = [...document.querySelectorAll("[data-sky-angle]")];
  const skyZoomReadout = document.querySelector("#sky-zoom-readout");
  const skyRaw = state.skyline || {};
  const skyRecords = {};
  Object.keys(skyRaw).forEach(k => {
    const v = skyRaw[k];
    skyRecords[k] = Array.isArray(v)
      ? { d: v[0], sd: v[1], t: v[2], r: v[3], p: v[4], n: v[5], e: v[6], o: v[7], m: v[8], h: v[9], s: v[10] || "", sl: v[11] || "" }
      : v;
  });
  const skyMonths = skyCanvas ? JSON.parse(skyCanvas.dataset.months || "[]") : [];
  const skyValidIndices = Object.keys(skyRecords).map(Number).sort((a, b) => a - b);
  let skySelectedIdx = -1, skyHoverIdx = -1;
  let skyZoom = 1, skyPanX = 0, skyPanY = 0, skyDragMoved = false;
  let skyMorph = 0, skyTargetMorph = 0, skyMorphRaf = 0;
  let skyAngleT = 0, skyTargetAngleT = 0;
  let skyW = 0, skyH = 0, skyDpr = 1, skyDrawRaf = 0, skyHitItems = [];

  const SKY_PALETTES = {
    dark: {
      pnl: {
        "up-4": ["#FF6B63", "#FF453A", "#D92B24", "#9E1B16", "#420B09"],
        "up-3": ["#FA5C52", "#E63B32", "#BC2520", "#881814", "#380A08"],
        "up-2": ["#D9534B", "#C23B34", "#992420", "#6E1714", "#2B0908"],
        "up-1": ["#9F3E3B", "#8A2F2C", "#6D1E1C", "#4E1312", "#1E0706"],
        "dn-3": ["#48D68D", "#2BB871", "#18824D", "#0F5834", "#072617"],
        "dn-2": ["#39AD73", "#22925B", "#13683E", "#0C472A", "#061E12"],
        "dn-1": ["#2B8258", "#1B6C45", "#104E30", "#093520", "#04160D"],
        "flat": ["#3D4452", "#303642", "#222731", "#171B22", "#0F1218"],
      },
      mono: {
        "m-0": ["#252730", "#1E2028", "#161820", "#101218", "#090A0E"],
        "m-1": ["#663532", "#552B28", "#3E1F1D", "#2B1514", "#160B0A"],
        "m-2": ["#A84A3E", "#923D32", "#6D2B23", "#4B1D17", "#240D0B"],
        "m-3": ["#E66249", "#D14F38", "#9C3625", "#6A2217", "#300F0A"],
        "m-4": ["#FF825C", "#FF6347", "#CB3F29", "#872517", "#3D100A"],
      },
      upcoming: "rgba(255, 255, 255, 0.04)",
      upcomingRim: "rgba(255, 255, 255, 0.08)",
      plinthBg: "rgba(255, 255, 255, 0.024)",
      plinthRim: "rgba(255, 255, 255, 0.075)",
      shadow: "rgba(0, 0, 0, 0.30)",
      lbl: "rgba(255, 255, 255, 0.56)",
      hoverRing: "rgba(255, 255, 255, 0.88)",
      hoverHalo: "rgba(255, 255, 255, 0.18)",
    },
    light: {
      pnl: {
        "up-4": ["#FF554A", "#E62920", "#C41412", "#910B0A", "#F2D2D0"],
        "up-3": ["#FF7870", "#F24E45", "#D12D27", "#A31A16", "#F5DCDA"],
        "up-2": ["#FFA09A", "#FA7E77", "#DE5650", "#B53833", "#F8E6E5"],
        "up-1": ["#FFC9C6", "#FFB3AF", "#EB8D89", "#C96965", "#FBF0EF"],
        "dn-3": ["#2CC877", "#0E9F58", "#007A3D", "#00572B", "#CDEBE0"],
        "dn-2": ["#66D79D", "#45BC80", "#26965E", "#177043", "#DDF1E7"],
        "dn-1": ["#A5E8C6", "#8CD9B2", "#64B88E", "#47946E", "#ECF7F1"],
        "flat": ["#DCE0E8", "#CED4DE", "#B8C0CC", "#9FA8B6", "#E8ECF2"],
      },
      mono: {
        "m-0": ["#EAECEF", "#E0E3E8", "#C9CDD6", "#B1B7C2", "#EBECEF"],
        "m-1": ["#FCDFD8", "#FAD2C9", "#EBB3A7", "#D49082", "#F7EAE7"],
        "m-2": ["#F9B29F", "#F79F88", "#E27A62", "#BF5943", "#F3DFDA"],
        "m-3": ["#F67C5E", "#F26444", "#D24729", "#A63119", "#EED0C8"],
        "m-4": ["#FF6242", "#F04624", "#C92F14", "#961E0A", "#E7C2BA"],
      },
      upcoming: "rgba(15, 23, 42, 0.045)",
      upcomingRim: "rgba(15, 23, 42, 0.09)",
      plinthBg: "rgba(15, 23, 42, 0.025)",
      plinthRim: "rgba(15, 23, 42, 0.08)",
      shadow: "rgba(15, 23, 42, 0.11)",
      lbl: "rgba(15, 23, 42, 0.54)",
      hoverRing: "rgba(15, 23, 42, 0.75)",
      hoverHalo: "rgba(15, 23, 42, 0.14)",
    },
  };

  function cubicMorphEase(x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let k = 0; k < 4; k++) {
      const mt = 1 - t;
      const fx = 3 * mt * mt * t * 0.22 + 3 * mt * t * t * 0.36 + t * t * t - x;
      const df = 3 * mt * mt * 0.22 + 6 * mt * t * (0.36 - 0.22) + 3 * t * t * (1 - 0.36);
      t = Math.max(0, Math.min(1, t - fx / (df || 1)));
    }
    const mt = 1 - t;
    return 3 * mt * mt * t + 3 * mt * t * t + t * t * t;
  }

  function pointInPoly(px, py, poly) {
    if (!poly || poly.length < 3) return false;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
      if (((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-7) + xi)) inside = !inside;
    }
    return inside;
  }

  function fillQuad(ctx, poly, fillStyle) {
    ctx.beginPath();
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (let k = 1; k < poly.length; k++) ctx.lineTo(poly[k][0], poly[k][1]);
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();
  }

  function polyGrad(ctx, p0, p1, c0, c1) {
    if (Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.5) return c1;
    const g = ctx.createLinearGradient(p0[0], p0[1], p1[0], p1[1]);
    g.addColorStop(0, c0);
    g.addColorStop(1, c1);
    return g;
  }

  function hitSkyAt(cx, cy) {
    for (let k = skyHitItems.length - 1; k >= 0; k--) {
      const it = skyHitItems[k];
      if (cx < it.minX - 1 || cx > it.maxX + 1 || cy < it.minY - 1 || cy > it.maxY + 1) continue;
      if (pointInPoly(cx, cy, it.polyTop) || pointInPoly(cx, cy, it.polyFront) || pointInPoly(cx, cy, it.polySide)) return it;
    }
    return null;
  }

  function renderSkyline() {
    if (!skyCtx || !skyCanvas || skyW <= 0 || skyH <= 0) return;
    const ctx = skyCtx;
    ctx.setTransform(skyDpr, 0, 0, skyDpr, 0, 0);
    ctx.clearRect(0, 0, skyW, skyH);

    const isLight = root.dataset.theme === "light";
    const palMode = (skyCard && skyCard.dataset.palette === "mono") ? "mono" : "pnl";
    const pal = SKY_PALETTES[isLight ? "light" : "dark"];
    const ramp = pal[palMode];
    const t = skyMorph;

    const leftPad = skyW < 520 ? 22 : 28;
    const topPad = 24;
    const gap2 = skyW < 520 ? 2 : 3.5;
    const availW = Math.max(180, skyW - leftPad - 10);
    const availH = Math.max(70, skyH - topPad - 10);
    const cell2 = Math.max(4, Math.min((availW - 51 * gap2) / 52, (availH - 4 * gap2) / 5));
    const step2 = cell2 + gap2;
    const gw2 = 51 * step2 + cell2, gh2 = 4 * step2 + cell2;
    const cx2 = leftPad + (availW - gw2) * 0.5 + gw2 * 0.5;
    const cy2 = topPad + (availH - gh2) * 0.5 + gh2 * 0.5;

    const cell3 = Math.max(4.4, Math.min(11.5, skyW / 72, skyH / 26));
    const gap3 = Math.max(1.4, cell3 * 0.28);
    const cellSize = cell2 + (cell3 - cell2) * t;
    const gapSize = gap2 + (gap3 - gap2) * t;
    const step = cellSize + gapSize;

    const angT = skyAngleT;
    const tilt = ((54 * (1 - angT) + 34 * angT) * t) * Math.PI / 180;
    const yaw = ((-24 * (1 - angT) + (-10) * angT) * t) * Math.PI / 180;
    const hMul = (1.0 * (1 - angT) + 0.85 * angT) * (cell3 / 11.5);
    const cx = cx2 + (skyW * 0.5 - cx2) * t + skyPanX;
    const cy = cy2 + (skyH * 0.58 - cy2) * t + skyPanY;
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw), cosT = Math.cos(tilt), sinT = Math.sin(tilt);

    const proj = (gx, gy, gz) => {
      const rx = gx * cosY - gy * sinY;
      const ry = gx * sinY + gy * cosY;
      const sy = ry * cosT - gz * sinT;
      const depth = ry * sinT + gz * cosT;
      const persp = 1 + depth * 0.00038 * t;
      return [cx + rx * skyZoom * persp, cy + sy * skyZoom * persp];
    };

    const gw = 51 * step + cellSize, gh = 4 * step + cellSize;
    const halfX = gw * 0.5, halfY = gh * 0.5;

    // Labels: crisp aligned 2D top months & weekdays, fading to front month labels in 3D
    ctx.font = '500 10.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
    ctx.fillStyle = pal.lbl;
    const drawMonthRow = (yLocal, yOffset, baseLine) => {
      const lbls = [];
      for (let c = 0; c < 52; c++) {
        if (!skyMonths[c]) continue;
        const p = proj(-halfX + c * step, yLocal, 0);
        const txt = skyMonths[c];
        lbls.push({ txt, x: Math.round(p[0]), y: Math.round(p[1] + yOffset), w: ctx.measureText(txt).width });
      }
      const keep = [];
      for (let i = 0; i < lbls.length; i++) {
        const cur = lbls[i];
        if (keep.length) {
          const prev = keep[keep.length - 1];
          if (cur.x < prev.x + prev.w + 6) {
            if (cur.txt === "待交易") keep[keep.length - 1] = cur;
            continue;
          }
        }
        keep.push(cur);
      }
      ctx.textBaseline = baseLine;
      ctx.textAlign = "left";
      keep.forEach(it => ctx.fillText(it.txt, it.x, it.y));
    };
    if (t < 0.92) {
      ctx.save();
      ctx.globalAlpha = Math.max(0, 1 - t * 1.6);
      drawMonthRow(-halfY, -7, "bottom");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const wkLabels = { 0: "一", 2: "三", 4: "五" };
      for (let r = 0; r < 5; r++) {
        if (!wkLabels[r]) continue;
        const p = proj(-halfX, -halfY + r * step + cellSize * 0.5, 0);
        ctx.fillText(wkLabels[r], Math.round(p[0] - 8), Math.round(p[1]));
      }
      ctx.restore();
    }
    if (t > 0.25) {
      ctx.save();
      ctx.globalAlpha = Math.min(0.74, (t - 0.25) * 1.1);
      drawMonthRow(halfY + 9, 0, "top");
      ctx.restore();
    }

    // Ground plinth in 3D
    if (t > 0.02) {
      ctx.save();
      ctx.globalAlpha = Math.min(1, t * 1.25);
      const padP = 10;
      const plinth = [
        proj(-halfX - padP, -halfY - padP, -0.5),
        proj(halfX + padP, -halfY - padP, -0.5),
        proj(halfX + padP, halfY + padP, -0.5),
        proj(-halfX - padP, halfY + padP, -0.5),
      ];
      fillQuad(ctx, plinth, pal.plinthBg);
      ctx.strokeStyle = pal.plinthRim;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    }

    // Painter's back-to-front sort across all 260 cells
    const order = [];
    for (let i = 0; i < 260; i++) {
      const col = Math.floor(i / 5), row = i % 5;
      const gx = -halfX + col * step + cellSize * 0.5;
      const gy = -halfY + row * step + cellSize * 0.5;
      order.push([i, gx * sinY + gy * cosY]);
    }
    order.sort((a, b) => a[1] - b[1]);

    const hits = [];
    for (let k = 0; k < order.length; k++) {
      const i = order[k][0];
      const col = Math.floor(i / 5), row = i % 5;
      const rec = skyRecords[String(i)];
      const x0 = -halfX + col * step, y0 = -halfY + row * step;
      const x1 = x0 + cellSize, y1 = y0 + cellSize;

      if (!rec) {
        if (t < 0.02) {
          const p0 = proj(x0, y0, 0), p1 = proj(x1, y1, 0);
          const w = p1[0] - p0[0], h = p1[1] - p0[1], rad = Math.min(4, w * 0.24);
          ctx.beginPath();
          ctx.roundRect(p0[0], p0[1], w, h, rad);
          ctx.fillStyle = pal.upcoming;
          ctx.fill();
          ctx.strokeStyle = pal.upcomingRim;
          ctx.lineWidth = 1;
          ctx.stroke();
        } else {
          const uq = [proj(x0, y0, 0), proj(x1, y0, 0), proj(x1, y1, 0), proj(x0, y1, 0)];
          fillQuad(ctx, uq, pal.upcoming);
        }
        continue;
      }

      const ckey = palMode === "mono" ? (rec.m || "m-0") : (rec.t || "flat");
      const cols = ramp[ckey] || ramp["flat"] || ramp["m-0"];
      const wave = Math.floor(col / 4) * 0.018;
      const lt = t <= 0 ? 0 : Math.max(0, Math.min(1, (t - wave) / (1 - 0.216)));
      const el = 1 - Math.pow(1 - lt, 3);
      const isSel = i === skySelectedIdx, isHov = i === skyHoverIdx;
      const sealed = i >= 200;
      const h = el * Number(rec.h || 10) * hMul * (isSel ? 1.18 : 1);

      if (t < 0.01 && !isSel) {
        const p0 = proj(x0, y0, 0), p1 = proj(x1, y1, 0);
        const w = p1[0] - p0[0], hh = p1[1] - p0[1], rad = Math.min(4.5, Math.max(2, w * 0.25));
        ctx.save();
        if (!sealed && !isHov) ctx.globalAlpha = isLight ? 0.90 : 0.88;
        ctx.beginPath();
        ctx.roundRect(p0[0], p0[1], w, hh, rad);
        ctx.fillStyle = polyGrad(ctx, p0, p1, cols[0], cols[1]);
        ctx.fill();
        ctx.beginPath();
        ctx.roundRect(p0[0] + 0.5, p0[1] + 0.5, Math.max(1, w - 1), Math.max(1, hh - 1), Math.max(1, rad - 0.5));
        ctx.strokeStyle = sealed ? (isLight ? "rgba(15, 23, 42, 0.16)" : "rgba(255, 255, 255, 0.18)") : (isLight ? "rgba(15, 23, 42, 0.09)" : "rgba(255, 255, 255, 0.09)");
        ctx.lineWidth = 1;
        ctx.stroke();
        if (isHov) {
          ctx.beginPath();
          ctx.roundRect(p0[0] - 1, p0[1] - 1, w + 2, hh + 2, rad + 1);
          ctx.strokeStyle = pal.hoverHalo;
          ctx.lineWidth = 2.5;
          ctx.stroke();
          ctx.beginPath();
          ctx.roundRect(p0[0] + 0.75, p0[1] + 0.75, Math.max(1, w - 1.5), Math.max(1, hh - 1.5), Math.max(1, rad - 0.75));
          ctx.strokeStyle = pal.hoverRing;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.restore();
        hits.push({
          idx: i, row, rec,
          polyTop: [[p0[0], p0[1]], [p1[0], p0[1]], [p1[0], p1[1]], [p0[0], p1[1]]],
          polyFront: null, polySide: null,
          minX: p0[0], minY: p0[1], maxX: p1[0], maxY: p1[1],
        });
      } else {
        const shQuad = [
          proj(x0 - 2 * t, y0 + 2.5 * t, 0),
          proj(x1 - 2 * t, y0 + 2.5 * t, 0),
          proj(x1 - 2 * t, y1 + 2.5 * t, 0),
          proj(x0 - 2 * t, y1 + 2.5 * t, 0),
        ];
        ctx.save();
        ctx.globalAlpha = Math.min(1, t * 1.1);
        fillQuad(ctx, shQuad, pal.shadow);
        ctx.restore();

        const b00 = proj(x0, y0, 0), b10 = proj(x1, y0, 0), b11 = proj(x1, y1, 0), b01 = proj(x0, y1, 0);
        const t00 = proj(x0, y0, h), t10 = proj(x1, y0, h), t11 = proj(x1, y1, h), t01 = proj(x0, y1, h);
        const polySide = yaw <= 0 ? [t00, t01, b01, b00] : [t10, t11, b11, b10];
        const polyFront = [t01, t11, b11, b01];
        const polyTop = [t00, t10, t11, t01];

        if (h > 0.4) {
          fillQuad(ctx, polySide, polyGrad(ctx, b00, t01, cols[4], cols[3]));
          fillQuad(ctx, polyFront, polyGrad(ctx, t01, b01, cols[2], cols[4]));
        }
        fillQuad(ctx, polyTop, polyGrad(ctx, t00, t11, cols[0], cols[1]));

        if (isSel || isHov) {
          fillQuad(ctx, polyTop, isSel ? "rgba(255, 255, 255, 0.22)" : "rgba(255, 255, 255, 0.12)");
          ctx.beginPath();
          ctx.moveTo(t00[0], t00[1]); ctx.lineTo(t10[0], t10[1]);
          ctx.lineTo(t11[0], t11[1]); ctx.lineTo(t01[0], t01[1]);
          ctx.closePath();
          ctx.strokeStyle = isSel ? "rgba(255, 255, 255, 0.56)" : pal.hoverRing;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        const xs = [t00[0], t10[0], t11[0], t01[0], b01[0], b11[0], b00[0]];
        const ys = [t00[1], t10[1], t11[1], t01[1], b01[1], b11[1], b00[1]];
        hits.push({
          idx: i, row, rec, polyTop, polyFront: h > 0.4 ? polyFront : null, polySide: h > 0.4 ? polySide : null,
          minX: Math.min(...xs), minY: Math.min(...ys), maxX: Math.max(...xs), maxY: Math.max(...ys),
        });
      }
    }
    skyHitItems = hits;
    if (skyCanvas) {
      skyCanvas._skyPolys = hits;
      skyCanvas.dataset.renderedCount = String(hits.length);
    }
  }

  function scheduleSkyDraw() {
    if (skyDrawRaf) return;
    skyDrawRaf = requestAnimationFrame(() => { skyDrawRaf = 0; renderSkyline(); });
  }

  function resizeSkyCanvas() {
    if (!skyCanvas || !skyStage) return;
    const w = skyCanvas.clientWidth || (skyStage.clientWidth - 32);
    const h = skyCanvas.clientHeight || skyStage.clientHeight;
    if (w <= 0 || h <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (skyCanvas.width !== pw || skyCanvas.height !== ph || skyW !== w || skyH !== h || skyDpr !== dpr) {
      skyCanvas.width = pw;
      skyCanvas.height = ph;
      skyW = w;
      skyH = h;
      skyDpr = dpr;
    }
    renderSkyline();
  }

  function startSkyMorph(targetM, targetAng) {
    if (targetM !== undefined) skyTargetMorph = targetM;
    if (targetAng !== undefined) skyTargetAngleT = targetAng;
    if (reduced) {
      skyMorph = skyTargetMorph;
      skyAngleT = skyTargetAngleT;
      renderSkyline();
      return;
    }
    cancelAnimationFrame(skyMorphRaf);
    const m0 = skyMorph, a0 = skyAngleT, dm = skyTargetMorph - m0, da = skyTargetAngleT - a0;
    if (Math.abs(dm) < 0.001 && Math.abs(da) < 0.001) { renderSkyline(); return; }
    const dur = Math.abs(dm) > 0.01 ? 520 : 360;
    const t0 = performance.now();
    const tick = now => {
      const u = Math.min(1, (now - t0) / dur);
      const e = cubicMorphEase(u);
      skyMorph = m0 + dm * e;
      skyAngleT = a0 + da * e;
      renderSkyline();
      if (u < 1) skyMorphRaf = requestAnimationFrame(tick);
    };
    skyMorphRaf = requestAnimationFrame(tick);
  }

  if (skyCard && skyPaletteBtns.length) {
    skyPaletteBtns.forEach(btn => btn.addEventListener("click", () => {
      skyCard.dataset.palette = btn.dataset.skyPalette || "mono";
      setPressed(skyPaletteBtns, btn);
      syncSegPill(skyPaletteSeg, false);
      scheduleSkyDraw();
    }));
  }

  function applySkyZoom(nextZoom, px, py) {
    if (!skyStage) return;
    skyZoom = Math.max(0.85, Math.min(2.2, Math.round(nextZoom * 100) / 100));
    if (skyZoom <= 1.02) { skyPanX = 0; skyPanY = 0; }
    else {
      const maxX = skyStage.clientWidth * 0.42 * (skyZoom - 0.8);
      const maxY = skyStage.clientHeight * 0.42 * (skyZoom - 0.8);
      skyPanX = Math.max(-maxX, Math.min(maxX, px));
      skyPanY = Math.max(-maxY, Math.min(maxY, py));
    }
    skyStage.classList.toggle("zoomed", skyZoom > 1.02);
    if (skyZoomReadout) skyZoomReadout.textContent = Math.round(skyZoom * 100) + "%";
    scheduleSkyDraw();
  }
  function setSkyMode(mode, keepDetail) {
    if (!skyStage) return;
    const matchBtn = skyBtns.find(b => b.dataset.skyMode === mode);
    if (matchBtn) { setPressed(skyBtns, matchBtn); syncSegPill(skySeg, false); }
    skyStage.dataset.mode = mode;
    if (skyAngleSeg) {
      skyAngleSeg.hidden = mode !== "3d";
      if (mode === "3d") requestAnimationFrame(() => syncSegPill(skyAngleSeg, true));
    }
    if (skyTip) { skyTip.classList.remove("visible"); skyTip.hidden = true; }
    if (mode === "2d" && !keepDetail) {
      skySelectedIdx = -1;
      skyStage.dataset.selectedIdx = "-1";
      skyStage.classList.remove("has-selected");
      if (skyDetail) skyDetail.hidden = true;
      if (skyBody) skyBody.classList.remove("has-detail");
    }
    requestAnimationFrame(() => {
      resizeSkyCanvas();
      startSkyMorph(mode === "3d" ? 1 : 0, skyTargetAngleT);
    });
  }
  function openSkyDetail(dayIdx) {
    if (!skyStage || !skyDetail) return;
    const idxNum = typeof dayIdx === "number" ? dayIdx : Number(dayIdx && dayIdx.dataset ? dayIdx.dataset.i : dayIdx);
    const rec = skyRecords[String(idxNum)];
    if (!rec) return;
    skySelectedIdx = idxNum;
    skyStage.dataset.selectedIdx = String(idxNum);
    setSkyMode("3d", true);
    skyStage.classList.add("has-selected");
    const tier = rec.t || "";
    const tone = tier.startsWith("up") ? "gain" : tier.startsWith("dn") ? "loss" : "muted";
    const setTxt = (id, txt, cls) => {
      const el = document.querySelector("#" + id);
      if (!el) return;
      el.textContent = txt;
      if (cls !== undefined) el.className = cls;
    };
    setTxt("sky-det-date", rec.d);
    setTxt("sky-det-day", rec.sd > 0 ? ("封闭窗口 第 " + rec.sd + " 交易日") : ("历史滚动窗口 · 第 " + (idxNum + 1) + " 交易日"));
    setTxt("sky-det-ret", rec.r, "insp-big " + tone);
    setTxt("sky-det-pnl", rec.p, "insp-mid " + tone);
    setTxt("sky-det-nav", rec.n || "—");
    const ex = rec.e || "—";
    setTxt("sky-det-excess", ex, ex.startsWith("+") ? "gain" : ex.startsWith("-") ? "loss" : "");
    setTxt("sky-det-orders", (rec.o || 0) + " 笔");
    setTxt("sky-det-exec", rec.s ? rec.s + " · " + (rec.sl || "—") : "持仓观测 · 无调仓");
    setTxt("sky-det-regime", rec.d >= "2026-07-06" ? "主板及风险警示(ST/*ST)统一 ±10%（现行）· T+1" : "历史区间：主板 ±10% / 旧规 ST ±5% · T+1");
    skyDetail.hidden = false;
    if (skyBody) skyBody.classList.add("has-detail");
    requestAnimationFrame(() => resizeSkyCanvas());
  }
  function stepSkyDay(delta) {
    if (!skyValidIndices.length) return;
    const pos = skyValidIndices.indexOf(skySelectedIdx);
    const base = pos >= 0 ? pos : skyValidIndices.length - 1;
    const nextPos = Math.max(0, Math.min(skyValidIndices.length - 1, base + delta));
    openSkyDetail(skyValidIndices[nextPos]);
  }
  if (skyStage && skyBtns.length) {
    skyBtns.forEach(btn => btn.addEventListener("click", () => setSkyMode(btn.dataset.skyMode, false)));
    skyAngleBtns.forEach(btn => btn.addEventListener("click", () => {
      skyStage.dataset.angle = btn.dataset.skyAngle;
      setPressed(skyAngleBtns, btn);
      syncSegPill(skyAngleSeg, false);
      startSkyMorph(undefined, btn.dataset.skyAngle === "top" ? 1 : 0);
    }));
    document.querySelectorAll("[data-sky-zoom]").forEach(btn => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.skyZoom;
        if (act === "reset") applySkyZoom(1, 0, 0);
        else applySkyZoom(skyZoom + (act === "in" ? 0.25 : -0.25), skyPanX, skyPanY);
      });
    });
    skyStage.addEventListener("wheel", e => {
      e.preventDefault();
      const rect = skyStage.getBoundingClientRect();
      const ox = e.clientX - (rect.left + rect.width * 0.5);
      const oy = e.clientY - (rect.top + rect.height * 0.5);
      const next = Math.max(0.85, Math.min(2.2, skyZoom * (e.deltaY < 0 ? 1.14 : 0.88)));
      const factor = next / skyZoom;
      applySkyZoom(next, skyPanX * factor - ox * (factor - 1) * 0.85, skyPanY * factor - oy * (factor - 1) * 0.85);
    }, { passive: false });
    let dragActive = false, dragX0 = 0, dragY0 = 0, panX0 = 0, panY0 = 0;
    skyStage.addEventListener("pointerdown", e => {
      if (skyZoom <= 1.02 || e.button !== 0) return;
      dragActive = true; skyDragMoved = false;
      dragX0 = e.clientX; dragY0 = e.clientY; panX0 = skyPanX; panY0 = skyPanY;
      skyStage.classList.add("dragging");
    });
    window.addEventListener("pointermove", e => {
      if (!dragActive) return;
      const dx = e.clientX - dragX0, dy = e.clientY - dragY0;
      if (Math.hypot(dx, dy) > 4) skyDragMoved = true;
      applySkyZoom(skyZoom, panX0 + dx, panY0 + dy);
    });
    window.addEventListener("pointerup", () => {
      if (!dragActive) return;
      dragActive = false;
      skyStage.classList.remove("dragging");
      setTimeout(() => { skyDragMoved = false; }, 0);
    });
    document.querySelectorAll("[data-sky-step]").forEach(btn => {
      btn.addEventListener("click", () => stepSkyDay(Number(btn.dataset.skyStep) || 0));
    });
    const backBtn = document.querySelector("[data-sky-back]");
    if (backBtn) backBtn.addEventListener("click", () => setSkyMode("2d", false));
    document.addEventListener("keydown", e => {
      if ((e.key !== "ArrowLeft" && e.key !== "ArrowRight") || skyDetail.hidden) return;
      if (document.activeElement && /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
      if (smBack && !smBack.hidden) return;
      if (navSearchWrap && navSearchWrap.classList.contains("expanded")) return;
      e.preventDefault();
      stepSkyDay(e.key === "ArrowRight" ? 1 : -1);
    });
  }
  if (skyStage && skyCanvas && skyTip) {
    const showSkyTipForHit = hit => {
      const rec = hit.rec;
      if (!rec) return;
      const tier = rec.t || "";
      const retCls = tier.startsWith("up") ? "gain" : tier.startsWith("dn") ? "loss" : "muted";
      skyTip.textContent = "";
      const head = document.createElement("div");
      head.className = "tip-head";
      const dEl = document.createElement("strong"); dEl.className = "mono"; dEl.textContent = rec.d;
      const nEl = document.createElement("span"); nEl.className = "muted num";
      nEl.textContent = rec.sd > 0 ? ("封闭第 " + rec.sd + " 日") : "历史滚动";
      head.append(dEl, nEl);
      skyTip.append(head);
      [
        ["当日收益", rec.r, retCls],
        ["当日盈亏", rec.p, retCls],
        ["成交笔数", rec.o + " 笔", ""],
      ].forEach(([k, v, c]) => {
        const r = document.createElement("div"); r.className = "tip-row num";
        const lk = document.createElement("span"); lk.className = "muted"; lk.textContent = k;
        const lv = document.createElement("strong"); if (c) lv.className = c; lv.textContent = v;
        r.append(lk, lv);
        skyTip.append(r);
      });
      skyTip.hidden = false;
      const sRect = skyStage.getBoundingClientRect();
      const cRect = skyCanvas.getBoundingClientRect();
      const offX = cRect.left - sRect.left, offY = cRect.top - sRect.top;
      const tw = skyTip.offsetWidth || 176, th = skyTip.offsetHeight || 96;
      const cx = offX + (hit.minX + hit.maxX) * 0.5;
      const tx = Math.max(12, Math.min(sRect.width - tw - 12, cx - tw * 0.5));
      const anchorTopVP = cRect.top + hit.minY;
      const aboveViewportY = anchorTopVP - th - 16;
      const flipBelow = hit.row === 0 && aboveViewportY < 84;
      const ty = flipBelow ? (offY + hit.maxY + 16) : (offY + hit.minY - th - 16);
      skyTip.style.transform = "translate3d(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px,0)";
      skyTip.classList.add("visible");
    };
    const hideSkyTip = () => {
      if (skyHoverIdx !== -1) { skyHoverIdx = -1; scheduleSkyDraw(); }
      skyTip.classList.remove("visible");
      skyTip.hidden = true;
    };
    skyCanvas.addEventListener("click", e => {
      if (skyDragMoved) return;
      const cr = skyCanvas.getBoundingClientRect();
      const hit = hitSkyAt(e.clientX - cr.left, e.clientY - cr.top);
      if (hit) openSkyDetail(hit.idx);
    });
    skyCanvas.addEventListener("pointermove", e => {
      if (skyStage.classList.contains("dragging")) { hideSkyTip(); return; }
      const cr = skyCanvas.getBoundingClientRect();
      const hit = hitSkyAt(e.clientX - cr.left, e.clientY - cr.top);
      if (!hit) { hideSkyTip(); return; }
      if (hit.idx !== skyHoverIdx) { skyHoverIdx = hit.idx; scheduleSkyDraw(); }
      showSkyTipForHit(hit);
    });
    skyCanvas.addEventListener("pointerleave", hideSkyTip);
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(() => resizeSkyCanvas()).observe(skyStage);
    }
    window.addEventListener("resize", resizeSkyCanvas);
  }

  // Evolution Ledger 2D <-> 3D 4-Gen Jewel Matrix + Side-by-Side Trial Arbitration Inspector
  const ldStage = document.querySelector("#ledger-stage");
  const ldGrid = ldStage ? ldStage.querySelector(".ledger-grid") : null;
  const ldDetail = document.querySelector("#ledger-detail");
  const ldSeg = document.querySelector("[data-ledger-toggle]");
  const ldBtns = [...document.querySelectorAll("[data-lmode]")];
  const ldTiles = ldStage ? [...ldStage.querySelectorAll(".ltile")] : [];
  const trialRows = [...document.querySelectorAll(".trial-row[data-trial-row-seq]")];
  const ldDataEl = document.querySelector("#ledger-trials-json");
  const ldItems = ldDataEl ? JSON.parse(ldDataEl.textContent || "[]") : [];
  ldTiles.forEach(tile => {
    if (!tile.querySelector(".sky-base")) {
      const top = tile.querySelector(".sky-top");
      ["sky-base", "sky-front", "sky-left", "sky-right"].forEach(cls => {
        const face = document.createElement("i");
        face.className = cls;
        tile.insertBefore(face, top);
      });
    }
  });
  function setLedgerMode(mode) {
    if (!ldStage) return;
    const matchBtn = ldBtns.find(b => b.dataset.lmode === mode);
    if (matchBtn) { setPressed(ldBtns, matchBtn); syncSegPill(ldSeg, false); }
    ldStage.dataset.mode = mode;
  }
  function openLedgerTile(tile) {
    if (!tile || !ldStage || !ldDetail) return;
    const it = ldItems[Number(tile.dataset.trialIndex)];
    if (!it) return;
    setLedgerMode("3d");
    ldTiles.forEach(t => t.classList.toggle("selected", t === tile));
    trialRows.forEach(r => r.classList.toggle("selected-trial", r.dataset.trialRowSeq === it.seq));
    const setT = (id, v) => { const el = document.querySelector("#" + id); if (el) el.textContent = v; };
    const setBar = (id, w, cls) => {
      const el = document.querySelector("#" + id);
      if (!el) return;
      el.style.width = w + "%";
      if (cls) el.className = "meter-fill " + cls;
    };
    const jVal = Number(it.j || 0), dsrVal = Number(it.dsr || 0), pboVal = it.pbo;
    setT("ld-seq", "实验 " + it.seq);
    setT("ld-cid", it.cid + " · " + it.gen);
    setT("ld-fam", it.fam + " · " + it.mode);
    setT("ld-verdict", it.verdict);
    setT("ld-j", (jVal >= 0 ? "+" : "") + jVal.toFixed(5));
    setT("ld-bench-cmp", it.promoted ? "双基准超越（击败主板 + 现金）" : (jVal > 0 ? "超越纯现金 · 未过门槛" : "未超越双基准"));
    setBar("ld-j-bar", Math.min(100, Math.max(6, Math.round(Math.abs(jVal) / 0.045 * 100))), jVal > 0 ? "gain" : (jVal < 0 ? "loss" : "accent"));
    setT("ld-dsr", dsrVal.toFixed(4));
    setBar("ld-dsr-bar", Math.min(100, Math.max(4, Math.round(dsrVal * 100))));
    setT("ld-pbo", pboVal != null ? Number(pboVal).toFixed(3) : "—");
    setBar("ld-pbo-bar", Math.min(100, Math.max(4, Math.round((pboVal != null ? Number(pboVal) : 0) * 100))));
    setT("ld-lock", it.burned ? "已核销（盲测封存）" : "待队列锁箱核验");
  }
  if (ldStage && ldDetail) {
    if (ldItems[0]) {
      trialRows.forEach(r => r.classList.toggle("selected-trial", r.dataset.trialRowSeq === ldItems[0].seq));
    }
    ldBtns.forEach(btn => btn.addEventListener("click", () => setLedgerMode(btn.dataset.lmode)));
    const ldBack = document.querySelector("[data-ledger-back]");
    if (ldBack) ldBack.addEventListener("click", () => setLedgerMode("2d"));
    if (ldGrid) {
      ldGrid.addEventListener("click", e => {
        const tile = e.target.closest(".ltile[data-trial-index], .ltile");
        if (tile) openLedgerTile(tile);
      });
    }
    trialRows.forEach(row => {
      const trigger = () => {
        const match = ldTiles.find(t => t.dataset.trialSeq === row.dataset.trialRowSeq);
        if (match) { openLedgerTile(match); ldStage.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" }); }
      };
      row.addEventListener("click", trigger);
      row.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); trigger(); } });
    });
  }

  // Shared Search Catalog + Navbar Expand + Centered Spotlight Modal
  const navActions = document.querySelector(".nav-actions");
  const navSearchWrap = document.querySelector("#nav-search-wrap");
  const cmdTrigger = document.querySelector("#cmd-trigger");
  const cmdDropdown = document.querySelector("#cmd-dropdown");
  const cmdInput = document.querySelector("#cmd-input");
  const cmdList = document.querySelector("#cmd-list");
  const searchEscHint = document.querySelector("#search-esc-hint");
  const spotBack = document.querySelector("#spotlight-backdrop");
  const spotInput = document.querySelector("#spot-input");
  const spotList = document.querySelector("#spot-list");
  const spotEsc = document.querySelector("#spot-esc");
  const railSearchBtn = document.querySelector("#rail-search-btn");
  const railTopBtn = document.querySelector("#rail-top-btn");
  let cmdCloseTimer = 0, cmdIdx = 0, cmdFlat = [], spotCloseTimer = 0, spotIdx = 0, spotFlat = [], searchLockTimer = 0, searchOpenMetrics = null;
  function isPillRightMode() {
    return Boolean(navActions && pulseBtn && themeBtn && !(window.matchMedia && window.matchMedia("(max-width: 680px)").matches));
  }
  function clearSearchClusterLock() {
    clearTimeout(searchLockTimer);
    searchOpenMetrics = null;
    if (navActions) navActions.style.width = "";
    if (navSearchWrap) { navSearchWrap.style.flex = ""; navSearchWrap.style.width = ""; }
    if (pulseBtn) pulseBtn.style.width = "";
    if (themeBtn) themeBtn.style.width = "";
  }
  function lockSearchClusterForOpen() {
    clearTimeout(searchLockTimer);
    if (!isPillRightMode() || !navSearchWrap) return;
    if (!searchOpenMetrics) {
      const sRect = navSearchWrap.getBoundingClientRect();
      const tRect = themeBtn.getBoundingClientRect();
      searchOpenMetrics = {
        actionsW: Math.max(navActions.getBoundingClientRect().width, tRect.right - sRect.left),
        pulseW: pulseBtn.getBoundingClientRect().width,
        themeW: tRect.width,
      };
    }
    const curPulseW = pulseBtn.getBoundingClientRect().width;
    const curThemeW = themeBtn.getBoundingClientRect().width;
    navActions.style.width = searchOpenMetrics.actionsW.toFixed(2) + "px";
    navSearchWrap.style.flex = "1 1 0%";
    navSearchWrap.style.width = "auto";
    pulseBtn.style.width = curPulseW.toFixed(2) + "px";
    themeBtn.style.width = curThemeW.toFixed(2) + "px";
    void navActions.offsetWidth;
    pulseBtn.style.width = "38px";
    themeBtn.style.width = "38px";
  }
  function unlockSearchClusterOnClose() {
    clearTimeout(searchLockTimer);
    if (!searchOpenMetrics || !isPillRightMode()) { clearSearchClusterLock(); return; }
    pulseBtn.style.width = searchOpenMetrics.pulseW.toFixed(2) + "px";
    themeBtn.style.width = searchOpenMetrics.themeW.toFixed(2) + "px";
    if (reduced) { clearSearchClusterLock(); return; }
    searchLockTimer = setTimeout(() => {
      if (!navSearchWrap || !navSearchWrap.classList.contains("expanded")) clearSearchClusterLock();
    }, 500);
  }
  function buildCmdCatalog() {
    const items = [], seenCode = new Set();
    document.querySelectorAll(".ticker-group:first-child .ticker-item[data-ticker-code]").forEach(el => {
      const code = el.dataset.tickerCode;
      if (!code || seenCode.has(code)) return;
      seenCode.add(code);
      const name = el.dataset.stockName || code;
      const pxEl = el.querySelector(".ticker-px"), pctEl = el.querySelector(".ticker-pct");
      items.push({
        group: "个股与日 K 线", title: name, code, sub: (pxEl ? pxEl.textContent : "") + "  " + (pctEl ? pctEl.textContent : ""),
        search: (code + " " + name).toLowerCase(),
        run: () => openStockModal(code, { name, px: el.dataset.stockPx, pct: el.dataset.stockPct }),
      });
    });
    document.querySelectorAll("#view-action .strat-row").forEach(row => {
      const title = row.querySelector(".strat-title strong")?.textContent || "";
      const ret = row.querySelector(".strat-ret")?.textContent || "";
      items.push({
        group: "策略账本", title, code: row.dataset.seriesKey || "", sub: "累计 " + ret,
        search: (title + " " + (row.dataset.seriesKey || "")).toLowerCase(),
        run: () => { switchTab(document.querySelector("#tab-action"), false); row.click(); },
      });
    });
    tabBtns.forEach(btn => {
      items.push({
        group: "页面视图", title: btn.textContent, code: "", sub: "切换视图",
        search: (btn.textContent + " " + btn.id).toLowerCase(),
        run: () => switchTab(btn, false),
      });
    });
    items.push({
      group: "快捷操作", title: "切换深色 / 浅色外观", code: "Theme", sub: "即时生效",
      search: "theme 深色 浅色 外观 主题",
      run: () => themeBtn && themeBtn.click(),
    });
    return items;
  }
  const cmdCatalog = buildCmdCatalog();
  function renderCatalogInto(listEl, q, setIdxFn, onPickFn) {
    if (!listEl) return [];
    const kw = String(q || "").trim().toLowerCase();
    const matches = kw ? cmdCatalog.filter(it => it.search.includes(kw)) : cmdCatalog.slice(0, 12);
    listEl.textContent = "";
    if (!matches.length) {
      const em = document.createElement("div"); em.className = "sm-empty"; em.style.padding = "18px 12px";
      em.textContent = "未找到匹配的股票、策略或页面。";
      listEl.append(em); return matches;
    }
    let lastGroup = "";
    matches.forEach((it, i) => {
      if (it.group !== lastGroup) {
        lastGroup = it.group;
        const g = document.createElement("div"); g.className = "cmd-group-lbl"; g.textContent = it.group;
        listEl.append(g);
      }
      const b = document.createElement("button"); b.type = "button"; b.className = "cmd-item" + (i === 0 ? " selected" : "");
      b.setAttribute("role", "option");
      const l = document.createElement("span"); l.className = "cmd-item-left";
      const st = document.createElement("strong"); st.textContent = it.title;
      l.append(st);
      if (it.code) { const cd = document.createElement("code"); cd.className = "mono cmd-item-sub"; cd.textContent = it.code; l.append(cd); }
      const r = document.createElement("span"); r.className = "cmd-item-sub num"; r.textContent = it.sub;
      b.append(l, r);
      b.addEventListener("pointerenter", () => setIdxFn(i));
      b.addEventListener("click", () => onPickFn(it));
      listEl.append(b);
    });
    return matches;
  }
  function highlightList(listEl, activeIdx) {
    if (!listEl) return;
    [...listEl.querySelectorAll(".cmd-item")].forEach((el, i) => {
      el.classList.toggle("selected", i === activeIdx);
      if (i === activeIdx) el.scrollIntoView({ block: "nearest" });
    });
  }
  function renderCmdList(q) {
    cmdIdx = 0;
    cmdFlat = renderCatalogInto(cmdList, q, i => { cmdIdx = i; highlightList(cmdList, cmdIdx); }, it => { closeCmd(); it.run(); });
  }
  function renderSpotList(q) {
    spotIdx = 0;
    spotFlat = renderCatalogInto(spotList, q, i => { spotIdx = i; highlightList(spotList, spotIdx); }, it => { closeSpotlight(); it.run(); });
  }
  function openCmd() {
    if (!navSearchWrap || !cmdDropdown) return;
    clearTimeout(cmdCloseTimer);
    if (smBack && !smBack.hidden) closeStockModal();
    setPulseOpen(false);
    setDatePopOpen(false);
    lockSearchClusterForOpen();
    navSearchWrap.classList.add("expanded");
    if (navInner) navInner.classList.add("search-open");
    if (cmdTrigger) cmdTrigger.setAttribute("aria-expanded", "true");
    if (cmdInput) { cmdInput.tabIndex = 0; cmdInput.value = ""; }
    cmdDropdown.classList.remove("closing");
    cmdDropdown.classList.add("entering");
    cmdDropdown.hidden = false;
    renderCmdList("");
    requestAnimationFrame(() => cmdDropdown.classList.remove("entering"));
    if (cmdInput) cmdInput.focus();
  }
  function closeCmd() {
    if (!navSearchWrap || !navSearchWrap.classList.contains("expanded")) return;
    clearTimeout(cmdCloseTimer);
    navSearchWrap.classList.remove("expanded");
    if (navInner) navInner.classList.remove("search-open");
    unlockSearchClusterOnClose();
    if (cmdTrigger) cmdTrigger.setAttribute("aria-expanded", "false");
    if (cmdInput) { cmdInput.tabIndex = -1; cmdInput.blur(); }
    if (!cmdDropdown || cmdDropdown.hidden) return;
    if (reduced) { cmdDropdown.hidden = true; return; }
    cmdDropdown.classList.add("closing");
    cmdCloseTimer = setTimeout(() => { cmdDropdown.hidden = true; cmdDropdown.classList.remove("closing"); }, 195);
  }
  function openSpotlight() {
    if (!spotBack) return;
    clearTimeout(spotCloseTimer);
    if (smBack && !smBack.hidden) closeStockModal();
    setPulseOpen(false);
    setDatePopOpen(false);
    closeCmd();
    spotBack.classList.remove("closing");
    spotBack.classList.add("entering");
    spotBack.hidden = false;
    if (spotInput) spotInput.value = "";
    renderSpotList("");
    requestAnimationFrame(() => { spotBack.classList.remove("entering"); if (spotInput) spotInput.focus(); });
  }
  function closeSpotlight() {
    if (!spotBack || spotBack.hidden) return;
    clearTimeout(spotCloseTimer);
    if (spotInput) spotInput.blur();
    if (reduced) { spotBack.hidden = true; return; }
    spotBack.classList.add("closing");
    spotCloseTimer = setTimeout(() => { spotBack.hidden = true; spotBack.classList.remove("closing"); }, 220);
  }
  if (cmdTrigger) cmdTrigger.addEventListener("click", e => {
    e.stopPropagation();
    if (navSearchWrap && navSearchWrap.classList.contains("expanded")) { if (cmdInput) cmdInput.focus(); }
    else openCmd();
  });
  if (searchEscHint) searchEscHint.addEventListener("click", e => { e.stopPropagation(); closeCmd(); });
  if (railSearchBtn) railSearchBtn.addEventListener("click", e => { e.stopPropagation(); openSpotlight(); });
  if (railThemeBtn) railThemeBtn.addEventListener("click", () => themeBtn && themeBtn.click());
  if (railTopBtn) railTopBtn.addEventListener("click", () => window.scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" }));
  if (spotEsc) spotEsc.addEventListener("click", closeSpotlight);
  if (spotBack) spotBack.addEventListener("click", e => { if (e.target === spotBack) closeSpotlight(); });
  document.addEventListener("pointerdown", e => {
    if (!navSearchWrap || !navSearchWrap.classList.contains("expanded")) return;
    if (navSearchWrap.contains(e.target) || (cmdDropdown && cmdDropdown.contains(e.target))) return;
    closeCmd();
  }, true);
  if (cmdInput) {
    cmdInput.addEventListener("input", () => renderCmdList(cmdInput.value));
    cmdInput.addEventListener("keydown", e => {
      if (e.key === "ArrowDown" && cmdFlat.length) { e.preventDefault(); cmdIdx = (cmdIdx + 1) % cmdFlat.length; highlightList(cmdList, cmdIdx); }
      else if (e.key === "ArrowUp" && cmdFlat.length) { e.preventDefault(); cmdIdx = (cmdIdx - 1 + cmdFlat.length) % cmdFlat.length; highlightList(cmdList, cmdIdx); }
      else if (e.key === "Enter" && cmdFlat[cmdIdx]) { e.preventDefault(); const fn = cmdFlat[cmdIdx].run; closeCmd(); fn(); }
      else if (e.key === "Escape") { e.preventDefault(); closeCmd(); }
    });
  }
  if (spotInput) {
    spotInput.addEventListener("input", () => renderSpotList(spotInput.value));
    spotInput.addEventListener("keydown", e => {
      if (e.key === "ArrowDown" && spotFlat.length) { e.preventDefault(); spotIdx = (spotIdx + 1) % spotFlat.length; highlightList(spotList, spotIdx); }
      else if (e.key === "ArrowUp" && spotFlat.length) { e.preventDefault(); spotIdx = (spotIdx - 1 + spotFlat.length) % spotFlat.length; highlightList(spotList, spotIdx); }
      else if (e.key === "Enter" && spotFlat[spotIdx]) { e.preventDefault(); const fn = spotFlat[spotIdx].run; closeSpotlight(); fn(); }
      else if (e.key === "Escape") { e.preventDefault(); closeSpotlight(); }
    });
  }
  document.addEventListener("keydown", e => {
    const isExp = Boolean(navSearchWrap && navSearchWrap.classList.contains("expanded"));
    const isSpot = Boolean(spotBack && !spotBack.hidden);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (isDocked) { if (isSpot) closeSpotlight(); else openSpotlight(); }
      else { if (isExp) closeCmd(); else openCmd(); }
    } else if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (!/^(INPUT|TEXTAREA|SELECT)$/.test(tag) && !isExp && !isSpot) { e.preventDefault(); if (isDocked) openSpotlight(); else openCmd(); }
    } else if (e.key === "Escape") {
      if (isSpot) closeSpotlight();
      else if (isExp) closeCmd();
    }
  });
  const railTopArc = document.querySelector(".rail-top-arc");
  const railRingR = Number(railTopArc && railTopArc.getAttribute("r")) || 13.5;
  const railRingCirc = 2 * Math.PI * railRingR;
  let scrollRingRaf = 0;
  function syncScrollRing() {
    scrollRingRaf = 0;
    if (!railTopArc) return;
    const docEl = document.documentElement;
    const maxY = Math.max(0, (docEl.scrollHeight || 0) - (window.innerHeight || 0));
    const y = window.scrollY || window.pageYOffset || 0;
    const pct = maxY > 0 ? Math.max(0, Math.min(1, y / maxY)) : 0;
    railTopArc.style.strokeDashoffset = (railRingCirc * (1 - pct)).toFixed(2);
  }
  function scheduleScrollRing() {
    if (!railTopArc || scrollRingRaf) return;
    scrollRingRaf = requestAnimationFrame(syncScrollRing);
  }
  const navBar = document.querySelector(".nav-bar");
  function updateScrollDock() {
    scheduleScrollRing();
    const y = window.scrollY || window.pageYOffset || 0;
    if (navBar) navBar.classList.toggle("scrolled", y > 8);
    const canDock = window.innerWidth >= 1360;
    const next = canDock && (isDocked ? y >= 48 : y >= 72);
    if (next === isDocked) return;
    isDocked = next;
    document.body.classList.toggle("scrolled-dock", isDocked);
    if (pulsePop && !pulsePop.hidden) {
      pulseAnchorEl = isDocked ? (railBreadthBtn || pulseBtn) : pulseBtn;
      positionPulsePopover(pulseAnchorEl);
    }
    if (isDocked) { closeCmd(); syncRailPill(true); }
  }
  window.addEventListener("scroll", updateScrollDock, { passive: true });
  window.addEventListener("resize", updateScrollDock, { passive: true });
  updateScrollDock();
  syncScrollRing();
  requestAnimationFrame(syncScrollRing);

  // Lake 36-Year Regime Timeline (Animated Callout)
  const eraNodes = [...document.querySelectorAll(".era-node")];
  const eraBar = document.querySelector("#era-detail-bar");
  eraNodes.forEach(node => node.addEventListener("click", () => {
    setPressed(eraNodes, node);
    if (!eraBar) return;
    eraBar.textContent = "";
    const dt = node.dataset.eraDt || "";
    const isCur = dt === "2026-07-06";
    const isLegacy = dt === "1998-04-22";
    const tag = document.createElement("span");
    tag.className = isLegacy ? "soft-tag era-legacy" : "soft-tag";
    tag.textContent = isCur ? "现行" : (isLegacy ? "历史旧规" : "制度演进");
    const dtEl = document.createElement("strong"); dtEl.className = "mono"; dtEl.textContent = dt;
    const bandEl = document.createElement("span"); bandEl.className = "soft-tag"; bandEl.textContent = node.dataset.eraBand || "";
    const descEl = document.createElement("span"); descEl.textContent = node.dataset.eraDesc || node.dataset.era || "";
    eraBar.append(tag, dtEl, bandEl, descEl);
    if (!reduced) { eraBar.classList.remove("era-pop"); void eraBar.offsetWidth; eraBar.classList.add("era-pop"); }
  }));

  // Real-time Beijing Next Trigger Window (14:40) Updater
  const tradingCal = state?.trading_calendar || {};
  const openTradingDates = new Set(Array.isArray(tradingCal.open) ? tradingCal.open : []);
  function computeNextTriggerWindow(beijingDate) {
    const bjt = beijingDate instanceof Date ? beijingDate : new Date(Date.now() + 8 * 3600000);
    const iso = bjt.toISOString();
    const todayStr = iso.slice(0, 10);
    const hour = bjt.getUTCHours();
    const minute = bjt.getUTCMinutes();
    const schedule = document.querySelector(".session-grid");
    const holidayOverride = schedule && todayStr === schedule.dataset.marketDate && schedule.dataset.holiday === "true";
    let isTrading = false;
    if (holidayOverride) {
      isTrading = false;
    } else if (tradingCal.min && tradingCal.max && todayStr >= tradingCal.min && todayStr <= tradingCal.max) {
      isTrading = openTradingDates.has(todayStr);
    } else {
      isTrading = bjt.getUTCDay() % 6 !== 0;
    }
    const beforeCutoff = hour < 14 || (hour === 14 && minute < 40);
    return (isTrading && beforeCutoff) ? "当前交易日 14:40" : "下个交易日 14:40";
  }
  function updateTriggerWindow(beijingDate) {
    const el = document.querySelector("#next-trigger-window");
    if (el) el.textContent = computeNextTriggerWindow(beijingDate);
  }
  window.__computeNextTriggerWindow = computeNextTriggerWindow;
  window.__updateTriggerWindow = updateTriggerWindow;
  updateTriggerWindow();
  const dashboardIntervals = [setInterval(() => updateTriggerWindow(), 15000)]; // CHANGED

  // Live Local HTTP Clock & Polling
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    const schedule = document.querySelector(".session-grid");
    function updateClock() {
      if (!schedule) return;
      const beijing = new Date(Date.now() + 8 * 3600000);
      const now = beijing.toISOString();
      const holiday = now.slice(0, 10) === schedule.dataset.marketDate && schedule.dataset.holiday === "true";
      const trading = beijing.getUTCDay() % 6 !== 0 && !holiday;
      const windows = [...schedule.querySelectorAll("[data-start]")];
      const active = trading ? windows.findLast(item => item.dataset.start <= now.slice(11, 16)) : null;
      windows.forEach(item => {
        if (item === active) item.setAttribute("aria-current", "step");
        else item.removeAttribute("aria-current");
      });
      if (liveStatusBtn) liveStatusBtn.dataset.sessionState = active ? (active.dataset.sessionState || "closed") : "closed";
      if (railLiveBtn) railLiveBtn.dataset.sessionState = active ? (active.dataset.sessionState || "closed") : "closed";
    }
    updateClock();
    dashboardIntervals.push(setInterval(updateClock, 15000)); // CHANGED
    dashboardIntervals.push(setInterval(function () { // CHANGED
      fetch("/api/state.json", { cache: "no-store" })
        .then(r => r.ok ? r.json() : null)
        .then(data => {
          const ts = document.querySelector("#sync-ts");
          if (data?.generated_at && ts) ts.textContent = data.trade_date + " · 已同步 " + data.generated_at;
        })
        .catch(() => {});
    }, 30000)); // CHANGED
  }
  const rmBack = document.querySelector("#review-modal-backdrop");
  const rmClose = document.querySelector("#rm-close");
  const reviewsData = Array.isArray(state?.research?.reviews) ? state.research.reviews : [];
  let readingTrigger = null; // CHANGED
  function closeReviewModal() {
    if (rmBack) rmBack.hidden = true;
    readingTrigger?.focus({ preventScroll: true }); // CHANGED
    readingTrigger = null; // CHANGED
  }
  function openReviewByIdx(idx) {
    const item = reviewsData[Number(idx)];
    if (!item) return; // CHANGED
    openReadingModal(item.title || "复盘归档", [item.date, item.source || "TapeLock"].filter(Boolean).join(" · "), // CHANGED
      String(item.report_type).toLowerCase() === "weekend" ? "周末复盘会" : "每日审计复盘", item.body_html); // CHANGED
  }
  function openReadingModal(title, meta, badge, renderedMarkdown) { // CHANGED
    if (!rmBack) return;
    readingTrigger = document.activeElement;
    document.querySelector("#rm-title").textContent = title;
    document.querySelector("#rm-meta").textContent = meta;
    document.querySelector("#rm-badge").textContent = badge;
    // The server builds this fragment from escaped Markdown and fixed HTML tags.
    document.querySelector("#rm-body").innerHTML = renderedMarkdown;
    rmBack.hidden = false;
    rmBack.querySelector(".review-modal").scrollTop = 0;
    rmClose?.focus();
  }
  const reviewListEl = document.querySelector("#review-list");
  if (reviewListEl) {
    reviewListEl.addEventListener("click", e => {
      const btn = e.target.closest("[data-review-idx]");
      if (btn) openReviewByIdx(btn.dataset.reviewIdx);
    });
  }
  if (rmClose) rmClose.addEventListener("click", closeReviewModal);
  if (rmBack) rmBack.addEventListener("click", e => { if (e.target === rmBack) closeReviewModal(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && rmBack && !rmBack.hidden) closeReviewModal(); });

  const cctvGridEl = document.querySelector("#cctv-grid");
  const cctvCountEl = document.querySelector("#cctv-count");
  const newsByDate = (state?.research?.news_by_date) || {};
  const newsDates = Array.isArray(state?.research?.news_dates) ? state.research.news_dates : Object.keys(newsByDate).sort().reverse();
  function cctvToneMeta(raw) {
    const t = String(raw || "").trim();
    if (/偏多|利好|积极|提振|催化/.test(t)) return ["tone-up", t];
    if (/偏空|利空|承压|谨慎|风险/.test(t)) return ["tone-down", t];
    return ["tone-neutral", t || "政策观察"];
  }
  function renderCctvForDate(dt) {
    if (!cctvGridEl) return;
    const items = dt
      ? (Array.isArray(newsByDate[dt]) ? newsByDate[dt] : [])
      : newsDates.flatMap(d => (Array.isArray(newsByDate[d]) ? newsByDate[d] : []).map(it => ({
          ...it,
          published_at: (it.published_at && /^\\d{4}-\\d{2}-\\d{2}/.test(it.published_at))
            ? it.published_at
            : (d + " " + (it.published_at || "19:00")),
        })));
    cctvGridEl.textContent = "";
    if (!items.length) {
      const em = document.createElement("div");
      em.className = "empty-inline";
      em.textContent = emptyDateMessage(dt, "暂无新闻联播政策要点。"); // CHANGED
      cctvGridEl.append(em);
    } else {
      items.forEach(it => {
        const card = document.createElement("details");
        card.className = "cctv-card";
        const sum = document.createElement("summary");
        sum.className = "cctv-summary";
        const meta = document.createElement("div");
        meta.className = "cctv-meta";
        const [toneCls, toneLbl] = cctvToneMeta(it.sentiment);
        const tone = document.createElement("span");
        tone.className = "cctv-tone " + toneCls;
        tone.textContent = toneLbl;
        const ts = document.createElement("span");
        ts.className = "cctv-ts mono muted";
        ts.textContent = it.published_at || "19:00";
        meta.append(tone, ts);
        const title = document.createElement("strong");
        title.className = "cctv-title";
        title.textContent = it.title || "政策要点";
        sum.append(meta, title);
        const sectors = Array.isArray(it.sectors) ? it.sectors.filter(Boolean).slice(0, 4) : [];
        if (sectors.length) {
          const tags = document.createElement("div");
          tags.className = "cctv-tags";
          sectors.forEach(s => {
            const tg = document.createElement("span");
            tg.className = "cctv-tag";
            tg.textContent = s;
            tags.append(tg);
          });
          sum.append(tags);
        }
        const hint = document.createElement("span");
        hint.className = "cctv-expand-hint";
        hint.textContent = "展开摘要";
        sum.append(hint);
        const body = document.createElement("p");
        body.className = "cctv-body";
        body.textContent = it.summary || "—";
        card.append(sum, body);
        cctvGridEl.append(card);
      });
    }
    if (cctvCountEl) cctvCountEl.textContent = items.length ? ("共 " + items.length + " 条 · 可下滑阅读") : "0 条要点";
    cctvGridEl.scrollTop = 0;
  }
  const cctvSwitcher = bindDateSwitcher("cctv", newsDates, renderCctvForDate);

  function emptyDateMessage(dt, fallback) { // CHANGED
    return dt ? dt + " 暂无记录 · 可切「全部」或点日历查看历史" : fallback;
  }
  function bindAnnouncementDates(key, list, scroller, subtitle) { // CHANGED
    if (!list) return;
    const rows = [...list.querySelectorAll("[data-ann-date]")];
    const dates = [...new Set(rows.map(r => r.dataset.annDate))].sort().reverse();
    const count = document.getElementById(key + "-count");
    const empty = list.querySelector("[data-empty]");
    const emptyText = empty.querySelector("td") || empty;
    const render = dt => {
      rows.forEach(row => { row.hidden = Boolean(dt && row.dataset.annDate !== dt); });
      const visible = rows.filter(row => !row.hidden).length;
      empty.hidden = visible > 0;
      emptyText.textContent = emptyDateMessage(dt, "暂无公告。");
      count.textContent = visible ? "共 " + visible + " 条 · 可下滑阅读" : "0 条";
      if (subtitle) subtitle.textContent = "只卖不买 " + subtitle.dataset.sellOnly + " 项 · 公告 " + visible + " 条";
      scroller.scrollTop = 0;
    };
    bindDateSwitcher(key, dates, render);
    render(document.querySelector('[data-date-switcher="' + key + '"]').dataset.value);
  }
  bindAnnouncementDates("events", document.querySelector("#events-tbody"), document.querySelector("#events-table-wrap"), document.querySelector("#events-summary-sub")); // CHANGED
  { // CHANGED: intersect the disclosure date with the selected holdings account.
    const panel = document.querySelector(".held-ann-panel");
    const switcher = panel.querySelector("[data-date-switcher]");
    const scroller = panel.querySelector(".held-ann-scroll");
    const rows = [...panel.querySelectorAll("[data-ann-date]")];
    const dates = [...new Set(rows.map(row => row.dataset.annDate))].sort().reverse();
    const count = panel.querySelector("#held-events-count");
    const subtitle = panel.querySelector("#held-events-sub");
    const columns = panel.querySelector(".held-ann-columns");
    const empty = panel.querySelector("[data-empty]");
    const render = dt => {
      let visible = 0;
      rows.forEach(row => {
        const matchBook = activeBookFilter === "all" || row.dataset.annBooks.split(" ").includes(activeBookFilter);
        row.hidden = !matchBook || Boolean(dt && row.dataset.annDate !== dt);
        if (!row.hidden) visible++;
      });
      count.value = visible + " 条";
      columns.hidden = visible === 0;
      empty.hidden = visible > 0;
      empty.textContent = (dt ? dt + " " : "") + "暂无持仓股公告";
      subtitle.textContent = (activeBookFilter === "all" ? "当前持仓标的" : "当前策略持仓标的") + " · 巨潮官方信披同步";
      scroller.scrollTop = 0;
    };
    bindDateSwitcher("held-events", dates, render);
    syncHeldAnnouncements = () => render(switcher.dataset.value);
    syncHeldAnnouncements();
  }

  const macroListEl = document.querySelector("#macro-list");
  const macroCountEl = document.querySelector("#macro-count");
  const reviewCountEl = document.querySelector("#review-count");
  const intelSubEl = document.querySelector("#intel-summary-sub");
  const intelTotEl = document.querySelector("#intel-total-count");
  const macroByDate = (state?.research?.macro_by_date) || {};
  const macroDates = Array.isArray(state?.research?.macro_dates) ? state.research.macro_dates : Object.keys(macroByDate).sort().reverse();
  let curMacroShown = macroDates.length && Array.isArray(macroByDate[macroDates[0]]) ? macroByDate[macroDates[0]].length : 0;
  let curReviewShown = reviewsData.length;
  let lastMacroSyncHM = "";
  let macroTotalItems = macroDates.length && Array.isArray(macroByDate[macroDates[0]]) ? macroByDate[macroDates[0]].length : 0;
  function syncIntelBadges() {
    if (intelSubEl) intelSubEl.textContent = "快讯 " + curMacroShown + " 条 · 复盘 " + curReviewShown + " 篇";
    const tot = curMacroShown + curReviewShown;
    if (intelTotEl) intelTotEl.textContent = tot ? ("共 " + tot + " 条 · 可下滑阅读") : "0 条";
  }
  function renderMacroForDate(dt) {
    if (!macroListEl) return;
    const items = dt
      ? (Array.isArray(macroByDate[dt]) ? macroByDate[dt] : [])
      : macroDates.flatMap(d => (Array.isArray(macroByDate[d]) ? macroByDate[d] : []).map(it => ({
          ...it,
          published_at: (it.published_at && /^\\d{4}-\\d{2}-\\d{2}/.test(it.published_at))
            ? it.published_at
            : (d + (it.published_at ? " " + it.published_at : "")),
        })));
    macroListEl.textContent = "";
    if (!items.length) {
      const em = document.createElement("div");
      em.className = "empty-inline";
      em.textContent = emptyDateMessage(dt, "暂无宏观政策与巨潮公告快讯。"); // CHANGED
      macroListEl.append(em);
    } else {
      items.forEach(it => {
        const row = document.createElement("details");
        row.className = "digest-row";
        const sum = document.createElement("summary");
        const d = document.createElement("span");
        d.className = "digest-date mono muted";
        d.textContent = it.published_at || dt;
        const t = document.createElement("span");
        t.className = "digest-title";
        t.textContent = it.title || "";
        const src = document.createElement("span");
        src.className = "digest-src";
        src.textContent = it.source || "宏观快讯";
        sum.append(d, t, src);
        const p = document.createElement("p");
        p.textContent = it.summary || "—";
        row.append(sum, p);
        macroListEl.append(row);
      });
    }
    curMacroShown = items.length;
    if (macroCountEl) {
      if (!items.length) macroCountEl.textContent = "0 条";
      else if (lastMacroSyncHM) macroCountEl.textContent = "共 " + items.length + " 条 · 实时 " + lastMacroSyncHM;
      else macroCountEl.textContent = "共 " + items.length + " 条 · 可下滑阅读";
    }
    syncIntelBadges();
    macroListEl.scrollTop = 0;
  }
  const macroSwitcher = bindDateSwitcher("macro", macroDates, renderMacroForDate);

  function beijingPartsFromEpochSec(sec) {
    const d = new Date((Number(sec) + 8 * 3600) * 1000);
    const pad = n => String(n).padStart(2, "0");
    const y = d.getUTCFullYear();
    const m = pad(d.getUTCMonth() + 1);
    const day = pad(d.getUTCDate());
    const hh = pad(d.getUTCHours());
    const mm = pad(d.getUTCMinutes());
    const ss = pad(d.getUTCSeconds());
    return {
      date: y + "-" + m + "-" + day,
      hm: hh + ":" + mm,
      hms: hh + ":" + mm + ":" + ss,
      full: y + "-" + m + "-" + day + " " + hh + ":" + mm,
    };
  }
  function stripHtmlSafe(raw) {
    const s = String(raw || "");
    if (!s) return "";
    if (s.indexOf("<") === -1 && s.indexOf("&") === -1) return s.replace(/\\s+/g, " ").trim();
    try {
      const doc = new DOMParser().parseFromString(s, "text/html");
      return String(doc?.body?.textContent || "").replace(/\\s+/g, " ").trim();
    } catch (_) {
      return s.replace(/<[^>]*>/g, " ").replace(/\\s+/g, " ").trim();
    }
  }
  function normalizeMacroDedupKey(it) {
    const titleKey = String(it?.title || "").replace(/\\s+/g, "").slice(0, 36);
    const tsKey = String(it?.published_at || "").slice(0, 16);
    return tsKey + "|" + titleKey;
  }
  function mergeMacroItems(incoming) {
    if (!Array.isArray(incoming) || !incoming.length) return new Set();
    const touched = new Set();
    const byDate = {};
    incoming.forEach(it => {
      if (!it || !it.trade_date || !it.title) return;
      (byDate[it.trade_date] ||= []).push(it);
    });
    Object.keys(byDate).forEach(dt => {
      const existing = Array.isArray(macroByDate[dt]) ? macroByDate[dt] : [];
      const seenIds = new Set(existing.map(x => x?.id).filter(Boolean));
      const seenKeys = new Set(existing.map(normalizeMacroDedupKey));
      const seenTitles = new Set(existing.map(x => String(x?.title || "").replace(/\\s+/g, "").slice(0, 60)).filter(Boolean));
      let added = 0;
      const next = [...existing];
      byDate[dt].forEach(it => {
        const title60 = String(it.title || "").replace(/\\s+/g, "").slice(0, 60);
        const key = normalizeMacroDedupKey(it);
        if ((it.id && seenIds.has(it.id)) || seenKeys.has(key) || (title60 && seenTitles.has(title60))) return;
        if (it.id) seenIds.add(it.id);
        seenKeys.add(key);
        if (title60) seenTitles.add(title60);
        next.push(it);
        added++;
      });
      if (added > 0 || !macroByDate[dt]) {
        next.sort((a, b) => String(b.published_at || "").localeCompare(String(a.published_at || "")) || (Number(b.ts || 0) - Number(a.ts || 0)));
        macroByDate[dt] = next;
        touched.add(dt);
      }
    });
    if (touched.size > 0) {
      const sortedDates = Object.keys(macroByDate).filter(d => Array.isArray(macroByDate[d]) && macroByDate[d].length > 0).sort().reverse().slice(0, 14);
      macroDates.length = 0;
      sortedDates.forEach(d => macroDates.push(d));
      if (macroSwitcher) macroSwitcher.setDates(macroDates);
    }
    return touched;
  }

  let wscnInFlight = false;
  let lastWscnFetchMs = 0;
  const WSCN_ENDPOINTS = [
    ["lives", "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=global-channel&client=pc&limit=30"],
    ["lives", "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=a-stock-channel&client=pc&limit=30"],
    ["flow", "https://api-one-wscn.awtmt.com/apiv1/content/information-flow?channel=global&accept=article&limit=10"],
  ];
  async function syncWallstreetCnLive() {
    if (wscnInFlight || !macroListEl) return;
    wscnInFlight = true;
    try {
      const fetchOne = async ([kind, url]) => {
        const opts = { cache: "no-store", mode: "cors" };
        if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
          opts.signal = AbortSignal.timeout(8000);
        }
        const resp = await fetch(url, opts);
        if (!resp.ok) return [];
        const body = await resp.json();
        const items = body?.data?.items;
        if (!Array.isArray(items)) return [];
        const out = [];
        items.forEach(raw => {
          const it = kind === "flow" && raw?.resource && typeof raw.resource === "object" ? raw.resource : raw;
          if (!it || typeof it !== "object") return;
          const ts = Number(it.display_time || 0);
          if (!Number.isFinite(ts) || ts <= 0) return;
          const parts = beijingPartsFromEpochSec(ts);
          const content = stripHtmlSafe(kind === "flow" ? (it.content_short || it.summary || it.content || "") : (it.content_text || it.content || ""));
          const rawTitle = stripHtmlSafe(it.title || "");
          const title = (rawTitle || content.slice(0, 80)).slice(0, 120);
          if (!title && !content) return;
          const summary = (content || rawTitle || "—").slice(0, 400);
          const src = kind === "flow" ? (stripHtmlSafe(it.source_name || "") || "华尔街见闻") : "华尔街见闻";
          out.push({
            id: it.id ? ((kind === "flow" ? "wscn-art:" : "wscn:") + String(it.id)) : "",
            trade_date: parts.date,
            published_at: parts.full,
            ts,
            score: Number(it.score || 1),
            title,
            summary,
            source: src,
          });
        });
        return out;
      };
      const batches = await Promise.all(WSCN_ENDPOINTS.map(ep => fetchOne(ep).catch(() => [])));
      const merged = batches.flat();
      if (!merged.length) return;
      const nowParts = beijingPartsFromEpochSec(Math.floor(Date.now() / 1000));
      lastMacroSyncHM = nowParts.hms;
      lastWscnFetchMs = Date.now();
      const touched = mergeMacroItems(merged);
      if (macroSwitcher) {
        if (nowParts.date > macroSwitcher.getToday()) macroSwitcher.setToday(nowParts.date);
        const curVal = macroSwitcher.getValue();
        if (!macroSwitcher.hasUserPicked() && Array.isArray(macroByDate[nowParts.date]) && macroByDate[nowParts.date].length && curVal !== nowParts.date) {
          macroSwitcher.applyValue(nowParts.date);
          return;
        }
        if (curVal === "" || touched.has(curVal)) renderMacroForDate(curVal);
        else if (macroCountEl && curMacroShown > 0) macroCountEl.textContent = "共 " + curMacroShown + " 条 · 实时 " + lastMacroSyncHM;
      } else {
        renderMacroForDate(nowParts.date);
      }
    } catch (_) {
    } finally {
      wscnInFlight = false;
    }
  }

  let cctvInFlight = false;
  function parseCctvBriefItems(brief, dt) {
    const text = String(brief || "").replace(/^本期节目主要内容[:：]?\\s*/m, "").trim();
    if (!text) return [];
    const chunks = text.split(/\\r?\\n(?=\\d+[.．、])/).map(s => s.replace(/^\\d+[.．、]\\s*/, "").replace(/\\s+/g, " ").trim()).filter(Boolean);
    return chunks.map(line => ({
      trade_date: dt,
      published_at: dt + " 19:00",
      title: line.slice(0, 120),
      summary: line,
      sectors: [],
      sentiment: "政策观察",
    }));
  }
  function syncCctvLive() {
    if (cctvInFlight || !cctvGridEl || typeof document === "undefined") return;
    cctvInFlight = true;
    const cbName = "__tapelockCctvCb_" + Date.now();
    let scriptEl = null;
    let timerId = null;
    const cleanup = () => {
      if (timerId) { clearTimeout(timerId); timerId = null; }
      try { delete window[cbName]; } catch (_) { window[cbName] = undefined; }
      if (scriptEl && scriptEl.parentNode) scriptEl.parentNode.removeChild(scriptEl);
      cctvInFlight = false;
    };
    window[cbName] = payload => {
      try {
        const list = payload?.data?.list;
        if (Array.isArray(list) && list.length) {
          let changed = false;
          list.forEach(ep => {
            if (!ep || typeof ep !== "object") return;
            const m = String(ep.title || "").match(/^《新闻联播》\\s*(\\d{4})(\\d{2})(\\d{2})(?!\\d)/); // CHANGED
            if (!m) return;
            const dt = m[1] + "-" + m[2] + "-" + m[3];
            if (Array.isArray(newsByDate[dt]) && newsByDate[dt].length > 0) return;
            const parsed = parseCctvBriefItems(ep.brief, dt);
            if (parsed.length) {
              newsByDate[dt] = parsed;
              changed = true;
            }
          });
          const bjtToday = beijingPartsFromEpochSec(Math.floor(Date.now() / 1000)).date;
          if (cctvSwitcher && bjtToday > cctvSwitcher.getToday()) cctvSwitcher.setToday(bjtToday);
          if (changed) {
            const sorted = Object.keys(newsByDate).filter(d => Array.isArray(newsByDate[d]) && newsByDate[d].length > 0).sort().reverse().slice(0, 14);
            newsDates.length = 0;
            sorted.forEach(d => newsDates.push(d));
            if (cctvSwitcher) {
              cctvSwitcher.setDates(newsDates);
              const curVal = cctvSwitcher.getValue();
              if (!cctvSwitcher.hasUserPicked() && Array.isArray(newsByDate[bjtToday]) && newsByDate[bjtToday].length && curVal !== bjtToday) {
                cctvSwitcher.applyValue(bjtToday);
              } else if (curVal === "" || curVal === bjtToday) {
                renderCctvForDate(curVal);
              }
            }
          }
        }
      } catch (_) {
      } finally {
        cleanup();
      }
    };
    timerId = setTimeout(cleanup, 8000);
    scriptEl = document.createElement("script");
    scriptEl.async = true;
    scriptEl.onerror = cleanup;
    scriptEl.src = "https://api.cntv.cn/NewVideo/getVideoListByColumn?id=TOPC1451528971114112&n=10&sort=desc&p=1&mode=0&serviceId=tvcctv&cb=" + encodeURIComponent(cbName);
    (document.head || document.documentElement).appendChild(scriptEl);
  }

  syncWallstreetCnLive();
  syncCctvLive();
  dashboardIntervals.push(setInterval(() => { // CHANGED
    if (!document.hidden) syncWallstreetCnLive();
  }, 45000)); // CHANGED
  dashboardIntervals.push(setInterval(() => { // CHANGED
    if (!document.hidden) syncCctvLive();
  }, 300000)); // CHANGED
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && Date.now() - lastWscnFetchMs > 15000) {
      syncWallstreetCnLive();
    }
  });

  const reviewDates = Array.isArray(state?.research?.review_dates) ? state.research.review_dates : [];
  function renderReviewsForDate(dt) {
    if (!reviewListEl) return;
    const matched = reviewsData
      .map((r, idx) => ({ r, idx, revDt: r.trade_date || String(r.date || "").slice(0, 10) }))
      .filter(({ revDt }) => !dt || revDt === dt)
      .sort((a, b) => b.revDt.localeCompare(a.revDt) || a.idx - b.idx);
    reviewListEl.textContent = "";
    if (!matched.length) {
      const em = document.createElement("div");
      em.className = "empty-inline";
      em.textContent = emptyDateMessage(dt, "暂无审计及复盘归档。"); // CHANGED
      reviewListEl.append(em);
    } else {
      matched.forEach(({ r, idx }) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "digest-row review-row-btn";
        btn.dataset.reviewIdx = String(idx);
        btn.dataset.reviewDate = r.trade_date || String(r.date || "").slice(0, 10);
        const main = document.createElement("div");
        main.className = "review-row-main";
        const dEl = document.createElement("span");
        dEl.className = "digest-date mono muted";
        dEl.textContent = r.date || r.trade_date || "";
        const tEl = document.createElement("span");
        tEl.className = "digest-title";
        tEl.textContent = r.title || "";
        const sEl = document.createElement("span");
        sEl.className = "digest-src";
        const tag = String(r.report_type || "").toLowerCase() === "weekend" ? "周末复盘" : "全文阅读";
        sEl.textContent = (r.source || "TapeLock") + " · " + tag;
        main.append(dEl, tEl, sEl);
        const hint = document.createElement("small");
        hint.className = "review-summary-hint muted";
        const rawSum = String(r.summary || r.body || "—");
        hint.textContent = rawSum.length > 100 ? rawSum.slice(0, 99) + "…" : rawSum;
        btn.append(main, hint);
        reviewListEl.append(btn);
      });
    }
    curReviewShown = matched.length;
    if (reviewCountEl) reviewCountEl.textContent = matched.length ? ("共 " + matched.length + " 篇 · 可下滑阅读") : "0 篇";
    syncIntelBadges();
    reviewListEl.scrollTop = 0;
  }
  bindDateSwitcher("review", reviewDates, renderReviewsForDate);

  const pulseByDate = (state?.research?.pulse_by_date) || {};
  const pulseDates = Array.isArray(state?.research?.pulse_dates) ? state.research.pulse_dates : [];
  let pulseSwitcher = null;
  function renderPulseForDate(dt) {
    const metaEl = document.querySelector("#pulse-meta-ts");
    const gridEl = document.querySelector("#pulse-indices-grid");
    const bdRowEl = document.querySelector("#pulse-breadth-row");
    const bdTxtEl = document.querySelector("#pulse-breadth-text");
    const limTxtEl = document.querySelector("#pulse-limits-text");
    const barEl = document.querySelector("#pulse-breadth-bar");
    const histEl = document.querySelector("#pulse-history-list");
    if (!dt && pulseDates.length) {
      if (metaEl) metaEl.textContent = "近 " + pulseDates.length + " 个交易日脉搏 · 点击单日查看详情";
      if (gridEl) gridEl.hidden = true;
      if (bdRowEl) bdRowEl.hidden = true;
      if (histEl) {
        histEl.textContent = "";
        pulseDates.forEach(d => {
          const itemMp = pulseByDate[d] || state.market_pulse || {};
          const lead = (Array.isArray(itemMp.indices) && itemMp.indices[0]) || { name: "上证指数", last: null, pct: null };
          const pct = lead.pct != null ? Number(lead.pct) : null;
          const adv = Number(itemMp.advancers || 0);
          const dec = Number(itemMp.decliners || 0);
          const lu = Number(itemMp.limit_up || 0);
          const ld = Number(itemMp.limit_down || 0);
          const row = document.createElement("button");
          row.type = "button";
          row.className = "pulse-hist-row";
          const dEl = document.createElement("span");
          dEl.className = "pulse-hist-date mono num";
          dEl.textContent = d.replace(/-/g, "/");
          const mid = document.createElement("div");
          mid.className = "pulse-hist-mid";
          const bd = document.createElement("span");
          bd.className = "num";
          bd.textContent = (itemMp.advancers != null || itemMp.decliners != null) ? ("涨 " + adv.toLocaleString("en-US") + " / 跌 " + dec.toLocaleString("en-US")) : "涨 — / 跌 —";
          const lim = document.createElement("span");
          lim.className = "muted num";
          lim.textContent = (itemMp.limit_up != null || itemMp.limit_down != null) ? ("涨停 " + lu + " / 跌停 " + ld) : "涨停 — / 跌停 —";
          mid.append(bd, lim);
          const rt = document.createElement("div");
          rt.className = "pulse-hist-right num " + (pct == null ? "" : pct > 0 ? "gain" : pct < 0 ? "loss" : "");
          rt.textContent = (lead.name || "上证指数") + " " + (pct == null ? "—" : ((pct >= 0 ? "+" : "") + (pct * 100).toFixed(2) + "%"));
          row.append(dEl, mid, rt);
          row.addEventListener("click", () => { if (pulseSwitcher) pulseSwitcher.applyValue(d); });
          histEl.append(row);
        });
        histEl.hidden = false;
      }
      if (pulsePop) pulsePop.scrollTop = 0;
      return;
    }
    if (gridEl) gridEl.hidden = false;
    if (bdRowEl) bdRowEl.hidden = false;
    if (histEl) histEl.hidden = true;
    const mp = pulseByDate[dt]; // CHANGED
    if (!mp) { // CHANGED
      if (metaEl) metaEl.textContent = emptyDateMessage(dt, "暂无市场脉搏记录。");
      if (gridEl) gridEl.hidden = true;
      if (bdRowEl) bdRowEl.hidden = true;
      return;
    }
    const ts = mp.updated_at || dt || state.trade_date || "";
    if (metaEl) metaEl.textContent = (dt === state.trade_date ? (document.querySelector(".live-phase")?.textContent || "") + " · " : dt + " · ") + ts + " 北京时间";
    if (gridEl) {
      gridEl.textContent = "";
      const idxs = (Array.isArray(mp.indices) && mp.indices.length ? mp.indices : [{ name: "上证指数" }, { name: "深证成指" }, { name: "沪深300" }, { name: "主板指数" }]).slice(0, 4);
      idxs.forEach(ix => {
        const item = document.createElement("div");
        item.className = "pop-idx-item";
        const nm = document.createElement("span");
        nm.className = "pop-idx-name";
        nm.textContent = ix.name || "";
        const val = document.createElement("strong");
        val.className = "pop-idx-val num";
        val.textContent = ix.last != null ? Number(ix.last).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "—";
        const pct = ix.pct != null ? Number(ix.pct) : null;
        const pEl = document.createElement("span");
        pEl.className = "pop-idx-pct num " + (pct == null ? "" : pct > 0 ? "gain" : pct < 0 ? "loss" : "");
        pEl.textContent = pct == null ? "—" : ((pct >= 0 ? "+" : "") + (pct * 100).toFixed(2) + "%");
        item.append(nm, val, pEl);
        gridEl.append(item);
      });
    }
    const hasBd = mp.advancers != null || mp.decliners != null;
    const adv = Number(mp.advancers || 0);
    const dec = Number(mp.decliners || 0);
    const advPct = hasBd ? Math.max(0, Math.min(100, (100 * adv) / Math.max(1, adv + dec))) : 50;
    if (bdTxtEl) bdTxtEl.textContent = hasBd ? ("涨 " + adv.toLocaleString("en-US") + " / 跌 " + dec.toLocaleString("en-US")) : "涨 — / 跌 —";
    const hasLim = mp.limit_up != null || mp.limit_down != null;
    const brkRaw = mp.broken_board_rate != null ? mp.broken_board_rate : mp.broken_limit_up_rate;
    const brkTxt = brkRaw != null ? (Number(brkRaw) * 100).toFixed(2) + "%" : "—";
    if (limTxtEl) limTxtEl.textContent = (hasLim ? ("涨停 " + Number(mp.limit_up || 0) + " / 跌停 " + Number(mp.limit_down || 0)) : "涨停 — / 跌停 —") + " · 炸板率 " + brkTxt;
    if (barEl) {
      barEl.textContent = "";
      const dnPct = 100 - advPct;
      if (advPct > 0.4) { const up = document.createElement("i"); up.className = "bd-up"; up.style.flex = advPct.toFixed(1) + " 1 0%"; barEl.append(up); }
      if (dnPct > 0.4) { const dn = document.createElement("i"); dn.className = "bd-down"; dn.style.flex = dnPct.toFixed(1) + " 1 0%"; barEl.append(dn); }
    }
    if (pulsePop) pulsePop.scrollTop = 0;
  }
  pulseSwitcher = bindDateSwitcher("pulse", pulseDates, renderPulseForDate); // CHANGED

  const wkBody = document.querySelector("#pb-wk-body");
  const wkTitle = document.querySelector("#pb-wk-title");
  const wkRead = document.querySelector("#pb-wk-read"); // CHANGED
  wkRead?.addEventListener("click", () => openReviewByIdx(wkRead.dataset.reviewRef)); // CHANGED
  const wkReviews = reviewsData.filter(r => String(r.report_type || "").toLowerCase() === "weekend");
  const wkDates = [...new Set(wkReviews.map(r => r.trade_date || String(r.date || "").slice(0, 10)).filter(Boolean))].sort().reverse();
  bindDateSwitcher("weekend", wkDates, dt => {
    if (!wkBody) return;
    if (!dt) {
      if (wkTitle) wkTitle.textContent = "全部周末复盘会（共 " + wkReviews.length + " 场）";
      wkRead.hidden = true; // CHANGED
      wkBody.replaceChildren(); // CHANGED
      if (!wkReviews.length) wkBody.textContent = "暂无周末复盘会归档。"; // CHANGED
      wkReviews.forEach((r, i) => { // CHANGED
        if (i) wkBody.append(document.createElement("hr"));
        const title = document.createElement("h3");
        title.textContent = [r.trade_date || r.date, r.title || "周末复盘会"].filter(Boolean).join(" · ");
        wkBody.append(title);
        wkBody.insertAdjacentHTML("beforeend", r.body_html);
      });
      const wkBox = wkBody.closest(".pb-weekend-box");
      if (wkBox) wkBox.scrollTop = 0;
      return;
    }
    const item = wkReviews.find(r => (r.trade_date || String(r.date || "").slice(0, 10)) === dt);
    if (!item) { // CHANGED
      if (wkTitle) wkTitle.textContent = dt;
      wkRead.hidden = true;
      wkBody.textContent = emptyDateMessage(dt, "暂无周末复盘会归档。");
      return;
    }
    if (wkTitle) wkTitle.textContent = item.title || "周末复盘会";
    wkRead.hidden = false; // CHANGED
    wkRead.dataset.reviewIdx = reviewsData.indexOf(item); // CHANGED
    wkBody.innerHTML = item.body_html; // CHANGED
    const wkBox = wkBody.closest(".pb-weekend-box");
    if (wkBox) wkBox.scrollTop = 0;
  });
  const pbList = state.research.playbooks || []; // CHANGED
  if (pbList.length) {
    const pbBody = document.querySelector("#pb-body");
    let activePlaybook = pbList[0]; // CHANGED
    document.querySelector("#pb-read")?.addEventListener("click", () => { // CHANGED
      openReadingModal(document.querySelector("#pb-title").textContent, document.querySelector("#pb-meta").textContent,
        "策略心法", activePlaybook.body_html);
    });
    document.querySelectorAll("[data-pb-bot]").forEach(btn => {
      btn.addEventListener("click", () => {
        const pb = pbList[Number(btn.dataset.pbBot)];
        if (!pb) return;
        document.querySelectorAll("[data-pb-bot]").forEach(b => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-pressed", String(on));
        });
        document.querySelector("#pb-title").textContent = botDisplayLabel(pb.track, pb.arm_id); // CHANGED
        document.querySelector("#pb-meta").textContent = "第 " + String(pb.version || 0) + " 版心法";
        activePlaybook = pb; // CHANGED
        pbBody.innerHTML = pb.body_html; // CHANGED
        pbBody.closest(".pb-card").scrollTop = 0; // CHANGED
      });
    });
  }
  const revisionSelector = 'meta[name="tapelock-revision"]'; // CHANGED
  const currentRevision = document.querySelector(revisionSelector)?.content;
  const refreshUrl = new URL(window.location.href);
  const requestedRevision = refreshUrl.searchParams.get("tl_revision");
  const reloadStateKey = "tapelock_reload_ui_state:" + refreshUrl.pathname;
  let checkingRevision = false; // CHANGED
  try {
    const rawSavedUi = sessionStorage.getItem(reloadStateKey);
    if (rawSavedUi) {
      sessionStorage.removeItem(reloadStateKey); // CHANGED
      const savedUi = JSON.parse(rawSavedUi);
      if (savedUi && typeof savedUi === "object") {
        if (savedUi.tabId && savedUi.tabId !== "tab-action") {
          const tabBtn = document.querySelector("#" + savedUi.tabId);
          if (tabBtn) switchTab(tabBtn, true);
        }
        if (savedUi.activeBookFilter && savedUi.activeBookFilter !== "all") {
          const bookBtn = document.querySelector('[data-pos-filter="' + savedUi.activeBookFilter + '"]');
          if (bookBtn) bookBtn.click();
        }
        if (savedUi.cctvUserPicked && cctvSwitcher &&
            (!savedUi.cctvDate || newsDates.includes(savedUi.cctvDate) || savedUi.cctvDate === cctvSwitcher.getToday())) {
          cctvSwitcher.applyValue(savedUi.cctvDate || "", true);
        }
        cctvGridEl?.querySelectorAll(".cctv-card").forEach(card => {
          if (savedUi.cctvOpen?.includes(card.querySelector(".cctv-title")?.textContent)) card.open = true;
        });
        if (cctvGridEl) cctvGridEl.scrollTop = savedUi.cctvScroll || 0;
        if (Number(savedUi.scrollY) > 0) {
          requestAnimationFrame(() => window.scrollTo(0, Number(savedUi.scrollY) || 0));
        }
      }
    }
  } catch (e) {}
  if (requestedRevision) { // CHANGED
    refreshUrl.searchParams.delete("tl_revision");
    refreshUrl.searchParams.delete("tl_fresh");
    refreshUrl.searchParams.delete("tl_retry"); // CHANGED
    history.replaceState(history.state, "", refreshUrl);
  }
  async function checkDashboardVersion() { // CHANGED
    if (checkingRevision) return; // CHANGED
    checkingRevision = true;
    try {
      const now = Date.now();
      const manifest = await fetch("version.json?t=" + now, { cache: "no-store", signal: AbortSignal.timeout(10000) });
      if (!manifest.ok) return;
      const { revision, sha256 } = await manifest.json(); // CHANGED
      if (typeof revision !== "string" || !/^[0-9a-f]{64}$/.test(revision) ||
          revision === currentRevision) return; // CHANGED
      const nextUrl = new URL(refreshUrl);
      nextUrl.searchParams.set("tl_revision", revision);
      nextUrl.searchParams.set("tl_fresh", String(now));
      const nextPage = await fetch(nextUrl, { cache: "reload", signal: AbortSignal.timeout(10000) });
      if (!nextPage.ok || !nextPage.headers.get("Content-Type")?.includes("text/html")) return;
      if (new URL(nextPage.url).origin !== location.origin) return; // CHANGED
      const bytes = await nextPage.arrayBuffer(); // CHANGED
      if (sha256 !== undefined) { // CHANGED
        const digest = await crypto.subtle.digest("SHA-256", bytes);
        if (Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("") !== sha256) return;
      }
      const nextHtml = new TextDecoder("utf-8", { fatal: true }).decode(bytes); // CHANGED
      const doc = new DOMParser().parseFromString(nextHtml, "text/html"); // CHANGED
      if (doc.querySelector(revisionSelector)?.content !== revision ||
          !doc.querySelector("#tapelock-state-json + script:not([src])")?.textContent ||
          !nextHtml.trimEnd().endsWith("</body>\\n</html>")) return; // CHANGED
      try {
        sessionStorage.setItem(reloadStateKey, JSON.stringify({
          tabId: tabBtns.find(tab => tab.getAttribute("aria-selected") === "true")?.id,
          activeBookFilter,
          cctvDate: cctvSwitcher?.getValue(),
          cctvUserPicked: cctvSwitcher?.hasUserPicked(),
          cctvOpen: [...(cctvGridEl?.querySelectorAll(".cctv-card[open] .cctv-title") || [])].map(el => el.textContent),
          cctvScroll: cctvGridEl?.scrollTop,
          scrollY: window.scrollY,
        }));
      } catch {}
      // Install the verified response at the original URL without another HTTP navigation.
      dashboardIntervals.forEach(id => clearInterval(id)); // CHANGED
      document.open(); // CHANGED
      document.write(nextHtml); // CHANGED
      document.close(); // CHANGED
    } catch {} finally { checkingRevision = false; } // CHANGED
  }
  if (currentRevision && /^https?:$/.test(location.protocol)) {
    window.__tapelockVersionPoller = setInterval(checkDashboardVersion, 60000);
    dashboardIntervals.push(window.__tapelockVersionPoller); // CHANGED
  }

  const glossaryMap = (state && state.glossary) || {};
  const gpEl = document.querySelector("#glossary-popover");
  const gpTitle = document.querySelector("#gp-title");
  const gpWhat = document.querySelector("#gp-what");
  const gpPurpose = document.querySelector("#gp-purpose");
  const gpStandard = document.querySelector("#gp-standard");
  const gpClose = document.querySelector("#gp-close");
  const gmBack = document.querySelector("#glossary-modal-backdrop");
  const gmClose = document.querySelector("#gm-close");
  let gpAnchor = null;
  let gpPinned = false;
  let gpHideTimer = null;
  let gmTrigger = null;

  function positionGlossaryPopover(trig) {
    if (!gpEl || !trig) return;
    const pad = 12;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    gpEl.style.maxHeight = Math.max(80, vh - pad * 2) + "px";
    const rect = trig.getBoundingClientRect();
    const popRect = gpEl.getBoundingClientRect();
    const maxLeft = Math.max(pad, vw - popRect.width - pad);
    const left = Math.max(pad, Math.min(maxLeft, rect.left + rect.width / 2 - popRect.width / 2));
    const roomBelow = vh - rect.bottom - pad;
    const placeAbove = roomBelow < popRect.height + 8 && rect.top - pad >= popRect.height + 8;
    const desiredTop = placeAbove ? rect.top - popRect.height - 8 : rect.bottom + 8;
    const maxTop = Math.max(pad, vh - popRect.height - pad);
    const top = Math.max(pad, Math.min(maxTop, desiredTop));
    gpEl.style.left = left.toFixed(1) + "px";
    gpEl.style.top = top.toFixed(1) + "px";
  }

  function openGlossaryPopover(trig, pin) {
    if (!gpEl || !trig) return;
    const key = trig.dataset.glossaryKey || "";
    const entry = glossaryMap[key];
    if (!entry) return;
    if (gpHideTimer) { clearTimeout(gpHideTimer); gpHideTimer = null; }
    gpTitle.textContent = key;
    gpWhat.textContent = entry.what || "";
    gpPurpose.textContent = entry.purpose || "";
    gpStandard.textContent = entry.standard || "";
    gpAnchor = trig;
    gpPinned = Boolean(pin);
    gpEl.hidden = false;
    positionGlossaryPopover(trig);
  }

  function closeGlossaryPopover() {
    if (gpHideTimer) { clearTimeout(gpHideTimer); gpHideTimer = null; }
    if (gpEl) gpEl.hidden = true;
    gpAnchor = null;
    gpPinned = false;
  }

  function scheduleGlossaryHide() {
    if (gpPinned) return;
    if (gpHideTimer) clearTimeout(gpHideTimer);
    gpHideTimer = setTimeout(() => {
      if (!gpPinned) closeGlossaryPopover();
    }, 160);
  }

  function openGlossaryModal(trig) {
    if (!gmBack) return;
    closeGlossaryPopover();
    gmTrigger = trig || document.activeElement;
    gmBack.hidden = false;
    const box = gmBack.querySelector(".gm-body");
    if (box) { box.scrollTop = 0; box.focus?.({ preventScroll: true }); }
    else gmClose?.focus();
  }

  function closeGlossaryModal() {
    if (!gmBack) return;
    gmBack.hidden = true;
    gmTrigger?.focus?.({ preventScroll: true });
    gmTrigger = null;
  }

  document.addEventListener("click", e => {
    const modalBtn = e.target.closest("[data-glossary-modal-open]");
    if (modalBtn) { openGlossaryModal(modalBtn); return; }
    const trig = e.target.closest(".glossary-trig");
    if (trig) {
      e.preventDefault();
      if (gpEl && !gpEl.hidden && gpAnchor === trig && gpPinned) { closeGlossaryPopover(); }
      else { openGlossaryPopover(trig, true); }
      return;
    }
    if (gpEl && !gpEl.hidden && !gpEl.contains(e.target)) closeGlossaryPopover();
  });

  document.addEventListener("pointerover", e => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    const trig = e.target.closest(".glossary-trig");
    if (trig && !gpPinned) openGlossaryPopover(trig, false);
  });

  document.addEventListener("pointerout", e => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    const trig = e.target.closest(".glossary-trig");
    if (trig && !gpPinned && (!e.relatedTarget || !gpEl?.contains(e.relatedTarget))) scheduleGlossaryHide();
  });

  if (gpEl) {
    gpEl.addEventListener("pointerenter", () => { if (gpHideTimer) { clearTimeout(gpHideTimer); gpHideTimer = null; } });
    gpEl.addEventListener("pointerleave", () => { scheduleGlossaryHide(); });
  }
  if (gpClose) gpClose.addEventListener("click", closeGlossaryPopover);
  if (gmClose) gmClose.addEventListener("click", closeGlossaryModal);
  if (gmBack) gmBack.addEventListener("click", e => { if (e.target === gmBack) closeGlossaryModal(); });
  document.addEventListener("keydown", e => {
    if (e.key !== "Escape") return;
    if (gpEl && !gpEl.hidden) closeGlossaryPopover();
    if (gmBack && !gmBack.hidden) closeGlossaryModal();
  });
  window.addEventListener("resize", () => { if (gpEl && !gpEl.hidden && gpAnchor) positionGlossaryPopover(gpAnchor); });
})();
"""


def _render_stock_modal_head() -> str:
    return """
        <div class="sm-head">
          <div class="sm-id">
            <div class="sm-title-row">
              <h2 id="sm-title">—</h2>
              <span class="sm-code mono" id="sm-code">—</span>
              <span class="sm-board" id="sm-board">沪深主板</span>
            </div>
            <div class="sm-price-row num">
              <strong class="sm-price" id="sm-price">—</strong>
              <span class="sm-pct" id="sm-pct">—</span>
              <span class="muted sm-date mono" id="sm-date">—</span>
            </div>
          </div>
          <div class="sm-head-right">
            <span class="sm-ktag num" id="sm-kline-status" aria-live="polite">显示 30 / 90 日 · 滚轮缩放 / 拖动平移</span>
            <button type="button" id="sm-kline-reset" class="sm-reset-btn is-default" aria-label="重置 K 线视图">重置视图</button>
            <button type="button" id="sm-close" class="sm-close" aria-label="关闭股票详情">
              <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
            </button>
          </div>
        </div>
        <div class="sm-quotes num">
          <div class="sm-q"><span class="muted">今开</span><strong id="sm-open">—</strong></div>
          <div class="sm-q"><span class="muted">最高</span><strong id="sm-high">—</strong></div>
          <div class="sm-q"><span class="muted">最低</span><strong id="sm-low">—</strong></div>
          <div class="sm-q"><span class="muted">昨收</span><strong id="sm-prev">—</strong></div>
          <div class="sm-q"><span class="muted">成交额</span><strong id="sm-amt">—</strong></div>
          <div class="sm-q"><span class="muted">换手率</span><strong id="sm-turn">—</strong></div>
        </div>"""


def _render_glossary_popover() -> str:
    return (
        '<div id="glossary-popover" class="glossary-popover" role="dialog" aria-label="指标说明" hidden>'
        '<div class="gp-head"><strong id="gp-title" class="gp-title"></strong>'
        '<button type="button" id="gp-close" class="gp-close" aria-label="关闭指标说明">×</button></div>'
        '<dl class="gp-dl">'
        '<div class="gp-row"><dt>是什么</dt><dd id="gp-what"></dd></div>'
        '<div class="gp-row"><dt>用来判断什么</dt><dd id="gp-purpose"></dd></div>'
        '<div class="gp-row"><dt>好坏标准</dt><dd id="gp-standard"></dd></div>'
        '</dl></div>'
    )


def _render_glossary_modal() -> str:
    sections_html: List[str] = []
    total_cards = 0
    rendered_sections = 0
    for sec_id, sec_title, keys in GLOSSARY_SECTIONS:
        cards: List[str] = []
        for k in keys:
            item = GLOSSARY.get(k)
            if not item:
                continue
            cards.append(
                f'<article class="gm-card" data-glossary-card="{_esc(k)}">'
                f'<strong class="gm-card-title">{_esc(k)}</strong>'
                f'<dl class="gm-dl">'
                f'<div><dt>是什么</dt><dd>{_esc(item["what"])}</dd></div>'
                f'<div><dt>用来判断什么</dt><dd>{_esc(item["purpose"])}</dd></div>'
                f'<div><dt>好坏标准</dt><dd>{_esc(item["standard"])}</dd></div>'
                f'</dl></article>'
            )
        if not cards:
            continue
        total_cards += len(cards)
        rendered_sections += 1
        sections_html.append(
            f'<section class="gm-section" data-glossary-section="{_esc(sec_id)}">'
            f'<h3 class="gm-sec-title">{_esc(sec_title)}</h3>'
            f'<div class="gm-grid">{"".join(cards)}</div>'
            f'</section>'
        )
    return (
        '<div id="glossary-modal-backdrop" class="glossary-modal-backdrop" hidden>'
        '<div id="glossary-modal" class="glossary-modal" role="dialog" aria-modal="true" aria-labelledby="gm-title">'
        '<div class="rm-head"><div><span class="soft-tag">TapeLock 指标手册</span>'
        '<h2 id="gm-title">指标说明 · 沙盒门禁 / 盲测锁箱 / 交易物理</h2></div>'
        '<button type="button" id="gm-close" class="sm-close" aria-label="关闭指标说明">'
        '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">'
        '<path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>'
        '</button></div>'
        f'<div class="gm-body" id="gm-body" tabindex="0" aria-label="指标说明全文，共 {total_cards} 项">{"".join(sections_html)}</div>'
        f'<div class="gm-foot"><span class="gm-count">共 {total_cards} 项指标 · {rendered_sections} 个章节</span>'
        '<span class="gm-foot-hint">滚动查看全部说明</span></div>'
        '</div></div>'
    )


def _render_review_modal() -> str:
    return """
    <div id="review-modal-backdrop" class="review-modal-backdrop" hidden>
      <div id="review-modal" class="review-modal" role="dialog" aria-modal="true" aria-labelledby="rm-title">
        <div class="rm-head">
          <div>
            <span class="soft-tag" id="rm-badge">每日审计复盘</span>
            <span class="muted mono" id="rm-meta"></span>
            <h2 id="rm-title">—</h2>
          </div>
          <button type="button" id="rm-close" class="sm-close" aria-label="关闭复盘阅读器">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
          </button>
        </div>
        <div class="md-body" id="rm-body"></div>
      </div>
    </div>"""


def _render_stock_modal() -> str:
    return f"""
    <div id="stock-modal-backdrop" class="stock-modal-backdrop" hidden>
      <div id="stock-modal" class="stock-modal" role="dialog" aria-modal="true" aria-labelledby="sm-title">{_render_stock_modal_head()}
        <div class="sm-chart-card">
          <div class="sm-chart-bar">
            <div class="sm-ma-legend num">
              <button type="button" class="sm-ma-toggle active" data-kline-ma="5" aria-pressed="true"><i class="sm-ma-dot ma5"></i>MA5 <strong id="sm-ma5">—</strong></button>
              <button type="button" class="sm-ma-toggle active" data-kline-ma="10" aria-pressed="true"><i class="sm-ma-dot ma10"></i>MA10 <strong id="sm-ma10">—</strong></button>
              <button type="button" class="sm-ma-toggle active" data-kline-ma="20" aria-pressed="true"><i class="sm-ma-dot ma20"></i>MA20 <strong id="sm-ma20">—</strong></button>
            </div>
            <span class="muted sm-ohlc-bar num" id="sm-ohlc-bar">悬停 K 线查看单日开高低收与成交量</span>
          </div>
          <div class="sm-kline-wrap" id="sm-kline-wrap">
            <svg id="sm-kline-svg" class="sm-kline-svg" viewBox="0 0 820 276" role="img" aria-label="个股日K线与成交量图"></svg>
            <div class="chart-tooltip sm-tooltip" id="sm-tooltip" hidden></div>
          </div>
        </div>
        <div class="sm-lower-grid">
          <section class="sm-subcard">
            <div class="sm-subhead"><strong>TapeLock 策略持仓</strong><span class="muted num" id="sm-hold-cnt">0 账户</span></div>
            <div class="sm-list" id="sm-holdings"></div>
          </section>
          <section class="sm-subcard">
            <div class="sm-subhead"><strong>CNINFO 公告与风控摘要</strong><span class="muted num" id="sm-note-cnt">0 条</span></div>
            <div class="sm-list" id="sm-notes"></div>
          </section>
        </div>
      </div>
    </div>"""


def _render_side_rails(state: DashboardState) -> str:
    p = _pulse_summary_fields(state)
    active_idx, phase_detail = _active_session_info(state)
    s_key = _session_state_key(active_idx, phase_detail)
    nav_specs = (
        ("tab-action", "执行总览", True, '<rect x="2.5" y="2.5" width="5.2" height="5.2" rx="1.4" stroke="currentColor" stroke-width="1.45"/><rect x="10.3" y="2.5" width="5.2" height="5.2" rx="1.4" stroke="currentColor" stroke-width="1.45"/><rect x="2.5" y="10.3" width="5.2" height="5.2" rx="1.4" stroke="currentColor" stroke-width="1.45"/><path d="M10.3 12.9h5.2M12.9 10.3v5.2" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>'),
        ("tab-holdings", "各策略持仓", False, '<rect x="2.5" y="4.2" width="13" height="10.5" rx="2.2" stroke="currentColor" stroke-width="1.45"/><path d="M2.5 8.2h13M6.2 2.4v1.8M11.8 2.4v1.8" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>'),
        ("tab-shadow", "影子盘核验", False, '<path d="M3.5 14.5v-4M7.2 14.5v-8M10.8 14.5v-5.5M14.5 14.5v-10.5" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>'),
        ("tab-ledger", "进化台账", False, '<circle cx="4.5" cy="4.5" r="1.8" stroke="currentColor" stroke-width="1.4"/><circle cx="13.5" cy="4.5" r="1.8" stroke="currentColor" stroke-width="1.4"/><circle cx="9" cy="13.5" r="1.8" stroke="currentColor" stroke-width="1.4"/><path d="M5.6 6l2.5 5.8M12.4 6l-2.5 5.8" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>'),
        ("tab-lake", "历史行情库", False, '<ellipse cx="9" cy="4.8" rx="5.5" ry="2.1" stroke="currentColor" stroke-width="1.45"/><path d="M3.5 4.8v4.2c0 1.16 2.46 2.1 5.5 2.1s5.5-.94 5.5-2.1V4.8M3.5 9v4.2c0 1.16 2.46 2.1 5.5 2.1s5.5-.94 5.5-2.1V9" stroke="currentColor" stroke-width="1.45"/>'),
    )
    left_btns = "".join(
        f'<button type="button" class="rail-btn" data-rail-tab="{tid}" aria-selected="{"true" if sel else "false"}" aria-label="{lbl}">'
        f'<span class="rail-ico" aria-hidden="true"><svg width="17" height="17" viewBox="0 0 18 18" fill="none">{ico}</svg></span>'
        f'<span class="rail-tip" aria-hidden="true">{lbl}</span></button>'
        for tid, lbl, sel, ico in nav_specs
    )
    ring_svg = _render_breadth_ring_svg(p["adv_pct"])
    bd_pct = int(round(_clamp_pct(p["adv_pct"])))
    phase_parts = phase_detail.split(" ", 1)
    phase_tip = f"{phase_parts[0]} · {phase_parts[1]}" if len(phase_parts) > 1 and phase_parts[1] else phase_parts[0]
    bd_aria = f'市场脉搏 · {p["lead_short"]} {_fmt_pct(p["lead_pct"])}'
    return f"""
    <aside id="rail-left" class="side-rail side-rail-left" aria-label="侧边导航栏">
      <span class="rail-active-pill" aria-hidden="true"></span>{left_btns}
    </aside>
    <aside id="rail-right" class="side-rail side-rail-right" aria-label="快捷工具栏">
      <button type="button" id="rail-live-btn" class="rail-btn rail-live-orb" data-session-state="{s_key}" aria-label="交易状态：{_esc(phase_detail)}"><span class="rail-ico" aria-hidden="true"><i class="live-dot"></i></span><span class="rail-tip" aria-hidden="true">{_esc(phase_tip)}</span></button>
      <button type="button" id="rail-search-btn" class="rail-btn" aria-label="搜索个股"><span class="rail-ico" aria-hidden="true"><svg width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="7.2" cy="7.2" r="4.6" stroke="currentColor" stroke-width="1.55"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.55" stroke-linecap="round"/></svg></span><span class="rail-tip" aria-hidden="true">搜索个股 (Ctrl+K)</span></button>
      <button type="button" id="rail-breadth-btn" class="rail-btn rail-breadth-orb" aria-label="{_esc(bd_aria)}"><span class="rail-ico" aria-hidden="true">{ring_svg}</span><span class="rail-tip num" aria-hidden="true">市场脉冲 · 涨 {bd_pct}%</span></button>
      <button type="button" id="rail-theme-btn" class="rail-btn" aria-label="切换浅色外观"><span class="rail-ico" aria-hidden="true"><svg class="theme-icon icon-sun" width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="3" stroke="currentColor" stroke-width="1.45"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"/></svg><svg class="theme-icon icon-moon" width="16" height="16" viewBox="0 0 16 16" fill="none"><path d="M13.2 10.2A5.6 5.6 0 0 1 5.8 2.8a5.8 5.8 0 1 0 7.4 7.4Z" stroke="currentColor" stroke-width="1.45" stroke-linejoin="round"/></svg></span><span class="rail-tip" aria-hidden="true">切换浅色</span></button>
      <button type="button" id="rail-top-btn" class="rail-btn rail-top-orb" aria-label="返回顶部"><svg class="rail-top-ring" width="34" height="34" viewBox="0 0 34 34" shape-rendering="geometricPrecision" aria-hidden="true"><g transform="rotate(-90 17 17)"><circle class="rail-top-track" cx="17" cy="17" r="13.5"/><circle class="rail-top-arc" cx="17" cy="17" r="13.5" stroke-dasharray="84.82 84.82" stroke-dashoffset="84.82"/></g></svg><span class="rail-ico" aria-hidden="true"><svg width="14" height="14" viewBox="0 0 16 16" fill="none"><path d="M8 13V3.5M4 7.2L8 3.2l4 4" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg></span><span class="rail-tip" aria-hidden="true">返回顶部</span></button>
    </aside>"""


def _render_spotlight_modal() -> str:
    return """
    <div id="spotlight-backdrop" class="spot-backdrop" hidden>
      <div id="spotlight-modal" class="spot-modal" role="dialog" aria-modal="true" aria-label="全局快捷命令搜索">
        <div class="spot-bar">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7.2" cy="7.2" r="4.6" stroke="currentColor" stroke-width="1.55"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.55" stroke-linecap="round"/></svg>
          <input id="spot-input" class="spot-input" type="search" autocomplete="off" spellcheck="false" placeholder="搜索股票代码、策略账本或页面视图…" aria-label="全局搜索输入框" />
          <kbd id="spot-esc" class="spot-esc mono">Esc</kbd>
        </div>
        <div id="spot-list" class="spot-list" role="listbox" aria-label="全局搜索结果"></div>
        <div class="cmd-foot muted"><span>↑↓ 选择 · Enter 打开</span><span class="mono">TapLock 快捷指令</span></div>
      </div>
    </div>"""


def _render_command_palette() -> str:
    return '<div id="glass-toast" class="glass-toast" role="status" aria-live="polite" hidden></div>'


def _compact_nav_point(pt: Mapping[str, Any]) -> list[Any]:
    raw_ret = pt.get("cum_return")
    if raw_ret is None and pt.get("nav") is not None:
        raw_ret = float(pt["nav"]) - 1.0
    cum_ret = round(_book_display_return(pt), 4) if pt.get("return_pct") is not None else (round(float(raw_ret), 6) if raw_ret is not None else None)  # CHANGED
    net_pnl = round(float(pt["net_pnl"]), 2) if pt.get("net_pnl") is not None else None
    eq = round(float(pt["total_equity"]), 2) if pt.get("total_equity") is not None else None
    return [pt.get("trade_date"), cum_ret, net_pnl, eq]


def _compact_client_positions(positions_raw: Sequence[Any]) -> List[Dict[str, Any]]:
    pos_keys = (
        "track", "arm_id", "symbol", "code_6", "name", "qty", "sellable_qty",
        "avg_cost", "live_price", "price_date", "market_value", "weight_pct",
        "unrealized_pnl", "unrealized_pct", "holding_days", "risk_status",
    )
    out: List[Dict[str, Any]] = []
    for p in positions_raw:
        if not isinstance(p, Mapping):
            continue
        item = {k: p[k] for k in pos_keys if k in p}
        if isinstance(item.get("unrealized_pct"), float):
            item["unrealized_pct"] = round(item["unrealized_pct"], 6)
        item["prov"] = _position_provenance(p)
        if p.get("sell_only"):
            item["so"] = 1
        out.append(item)
    return out


def _pack_table(rows: Sequence[tuple[Any, ...]]) -> tuple[int, list[tuple[list[Any], list[int]]]]:  # CHANGED
    """Store each distinct column value once, preserving row order and cell values."""
    columns = []
    for column in zip(*rows):
        indexes = {value: i for i, value in enumerate(dict.fromkeys(column))}
        columns.append((list(indexes), [indexes[value] for value in column]))
    return len(rows), columns


def _compact_news_item(it: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "published_at": str(_pick(it, "published_at", "time", "date", default="19:00")),
        "title": str(it.get("title") or "政策要点"),
        "summary": str(_pick(it, "summary", "body", "detail", default="—")),
        "sectors": [str(s) for s in _as_seq(_pick(it, "sectors", "tags", "catalysts")) if s][:4],
        "sentiment": str(_pick(it, "sentiment", "tone", "bias", default="政策观察")),
    }


def _compact_macro_item(it: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "published_at": str(_pick(it, "published_at", "date", default="")),
        "title": str(it.get("title") or ""),
        "summary": str(_pick(it, "summary", "body", default="—")),
        "source": _translate_source(it.get("source")),
    }


def _compact_pulse_item(dt: str, mp: Mapping[str, Any]) -> Dict[str, Any]:
    indices = _as_seq(mp.get("indices")) or _DEFAULT_INDICES
    return {
        "trade_date": dt,
        "indices": [
            {"name": str(ix.get("name") or ""), "last": ix.get("last"), "pct": ix.get("pct")}
            for ix in indices[:4]
            if isinstance(ix, Mapping)
        ],
        "total": mp.get("total"),
        "advancers": mp.get("advancers"),
        "decliners": mp.get("decliners"),
        "flat": mp.get("flat"),
        "limit_up": mp.get("limit_up"),
        "limit_down": mp.get("limit_down"),
        "broken_board_rate": _pick(mp, "broken_board_rate", "broken_limit_up_rate"),
        "updated_at": str(_pick(mp, "updated_at", default=dt)),
        "is_trading_day": mp.get("is_trading_day"),
    }


def _compact_reviews_for_client(reviews_raw: Sequence[Any], labels: Mapping[str, str]) -> List[Dict[str, Any]]:  # CHANGED
    out: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()  # CHANGED
    for r in reviews_raw:
        if not isinstance(r, Mapping):
            continue
        dt = str(_pick(r, "date", "published_at", default=""))
        trade_dt = _extract_iso_date(_pick(r, "trade_date", "date", "published_at"), dt)
        title = str(r.get("title") or "")
        report_type = str(r.get("report_type") or "daily")
        body = str(r.get("content_md") or r.get("summary") or "")
        key = (dt, report_type, title, body)
        if key in seen:
            continue
        seen.add(key)
        body = _display_bot_text(body, labels)  # CHANGED
        out.append({
            "date": dt,
            "trade_date": trade_dt,
            "report_type": report_type,
            "title": _display_bot_text(title, labels),  # CHANGED
            "source": _translate_source(r.get("source")),
            "summary": _display_bot_text(r.get("summary"), labels),  # CHANGED
            "body": body,  # CHANGED
            "body_html": _render_markdown(body or "暂无正文内容。"),  # CHANGED
        })
    return _cap_reviews_for_static(out)


def _cap_reviews_for_static(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Bound review payload weight: cap each body, then trim oldest once over the total budget."""
    for it in items:
        body = str(it.get("body") or "")
        if len(body) > STATIC_MAX_REVIEW_CHARS:
            it["body"] = body[:STATIC_MAX_REVIEW_CHARS] + "\n\n…（已截断，全文见归档）"
            it["body_html"] = _render_markdown(it["body"])
    total = sum(len(str(it.get("body") or "")) + len(str(it.get("body_html") or "")) for it in items)
    if total <= STATIC_MAX_REVIEW_TOTAL_CHARS:
        return items
    order = sorted(
        range(len(items)),
        key=lambda i: (str(items[i].get("trade_date") or items[i].get("date") or ""), i),
        reverse=True,
    )
    keep: set = set()
    used = 0
    for i in order:
        size = len(str(items[i].get("body") or "")) + len(str(items[i].get("body_html") or ""))
        if len(keep) >= STATIC_MAX_REVIEWS or (keep and used + size > STATIC_MAX_REVIEW_TOTAL_CHARS):
            break
        keep.add(i)
        used += size
    latest_weekend = next(
        (i for i in order if str(items[i].get("report_type") or "").lower() == "weekend"), None
    )
    if latest_weekend is not None:
        keep.add(latest_weekend)
    return [it for i, it in enumerate(items) if i in keep]


def _pack_nav_for_client(nav_raw: Mapping[str, Any]) -> tuple[List[str], Dict[str, Any]]:
    dates_set: set[str] = set()
    for pts in nav_raw.values():
        for pt in _as_seq(pts):
            if isinstance(pt, Mapping) and pt.get("trade_date"):
                dates_set.add(str(pt["trade_date"]))
    nav_dates = sorted(dates_set)
    date_to_idx = {d: i for i, d in enumerate(nav_dates)}
    compact: Dict[str, Any] = {}
    for k, pts in nav_raw.items():
        rows: List[List[Any]] = []
        for p in _as_seq(pts):
            if isinstance(p, Mapping):
                pt = _compact_nav_point(p)
                rows.append([date_to_idx.get(pt[0], pt[0]), pt[1], pt[2], pt[3]])
        compact[k] = rows
    return nav_dates, compact


def _compact_cninfo_item(ev: Mapping[str, Any]) -> Dict[str, Any]:
    fields = ("code", "code_6", "stock_name", "ann_date", "event_label", "title", "adjunct_url")
    out: Dict[str, Any] = {k: str(ev.get(k, "") or "") for k in fields}
    out["event_type"] = str(ev.get("event_type") or "GENERAL")
    out["direction"] = float(ev.get("direction") or 0.0)
    out["direction_label"] = str(ev.get("direction_label") or "中性")
    out["source"] = str(ev.get("source") or "CNINFO")
    return out


def _compact_research_state(state: DashboardState, res: Mapping[str, Any], labels: Mapping[str, str]) -> Dict[str, Any]:  # CHANGED
    news_dates, news_by_date = _build_news_by_date(state)
    macro_dates, macro_by_date = _build_macro_by_date(state)
    pulse_dates, pulse_by_date = _build_pulse_by_date(state)
    event_dates, events_by_date = _build_events_by_date(state)
    compact_cninfo = [_compact_cninfo_item(ev) for d in event_dates for ev in events_by_date[d]][:240]
    compact_reviews = _compact_reviews_for_client(_as_seq(_pick(res, "reviews", "audit_reviews")), labels)  # CHANGED
    review_dates = sorted({r["trade_date"] for r in compact_reviews if r.get("trade_date")}, reverse=True)
    return {
        "held_stock_announcements": list(_as_seq(res.get("held_stock_announcements"))),
        "cninfo_announcements": compact_cninfo,
        "cninfo_dates": event_dates,
        "reviews": compact_reviews,
        "review_dates": review_dates,
        "news_dates": news_dates,
        "news_by_date": {d: [_compact_news_item(it) for it in news_by_date[d]] for d in news_dates},
        "macro_dates": macro_dates[:STATIC_MAX_MACRO_DATES],
        "macro_by_date": {
            d: [_compact_macro_item(it) for it in macro_by_date[d][:STATIC_MAX_MACRO_ITEMS]]
            for d in macro_dates[:STATIC_MAX_MACRO_DATES]
        },
        "pulse_dates": pulse_dates,
        "pulse_by_date": {d: _compact_pulse_item(d, pulse_by_date[d]) for d in pulse_dates},
        "playbooks": _compact_playbooks_payload(state, labels),  # CHANGED
    }


def _cap_market_pulse_for_static(mp: Mapping[str, Any]) -> Dict[str, Any]:
    """Cap ``market_pulse.ohlcv`` (symbols x bars) in the standalone client payload."""
    out = dict(_as_map(mp))
    ohlcv = out.get("ohlcv")
    if isinstance(ohlcv, Mapping):
        capped: Dict[str, Any] = {}
        for key in list(ohlcv.keys())[:STATIC_MAX_OHLCV_SYMBOLS]:
            bars = ohlcv[key]
            capped[key] = list(bars)[-STATIC_MAX_OHLCV_BARS:] if isinstance(bars, (list, tuple)) else bars
        out["ohlcv"] = capped
    return out


def _compact_shadow_summary(sh: Mapping[str, Any], nav_dates: List[str], nav_compact: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tracks": sh.get("tracks") or {},
        "nav_dates": nav_dates,
        "nav_series": nav_compact,
        "positions": _compact_client_positions(_as_seq(sh.get("positions"))),
        "track_gates": sh.get("track_gates") or {},
        "arm_progress": sh.get("arm_progress") or {},
        "guardrails": sh.get("guardrails") or {},
    }


def _compact_client_tables(
    sh: Mapping[str, Any], labels: Mapping[str, str], lookup: Mapping[str, str], trials: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    max_abs_j = max([abs(float(t.get("j_pi", 0.0))) for t in trials] + [1e-4])
    return {
        "blotter": _pack_table([
            _pack_order_row(o, labels, lookup) for o in _as_seq(sh.get("recent_orders"))[:STATIC_MAX_BLOTTER_ROWS]
        ]),
        "closed": _pack_table([
            _pack_closed_row(c, labels) for c in _as_seq(sh.get("closed_trades"))[:STATIC_MAX_CLOSED_ROWS]
        ]),
        "trial": _pack_table([_pack_trial_row(t, max_abs_j) for t in trials]),
    }


def _compact_client_state(state: DashboardState) -> Dict[str, Any]:
    """Keep only fields consumed by client-side JS to trim standalone HTML weight."""
    prev, res, sh = _as_map(state.preview_0845), _as_map(state.research), _as_map(state.shadow_summary)
    tl = _as_map(state.trial_ledger)
    trials = _as_seq(tl.get("trials"))
    nav_dates, nav_compact = _pack_nav_for_client(_as_map(sh.get("nav_series")))
    labels = _dashboard_bot_labels(state)  # CHANGED
    lookup = _build_stock_name_lookup(state)
    return {
        "trade_date": state.trade_date,
        "bot_labels": labels,  # CHANGED
        "trading_calendar": _as_map(state.lake_stats).get("trading_calendar") or {},
        "market_pulse": _cap_market_pulse_for_static(state.market_pulse),
        "preview_0845": {
            "sell_only_holdings": list(_as_seq(prev.get("sell_only_holdings"))),
            "overnight_events": list(_as_seq(prev.get("overnight_events"))),
        },
        "research": _compact_research_state(state, res, labels),  # CHANGED
        "shadow_summary": _compact_shadow_summary(sh, nav_dates, nav_compact),
        "trial_ledger": {
            "n_trials": int(tl.get("n_trials") or 0),
            "cohorts_sealed": int(tl.get("cohorts_sealed") or 0),
            "cohorts_consumed": int(tl.get("cohorts_consumed") or 0),
            "cohort_receipts_passed": int(tl.get("cohort_receipts_passed") or 0),
            "weekly_budget": tl.get("weekly_budget") or {},
        },
        "skyline": _build_skyline_records(sh),
        "strategy_funnel": state.strategy_funnel,
        "glossary": GLOSSARY,
        "glossary_sections": [{"id": sid, "title": title, "keys": list(keys)} for sid, title, keys in GLOSSARY_SECTIONS],
        "tables": _compact_client_tables(sh, labels, lookup, trials),
    }


def _compact_css(css: str) -> str:
    no_cmt = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return "".join(ln.strip() for ln in no_cmt.splitlines() if ln.strip())


def _scan_js_quoted(src: str, start: int) -> int:
    quote, j, n = src[start], start + 1, len(src)
    while j < n:
        if src[j] == "\\":
            j += 2
            continue
        if src[j] == quote:
            return j + 1
        j += 1
    return j


def _scan_js_regex(src: str, start: int) -> int:
    j, n, in_cls = start + 1, len(src), False
    while j < n:
        ch = src[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "[":
            in_cls = True
        elif ch == "]":
            in_cls = False
        elif ch == "/" and not in_cls:
            j += 1
            while j < n and src[j].isalpha():
                j += 1
            return j
        j += 1
    return j


def _is_js_regex_start(src: str, idx: int, prev_tok: str) -> bool:
    if idx + 1 >= len(src) or src[idx + 1] in ("/", "*"):
        return False
    return prev_tok == "" or prev_tok[-1] in "(=,[!&|?:;{}\n" or prev_tok in {"return", "typeof", "case", "throw", "in", "of"}


def _js_needs_space(out: List[str], prev_tok: str, src: str, j: int) -> bool:
    if src[j:j + 3] in ("===", "!==") or prev_tok in ("===", "!=="):
        return True
    nxt = src[j] if j < len(src) else ""
    prev_ch = out[-1][-1] if out else ""
    if (prev_ch.isalnum() or prev_ch in "_$") and (nxt.isalnum() or nxt in "_$"):
        return True
    return prev_ch == nxt and nxt in "+-"


def _next_js_token(src: str, i: int, prev_tok: str) -> tuple[str, int]:
    ch, n = src[i], len(src)
    if ch in ('"', "'", "`"):
        j = _scan_js_quoted(src, i)
        return src[i:j], j
    if ch == "/" and _is_js_regex_start(src, i, prev_tok):
        j = _scan_js_regex(src, i)
        return src[i:j], j
    if ch.isalnum() or ch in "_$":
        j = i + 1
        while j < n and (src[j].isalnum() or src[j] in "_$"):
            j += 1
        return src[i:j], j
    if src[i:i + 3] in ("===", "!=="):
        return src[i:i + 3], i + 3
    return ch, i + 1


def _emit_js_step(src: str, i: int, out: List[str], prev_tok: str) -> tuple[int, str]:
    ch, n = src[i], len(src)
    if ch in " \t":
        j = i + 1
        while j < n and src[j] in " \t":
            j += 1
        if _js_needs_space(out, prev_tok, src, j):
            out.append(" ")
        return j, prev_tok
    if ch == "\n":
        if prev_tok not in (";", "{", ","):
            out.append("\n")
            return i + 1, "\n"
        return i + 1, prev_tok
    tok, nxt = _next_js_token(src, i, prev_tok)
    if tok in ("===", "!==") and out and out[-1] != " ":
        out.append(" ")
    out.append(tok)
    return nxt, tok


def _compact_js(js: str) -> str:
    """Trim safe JS indentation/comments while preserving strings, regexes, and ASI boundaries."""
    src = "\n".join(
        ln.strip() for ln in js.splitlines()
        if ln.strip() and not ln.lstrip().startswith("//")
    )
    out: List[str] = []
    i, n, prev_tok = 0, len(src), ""
    while i < n:
        i, prev_tok = _emit_js_step(src, i, out, prev_tok)
    return "".join(out)


def build_dashboard_html(state: DashboardState, *, revision: Optional[str] = None) -> str:  # CHANGED
    """Render a self-contained, zero-CDN, XSS-safe HTML5 dashboard (v6.18 Spatial Glass)."""
    event_dates, events_by_date = _build_events_by_date(state)  # CHANGED
    client_state = _compact_client_state(state)  # CHANGED
    research = client_state["research"]
    client_state["styles"] = _compact_css(_DASHBOARD_CSS)
    safe_json = _safe_json_for_script(client_state)
    encoded = base64.b64encode(gzip.compress(safe_json.encode("utf-8"), compresslevel=9, mtime=0)).decode("ascii")
    compact_js = _compact_js(_DASHBOARD_JS)
    body_html = (
        f'<div class="ambient-field" aria-hidden="true"></div>\n'
        f'{_render_ticker_strip(state)}\n'
        f'{_render_nav_bar(state)}\n'
        f'<main class="page-main">\n'
        f'{_render_exec_daily_card(state)}\n'
        f'{_render_action_view(state, research["reviews"], event_dates, events_by_date)}\n'  # CHANGED
        f'{_render_holdings_view(state, events_by_date)}\n'  # CHANGED
        f'{_render_shadow_view(state)}\n'
        f'{_render_ledger_view(state, research)}\n'
        f'{_render_lake_view(state)}\n'
        f'</main>\n'
        f'{_render_side_rails(state)}\n'
        f'{_render_pulse_popover(state)}\n'
        f'{_render_shared_date_popover()}\n'
        f'{_render_spotlight_modal()}\n'
        f'{_render_stock_modal()}\n'
        f'{_render_review_modal()}\n'
        f'{_render_glossary_modal()}\n'
        f'{_render_glossary_popover()}\n'
        f'{_render_command_palette()}'
    )
    body_html = re.sub(r">\s*\n\s*<", "><", body_html).strip()
    doc = (
        f'<!DOCTYPE html>\n<html lang="zh-CN" data-theme="dark">\n<head>\n'
        f'<meta charset="utf-8" />\n<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />\n'
        f'<meta name="tapelock-generated-at" content="{_esc(state.generated_at)}" />\n'
        '<title>TapeLock</title>\n'  # CHANGED
        '<link rel="icon" href="data:,">\n'  # CHANGED
        '<style id="tapelock-styles">body{visibility:hidden}</style>\n'
        '<noscript><style>body{visibility:visible}</style></noscript>\n</head>\n<body>\n'
        f'{body_html}\n'
        f'<script id="tapelock-state-json" type="application/json" data-encoding="gzip-base64">{encoded}</script>\n'
        f'<script>{compact_js}</script>\n</body>\n</html>\n'
    )
    doc = doc.replace("\x00", "")
    revision = revision or sha256(doc.encode("utf-8")).hexdigest()
    return doc.replace("<head>\n", f'<head>\n<meta name="tapelock-revision" content="{_esc(revision)}" />\n', 1)


def _load_optional_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DashboardConfig:
    """Read-only data source paths for the dashboard HTTP handler."""

    def __init__(
        self,
        *,
        shadow_db: Optional[Path] = None,
        ledger_db: Optional[Path] = None,
        lake_dir: Optional[Path] = None,
        intel_db: Optional[Path] = None,
        preview_json: Optional[Path] = None,
        card_json: Optional[Path] = None,
        trade_date: Optional[str] = None,
    ) -> None:
        self.shadow_db = shadow_db
        self.ledger_db = ledger_db
        self.lake_dir = lake_dir
        self.intel_db = intel_db
        self.preview_json = preview_json
        self.card_json = card_json
        self.trade_date = trade_date

    def snapshot(self) -> DashboardState:
        return load_dashboard_state(
            shadow_db=self.shadow_db,
            ledger_db=self.ledger_db,
            lake_dir=self.lake_dir,
            intel_db=self.intel_db,
            preview_0845=_load_optional_json(self.preview_json),
            action_card_1440=_load_optional_json(self.card_json),
            trade_date=self.trade_date,
        )


def make_dashboard_handler(config: DashboardConfig):
    """Create a read-only HTTP request handler bound to DashboardConfig."""

    class _Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                state = config.snapshot()  # CHANGED
                html_doc = build_dashboard_html(state, revision=_cctv_revision(state))
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_doc.encode("utf-8"))
                return
            if path == "/version.json":  # CHANGED
                state = config.snapshot()
                rev = _cctv_revision(state)
                html_bytes = build_dashboard_html(state, revision=rev).encode("utf-8")
                payload = json.dumps({
                    "sha256": sha256(html_bytes).hexdigest(),
                    "generated_at": str(state.generated_at or ""),
                    "revision": rev,
                })
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", payload.encode("utf-8"))
                return
            if path == "/api/state.json":
                payload = config.snapshot().to_json()
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", payload.encode("utf-8"))
                return
            if path == "/healthz":
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", b'{"status":"ok"}')
                return
            self._send_bytes(HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", b'{"error":"not_found"}')

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return _Handler


def validate_loopback_host(host: str) -> str:
    """Ensure the read-only dashboard HTTP server binds strictly to a loopback interface."""
    clean = str(host or "").strip().lower()
    if clean not in LOOPBACK_HOSTS:
        raise ValueError(f"Dashboard server only permits loopback hosts {sorted(LOOPBACK_HOSTS)}, got {host!r}")
    return clean


class _ThreadingHTTPServerV6(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to AF_INET6 for IPv6 loopback addresses such as ::1."""

    address_family = socket.AF_INET6
    allow_reuse_address = False


def _harden_bind_socket(server: ThreadingHTTPServer) -> None:
    """Refuse silently hijacking a port already bound by another process on Windows."""
    server.allow_reuse_address = False
    if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        try:
            server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        except OSError:
            pass


def _create_dashboard_server(bind_host: str, port: int, cfg: DashboardConfig) -> ThreadingHTTPServer:
    cls = _ThreadingHTTPServerV6 if ":" in bind_host else ThreadingHTTPServer
    cls.allow_reuse_address = False
    server = cls((bind_host, int(port)), make_dashboard_handler(cfg))
    _harden_bind_socket(server)
    return server


def serve_dashboard(
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
    shadow_db: Optional[Path] = None,
    ledger_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    intel_db: Optional[Path] = None,
    preview_json: Optional[Path] = None,
    card_json: Optional[Path] = None,
    trade_date: Optional[str] = None,
) -> None:
    """Start the read-only local HTTP server for the TapeLock dashboard."""
    bind_host = validate_loopback_host(host)
    cfg = DashboardConfig(
        shadow_db=shadow_db,
        ledger_db=ledger_db,
        lake_dir=lake_dir,
        intel_db=intel_db,
        preview_json=preview_json,
        card_json=card_json,
        trade_date=trade_date,
    )
    server = _create_dashboard_server(bind_host, int(port), cfg)
    actual_port = server.server_address[1]
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    print(f"TapeLock dashboard serving read-only on http://{url_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
