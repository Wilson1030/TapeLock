"""Free 1990-2026 Point-In-Time (PIT) China A-share Main Board lake & DuckDB catalog."""

from __future__ import annotations

import atexit  # CHANGED
import bisect
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed  # CHANGED
from contextlib import ExitStack, contextmanager, nullcontext  # CHANGED
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import multiprocessing  # CHANGED
import os
from pathlib import Path
import re
import sqlite3
import sys  # CHANGED
import tempfile
from threading import Lock, local  # CHANGED
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import baostock as bs
from baostock.common import context as baostock_context  # CHANGED
from baostock.util import socketutil as baostock_socketutil  # CHANGED
import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from tapelock.corp_actions import CorporateAction, calc_ex_rights_ref_price
from tapelock.rules import (  # noqa: E402
    is_cn_trading_day,
    next_cn_trading_day,
    ST_EFFECTIVE_DATE,
    get_regime_schedule,
    is_main_board_stock,
    normalize_date_str,
    parse_main_board_code,
)

BJT = timezone(timedelta(hours=8))
DEFAULT_LAKE_DIR = Path(r"D:\Orca\tapelock\data\lake")
LAKE_START_DATE = "1990-12-19"
PROFIT_DATA_START_YEAR = 2007
BAOSTOCK_RELOGIN_INTERVAL = 60  # CHANGED
BAOSTOCK_SESSION_ERRORS = {"10001001", "10002006", "10002007"}  # CHANGED
DEFAULT_CNINFO_MAX_PAGES = 200  # CHANGED
DEFAULT_CNINFO_WORKERS = 4  # CHANGED
CNINFO_CIRCUIT_BREAKER_THRESHOLD = 3
FINANCIALS_RECHECK_DAYS = 7
BUILD_PHASES = ("core", "enrich", "full")  # CHANGED
DAILY_ONLY_MODE = "only-daily"  # CHANGED
CNINFO_STOCK_LIST_URL = "http://www.cninfo.com.cn/new/data/szse_stock.json"  # CHANGED

SMOKE_CODES: Tuple[str, ...] = (
    "sh.600601",  # 1990-12-19 SSE pioneer, verifies pre-1998 is_st_clean == 0
    "sz.000001",  # 1991-04-03 Ping An Bank (contrasts sh.000001 index exclusion)
    "sh.600030",  # 2003-01-06 CITIC Securities, rich corporate actions & financials
    "sz.000003",  # Delisted PT金田A (1991-07-03 .. 2002-06-14)
    "sh.600001",  # Delisted 邯郸钢铁 (1998-01-22 .. 2009-12-29)
)

CNINFO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "http://www.cninfo.com.cn/",
}


@dataclass
class BuildStats:
    """Summary of a lake build or incremental sync run."""

    mode: str
    lake_dir: str
    elapsed_seconds: float
    instruments_count: int
    calendar_rows: int
    daily_bfq_rows: int
    corp_actions_rows: int
    financials_pit_rows: int
    cninfo_events_rows: int
    tasks_executed: int
    tasks_skipped_cached: int
    failed_tasks: List[str] = field(default_factory=list)
    cninfo_status: str = "ok"
    cninfo_warnings: List[str] = field(default_factory=list)


class CninfoRateLimitError(RuntimeError):
    """Raised when CNINFO responds with HTTP 403 or 429 rate-limiting."""


class _CninfoCircuitBreaker:
    """Thread-safe circuit breaker that trips after consecutive CNINFO 403/429 responses."""

    def __init__(self, threshold: int = CNINFO_CIRCUIT_BREAKER_THRESHOLD) -> None:
        self.threshold = max(1, threshold)
        self._lock = Lock()
        self._consecutive = 0
        self.tripped = False
        self.reason = ""

    def record_success(self) -> None:
        with self._lock:
            self._consecutive = 0

    def record_rate_limit(self, detail: str) -> bool:
        with self._lock:
            self._consecutive += 1
            if not self.tripped and self._consecutive >= self.threshold:
                self.tripped = True
                self.reason = detail
            return self.tripped

    def is_tripped(self) -> bool:
        with self._lock:
            return self.tripped


_ACTIVE_FINANCIALS_CTX = local()
_BAOSTOCK_SESSION_ACTIVE = False


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


# Forward projection appended to dim_calendar beyond the published range (B-P1-6).
CALENDAR_FORWARD_EXTENSION_DAYS = 30


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


# CHANGED
def _resolve_build_phase(phase: str, only_daily: bool, baostock_workers: int) -> str:
    if phase not in BUILD_PHASES:
        raise ValueError(f"Unknown lake build phase: {phase}")
    if not 1 <= baostock_workers <= 8:
        raise ValueError("baostock_workers must be between 1 and 8")
    return "core" if only_daily else phase


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("none", "nan", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_int_or_none(val: Any) -> Optional[int]:
    f = _to_float_or_none(val)
    return int(round(f)) if f is not None else None


def _atomic_write_parquet(
    df: pd.DataFrame, target_path: Path, schema: Optional[pa.Schema] = None
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_", suffix=".tmp", dir=str(target_path.parent)  # CHANGED
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


CNINFO_PUBLISH_STRING_COLUMNS: Tuple[str, ...] = (
    "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
    "effective_trade_date", "first_seen_ts", "title", "adjunct_url",
)

_CNINFO_COLUMN = {"sh": "sse", "sz": "szse"}
CNINFO_MARKET_PAGE_SLEEP = 0.15
CNINFO_EVENT_COLUMNS: Tuple[str, ...] = (
    "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
    "effective_trade_date", "first_seen_ts", "title", "adjunct_url", "year",
)


def _cninfo_publish_frame(part: pd.DataFrame) -> Tuple[pd.DataFrame, pa.Schema]:
    """Coerce CNINFO text columns (notably ``first_seen_ts``) to Arrow ``string``.

    Mixed ``None``/``datetime``/``str`` values across yearly partitions produce
    inconsistent physical types and blow up DuckDB with ``ConversionException``.
    """
    forced = part.copy()
    for col in CNINFO_PUBLISH_STRING_COLUMNS:
        if col in forced.columns:
            forced[col] = [None if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA or v is pd.NaT
                           else str(v) for v in forced[col]]
    table = pa.Table.from_pandas(forced, preserve_index=False)
    fields = [
        pa.field(f.name, pa.string()) if f.name in CNINFO_PUBLISH_STRING_COLUMNS else f
        for f in table.schema
    ]
    return forced, pa.schema(fields)


# Retries/backoff used when DuckDB reports a transient Windows file-lock collision.
DUCKDB_LOCK_RETRIES = 5


@contextmanager
def _open_duckdb(path: Path, *, read_only: bool = False):
    """Open a DuckDB connection, retrying transient Windows RW/RO lock collisions."""
    last_exc: Optional[BaseException] = None
    for attempt in range(DUCKDB_LOCK_RETRIES):
        try:
            con = duckdb.connect(str(path), read_only=read_only)
        except Exception as exc:  # duckdb.IOException / duckdb.Error on lock contention
            msg = str(exc).lower()
            if not any(tok in msg for tok in ("lock", "conflicting", "already open", "in use")):
                raise
            last_exc = exc
            time.sleep(0.2 * (attempt + 1))
            continue
        try:
            yield con
        finally:
            con.close()
        return
    raise RuntimeError(f"DuckDB lock unavailable for {path}: {last_exc}") from last_exc


class CheckpointStore:
    """SQLite-backed checkpoint and CNINFO orgId store for resumable lake builds."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._cninfo_org_ids: Dict[str, str] = {}  # CHANGED
        self._write_lock = Lock()  # CHANGED
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _ensure_symbol_task_columns(self, conn: sqlite3.Connection) -> None:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(symbol_tasks)").fetchall()}
        if "mode" not in cols:
            conn.execute("ALTER TABLE symbol_tasks ADD COLUMN mode TEXT NOT NULL DEFAULT ''")
        if "max_pages" not in cols:
            conn.execute("ALTER TABLE symbol_tasks ADD COLUMN max_pages INTEGER")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS symbol_tasks (
                    code TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    rows_written INTEGER NOT NULL DEFAULT 0,
                    error_msg TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT '',
                    max_pages INTEGER,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (code, stage)
                );
                CREATE TABLE IF NOT EXISTS cninfo_org_ids (
                    symbol TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS build_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS lake_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS financials_quarters (
                    code TEXT NOT NULL,
                    yr INTEGER NOT NULL,
                    qtr INTEGER NOT NULL,
                    has_data INTEGER NOT NULL DEFAULT 0,
                    checked_date TEXT NOT NULL,
                    PRIMARY KEY (code, yr, qtr)
                );
                """
            )
            self._ensure_symbol_task_columns(conn)

    def is_done(
        self, code: str, stage: str, *, mode: str = "full", max_pages: Optional[int] = None
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, mode, max_pages FROM symbol_tasks WHERE code = ? AND stage = ?",
                (code, stage),
            ).fetchone()
        if row is None or row["status"] != "DONE":
            return False
        stored_mode = str(row["mode"] or "")
        stored_cap = row["max_pages"]
        if stored_mode == DAILY_ONLY_MODE:  # CHANGED
            return mode == stored_mode  # CHANGED
        if mode == "full":
            return stored_mode == "full" and stored_cap is None
        if max_pages is None:
            return stored_cap is None
        return stored_cap is None or int(stored_cap) >= int(max_pages)

    def mark_task(
        self,
        code: str,
        stage: str,
        status: str,
        rows_written: int = 0,
        error_msg: str = "",
        *,
        mode: str = "full",
        max_pages: Optional[int] = None,
    ) -> None:
        with self._write_lock, self._connect() as conn:  # CHANGED
            conn.execute(
                """
                INSERT INTO symbol_tasks (code, stage, status, rows_written, error_msg, mode, max_pages, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code, stage) DO UPDATE SET
                    status = excluded.status,
                    rows_written = excluded.rows_written,
                    error_msg = excluded.error_msg,
                    mode = excluded.mode,
                    max_pages = excluded.max_pages,
                    updated_at = excluded.updated_at
                """,
                (code, stage, status, int(rows_written), error_msg[:500], mode, max_pages, _now_iso_bjt()),
            )

    def get_org_id(self, symbol: str) -> Optional[str]:
        if symbol in self._cninfo_org_ids:  # CHANGED
            return self._cninfo_org_ids[symbol]
        with self._connect() as conn:
            row = conn.execute("SELECT org_id FROM cninfo_org_ids WHERE symbol = ?", (symbol,)).fetchone()
            return str(row["org_id"]) if row is not None else None

    def save_org_id(self, symbol: str, org_id: str) -> None:
        self.save_org_ids({symbol: org_id})  # CHANGED

    def save_org_ids(self, org_ids: Dict[str, str]) -> None:  # CHANGED
        updated_at = _now_iso_bjt()
        with self._write_lock, self._connect() as conn:  # CHANGED
            conn.executemany(
                """
                INSERT INTO cninfo_org_ids (symbol, org_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    org_id = excluded.org_id,
                    updated_at = excluded.updated_at
                """,
                ((symbol, org_id, updated_at) for symbol, org_id in org_ids.items()),
            )
            self._cninfo_org_ids.update(org_ids)  # CHANGED

    def get_meta(self, key: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM lake_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        self.set_meta_values({key: value})  # CHANGED

    def set_meta_values(self, values: Dict[str, str]) -> None:  # CHANGED
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO lake_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                [(key, value, _now_iso_bjt()) for key, value in values.items()],
            )

    def start_run(self, mode: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO build_runs (mode, started_at, status) VALUES (?, ?, 'RUNNING')",
                (mode, _now_iso_bjt()),
            )
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, details: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE build_runs SET finished_at = ?, status = ?, details_json = ? WHERE run_id = ?",
                (_now_iso_bjt(), status, json.dumps(details, ensure_ascii=False), run_id),
            )

    def get_financials_quarters(self, code: str) -> Dict[Tuple[int, int], Tuple[int, str]]:
        """Return {(year, quarter): (has_data, checked_date)} for a symbol."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT yr, qtr, has_data, checked_date FROM financials_quarters WHERE code = ?",
                (code,),
            ).fetchall()
        return {(int(r["yr"]), int(r["qtr"])): (int(r["has_data"]), str(r["checked_date"])) for r in rows}

    def mark_financials_quarters(
        self, code: str, entries: Sequence[Tuple[int, int, int, str]]
    ) -> None:
        """Upsert (year, quarter, has_data, checked_date) entries for a symbol."""
        if not entries:
            return
        with self._write_lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO financials_quarters (code, yr, qtr, has_data, checked_date)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code, yr, qtr) DO UPDATE SET
                    has_data = MAX(financials_quarters.has_data, excluded.has_data),
                    checked_date = excluded.checked_date
                """,
                [(code, int(yr), int(qtr), int(has_data), str(checked_date)) for yr, qtr, has_data, checked_date in entries],
            )


# CHANGED
def _bs_login() -> None:
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {lg.error_code} {lg.error_msg}")


# CHANGED
def _bs_logout() -> None:
    try:
        bs.logout()
    except Exception:
        pass


# CHANGED
def _bs_relogin(delay: float = 0) -> None:
    _bs_logout()
    if delay:
        time.sleep(delay)
    _bs_login()


# CHANGED
def _refresh_baostock() -> None:
    try:
        _bs_relogin()
    except (OSError, RuntimeError) as exc:
        print(f"BaoStock periodic refresh failed: {exc}", file=sys.stderr, flush=True)


@contextmanager
def _baostock_session():
    global _BAOSTOCK_SESSION_ACTIVE
    connect = _guard_baostock_socket()  # CHANGED
    try:
        _bs_login()  # CHANGED
        _BAOSTOCK_SESSION_ACTIVE = True
        try:
            yield
        finally:
            _BAOSTOCK_SESSION_ACTIVE = False
            _bs_logout()  # CHANGED
    finally:
        baostock_socketutil.SocketUtil.connect = connect  # CHANGED


# CHANGED
def _bs_collect(query, *args, **kwargs) -> List[List[str]]:
    for delay in (0, 1.5, 3.0, 6.0):
        if delay:
            try:
                _bs_relogin(delay)
            except (OSError, RuntimeError) as exc:
                last_error = exc
                continue
        try:
            rs = query(*args, **kwargs)
            rows: List[List[str]] = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except OSError as exc:
            last_error = exc
            continue
        if rs.error_code == "0":
            return rows
        last_error = RuntimeError(f"BaoStock query error {rs.error_code}: {rs.error_msg}")
        if rs.error_code not in BAOSTOCK_SESSION_ERRORS:
            raise last_error
    raise last_error


def _parse_instrument_row(r: List[str], wanted: Optional[set]) -> Optional[Dict[str, Any]]:
    code = str(r[0]).strip().lower()
    stock_type = str(r[4]).strip()
    if stock_type != "1" or not is_main_board_stock(code):
        return None
    if wanted is not None and code not in wanted:
        return None
    exchange, symbol = parse_main_board_code(code)
    return {
        "code": code,
        "exchange": exchange,
        "symbol": symbol,
        "code_name": str(r[1]).strip(),
        "ipo_date": str(r[2]).strip(),
        "out_date": str(r[3]).strip(),
        "stock_type": stock_type,
        "status": int(r[5]) if str(r[5]).strip().isdigit() else 0,
    }


def fetch_dim_instrument(codes_filter: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Fetch strictly sh.60xxxx / sz.00xxxx Main Board stocks (active + delisted) from BaoStock."""
    wanted = set(codes_filter) if codes_filter else None
    rows: List[List[str]] = []
    if wanted and len(wanted) <= 20:
        for code in sorted(wanted):
            if is_main_board_stock(code):
                rows.extend(_bs_collect(bs.query_stock_basic, code=code))  # CHANGED
    else:
        rows = _bs_collect(bs.query_stock_basic)  # CHANGED

    records = [rec for r in rows if (rec := _parse_instrument_row(r, wanted)) is not None]
    cols = ["code", "exchange", "symbol", "code_name", "ipo_date", "out_date", "stock_type", "status"]
    df = pd.DataFrame(records, columns=cols)
    return df.drop_duplicates(subset=["code"]).sort_values("code").reset_index(drop=True) if not df.empty else df


_ORIGINAL_FETCH_DIM_INSTRUMENT = fetch_dim_instrument


def _attach_calendar_neighbors(df: pd.DataFrame) -> pd.DataFrame:
    """(Re)compute prev_trading_date / next_trading_date across the WHOLE calendar frame."""
    if df.empty:
        return df
    out = df.copy()
    out["calendar_date"] = out["calendar_date"].astype(str)
    out = out.drop_duplicates("calendar_date").sort_values("calendar_date").reset_index(drop=True)
    trading_dates = out.loc[out["is_trading_day"] == 1, "calendar_date"].tolist()
    trading_set = set(trading_dates)
    prev_map: Dict[str, Optional[str]] = {}
    next_map: Dict[str, Optional[str]] = {}
    last_td: Optional[str] = None
    for dt_str in out["calendar_date"]:
        prev_map[dt_str] = last_td
        if dt_str in trading_set:
            last_td = dt_str
        idx = bisect.bisect_right(trading_dates, dt_str)
        next_map[dt_str] = trading_dates[idx] if idx < len(trading_dates) else None
    if last_td is not None:
        # The final published session still resolves a successor from the holiday calendar so no
        # projected row carries a null next_trading_date.
        next_map[last_td] = next_cn_trading_day(last_td)
    out["prev_trading_date"] = out["calendar_date"].map(prev_map)
    out["next_trading_date"] = out["calendar_date"].map(next_map)
    return out


def _projected_calendar_rows(start_day: str, extra_days: int) -> List[Dict[str, Any]]:
    """Holiday-calendar rows for the projection window plus one closing trading session."""
    extra = pd.date_range(start=start_day, periods=int(extra_days) + 1, freq="D")[1:]
    rows = [
        {"calendar_date": d.strftime("%Y-%m-%d"), "is_trading_day": 1 if is_cn_trading_day(d.strftime("%Y-%m-%d")) else 0}
        for d in extra
    ]
    if not rows:
        return rows
    # One further trading session guarantees every projected trading row has a next session.
    tail = date.fromisoformat(extra[-1].strftime("%Y-%m-%d")) + timedelta(days=1)
    for _ in range(30):
        is_open = is_cn_trading_day(tail.isoformat())
        rows.append({"calendar_date": tail.isoformat(), "is_trading_day": 1 if is_open else 0})
        if is_open:
            break
        tail += timedelta(days=1)
    return rows


def _extend_calendar_forward(df: pd.DataFrame, end_dt: str, extra_days: int = CALENDAR_FORWARD_EXTENSION_DAYS) -> pd.DataFrame:
    """Append holiday-calendar sessions past end_dt so late announcements resolve a next session."""
    if df.empty or int(extra_days) <= 0:
        return df
    start = max(str(df["calendar_date"].iloc[-1]), normalize_date_str(end_dt))
    rows = _projected_calendar_rows(start, int(extra_days))
    if not rows:
        return df
    combined = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    # prev/next columns must span end_dt AND every projected row, so recompute on the union.
    return _attach_calendar_neighbors(combined)


def fetch_dim_calendar(
    start_date: str = LAKE_START_DATE, end_date: Optional[str] = None, *, extend_forward: bool = False,
) -> pd.DataFrame:
    """Fetch SSE/SZSE trading calendar from 1990-12-19 to end_date via BaoStock.

    `extend_forward` appends a projected tail past end_date so announcements dated on the
    latest session still resolve a next session; it is enabled for published lake updates.
    """
    end_dt = end_date or _today_bjt()
    rows = _bs_collect(bs.query_trade_dates, start_date=start_date, end_date=end_dt)  # CHANGED
    records = [{"calendar_date": str(r[0]).strip(), "is_trading_day": 1 if str(r[1]).strip() == "1" else 0} for r in rows]
    df = pd.DataFrame(records, columns=["calendar_date", "is_trading_day"]).drop_duplicates("calendar_date").sort_values("calendar_date").reset_index(drop=True)
    if extend_forward:
        return _extend_calendar_forward(df, end_dt)
    return _attach_calendar_neighbors(df)


def build_dim_regime_limits() -> pd.DataFrame:
    """Materialize the bitemporal regime rules from tapelock.rules."""
    return pd.DataFrame(get_regime_schedule())


def _next_trading_day_for_date(dt_str: str, trading_dates: List[str]) -> Optional[str]:
    """Resolve strictly from dim_calendar trading_dates; return None if beyond calendar coverage."""
    idx = bisect.bisect_right(trading_dates, dt_str)
    return trading_dates[idx] if idx < len(trading_dates) else None


def _query_dividends_by_ex_date(code: str, exchange: str, start_year: int, end_year: int) -> Dict[str, Dict[str, Any]]:
    div_by_ex: Dict[str, Dict[str, Any]] = {}
    for yr in range(start_year, end_year + 1):
        for r in _bs_collect(bs.query_dividend_data, code=code, year=str(yr), yearType="operate"):  # CHANGED
            ex_dt = str(r[6]).strip()
            if not ex_dt:
                continue
            div_by_ex[ex_dt] = {
                "code": code,
                "ex_date": ex_dt,
                "exchange": exchange,
                "cash_div_per_share": _to_float_or_none(r[9]) or 0.0,
                "bonus_shares_per_share": _to_float_or_none(r[11]) or 0.0,
                "transfer_shares_per_share": _to_float_or_none(r[13]) or 0.0,
                "record_date": str(r[5]).strip(),
                "plan_announce_date": str(r[3]).strip(),
                "stock_market_date": str(r[8]).strip(),
            }
    return div_by_ex


def _query_adjust_factors(code: str, adj_start: str, adj_end: str) -> Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]]:
    if adj_start > adj_end:
        return {}
    out: Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]] = {}
    for r in _bs_collect(bs.query_adjust_factor, code=code, start_date=adj_start, end_date=adj_end):  # CHANGED
        ex_dt = str(r[1]).strip()
        if ex_dt:
            out[ex_dt] = (_to_float_or_none(r[2]), _to_float_or_none(r[3]), _to_float_or_none(r[4]))
    return out


def _fetch_symbol_corp_actions(
    code: str, ipo_date: str, out_date: str, end_date: str, *, start_date: str = LAKE_START_DATE,
) -> pd.DataFrame:  # CHANGED
    exchange, _ = parse_main_board_code(code)
    adj_start = max(start_date, ipo_date or LAKE_START_DATE)  # CHANGED
    adj_end = min(end_date, out_date) if out_date else end_date
    # CHANGED: BaoStock omits some cash dividends from adjust factors. Keep all listed years.
    div_by_ex = _query_dividends_by_ex_date(code, exchange, int(adj_start[:4]), int(adj_end[:4]))  # CHANGED
    adj_by_ex = _query_adjust_factors(code, adj_start, adj_end)

    records: List[Dict[str, Any]] = []
    for ex_dt in sorted(set(div_by_ex.keys()) | set(adj_by_ex.keys())):
        if start_date != LAKE_START_DATE and not adj_start <= ex_dt <= adj_end:  # CHANGED
            continue
        rec = div_by_ex.get(ex_dt, {
            "code": code, "ex_date": ex_dt, "exchange": exchange,
            "cash_div_per_share": 0.0, "bonus_shares_per_share": 0.0,
            "transfer_shares_per_share": 0.0, "record_date": "",
            "plan_announce_date": "", "stock_market_date": "",
        })
        rec["fore_adjust_factor"], rec["back_adjust_factor"], rec["adjust_factor"] = adj_by_ex.get(ex_dt, (None, None, None))
        records.append(rec)

    cols = [
        "code", "ex_date", "exchange", "cash_div_per_share", "bonus_shares_per_share",
        "transfer_shares_per_share", "fore_adjust_factor", "back_adjust_factor",
        "adjust_factor", "record_date", "plan_announce_date", "stock_market_date",
    ]
    return pd.DataFrame(records, columns=cols)


def _build_actions_map(code: str, exchange: str, corp_actions_df: Optional[pd.DataFrame]) -> Dict[str, CorporateAction]:
    out: Dict[str, CorporateAction] = {}
    if corp_actions_df is None or corp_actions_df.empty:
        return out
    for _, ar in corp_actions_df.iterrows():
        ex_dt = str(ar["ex_date"]).strip()
        vals = [float(ar.get(k) or 0.0) for k in ("cash_div_per_share", "bonus_shares_per_share", "transfer_shares_per_share")]
        if ex_dt and any(v != 0.0 for v in vals):
            out[ex_dt] = CorporateAction(
                code=code, ex_date=ex_dt, exchange=exchange,
                cash_div_per_share=Decimal(str(vals[0])),
                bonus_shares_per_share=Decimal(str(vals[1])),
                transfer_shares_per_share=Decimal(str(vals[2])),
            )
    return out


def _compute_ex_rights_ref(
    act: Optional[CorporateAction], prev_day_close: Optional[float], preclose_px: Optional[float]
) -> Optional[float]:
    """Compute ex-rights ref price strictly from lagged unadjusted close(T-1); never re-divide BaoStock preclose."""
    if act is None or prev_day_close is None or prev_day_close <= 0:
        return preclose_px
    try:
        return float(calc_ex_rights_ref_price(prev_day_close, act))
    except ValueError:
        return preclose_px


def _parse_bfq_rows(
    rows: List[List[str]],
    code: str,
    exchange: str,
    actions_map: Dict[str, CorporateAction],
    initial_prev_close: Optional[float] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    prev_day_close = initial_prev_close
    for r in sorted(rows, key=lambda item: str(item[0])):
        trade_date = str(r[0]).strip()
        if not trade_date:
            continue
        close_px = _to_float_or_none(r[5])
        preclose_px = _to_float_or_none(r[6])
        is_st_raw = 1 if str(r[12]).strip() == "1" else 0
        is_st_clean = 0 if trade_date < ST_EFFECTIVE_DATE else is_st_raw
        ex_ref_px = _compute_ex_rights_ref(actions_map.get(trade_date), prev_day_close, preclose_px)
        records.append({
            "trade_date": trade_date, "code": code, "exchange": exchange,
            "open": _to_float_or_none(r[2]), "high": _to_float_or_none(r[3]),
            "low": _to_float_or_none(r[4]), "close": close_px,
            "preclose": preclose_px, "ex_rights_ref_price": ex_ref_px,
            "volume": _to_float_or_none(r[7]), "amount": _to_float_or_none(r[8]),
            "turn": _to_float_or_none(r[9]), "tradestatus": _to_int_or_none(r[10]),
            "pct_chg": _to_float_or_none(r[11]), "is_st_raw": is_st_raw,
            "is_st_clean": is_st_clean, "year": int(trade_date[:4]),
        })
        if close_px is not None and close_px > 0:
            prev_day_close = close_px
    return records


def _fetch_symbol_daily_bfq(
    code: str,
    start_date: str,
    end_date: str,
    corp_actions_df: pd.DataFrame,
    *,
    initial_prev_close: Optional[float] = None,
) -> pd.DataFrame:
    exchange, _ = parse_main_board_code(code)
    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
    rows = _bs_collect(  # CHANGED
        bs.query_history_k_data_plus, code, fields, start_date=start_date, end_date=end_date, frequency="d", adjustflag="3",
    )
    actions_map = _build_actions_map(code, exchange, corp_actions_df)
    records = _parse_bfq_rows(rows, code, exchange, actions_map, initial_prev_close=initial_prev_close)
    cols = [
        "trade_date", "code", "exchange", "open", "high", "low", "close", "preclose",
        "ex_rights_ref_price", "volume", "amount", "turn", "tradestatus", "pct_chg",
        "is_st_raw", "is_st_clean", "year",
    ]
    return pd.DataFrame(records, columns=cols)


# CHANGED
def _load_core_bfq(
    code: str, ipo_date: str, out_date: str, end_dt: str, corp_path: Path,
    corp_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    start = max(LAKE_START_DATE, ipo_date)
    end = min(end_dt, out_date) if out_date else end_dt
    if start > end:
        return pd.DataFrame()
    if corp_df is None:
        corp_df = pd.read_parquet(corp_path) if corp_path.exists() else pd.DataFrame()
    return _fetch_symbol_daily_bfq(code, start, end, corp_df)


_baostock_worker_symbols = 0  # CHANGED


# CHANGED
class _BaoStockWorkerSocket:
    """Turn a closed TCP stream into a receive error the SDK can retry."""

    def __init__(self, sock) -> None:
        self._socket = sock

    def __getattr__(self, name: str):
        return getattr(self._socket, name)

    def recv(self, size: int) -> bytes:
        data = self._socket.recv(size)
        if not data:
            raise ConnectionResetError("BaoStock closed the connection")
        return data


# CHANGED
def _guard_baostock_socket():
    connect = baostock_socketutil.SocketUtil.connect

    def connect_with_eof_guard(socket_util) -> None:
        connect(socket_util)
        sock = baostock_context.default_socket
        sock.settimeout(45)
        baostock_context.default_socket = _BaoStockWorkerSocket(sock)

    # BaoStock's receive loop otherwise spins on EOF, including during logout.
    baostock_socketutil.SocketUtil.connect = connect_with_eof_guard
    return connect


# CHANGED
def _start_baostock_worker() -> None:
    _guard_baostock_socket()
    atexit.register(_bs_logout)
    try:
        _bs_login()
    except (OSError, RuntimeError) as exc:
        # Let the first query use the usual retry policy after a transient login failure.
        print(f"BaoStock worker login failed: {exc}", file=sys.stderr, flush=True)


# CHANGED
def _fetch_core_job(
    staging_dir: Path, code: str, ipo_date: str, out_date: str, end_dt: str, stages: Tuple[str, ...],
) -> List[Tuple[str, int, Optional[str]]]:
    global _baostock_worker_symbols
    if _baostock_worker_symbols and _baostock_worker_symbols % BAOSTOCK_RELOGIN_INTERVAL == 0:
        _refresh_baostock()
    _baostock_worker_symbols += 1
    corp_path = staging_dir / "corp_actions" / f"{code}.parquet"
    corp_df = None
    results = []
    for stage in stages:
        try:
            if stage == "corp_actions":
                corp_df = df = _fetch_symbol_corp_actions(code, ipo_date, out_date, end_dt)
            else:
                df = _load_core_bfq(code, ipo_date, out_date, end_dt, corp_path, corp_df)
            _atomic_write_parquet(df, staging_dir / stage / f"{code}.parquet")
        except Exception as exc:
            results.append((stage, 0, str(exc) or type(exc).__name__))
            break
        results.append((stage, len(df), None))
    return results


def _query_profit_quarter(code: str, yr: int, qtr: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in _bs_collect(bs.query_profit_data, code=code, year=yr, quarter=qtr):  # CHANGED
        pub_date = str(r[1]).strip()
        if len(pub_date) != 10:
            continue
        out.append({
            "code": code, "pub_date": pub_date, "stat_date": str(r[2]).strip(),
            "roe_avg": _to_float_or_none(r[3]), "np_margin": _to_float_or_none(r[4]),
            "gp_margin": _to_float_or_none(r[5]), "net_profit": _to_float_or_none(r[6]),
            "eps_ttm": _to_float_or_none(r[7]), "mb_revenue": _to_float_or_none(r[8]),
            "total_share": _to_float_or_none(r[9]), "liqa_share": _to_float_or_none(r[10]),
        })
    return out


def _quarter_end_date(yr: int, qtr: int) -> str:
    month_day = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[qtr]
    return f"{yr}-{month_day}"


def _should_skip_financial_quarter(
    yr: int,
    qtr: int,
    end_date: str,
    existing_stats: set,
    checked_map: Dict[Tuple[int, int], Tuple[int, str]],
    ctx_end: str,
) -> bool:
    q_end = _quarter_end_date(yr, qtr)
    if q_end > end_date:
        return True
    if q_end in existing_stats:
        return True
    entry = checked_map.get((yr, qtr))
    if entry is None:
        return False
    has_data, checked_dt = entry
    if has_data:
        return True
    try:
        return (date.fromisoformat(ctx_end) - date.fromisoformat(checked_dt)).days < FINANCIALS_RECHECK_DAYS
    except ValueError:
        return False


def _load_financials_stage_context(
    code: str, start_date: Optional[str], end_date: str
) -> Tuple[Any, set, Dict[Tuple[int, int], Tuple[int, str]], str, bool]:
    ctx = getattr(_ACTIVE_FINANCIALS_CTX, "state", None)
    if ctx is None:
        return None, set(), {}, end_date, False
    checkpoint, stage_dir, ctx_end = ctx[0], ctx[1], ctx[2]
    checked_map = checkpoint.get_financials_quarters(code)
    stage_file = stage_dir / f"{code}.parquet"
    stage_exists = stage_file.exists()
    existing_stats: set = set()
    if stage_exists:
        try:
            existing_stats = set(pd.read_parquet(stage_file, columns=["stat_date"])["stat_date"].astype(str))
        except Exception:
            existing_stats = set()
    return ctx, existing_stats, checked_map, ctx_end, stage_exists


def _pending_financial_quarters(
    start_yr: int,
    end_yr: int,
    end_date: str,
    start_date: Optional[str],
    ctx: Any,
    existing_stats: set,
    checked_map: Dict[Tuple[int, int], Tuple[int, str]],
    ctx_end: str,
) -> List[Tuple[int, int]]:
    quarters = [(yr, qtr) for yr in range(start_yr, end_yr + 1) for qtr in (1, 2, 3, 4)]
    if start_date is not None:
        quarters = [(yr, qtr) for yr, qtr in quarters if _quarter_end_date(yr, qtr) <= end_date]
    if ctx is not None:
        quarters = [
            (yr, qtr)
            for yr, qtr in quarters
            if not _should_skip_financial_quarter(yr, qtr, end_date, existing_stats, checked_map, ctx_end)
        ]
    return quarters


def _collect_financials_records(
    code: str,
    start_yr: int,
    end_yr: int,
    end_date: str,
    start_date: Optional[str],
    ctx: Any = None,
    existing_stats: Optional[set] = None,
    checked_map: Optional[Dict[Tuple[int, int], Tuple[int, str]]] = None,
    ctx_end: str = "",
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int, str]]]:
    quarters = _pending_financial_quarters(
        start_yr, end_yr, end_date, start_date, ctx, existing_stats or set(), checked_map or {}, ctx_end or end_date,
    )
    records: List[Dict[str, Any]] = []
    updates: List[Tuple[int, int, int, str]] = []
    for yr, qtr in quarters:
        q_rows = _query_profit_quarter(code, yr, qtr)
        records.extend(q_rows)
        # NOTE: has_data is finalised later from rows surviving the pub_date filter.
        updates.append((yr, qtr, 1 if q_rows else 0, ctx_end or end_date))
    return records, updates


def _finalize_financials_updates(
    df: pd.DataFrame, updates: List[Tuple[int, int, int, str]]
) -> List[Tuple[int, int, int, str]]:
    """Downgrade ``has_data`` to 1 only for quarters with rows surviving ``pub_date``."""
    if not updates:
        return []
    surviving = set(df["stat_date"].astype(str)) if (not df.empty and "stat_date" in df.columns) else set()
    final: List[Tuple[int, int, int, str]] = []
    for yr, qtr, has_data, checked_date in updates:
        if has_data and _quarter_end_date(yr, qtr) not in surviving:
            has_data = 0
        final.append((yr, qtr, has_data, checked_date))
    return final


def _fetch_symbol_financials_pit(
    code: str, ipo_date: str, out_date: str, end_date: str, *, start_date: Optional[str] = None,
) -> pd.DataFrame:  # CHANGED
    ctx, existing_stats, checked_map, ctx_end, stage_exists = _load_financials_stage_context(
        code, start_date, end_date
    )
    # Full-history backfill when the symbol has no staging file yet (1-day window would
    # permanently mark earlier quarters as already checked without any stored rows).
    effective_start = None if (start_date is not None and not stage_exists) else start_date

    ipo_yr = int(ipo_date[:4]) if len(ipo_date) >= 4 else PROFIT_DATA_START_YEAR
    start_yr = max(PROFIT_DATA_START_YEAR, ipo_yr)
    end_yr = min(int(end_date[:4]), int(out_date[:4])) if len(out_date) >= 4 else int(end_date[:4])
    if effective_start is not None:  # CHANGED
        start_yr = max(start_yr, int(effective_start[:4]) - 1)

    records, updates = _collect_financials_records(
        code, start_yr, end_yr, end_date, effective_start, ctx, existing_stats, checked_map, ctx_end,
    )

    cols = [
        "code", "pub_date", "stat_date", "roe_avg", "np_margin", "gp_margin",
        "net_profit", "eps_ttm", "mb_revenue", "total_share", "liqa_share",
    ]
    df = pd.DataFrame(records, columns=cols)
    if effective_start is not None and not df.empty:  # CHANGED
        df = df.loc[df["pub_date"].between(effective_start, end_date)]
    if not df.empty:
        df = df.drop_duplicates(["code", "pub_date", "stat_date"], keep="last")
        df = df.sort_values(["code", "pub_date", "stat_date"]).reset_index(drop=True)
    final_updates = _finalize_financials_updates(df, updates)
    if ctx is not None and final_updates:
        ctx[3].setdefault(code, []).extend(final_updates)
    return df


# CHANGED
def _preload_cninfo_org_ids(session: requests.Session, checkpoint: CheckpointStore) -> None:
    try:
        response = session.get(CNINFO_STOCK_LIST_URL, timeout=8)
        response.raise_for_status()
        stocks = response.json()["stockList"]
        if not isinstance(stocks, list):
            raise ValueError("stockList is not an array")
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        print(f"CNINFO stock list unavailable ({exc}); using cached IDs and topSearch", file=sys.stderr, flush=True)
        return
    org_ids = {}
    for stock in stocks:
        if not isinstance(stock, dict):
            continue
        symbol = str(stock.get("code", "")).strip()
        org_id = str(stock.get("orgId") or "").strip()
        if re.fullmatch(r"[0-9]{6}", symbol) and org_id:
            org_ids[symbol] = org_id
    if org_ids:
        checkpoint.save_org_ids(org_ids)


def _pick_org_id(items: Any, symbol: str) -> str:
    if not isinstance(items, list):
        return ""
    matching = [item for item in items if str(item.get("code", "")).strip() == symbol]  # CHANGED
    for item in sorted(matching, key=lambda item: item.get("category") != "A股"):
        org_id = str(item.get("orgId") or "").strip()
        if org_id:
            return org_id
    return ""


def _resolve_cninfo_org_id(session: requests.Session, symbol: str, checkpoint: CheckpointStore) -> str:
    cached = checkpoint.get_org_id(symbol)
    if cached:
        return cached
    last_err: str = ""
    for attempt in range(3):
        try:
            resp = session.post("http://www.cninfo.com.cn/new/information/topSearch/query", data={"keyWord": symbol, "maxNum": 10}, timeout=8)
            if resp.status_code == 200:
                org_id = _pick_org_id(resp.json(), symbol)
                if org_id:
                    checkpoint.save_org_id(symbol, org_id)
                return org_id
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(0.4 * (attempt + 1))
    if last_err in ("HTTP 403", "HTTP 429"):
        raise CninfoRateLimitError(f"CNINFO topSearch failed for {symbol}: {last_err}")
    raise RuntimeError(f"CNINFO topSearch failed for {symbol}: {last_err}")


def _resolve_subday_effective_date(
    ann_date: str, hhmmss: str, trading_dates: List[str]
) -> Tuple[str, Optional[str]]:
    if hhmmss == "00:00:00":
        eff = _next_trading_day_for_date(ann_date, trading_dates)
        return ("DATE_ONLY" if eff is not None else "PENDING_CALENDAR"), eff
    if ann_date in set(trading_dates) and hhmmss < "09:30:00":
        return "SUB_DAY", ann_date
    eff = _next_trading_day_for_date(ann_date, trading_dates)
    return ("SUB_DAY" if eff is not None else "PENDING_CALENDAR"), eff


def classify_cninfo_event_pit(
    ann_ts_ms: Optional[float],
    trading_dates: List[str],
    *,
    is_forward: bool = False,
    first_seen_ts: Optional[str] = None,
    strict_calendar: bool = False,
) -> Tuple[str, str, str, Optional[str], Optional[str]]:
    """Resolve (ann_date, ann_ts, ts_precision, effective_trade_date, first_seen_ts) for CNINFO."""
    if ann_ts_ms is None:
        today = _today_bjt()
        ann_date, ann_ts, hhmmss = today, f"{today}T00:00:00+08:00", "00:00:00"
    else:
        dt_bjt = datetime.fromtimestamp(float(ann_ts_ms) / 1000.0, BJT)
        ann_date, ann_ts, hhmmss = dt_bjt.strftime("%Y-%m-%d"), dt_bjt.isoformat(timespec="seconds"), dt_bjt.strftime("%H:%M:%S")

    prec, eff = _resolve_subday_effective_date(ann_date, hhmmss, trading_dates)
    if eff is None and strict_calendar:
        raise ValueError(f"Announcement date {ann_date} exceeds dim_calendar coverage")
    seen_ts = (first_seen_ts or _now_iso_bjt()) if is_forward else first_seen_ts
    return ann_date, ann_ts, prec, eff, seen_ts


def _post_cninfo_page(session: requests.Session, payload: Dict[str, Any], code: str, page_num: int) -> Dict[str, Any]:
    last_err = ""
    last_throttled = False
    backoff = (2, 5, 10)  # CHANGED
    for attempt in range(len(backoff) + 1):  # CHANGED
        throttled = False  # CHANGED
        try:
            resp = session.post("http://www.cninfo.com.cn/new/hisAnnouncement/query", data=payload, timeout=10)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict):
                    return body
                last_err = "Invalid JSON response type"
            else:
                last_err = f"HTTP {resp.status_code}"
                throttled = resp.status_code in (403, 429)  # CHANGED
        except Exception as exc:
            last_err = str(exc)
        last_throttled = throttled
        if throttled and attempt < len(backoff):  # CHANGED
            time.sleep(backoff[attempt])
        elif attempt < 2:  # CHANGED
            time.sleep(0.5 * (attempt + 1))
        else:  # CHANGED
            break
    if last_throttled:
        raise CninfoRateLimitError(f"CNINFO query failed for {code} page {page_num}: {last_err}")
    raise RuntimeError(f"CNINFO query failed for {code} page {page_num}: {last_err}")


def _parse_cninfo_ann(
    ann: Dict[str, Any], code: str, trading_dates: List[str], is_forward: bool, now_seen: Optional[str]
) -> Optional[Dict[str, Any]]:
    ann_id = str(ann.get("announcementId", "")).strip()
    if not ann_id:
        return None
    title = re.sub(r"<[^>]+>", "", str(ann.get("announcementTitle", ""))).strip()
    adjunct = str(ann.get("adjunctUrl", "")).lstrip("/")
    ts_ms = ann.get("announcementTime")
    ann_date, ann_ts, ts_precision, eff_dt, seen_ts = classify_cninfo_event_pit(
        float(ts_ms) if ts_ms is not None else None, trading_dates, is_forward=is_forward, first_seen_ts=now_seen
    )
    return {
        "announcement_id": ann_id, "code": code, "ann_date": ann_date, "ann_ts": ann_ts,
        "ts_precision": ts_precision, "effective_trade_date": eff_dt, "first_seen_ts": seen_ts,
        "title": title, "adjunct_url": f"http://static.cninfo.com.cn/{adjunct}" if adjunct else "",
        "year": int(ann_date[:4]),
    }


def _build_cninfo_payload(stock_param: str, exchange: str, page_num: int, se_date: str) -> Dict[str, Any]:
    exch = str(exchange or "").strip().lower()
    # Accept either the market code ("sh"/"sz") or the CNINFO column name ("sse"/"szse").
    column = exch if exch in ("sse", "szse") else ("sse" if exch == "sh" else "szse")
    return {
        "stock": stock_param, "tabName": "fulltext", "pageSize": 30, "pageNum": page_num,
        "column": column, "category": "", "plate": "",
        "seDate": se_date, "searchkey": "", "secid": "", "sortName": "", "sortType": "", "isHLtitle": "false",
    }


def _append_cninfo_page_records(
    anns: Optional[List[Dict[str, Any]]],  # CHANGED
    code: str,
    symbol: str,  # CHANGED
    trading_dates: List[str],
    is_forward: bool,
    now_seen: Optional[str],
    seen_ids: set,
    records: List[Dict[str, Any]],
) -> None:
    for ann in anns or []:  # CHANGED
        if "secCode" in ann and str(ann["secCode"]).strip() != symbol:  # CHANGED
            continue
        rec = _parse_cninfo_ann(ann, code, trading_dates, is_forward, now_seen)
        if rec and rec["announcement_id"] not in seen_ids:
            seen_ids.add(rec["announcement_id"])
            records.append(rec)


# CHANGED
def _cninfo_total_reached(body: Dict[str, Any], rows_requested: int) -> bool:
    totals = (str(body.get(key, "")).strip() for key in ("totalAnnouncement", "totalRecordNum"))
    return any(total.isdecimal() and 0 < int(total) <= rows_requested for total in totals)


def _fetch_symbol_cninfo_events(
    session: requests.Session,
    code: str,
    checkpoint: CheckpointStore,
    trading_dates: List[str],
    *,
    max_pages: Optional[int] = None,
    is_forward: bool = False,
    se_date: str = "",
) -> pd.DataFrame:
    cols = [  # CHANGED
        "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
        "effective_trade_date", "first_seen_ts", "title", "adjunct_url", "year",
    ]
    exchange, symbol = parse_main_board_code(code)
    org_id = _resolve_cninfo_org_id(session, symbol, checkpoint)
    if not org_id:  # CHANGED
        print(f"CNINFO {code}: no orgId; skipping announcement query", file=sys.stderr, flush=True)
        return pd.DataFrame(columns=cols)
    stock_param = f"{symbol},{org_id}"  # CHANGED
    records, seen_ids = [], set()
    now_seen = _now_iso_bjt() if is_forward else None
    page_limit = DEFAULT_CNINFO_MAX_PAGES if max_pages is None else max_pages  # CHANGED
    for page_num in range(1, page_limit + 1):
        payload = _build_cninfo_payload(stock_param, exchange, page_num, se_date)
        body = _post_cninfo_page(session, payload, code, page_num)
        previous_count = len(seen_ids)
        _append_cninfo_page_records(
            body.get("announcements"), code, symbol, trading_dates, is_forward, now_seen, seen_ids, records,
        )
        if len(seen_ids) == previous_count or not body.get("hasMore"):
            break
        if _cninfo_total_reached(body, page_num * payload["pageSize"]):
            break
    return pd.DataFrame(records, columns=cols)


def _fetch_market_cninfo_events(
    session: requests.Session,
    trading_dates: List[str],
    se_date: str,
    *,
    exchanges: Sequence[str] = ("sse", "szse"),
    max_pages: int = DEFAULT_CNINFO_MAX_PAGES,
    now_seen: Optional[str] = None,
    breaker: Optional["_CninfoCircuitBreaker"] = None,
) -> pd.DataFrame:
    """Market-wide date-range CNINFO ingest (single sequential throttle, no symbol stampede)."""
    cols = list(CNINFO_EVENT_COLUMNS)
    records: List[Dict[str, Any]] = []
    seen_ids: set = set()
    page_limit = max(1, int(max_pages))
    for column in exchanges:
        for page_num in range(1, page_limit + 1):
            if breaker is not None and breaker.is_tripped():
                break
            payload = _build_cninfo_payload("", column, page_num, se_date)
            body: Optional[Dict[str, Any]] = None
            while body is None:
                try:
                    body = _post_cninfo_page(session, payload, f"market:{column}", page_num)
                except CninfoRateLimitError as exc:
                    # Count each throttled page attempt toward the shared breaker; once it
                    # trips the whole exchange loop unwinds instead of hammering CNINFO.
                    if breaker is None:
                        raise
                    breaker.record_rate_limit(str(exc))
                    if breaker.is_tripped():
                        raise
            anns = body.get("announcements") or []
            before = len(seen_ids)
            prefix = "sh" if column == "sse" else "sz"
            for ann in anns:
                sec_code = str(ann.get("secCode") or "").strip()
                if not re.fullmatch(r"[0-9]{6}", sec_code):
                    continue
                code = f"{prefix}.{sec_code}"
                if not is_main_board_stock(code):
                    continue
                rec = _parse_cninfo_ann(ann, code, trading_dates, True, now_seen)
                if rec and rec["announcement_id"] not in seen_ids:
                    seen_ids.add(rec["announcement_id"])
                    records.append(rec)
            if (
                not anns
                or not body.get("hasMore")
                or len(seen_ids) == before
                or _cninfo_total_reached(body, page_num * payload["pageSize"])
            ):
                break
            if CNINFO_MARKET_PAGE_SLEEP:
                time.sleep(CNINFO_MARKET_PAGE_SLEEP)
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records, columns=cols)
    return df.drop_duplicates(["code", "announcement_id"], keep="last").reset_index(drop=True)


# Marker used by ``_sync_daily_cninfo`` to detect an injected symbol-level fetcher.
_ORIGINAL_FETCH_SYMBOL_CNINFO = _fetch_symbol_cninfo_events


def _merge_cninfo_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate CNINFO frames while strictly preserving the earliest non-null first_seen_ts."""
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame()
    combined = pd.concat(non_empty, ignore_index=True)
    valid_seen = combined[
        combined["first_seen_ts"].notna() & (combined["first_seen_ts"].astype(str).str.strip() != "")
    ]
    earliest_map = (
        valid_seen.groupby("announcement_id")["first_seen_ts"].min()  # CHANGED
        if not valid_seen.empty
        else pd.Series(dtype=object)  # CHANGED
    )
    deduped = combined.drop_duplicates(["code", "announcement_id"], keep="last").reset_index(drop=True)
    if not earliest_map.empty:  # CHANGED
        earliest_seen = deduped["announcement_id"].map(earliest_map)
        deduped["first_seen_ts"] = earliest_seen.where(earliest_seen.notna(), deduped["first_seen_ts"])
    return deduped


def _parse_tencent_lines(text: str, tc_to_code: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for line in text.strip().splitlines():
        if "=" not in line or "~" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        raw_code = lhs.replace("v_", "").strip().lower()
        if raw_code not in tc_to_code:
            continue
        parts = rhs.strip().strip(";").strip('"').split("~")
        if len(parts) < 6:
            continue
        price = _to_float_or_none(parts[3]) or 0.0
        if price > 0:
            out[tc_to_code[raw_code]] = {
                "name": parts[1].strip(), "price": price,
                "prev_close": _to_float_or_none(parts[4]) or 0.0,
                "open": _to_float_or_none(parts[5]) or 0.0,
            }
    return out


def fetch_tencent_spot_quotes(codes: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Spot-check active Main Board prices via Tencent qt.gtimg.cn."""
    tc_to_code = {f"{ex}{sym}": c for c in codes if is_main_board_stock(c) for ex, sym in [parse_main_board_code(c)]}
    if not tc_to_code:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    keys = list(tc_to_code.keys())
    with requests.Session() as session:
        for i in range(0, len(keys), 50):
            url = f"http://qt.gtimg.cn/q={','.join(keys[i : i + 50])}"
            # CHANGED: a failed spot-check request prevents daily publication and cursor advancement.
            resp = session.get(url, timeout=8, headers={"User-Agent": CNINFO_HEADERS["User-Agent"]})
            resp.raise_for_status()
            out.update(_parse_tencent_lines(resp.content.decode("gbk", errors="replace"), tc_to_code))
    return out


class LakeManager:
    """Builds, resumes, updates, and catalogs the 1990-2026 PIT Parquet + DuckDB lake."""

    def __init__(self, lake_dir: Path = DEFAULT_LAKE_DIR) -> None:
        self.lake_dir = Path(lake_dir)
        self.lake_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir = self.lake_dir / "_staging"
        self.checkpoint = CheckpointStore(self.lake_dir / "ingest_checkpoint.sqlite")
        self.duckdb_path = self.lake_dir / "ashare_lake.duckdb"

    def _stage_path(self, stage: str, code: str) -> Path:
        return self.staging_dir / stage / f"{code}.parquet"

    def _write_calendar_guarded(self, dim_cal: pd.DataFrame) -> bool:
        """Persist ``dim_calendar.parquet`` unless it would truncate existing coverage.

        BaoStock occasionally returns a short (e.g. 10,000-row) calendar window; writing it
        over a full-history calendar destroys the PIT range used by CNINFO deferral.
        """
        path = self.lake_dir / "dim_calendar.parquet"
        if path.exists():
            try:
                existing_rows = int(len(pd.read_parquet(path, columns=["calendar_date"])))
            except Exception:
                existing_rows = 0
            if existing_rows and int(len(dim_cal)) < existing_rows:
                print(
                    f"Refusing to overwrite dim_calendar.parquet: new rows {len(dim_cal)} < existing {existing_rows}",
                    file=sys.stderr, flush=True,
                )
                return False
        _atomic_write_parquet(dim_cal, path)
        return True

    def _read_nonempty_stage_frames(
        self, stage: str, codes: Sequence[str], *, filters=None,
    ) -> List[pd.DataFrame]:  # CHANGED
        frames: List[pd.DataFrame] = []
        for c in codes:
            p = self._stage_path(stage, c)
            if p.exists():
                df = pd.read_parquet(p, filters=filters)  # CHANGED
                if not df.empty:
                    frames.append(df)
        return frames

    def _publish_partitioned_stage(
        self,
        stage: str,
        target_subdir: str,
        codes: Sequence[str],
        dedup_cols: Sequence[str],
        sort_cols: Sequence[str],
        only_years: Optional[set] = None,
    ) -> int:
        if only_years is not None and not only_years:  # CHANGED
            return 0
        filters = [("year", "in", sorted(only_years))] if only_years else None  # CHANGED
        frames = self._read_nonempty_stage_frames(stage, codes, filters=filters)
        if not frames:
            return 0
        if stage == "cninfo_events":
            full_df = _merge_cninfo_frames(frames).sort_values(list(sort_cols)).reset_index(drop=True)
        else:
            full_df = pd.concat(frames, ignore_index=True).drop_duplicates(list(dedup_cols), keep="last").sort_values(list(sort_cols)).reset_index(drop=True)
        target_root = self.lake_dir / target_subdir
        target_root.mkdir(parents=True, exist_ok=True)

        for yr, grp in full_df.groupby("year", sort=True):
            yr_int = int(yr)
            if only_years is not None and yr_int not in only_years:
                continue
            # CHANGED: retain published events even if their symbol or window is absent from staging.
            part_path = target_root / f"year={yr_int}" / "data.parquet"
            part = grp.drop(columns=["year"]).reset_index(drop=True)
            part = self._merge_published_partition(part_path, part, stage, only_years, dedup_cols, sort_cols)  # CHANGED
            if stage == "cninfo_events":  # CHANGED: explicit Arrow string schema (fixes live ConversionException)
                part, schema = _cninfo_publish_frame(part)
                _atomic_write_parquet(part, part_path, schema=schema)
            else:
                _atomic_write_parquet(part, part_path)
        return int(len(full_df))

    def _merge_published_partition(
        self, path: Path, part: pd.DataFrame, stage: str, only_years: Optional[set],
        dedup_cols: Sequence[str], sort_cols: Sequence[str],
    ) -> pd.DataFrame:  # CHANGED
        if not path.exists():
            return part
        if stage == "cninfo_events":
            return _merge_cninfo_frames([pd.read_parquet(path), part]).sort_values(list(sort_cols)).reset_index(drop=True)
        if only_years is not None:
            return self._concat_flat_frames([pd.read_parquet(path), part], dedup_cols, sort_cols, ())
        return part

    # CHANGED
    def _backfill_pending_cninfo_calendar(self, trading_dates: List[str]) -> None:
        for path in (self.lake_dir / "fact_cninfo_events").glob("year=*/*.parquet"):
            dates = pd.read_parquet(path, columns=["ts_precision", "effective_trade_date", "ann_date", "ann_ts"])
            pending = dates["ts_precision"].eq("PENDING_CALENDAR") & dates["effective_trade_date"].isna()
            updates = {}
            for row in dates.loc[pending, ["ann_date", "ann_ts"]].itertuples():
                precision, effective_date = _resolve_subday_effective_date(
                    row.ann_date, row.ann_ts[11:19], trading_dates
                )
                if effective_date is not None:
                    updates[row.Index] = (precision, effective_date)
            if updates:
                events = pd.read_parquet(path)
                cols = ["ts_precision", "effective_trade_date"]
                events.loc[list(updates), cols] = list(updates.values())
                _atomic_write_parquet(events, path)

    @staticmethod
    def _restore_all_na_dtypes(
        merged: pd.DataFrame, frames: List[pd.DataFrame], col_order: List[str]
    ) -> pd.DataFrame:
        for col in col_order:
            if not merged[col].isna().all():
                continue
            dtype = next((f[col].dtype for f in frames if col in f.columns), None)
            if dtype is not None:
                merged[col] = merged[col].astype(dtype)
        return merged

    @classmethod
    def _concat_flat_frames(
        cls,
        frames: List[pd.DataFrame],
        dedup_cols: Sequence[str],
        sort_cols: Sequence[str],
        empty_cols: Sequence[str],
    ) -> pd.DataFrame:
        if not frames:
            return pd.DataFrame(columns=list(empty_cols))
        col_order = list(dict.fromkeys(col for f in frames for col in f.columns))
        trimmed = [f for f in (df.dropna(axis=1, how="all") for df in frames) if not f.empty]
        if not trimmed:
            return pd.DataFrame(columns=list(empty_cols))
        merged = cls._restore_all_na_dtypes(
            pd.concat(trimmed, ignore_index=True).reindex(columns=col_order), frames, col_order
        )
        return (
            merged.drop_duplicates(list(dedup_cols), keep="last")
            .sort_values(list(sort_cols))
            .reset_index(drop=True)
        )

    def _publish_flat_stage(
        self,
        stage: str,
        target_name: str,
        codes: Sequence[str],
        dedup_cols: Sequence[str],
        sort_cols: Sequence[str],
        empty_cols: Sequence[str],
        *,
        append: bool = False,  # CHANGED
    ) -> int:
        frames = self._read_nonempty_stage_frames(stage, codes)
        target = self.lake_dir / target_name  # CHANGED
        if append and target.exists():
            if not frames:
                return 0
            frames.insert(0, pd.read_parquet(target))
        full_df = self._concat_flat_frames(frames, dedup_cols, sort_cols, empty_cols)
        _atomic_write_parquet(full_df, target)  # CHANGED
        return int(len(full_df))

    def register_duckdb_views(self) -> None:
        """Create or refresh SQL views in ashare_lake.duckdb over all Parquet tables."""
        with _open_duckdb(self.duckdb_path) as con:
            def _sql_path(p: Path) -> str:
                return p.resolve().as_posix().replace("'", "''")

            for tbl in ("dim_instrument", "dim_calendar", "dim_regime_limits", "fact_corp_actions", "fact_financials_pit"):
                p = self.lake_dir / f"{tbl}.parquet"
                if p.exists():
                    con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{_sql_path(p)}')")

            for part_tbl in ("fact_daily_bfq", "fact_cninfo_events"):
                part_dir = self.lake_dir / part_tbl
                if part_dir.exists() and list(part_dir.glob("year=*/*.parquet")):
                    glob_pat = _sql_path(part_dir / "year=*" / "*.parquet")
                    con.execute(
                        f"CREATE OR REPLACE VIEW {part_tbl} AS "
                        f"SELECT * FROM read_parquet('{glob_pat}', hive_partitioning=true, union_by_name=true)"  # CHANGED
                    )

    def _run_stage(
        self,
        code: str,
        stage: str,
        force: bool,
        loader_fn,
        *,
        mode: str = "full",
        max_pages: Optional[int] = None,
    ) -> Tuple[Optional[pd.DataFrame], int, int, Optional[str]]:
        stage_file = self._stage_path(stage, code)
        if not force and self.checkpoint.is_done(code, stage, mode=mode, max_pages=max_pages) and stage_file.exists():
            return None, 0, 1, None
        pending: Dict[str, List[Tuple[int, int, int, str]]] = {}
        if stage == "financials_pit":  # CHANGED: defer quarter marks until the parquet write succeeds
            _ACTIVE_FINANCIALS_CTX.state = (self.checkpoint, self.staging_dir / stage, _today_bjt(), pending)
        try:
            df = loader_fn()
            if stage == "cninfo_events" and stage_file.exists():  # CHANGED
                previous = pd.read_parquet(stage_file)
                if not previous.empty:
                    df = _merge_cninfo_frames([previous, df])
            _atomic_write_parquet(df, stage_file)
            if stage == "financials_pit" and pending.get(code):  # CHANGED
                self.checkpoint.mark_financials_quarters(code, pending[code])
            self.checkpoint.mark_task(code, stage, "DONE", len(df), mode=mode, max_pages=max_pages)
            return df, 1, 0, None
        except Exception as exc:
            self.checkpoint.mark_task(code, stage, "FAILED", 0, str(exc), mode=mode, max_pages=max_pages)
            return None, 0, 0, f"{code}:{stage}:{exc}"
        finally:
            if stage == "financials_pit":
                _ACTIVE_FINANCIALS_CTX.state = None

    def _process_symbol_stages(
        self,
        inst: pd.Series,
        end_dt: str,
        mode: str,
        force: bool,
        phase: str,  # CHANGED
        only_daily: bool = False,  # CHANGED
    ) -> Tuple[int, int, List[str]]:
        code = str(inst["code"])
        ipo_date = str(inst["ipo_date"] or LAKE_START_DATE)
        out_date = str(inst["out_date"] or "")
        if phase == "enrich":  # CHANGED
            _, executed, skipped, error = self._run_stage(
                code, "financials_pit", force,
                lambda: _fetch_symbol_financials_pit(code, ipo_date, out_date, end_dt), mode=mode,
            )
            return executed, skipped, [error] if error else []

        corp_df, ex1, sk1 = None, 0, 0  # CHANGED
        if not only_daily:  # CHANGED
            corp_df, ex1, sk1, err1 = self._run_stage(
                code, "corp_actions", force, lambda: _fetch_symbol_corp_actions(code, ipo_date, out_date, end_dt), mode=mode
            )
            if err1:
                return ex1, sk1, [err1]

        def _load_bfq() -> pd.DataFrame:
            return _load_core_bfq(code, ipo_date, out_date, end_dt, self._stage_path("corp_actions", code), corp_df)  # CHANGED

        _, ex2, sk2, err2 = self._run_stage(code, "daily_bfq", force, _load_bfq, mode=DAILY_ONLY_MODE if only_daily else mode)  # CHANGED
        return ex1 + ex2, sk1 + sk2, [err2] if err2 else []  # CHANGED

    def _publish_corp_actions(self, all_codes: Sequence[str], *, append: bool = False) -> int:  # CHANGED
        return self._publish_flat_stage(
            "corp_actions", "fact_corp_actions.parquet", all_codes, ["code", "ex_date"], ["code", "ex_date"],
            ["code", "ex_date", "exchange", "cash_div_per_share", "bonus_shares_per_share", "transfer_shares_per_share", "fore_adjust_factor", "back_adjust_factor", "adjust_factor", "record_date", "plan_announce_date", "stock_market_date"],
            append=append,
        )

    def _publish_financials(self, all_codes: Sequence[str], *, append: bool = False) -> int:  # CHANGED
        return self._publish_flat_stage(
            "financials_pit", "fact_financials_pit.parquet", all_codes, ["code", "pub_date", "stat_date"], ["code", "pub_date", "stat_date"],
            ["code", "pub_date", "stat_date", "roe_avg", "np_margin", "gp_margin", "net_profit", "eps_ttm", "mb_revenue", "total_share", "liqa_share"],
            append=append,
        )

    # CHANGED
    def _build_symbol_stages(
        self, dim_inst: pd.DataFrame, end_dt: str, mode: str, force: bool,
        phase: str, *, previously_processed: int = 0, only_daily: bool = False,  # CHANGED
    ) -> Tuple[int, int, List[str]]:
        tasks_executed, tasks_skipped, failed_tasks = 0, 0, []
        total = len(dim_inst)
        print(f"Lake {mode}/{phase}: processing {total} symbols", file=sys.stderr, flush=True)
        for completed, (_, inst) in enumerate(dim_inst.iterrows(), start=1):
            executed, skipped, errors = self._process_symbol_stages(inst, end_dt, mode, force, phase, only_daily)  # CHANGED
            tasks_executed += executed
            tasks_skipped += skipped
            failed_tasks.extend(errors)
            if (previously_processed + completed) % BAOSTOCK_RELOGIN_INTERVAL == 0:  # CHANGED
                _refresh_baostock()  # CHANGED
            if completed % 25 == 0 or completed == total:
                print(f"Lake {mode}/{phase}: processed {completed}/{total} symbols", file=sys.stderr, flush=True)
        return tasks_executed, tasks_skipped, failed_tasks

    # CHANGED
    def _pending_core_jobs(
        self, dim_inst: pd.DataFrame, end_dt: str, mode: str, force: bool,
        stages: Tuple[str, ...],
    ) -> Tuple[List[Tuple[str, str, str, str, Tuple[str, ...]]], int]:
        jobs = []
        skipped = 0
        for inst in dim_inst.itertuples(index=False):
            pending = tuple(
                stage for stage in stages
                if force or not self._stage_path(stage, inst.code).exists()
                or not self.checkpoint.is_done(inst.code, stage, mode=mode)
            )
            skipped += len(stages) - len(pending)
            if pending:
                jobs.append((inst.code, inst.ipo_date or LAKE_START_DATE, inst.out_date or "", end_dt, pending))
        return jobs, skipped

    # CHANGED
    def _checkpoint_core_job(
        self, code: str, results: List[Tuple[str, int, Optional[str]]], mode: str,
    ) -> Tuple[int, List[str]]:
        executed, errors = 0, []
        for stage, rows, error in results:
            status = "DONE" if error is None else "FAILED"
            self.checkpoint.mark_task(code, stage, status, rows, error or "", mode=mode)
            if error is None:
                executed += 1
            else:
                errors.append(f"{code}:{stage}:{error}")
                print(f"Lake {mode}/core: FAILED {errors[-1]}", file=sys.stderr, flush=True)
        return executed, errors

    # CHANGED
    def _build_core_parallel(
        self, dim_inst: pd.DataFrame, end_dt: str, mode: str, force: bool,
        workers: int, only_daily: bool,
    ) -> Tuple[int, int, List[str]]:
        stages = ("daily_bfq",) if only_daily else ("corp_actions", "daily_bfq")
        checkpoint_mode = DAILY_ONLY_MODE if only_daily else mode
        jobs, skipped = self._pending_core_jobs(dim_inst, end_dt, checkpoint_mode, force, stages)
        executed, errors = 0, []
        total = len(jobs)
        print(f"Lake {mode}/core: processing {total} pending symbols ({len(dim_inst) - total} cached)", file=sys.stderr, flush=True)
        if not jobs:
            return 0, skipped, []

        with ProcessPoolExecutor(
            max_workers=min(workers, total), mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_baostock_worker,
        ) as pool:
            futures = {pool.submit(_fetch_core_job, self.staging_dir, *job): job[0] for job in jobs}
            for completed, future in enumerate(as_completed(futures), start=1):
                count, failures = self._checkpoint_core_job(futures[future], future.result(), checkpoint_mode)
                executed += count
                errors.extend(failures)
                if completed % 25 == 0 or completed == total:
                    print(f"Lake {mode}/core: processed {completed}/{total} pending symbols", file=sys.stderr, flush=True)
        return executed, skipped, errors

    def _map_cninfo(
        self, codes: Sequence[str], workers: int, fetch, *, breaker: Optional[_CninfoCircuitBreaker] = None
    ):  # CHANGED
        if not codes:
            return []
        worker_count = min(len(codes), max(1, min(8, workers)))
        # A session lives for a worker's entire batch and is closed on that worker.
        def fetch_batch(batch: Sequence[str]):
            out = []
            with requests.Session() as session:
                session.headers.update(CNINFO_HEADERS)
                for code in batch:
                    if breaker is not None and breaker.is_tripped():
                        break
                    out.append(fetch(session, code))
            return out

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            batches = [codes[index::worker_count] for index in range(worker_count)]
            return [result for batch in pool.map(fetch_batch, batches) for result in batch]

    def _build_cninfo(
        self, codes: Sequence[str], trading_dates: List[str], mode: str, force: bool,
        max_pages: Optional[int], workers: int,
    ) -> Tuple[int, int, List[str]]:  # CHANGED
        pending = [
            code for code in codes
            if force or not self._stage_path("cninfo_events", code).exists()
            or not self.checkpoint.is_done(code, "cninfo_events", mode=mode, max_pages=max_pages)
        ]
        if pending:
            with requests.Session() as session:
                session.headers.update(CNINFO_HEADERS)
                _preload_cninfo_org_ids(session, self.checkpoint)

        def fetch(session: requests.Session, code: str):
            _, executed, _, error = self._run_stage(
                code, "cninfo_events", True,
                lambda: _fetch_symbol_cninfo_events(session, code, self.checkpoint, trading_dates, max_pages=max_pages),
                mode=mode, max_pages=max_pages,
            )
            return executed, error

        results = self._map_cninfo(pending, workers, fetch)
        return sum(count for count, _ in results), len(codes) - len(pending), [err for _, err in results if err]

    def build(
        self,
        *,
        mode: str = "smoke",
        codes: Optional[Sequence[str]] = None,
        end_date: Optional[str] = None,
        force: bool = False,
        max_cninfo_pages: Optional[int] = None,
        skip_cninfo: bool = False,
        phase: str = "full",  # CHANGED
        cninfo_workers: int = DEFAULT_CNINFO_WORKERS,
        baostock_workers: int = 1, only_daily: bool = False,  # CHANGED
    ) -> BuildStats:
        """Execute a checkpoint-resumable smoke or full build of the PIT lake."""
        phase = _resolve_build_phase(phase, only_daily, baostock_workers)  # CHANGED
        t0 = time.perf_counter()
        run_id = self.checkpoint.start_run(mode)
        end_dt = end_date or _today_bjt()
        target_codes = list(codes) if codes is not None else (list(SMOKE_CODES) if mode == "smoke" else None)
        if mode == "smoke" and max_cninfo_pages is None:
            max_cninfo_pages = 5

        with ExitStack() as sessions:  # CHANGED
            sessions.enter_context(_baostock_session())  # CHANGED
            dim_inst = fetch_dim_instrument(codes_filter=target_codes)
            _atomic_write_parquet(dim_inst, self.lake_dir / "dim_instrument.parquet")
            dim_cal = _extend_calendar_forward(
                fetch_dim_calendar(start_date=LAKE_START_DATE, end_date=end_dt), end_dt
            )
            self._write_calendar_guarded(dim_cal)  # CHANGED
            _atomic_write_parquet(build_dim_regime_limits(), self.lake_dir / "dim_regime_limits.parquet")
            trading_dates = dim_cal.loc[dim_cal["is_trading_day"] == 1, "calendar_date"].tolist()  # CHANGED
            if baostock_workers > 1 and phase != "enrich":  # CHANGED
                sessions.close()  # CHANGED
            bfq_rows, corp_rows, fin_rows, tasks_executed, tasks_skipped, failed_tasks = self._build_baostock_phases(
                dim_inst, dim_cal, end_dt, mode, force, phase, baostock_workers, only_daily,  # CHANGED
            )
        cn_rows, executed, skipped, errors = self._publish_build_cninfo(  # CHANGED
            dim_inst["code"].tolist(), trading_dates, mode, force, max_cninfo_pages,
            cninfo_workers, phase, skip_cninfo,
        )
        failed_tasks.extend(errors)
        stats = BuildStats(
            mode=mode, lake_dir=str(self.lake_dir), elapsed_seconds=round(time.perf_counter() - t0, 3),
            instruments_count=int(len(dim_inst)), calendar_rows=int(len(dim_cal)),
            daily_bfq_rows=bfq_rows, corp_actions_rows=corp_rows, financials_pit_rows=fin_rows,
            cninfo_events_rows=cn_rows, tasks_executed=tasks_executed + executed,  # CHANGED
            tasks_skipped_cached=tasks_skipped + skipped, failed_tasks=failed_tasks,
        )
        self._finish_build(run_id, stats, phase, end_dt, skip_cninfo)  # CHANGED
        return stats

    def _finish_build(self, run_id: int, stats: BuildStats, phase: str, end_dt: str, skip_cninfo: bool) -> None:  # CHANGED
        if phase == "full" and not stats.failed_tasks and not skip_cninfo:
            cursor = self.checkpoint.get_meta("last_build_end_date") or ""
            self.checkpoint.set_meta("last_build_end_date", max(end_dt, cursor))
        status = "COMPLETED_WITH_WARNINGS" if stats.failed_tasks else "COMPLETED"
        self.checkpoint.finish_run(run_id, status, stats.__dict__)

    def _publish_build_cninfo(
        self, codes: List[str], trading_dates: List[str], mode: str, force: bool,
        max_pages: Optional[int], workers: int, phase: str, skip_cninfo: bool,
    ) -> Tuple[int, int, int, List[str]]:  # CHANGED
        if phase == "core":
            return 0, 0, 0, []
        rows = executed = skipped = 0
        errors: List[str] = []
        if not skip_cninfo:
            executed, skipped, errors = self._build_cninfo(codes, trading_dates, mode, force, max_pages, workers)
            rows = self._publish_partitioned_stage(
                "cninfo_events", "fact_cninfo_events", codes,
                ["code", "announcement_id"], ["ann_date", "code", "announcement_id"],
            )
        self._backfill_pending_cninfo_calendar(trading_dates)
        self.register_duckdb_views()
        return rows, executed, skipped, errors

    def _build_baostock_phases(
        self, dim_inst: pd.DataFrame, dim_cal: pd.DataFrame, end_dt: str,
        mode: str, force: bool, phase: str, baostock_workers: int = 1, only_daily: bool = False,  # CHANGED
    ) -> Tuple[int, int, int, int, int, List[str]]:  # CHANGED
        all_codes = dim_inst["code"].tolist()
        bfq_rows = corp_rows = fin_rows = executed = skipped = 0
        errors: List[str] = []
        if phase != "enrich":
            if baostock_workers > 1:  # CHANGED
                executed, skipped, errors = self._build_core_parallel(dim_inst, end_dt, mode, force, baostock_workers, only_daily)  # CHANGED
            else:  # CHANGED
                executed, skipped, errors = self._build_symbol_stages(dim_inst, end_dt, mode, force, "core", only_daily=only_daily)  # CHANGED
            if not only_daily:  # CHANGED
                corp_rows = self._publish_corp_actions(all_codes)
            bfq_rows = self._publish_partitioned_stage(
                "daily_bfq", "fact_daily_bfq", all_codes, ["code", "trade_date"], ["trade_date", "code"],
            )
        _atomic_write_parquet(dim_cal, self.lake_dir / "dim_calendar.parquet")
        # Expose the price and volume views before starting the slower enrich phase.
        self.register_duckdb_views()
        if phase != "core":
            core_was_parallel = phase == "full" and baostock_workers > 1  # CHANGED
            with _baostock_session() if core_was_parallel else nullcontext():  # CHANGED
                fin_executed, fin_skipped, fin_errors = self._build_symbol_stages(
                    dim_inst, end_dt, mode, force, "enrich",
                    previously_processed=len(dim_inst) if phase == "full" and not core_was_parallel else 0,  # CHANGED
                )
            executed += fin_executed
            skipped += fin_skipped
            errors.extend(fin_errors)
            fin_rows = self._publish_financials(all_codes)
        return bfq_rows, corp_rows, fin_rows, executed, skipped, errors

    def _check_one_spot_code(
        self, code: str, df_sym: pd.DataFrame, spot: Dict[str, Dict[str, Any]], end_dt: str, max_diff_pct: float
    ) -> None:
        if code not in spot:
            return
        latest = df_sym.sort_values("trade_date").iloc[-1]
        if str(latest["trade_date"]) != end_dt:
            return
        bs_close, tc_price = float(latest["close"] or 0.0), float(spot[code]["price"] or 0.0)
        if bs_close > 0 and tc_price > 0 and abs(bs_close - tc_price) / tc_price > max_diff_pct:
            raise RuntimeError(f"Tencent spot-check mismatch for {code} on {end_dt}: bs={bs_close}, tc={tc_price}")

    def _validate_tencent_spot_check(
        self, staged_updates: Dict[str, pd.DataFrame], end_dt: str, sample_size: int, max_diff_pct: float
    ) -> None:
        if not staged_updates or end_dt != _today_bjt():
            return
        sample_codes = sorted(staged_updates.keys())[:sample_size]
        spot = fetch_tencent_spot_quotes(sample_codes)
        for code in sample_codes:
            self._check_one_spot_code(code, staged_updates[code], spot, end_dt, max_diff_pct)

    def _commit_daily_bfq_updates(self, staged_updates: Dict[str, pd.DataFrame]) -> None:
        for code, inc_df in staged_updates.items():
            stage_file = self._stage_path("daily_bfq", code)
            if stage_file.exists():
                merged = pd.concat([pd.read_parquet(stage_file), inc_df], ignore_index=True)
                merged = merged.drop_duplicates(["code", "trade_date"], keep="last").sort_values("trade_date").reset_index(drop=True)
            else:
                merged = inc_df
            _atomic_write_parquet(merged, stage_file)

    def _sync_daily_cninfo(
        self, active_codes: List[str], start_dt: str, end_dt: str, trading_dates: List[str], workers: int,
    ) -> Tuple[set, List[str], List[str]]:  # CHANGED
        se_date = f"{start_dt}~{end_dt}"
        if not active_codes:
            return set(), [], []
        breaker = _CninfoCircuitBreaker(CNINFO_CIRCUIT_BREAKER_THRESHOLD)

        # An injected symbol-level fetcher (tests / callers) keeps the legacy per-symbol path.
        if _fetch_symbol_cninfo_events is not _ORIGINAL_FETCH_SYMBOL_CNINFO:
            return self._sync_daily_cninfo_per_symbol(
                active_codes, se_date, trading_dates, workers, breaker,
            )
        return self._sync_daily_cninfo_market_wide(
            active_codes, se_date, trading_dates, breaker,
        )

    def _sync_daily_cninfo_market_wide(
        self, active_codes: List[str], se_date: str, trading_dates: List[str], breaker: _CninfoCircuitBreaker,
    ) -> Tuple[set, List[str], List[str]]:
        """Market-wide date-range hisAnnouncement/query (sequential, throttled, no 403 stampede)."""
        years: set = set()
        errors: List[str] = []
        warnings: List[str] = []
        exchanges = sorted({
            _CNINFO_COLUMN[parse_main_board_code(code)[0]]
            for code in active_codes if is_main_board_stock(code)
        }) or ["sse", "szse"]
        now_seen = _now_iso_bjt()
        with requests.Session() as session:
            session.headers.update(CNINFO_HEADERS)
            _preload_cninfo_org_ids(session, self.checkpoint)
            for column in exchanges:
                if breaker.is_tripped():
                    break
                try:
                    df = _fetch_market_cninfo_events(
                        session, trading_dates, se_date, exchanges=[column],
                        max_pages=DEFAULT_CNINFO_MAX_PAGES, now_seen=now_seen, breaker=breaker,
                    )
                    breaker.record_success()
                except CninfoRateLimitError as exc:
                    if breaker.record_rate_limit(str(exc)):
                        print(
                            f"CNINFO circuit breaker tripped after {breaker.threshold} consecutive rate-limit responses: {exc}",
                            file=sys.stderr, flush=True,
                        )
                    warnings.append(f"cninfo_daily:{column}:cninfo_rate_limit:{exc}")
                    continue
                except Exception as exc:
                    errors.append(f"cninfo_daily:{column}:{exc}")
                    continue
                if df.empty:
                    continue
                for code, grp in df.groupby("code", sort=True):
                    grp = grp.reset_index(drop=True)
                    stage_file = self._stage_path("cninfo_events", str(code))
                    merged = (
                        _merge_cninfo_frames([pd.read_parquet(stage_file), grp]) if stage_file.exists() else grp
                    )
                    _atomic_write_parquet(merged, stage_file)
                    years.update(int(year) for year in grp["year"].unique())
        if breaker.is_tripped():
            warnings.append(
                f"CNINFO circuit breaker tripped ({breaker.threshold} consecutive HTTP 403/429); "
                f"remaining exchanges skipped for {se_date}"
            )
        return years, errors, warnings

    def _sync_daily_cninfo_per_symbol(
        self, active_codes: List[str], se_date: str, trading_dates: List[str], workers: int,
        breaker: _CninfoCircuitBreaker,
    ) -> Tuple[set, List[str], List[str]]:
        with requests.Session() as session:
            session.headers.update(CNINFO_HEADERS)
            _preload_cninfo_org_ids(session, self.checkpoint)

        def fetch(session: requests.Session, code: str):
            if breaker.is_tripped():
                return set(), None, None
            try:
                inc = _fetch_symbol_cninfo_events(
                    session, code, self.checkpoint, trading_dates, is_forward=True, se_date=se_date,
                )
                breaker.record_success()
                if inc.empty:
                    return set(), None, None
                stage_file = self._stage_path("cninfo_events", code)
                merged = _merge_cninfo_frames([pd.read_parquet(stage_file), inc]) if stage_file.exists() else inc
                _atomic_write_parquet(merged, stage_file)
                return set(int(year) for year in inc["year"].unique()), None, None
            except CninfoRateLimitError as exc:
                if breaker.record_rate_limit(str(exc)):
                    print(
                        f"CNINFO circuit breaker tripped after {breaker.threshold} consecutive rate-limit responses: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                return set(), None, f"{code}:cninfo_rate_limit:{exc}"
            except Exception as exc:
                return set(), f"{code}:cninfo_daily:{exc}", None

        years, errors, warnings = set(), [], []
        for affected, error, warning in self._map_cninfo(active_codes, workers, fetch, breaker=breaker):
            years.update(affected)
            if error:
                errors.append(error)
            if warning:
                warnings.append(warning)
        if breaker.is_tripped():
            warnings.append(
                f"CNINFO circuit breaker tripped ({breaker.threshold} consecutive HTTP 403/429); "
                f"skipped remaining symbols for {se_date}"
            )
        return years, errors, warnings

    def _resolve_daily_start(self, end_dt: str) -> str:
        last_daily = self.checkpoint.get_meta("last_daily_date")  # CHANGED
        if last_daily:
            return (date.fromisoformat(last_daily) + timedelta(days=1)).isoformat()
        initial_start = self.checkpoint.get_meta("daily_initial_start_date")
        if initial_start:
            return initial_start
        legacy_end = self.checkpoint.get_meta("last_build_end_date")  # CHANGED
        legacy_start = (date.fromisoformat(legacy_end) + timedelta(days=1)).isoformat() if legacy_end else end_dt
        last_bar = None
        if self.duckdb_path.exists():
            try:
                with _open_duckdb(self.duckdb_path, read_only=True) as con:
                    if con.execute("SELECT 1 FROM information_schema.views WHERE table_name = 'fact_daily_bfq'").fetchone():
                        last_bar = con.execute("SELECT MAX(trade_date) FROM fact_daily_bfq").fetchone()[0]
            except Exception as exc:  # CHANGED: never fail the daily run on a DuckDB lock/read error
                print(f"DuckDB last-bar probe failed ({exc}); falling back to checkpoint window", file=sys.stderr, flush=True)
        # Freeze the initial window so a partial publish cannot advance it on retry.
        start_dt = min(legacy_start, end_dt, str(last_bar or end_dt))  # CHANGED
        self.checkpoint.set_meta("daily_initial_start_date", start_dt)
        return start_dt

    def _prior_stage_close_map(self, codes: Sequence[str], start_dt: str) -> Dict[str, float]:
        """ONE DuckDB pass over the staged daily bars -> {code: last close before start_dt}.

        The old per-symbol version re-globbed every staging parquet inside the symbol loop
        (O(N^2) ~9M file reads on a full lake). Grouping by code makes the daily update a
        single scan plus O(1) lookups.
        """
        wanted = {str(c) for c in codes if self._stage_path("daily_bfq", str(c)).exists()}
        if not wanted:
            return {}
        stage_glob = (self.staging_dir / "daily_bfq" / "*.parquet").resolve().as_posix().replace("'", "''")
        con = duckdb.connect(":memory:")
        try:
            rows = con.execute(
                f"SELECT code, arg_max(close, trade_date) FROM read_parquet('{stage_glob}', union_by_name=true) "
                "WHERE trade_date < ? GROUP BY code",
                [start_dt],
            ).fetchall()
        except Exception:
            return {}
        finally:
            con.close()
        out: Dict[str, float] = {}
        for code, val in rows:
            if str(code) in wanted and val is not None and pd.notna(val) and float(val) > 0:
                out[str(code)] = float(val)
        return out

    def _prior_stage_close(self, code: str, start_dt: str) -> Optional[float]:
        """Standalone single-symbol lookup (kept for callers outside the batch loop)."""
        return self._prior_stage_close_map([code], start_dt).get(str(code))

    def _collect_daily_bfq(
        self, active_codes: List[str], start_dt: str, end_dt: str
    ) -> Tuple[Dict[str, pd.DataFrame], set, List[str]]:
        staged, years, errors = {}, set(), []
        if start_dt > end_dt:
            return staged, years, errors
        # One batch scan for every symbol's prior close (never per symbol).
        prior_closes = self._prior_stage_close_map(active_codes, start_dt)
        for idx, code in enumerate(active_codes):
            if idx > 0 and idx % BAOSTOCK_RELOGIN_INTERVAL == 0:
                _refresh_baostock()
            try:
                corp_path = self._stage_path("corp_actions", code)
                corp_df = pd.read_parquet(corp_path) if corp_path.exists() else pd.DataFrame()
                prior_close = prior_closes.get(str(code))
                inc_df = _fetch_symbol_daily_bfq(code, start_dt, end_dt, corp_df, initial_prev_close=prior_close)
                if not inc_df.empty:
                    staged[code] = inc_df
                    years.update(int(y) for y in inc_df["year"].unique())
            except Exception as exc:
                errors.append(f"{code}:daily:{exc}")
        return staged, years, errors

    def _sync_daily_flat_stage(
        self, active: pd.DataFrame, start_dt: str, end_dt: str, stage: str, fetch, keys: List[str],
    ) -> List[str]:  # CHANGED
        errors = []
        pending: Dict[str, List[Tuple[int, int, int, str]]] = {}
        if stage == "financials_pit":
            _ACTIVE_FINANCIALS_CTX.state = (self.checkpoint, self.staging_dir / stage, end_dt, pending)
        try:
            for idx, inst in enumerate(active.itertuples(index=False)):
                if idx > 0 and idx % BAOSTOCK_RELOGIN_INTERVAL == 0:
                    _refresh_baostock()
                try:
                    inc = fetch(inst.code, inst.ipo_date or LAKE_START_DATE, "", end_dt, start_date=start_dt)
                    if inc.empty:
                        continue
                    path = self._stage_path(stage, inst.code)
                    frames = [pd.read_parquet(path), inc] if path.exists() else [inc]
                    _atomic_write_parquet(self._concat_flat_frames(frames, keys, keys, inc.columns), path)
                    if stage == "financials_pit" and pending.get(inst.code):
                        # Persist quarter marks only after the staging write succeeded.
                        self.checkpoint.mark_financials_quarters(inst.code, pending.pop(inst.code))
                except Exception as exc:
                    errors.append(f"{inst.code}:{stage}_daily:{exc}")
        finally:
            if stage == "financials_pit":
                _ACTIVE_FINANCIALS_CTX.state = None
        return errors

    def _collect_daily_market_data(
        self, active: pd.DataFrame, start_dt: str, end_dt: str, spot_check_sample: int, spot_check_max_diff_pct: float,
    ) -> Tuple[Dict[str, pd.DataFrame], set, List[str], bool]:  # CHANGED
        failed = self._sync_daily_flat_stage(
            active, start_dt, end_dt, "corp_actions", _fetch_symbol_corp_actions, ["code", "ex_date"],
        )
        staged, years, bar_errors = self._collect_daily_bfq(active["code"].tolist(), start_dt, end_dt)
        failed.extend(bar_errors)
        bars_ready = any(frame["trade_date"].eq(end_dt).any() for frame in staged.values())
        if not bars_ready:
            failed.append(f"No BaoStock daily bars available for {end_dt}")
            return {}, set(), failed, False
        self._validate_tencent_spot_check(staged, end_dt, spot_check_sample, spot_check_max_diff_pct)
        self._commit_daily_bfq_updates(staged)
        failed.extend(self._sync_daily_flat_stage(
            active, start_dt, end_dt, "financials_pit", _fetch_symbol_financials_pit,
            ["code", "pub_date", "stat_date"],
        ))
        return staged, years, failed, True

    def daily_update(
        self, *, end_date: Optional[str] = None, spot_check_sample: int = 10, spot_check_max_diff_pct: float = 0.02,
        cninfo_workers: int = DEFAULT_CNINFO_WORKERS,  # CHANGED
    ) -> BuildStats:
        """Incremental EOD append with row-count check and Tencent qt.gtimg.cn spot-check."""
        run_id = self.checkpoint.start_run("daily")
        try:  # CHANGED
            return self._run_daily_update(
                run_id, end_date or _today_bjt(), spot_check_sample, spot_check_max_diff_pct, cninfo_workers,
            )
        except Exception as exc:
            self.checkpoint.finish_run(run_id, "FAILED", {"error": str(exc)})
            raise

    def _refresh_daily_instruments(self, dim_inst_path: Path) -> pd.DataFrame:
        dim_inst = pd.read_parquet(dim_inst_path)
        if not _BAOSTOCK_SESSION_ACTIVE and fetch_dim_instrument is _ORIGINAL_FETCH_DIM_INSTRUMENT:
            return dim_inst
        try:
            refreshed = fetch_dim_instrument()
            if not refreshed.empty:
                _atomic_write_parquet(refreshed, dim_inst_path)
                return refreshed
        except Exception as exc:
            print(f"dim_instrument refresh failed ({exc}); using cached {dim_inst_path.name}", file=sys.stderr, flush=True)
        return dim_inst

    def _publish_daily_outputs(
        self,
        active_codes: List[str],
        all_codes: List[str],
        start_dt: str,
        end_dt: str,
        trading_dates: List[str],
        affected_years: set,
        cninfo_workers: int,
    ) -> Tuple[int, int, int, int, List[str], List[str]]:
        cn_years, cn_errs, cn_warnings = self._sync_daily_cninfo(
            active_codes, start_dt, end_dt, trading_dates, cninfo_workers,
        )
        bfq_rows = self._publish_partitioned_stage(
            "daily_bfq", "fact_daily_bfq", all_codes, ["code", "trade_date"], ["trade_date", "code"], only_years=affected_years,
        )
        cn_rows = self._publish_partitioned_stage(
            "cninfo_events", "fact_cninfo_events", all_codes, ["code", "announcement_id"], ["ann_date", "code", "announcement_id"], only_years=cn_years,
        )
        corp_rows = self._publish_corp_actions(all_codes, append=True)
        fin_rows = self._publish_financials(all_codes, append=True)
        return bfq_rows, corp_rows, fin_rows, cn_rows, cn_errs, cn_warnings

    def _collect_daily_in_session(
        self,
        dim_inst_path: Path,
        requested_end: str,
        spot_check_sample: int,
        spot_check_max_diff_pct: float,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], str, str, Dict[str, pd.DataFrame], set, List[str], bool]:
        with _baostock_session():
            dim_inst = self._refresh_daily_instruments(dim_inst_path)
            dim_cal = _extend_calendar_forward(
                fetch_dim_calendar(start_date=LAKE_START_DATE, end_date=requested_end), requested_end
            )
            # Keep the projected tail in trading_dates so post-close/DATE_ONLY CNINFO events on
            # the latest session resolve to the next session instead of PENDING_CALENDAR.
            trading_dates = dim_cal.loc[dim_cal["is_trading_day"].eq(1), "calendar_date"].tolist()
            active = dim_inst.loc[dim_inst["status"] == 1]
            end_dt = max((d for d in trading_dates if d <= requested_end), default="")
            start_dt = self._resolve_daily_start(end_dt) if end_dt else requested_end
            staged, affected_years, failed, bars_ready = {}, set(), [], False
            if end_dt and start_dt <= end_dt:
                staged, affected_years, failed, bars_ready = self._collect_daily_market_data(
                    active, start_dt, end_dt, spot_check_sample, spot_check_max_diff_pct,
                )
        return dim_inst, dim_cal, trading_dates, start_dt, end_dt, staged, affected_years, failed, bars_ready

    def _run_daily_update(
        self, run_id: int, requested_end: str, spot_check_sample: int, spot_check_max_diff_pct: float,
        cninfo_workers: int,
    ) -> BuildStats:  # CHANGED
        t0 = time.perf_counter()
        dim_inst_path = self.lake_dir / "dim_instrument.parquet"
        if not dim_inst_path.exists():
            raise RuntimeError("Cannot run --daily before initial lake build (dim_instrument.parquet missing)")

        dim_inst, dim_cal, trading_dates, start_dt, end_dt, staged, affected_years, failed, bars_ready = (
            self._collect_daily_in_session(dim_inst_path, requested_end, spot_check_sample, spot_check_max_diff_pct)
        )
        active_codes = dim_inst.loc[dim_inst["status"] == 1, "code"].tolist()
        bfq_rows = corp_rows = fin_rows = cn_rows = 0
        cn_warnings: List[str] = []
        if bars_ready:
            bfq_rows, corp_rows, fin_rows, cn_rows, cn_errs, cn_warnings = self._publish_daily_outputs(
                active_codes, dim_inst["code"].tolist(), start_dt, end_dt, trading_dates, affected_years, cninfo_workers,
            )
            failed.extend(cn_errs)
        self._write_calendar_guarded(dim_cal)  # CHANGED
        self._backfill_pending_cninfo_calendar(trading_dates)
        self.register_duckdb_views()

        stats = BuildStats(
            mode="daily", lake_dir=str(self.lake_dir), elapsed_seconds=round(time.perf_counter() - t0, 3),
            instruments_count=int(len(dim_inst)), calendar_rows=int(len(dim_cal)),
            daily_bfq_rows=bfq_rows, corp_actions_rows=corp_rows, financials_pit_rows=fin_rows,
            cninfo_events_rows=cn_rows, tasks_executed=len(staged), tasks_skipped_cached=0, failed_tasks=failed,
            cninfo_status="degraded" if (cn_warnings or any("cninfo" in f.lower() for f in failed)) else "ok",
            cninfo_warnings=cn_warnings,
        )
        run_status = "COMPLETED" if not (failed or cn_warnings) else "COMPLETED_WITH_WARNINGS"
        self.checkpoint.finish_run(run_id, run_status, stats.__dict__)
        if not failed and bars_ready:
            self.checkpoint.set_meta_values({
                "last_build_end_date": end_dt, "last_daily_date": end_dt, "last_daily_at": _now_iso_bjt(),
            })
        return stats

    def update_daily(
        self, *, end_date: Optional[str] = None, spot_check_sample: int = 10, spot_check_max_diff_pct: float = 0.02
    ) -> BuildStats:
        """Alias for daily_update() to match unified scheduler incremental lake sync interface."""
        return self.daily_update(
            end_date=end_date,
            spot_check_sample=spot_check_sample,
            spot_check_max_diff_pct=spot_check_max_diff_pct,
        )
