"""Regression tests for Scope B: lake daily_update CNINFO 403 circuit breaker,
dim_instrument refresh, financials_pit quarter checkpointing, periodic BaoStock
session refresh, and universe ST 10% regime switch.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import List

import duckdb
import pandas as pd
import pytest
import requests

import tapelock.lake as lake_mod
from tapelock.lake import BAOSTOCK_RELOGIN_INTERVAL, LakeManager
from tapelock.rules import ST_TEN_PCT_EFFECTIVE_DATE
from tapelock.universe import compute_main_board_regime_series

_CNINFO_COLS = [
    "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
    "effective_trade_date", "first_seen_ts", "title", "adjunct_url", "year",
]


def _make_instruments(codes: List[str]) -> pd.DataFrame:
    rows = [
        {
            "code": c, "exchange": c.split(".")[0], "symbol": c.split(".")[1],
            "code_name": f"Stock {c}", "ipo_date": "2020-01-01", "out_date": "",
            "stock_type": "1", "status": 1,
        }
        for c in codes
    ]
    return pd.DataFrame(rows)


def _mock_trading_day(monkeypatch, prev_date: str, trade_date: str) -> None:
    cal = pd.DataFrame([
        {"calendar_date": prev_date, "is_trading_day": 1, "prev_trading_date": None, "next_trading_date": trade_date},
        {"calendar_date": trade_date, "is_trading_day": 1, "prev_trading_date": prev_date, "next_trading_date": None},
    ])
    monkeypatch.setattr(lake_mod, "fetch_dim_calendar", lambda start_date, end_date: cal)
    monkeypatch.setattr(
        lake_mod,
        "_fetch_symbol_daily_bfq",
        lambda code, s, e, corp, **kw: pd.DataFrame([{
            "trade_date": trade_date, "code": code, "exchange": code.split(".")[0],
            "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1,
            "preclose": 10.0, "ex_rights_ref_price": 10.0,
            "volume": 100000.0, "amount": 1010000.0, "turn": 1.0,
            "tradestatus": 1, "pct_chg": 1.0, "is_st_raw": 0, "is_st_clean": 0,
            "year": int(trade_date[:4]),
        }]),
    )


def _seed_base_lake(
    lake_dir: Path, mgr: LakeManager, monkeypatch, codes: List[str],
    last_date: str = "2026-12-10", next_date: str = "2026-12-11",
) -> None:
    lake_mod._atomic_write_parquet(_make_instruments(codes), lake_dir / "dim_instrument.parquet")
    mgr.checkpoint.set_meta("last_build_end_date", last_date)

    @contextlib.contextmanager
    def fake_bs():
        yield

    monkeypatch.setattr(lake_mod, "_baostock_session", fake_bs)
    monkeypatch.setattr(lake_mod, "_preload_cninfo_org_ids", lambda *args: None)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", lambda *args, **kwargs: pd.DataFrame(columns=_CNINFO_COLS))
    _mock_trading_day(monkeypatch, last_date, next_date)


def _count_bfq_rows(lake_dir: Path, trade_date: str) -> int:
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"), read_only=True)
    try:
        return int(con.execute("SELECT COUNT(*) FROM fact_daily_bfq WHERE trade_date = ?", [trade_date]).fetchone()[0])
    finally:
        con.close()


def _mock_cninfo_403(monkeypatch) -> List[str]:
    queried_codes: List[str] = []
    resp_403 = requests.Response()
    resp_403.status_code = 403
    resp_403._content = b""
    monkeypatch.setattr(
        requests.Session,
        "post",
        lambda session, url, *, data, timeout: (queried_codes.append(data["stock"].split(",")[0]), resp_403)[1],
    )
    return queried_codes


def _setup_cninfo_403_case(tmp_path: Path, monkeypatch, codes: List[str]) -> tuple[LakeManager, List[str]]:
    mgr = LakeManager(lake_dir=tmp_path)
    real_cninfo_fetch = lake_mod._fetch_symbol_cninfo_events
    _seed_base_lake(tmp_path, mgr, monkeypatch, codes)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", real_cninfo_fetch)
    monkeypatch.setattr(lake_mod.time, "sleep", lambda _: None)
    mgr.checkpoint.save_org_ids({c.split(".")[1]: f"org-{c}" for c in codes})
    return mgr, _mock_cninfo_403(monkeypatch)


def test_cninfo_403_circuit_breaker_trips_quickly_and_commits_baostock(tmp_path: Path, monkeypatch):
    codes = [f"sh.6000{i:02d}" for i in range(20)]
    mgr, queried_codes = _setup_cninfo_403_case(tmp_path, monkeypatch, codes)

    stats = mgr.daily_update(end_date="2026-12-11", cninfo_workers=1)
    # Wave 4: daily CNINFO ingest is market-wide (empty `stock` param, one page per exchange),
    # so the breaker trips on consecutive throttled pages instead of 3 per-symbol queries.
    assert set(queried_codes) == {""}
    assert len(queried_codes) <= 24
    assert stats.failed_tasks == []
    assert stats.cninfo_status == "degraded"
    assert "circuit breaker" in " ".join(stats.cninfo_warnings).lower()
    assert stats.daily_bfq_rows == len(codes)
    assert mgr.checkpoint.get_meta("last_daily_date") == "2026-12-11"
    assert _count_bfq_rows(tmp_path, "2026-12-11") == len(codes)


def test_daily_update_refreshes_dim_instrument_and_falls_back_on_error(tmp_path: Path, monkeypatch):
    mgr = LakeManager(lake_dir=tmp_path)
    _seed_base_lake(tmp_path, mgr, monkeypatch, ["sh.600030"])
    refreshed_df = _make_instruments(["sh.600030", "sz.000001"])
    monkeypatch.setattr(lake_mod, "fetch_dim_instrument", lambda: refreshed_df)

    stats = mgr.daily_update(end_date="2026-12-11")
    assert stats.failed_tasks == []
    assert stats.instruments_count == 2
    assert stats.daily_bfq_rows == 2
    assert set(pd.read_parquet(tmp_path / "dim_instrument.parquet")["code"]) == {"sh.600030", "sz.000001"}

    monkeypatch.setattr(lake_mod, "fetch_dim_instrument", lambda: (_ for _ in ()).throw(RuntimeError("timeout")))
    _mock_trading_day(monkeypatch, "2026-12-11", "2026-12-12")
    stats2 = mgr.daily_update(end_date="2026-12-12")
    assert stats2.failed_tasks == []
    assert stats2.instruments_count == 2
    assert stats2.tasks_executed == 2
    assert stats2.daily_bfq_rows == 4


def _fake_profit_quarter_factory(calls: list):
    stat_md = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}

    def _query(code: str, yr: int, qtr: int):
        calls.append((code, yr, qtr))
        if (yr, qtr) != (2026, 3):
            return []
        return [{
            "code": code, "pub_date": "2026-12-11", "stat_date": f"{yr}-{stat_md[qtr]}",
            "roe_avg": 0.1, "np_margin": 0.2, "gp_margin": 0.3, "net_profit": 100.0,
            "eps_ttm": 1.0, "mb_revenue": 500.0, "total_share": 100.0, "liqa_share": 80.0,
        }]

    return _query


def test_daily_update_skips_redundant_financial_quarters_and_refreshes_baostock(tmp_path: Path, monkeypatch):
    codes = [f"sh.60{i:04d}" for i in range(BAOSTOCK_RELOGIN_INTERVAL + 1)]
    mgr = LakeManager(lake_dir=tmp_path)
    real_fin_fetch = lake_mod._fetch_symbol_financials_pit
    _seed_base_lake(tmp_path, mgr, monkeypatch, codes, last_date="2026-12-10", next_date="2026-12-11")
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", real_fin_fetch)

    refresh_calls: List[int] = []
    profit_calls: list = []
    monkeypatch.setattr(lake_mod, "_refresh_baostock", lambda: refresh_calls.append(1))
    monkeypatch.setattr(lake_mod, "_query_profit_quarter", _fake_profit_quarter_factory(profit_calls))

    stats1 = mgr.daily_update(end_date="2026-12-11")
    assert stats1.failed_tasks == []
    assert all((yr, qtr) != (2026, 4) for _, yr, qtr in profit_calls)
    assert len(refresh_calls) >= 3
    assert len(profit_calls) > 0

    profit_calls.clear()
    _mock_trading_day(monkeypatch, "2026-12-11", "2026-12-12")
    stats2 = mgr.daily_update(end_date="2026-12-12")
    assert stats2.failed_tasks == []
    assert len(profit_calls) == 0


def test_universe_st_limit_down_threshold_switches_on_2026_07_06():
    assert ST_TEN_PCT_EFFECTIVE_DATE == "2026-07-06"
    df = pd.DataFrame([
        {"trade_date": "2026-07-03", "code": "sh.600001", "close": 9.50, "preclose": 10.00, "ex_rights_ref_price": 10.00, "amount": 1e8, "tradestatus": 1, "is_st_clean": 1},
        {"trade_date": "2026-07-06", "code": "sh.600001", "close": 9.50, "preclose": 10.00, "ex_rights_ref_price": 10.00, "amount": 1e8, "tradestatus": 1, "is_st_clean": 1},
        {"trade_date": "2026-07-07", "code": "sh.600001", "close": 9.00, "preclose": 10.00, "ex_rights_ref_price": 10.00, "amount": 1e8, "tradestatus": 1, "is_st_clean": 1},
        {"trade_date": "2026-07-08", "code": "sh.600001", "close": 9.00, "preclose": 9.00, "ex_rights_ref_price": 9.00, "amount": 1e8, "tradestatus": 1, "is_st_clean": 1},
    ])
    by_date = compute_main_board_regime_series(df).set_index("trade_date")
    assert by_date.loc["2026-07-06", "lagged_limit_down_breadth"] == pytest.approx(1.0)
    assert by_date.loc["2026-07-07", "lagged_limit_down_breadth"] == pytest.approx(0.0)
    assert by_date.loc["2026-07-08", "lagged_limit_down_breadth"] == pytest.approx(1.0)
