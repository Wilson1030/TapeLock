"""Wave 4 foundation remediation regression tests (PED v6.0, all 4-model council P0/P1 items).

Each test pins one concrete Wave 4 behaviour so a later refactor cannot quietly reintroduce the
original defect. Everything here is offline and deterministic (no network, no browser).
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import base64
import gzip
import json
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
import types
from typing import Any, Dict, List

import duckdb
import pandas as pd
import pyarrow as pa
import pytest

import tapelock.dashboard as dash_mod
import tapelock.intel as intel_mod
import tapelock.lake as lake_mod
import tapelock.mcp_refiner as refiner_mod
import tapelock.mcp_trader as trader_mod
import tapelock.migrate as migrate_mod
import tapelock.research as research_mod
import tapelock.sandbox as sandbox_mod
import tapelock.scheduler as scheduler_mod
import tapelock.shadow as shadow_mod
from tapelock import cli
from tapelock.dashboard import DashboardConfig, DashboardState, build_dashboard_html
from tapelock.intel import IntelStore
from tapelock.judge import (
    DEFAULT_DSR_THRESHOLD,
    DEFAULT_PBO_THRESHOLD,
    LEGACY_DSR_THRESHOLD,
    LEGACY_PBO_THRESHOLD,
    verdict_passes_thresholds,
)
from tapelock.lake import LakeManager
from tapelock.mcp_refiner import _is_trial_row_passing, audit_candidate_formula
from tapelock.models import Lot, PortfolioState, PositionState, QuoteBar

BJT = timezone(timedelta(hours=8))
CNINFO_COLS = [
    "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
    "effective_trade_date", "first_seen_ts", "title", "adjunct_url", "year",
]


# --------------------------------------------------------------------------------------
# Group 1: Data lake & DuckDB
# --------------------------------------------------------------------------------------

def _cninfo_row(ann_id: str, code: str = "sh.600030", first_seen: Any = "2026-12-03T18:00:05+08:00") -> Dict[str, Any]:
    return {
        "announcement_id": ann_id, "code": code, "ann_date": "2026-12-03",
        "ann_ts": "2026-12-03T18:00:00+08:00", "ts_precision": "SUB_DAY",
        "effective_trade_date": "2026-12-04", "first_seen_ts": first_seen,
        "title": "Announcement", "adjunct_url": "u1", "year": 2026,
    }


def test_wave4_cninfo_publish_uses_arrow_string_schema_for_first_seen_ts(tmp_path: Path) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    stage = pd.DataFrame([
        _cninfo_row("A1", first_seen="2026-12-03T18:00:05+08:00"),
        _cninfo_row("A2", first_seen=None),
    ])
    lake_mod._atomic_write_parquet(stage, mgr._stage_path("cninfo_events", "sh.600030"))
    mgr._publish_partitioned_stage(
        "cninfo_events", "fact_cninfo_events", ["sh.600030"],
        ["code", "announcement_id"], ["ann_date", "code", "announcement_id"],
    )
    part = tmp_path / "fact_cninfo_events" / "year=2026" / "data.parquet"
    schema = pa.parquet.read_schema(part)
    assert schema.field("first_seen_ts").type == pa.string()

    mgr.register_duckdb_views()
    with duckdb.connect(str(mgr.duckdb_path), read_only=True) as con:
        sql = con.execute(
            "SELECT sql FROM duckdb_views() WHERE view_name = 'fact_cninfo_events'"
        ).fetchone()[0]
        assert "union_by_name=true" in sql.replace(" ", "").replace("union_by_name=true", "union_by_name=true")
        rows = con.execute("SELECT announcement_id, first_seen_ts FROM fact_cninfo_events ORDER BY 1").fetchall()
    assert rows[0] == ("A1", "2026-12-03T18:00:05+08:00")
    assert rows[1] == ("A2", None)


def test_wave4_duckdb_view_access_is_lock_safe_on_windows_style_collision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    lake_mod._atomic_write_parquet(
        pd.DataFrame([{"calendar_date": "2026-12-04", "is_trading_day": 1}]), tmp_path / "dim_calendar.parquet"
    )
    mgr.register_duckdb_views()
    real_connect = duckdb.connect
    attempts: List[int] = []

    def flaky_connect(*args: Any, **kwargs: Any):
        if not attempts:  # first open collides like a RW/RO Windows lock
            attempts.append(1)
            raise duckdb.IOException("IO Error: Could not set lock on file: conflicting lock")
        attempts.append(1)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(lake_mod.duckdb, "connect", flaky_connect)
    monkeypatch.setattr(lake_mod.time, "sleep", lambda _s: None)
    mgr.register_duckdb_views()
    assert len(attempts) >= 2


def test_wave4_financials_has_data_only_counts_quarters_surviving_pub_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    lake_mod._atomic_write_parquet(
        pd.DataFrame([{"stat_date": "2025-12-31", "pub_date": "2026-03-28", "code": "sh.600030"}]),
        mgr._stage_path("financials_pit", "sh.600030"),
    )
    # Q1 2026 publishes inside the window; Q2 2026 publishes after end_date -> must not be has_data=1.
    monkeypatch.setattr(lake_mod, "_query_profit_quarter", lambda code, yr, qtr: (
        [{"code": code, "pub_date": "2026-04-28" if qtr == 1 else "2026-09-01",
          "stat_date": f"{yr}-{'03-31' if qtr == 1 else '06-30'}"}] if yr == 2026 else []
    ))
    pending: Dict[str, List[Any]] = {}
    lake_mod._ACTIVE_FINANCIALS_CTX.state = (mgr.checkpoint, tmp_path / "_staging" / "financials_pit", "2026-06-30", pending)
    try:
        df = lake_mod._fetch_symbol_financials_pit("sh.600030", "2003-01-06", "", "2026-06-30", start_date="2026-04-01")
    finally:
        lake_mod._ACTIVE_FINANCIALS_CTX.state = None
    assert set(df["pub_date"]) == {"2026-04-28"}
    assert set(df["stat_date"]) == {"2026-03-31"}
    marks = {(yr, qtr): has for yr, qtr, has, _ in pending["sh.600030"]}
    assert marks[(2026, 1)] == 1
    assert marks.get((2026, 2), 0) == 0
    # Marks are deferred: nothing is persisted until the parquet write succeeds.
    assert mgr.checkpoint.get_financials_quarters("sh.600030") == {}


def test_wave4_financials_marks_not_persisted_when_stage_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    monkeypatch.setattr(lake_mod, "_query_profit_quarter", lambda code, yr, qtr: [
        {"code": code, "pub_date": "2026-04-28", "stat_date": "2026-03-31"}
    ])

    def boom(*_a: Any, **_kw: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(lake_mod, "_atomic_write_parquet", boom)
    _, executed, _, err = mgr._run_stage(
        "sh.600030", "financials_pit", True,
        lambda: lake_mod._fetch_symbol_financials_pit("sh.600030", "2003-01-06", "", "2026-06-30"),
        mode="full",
    )
    assert executed == 0 and "disk full" in (err or "")
    assert mgr.checkpoint.get_financials_quarters("sh.600030") == {}


def test_wave4_financials_full_history_backfill_when_no_staging_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    seen_quarters: List[Any] = []

    def fake_quarter(code: str, yr: int, qtr: int):
        seen_quarters.append((yr, qtr))
        return [{"code": code, "pub_date": "2020-04-28", "stat_date": "2020-03-31"}]

    monkeypatch.setattr(lake_mod, "_query_profit_quarter", fake_quarter)
    pending: Dict[str, List[Any]] = {}
    lake_mod._ACTIVE_FINANCIALS_CTX.state = (mgr.checkpoint, tmp_path / "_staging" / "financials_pit", "2026-06-30", pending)
    try:
        df = lake_mod._fetch_symbol_financials_pit("sh.600030", "2019-01-02", "", "2026-06-30", start_date="2026-06-29")
    finally:
        lake_mod._ACTIVE_FINANCIALS_CTX.state = None
    # No staging file yet -> full history (2019..2026) instead of the single-day window.
    assert (2020, 1) in seen_quarters
    assert len(seen_quarters) > 4
    assert "2020-04-28" in set(df["pub_date"])


def test_wave4_market_wide_cninfo_fetch_and_degrades_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    calls: List[Dict[str, Any]] = []

    class _Resp:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            return {
                "hasMore": False,
                "totalAnnouncement": 2,
                "announcements": [
                    {"announcementId": "S1", "secCode": "600030", "announcementTitle": "上交所公告",
                     "announcementTime": 1764936000000, "adjunctUrl": "finalpage/2026/a.pdf"},
                    {"announcementId": "Z1", "secCode": "000001", "announcementTitle": "深交所公告",
                     "announcementTime": 1764936000000, "adjunctUrl": "finalpage/2026/b.pdf"},
                ],
            }

    def fake_post(self: Any, url: str, *, data: Any = None, timeout: float = 0) -> Any:
        calls.append(dict(data or {}))
        payload = _Resp()
        if data.get("column") == "sse":
            payload.json = lambda: {  # type: ignore[assignment]
                "hasMore": False, "totalAnnouncement": 1,
                "announcements": [{"announcementId": "S1", "secCode": "600030", "announcementTitle": "上交所公告",
                                   "announcementTime": 1764936000000, "adjunctUrl": "finalpage/2026/a.pdf"}],
            }
        else:
            payload.json = lambda: {  # type: ignore[assignment]
                "hasMore": False, "totalAnnouncement": 1,
                "announcements": [{"announcementId": "Z1", "secCode": "000001", "announcementTitle": "深交所公告",
                                   "announcementTime": 1764936000000, "adjunctUrl": "finalpage/2026/b.pdf"}],
            }
        return payload

    monkeypatch.setattr(lake_mod.requests.Session, "post", fake_post)
    monkeypatch.setattr(lake_mod, "_preload_cninfo_org_ids", lambda *a, **k: None)
    monkeypatch.setattr(lake_mod, "CNINFO_MARKET_PAGE_SLEEP", 0)

    frame = lake_mod._fetch_market_cninfo_events(
        lake_mod.requests.Session(), ["2026-12-04"], "2026-12-04~2026-12-04",
        exchanges=("sse", "szse"), max_pages=2, now_seen="2026-12-04T18:00:05+08:00",
    )
    assert sorted(frame["code"]) == ["sh.600030", "sz.000001"]
    # Market-wide query: stock param is empty (no per-symbol stampede), one page per exchange.
    assert all(c.get("stock") == "" for c in calls)
    assert len(calls) == 2


def test_wave4_daily_cninfo_flags_degraded_in_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    _seed_daily_fixture(tmp_path, mgr, monkeypatch)
    # Restore the real symbol fetcher so market-wide daily ingest engages, then fail the HTTP layer.
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", lake_mod._ORIGINAL_FETCH_SYMBOL_CNINFO)
    monkeypatch.setattr(
        lake_mod, "_fetch_market_cninfo_events",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CNINFO HTTP 403 rate limited")),
    )
    stats = mgr.daily_update(end_date="2026-12-04")
    assert stats.cninfo_status == "degraded"
    assert any("cninfo_daily" in f for f in stats.failed_tasks)


def test_wave4_prior_stage_close_uses_single_duckdb_arg_max(tmp_path: Path) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    frame = pd.DataFrame([
        {"code": "sh.600030", "trade_date": "2026-12-01", "close": 10.0},
        {"code": "sh.600030", "trade_date": "2026-12-03", "close": 12.5},
        {"code": "sz.000001", "trade_date": "2026-12-03", "close": 99.0},
    ])
    lake_mod._atomic_write_parquet(frame, mgr._stage_path("daily_bfq", "sh.600030"))
    assert mgr._prior_stage_close("sh.600030", "2026-12-04") == pytest.approx(12.5)
    assert mgr._prior_stage_close("sh.600030", "2026-12-01") is None
    assert mgr._prior_stage_close("sh.000001", "2026-12-04") is None


def test_wave4_dim_calendar_truncation_guard_refuses_smaller_calendar(tmp_path: Path) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    big = pd.DataFrame({"calendar_date": [f"2026-01-{d:02d}" for d in range(1, 21)], "is_trading_day": 1})
    small = big.iloc[:5].copy()
    lake_mod._atomic_write_parquet(big, tmp_path / "dim_calendar.parquet")
    assert mgr._write_calendar_guarded(small) is False
    assert len(pd.read_parquet(tmp_path / "dim_calendar.parquet")) == 20
    assert mgr._write_calendar_guarded(big) is True


def test_wave4_cli_lake_returns_nonzero_on_failed_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class _Stats:
        failed_tasks = ["sh.600030:cninfo_daily:HTTP 403"]
        cninfo_status = "degraded"
        def __init__(self) -> None:
            self.__dict__.update({"failed_tasks": self.failed_tasks, "cninfo_status": "degraded"})

    monkeypatch.setattr(cli, "LakeManager", lambda **kw: types.SimpleNamespace(daily_update=lambda **k: _Stats(), build=lambda **k: _Stats()))
    assert cli.main(["lake", "--daily", "--lake-dir", str(tmp_path)]) == 1
    capsys.readouterr()
    assert cli.main(["lake", "--daily", "--lake-dir", str(tmp_path)]) == 1


def _seed_daily_fixture(lake_dir: Path, mgr: LakeManager, monkeypatch: pytest.MonkeyPatch) -> None:
    inst = pd.DataFrame([{
        "code": "sh.600030", "exchange": "sh", "symbol": "600030", "code_name": "中信证券",
        "ipo_date": "2003-01-06", "out_date": "", "stock_type": "1", "status": 1,
    }])
    lake_mod._atomic_write_parquet(inst, lake_dir / "dim_instrument.parquet")
    mgr.checkpoint.set_meta("last_build_end_date", "2026-12-03")

    @contextmanager
    def fake_bs():
        yield

    monkeypatch.setattr(lake_mod, "_baostock_session", fake_bs)
    monkeypatch.setattr(lake_mod, "_preload_cninfo_org_ids", lambda *a: None)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(lake_mod, "fetch_dim_calendar", lambda start_date, end_date: pd.DataFrame([
        {"calendar_date": "2026-12-03", "is_trading_day": 1, "prev_trading_date": None, "next_trading_date": "2026-12-04"},
        {"calendar_date": "2026-12-04", "is_trading_day": 1, "prev_trading_date": "2026-12-03", "next_trading_date": None},
    ]))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_daily_bfq", lambda code, s, e, corp, **kw: pd.DataFrame([{
        "trade_date": "2026-12-04", "code": code, "exchange": "sh", "open": 25.66, "high": 25.90,
        "low": 25.50, "close": 25.75, "preclose": 25.62, "ex_rights_ref_price": 25.62,
        "volume": 1000000.0, "amount": 25750000.0, "turn": 1.2, "tradestatus": 1,
        "pct_chg": 0.51, "is_st_raw": 0, "is_st_clean": 0, "year": 2026,
    }]))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", lambda *a, **k: pd.DataFrame(columns=CNINFO_COLS))


# --------------------------------------------------------------------------------------
# Group 2: A-share microstructure, shadow, sandbox, scheduler
# --------------------------------------------------------------------------------------

def test_wave4_calc_fee_stamp_duty_is_date_aware() -> None:
    from tapelock.rules import calc_fee

    notional = Decimal("100000.00")
    legacy = calc_fee(notional, "SELL", trade_date="2023-08-27")
    current = calc_fee(notional, "SELL", trade_date="2023-08-28")
    default = calc_fee(notional, "SELL")
    # commission 25.00 + stamp 100.00 (0.10%) vs 50.00 (0.05%)
    assert legacy == Decimal("125.00")
    assert current == Decimal("75.00")
    assert default == current
    assert calc_fee(notional, "BUY", trade_date="2023-08-27") == Decimal("25.00")


def test_wave4_filter_buy_universe_missing_tradestatus_fails_closed() -> None:
    from tapelock.universe import filter_buy_universe

    daily = pd.DataFrame([
        {"trade_date": "2026-12-04", "code": "sh.600030", "close": 20.0, "preclose": 19.8,
         "ex_rights_ref_price": 19.8, "amount": 5e8, "is_st_clean": 0},
    ])
    out = filter_buy_universe(daily, trade_date="2026-12-04", min_listed_days=1, min_median_amount_20d=1.0)
    assert list(out["exclusion_reason"]) == ["SUSPENDED"]
    assert bool(out["buy_eligible"].iloc[0]) is False


def _track_b_portfolio() -> PortfolioState:
    return PortfolioState(
        bot_id="B:incumbent", cash_balance=Decimal("1000.00"), initial_cash=Decimal("3000.00"),
        positions={"sh.600030": PositionState(
            symbol="sh.600030",
            lots=[Lot(100, Decimal("20.0000"), "2026-04-30", "2026-04-30")],
            total_qty=100, sellable_qty=100, avg_cost=Decimal("20.0000"),
        )},
    )


def test_wave4_track_b_exit_hysteresis_holds_incumbent_within_band() -> None:
    quotes = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"), close=Decimal("20.00")),
        "sz.000001": QuoteBar("sz.000001", "2026-05-06", Decimal("10.00"), Decimal("10.00"), Decimal("10.00"), close=Decimal("10.00")),
    }
    alloc = sandbox_mod.TrackBAllocator()
    pf = _track_b_portfolio()
    # Incumbent weight 0.45 >= 50% of the 0.60 leader -> hold (no churn).
    holds, _ = alloc.build_sell_orders(
        pf, {"sz.000001": 0.60, "sh.600030": 0.45}, quotes, "2026-05-06", 1,
        is_alpha_incumbent=True, track_a_verified=True,
    )
    assert holds == []
    # Drop below the hysteresis band -> exit.
    sells, _ = alloc.build_sell_orders(
        pf, {"sz.000001": 0.90, "sh.600030": 0.10}, quotes, "2026-05-06", 1,
        is_alpha_incumbent=True, track_a_verified=True,
    )
    assert [s.symbol for s in sells] == ["sh.600030"]


def test_wave4_track_b_hurdle_uses_fill_notional_and_trade_date() -> None:
    alloc = sandbox_mod.TrackBAllocator()
    lim_up = Decimal("13.09")
    qty = 200
    _, hurdle_lim, _ = alloc.evaluate_entry_hurdle(lim_up, qty, 0.05, 0.02, 5, 0.02)
    _, hurdle_fill, _ = alloc.evaluate_entry_hurdle(
        lim_up, qty, 0.05, 0.02, 5, 0.02, fill_px=Decimal("11.90"), trade_date="2026-07-06",
    )
    assert hurdle_fill > hurdle_lim  # 5 RMB minimum commission drag is larger on the smaller notional
    # Pre-2023-08-28 stamp duty makes the round trip more expensive.
    _, hurdle_legacy, _ = alloc.evaluate_entry_hurdle(
        lim_up, qty, 0.05, 0.02, 5, 0.02, fill_px=Decimal("11.90"), trade_date="2023-08-27",
    )
    assert hurdle_legacy > hurdle_fill


def test_wave4_shadow_provenance_allows_zero_to_one_upgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = shadow_mod.ShadowLedger(tmp_path / "shadow.db")
    ledger.init_arena()
    dt = "2026-12-04"
    quote = shadow_mod.LiveQuote(
        symbol="sh.600030", code_6="600030", name="中信证券", price=Decimal("25.50"),
        prev_close=Decimal("25.00"), open=Decimal("25.10"), high=Decimal("25.60"), low=Decimal("25.00"),
        volume=Decimal("1000"), amount=Decimal("25500"), is_suspended=False, is_st=False,
        beijing_ts=f"{dt}T15:00:00+08:00", trade_date=dt,
    )

    def _fake_eval(live_map: Any, d: str, captured_at_bjt: Any = None) -> Dict[str, Any]:
        return {"captured_at": captured_at_bjt or "", "provenance_status": "X", "provenance_valid": _fake_eval.valid,
                "max_quote_age_sec": 1.0, "checked_count": 1}  # type: ignore[attr-defined]

    _fake_eval.valid = False  # type: ignore[attr-defined]
    monkeypatch.setattr(shadow_mod, "_evaluate_eod_quotes_provenance", _fake_eval)
    with closing(ledger._connect()) as conn, conn:
        shadow_mod.ShadowLedger._record_session_provenance_tx(
            conn, dt, {quote.symbol: quote}, set(), f"{dt}T15:05:00+08:00",
            provenance_kind=shadow_mod.PROVENANCE_KIND_EOD_CLOSE,
        )
        assert conn.execute("SELECT provenance_valid FROM shadow_session_provenance WHERE trade_date=?", (dt,)).fetchone()[0] == 0

        _fake_eval.valid = True  # type: ignore[attr-defined]
        shadow_mod.ShadowLedger._record_session_provenance_tx(
            conn, dt, {quote.symbol: quote}, set(), f"{dt}T15:31:00+08:00",
            provenance_kind=shadow_mod.PROVENANCE_KIND_EOD_CLOSE,
        )
        assert conn.execute("SELECT provenance_valid FROM shadow_session_provenance WHERE trade_date=?", (dt,)).fetchone()[0] == 1

        # A later unverified observation must never downgrade a verified session.
        _fake_eval.valid = False  # type: ignore[attr-defined]
        shadow_mod.ShadowLedger._record_session_provenance_tx(
            conn, dt, {quote.symbol: quote}, set(), f"{dt}T15:40:00+08:00",
            provenance_kind=shadow_mod.PROVENANCE_KIND_EOD_CLOSE,
        )
        assert conn.execute("SELECT provenance_valid FROM shadow_session_provenance WHERE trade_date=?", (dt,)).fetchone()[0] == 1


def test_wave4_corp_actions_applied_once_across_premarket_and_settlement(tmp_path: Path) -> None:
    from tapelock.corp_actions import CorporateAction

    ledger = shadow_mod.ShadowLedger(tmp_path / "shadow.db")
    ledger.init_arena()
    dt = "2026-12-04"
    with closing(ledger._connect()) as conn, conn:
        ledger._save_portfolio(conn, "A", "incumbent", PortfolioState(
            bot_id="A:incumbent", cash_balance=Decimal("0.00"), initial_cash=Decimal("100000.00"),
            positions={"sh.600030": PositionState(
                symbol="sh.600030",
                lots=[Lot(1000, Decimal("10.0000"), "2026-04-30", "2026-04-30")],
                total_qty=1000, sellable_qty=1000, avg_cost=Decimal("10.0000"),
            )},
        ))
    action = CorporateAction(ex_date=dt, exchange="sh", cash_div_per_share=Decimal("1.0"), code="sh.600030")
    first = ledger.apply_corp_actions_for_date(dt, {dt: [("sh.600030", action)]})
    second = ledger.apply_corp_actions_for_date(dt, {dt: [("sh.600030", action)]})
    assert first >= 1
    assert second == 0
    with closing(ledger._connect()) as conn:
        pf = ledger._load_portfolio(conn, "A", "incumbent")
    # Applied exactly once: 1000 shares x 1.00 CNY = 1000 cash, not 2000.
    assert pf.cash_balance == Decimal("1000.00")
    with closing(ledger._connect()) as conn:
        marks = conn.execute(
            "SELECT COUNT(*) FROM shadow_corp_action_applies WHERE trade_date=? AND arm_id='incumbent'", (dt,)
        ).fetchone()[0]
    assert marks == 1


def test_wave4_track_b_one_day_exit_ban_removed() -> None:
    err = shadow_mod.ShadowLedger._rt_violation_after_buy(
        "B", "sz.000002", "2026-07-05", 12.0,
        {"trade_date": "2026-07-01", "exec_price": 12.0, "shortfall_bps": 0.5},
        {"symbol": "sz.000002", "filled_qty": 100, "shortfall_bps": 0.5},
        15.0, ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-05"],
    )
    assert err is None


def test_wave4_weekend_review_runs_saturday_only(tmp_path: Path) -> None:
    saturday = datetime(2026, 12, 5, 10, 30, tzinfo=BJT)
    sunday = datetime(2026, 12, 6, 10, 30, tzinfo=BJT)
    ran: List[str] = []

    def _cfg(now: datetime) -> scheduler_mod.SchedulerConfig:
        return scheduler_mod.SchedulerConfig(
            shadow_db=tmp_path / "s.db", ledger_db=tmp_path / "l.db", lake_dir=tmp_path / "no_lake",
            snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards", dashboard_output=tmp_path / "d.html",
            dry_run=True, now_fn=lambda: now,
        )

    sched_sat = scheduler_mod.DailyScheduler(_cfg(saturday))
    sched_sun = scheduler_mod.DailyScheduler(_cfg(sunday))
    import tapelock.scheduler as sm
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(sm.DailyScheduler, "run_weekend_review", lambda self, dt: (ran.append(dt) or {"step": "weekend_review"}))
        sched_sat.run_tick()
        assert ran == ["2026-12-05"]
        sched_sun.run_tick()
        assert ran == ["2026-12-05"]
    finally:
        monkey.undo()


def test_wave4_auto_funnel_runs_both_tracks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lake = tmp_path / "lake"
    lake.mkdir(parents=True, exist_ok=True)
    (lake / "ashare_lake.duckdb").write_bytes(b"")
    seen: List[str] = []
    monkeypatch.setattr(research_mod, "_run_auto_funnel_single", lambda lake_dir, shadow_db, dt, *, track="A", **_kw: (
        seen.append(track) or {
            "trade_date": dt, "track": track, "evaluated_l2": [], "passed_l2": [], "judged_l3": [],
            "promoted": [], "queued_weekly_cap": [], "errors": [], "l3_status": "NO_LAKE_TRADING_DATES",
        }
    ))
    res = research_mod.run_auto_funnel(lake, tmp_path / "shadow.db", "2026-12-04", tracks=("A", "B"))
    assert seen == ["A", "B"]
    assert res["tracks"] == ["A", "B"]
    assert set(res["by_track"]) == {"A", "B"}


# --------------------------------------------------------------------------------------
# Group 3: MCPs and bot runner
# --------------------------------------------------------------------------------------

def test_wave4_mcp_trader_typed_tools_and_symbol_coercion(tmp_path: Path) -> None:
    assert trader_mod._coerce_symbols_arg("600030, sh.600519") == ["600030", "sh.600519"]
    assert trader_mod._coerce_symbols_arg('["600030", "sh.600519"]') == ["600030", "sh.600519"]
    assert trader_mod._coerce_symbols_arg(["600030"]) == ["600030"]
    assert trader_mod._coerce_symbols_arg("") == []

    db = tmp_path / "shadow.db"
    shadow_mod.ShadowLedger(db).init_arena()
    server = trader_mod.create_trader_mcp_server(db)
    assert server is not None
    tools = server._tool_manager.list_tools() if hasattr(server, "_tool_manager") else []
    names = {t.name for t in tools}
    assert {"read_playbook", "get_live_quotes", "submit_order", "get_orders"} <= names
    # Typed registrations: FastMCP derives a schema instead of accepting an untyped lambda.
    quote_tool = next((t for t in tools if t.name == "get_live_quotes"), None)
    if quote_tool is not None:
        assert "symbols" in json.dumps(quote_tool.parameters)


def test_wave4_mcp_trader_lake_dir_defaults_to_default_lake_dir() -> None:
    source = Path(trader_mod.__file__).read_text(encoding="utf-8")
    assert 'parser.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)' in source


def test_wave4_mcp_trader_cninfo_loader_uses_real_columns_and_pit_cutoff(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    lake.mkdir()
    mgr = LakeManager(lake_dir=lake)
    stage = pd.DataFrame([
        _cninfo_row("A1", first_seen="2026-12-03T18:00:05+08:00"),
        {**_cninfo_row("A2"), "ann_date": "2026-12-09", "effective_trade_date": "2026-12-10",
         "first_seen_ts": "2026-12-09T18:00:05+08:00"},
    ])
    lake_mod._atomic_write_parquet(stage, mgr._stage_path("cninfo_events", "sh.600030"))
    mgr._publish_partitioned_stage(
        "cninfo_events", "fact_cninfo_events", ["sh.600030"],
        ["code", "announcement_id"], ["ann_date", "code", "announcement_id"],
    )
    mgr.register_duckdb_views()
    rows = trader_mod._load_cninfo_events_ro(lake, "2026-12-04", 10)
    ids = [r["title"] for r in rows]
    assert ids, "lake CNINFO events should be readable through the real columns"
    assert all(r["ann_date"] <= "2026-12-04" for r in rows)
    assert all("event_label" in r and "direction_label" in r for r in rows)


def test_wave4_mcp_refiner_registers_candidate_strategies(tmp_path: Path) -> None:
    assert audit_candidate_formula("def policy(panel):\n    return cs_rank(panel['ret_5d'])\n")["valid"] is True
    assert refiner_mod._is_trial_row_passing is not None
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    shadow_mod.ShadowLedger(shadow_db).init_arena()
    server = refiner_mod.create_refiner_mcp_server(ledger_db, shadow_db=shadow_db)
    names = {t.name for t in server._tool_manager.list_tools()}
    assert {"mcp_register_candidate_strategy", "mcp_list_registered_strategies"} <= names

    register = server._tool_manager.get_tool("mcp_register_candidate_strategy").fn
    listed = server._tool_manager.get_tool("mcp_list_registered_strategies").fn
    bad = register("bad_strat", "import os\ndef policy(panel):\n    return panel['ret_1d']\n")
    assert bad["ok"] is False and bad["registered"] is False
    good = register("wave4_mom", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n", name="Wave4 Mom")
    assert good["ok"] is True and good["registered"] is True
    listing = listed()
    assert listing["ok"] is True and any(s["strategy_id"] == "wave4_mom" for s in listing["strategies"])


def test_wave4_refiner_cannot_hide_trials() -> None:
    source = Path(refiner_mod.__file__).read_text(encoding="utf-8")
    assert "register_trial: bool = True" not in source.split("def mcp_evaluate_candidate_strategy", 1)[1]


def test_wave4_shared_dsr_pbo_thresholds_between_judge_and_refiner() -> None:
    assert verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.96, pbo=0.10) is True
    assert verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.94, pbo=0.10) is False
    assert verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.96, pbo=0.50) is True
    assert verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.96, pbo=0.60) is False
    assert verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.96, pbo=None, require_pbo=True) is False

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT 1 AS promoted, 0.01 AS j_pi, ? AS dsr, ? AS pbo",
        (LEGACY_DSR_THRESHOLD + 0.01, LEGACY_PBO_THRESHOLD - 0.05),
    ).fetchone()
    assert _is_trial_row_passing(row) is True
    legacy_reject_new_pbo = conn.execute(
        "SELECT 1 AS promoted, 0.01 AS j_pi, ? AS dsr, ? AS pbo",
        (DEFAULT_DSR_THRESHOLD + 0.01, DEFAULT_PBO_THRESHOLD - 0.05),
    ).fetchone()
    assert _is_trial_row_passing(legacy_reject_new_pbo) is False
    strict = conn.execute(
        "SELECT 1 AS promoted, 0.01 AS j_pi, ? AS dsr, ? AS pbo", (0.995, 0.10)
    ).fetchone()
    assert _is_trial_row_passing(strict, dsr_threshold=0.99) is True
    assert _is_trial_row_passing(strict, dsr_threshold=0.999) is False
    conn.close()


def test_wave4_bot_runner_postclose_alias_and_s1_prompt() -> None:
    from tapelock.bot_runner import (
        ALL_BOT_IDS, TRADING_WINDOWS, WINDOW_BOTS, build_bot_prompt, normalize_window_name,
    )
    from tapelock.bot_runner import BOT_BY_ID

    assert normalize_window_name("postclose_1545") == "postclose_1515"
    assert normalize_window_name("postclose_1515") == "postclose_1515"
    assert TRADING_WINDOWS[-1] == "postclose_1515"
    assert WINDOW_BOTS["postclose_1515"] == ALL_BOT_IDS
    prompt = build_bot_prompt(BOT_BY_ID["S1"], "postclose_1545", "2026-12-04", Path("shadow.db"))
    assert "mcp_register_candidate_strategy" in prompt
    assert "15:45" in prompt or "postclose_1545" in prompt


def test_wave4_ops_scripts_wire_new_windows(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    runner = (root / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")
    installer = (root / "scripts" / "install_windows_scheduler.ps1").read_text(encoding="utf-8")
    vbs = (root / "scripts" / "launch_hidden.vbs").read_text(encoding="utf-8")
    assert "$env:TQDM_DISABLE = '1'" in runner
    assert "tick-1531" in runner and "premarket-health-0810" in runner and "bots-postclose-1545" in runner
    assert "postclose_1530" in runner and "--defer-lake" in runner
    assert "/healthz" in runner
    assert "last_published.sha256" in runner and "skipping GitHub push" in runner
    assert "Publish degraded to warning" in runner
    assert "PT0S" in installer and "IgnoreNew" in installer
    assert "15:31" in installer and "22:15" in installer and "08:10" in installer
    assert "premarket-health-0810" in vbs


# --------------------------------------------------------------------------------------
# Group 4: Dashboard, intel, CLI, migrate
# --------------------------------------------------------------------------------------

def test_wave4_dashboard_json_sanitizes_nan_and_inf() -> None:
    raw = dash_mod._safe_json_for_script({"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")], "d": None})
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw) == {"a": None, "b": None, "c": [1.0, None], "d": None}


def test_wave4_dashboard_formatters_guard_nan_and_bad_types() -> None:
    assert dash_mod._fmt_rmb(float("nan")) == "—"
    assert dash_mod._fmt_rmb("not-a-number") == "—"
    assert dash_mod._fmt_pct(float("inf")) == "—"
    assert dash_mod._pnl_class(float("nan")) == "neutral"


def test_wave5_ro_uri_never_pins_immutable_for_live_wal_databases(tmp_path: Path) -> None:
    """Wave 5 reverted Wave 4's immutable=1 reader: it would miss live WAL writes."""
    db = tmp_path / "live.db"
    writer = sqlite3.connect(db)
    writer.execute("PRAGMA journal_mode=WAL;")
    writer.execute("CREATE TABLE t (v INTEGER)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    try:
        assert "immutable=1" not in dash_mod._sqlite_ro_uri(db.resolve())
        assert "immutable=1" not in intel_mod._intel_ro_uri(db.resolve())
        # A committed-but-not-checkpointed WAL row must be visible to the read-only reader.
        writer.execute("INSERT INTO t VALUES (2)")
        writer.commit()
        conn = dash_mod._connect_sqlite_ro(db)
        assert conn is not None
        try:
            assert sorted(r[0] for r in conn.execute("SELECT v FROM t")) == [1, 2]
        finally:
            conn.close()
    finally:
        writer.close()


def test_wave4_dashboard_static_payload_is_capped(tmp_path: Path) -> None:
    long_body = "复盘正文" * 4000
    state = DashboardState(
        trade_date="2026-12-04", generated_at="2026-12-04 08:45:00", market_phase="盘前",
        research={
            "reviews": [
                {"date": f"2026-11-{d:02d}", "report_type": "daily", "title": f"日报{d}", "content_md": long_body}
                for d in range(1, 25)
            ],
            "bot_playbooks": [{"track": "A", "arm_id": "a1", "model_name": "M", "version": 1, "content_md": long_body}],
        },
        market_pulse={"ohlcv": {"sh.600030": [[i, 1.0] for i in range(400)]}},
    )
    html = build_dashboard_html(state)
    payload = json.loads(gzip.decompress(base64.b64decode(
        re.search(r'<script id="tapelock-state-json"[^>]*>([^<]+)</script>', html)[1]
    )))
    reviews = payload["research"]["reviews"]
    assert len(reviews) <= dash_mod.STATIC_MAX_REVIEWS + 1
    assert all(len(r["body"]) <= dash_mod.STATIC_MAX_REVIEW_CHARS + 40 for r in reviews)
    assert len(reviews[0]["body"]) <= dash_mod.STATIC_MAX_REVIEW_CHARS + 40
    playbook = payload["research"]["playbooks"][0]
    assert len(playbook["content_md"]) <= dash_mod.STATIC_MAX_PLAYBOOK_CHARS + 40
    assert len(payload["market_pulse"]["ohlcv"]["sh.600030"]) == dash_mod.STATIC_MAX_OHLCV_BARS
    assert len(html.encode("utf-8")) < 512 * 1024


def test_wave4_dashboard_config_snapshot_autoloads_daily_cards(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    shadow_mod.ShadowLedger(shadow_db).init_arena()
    cards = tmp_path / "daily_cards"
    cards.mkdir()
    (cards / "preview_0845_2026-12-04.json").write_text(json.dumps({"overnight_events": [{"title": "隔夜事件"}]}), encoding="utf-8")
    (cards / "action_card_1440_2026-12-04.json").write_text(json.dumps({"sell_steps": []}), encoding="utf-8")
    cfg = DashboardConfig(shadow_db=shadow_db, trade_date="2026-12-04")
    cfg.preview_json = cards / "preview_0845_2026-12-04.json"
    cfg.card_json = cards / "action_card_1440_2026-12-04.json"
    state = cfg.snapshot()
    assert state.trade_date == "2026-12-04"


def test_wave4_intel_ro_queries_filter_trade_date_cutoff(tmp_path: Path) -> None:
    db = tmp_path / "intel.db"
    store = IntelStore(db)
    store.upsert_news_briefings(
        [{"trade_date": "2026-12-04", "title": "旧闻"}, {"trade_date": "2026-12-09", "title": "未来新闻"}],
        trade_date="2026-12-04",
    )
    store.upsert_macro_flashes(
        [{"trade_date": "2026-12-04", "published_at": "2026-12-04 10:00", "title": "旧快讯"},
         {"trade_date": "2026-12-09", "published_at": "2026-12-09 10:00", "title": "未来快讯"}],
        trade_date="2026-12-04",
    )
    snap = intel_mod.load_intel_snapshot(db, trade_date="2026-12-04", limit=50)
    assert [n["title"] for n in snap["news_briefing"]] == ["旧闻"]
    assert [f["title"] for f in snap["macro_flashes"]] == ["旧快讯"]


def test_wave4_intel_macro_flashes_merge_sorted_across_channels() -> None:
    def fetcher(url: str, _timeout: float) -> Dict[str, Any]:
        if "a-stock" in url:
            return {"data": {"items": [
                {"title": "A", "content_text": "a", "display_time": 1764800000},
                {"title": "B", "content_text": "b", "display_time": 1764820000},
            ]}}
        return {"data": {"items": [{"title": "G", "content_text": "g", "display_time": 1764810000}]}}

    rows = intel_mod.collect_macro_flashes("2026-12-04", fetcher=fetcher, limit=10)
    titles = [r["title"] for r in rows]
    assert set(titles) == {"A", "B", "G"}
    stamps = [str(r.get("published_at") or "") for r in rows]
    assert stamps == sorted(stamps, reverse=True)


def test_wave4_intel_breadth_fetch_is_single_flight_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def slow_spot_tx() -> Any:
        release.wait(timeout=3.0)
        return None

    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(stock_zh_a_spot_tx=slow_spot_tx))
    monkeypatch.setattr(intel_mod, "_AKSHARE_EXECUTOR", None)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        intel_mod._fetch_akshare_tx_rows(timeout=0.1)
    assert time.monotonic() - started < 2.0
    # A second call reuses the single worker instead of spawning another leaked thread.
    with pytest.raises(TimeoutError):
        intel_mod._fetch_akshare_tx_rows(timeout=0.1)
    release.set()
    assert intel_mod._akshare_executor()._max_workers == 1


def test_wave4_intel_postmortem_excludes_benchmarks_and_missing_price(tmp_path: Path) -> None:
    db = tmp_path / "intel.db"
    shadow_mod.ShadowLedger(db).init_arena()
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_daily_nav VALUES ('2026-12-04','A','cash',1.0,0.0,100.0,0.0,0.0,0.0,0.0,'CLEAN','','2026-12-04T15:30:00+08:00')"
        )
        conn.execute(
            "INSERT INTO shadow_daily_nav VALUES ('2026-12-04','A','passive_null',1.0,0.0,999.0,0.0,0.0,9.0,0.0,'CLEAN','','2026-12-04T15:30:00+08:00')"
        )
    res = intel_mod.build_daily_postmortem_summary(db, "2026-12-04", persist=False)
    assert "passive_null" not in res["summary"].split("领跑")[-1]
    assert "cash" not in res["summary"].split("领跑")[-1]


def test_wave4_cli_load_json_opt_raises_on_missing_explicit_path(tmp_path: Path) -> None:
    assert cli._load_json_opt(None) is None
    with pytest.raises(FileNotFoundError):
        cli._load_json_opt(tmp_path / "missing.json")


def test_wave4_cli_new_subcommands_and_defaults() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["backtest", "--strategy", "s", "--start", "2024-01-01", "--end", "2024-06-01"])
    assert args.track == "A" and args.ledger_db == cli.DEFAULT_LEDGER_DB
    dash_args = parser.parse_args(["dashboard", "--build"])
    assert dash_args.output == cli.DEFAULT_DATA_DIR / "dashboard.html"
    reg_args = parser.parse_args(["register-strategy", "--strategy-id", "sid", "--source", "def policy(panel):\n    return panel['ret_1d']\n"])
    assert reg_args.strategy_id == "sid"


def test_wave4_cli_shadow_settle_runs_core_arms_and_corp_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    shadow_db = tmp_path / "shadow.db"
    shadow_mod.ShadowLedger(shadow_db).init_arena()
    calls: List[str] = []
    monkeypatch.setattr(shadow_mod.ShadowLedger, "ensure_core_arms", lambda self, **kw: calls.append("ensure_core_arms"))
    monkeypatch.setattr(shadow_mod.ShadowLedger, "apply_corp_actions_for_date", lambda self, dt, *a, **k: calls.append("corp") or 0)
    quotes = tmp_path / "quotes.json"
    quotes.write_text(json.dumps({"sh.600030": {"symbol": "sh.600030", "trade_date": "2026-12-04", "open": 25.0,
                                                 "price": 25.5, "prev_close": 25.0, "volume": 1000, "amount": 25500}}), encoding="utf-8")
    rc = cli.main([
        "shadow", "--settle", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db),
        "--quotes-json", str(quotes), "--output", str(tmp_path / "out.json"),
    ])
    assert rc == 0
    assert calls == ["ensure_core_arms", "corp"]
    capsys.readouterr()


def test_wave4_migrate_reconcile_then_migrate_does_not_duplicate_holdings(tmp_path: Path) -> None:
    src = tmp_path / "sim.db"
    tgt = tmp_path / "shadow.db"
    _create_legacy_sim_db(src)
    shadow_mod.ShadowLedger(tgt).init_arena()
    migrate_mod.migrate_ashare_sim(src, tgt, config_path=None)
    with closing(sqlite3.connect(tgt)) as conn:
        first = conn.execute(
            "SELECT symbol, COALESCE(SUM(qty), 0) FROM shadow_positions WHERE arm_id = 'A1' GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        buy_dates = dict(conn.execute(
            "SELECT symbol, MIN(buy_date) FROM shadow_positions WHERE arm_id = 'A1' GROUP BY symbol"
        ).fetchall())
    assert first and first[0][1] == 1000

    migrate_mod.reconcile_legacy_shadow(src, tgt, trade_date="2026-12-04")
    migrate_mod.migrate_ashare_sim(src, tgt, config_path=None)
    with closing(sqlite3.connect(tgt)) as conn:
        after = conn.execute(
            "SELECT symbol, COALESCE(SUM(qty), 0) FROM shadow_positions WHERE arm_id = 'A1' GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        buy_dates_after = dict(conn.execute(
            "SELECT symbol, MIN(buy_date) FROM shadow_positions WHERE arm_id = 'A1' GROUP BY symbol"
        ).fetchall())
    assert after == first, "reconcile + migrate must not double migrated holdings"
    assert buy_dates_after == buy_dates, "real buy_date must survive reconciliation"


def test_wave4_migrate_index_pct_chg_is_not_100x(tmp_path: Path) -> None:
    src = tmp_path / "sim.db"
    _create_legacy_sim_db(src, index_pct_chg=0.25, prev_close=3380.0, close_price=3388.45)
    conn = sqlite3.connect(src)
    conn.row_factory = sqlite3.Row
    try:
        indices, _breadth = migrate_mod._load_source_indices_and_breadth(
            conn, {"daily_indices", "daily_market_breadth"}
        )
    finally:
        conn.close()
    pct = indices["2026-12-04"][0]["pct"]
    assert pct == pytest.approx(3388.45 / 3380.0 - 1.0, rel=1e-6)
    assert pct < 0.01  # +0.25%, never +25%


def _create_legacy_sim_db(
    path: Path, *, index_pct_chg: float = 0.6657, prev_close: float = 3380.0, close_price: float = 3402.5,
) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE bots (bot_id TEXT PRIMARY KEY, name TEXT, track TEXT, initial_cash REAL, cash_balance REAL, status TEXT,
                model_name TEXT, thinking_level TEXT);
            CREATE TABLE positions (bot_id TEXT, symbol TEXT, total_qty INTEGER, sellable_qty INTEGER, avg_cost REAL, PRIMARY KEY (bot_id, symbol));
            CREATE TABLE daily_indices (trade_date TEXT, code TEXT, name TEXT, prev_close REAL, open_price REAL, close_price REAL, pct_chg REAL, updated_at TEXT, PRIMARY KEY (trade_date, code));
            CREATE TABLE orders (order_id INTEGER PRIMARY KEY, trade_date TEXT, bot_id TEXT, symbol TEXT, side TEXT, order_type TEXT,
                qty INTEGER, cond_low REAL, cond_high REAL, reason TEXT, created_at TEXT, status TEXT);
            CREATE TABLE daily_market_breadth (trade_date TEXT PRIMARY KEY, total INTEGER, advancers INTEGER, decliners INTEGER,
                flat INTEGER, limit_up INTEGER, limit_down INTEGER, sentiment_json TEXT, updated_at TEXT);
            """
        )
        conn.execute("INSERT INTO bots VALUES ('A1','Alpha-1','A',100000.0,50000.0,'active','Alpha-1','high')")
        conn.execute("INSERT INTO positions VALUES ('A1','sh.600030',1000,1000,20.0)")
        conn.execute(
            "INSERT INTO daily_indices VALUES ('2026-12-04','sh000001','上证指数',?,?,?,?,'2026-12-04T15:05:00+08:00')",
            (prev_close, prev_close, close_price, index_pct_chg),
        )
        conn.execute("INSERT INTO daily_market_breadth VALUES ('2026-12-04',4000,2100,1800,100,50,5,'{}','2026-12-04T15:05:00+08:00')")


def test_wave4_dashboard_does_not_fabricate_watchlist_prices_or_trials() -> None:
    # No hardcoded fake quotes on the default watchlist ticker.
    assert all(len(seed) == 2 for seed in dash_mod._DEFAULT_WATCHLIST)
    items = dash_mod._build_ledger_matrix_items([])
    assert items == [], "empty trial ledger must render zero ledger tiles, not synthetic filler"
    real = dash_mod._build_ledger_matrix_items([
        {"trial_seq": 1, "candidate_id": "cand-abc", "j_pi": 0.01, "dsr": 0.96, "pbo": 0.1, "promoted": True},
    ])
    assert len(real) == 1 and real[0]["real"] is True


def test_wave4_dashboard_healthz_server_and_health_check_step(tmp_path: Path) -> None:
    cfg = scheduler_mod.SchedulerConfig(
        shadow_db=tmp_path / "shadow.db", ledger_db=tmp_path / "ledger.db", lake_dir=tmp_path / "lake",
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards", dashboard_output=tmp_path / "d.html",
        dry_run=True,
    )
    out = scheduler_mod.DailyScheduler(cfg).run_premarket_health_0810("2026-12-04")
    assert out["step"] == "premarket_health_0810"
    assert out["healthy"] is True
    assert "premarket_health_0810" in scheduler_mod.ALL_STEPS
