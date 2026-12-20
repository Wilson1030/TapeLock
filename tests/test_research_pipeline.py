"""Tests for tapelock.research L2/L3 pipeline, blind lockbox judge, and live providers."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd
import pytest

from tapelock.action_card import build_1440_action_card
from tapelock.research import (
    load_pit_panel,
    make_default_orders_provider,
    make_default_plan_provider,
    run_backtest,
    run_evolve,
    run_judge,
)
from tapelock.shadow import LiveQuote, ShadowLedger, ShadowOrderSpec


def _trading_dates(start: str, n_days: int) -> List[str]:
    d = date.fromisoformat(start)
    out: List[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _generate_synthetic_bars(dates: List[str], codes: tuple[str, ...]) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(codes):
        px = 10.0 + j * 2.5
        for t, dt in enumerate(dates):
            drift = 0.0025 if j == 1 else (0.0002 * (j - 1))
            ret = drift + float(rng.normal(0.0, 0.012))
            pre = px
            px = max(2.5, round(pre * (1.0 + ret), 2))
            amt = float((120_000_000.0 + j * 30_000_000.0) * (1.0 + 0.1 * np.sin(t)))
            rows.append({
                "trade_date": dt, "code": code,
                "open": round(pre * (1.0 + 0.2 * ret), 2),
                "high": round(max(pre, px) * 1.01, 2),
                "low": round(min(pre, px) * 0.99, 2),
                "close": px, "preclose": pre,
                "volume": amt / px, "amount": amt, "turn": 1.5 + 0.2 * j,
                "tradestatus": 1, "is_st_clean": 0,
            })
    return pd.DataFrame(rows)


def _write_lake_dimensions(lake_dir: Path, dates: List[str], codes: tuple[str, ...]) -> None:
    pd.DataFrame([{"code": c, "name": f"Stock_{i}", "ipo_date": "2010-01-01"} for i, c in enumerate(codes)]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    fin_rows = [{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]
    fin_rows += [{"code": c, "pub_date": "2099-01-01", "stat_date": "2098-12-31", "liqa_share": 9.9e9} for c in codes]
    pd.DataFrame(fin_rows).to_parquet(lake_dir / "fact_financials_pit.parquet", index=False)


def _write_lake_events(lake_dir: Path, dates: List[str], codes: tuple[str, ...]) -> None:
    ev_dir = lake_dir / "fact_cninfo_events" / "year=2024"
    ev_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "code": codes[1], "event_type": "BUYBACK", "direction": 1.0, "magnitude": 0.5,
            "effective_trade_date": dates[5], "first_seen_ts": f"{dates[4]}T18:00:00+08:00",
            "source_id": "ev_1", "ann_date": dates[4], "title": "回购股份公告",
        },
        {
            "code": codes[0], "event_type": "RISK_WARNING", "direction": -1.0, "magnitude": 1.0,
            "effective_trade_date": "2099-01-05", "first_seen_ts": "2099-01-04T18:00:00+08:00",
            "source_id": "ev_future", "ann_date": "2099-01-04", "title": "未来公告",
        },
    ]).to_parquet(ev_dir / "part-0.parquet", index=False)


def _register_duckdb_views(lake_dir: Path) -> None:
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        for tbl in ("dim_instrument", "dim_calendar", "fact_financials_pit"):
            p = (lake_dir / f"{tbl}.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{p}')")
        for ptbl in ("fact_daily_bfq", "fact_cninfo_events"):
            p = (lake_dir / ptbl / "year=*" / "*.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {ptbl} AS SELECT * FROM read_parquet('{p}', hive_partitioning=true)")
    finally:
        con.close()


def _make_synthetic_lake(
    lake_dir: Path,
    *,
    n_days: int = 120,
    codes: tuple[str, ...] = ("sh.600000", "sh.600030", "sz.000001", "sz.000002"),
    with_duckdb: bool = True,
) -> tuple[List[str], pd.DataFrame]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    daily_df = _generate_synthetic_bars(dates, codes)
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    daily_df.to_parquet(bfq_dir / "part-0.parquet", index=False)
    _write_lake_dimensions(lake_dir, dates, codes)
    _write_lake_events(lake_dir, dates, codes)
    if with_duckdb:
        _register_duckdb_views(lake_dir)
    return dates, daily_df


def _make_spec(strategy_id: str, source_code: str, **kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(
        strategy_id=strategy_id, name=strategy_id, description=f"Test {strategy_id}",
        source_code=source_code, signal_fn=None, params=kwargs.get("params", {}),
        feature_mode=kwargs.get("feature_mode", "combined"), tracks=kwargs.get("tracks", ("A",)),
    )


def test_load_pit_panel_duckdb_and_parquet_pit_guards(tmp_path: Path) -> None:
    lake_duck = tmp_path / "lake_duck"
    dates, _ = _make_synthetic_lake(lake_duck, n_days=40, with_duckdb=True)
    panel = load_pit_panel(lake_duck, start_date=dates[0], end_date=dates[-1], max_symbols=2)
    assert panel.shape[0] == 40
    assert panel.shape[1] == 2
    assert len(panel.feature_names) > 10
    assert panel.trade_dates[-1] == dates[-1]

    lake_pq = tmp_path / "lake_pq"
    _make_synthetic_lake(lake_pq, n_days=30, with_duckdb=False)
    panel_pq = load_pit_panel(lake_pq, start_date=dates[0], end_date=dates[29], max_symbols=3)
    assert panel_pq.shape[0] == 30
    assert panel_pq.shape[1] == 3


def test_run_backtest_valid_ast(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=360)
    shadow_db, out_dir = tmp_path / "shadow.db", tmp_path / "reports"
    good_spec = _make_spec("mom_rank_test", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n")
    res = run_backtest(
        "mom_rank_test", lake_dir, shadow_db, dates[0], dates[-1],
        max_symbols=4, output_dir=out_dir, strategy_loader=lambda _sid: good_spec,
        dsr_threshold=0.0, pbo_threshold=1.0,
    )
    assert res["strategy_id"] == "mom_rank_test"
    assert res["ast_ok"] is True
    assert res["causality_ok"] is True
    assert res["permutation_ok"] is True
    assert res["passed"] is True
    assert res["cv_metrics"]["splits_count"] >= 1
    assert json.loads(Path(res["report_path"]).read_text(encoding="utf-8"))["strategy_id"] == "mom_rank_test"


def test_run_backtest_invalid_ast(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=120)
    bad_spec = _make_spec("bad_import", "import os\ndef policy(panel):\n    return panel['ret_1d']\n")
    bad_res = run_backtest("bad_import", lake_dir, tmp_path / "shadow.db", dates[0], dates[-1], strategy_loader=lambda _sid: bad_spec)
    assert bad_res["ast_ok"] is False
    assert bad_res["passed"] is False
    assert len(bad_res["errors"]) >= 1


def test_run_judge_lockbox_and_challenger_registration(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=90)
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "trial_ledger.db"
    lb_start, lb_end = dates[-60], dates[-1]
    spec = _make_spec("ev_alpha", "def policy(panel):\n    return cs_rank(panel['ret_5d']) + 0.5 * panel['ev_buyback']\n")

    verdict = run_judge(
        "ev_alpha", lake_dir, shadow_db, lb_start, lb_end,
        track="A", register_challenger=True, max_symbols=4,
        strategy_loader=lambda _sid: spec, ledger_db=ledger_db,
        cohort_id="cohort_test_1", dsr_threshold=0.0, pbo_threshold=1.0,
    )
    assert verdict["strategy_id"] == "ev_alpha"
    assert verdict["gate_mode"] == "e_process_single_benchmark_v1"
    assert "vs_benchmark" in verdict["pairwise_mean"]
    assert verdict["e_process"]["alpha"] == pytest.approx(0.01)
    assert verdict["cohort_id"] == "cohort_test_1"

    verdict_dup = run_judge(
        "ev_alpha", lake_dir, shadow_db, lb_start, lb_end,
        track="A", register_challenger=False, max_symbols=4,
        strategy_loader=lambda _sid: spec, ledger_db=ledger_db, cohort_id="cohort_test_1",
    )
    assert verdict_dup["passed"] is False
    assert any("COHORT_LOCKBOX_ERROR" in r for r in verdict_dup["reject_reasons"])


def test_run_evolve_ranks_candidates_and_runs_judge(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=420)
    shadow_db = tmp_path / "shadow.db"
    specs = [
        _make_spec("cand_1", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"),
        _make_spec("cand_2", "def policy(panel):\n    return cs_top_k(panel['ret_20d'], 2)\n"),
        _make_spec("cand_bad", "def policy(panel):\n    return 'sh.600030'\n"),
    ]
    summary = run_evolve(
        lake_dir, shadow_db, dates[0], dates[359],
        max_symbols=4, judge_top_k=1, lockbox_start=dates[360], lockbox_end=dates[419],
        dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
        ledger_db=tmp_path / "evolve_ledger.db",
    )
    assert summary["total_count"] == 3
    assert summary["passed_count"] == 2
    assert summary["ranked_ids"][-1] == "cand_bad"
    assert len(summary["judge_results"]) == 1


def _install_fake_strategy_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeRegistry:
        def __init__(self, db_path: Path) -> None:
            self.db_path = db_path

        def get_active_arm_strategy(self, track: str, arm_id: str) -> str:
            return "seed_mom" if (track == "A" and arm_id == "incumbent") else ""

    reg_mod = ModuleType("tapelock.strategies.registry")
    reg_mod.StrategyRegistry = _FakeRegistry  # type: ignore[attr-defined]
    pn_mod = ModuleType("tapelock.strategies.passive_null")

    def _fake_pn(*, trade_date: str, track: str, portfolio: Any, market_bars: pd.DataFrame, last_rebalance_date: Optional[str] = None) -> List[ShadowOrderSpec]:  # W7A
        return [ShadowOrderSpec(symbol="sh.600030", side="BUY", qty=100, reason="PASSIVE_NULL")] if track == "A" else []

    pn_mod.generate_passive_null_orders = _fake_pn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tapelock.strategies", ModuleType("tapelock.strategies"))
    monkeypatch.setitem(sys.modules, "tapelock.strategies.registry", reg_mod)
    monkeypatch.setitem(sys.modules, "tapelock.strategies.passive_null", pn_mod)


def _make_quotes_for_weights(trade_date: str, weights: Dict[str, float]) -> Dict[str, LiveQuote]:
    return {
        sym: LiveQuote(
            symbol=sym, code_6=sym.split(".")[1], name=sym,
            price=10.50, prev_close=10.40, open=10.40, high=10.60, low=10.30,
            volume=100000, amount=1050000, is_suspended=False, is_st=False,
            beijing_ts=f"{trade_date}T14:40:00+08:00", trade_date=trade_date,
        )
        for sym in weights
    }


def test_live_plan_and_orders_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=80)
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date=dates[-1])

    assert make_default_plan_provider(lake_dir, shadow_db)(dates[-1]) is None

    _install_fake_strategy_modules(monkeypatch)
    spec = _make_spec("seed_mom", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n")
    plan = make_default_plan_provider(lake_dir, shadow_db, strategy_loader=lambda _sid: spec, max_symbols=4)(dates[-1])
    assert plan is not None and plan["strategy_id"] == "seed_mom" and len(plan["target_weights"]) > 0

    ledger = ShadowLedger(shadow_db)
    card = build_1440_action_card(
        dates[-1], _make_quotes_for_weights(dates[-1], plan["target_weights"]),
        ledger.get_portfolio("A", "incumbent"), ledger.get_portfolio("B", "incumbent"), plan,
    )
    assert card.trade_date == dates[-1]

    orders_map = make_default_orders_provider(lake_dir, shadow_db)(dates[-1])
    assert orders_map is not None and ("A", "passive_null") in orders_map
    assert orders_map[("A", "passive_null")][0].symbol == "sh.600030"
    assert make_default_orders_provider(tmp_path / "missing_lake", shadow_db)(dates[-1]) == {}


def test_direct_run_judge_short_history_records_zero_trials_and_allows_subsequent_funnel(tmp_path: Path) -> None:
    from contextlib import closing
    import sqlite3
    from tapelock.judge import TrialLedger
    from tapelock.research import run_auto_funnel

    lake_dir = tmp_path / "lake"
    dates, _ = _make_synthetic_lake(lake_dir, n_days=420)
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    spec = _make_spec("short_direct_cand", "def policy(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")

    short_res = run_judge(
        spec, lake_dir, shadow_db, dates[0], dates[39],
        track="A", register_challenger=True, max_symbols=4,
        ledger_db=ledger_db, dsr_threshold=0.0, pbo_threshold=1.0,
    )
    assert short_res["passed"] is False
    assert "INSUFFICIENT_LOCKBOX_HISTORY" in short_res["reject_reasons"]
    assert short_res["challenger_registered"] is False

    TrialLedger(ledger_db)
    with closing(sqlite3.connect(str(ledger_db))) as conn:
        for tbl in ("trials", "lockbox_burns", "lockbox_claims", "cohort_seals", "trial_reservations"):
            assert conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] == 0

    funnel_res = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert funnel_res["errors"] == []
    assert funnel_res["judged_l3"] == ["short_direct_cand"]
