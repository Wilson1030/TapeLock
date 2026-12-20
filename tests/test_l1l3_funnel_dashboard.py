"""Tests for TapeLock L1/L2 -> L3 Auto-Funnel, Scheduler Wiring, and Dashboard Funnel Panel."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pytest

from tapelock.dashboard import build_dashboard_html, load_dashboard_state
from tapelock.judge import TrialLedger
from tapelock.research import run_auto_funnel
from tapelock.sandbox import compile_sanitized_policy
from tapelock.scheduler import DailyScheduler, SchedulerConfig
from tapelock.shadow import ShadowLedger
from tapelock.strategies.protocol import StrategySpec
from tapelock.strategies.registry import StrategyRegistry

BJT = timezone(timedelta(hours=8))


def _trading_dates(start: str, n_days: int) -> List[str]:
    d = date.fromisoformat(start)
    out: List[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _build_synthetic_lake(lake_dir: Path, n_days: int = 120) -> List[str]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    codes = ("sh.600000", "sh.600030", "sz.000001", "sz.000002")
    rng = np.random.default_rng(17)
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(codes):
        px = 10.0 + j * 2.5
        for t, dt in enumerate(dates):
            drift = 0.0028 if j == 1 else (0.0002 * (j - 1))
            ret = drift + float(rng.normal(0.0, 0.011))
            pre = px
            px = max(2.5, round(pre * (1.0 + ret), 2))
            amt = float((120_000_000.0 + j * 25_000_000.0) * (1.0 + 0.1 * np.sin(t)))
            rows.append({
                "trade_date": dt, "code": code,
                "open": round(pre * (1.0 + 0.2 * ret), 2),
                "high": round(max(pre, px) * 1.01, 2),
                "low": round(min(pre, px) * 0.99, 2),
                "close": px, "preclose": pre,
                "volume": amt / px, "amount": amt, "turn": 1.5 + 0.2 * j,
                "tradestatus": 1, "is_st_clean": 0,
            })
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bfq_dir / "part-0.parquet", index=False)

    pd.DataFrame([{"code": c, "name": f"Stock_{i}", "ipo_date": "2010-01-01"} for i, c in enumerate(codes)]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    pd.DataFrame([{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]).to_parquet(
        lake_dir / "fact_financials_pit.parquet", index=False
    )
    ev_dir = lake_dir / "fact_cninfo_events" / "year=2024"
    ev_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "code": codes[1], "event_type": "BUYBACK", "direction": 1.0, "magnitude": 0.5,
        "effective_trade_date": dates[5], "first_seen_ts": f"{dates[4]}T18:00:00+08:00",
        "source_id": "ev_1", "ann_date": dates[4], "title": "回购股份公告",
    }]).to_parquet(ev_dir / "part-0.parquet", index=False)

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
    return dates


def _make_spec(sid: str, code: str, *, valid_ast: bool = True) -> StrategySpec:
    fn = compile_sanitized_policy(code) if valid_ast else (lambda _p: np.zeros((1, 1)))
    return StrategySpec(
        strategy_id=sid,
        name=f"Name_{sid}",
        description=f"Desc_{sid}",
        source_code=code,
        signal_fn=fn,
        params={"lookback": 5},
        tracks=("A", "B"),
    )


def _read_eval_stages(reg: StrategyRegistry) -> tuple[Dict[str, tuple[bool, Dict[str, Any]]], List[str]]:
    with closing(reg._connect()) as conn:
        l2_rows = conn.execute("SELECT strategy_id, passed, metrics_json FROM strategy_evaluations WHERE stage = 'sandbox_l2'").fetchall()
        l3_rows = conn.execute("SELECT strategy_id FROM strategy_evaluations WHERE stage = 'judge_l3'").fetchall()
    return {r["strategy_id"]: (bool(r["passed"]), json.loads(r["metrics_json"])) for r in l2_rows}, [r["strategy_id"] for r in l3_rows]


def _assert_registry_evals(shadow_db: Path, lb_start: str, promoted: List[str]) -> None:
    reg = StrategyRegistry(shadow_db)
    l2_map, l3_ids = _read_eval_stages(reg)
    assert l2_map["funnel_mom_5d"][0] is True
    assert l2_map["funnel_bad_ast"][0] is False
    assert l3_ids == ["funnel_mom_5d"]
    assert l2_map["funnel_mom_5d"][1]["ast_ok"] is True
    assert l2_map["funnel_mom_5d"][1]["end_date"] < lb_start
    if "funnel_mom_5d" in promoted:
        binding = reg.get_active_arm_strategy("A", "challenger_funnel_mom_5d")
        assert binding is not None
        assert binding["strategy_id"] == "funnel_mom_5d"


def _assert_funnel_db_records(shadow_db: Path, ledger_db: Path, lb_start: str, promoted: List[str]) -> None:
    _assert_registry_evals(shadow_db, lb_start, promoted)
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM trials WHERE strategy_family = 'funnel_mom_5d'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM lockbox_burns WHERE strategy_family = 'funnel_mom_5d'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM trial_reservations WHERE status = 'RESERVED'").fetchone()[0] == 1
    if "funnel_mom_5d" in promoted:
        assert any(a["arm_id"] == "challenger_funnel_mom_5d" and a["track"] == "A" for a in ShadowLedger(shadow_db).list_arms())


def test_run_auto_funnel_end_to_end_and_idempotent(tmp_path: Path) -> None:
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "trial_ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    specs = [
        _make_spec("funnel_mom_5d", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"),
        _make_spec("funnel_bad_ast", "import os\ndef score(panel):\n    return panel['ret_5d']\n", valid_ast=False),
    ]
    res1 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
    )
    assert res1["errors"] == [] and set(res1["evaluated_l2"]) == {"funnel_mom_5d", "funnel_bad_ast"}
    assert res1["passed_l2"] == ["funnel_mom_5d"] and res1["judged_l3"] == ["funnel_mom_5d"]
    _assert_funnel_db_records(shadow_db, ledger_db, res1["lockbox_window"]["start_date"], res1["promoted"])

    res2 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
    )
    assert res2["evaluated_l2"] == [] and res2["judged_l3"] == [] and res2["promoted"] == []


def test_run_auto_funnel_weekly_cap_queueing(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    shadow_db = tmp_path / "shadow.db"
    ledger_db = tmp_path / "trial_ledger.db"

    # Pre-fill steady-state incumbent + 3 weekly reservations so weekly quota (1/3) is full
    ledger = TrialLedger(ledger_db)
    ledger.record_incumbent_state("A", "incumbent", "cand_inc", "ACTIVE", reason="test")
    for idx in range(3):
        res = ledger.reserve_weekly_trial(f"pre_bot_{idx}", "A", f"hash_{idx}", trade_date=dates[-1])
        assert res["reserved"] is True

    cands = [
        _make_spec("cap_c1", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"),
        _make_spec("cap_c2", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_20d']))\n"),
    ]
    out = run_auto_funnel(
        lake_dir, shadow_db, dates[-1],
        trial_ledger_db=ledger_db,
        auto_judge=True,
        max_symbols=4,
        dsr_threshold=0.0,
        pbo_threshold=1.0,
        strategies_loader=lambda: cands,
    )
    assert out["judged_l3"] == []
    assert set(out["queued_weekly_cap"]) == {"cap_c1", "cap_c2"}
    assert out["weekly_quota"]["budget_mode"] == "steady_state"
    assert out["weekly_quota"]["global_cap"] == 3
    with closing(ledger._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM lockbox_burns").fetchone()[0] == 0


def test_scheduler_eod_and_weekend_auto_funnel_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Without a real lake, auto_funnel is skipped cleanly (None)
    cfg_no_lake = SchedulerConfig(
        shadow_db=tmp_path / "no_lake_shadow.db",
        ledger_db=tmp_path / "no_lake_ledger.db",
        lake_dir=tmp_path / "missing_lake",
        snapshot_dir=tmp_path / "snaps",
        output_dir=tmp_path / "cards",
        dashboard_output=tmp_path / "dash.html",
        now_fn=lambda: datetime(2025, 1, 10, 19, 0, tzinfo=BJT),
        trading_day_checker=lambda _dt: True,
        lake_confirmed_checker=lambda _dt: True,
    )
    sched_no_lake = DailyScheduler(cfg_no_lake)
    eod_no_lake = sched_no_lake.run_eod_promotion_check("2025-01-10", candidates=[])
    assert eod_no_lake["auto_funnel"] is None

    # 2. With a real lake, both EOD 18:30 and weekend_review invoke run_auto_funnel
    lake_dir = tmp_path / "real_lake"
    dates = _build_synthetic_lake(lake_dir, n_days=120)
    calls: List[str] = []

    def _fake_funnel(lk: Path, sh: Path, dt: str, **_kw: Any) -> Dict[str, Any]:
        calls.append(dt)
        return {"trade_date": dt, "evaluated_l2": [], "passed_l2": [], "judged_l3": [], "promoted": [], "queued_weekly_cap": [], "errors": []}

    import tapelock.research as research_mod
    monkeypatch.setattr(research_mod, "run_auto_funnel", _fake_funnel)

    cfg = SchedulerConfig(
        shadow_db=tmp_path / "shadow.db",
        ledger_db=tmp_path / "ledger.db",
        lake_dir=lake_dir,
        snapshot_dir=tmp_path / "snaps2",
        output_dir=tmp_path / "cards2",
        dashboard_output=tmp_path / "dash2.html",
        now_fn=lambda: datetime(2025, 1, 10, 19, 0, tzinfo=BJT),
        trading_day_checker=lambda _dt: True,
        lake_confirmed_checker=lambda _dt: True,
    )
    sched = DailyScheduler(cfg)
    eod = sched.run_eod_promotion_check(dates[-1], candidates=[])
    assert eod["done"] is True
    assert eod["auto_funnel"]["trade_date"] == dates[-1]

    wk = sched.run_weekend_review(dates[-1])
    assert wk["auto_funnel"]["trade_date"] == dates[-1]
    assert calls == [dates[-1], dates[-1]]


def _seed_funnel_dashboard_fixture(shadow_db: Path, ledger_db: Path, today_bjt: str) -> None:
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(_make_spec("inc_strat", "def score(panel):\n    return cs_rank(panel['ret_5d'])\n"), source="seed")
    reg.register_candidate(StrategySpec(
        strategy_id="xss_strat", name='<script>alert("xss")</script>', description="xss test",
        source_code="def score(panel):\n    return cs_rank(panel['ret_20d'])\n",
        signal_fn=lambda _p: np.zeros((1, 1)), params={}, tracks=("A", "B"),
    ), source="custom")
    reg.record_verdict("inc_strat", "sandbox_l2", True, {"ast_ok": True, "causality_ok": True, "permutation_ok": True, "oos_cum_return": 0.145, "mean_sharpe": 1.42, "dsr": 0.971, "pbo": 0.12})
    reg.record_verdict("inc_strat", "judge_l3", True, {"promoted": True, "j_pi": 0.038, "lockbox_window": "2024-04-01 ~ 2024-06-28"})
    reg.record_verdict("xss_strat", "sandbox_l2", True, {"ast_ok": True, "causality_ok": True, "permutation_ok": False, "oos_cum_return": 0.052, "mean_sharpe": 0.85, "dsr": 0.962, "pbo": 0.25})
    reg.set_active_arm_strategy("B", "challenger_b", "inc_strat", reason="test_b")
    reg.set_active_arm_strategy("A", "incumbent", "inc_strat", reason="test_a")
    TrialLedger(ledger_db).reserve_weekly_trial("inc_strat", "A", "abcdef123456", trade_date=today_bjt)


def _assert_funnel_html(html_out: str) -> None:
    expected = (
        'id="strategy-funnel-panel"', "策略进化漏斗", "inc_strat", "xss_strat",
        "0.971", "ACTIVE_INCUMBENT", "L2_PASSED_WAIT_L3", "1 / 6 · 冷启动",
        "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;",
    )
    for token in expected:
        assert token in html_out
    assert '<script>alert("xss")</script>' not in html_out
    assert "尚未采集" not in html_out


def _assert_binding_failure_surfaces(shadow_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tapelock.research import _register_challenger_arm
    monkeypatch.setattr(StrategyRegistry, "set_active_arm_strategy", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("bind boom")))
    with pytest.raises(RuntimeError, match="bind boom"):
        _register_challenger_arm(shadow_db, "A", "challenger_missing", "ch_exec", {"passed": True})


def test_promoted_challenger_enters_1440_plan_and_1530_orders_and_unbound_dashboard_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tapelock.research import make_default_orders_provider, make_default_plan_provider
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=120)
    spec = _make_spec("ch_exec", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger_ch_exec",), started_date=dates[-1])
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(spec, source="seed")
    reg.set_active_arm_strategy("A", "challenger_ch_exec", "ch_exec", reason="promoted")

    plan = make_default_plan_provider(lake_dir, shadow_db, track="A", arm_id="incumbent")(dates[-1])
    assert plan is not None and plan["strategy_id"] == "ch_exec" and len(plan["target_weights"]) > 0
    orders = make_default_orders_provider(lake_dir, shadow_db)(dates[-1])
    assert ("A", "challenger_ch_exec") in orders and len(orders[("A", "challenger_ch_exec")]) > 0
    _assert_binding_failure_surfaces(shadow_db, monkeypatch)

    reg.register_candidate(_make_spec("unbound_l3", "def score(panel):\n    return cs_rank(panel['ret_5d'])\n"), source="seed")
    reg.record_verdict("unbound_l3", "judge_l3", True, {"promoted": True, "j_pi": 0.02})
    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=dates[-1])
    assert {c["strategy_id"]: c for c in state.strategy_funnel["candidates"]}["unbound_l3"]["stage"] == "L3_PASSED_UNBOUND"


def test_make_default_orders_provider_passive_null_against_real_parquet_lake(tmp_path: Path) -> None:
    from tapelock.research import make_default_orders_provider
    from tapelock.strategies.passive_null import generate_passive_null_orders
    lake_dir, shadow_db = tmp_path / "lake", tmp_path / "shadow.db"
    dates = _build_synthetic_lake(lake_dir, n_days=40)
    ShadowLedger(shadow_db).init_arena(started_date=dates[-1])
    orders_map = make_default_orders_provider(lake_dir, shadow_db)(dates[-1])
    assert ("A", "passive_null") in orders_map
    assert len(orders_map[("A", "passive_null")]) > 0
    with pytest.raises(TypeError):
        generate_passive_null_orders(dates[-1], "A", ShadowLedger(shadow_db).get_portfolio("A", "passive_null"), pd.DataFrame())


def test_short_history_skips_l3_without_burning_lockbox(tmp_path: Path) -> None:
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=40)
    spec = _make_spec("short_hist_strat", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    res = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert res["l3_status"] == "INSUFFICIENT_LOCKBOX_HISTORY"
    assert res["judged_l3"] == []
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM lockbox_burns").fetchone()[0] == 0
    with closing(StrategyRegistry(shadow_db)._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM strategy_evaluations WHERE stage = 'judge_l3'").fetchone()[0] == 0


def test_transient_judge_failure_resumes_reservation_and_scheduler_marks_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    r1 = ledger.reserve_weekly_trial("bot_retry", "A", "deadbeef12345678", trade_date="2025-01-10")
    assert r1["reserved"] is True
    r2 = ledger.reserve_weekly_trial("bot_retry", "A", "deadbeef12345678", trade_date="2025-01-10")
    assert r2["reserved"] is True and r2["reason"] == "RESUMED_UNCONSUMED_RESERVATION"

    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=80)
    import tapelock.research as research_mod
    monkeypatch.setattr(research_mod, "run_auto_funnel", lambda *_a, **_kw: {"errors": ["L3_ERROR:boom"]})
    cfg = SchedulerConfig(
        shadow_db=tmp_path / "shadow.db", ledger_db=tmp_path / "sched_ledger.db", lake_dir=lake_dir,
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards", dashboard_output=tmp_path / "dash.html",
        now_fn=lambda: datetime(2025, 1, 10, 19, 0, tzinfo=BJT),
        trading_day_checker=lambda _dt: True, lake_confirmed_checker=lambda _dt: True,
    )
    sched = DailyScheduler(cfg)
    eod = sched.run_eod_promotion_check(dates[-1], candidates=[])
    wk = sched.run_weekend_review(dates[-1])
    assert eod["done"] is False and eod["reason"] == "AUTO_FUNNEL_FAILED"
    assert wk["done"] is False
    with closing(sqlite3.connect(str(cfg.shadow_db))) as conn:
        rows = dict(conn.execute("SELECT step_name, status FROM scheduler_runs WHERE trade_date = ?", (dates[-1],)).fetchall())
    assert rows["eod_promotion_1830"] == "FAILED" and rows["weekend_review"] == "FAILED"


def _assert_no_l3_eval_for_code(reg: StrategyRegistry, sid: str, code: str) -> None:
    import hashlib
    sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    with closing(reg._connect()) as conn:
        rows = conn.execute(
            "SELECT metrics_json FROM strategy_evaluations WHERE strategy_id = ? AND stage = 'judge_l3'",
            (sid,),
        ).fetchall()
    shas = [json.loads(r["metrics_json"]).get("source_sha256") for r in rows]
    assert sha not in shas


def _assert_v1_pinned_if_promoted(reg: StrategyRegistry, promoted: Sequence[str], spec_v2: StrategySpec, v1_code: str) -> None:
    if "mut_strat" not in promoted:
        return
    reg.register_candidate(spec_v2, source="custom")
    pinned = reg.get_active_arm_strategy("A", "challenger_mut_strat")
    assert pinned is not None
    assert pinned["source_code"] == v1_code


def test_mutable_strategy_code_requires_re_eval_and_binding_serves_pinned_code(tmp_path: Path) -> None:
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    v1_code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"
    v2_code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_20d']))\n"
    spec_v1, spec_v2 = _make_spec("mut_strat", v1_code), _make_spec("mut_strat", v2_code)

    res1 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec_v1],
    )
    assert res1["judged_l3"] == ["mut_strat"]
    reg = StrategyRegistry(shadow_db)
    _assert_v1_pinned_if_promoted(reg, res1["promoted"], spec_v2, v1_code)

    res2 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec_v2],
    )
    assert res2["evaluated_l2"] == ["mut_strat"]
    assert res2["judged_l3"] == []
    # The sealed lockbox window and burned (family, track) can never be reopened via hash change.
    assert res2["l3_status"] in ("LOCKBOX_WINDOW_OVERLAP", "SKIPPED")
    assert res2["errors"] == []
    _assert_no_l3_eval_for_code(reg, "mut_strat", v2_code)

    dates_ext = _build_synthetic_lake(lake_dir, n_days=485)
    res3 = run_auto_funnel(
        lake_dir, shadow_db, dates_ext[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec_v2],
    )
    assert res3["errors"] == []
    assert res3["judged_l3"] == []
    _assert_no_l3_eval_for_code(reg, "mut_strat", v2_code)


def _drop_registry_tables(shadow_db: Path) -> None:
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        for tbl in ("strategy_arm_bindings", "strategy_evaluations", "strategy_registry"):
            conn.execute(f"DROP TABLE IF EXISTS {tbl}")
        conn.commit()


def test_dashboard_strategy_funnel_panel_and_xss_safety(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger_mom",))
    _drop_registry_tables(shadow_db)
    assert load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date="2025-01-10").strategy_funnel["candidates"] == []

    today_bjt = datetime.now(BJT).strftime("%Y-%m-%d")
    _seed_funnel_dashboard_fixture(shadow_db, ledger_db, today_bjt)
    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=today_bjt)
    funnel = state.strategy_funnel
    by_id = {c["strategy_id"]: c for c in funnel["candidates"]}
    assert by_id["inc_strat"]["stage"] == "ACTIVE_INCUMBENT"
    assert by_id["xss_strat"]["stage"] == "L2_PASSED_WAIT_L3"
    assert [b["track"] for b in funnel["arm_bindings"]] == ["A", "B"]
    assert funnel["weekly_quota"]["global_used"] == 1
    assert funnel["weekly_quota"]["global_cap"] == 6
    _assert_funnel_html(build_dashboard_html(state))


def _build_promotable_lake(lake_dir: Path, n_days: int = 180) -> List[str]:
    dates = _build_synthetic_lake(lake_dir, n_days=n_days)
    bfq_path = lake_dir / "fact_daily_bfq" / "year=2024" / "part-0.parquet"
    df_bfq = pd.read_parquet(bfq_path)
    for code, drift in (("sh.600030", 0.012), ("sh.600000", 0.004), ("sz.000001", -0.003), ("sz.000002", -0.004)):
        sub = df_bfq.loc[df_bfq["code"] == code].sort_values("trade_date")
        px = 10.0
        for i, idx in enumerate(sub.index):
            pre = px
            px = round(max(2.5, pre * (1.0 + drift + (0.002 if i % 2 == 0 else -0.001))), 2)
            df_bfq.at[idx, "preclose"], df_bfq.at[idx, "open"] = pre, round(pre, 2)
            df_bfq.at[idx, "high"], df_bfq.at[idx, "low"] = round(px * 1.01, 2), round(pre * 0.99, 2)
            df_bfq.at[idx, "close"], df_bfq.at[idx, "amount"], df_bfq.at[idx, "volume"] = px, 5e9, 5e9 / px
    df_bfq.to_parquet(bfq_path, index=False)
    return dates


def _seed_stage2_parity_rows(sh: ShadowLedger, arm_id: str) -> None:
    with closing(sh._connect(immediate=True)) as conn, conn:
        # Wave 5 lock: 15 independent paired sessions are mandatory before promotion.
        for i in range(16):
            dt = f"2024-07-{i + 1:02d}"
            conn.execute("INSERT INTO shadow_session_provenance VALUES (?, ?, 'VALID', 1, 1.0, 4, '{}')", (dt, f"{dt}T14:40:00+08:00"))
            jitter = 0.0007 if i % 2 == 0 else -0.0003
            for aid, r in ((arm_id, 0.006 + jitter), ("incumbent", 0.001), ("passive_null", 0.0002), ("cash", 0.0)):
                conn.execute(
                    "INSERT INTO shadow_daily_nav VALUES (?, 'A', ?, 1000000.0, 0.0, 1000000.0, ?, 0.0, 0.01, 0.0, 'CLEAN', '', ?)",
                    (dt, aid, r, f"{dt}T15:30:00+08:00"),
                )
        for buy_dt, sell_dt in (("2024-07-01", "2024-07-02"), ("2024-07-04", "2024-07-05")):
            conn.execute(
                "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) VALUES (?, 'A', ?, 'sh.600030', 'BUY', 'CLOSING_AUCTION', 100, 10.0, 'FILLED', 10.0, 100, 1000.0, 1.0, 0.0, 0.0, 'rt', ?, ?)",
                (buy_dt, arm_id, f"{buy_dt}T14:40:00+08:00", f"{buy_dt}T15:30:00+08:00"),
            )
            cur = conn.execute(
                "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) VALUES (?, 'A', ?, 'sh.600030', 'SELL', 'CLOSING_AUCTION', 100, 10.5, 'FILLED', 10.5, 100, 1050.0, 1.0, 0.0, 0.0, 'rt', ?, ?)",
                (sell_dt, arm_id, f"{sell_dt}T14:40:00+08:00", f"{sell_dt}T15:30:00+08:00"),
            )
            conn.execute(
                "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) VALUES (?, 'A', ?, 'sh.600030', ?, 100, 10.0, 10.5, 50.0, 2.0, 0.0, 48.0)",
                (sell_dt, arm_id, int(cur.lastrowid)),
            )


def _make_1440_live_quotes(symbols: Any, trade_date: str) -> Dict[str, Any]:
    from decimal import Decimal
    from tapelock.shadow import LiveQuote
    return {
        sym: LiveQuote(
            symbol=sym, code_6=sym.split(".")[1], name=sym,
            price=Decimal("10.50"), prev_close=Decimal("10.40"), open=Decimal("10.40"),
            high=Decimal("10.60"), low=Decimal("10.30"),
            volume=Decimal("5000000"), amount=Decimal("52500000.00"),
            is_suspended=False, is_st=False, beijing_ts=f"{trade_date}T14:40:00+08:00", trade_date=trade_date,
        )
        for sym in symbols
    }


def _assert_1440_card_accepts_track_a(
    dt: str, target_weights: Any, sh: ShadowLedger, plan: Any, ledger_db: Path, shadow_db: Path,
) -> None:
    from tapelock.action_card import build_1440_action_card
    card = build_1440_action_card(
        dt, _make_1440_live_quotes(target_weights, dt),
        sh.get_portfolio("A", "incumbent"), sh.get_portfolio("B", "incumbent"),
        plan, ledger_db=ledger_db, shadow_db=shadow_db,
    )
    notes_joined = "\n".join(card.notes)
    assert "COHORT_LOCKBOX_RECEIPT_MISSING" not in notes_joined
    assert "Track A 晋级门禁拦截" not in notes_joined
    assert len(card.buy_steps) > 0
    assert card.buy_steps[0]["track"] == "A"


def test_judge_promoted_challenger_passes_1440_cohort_receipt_gate(tmp_path: Path) -> None:
    from tapelock.judge import compute_candidate_id
    from tapelock.mcp_refiner import bind_candidate_shadow_arm, check_promotion_gate
    from tapelock.research import make_default_plan_provider, run_judge

    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_promotable_lake(lake_dir, n_days=180)
    code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"
    spec = _make_spec("promo_1440", code)
    StrategyRegistry(shadow_db).register_candidate(spec, source="custom")

    j_res = run_judge(spec, lake_dir, shadow_db, dates[-60], dates[-1], track="A", register_challenger=True, max_symbols=4, ledger_db=ledger_db)
    cand_id = compute_candidate_id("promo_1440", "combined", code, {"lookback": 5})
    assert j_res["passed"] is True
    assert j_res["challenger_registered"] is True
    assert j_res["candidate_id"] == cand_id

    plan = make_default_plan_provider(lake_dir, shadow_db, track="A", arm_id="incumbent", max_symbols=4)(dates[-1])
    assert plan is not None
    assert plan["candidate_id"] == cand_id
    assert plan["policy_hash"] == cand_id[:16]

    sh = ShadowLedger(shadow_db)
    bind_candidate_shadow_arm(ledger_db, shadow_db, cand_id, arm_id=j_res["arm_id"], track="A")
    _seed_stage2_parity_rows(sh, j_res["arm_id"])

    gate = check_promotion_gate(ledger_db, shadow_db, cand_id, track="A", policy_hash=plan["policy_hash"])
    assert gate["cohort_lockbox_passed"] is True
    assert gate["eligible_for_live"] is True
    assert "COHORT_LOCKBOX_RECEIPT_MISSING" not in gate["reasons"]
    _assert_1440_card_accepts_track_a(dates[-1], plan["target_weights"], sh, plan, ledger_db, shadow_db)


def _assert_mcp_gate_outcomes(tool: Any, cand_id: str) -> None:
    for kwargs in ({}, {"policy_hash": cand_id[:16]}):
        res = tool.fn(cand_id, track="A", **kwargs)
        assert res["cohort_lockbox_passed"] is True
        assert res["eligible_for_live"] is True
        assert "COHORT_LOCKBOX_RECEIPT_MISSING" not in res["reasons"]
    res_wrong = tool.fn(cand_id, track="A", policy_hash="wrong_policy_hash")
    assert res_wrong["cohort_lockbox_passed"] is False
    assert res_wrong["eligible_for_live"] is False
    assert "COHORT_LOCKBOX_RECEIPT_MISSING" in res_wrong["reasons"]


def test_standalone_mcp_check_promotion_gate_for_judge_promoted_challenger(tmp_path: Path) -> None:
    from tapelock.judge import compute_candidate_id
    from tapelock.mcp_refiner import bind_candidate_shadow_arm, create_refiner_mcp_server
    from tapelock.research import run_judge

    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_promotable_lake(lake_dir, n_days=180)
    code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"
    spec = _make_spec("mcp_promo", code)
    StrategyRegistry(shadow_db).register_candidate(spec, source="custom")

    j_res = run_judge(spec, lake_dir, shadow_db, dates[-60], dates[-1], track="A", register_challenger=True, max_symbols=4, ledger_db=ledger_db)
    cand_id = compute_candidate_id("mcp_promo", "combined", code, {"lookback": 5})
    assert j_res["passed"] is True

    sh = ShadowLedger(shadow_db)
    bind_candidate_shadow_arm(ledger_db, shadow_db, cand_id, arm_id=j_res["arm_id"], track="A")
    _seed_stage2_parity_rows(sh, j_res["arm_id"])

    mcp_server = create_refiner_mcp_server(ledger_db, shadow_db=shadow_db, lake_dir=lake_dir)
    tool = mcp_server._tool_manager.get_tool("mcp_check_promotion_gate")
    assert "policy_hash" in tool.parameters["properties"]
    _assert_mcp_gate_outcomes(tool, cand_id)


def _lake_closing_quotes(lake_dir: Path, dt: str) -> Dict[str, Any]:
    from decimal import Decimal
    from tapelock.models import QuoteBar
    bfq = pd.read_parquet(lake_dir / "fact_daily_bfq" / "year=2024" / "part-0.parquet")
    rows = bfq[bfq["trade_date"] == dt].to_dict("records")
    return {
        str(r["code"]): QuoteBar(
            symbol=str(r["code"]), trade_date=dt,
            open=Decimal(str(round(float(r["open"]), 2))), price=Decimal(str(round(float(r["close"]), 2))),
            prev_close=Decimal(str(round(float(r["preclose"]), 2))), high=Decimal(str(round(float(r["high"]), 2))),
            low=Decimal(str(round(float(r["low"]), 2))), close=Decimal(str(round(float(r["close"]), 2))),
            volume=Decimal(str(int(float(r["volume"])))), amount=Decimal(str(round(float(r["amount"]), 2))),
            is_suspended=False, is_st=False, is_closing_auction=True, ts=f"{dt}T15:00:00+08:00",
        )
        for r in rows
    }


def _assert_orders_have_expected_price(orders_by_arm: Any, arm_key: tuple[str, str]) -> None:
    from tapelock.shadow import ShadowOrderSpec
    assert arm_key in orders_by_arm
    arm_orders = orders_by_arm[arm_key]
    assert len(arm_orders) > 0
    for sp in arm_orders:
        assert isinstance(sp, ShadowOrderSpec)
        assert sp.expected_price is not None
        assert sp.expected_price > 0


def test_1530_shadow_session_with_make_default_orders_provider_settles_track_a_and_b(tmp_path: Path) -> None:
    from tapelock.research import make_default_orders_provider

    lake_dir, shadow_db = tmp_path / "lake", tmp_path / "shadow.db"
    dates = _build_synthetic_lake(lake_dir, n_days=120)
    sh = ShadowLedger(shadow_db)
    sh.init_arena(challenger_ids=("challenger_a", "challenger_b"), started_date=dates[-1])

    spec = _make_spec("ch_settle", "def score(panel):\n    return cs_top_k(nan_to_num(panel['ret_5d']), 1)\n")
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(spec, source="seed")
    reg.set_active_arm_strategy("A", "challenger_a", "ch_settle", reason="test_a")
    reg.set_active_arm_strategy("B", "challenger_b", "ch_settle", reason="test_b")

    orders_by_arm = make_default_orders_provider(lake_dir, shadow_db, max_symbols=4)(dates[-1])
    assert orders_by_arm is not None
    expected_arms = (("A", "passive_null"), ("B", "passive_null"), ("A", "challenger_a"), ("B", "challenger_b"))
    for arm_key in expected_arms:
        _assert_orders_have_expected_price(orders_by_arm, arm_key)

    summary = sh.run_shadow_session(dates[-1], _lake_closing_quotes(lake_dir, dates[-1]), orders_by_arm)
    assert summary.fills_count > 0
    for arm_key in expected_arms:
        assert arm_key in summary.nav_by_track_arm


def _assert_zero_l3_and_receipts(shadow_db: Path, ledger_db: Path, sid: str) -> None:
    with closing(StrategyRegistry(shadow_db)._connect()) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM strategy_evaluations WHERE strategy_id = ? AND stage = 'judge_l3'", (sid,)).fetchone()[0]
        assert cnt == 0
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM cohort_receipts").fetchone()[0] == 0


def _assert_cohort_receipt_count(ledger_db: Path, expected: int) -> None:
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM cohort_receipts").fetchone()[0] == expected


def test_transient_exception_after_cohort_claim_does_not_cache_rejection_and_retries_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tapelock.research as research_mod

    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    spec = _make_spec("transient_strat", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")

    orig_eval, orig_funnel = research_mod.evaluate_l3_deterioration, run_auto_funnel
    calls = {"n": 0}

    def _flaky_eval(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient_after_claim")
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(research_mod, "evaluate_l3_deterioration", _flaky_eval)
    res1 = orig_funnel(lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True, max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec])
    assert res1["judged_l3"] == []
    assert "transient_after_claim" in ";".join(res1["errors"])
    _assert_zero_l3_and_receipts(shadow_db, ledger_db, "transient_strat")
    monkeypatch.setattr(
        research_mod, "run_auto_funnel",
        lambda lk, sh, dt, **_kw: orig_funnel(lk, sh, dt, trial_ledger_db=ledger_db, auto_judge=True, max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec]),
    )
    cfg = SchedulerConfig(
        shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir,
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards", dashboard_output=tmp_path / "dash.html",
        now_fn=lambda: datetime(2024, 6, 20, 19, 0, tzinfo=BJT), trading_day_checker=lambda _dt: True, lake_confirmed_checker=lambda _dt: True,
    )
    eod_retry = DailyScheduler(cfg).run_eod_promotion_check(dates[-1], candidates=[])
    assert eod_retry["done"] is True
    assert eod_retry["auto_funnel"]["errors"] == []
    assert eod_retry["auto_funnel"]["judged_l3"] == ["transient_strat"]
    _assert_cohort_receipt_count(ledger_db, 1)
    dates_ext = _build_synthetic_lake(lake_dir, n_days=485)
    res3 = orig_funnel(lake_dir, shadow_db, dates_ext[-1], trial_ledger_db=ledger_db, auto_judge=True, max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec])
    assert res3["errors"] == []
    assert res3["judged_l3"] == []
    _assert_cohort_receipt_count(ledger_db, 1)


def _assert_post_claim_counts(ledger_db: Path, expected_claims: int) -> None:
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        counts = tuple(
            conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in ("cohort_claims", "cohort_consumptions", "cohort_receipts", "l3_receipt_bindings")
        )
    assert counts == (expected_claims, 0, 0, 0)


def test_post_claim_crash_inside_consume_cohort_fails_closed_without_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    spec = _make_spec("post_claim_strat", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    orig_consume = TrialLedger.consume_cohort

    def _crash_after_claim(self: TrialLedger, cohort_id: str, eval_batch_fn: Any) -> Any:
        return orig_consume(self, cohort_id, lambda _s: (_ for _ in ()).throw(RuntimeError("crash_after_durable_claim")))

    monkeypatch.setattr(TrialLedger, "consume_cohort", _crash_after_claim)
    res1 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert res1["judged_l3"] == [] and "crash_after_durable_claim" in ";".join(res1["errors"])
    _assert_post_claim_counts(ledger_db, 1)
    monkeypatch.setattr(TrialLedger, "consume_cohort", orig_consume)
    res2 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert res2["judged_l3"] == [] and res2["l3_status"] in ("LOCKBOX_WINDOW_OVERLAP", "SKIPPED")
    _assert_post_claim_counts(ledger_db, 1)
