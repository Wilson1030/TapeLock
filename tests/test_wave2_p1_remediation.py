"""Wave-2 PED v6.0 remediation regression tests (14 P1s + 2 P2 hardening items).

Each test locks one reported defect so the exact failure mode cannot come back:
reservation accounting, guardrail fail-closed provenance/settle quality, execution-day
lookahead, DSR/PBO wiring, plan parity, eval cache identity, calendar tail, fee-accurate
realised PnL, sell-proceeds reserve, and IPO price-limit inputs.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, timedelta, timezone
from decimal import Decimal
import hashlib
import sqlite3
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pytest

from tapelock.engine import apply_fill
from tapelock.events import _next_trading_day, resolve_pit_effective_trade_date
from tapelock.judge import JudgeVerdict, TrialLedger, evaluate_candidate
from tapelock.lake import _extend_calendar_forward
from tapelock.models import Lot, MatchDecision, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.research import (
    _build_plan_for_strategy,
    _ledger_n_trials,
    _l2_peer_pbo_matrix,
    _plan_signal_row,
    _row_to_market_bar,
    run_backtest,
    run_evolve,
)
from tapelock.rules import get_price_limits
from tapelock.sandbox import SELL_PROCEEDS_DRIFT_RESERVE_RATE, AnonymizedPanel, BacktestHarness
from tapelock.scheduler import DailyScheduler
from tapelock.shadow import ShadowLedger
from tapelock.strategies.passive_null import _mapping_to_quote_bar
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


# ---------------------------------------------------------------------------
# 1. B-P1-2: weekly reservations are week/track/bot scoped and never bypass caps
# ---------------------------------------------------------------------------


def test_reservations_scope_duplicate_by_week_track_bot_and_expire_prior_weeks(tmp_path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    first = ledger.reserve_weekly_trial("bot_a", "A", "hash_x", trade_date="2026-01-05")
    assert first["reserved"] is True

    # Same hash on another track in the same week is a distinct reservation.
    other_track = ledger.reserve_weekly_trial("bot_b", "B", "hash_x", trade_date="2026-01-05")
    assert other_track["reserved"] is True and other_track["duplicate_hash"] is False

    # Next week: the stale unconsumed reservation is expired and the hash can run again.
    next_week = ledger.reserve_weekly_trial("bot_a", "A", "hash_x", trade_date="2026-01-12")
    assert next_week["reserved"] is True and next_week["reason"] == "OK"
    with closing(sqlite3.connect(str(tmp_path / "ledger.db"))) as conn:
        rows = conn.execute(
            "SELECT iso_year_week, status, reason FROM trial_reservations ORDER BY reservation_id"
        ).fetchall()
    assert any(st == "EXPIRED" and "PRIOR_WEEK_UNCONSUMED" in rsn for _, st, rsn in rows)


def test_resumed_reservation_still_respects_weekly_caps(tmp_path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    assert ledger.reserve_weekly_trial("bot_a", "A", "hash_1", trade_date="2026-07-06")["reserved"] is True
    # Switching to steady-state caps (bot_cap=1) must not let the resume path bypass the cap.
    ledger.record_incumbent_state("A", "incumbent", "cand_live", "ACTIVE")
    other = ledger.reserve_weekly_trial("bot_a", "A", "hash_2", trade_date="2026-07-06")
    assert other["reserved"] is False and "WEEKLY_BOT_CAP_REACHED" in other["reason"]
    resumed = ledger.reserve_weekly_trial("bot_a", "A", "hash_1", trade_date="2026-07-06")
    assert resumed["reserved"] is True and resumed["reason"] == "RESUMED_UNCONSUMED_RESERVATION"
    # Fill the global steady-state cap (3) with distinct bots, then the 4th must queue.
    assert ledger.reserve_weekly_trial("bot_c", "A", "hash_3", trade_date="2026-07-06")["reserved"] is True
    blocked = ledger.reserve_weekly_trial("bot_d", "A", "hash_4", trade_date="2026-07-06")
    assert blocked["reserved"] is True
    overflow = ledger.reserve_weekly_trial("bot_e", "A", "hash_5", trade_date="2026-07-06")
    assert overflow["reserved"] is False and "WEEKLY_GLOBAL_CAP_REACHED" in overflow["reason"]


# ---------------------------------------------------------------------------
# 2/3. B-P1-3 + B-P1-7: guardrail provenance and settle-quality fail closed
# ---------------------------------------------------------------------------


def _seed_nav(shadow_db, arm: str, returns: List[float], *, quality: str = "CLEAN", start: date | None = None) -> None:
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for i, r in enumerate(returns):
            dt = ((start or date(2026, 1, 5)) + timedelta(days=i)).isoformat()
            conn.execute(
                "INSERT OR REPLACE INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, "
                "total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) "
                "VALUES (?, 'A', ?, 1000000.0, 0.0, 1000000.0, ?, 0.0, 0.0, 0.0, ?, '', ?)",
                (dt, arm, r, quality, f"{dt}T15:00:00+08:00"),
            )


def _seed_provenance(shadow_db, dates: List[str], valid: int = 1) -> None:
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for dt in dates:
            conn.execute(
                "INSERT OR REPLACE INTO shadow_session_provenance "
                "(trade_date, captured_at, provenance_status, provenance_valid, max_quote_age_sec, checked_count) "
                "VALUES (?, ?, 'VERIFIED_1440', ?, 5.0, 2)",
                (dt, f"{dt}T14:40:05+08:00", valid),
            )


def test_guardrail_missing_provenance_fails_closed_as_risk_block(tmp_path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date="2026-01-05")
    _seed_nav(shadow_db, "incumbent", [0.001] * 25)  # healthy, no provenance rows at all
    _seed_nav(shadow_db, "passive_null", [0.0] * 25)
    _seed_nav(shadow_db, "cash", [0.0] * 25)
    res = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A")
    assert res["risk_block"] is True
    assert res["state"] == "RISK_BLOCKED"
    assert res["e_values"]["vs_cash"]["e_value"] <= 1.0  # no demotion from missing provenance

    dates = [(date(2026, 1, 5) + timedelta(days=i)).isoformat() for i in range(25)]
    _seed_provenance(shadow_db, dates, valid=1)
    res_clean = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A")
    assert res_clean["risk_block"] is False and res_clean["state"] == "ACTIVE"


def test_guardrail_and_eod_funnel_ignore_non_clean_settlements(tmp_path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("cand_a",), started_date="2026-01-05")
    _seed_nav(shadow_db, "incumbent", [0.001] * 12)
    _seed_nav(shadow_db, "passive_null", [0.0] * 12)
    _seed_nav(shadow_db, "cash", [0.0] * 12)
    bad_start = date(2026, 1, 17)  # after the 12 clean sessions
    _seed_nav(shadow_db, "incumbent", [-0.02] * 25, quality="MISSING_PRICE", start=bad_start)
    _seed_nav(shadow_db, "passive_null", [0.0] * 25, quality="MISSING_PRICE", start=bad_start)
    _seed_nav(shadow_db, "cash", [0.0] * 25, quality="MISSING_PRICE", start=bad_start)
    dates = [(date(2026, 1, 5) + timedelta(days=i)).isoformat() for i in range(45)]
    _seed_provenance(shadow_db, dates, valid=1)

    res = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A")
    assert res["demote"] is False  # the -2%/day MISSING_PRICE rows never enter the stream

    conn = sqlite3.connect(f"file:{shadow_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cand = DailyScheduler._build_arm_eod_candidate(conn, "A", "incumbent", "2026-12-31", {})
    finally:
        conn.close()
    assert cand["dev_returns"] == pytest.approx([0.001] * 12)


def test_missing_price_settlement_does_not_report_a_clean_return(tmp_path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    ledger.init_arena(
        track_a_cash=Decimal("50000.00"),
        starting_lots_a=(("sh.600030", Lot(1000, Decimal("20.0000"), "2026-11-20", "2026-11-20")),),
        initial_prices={"sh.600030": Decimal("20.00")},
        started_date="2026-12-01",
    )
    ledger.run_shadow_session(
        "2026-12-02",
        {"sh.600030": QuoteBar("sh.600030", "2026-12-02", Decimal("21.00"), Decimal("21.00"), Decimal("20.00"), close=Decimal("21.00"), in_universe=True, is_closing_auction=True)},
        provenance_kind="eod_close", captured_at_bjt="2026-12-02T15:30:00+08:00",
    )
    # A holding that never received a quote (or stale close) must fall back to MISSING_PRICE
    # and must not book a return from the avg_cost basis.
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'incumbent', 'sz.000002', 500, '10.0000', '2026-11-20', '2026-11-20', '0.00')"
        )
    ledger.run_shadow_session("2026-12-03", {}, provenance_kind="eod_close", captured_at_bjt="2026-12-03T15:30:00+08:00")
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = conn.execute(
            "SELECT trade_date, daily_return, settle_quality FROM shadow_daily_nav "
            "WHERE track='A' AND arm_id='incumbent' ORDER BY trade_date"
        ).fetchall()
    by_dt = {r[0]: (r[1], r[2]) for r in rows}
    assert by_dt["2026-12-03"][1] == "MISSING_PRICE"
    assert by_dt["2026-12-03"][0] == 0.0


# ---------------------------------------------------------------------------
# 4. A-P1-2: execution-day quotes lag in_universe / adv_20d to t-1
# ---------------------------------------------------------------------------


def _tiny_panel(elig_by_day: List[List[bool]], adv_by_day: List[List[float]]) -> AnonymizedPanel:
    t_len, n_len = len(elig_by_day), len(elig_by_day[0])
    return AnonymizedPanel(
        trade_dates=tuple(f"2026-03-{i + 2:02d}" for i in range(t_len)),
        codes=tuple(f"sh.60000{j}" for j in range(n_len)),
        feature_names=("x",), tensor=np.zeros((t_len, n_len, 1)),
        buy_eligible=np.asarray(elig_by_day, dtype=bool),
        close_prices=np.full((t_len, n_len), 10.0), open_prices=np.full((t_len, n_len), 10.0),
        high_prices=np.full((t_len, n_len), 10.2), low_prices=np.full((t_len, n_len), 9.8),
        preclose_prices=np.full((t_len, n_len), 10.0), ex_rights_ref_prices=np.full((t_len, n_len), 10.0),
        amounts=np.full((t_len, n_len), 2.0e8), median_amount_20d=np.asarray(adv_by_day, dtype=np.float64),
        is_suspended=np.zeros((t_len, n_len), dtype=bool), is_st=np.zeros((t_len, n_len), dtype=bool),
        trading_day_index=np.full((t_len, n_len), 100.0),
    )


def test_execution_day_quotes_lag_eligibility_and_liquidity() -> None:
    panel = _tiny_panel(
        [[False, True], [True, False]],
        [[1.0e8, 2.0e8], [3.0e8, 4.0e8]],
    )
    harness = BacktestHarness()
    _, q0, _ = harness._build_single_quote(panel, 0, 1, panel.trade_dates[0])
    assert q0.in_universe is True and float(q0.adv_20d) == pytest.approx(2.0e8)
    _, q1, _ = harness._build_single_quote(panel, 1, 0, panel.trade_dates[1])
    # Day 1 quote reports day-0 eligibility and day-0 liquidity, never the same-day values.
    assert q1.in_universe is False
    assert float(q1.adv_20d) == pytest.approx(1.0e8)


# ---------------------------------------------------------------------------
# 5. A-P1-3 + B-P1-5: L2 DSR n_trials, L2 PBO peers, L3 receipt require_pbo
# ---------------------------------------------------------------------------


def test_ledger_n_trials_reads_existing_ledger_without_creating_files(tmp_path) -> None:
    missing = tmp_path / "nope" / "ledger.db"
    assert _ledger_n_trials(missing) == 1
    assert not missing.exists()

    ledger = TrialLedger(tmp_path / "ledger.db")
    verdict = JudgeVerdict("c1", "fam", "combined", 0.01, 0.96, 1.0, 0.1, 1, True, {}, {})
    ledger.register_trial(
        strategy_family="fam", feature_mode="combined", source_code="def score(p):\n    return p",
        verdict=verdict, params={},
    )
    assert _ledger_n_trials(tmp_path / "ledger.db") == 1


def test_l2_dsr_uses_ledger_trial_count_and_pbo_uses_distinct_peers(tmp_path, monkeypatch) -> None:
    import tapelock.research as research_mod

    lake_dir = tmp_path / "lake"
    shadow_db = tmp_path / "shadow.db"
    dates = _build_small_lake(lake_dir, n_days=360)
    ledger_db = tmp_path / "ledger.db"
    ledger = TrialLedger(ledger_db)
    reg = StrategyRegistry(shadow_db)
    for i in range(4):
        src_i = f"def score(p):\n    return p + {i}"
        sha_i = hashlib.sha256(src_i.encode("utf-8")).hexdigest()
        reg.register_candidate(
            StrategySpec(f"c{i}", f"c{i}", f"c{i}", src_i, lambda _p: np.zeros((1, 1)), {}, ("A",)),
            source="test",
        )
        reg.record_verdict(f"c{i}", "sandbox_l2", True, {"source_sha256": sha_i, "oos_days": 63, "end_date": dates[0]})
        verdict = JudgeVerdict(f"c{i}", "fam", "combined", 0.01, 0.96, 1.0, 0.1, 1, True, {}, {}, status="PASSED", track="A")
        ledger.register_trial(
            strategy_family="fam", feature_mode="combined", source_code=src_i,
            verdict=verdict, params={},
        )

    captured: Dict[str, Any] = {}
    orig_dsr = research_mod.compute_deflated_sharpe_ratio

    def _spy_dsr(returns, *, n_trials=1, trial_sr_variance=None):
        captured["n_trials"] = n_trials
        return orig_dsr(returns, n_trials=n_trials, trial_sr_variance=trial_sr_variance)

    orig_pbo = research_mod.compute_eligible_pbo

    def _spy_pbo(matrix, **kwargs):
        captured["pbo_cols"] = matrix.shape[1]
        return orig_pbo(matrix, **kwargs)

    monkeypatch.setattr(research_mod, "compute_deflated_sharpe_ratio", _spy_dsr)
    monkeypatch.setattr(research_mod, "compute_eligible_pbo", _spy_pbo)

    spec = _spec("w2_cand", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    res = run_backtest(
        spec, lake_dir, shadow_db, dates[0], dates[-1],
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, ledger_db=ledger_db,
    )
    assert res["errors"] == []
    assert captured["n_trials"] == 5  # 4 distinct L2-provenanced hashes (via append-only registry) + current candidate hash
    assert res["pbo"] is None and "pbo_cols" not in captured  # <4 distinct real strategies -> null/non-veto


def test_l2_peer_pbo_matrix_returns_none_for_indistinguishable_streams() -> None:
    # Nothing is buy-eligible, so neither the strategy nor the passive-null benchmark trades.
    panel = _tiny_panel([[False, False]] * 10, [[2.0e8, 2.0e8]] * 10)
    from tapelock.sandbox import BacktestResult

    flat = BacktestResult("cap100_slip15", panel.trade_dates, np.ones(10), np.zeros(10), Decimal("0"), Decimal("0"))
    assert _l2_peer_pbo_matrix(panel, {"cap100_slip15": flat}, track="A", corp=None) is None


def test_cohort_receipt_rejects_missing_pbo_when_peers_existed(tmp_path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    lb_dates = [d for d in _trading_dates("2026-01-05", 80)][:60]
    specs = [
        {"candidate_id": "needs_pbo", "track": "A", "policy_hash": "h1"},
        {"candidate_id": "no_peers", "track": "A", "policy_hash": "h2"},
    ]
    ledger.seal_cohort("cohort_pbo", specs, lb_dates)
    verdicts = {
        ("needs_pbo", "A", "h1"): JudgeVerdict(
            "needs_pbo", "fam", "combined", 0.03, 0.99, 2.0, None, 1, True, {}, {}, require_pbo=True,
        ),
        ("no_peers", "A", "h2"): JudgeVerdict(
            "no_peers", "fam", "combined", 0.03, 0.99, 2.0, None, 1, True, {}, {}, require_pbo=False,
        ),
    }
    ledger.consume_cohort("cohort_pbo", lambda _info: verdicts)
    with closing(ledger._connect()) as conn:
        rows = {r["candidate_id"]: int(r["passed"]) for r in conn.execute("SELECT candidate_id, passed FROM cohort_receipts")}
    assert rows == {"needs_pbo": 0, "no_peers": 1}


def test_evaluate_candidate_marks_require_pbo_on_verdict() -> None:
    rng = np.random.default_rng(3)
    strat = {"s": rng.normal(0.004, 0.006, 120)}
    null = {"s": rng.normal(0.0, 0.006, 120)}
    peers = np.column_stack([
        strat["s"], rng.normal(0.001, 0.006, 120), rng.normal(-0.001, 0.006, 120), rng.normal(0.002, 0.006, 120),
    ])
    verdict = evaluate_candidate(strat, null, peer_returns_matrix=peers, require_pbo=True, n_bootstrap=200)
    assert verdict.require_pbo is True and verdict.pbo is not None


# ---------------------------------------------------------------------------
# 6. A-P1-8: run_evolve cannot bypass cohort sealing / overlap guards
# ---------------------------------------------------------------------------


def test_run_evolve_routes_through_ledger_db_cohort_sealing(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_small_lake(lake_dir, n_days=420)
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "evolve_ledger.db"
    spec = _spec("ev_cand", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    kwargs = dict(
        max_symbols=4, judge_top_k=1, lockbox_start=dates[-60], lockbox_end=dates[-1],
        dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
        ledger_db=ledger_db,
    )
    first = run_evolve(lake_dir, shadow_db, dates[0], dates[-61], **kwargs)
    assert len(first["judge_results"]) == 1
    second = run_evolve(lake_dir, shadow_db, dates[0], dates[-61], **kwargs)
    assert any("COHORT_LOCKBOX_ERROR" in r for r in second["judge_results"][0]["reject_reasons"])
    assert ledger_db.exists()


# ---------------------------------------------------------------------------
# 7. A-P1-1: causal lcb_gross_h for Track B
# ---------------------------------------------------------------------------


def _track_b_panel(n_days: int) -> AnonymizedPanel:
    close = np.tile(np.linspace(10.0, 14.0, n_days)[:, None], (1, 1))
    pre = np.vstack([np.full((1, 1), 10.0), close[:-1]])
    return AnonymizedPanel(
        trade_dates=tuple(d for d in _trading_dates("2026-01-05", n_days)),
        codes=("sh.600030",), feature_names=("x",), tensor=np.zeros((n_days, 1, 1)),
        buy_eligible=np.ones((n_days, 1), dtype=bool),
        close_prices=close, open_prices=close, high_prices=close, low_prices=close,
        preclose_prices=pre, ex_rights_ref_prices=pre,
        amounts=np.full((n_days, 1), 2.0e8), median_amount_20d=np.full((n_days, 1), 2.0e8),
        is_suspended=np.zeros((n_days, 1), dtype=bool), is_st=np.zeros((n_days, 1), dtype=bool),
        trading_day_index=np.full((n_days, 1), 100.0),
    )


def test_causal_lcb_series_uses_only_past_sessions() -> None:
    panel = _track_b_panel(60)
    weights = np.ones((60, 1))
    base = BacktestHarness.causal_lcb_gross_h_series(panel, weights)
    mutated = panel
    mutated.close_prices = panel.close_prices.copy()
    mutated.close_prices[40:] = 99.0  # future shock
    after = BacktestHarness.causal_lcb_gross_h_series(mutated, weights)
    assert np.allclose(base[:41], after[:41])
    assert base[0] == 0.0 and base[5] == 0.0  # fail-closed before enough history


def test_track_b_backtest_enters_positions_with_causal_lcb() -> None:
    panel = _track_b_panel(60)
    weights = np.ones((60, 1)) * 0.98
    with_auto = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, weights, track_mode="B", is_alpha_incumbent=True, is_passive_null=False,
        auto_lcb_gross_h=True,
    )
    without = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, weights, track_mode="B", is_alpha_incumbent=True, is_passive_null=False,
    )
    assert any(d.status == "FILLED" and d.side == "BUY" for d in with_auto.decisions)
    assert not any(d.status == "FILLED" for d in without.decisions)


def test_live_track_b_plan_carries_causal_lcb_gross_h(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_small_lake(lake_dir, n_days=200, trending=True)
    spec = _spec("b_plan", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_20d']))\n")
    plan = _build_plan_for_strategy(
        dates[-1], lake_dir, "b_plan", "B", "incumbent", 300, 4, lambda _sid: spec,
    )
    assert plan is not None
    assert "lcb_gross_h" in plan and plan["lcb_gross_h"] >= 0.0
    plan_a = _build_plan_for_strategy(
        dates[-1], lake_dir, "b_plan", "A", "incumbent", 300, 4, lambda _sid: spec,
    )
    assert "lcb_gross_h" not in plan_a


# ---------------------------------------------------------------------------
# 8. A-P1-4: live plan parity with L2/L3 + no dt-2 staleness
# ---------------------------------------------------------------------------


def test_plan_signal_row_uses_last_closed_session_not_dt2() -> None:
    t_len = 10
    weights = np.zeros((t_len, 1))
    for i in range(t_len):
        weights[i, 0] = float(i)
    dates = [f"2026-05-{i + 1:02d}" for i in range(t_len)]
    # Lake ends at dt-1 (2026-05-09): the signal for session dt lives in the row of 2026-05-09
    # (shifted row index 7), never in the stale dt-2 row (6).
    row = _plan_signal_row(weights, dates[:-1], "2026-05-10")
    assert row is not None and float(row[0]) == 7.0
    # Lake already includes dt: session dt itself is the anchor -> shifted row index 8.
    row_with_dt = _plan_signal_row(weights, dates, "2026-05-10")
    assert row_with_dt is not None and float(row_with_dt[0]) == 8.0


def test_live_plan_applies_pit_free_float_band_and_window_budget(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_small_lake(lake_dir, n_days=140)
    fin_path = lake_dir / "fact_financials_pit.parquet"
    fin = pd.read_parquet(fin_path)
    fin.loc[fin["code"] == "sh.600030", "liqa_share"] = 1.0e11  # float_mcap far above 300e8
    fin.to_parquet(fin_path, index=False)
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        con.execute(f"CREATE OR REPLACE VIEW fact_financials_pit AS SELECT * FROM read_parquet('{fin_path.resolve().as_posix()}')")
    finally:
        con.close()

    spec = _spec("band_plan", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    plan = _build_plan_for_strategy(dates[-1], lake_dir, "band_plan", "A", "incumbent", 30, 500, lambda _sid: spec)
    assert plan is not None
    assert "sh.600030" not in plan["target_weights"]


# ---------------------------------------------------------------------------
# 9. A-P1-5: market bar keys feed passive_null preclose / PIT fields
# ---------------------------------------------------------------------------


def test_market_bar_row_exposes_preclose_and_pit_fields() -> None:
    row = {
        "code": "sh.600030", "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2,
        "preclose": 10.0, "amount": 2.0e8, "median_amount_20d": 1.9e8,
        "ex_rights_ref_price": 9.95, "tradestatus": 1, "is_st_clean": 0, "volume": 1.0e7,
    }
    sym, bar = _row_to_market_bar(row, "2026-05-06")
    assert sym == "sh.600030"
    assert bar["preclose"] == pytest.approx(10.0) and bar["pre_close"] == pytest.approx(10.0)
    assert bar["ex_rights_ref_price"] == pytest.approx(9.95)
    assert bar["median_amount_20d"] == pytest.approx(1.9e8)
    quote = _mapping_to_quote_bar("sh.600030", bar, "2026-05-06")
    assert quote is not None
    assert float(quote.prev_close) == pytest.approx(10.0)  # not silently defaulted to the close
    assert float(quote.ex_rights_ref_price) == pytest.approx(9.95)


# ---------------------------------------------------------------------------
# 10. A-P1-6: registry status transitions and L3 sha verification
# ---------------------------------------------------------------------------


def _spec(sid: str, code: str) -> StrategySpec:
    from tapelock.sandbox import compile_sanitized_policy

    return StrategySpec(
        strategy_id=sid, name=sid, description=sid, source_code=code,
        signal_fn=compile_sanitized_policy(code), params={"lookback": 5}, tracks=("A",),
    )


def test_registry_resets_status_on_source_change_and_revives_rejected(tmp_path) -> None:
    reg = StrategyRegistry(tmp_path / "shadow.db")
    v1 = _spec("s1", "def score(panel):\n    return cs_rank(panel['ret_5d'])\n")
    v2 = _spec("s1", "def score(panel):\n    return cs_rank(panel['ret_20d'])\n")
    reg.register_candidate(v1)
    reg.record_verdict("s1", "sandbox_l2", True, {"passed": True})
    assert reg.list_strategies()[0]["status"] == "PASSED"

    reg.register_candidate(v2)  # source changed -> must require re-evaluation
    assert reg.list_strategies()[0]["status"] == "CANDIDATE"

    reg.record_verdict("s1", "sandbox_l2", False, {"passed": False})
    assert reg.list_strategies()[0]["status"] == "REJECTED"
    reg.record_verdict("s1", "judge_l3", True, {"promoted": True, "source_sha256": "sha_v2"})
    assert reg.list_strategies()[0]["status"] == "PASSED"


def test_registry_refuses_to_pin_arm_when_sha_lacks_l3_pass(tmp_path) -> None:
    reg = StrategyRegistry(tmp_path / "shadow.db")
    spec = _spec("pin_me", "def score(panel):\n    return cs_rank(panel['ret_5d'])\n")
    reg.register_candidate(spec)
    reg.record_verdict("pin_me", "judge_l3", True, {"promoted": True, "source_sha256": "some_other_sha"})
    with pytest.raises(ValueError, match="does not match"):
        reg.set_active_arm_strategy("A", "challenger_pin_me", "pin_me")

    reg.record_verdict(
        "pin_me", "judge_l3", True,
        {"promoted": True, "source_sha256": reg.list_strategies()[0]["source_sha256"]},
    )
    bound = reg.set_active_arm_strategy("A", "challenger_pin_me", "pin_me")
    assert bound["strategy_id"] == "pin_me"


# ---------------------------------------------------------------------------
# 11. A-P1-7: eval cache keyed by window / track / symbol budget
# ---------------------------------------------------------------------------


def test_funnel_reevaluates_when_window_track_or_symbol_budget_changes(tmp_path) -> None:
    from tapelock.research import run_auto_funnel

    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_small_lake(lake_dir, n_days=120)
    spec = _spec("cache_cand", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    first = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=False,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert first["evaluated_l2"] == ["cache_cand"]
    same = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=False,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert same["evaluated_l2"] == []  # identical identity -> cached
    wider = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=False,
        max_symbols=3, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: [spec],
    )
    assert wider["evaluated_l2"] == ["cache_cand"]  # different symbol budget -> re-evaluated


# ---------------------------------------------------------------------------
# 12. B-P1-6: calendar tail synthesis for post-close / DATE_ONLY announcements
# ---------------------------------------------------------------------------


def test_next_trading_day_synthesises_beyond_calendar_coverage() -> None:
    known = ["2026-02-12", "2026-02-13"]
    # 2026-02-16..2026-02-23 are statutory holidays -> next session is 2026-02-24
    assert _next_trading_day("2026-02-13", known) == "2026-02-24"
    assert _next_trading_day("2026-02-11", known) == "2026-02-12"


def test_calendar_extension_projects_holidays_and_weekends() -> None:
    df = pd.DataFrame([
        {"calendar_date": "2026-02-12", "is_trading_day": 1},
        {"calendar_date": "2026-02-13", "is_trading_day": 1},
    ])
    out = _extend_calendar_forward(df, "2026-02-13", extra_days=12)
    flags = dict(zip(out["calendar_date"], out["is_trading_day"]))
    assert flags["2026-02-14"] == 0  # Saturday
    assert flags["2026-02-17"] == 0  # Spring Festival holiday
    assert flags["2026-02-24"] == 1  # first session after the holiday


def test_date_only_announcement_on_last_known_session_resolves_next_day() -> None:
    trading_dates = ["2026-02-11", "2026-02-12", "2026-02-13"]
    eff = resolve_pit_effective_trade_date(
        ann_date="2026-02-13", ann_ts=None, ts_precision="DATE_ONLY", first_seen_ts=None,
        trading_dates=trading_dates,
    )
    assert eff == "2026-02-24"


# ---------------------------------------------------------------------------
# 13. B-P1-8: entry-fee-aware realised PnL and unclamped negative proceeds
# ---------------------------------------------------------------------------


def test_sell_fill_net_pnl_includes_entry_fee_and_negative_proceeds_debit_cash() -> None:
    pf = PortfolioState(bot_id="b", cash_balance=Decimal("100000.00"), initial_cash=Decimal("100000.00"))
    buy = MatchDecision(1, "b", "sh.600030", "BUY", "FILLED", Decimal("10.00"), 1000,
                        Decimal("10000.00"), Decimal("5.00"), Decimal("0.00"))
    pf = apply_fill(pf, buy, "2026-05-06")
    lot = pf.positions["sh.600030"].lots[0]
    assert float(lot.entry_fee) == pytest.approx(5.0)

    from tapelock.engine import unlock_t1_positions

    pf = unlock_t1_positions(pf, "2026-05-07")
    sell = MatchDecision(2, "b", "sh.600030", "SELL", "FILLED", Decimal("10.00"), 1000,
                         Decimal("10000.00"), Decimal("5.50"), Decimal("0.00"))
    after = apply_fill(pf, sell, "2026-05-07")
    trade = after.realized_trades[-1]
    assert float(trade.gross_pnl) == pytest.approx(0.0)
    assert float(trade.net_pnl) == pytest.approx(-5.00 - 5.50)  # exit fee + allocated entry fee

    # Negative net proceeds (dividend tax + fee above notional) must debit the account.
    pf2 = PortfolioState(
        bot_id="b", cash_balance=Decimal("1000.00"), initial_cash=Decimal("1000.00"),
        positions={"sh.600030": PositionState("sh.600030", [
            Lot(qty=100, cost_price=Decimal("10.0000"), buy_date="2026-05-06",
                unlock_after_date="2026-05-06", pending_cash_div=Decimal("1000.00"), entry_fee=Decimal("5.00"))
        ], 100, 100, Decimal("10.0000"))},
    )
    pf2.positions["sh.600030"].recompute_aggregates(trade_date="2026-05-07")
    tiny_sell = MatchDecision(3, "b", "sh.600030", "SELL", "FILLED", Decimal("0.50"), 100,
                              Decimal("50.00"), Decimal("5.00"), Decimal("0.00"))
    after2 = apply_fill(pf2, tiny_sell, "2026-05-07")
    div_tax = float(after2.realized_trades[-1].dividend_tax)
    assert div_tax > 0.0
    expected_cash = Decimal("1000.00") + Decimal("50.00") - Decimal("5.00") - Decimal(str(div_tax))
    assert float(after2.cash_balance) == pytest.approx(float(expected_cash))
    assert float(after2.cash_balance) < 1000.0  # debited, not clamped at zero proceeds


# ---------------------------------------------------------------------------
# 14. P2: A-P1-9 sell projection reserves dividend tax + intraday drift
# ---------------------------------------------------------------------------


def test_track_a_sell_projection_deducts_dividend_tax_and_drift_reserve() -> None:
    lot = Lot(qty=1000, cost_price=Decimal("10.0000"), buy_date="2026-05-06",
              unlock_after_date="2026-05-06", pending_cash_div=Decimal("500.00"))
    pos = PositionState("sh.600030", [lot], 1000, 1000, Decimal("10.0000"))
    pf = PortfolioState("A:incumbent", cash_balance=Decimal("0.00"), initial_cash=Decimal("20000.00"),
                        positions={"sh.600030": pos})
    quotes = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-07", Decimal("10.00"), Decimal("10.00"), Decimal("10.00"),
                              close=Decimal("10.00"), ex_rights_ref_price=Decimal("10.00"), in_universe=True),
    }
    order = OrderRequest(1, "A:incumbent", "2026-05-07", "sh.600030", "SELL", "CLOSING_AUCTION", 1000)
    harness = BacktestHarness()
    projected = harness._project_portfolio_after_sells(pf, [order], quotes, 0.0015)

    from tapelock.rules import calc_fee, q2

    price = q2(Decimal("10.00") * (Decimal("1") - Decimal("0.0015")))
    notional = q2(price * Decimal(1000))
    fee = calc_fee(notional, "SELL")
    reserve = q2(notional * Decimal(str(SELL_PROCEEDS_DRIFT_RESERVE_RATE)))
    from tapelock.engine import _estimate_sell_dividend_tax

    div_tax = _estimate_sell_dividend_tax(pos, 1000, "2026-05-07")
    assert div_tax > 0 and reserve > 0
    expected = q2(notional - fee - reserve - div_tax)
    assert projected.cash_balance == expected
    # The reserve and tax make the projection strictly smaller than fee-only proceeds.
    assert projected.cash_balance < q2(notional - fee)


# ---------------------------------------------------------------------------
# 15. P2: B-P1-9 IPO price limits require an explicit trading_day_index
# ---------------------------------------------------------------------------


def test_ipo_price_limits_require_explicit_day_index_but_ipo_day1_defaults() -> None:
    # IPO_DAY1 keeps defaulting to day 1 -> pre-registration ±44% / -36% caps
    up, down = get_price_limits("sh", "2021-06-01", Decimal("10.00"), "IPO_DAY1")
    assert (up, down) == (Decimal("14.40"), Decimal("6.40"))
    # Generic IPO without a trading_day_index falls through to standard ±10% limits
    up2, down2 = get_price_limits("sh", "2021-06-01", Decimal("10.00"), "IPO")
    assert (up2, down2) == (Decimal("11.00"), Decimal("9.00"))
    # Registration-era IPO with explicit day index keeps the 5-day no-limit window
    assert get_price_limits("sh", "2024-06-01", Decimal("20.00"), "IPO", trading_day_index=3) == (None, None)
    assert get_price_limits("sh", "2024-06-01", Decimal("20.00"), "IPO", trading_day_index=6) == (
        Decimal("22.00"), Decimal("18.00"),
    )


# ---------------------------------------------------------------------------
# shared synthetic lake fixture
# ---------------------------------------------------------------------------


_LAKE_CODES = ("sh.600000", "sh.600030", "sz.000001", "sz.000002")


def _lake_bar_rows(dates: List[str], *, trending: bool) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(29)
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(_LAKE_CODES):
        px = 10.0 + j * 2.5
        for t, dt in enumerate(dates):
            drift = 0.006 if trending else (0.0028 if j == 1 else 0.0002 * (j - 1))
            ret = drift + float(rng.normal(0.0, 0.004 if trending else 0.011))
            pre = px
            px = max(2.5, round(pre * (1.0 + ret), 2))
            amt = float((120_000_000.0 + j * 25_000_000.0) * (1.0 + 0.1 * np.sin(t)))
            rows.append({
                "trade_date": dt, "code": code, "open": round(pre * (1.0 + 0.2 * ret), 2),
                "high": round(max(pre, px) * 1.01, 2), "low": round(min(pre, px) * 0.99, 2),
                "close": px, "preclose": pre, "volume": amt / px, "amount": amt,
                "turn": 1.5 + 0.2 * j, "tradestatus": 1, "is_st_clean": 0,
            })
    return rows


def _build_small_lake(lake_dir, n_days: int, *, trending: bool = False) -> List[str]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    codes = _LAKE_CODES
    rows = _lake_bar_rows(dates, trending=trending)
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bfq_dir / "part-0.parquet", index=False)
    pd.DataFrame([{"code": c, "name": f"S{i}", "ipo_date": "2010-01-01"} for i, c in enumerate(codes)]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    pd.DataFrame([{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]).to_parquet(
        lake_dir / "fact_financials_pit.parquet", index=False
    )
    events_dir = lake_dir / "fact_cninfo_events" / "year=2024"
    events_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "code": codes[1], "event_type": "BUYBACK", "direction": 1.0, "magnitude": 0.5,
        "effective_trade_date": dates[5], "first_seen_ts": f"{dates[4]}T18:00:00+08:00",
        "source_id": "ev_1", "ann_date": dates[4], "title": "回购股份公告",
    }]).to_parquet(events_dir / "part-0.parquet", index=False)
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
