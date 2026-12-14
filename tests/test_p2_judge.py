"""P2 L3 Immutable Trial Ledger, Dual-Comparator J(pi) Judge, DSR, CSCV/PBO & WF-CV tests."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from tapelock.events import extract_event_features
from tapelock.judge import (
    LockboxAlreadyBurnedError,
    TrialLedger,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    evaluate_candidate,
    purged_walk_forward_splits,
    run_paired_ablation,
)
from tapelock.sandbox import DEFAULT_STRESS_SCENARIOS, BacktestHarness, build_anonymized_panel
from tapelock.universe import filter_buy_universe


SCENARIOS = ("cap100_slip15", "cap050_slip15", "cap100_slip40", "cap050_slip40")


def test_negative_control_random_noise_strategies_zero_percent_promotion():
    rng = np.random.default_rng(12345)
    t_len = 260
    passive = {s: rng.normal(0.0002, 0.012, size=t_len) for s in SCENARIOS}

    promoted_count = 0
    for trial_idx in range(20):
        # Pure random noise strategies with realistic fee/slippage drag (-5 bps/day)
        noise = {s: rng.normal(-0.0002, 0.012, size=t_len) for s in SCENARIOS}
        verdict = evaluate_candidate(
            noise,
            passive,
            candidate_id=f"noise_{trial_idx}",
            n_trials=trial_idx + 1,
            seed=100 + trial_idx,
            n_bootstrap=400,
        )
        if verdict.promoted:
            promoted_count += 1

    assert promoted_count == 0


def _scenario_dict(arr_fn):
    return {s: arr_fn() for s in SCENARIOS}


def test_dual_comparator_bear_market_beating_benchmark_while_losing_to_cash_fails():
    rng = np.random.default_rng(99)
    t_len = 250
    mkt = rng.normal(-0.0030, 0.008, size=t_len)
    passive = _scenario_dict(lambda: mkt + rng.normal(0.0, 0.001, size=t_len))
    bear_alpha = _scenario_dict(lambda: 0.3 * mkt + rng.normal(0.0001, 0.001, size=t_len))

    verdict = evaluate_candidate(bear_alpha, passive, n_trials=1, n_bootstrap=500, seed=7)
    assert verdict.pairwise_lcb["passive_null:cap100_slip15"] > 0.0
    assert verdict.pairwise_lcb["cash:cap100_slip15"] < 0.0
    assert verdict.j_pi < 0.0
    assert verdict.promoted is False

    bull_mkt = rng.normal(0.0030, 0.006, size=t_len)
    bull_null = _scenario_dict(lambda: bull_mkt + rng.normal(0.0, 0.001, size=t_len))
    lagging_strat = _scenario_dict(lambda: 0.3 * bull_mkt + rng.normal(0.0001, 0.001, size=t_len))
    verdict_bull = evaluate_candidate(lagging_strat, bull_null, n_trials=1, n_bootstrap=500, seed=7)
    assert verdict_bull.pairwise_lcb["cash:cap100_slip15"] > 0.0
    assert verdict_bull.pairwise_lcb["passive_null:cap100_slip15"] < 0.0
    assert verdict_bull.j_pi < 0.0
    assert verdict_bull.promoted is False


def test_dual_comparator_genuine_alpha_beats_both_comparators_and_promotes():
    rng = np.random.default_rng(100)
    t_len = 250
    strong_alpha = _scenario_dict(lambda: rng.normal(0.0035, 0.005, size=t_len))
    flat_null = _scenario_dict(lambda: rng.normal(0.0002, 0.005, size=t_len))
    verdict_win = evaluate_candidate(strong_alpha, flat_null, n_trials=1, n_bootstrap=500, seed=7)
    assert verdict_win.j_pi > 0.0
    assert verdict_win.dsr > 0.95
    assert verdict_win.promoted is True


def _assert_sqlite_append_only(db_path: Path, sql_stmt: str, params=()) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute(sql_stmt, params)
    finally:
        conn.close()


def _sample_verdict():
    rng = np.random.default_rng(1)
    return evaluate_candidate(
        {"cap100_slip15": rng.normal(0.002, 0.005, 120)},
        {"cap100_slip15": rng.normal(0.0, 0.005, 120)},
        n_trials=1, n_bootstrap=300,
    )


def test_immutable_trial_ledger(tmp_path: Path):
    db_path = tmp_path / "trial_ledger.sqlite"
    ledger = TrialLedger(db_path)
    assert ledger.n_trials == 0

    cid = ledger.register_trial(
        strategy_family="mom_v1", feature_mode="combined",
        source_code="def score(p): return p['ret_5d']", verdict=_sample_verdict(), params={"w": 5},
    )
    assert len(cid) == 64
    assert ledger.n_trials == 1
    assert ledger.is_registered(cid) is True
    _assert_sqlite_append_only(db_path, "UPDATE trials SET promoted = 0 WHERE candidate_id = ?", (cid,))
    _assert_sqlite_append_only(db_path, "DELETE FROM trials WHERE candidate_id = ?", (cid,))


def test_single_burn_blind_lockbox(tmp_path: Path):
    db_path = tmp_path / "lockbox_ledger.sqlite"
    ledger = TrialLedger(db_path)
    verdict = _sample_verdict()
    cid = ledger.register_trial(
        strategy_family="mom_v1", feature_mode="combined",
        source_code="def score(p): return p['ret_5d']", verdict=verdict, params={"w": 5},
    )
    lockbox_59 = [f"2026-01-{i:02d}" for i in range(1, 30)] + [f"2026-02-{i:02d}" for i in range(1, 31)]
    lockbox_60 = lockbox_59 + ["2026-03-01"]
    with pytest.raises(ValueError, match="60 trading days"):
        ledger.evaluate_lockbox(strategy_family="mom_v1", candidate_id=cid, lockbox_dates=lockbox_59, eval_fn=lambda: verdict)

    assert ledger.evaluate_lockbox(strategy_family="mom_v1", candidate_id=cid, lockbox_dates=lockbox_60, eval_fn=lambda: verdict) == verdict
    assert ledger.is_lockbox_burned("mom_v1") is True
    with pytest.raises(LockboxAlreadyBurnedError):
        ledger.evaluate_lockbox(strategy_family="mom_v1", candidate_id=cid, lockbox_dates=lockbox_60, eval_fn=lambda: verdict)
    _assert_sqlite_append_only(db_path, "UPDATE lockbox_burns SET promoted = 0")
    _assert_sqlite_append_only(db_path, "DELETE FROM lockbox_burns")


def test_concurrent_single_burn_lockbox_race(tmp_path: Path):
    import threading

    db_path = tmp_path / "concurrent_lockbox.sqlite"
    ledger = TrialLedger(db_path)
    verdict = _sample_verdict()
    cid = ledger.register_trial(
        strategy_family="race_v1", feature_mode="combined",
        source_code="def score(p): return p['ret_5d']", verdict=verdict,
    )
    lockbox_60 = [f"2026-01-{i:02d}" for i in range(1, 30)] + [f"2026-02-{i:02d}" for i in range(1, 31)] + ["2026-03-01"]

    entered = threading.Event()
    proceed = threading.Event()
    call_count = 0
    count_lock = threading.Lock()
    outcomes = []

    def slow_eval():
        nonlocal call_count
        with count_lock:
            call_count += 1
        entered.set()
        proceed.wait(timeout=5.0)
        return verdict

    def worker(wait_first: bool):
        if wait_first:
            entered.wait(timeout=5.0)
        try:
            res = ledger.evaluate_lockbox(
                strategy_family="race_v1", candidate_id=cid, lockbox_dates=lockbox_60, eval_fn=slow_eval
            )
            outcomes.append(("OK", res.j_pi))
        except LockboxAlreadyBurnedError:
            outcomes.append(("BURNED", None))

    t1 = threading.Thread(target=worker, args=(False,))
    t2 = threading.Thread(target=worker, args=(True,))
    t1.start()
    t2.start()
    entered.wait(timeout=5.0)
    # Give t2 time to attempt claim while t1 is still inside slow_eval
    import time
    time.sleep(0.15)
    proceed.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert call_count == 1
    assert sorted(o[0] for o in outcomes) == ["BURNED", "OK"]


def test_nan_and_inf_inputs_rejected_cleanly():
    rng = np.random.default_rng(5)
    valid = rng.normal(0.001, 0.01, size=60)
    nan_vec = valid.copy()
    nan_vec[10] = float("nan")
    inf_vec = valid.copy()
    inf_vec[5] = float("inf")

    for bad in (nan_vec, inf_vec, np.array([])):
        with pytest.raises(ValueError):
            compute_deflated_sharpe_ratio(bad, n_trials=1)
        with pytest.raises(ValueError):
            evaluate_candidate({"s1": bad}, {"s1": valid}, n_bootstrap=50)
        with pytest.raises(ValueError):
            evaluate_candidate({"s1": valid}, {"s1": bad}, n_bootstrap=50)

    bad_mat = rng.normal(0.0, 0.01, size=(64, 3))
    bad_mat[12, 1] = float("nan")
    with pytest.raises(ValueError):
        compute_cscv_pbo(bad_mat, n_blocks=8)
    with pytest.raises(ValueError):
        evaluate_candidate({"s1": valid}, {"s1": valid}, peer_returns_matrix=bad_mat, n_bootstrap=50)


def test_zero_dimensional_returns_raise_value_error():  # CHANGED
    valid = np.zeros(8)
    for bad in (np.array(np.nan), np.array(np.inf), np.array([])):
        with pytest.raises(ValueError):
            compute_deflated_sharpe_ratio(bad)
        with pytest.raises(ValueError):
            compute_cscv_pbo(bad)
        with pytest.raises(ValueError):
            evaluate_candidate({"s1": bad}, {"s1": valid})


def _assert_valid_split(sp) -> None:
    assert sp.train_start == 0
    assert sp.embargo_start == sp.train_end
    assert sp.test_start - sp.train_end >= 40
    assert sp.embargo_end == sp.test_start
    assert sp.test_end > sp.test_start
    assert sp.train_end <= sp.embargo_start <= sp.test_start


def test_purged_walk_forward_splits_40_day_embargo_non_overlap():
    with pytest.raises(ValueError, match="embargo_days"):
        purged_walk_forward_splits(n_days=300, train_min=100, test_block=40, embargo_days=39)

    splits = purged_walk_forward_splits(n_days=300, train_min=100, test_block=40, embargo_days=40)
    assert len(splits) >= 3
    for sp in splits:
        _assert_valid_split(sp)


def test_dsr_and_cscv_pbo_diagnostics():
    rng = np.random.default_rng(2026)
    r = rng.normal(0.0012, 0.01, size=252)
    dsr_1, sr = compute_deflated_sharpe_ratio(r, n_trials=1)
    dsr_500, _ = compute_deflated_sharpe_ratio(r, n_trials=500, trial_sr_variance=0.005)
    assert sr > 0.0
    assert 0.0 <= dsr_500 < dsr_1 <= 1.0

    # CSCV / PBO: 1 clear true-alpha column + 4 noise columns -> PBO near 0
    alpha_col = rng.normal(0.005, 0.005, size=(240, 1))
    noise_cols = rng.normal(0.0, 0.01, size=(240, 4))
    cscv_clean = compute_cscv_pbo(np.hstack([alpha_col, noise_cols]), n_blocks=8)
    assert cscv_clean.pbo < 0.1

    # CSCV / PBO: zero-expected-return overfit noise pool -> high PBO (>= 0.50)
    raw_noise = rng.normal(0.0, 0.01, size=(240, 10))
    overfit_noise = raw_noise - raw_noise.mean(axis=0, keepdims=True)
    cscv_noise = compute_cscv_pbo(overfit_noise, n_blocks=8)
    assert cscv_noise.pbo >= 0.50


def _make_ablation_fixture(dates, codes):
    rows, cninfo_rows = [], []
    rng = np.random.default_rng(11)
    for c_idx, code in enumerate(codes):
        px = 15.0 + c_idx * 2.0
        for d_idx, dt in enumerate(dates):
            prev = px
            px = round(max(4.0, prev * (1.0 + float(rng.normal(0.001, 0.01)))), 2)
            rows.append(
                {
                    "trade_date": dt, "code": code, "open": prev,
                    "high": round(max(prev, px) * 1.01, 2), "low": round(min(prev, px) * 0.99, 2),
                    "close": px, "preclose": prev, "ex_rights_ref_price": prev,
                    "volume": 2_000_000.0, "amount": 1.5e8, "turn": 1.5,
                    "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
                }
            )
            if d_idx == 62 and c_idx == 0:
                cninfo_rows.append(
                    {
                        "announcement_id": "EV1", "code": code, "ann_date": dt,
                        "ann_ts": f"{dt}T00:00:00+08:00", "ts_precision": "DATE_ONLY",
                        "first_seen_ts": None, "title": "关于回购公司股份2亿元的公告",
                    }
                )
    return pd.DataFrame(rows), cninfo_rows


def test_end_to_end_paired_ablation_offline():
    dates = pd.bdate_range("2025-01-02", periods=75).strftime("%Y-%m-%d").tolist()
    daily_df, cninfo_rows = _make_ablation_fixture(dates, ["sh.600030", "sz.000001", "sh.600519", "sz.000002"])
    events = extract_event_features(cninfo_rows, trading_dates=dates)
    panel = build_anonymized_panel(daily_df, events=events, event_halflife_days=5.0)
    uni_df = filter_buy_universe(daily_df)

    policy_src = """
def score(panel):
    return cs_rank(panel["ret_5d"]) + 2.0 * np.maximum(0.0, panel["ev_buyback"])
"""
    report = run_paired_ablation(
        policy_src, panel, uni_df, harness=BacktestHarness(),
        scenarios=DEFAULT_STRESS_SCENARIOS[:2], top_n_null=3, seed=42,
    )
    assert set(report.verdicts.keys()) == {"event_only", "numeric_only", "combined", "passive_null", "cash"}
    assert report.verdicts["cash"].j_pi <= 0.0
    assert report.verdicts["cash"].promoted is False
    assert report.verdicts["passive_null"].promoted is False
