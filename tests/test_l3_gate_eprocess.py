"""Additive regression tests for the approved L2/L3 gate rules.

Covers:
- L2 expanding WF-CV defaults (train_min=252, test_block=63, embargo=40), stitched OOS DSR>=0.95,
  no silent in-sample fallback, distinct evaluated source_sha256 count (incl. L2 rejections,
  union dedup, as-of isolation).
- PBO from >=4 distinct real aligned eligible strategies and >=8 nonempty valid blocks, else None
  (non-veto); reject above 0.50; passive_null excluded from PBO peer matrix.
- L3 single-benchmark deterioration e-process (alpha=0.01, cap100_slip15, no synthetic shortfall,
  shadow 3-stream unchanged), Track B filter-first executable one-slot benchmark.
- NO_TRADES without burn; INFEASIBLE_AT_TRACK_B only on positive Track B engine evidence without
  burn or touching Track A.
- Family/track/source/window binding in append-only l3_receipt_bindings, replay prevention via
  hash change, global overlap guard preservation, legacy receipt compatibility vs new-version
  receipt requirement, fail-closed shadow binding on incomplete evidence.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import tapelock.judge as judge_mod
import tapelock.mcp_refiner as refiner_mod
import tapelock.research as research_mod
from tapelock.sandbox import BacktestHarness, build_anonymized_panel
from tapelock.shadow import ShadowLedger
from tapelock.strategies.protocol import StrategySpec
from tapelock.strategies.registry import StrategyRegistry


def _trading_dates(start: str, n_days: int) -> List[str]:
    d = date.fromisoformat(start)
    out: List[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _make_panel_df(
    dates: List[str],
    codes: tuple[str, ...],
    *,
    base_prices: Dict[str, float] | None = None,
    drifts: Dict[str, float] | None = None,
    amounts: Dict[str, float] | None = None,
    seed: int = 17,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(codes):
        px = float((base_prices or {}).get(code, 10.0 + j * 2.0))
        drift = float((drifts or {}).get(code, 0.0005))
        amt_base = float((amounts or {}).get(code, 150_000_000.0 + j * 25_000_000.0))
        for t, dt in enumerate(dates):
            pre = px
            ret = drift + float(rng.normal(0.0, 0.008))
            px = max(2.5, round(pre * (1.0 + ret), 2))
            rows.append({
                "trade_date": dt, "code": code,
                "open": pre, "high": round(max(pre, px) * 1.01, 2),
                "low": round(min(pre, px) * 0.99, 2),
                "close": px, "preclose": pre, "ex_rights_ref_price": pre,
                "volume": amt_base / max(px, 0.1), "amount": amt_base * (1.0 + 0.05 * np.sin(t)),
                "median_amount_20d": amt_base,
                "turn": 1.5, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
                "list_date": "2015-01-02",
            })
    return pd.DataFrame(rows)


def _spec(sid: str, code: str, *, tracks: tuple[str, ...] = ("A",), params: Dict[str, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        strategy_id=sid, name=sid, description=sid, source_code=code,
        signal_fn=None, params=dict(params or {}), feature_mode="combined", tracks=tracks,
    )


def _make_flat_const_df(dates: List[str], codes: tuple[str, ...], price: float = 10.0) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(codes):
        for dt in dates:
            rows.append({
                "trade_date": dt, "code": code,
                "open": price, "high": price, "low": price, "close": price,
                "preclose": price, "ex_rights_ref_price": price,
                "volume": 20_000_000.0, "amount": 200_000_000.0 + j * 10_000_000.0,
                "turn": 1.5, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
            })
    return pd.DataFrame(rows)


def _make_active_vs_weak_df(dates: List[str]) -> pd.DataFrame:
    """Create a 2-stock oscillating panel where a switching strategy completes real round trips."""
    rows: List[Dict[str, Any]] = []
    p1, p2 = 10.0, 10.0
    for t, dt in enumerate(dates):
        pre1, pre2 = p1, p2
        phase = (t // 5) % 2
        r1 = 0.012 if phase == 0 else -0.008
        r2 = -0.008 if phase == 0 else 0.012
        p1 = round(max(2.5, pre1 * (1.0 + r1)), 2)
        p2 = round(max(2.5, pre2 * (1.0 + r2)), 2)
        for code, pre, px, amt in (
            ("sh.600001", pre1, p1, 180_000_000.0),
            ("sh.600002", pre2, p2, 220_000_000.0),
        ):
            rows.append({
                "trade_date": dt, "code": code,
                "open": pre, "high": round(max(pre, px) * 1.005, 2),
                "low": round(min(pre, px) * 0.995, 2),
                "close": px, "preclose": pre, "ex_rights_ref_price": pre,
                "volume": amt / max(px, 0.1), "amount": amt, "median_amount_20d": amt,
                "turn": 1.5, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
                "list_date": "2015-01-02",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. L2 expanding walk-forward defaults, stitched OOS DSR>=0.95, hash count
# ---------------------------------------------------------------------------

def test_l2_wf_defaults_are_252_63_40() -> None:
    assert judge_mod.DEFAULT_L2_TRAIN_MIN_DAYS == 252
    assert judge_mod.DEFAULT_L2_TEST_BLOCK_DAYS == 63
    assert judge_mod.DEFAULT_EMBARGO_DAYS == 40
    assert research_mod._resolve_wf_params(420, None, None, 40) == (252, 63)
    splits = judge_mod.purged_walk_forward_splits(420, 252, 63, embargo_days=40)
    assert len(splits) == 2
    assert (splits[0].train_start, splits[0].train_end, splits[0].test_start, splits[0].test_end) == (0, 252, 292, 355)
    assert (splits[1].train_start, splits[1].train_end, splits[1].test_start, splits[1].test_end) == (0, 315, 355, 418)


def test_l2_backtest_fails_closed_without_insample_fallback_when_short(tmp_path: Path) -> None:
    dates = _trading_dates("2024-01-02", 200)
    daily_df = _make_panel_df(dates, ("sh.600001", "sh.600002", "sz.000001"))
    panel = build_anonymized_panel(daily_df, [])
    spec = _spec("short_l2", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n")
    res = research_mod.run_backtest(
        spec, tmp_path / "lake", tmp_path / "shadow.db", dates[0], dates[-1],
        max_symbols=3, panel=panel, daily_df=daily_df, dsr_threshold=0.0, pbo_threshold=0.50,
    )
    assert res["passed"] is False
    assert res["cv_metrics"]["splits_count"] == 0
    assert res["cv_metrics"]["oos_days"] == 0
    assert res["dsr"] == 0.0
    assert res["daily_returns_oos"] == []
    assert "INSUFFICIENT_WF_OOS_HISTORY" in res["errors"]


def test_l2_backtest_stitches_expanding_oos_days_on_420_sessions(tmp_path: Path) -> None:
    dates = _trading_dates("2024-01-02", 420)
    daily_df = _make_panel_df(dates, ("sh.600001", "sh.600002", "sz.000001"))
    panel = build_anonymized_panel(daily_df, [])
    spec = _spec("long_l2", "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n")
    res = research_mod.run_backtest(
        spec, tmp_path / "lake", tmp_path / "shadow.db", dates[0], dates[-1],
        max_symbols=3, panel=panel, daily_df=daily_df, dsr_threshold=0.0, pbo_threshold=0.50,
    )
    assert res["cv_metrics"]["splits_count"] == 2
    assert res["cv_metrics"]["oos_days"] == 126
    assert len(res["cv_metrics"]["oos_dates"]) == 126
    assert len(res["daily_returns_oos"]) == 126
    assert res["pbo"] is None  # fewer than 4 distinct real strategies -> null/non-veto
    assert res["passed"] is True


def test_l2_dsr_boundary_095_passes() -> None:
    assert judge_mod.verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.95, pbo=None) is True
    assert judge_mod.verdict_passes_thresholds(promoted=True, j_pi=0.01, dsr=0.9499, pbo=None) is False
    reasons = judge_mod._collect_reject_reasons(0.01, 0.95, 0.95, (), (), pbo_val=None)
    assert reasons == []


def test_l2_distinct_source_sha256_count_dedup_rejections_and_asof(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ledger_db = tmp_path / "ledger.db"
    reg = StrategyRegistry(shadow_db)
    ledger = judge_mod.TrialLedger(ledger_db)

    for sid, src in (("s1", "def p(x): return 1"), ("s2", "def p(x): return 2"), ("s3", "def p(x): return 3")):
        reg.register_candidate(
            StrategySpec(strategy_id=sid, name=sid, description=sid, source_code=src, signal_fn=lambda _p: np.zeros((1, 1)), params={}, tracks=("A",)),
            source="test",
        )
    sha1 = hashlib.sha256(b"def p(x): return 1").hexdigest()
    sha2 = hashlib.sha256(b"def p(x): return 2").hexdigest()
    sha3 = hashlib.sha256(b"def p(x): return 3").hexdigest()
    sha_l2_trial = hashlib.sha256(b"def p(x): return 4").hexdigest()
    sha_shadow_only = hashlib.sha256(b"def p(x): return 5").hexdigest()

    # s1 evaluated twice (L2_BACKTEST + sandbox_l2) -> counts once
    reg.record_verdict("s1", "L2_BACKTEST", True, {"source_sha256": sha1, "end_date": "2025-06-01"})
    reg.record_verdict("s1", "sandbox_l2", True, {"source_sha256": sha1, "end_date": "2025-06-01"})
    # s2 REJECTED at L2 -> MUST count
    reg.record_verdict("s2", "sandbox_l2", False, {"source_sha256": sha2, "end_date": "2025-06-15"})
    # s3 evaluated AFTER as_of_date -> MUST NOT count when as_of_date='2025-06-30'
    reg.record_verdict("s3", "sandbox_l2", False, {"source_sha256": sha3, "end_date": "2025-08-01"})

    # Trial entries: one with L2 provenance (sha_l2_trial), one duplicate of sha1, one live_shadow (excluded)
    with closing(sqlite3.connect(str(ledger_db))) as conn, conn:
        conn.execute(
            "INSERT INTO trials (candidate_id, strategy_family, feature_mode, source_sha256, spec_json, sample_sr, j_pi, dsr, pbo, promoted, verdict_json, created_at) "
            "VALUES ('c_dup', 'fam', 'combined', ?, '{}', 0.1, 0.01, 0.96, NULL, 1, ?, '2025-06-10T10:00:00+08:00')",
            (sha1, json.dumps({"oos_days": 126, "evaluator_epoch": research_mod.EVALUATOR_EPOCH})),
        )
        conn.execute(
            "INSERT INTO trials (candidate_id, strategy_family, feature_mode, source_sha256, spec_json, sample_sr, j_pi, dsr, pbo, promoted, verdict_json, created_at) "
            "VALUES ('c_l2', 'fam2', 'combined', ?, '{}', 0.1, 0.01, 0.96, NULL, 0, ?, '2025-06-20T10:00:00+08:00')",
            (sha_l2_trial, json.dumps({"oos_days": 126, "end_date": "2025-06-20", "l2_provenance": True})),
        )
        conn.execute(
            "INSERT INTO trials (candidate_id, strategy_family, feature_mode, source_sha256, spec_json, sample_sr, j_pi, dsr, pbo, promoted, verdict_json, created_at) "
            "VALUES ('c_sh', 'shadow_track_A', 'live_shadow', ?, '{}', 0.1, 0.01, 0.96, NULL, 0, '{}', '2025-06-20T10:00:00+08:00')",
            (sha_shadow_only,),
        )

    assert judge_mod.count_distinct_evaluated_l2_hashes(
        ledger_db=ledger_db, shadow_db=shadow_db, as_of_date="2025-06-30",
    ) == 3  # {sha1, sha2, sha_l2_trial}
    assert judge_mod.count_distinct_evaluated_l2_hashes(
        ledger_db=ledger_db, shadow_db=shadow_db, as_of_date="2025-09-01",
    ) == 4  # adds sha3


# ---------------------------------------------------------------------------
# 2. PBO eligibility (>=4 distinct real strategies, >=8 blocks, >0.50 reject)
# ---------------------------------------------------------------------------

def _assert_pbo_matrix_cases(s: List[np.ndarray]) -> None:
    assert judge_mod.compute_eligible_pbo(np.column_stack(s[:3]), n_blocks=8) is None
    assert judge_mod.compute_eligible_pbo(np.column_stack([*s[:3], s[0].copy()]), n_blocks=8) is None
    assert judge_mod.compute_eligible_pbo(np.column_stack([x[:7] for x in s]), n_blocks=8) is None
    res = judge_mod.compute_eligible_pbo(np.column_stack(s), n_blocks=8)
    assert res is not None and (res.n_blocks, res.n_strategies) == (8, 4)


def test_pbo_threshold_and_eligibility_rules() -> None:
    assert (judge_mod.DEFAULT_PBO_THRESHOLD, judge_mod.MIN_PBO_STRATEGIES) == (0.50, 4)
    assert judge_mod._collect_reject_reasons(0.01, 0.96, 0.95, (), (), pbo_val=0.50) == []
    assert any("PBO=" in r for r in judge_mod._collect_reject_reasons(0.01, 0.96, 0.95, (), (), pbo_val=0.501))

    rng = np.random.default_rng(7)
    s = [rng.normal(0.001 * i, 0.01, 64) for i in range(4)]
    _assert_pbo_matrix_cases(s)
    verdict = judge_mod.evaluate_candidate(
        {"base": np.full(64, 0.003) + rng.normal(0, 0.001, 64)},
        {"base": np.zeros(64)}, peer_returns_matrix=np.column_stack(s[:3]), n_trials=1,
    )
    assert verdict.pbo is None


def test_l2_peer_pbo_matrix_excludes_passive_null() -> None:
    dates = _trading_dates("2024-01-02", 40)
    daily_df = _make_panel_df(dates, ("sh.600001", "sh.600002", "sz.000001"))
    panel = build_anonymized_panel(daily_df, [])
    bt = BacktestHarness(initial_cash=Decimal("1000000.00"))
    grid = {"base": bt.run(panel, np.where(panel.buy_eligible, 0.98, 0.0), scenario_name="base", track_mode="A")}
    # Without >=3 distinct real peer strategies, PBO matrix must be None (no passive_null injection)
    assert research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None, peer_returns=None) is None
    rng = np.random.default_rng(1)
    peers_2 = [rng.normal(0.0, 0.01, len(dates)), rng.normal(0.001, 0.01, len(dates))]
    assert research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None, peer_returns=peers_2) is None
    peers_3 = peers_2 + [rng.normal(-0.001, 0.01, len(dates))]
    mat = research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None, peer_returns=peers_3)
    assert mat is not None and mat.shape[1] == 4


def test_rerun_l2_peer_pbo_requires_aligned_oos_dates(tmp_path: Path) -> None:
    reg = StrategyRegistry(tmp_path / "shadow.db")
    dates_a = _trading_dates("2024-01-02", 16)
    dates_b = _trading_dates("2024-02-01", 16)
    rng = np.random.default_rng(3)
    recorded = []
    for i in range(4):
        sid = f"peer_{i}"
        reg.register_candidate(
            StrategySpec(strategy_id=sid, name=sid, description=sid, source_code=f"def p(x): return {i}", signal_fn=lambda _p: np.zeros((1, 1)), params={}, tracks=("A",)),
            source="test",
        )
        oos_d = dates_b if i == 3 else dates_a
        payload = {
            "passed": True, "dsr": 0.97, "pbo": None, "track": "A", "max_symbols": 10,
            "evaluator_epoch": research_mod.EVALUATOR_EPOCH, "oos_dates": oos_d,
        }
        recorded.append((sid, payload, rng.normal(0.001 * i, 0.01, 16)))

    # Only 3 strategies share dates_a -> PBO must remain None (not computed across misaligned dates)
    research_mod._rerun_l2_peer_pbo(reg, recorded, pbo_threshold=0.50)
    with closing(sqlite3.connect(str(tmp_path / "shadow.db"))) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM strategy_evaluations WHERE stage = 'sandbox_l2'").fetchone()[0]
    assert cnt == 0


# ---------------------------------------------------------------------------
# 3. L3 single-benchmark deterioration e-process (alpha=0.01, cap100_slip15)
# ---------------------------------------------------------------------------

def _eval_l3_pair(s_ret: List[float], b_ret: List[float], cid: str, **kw: Any) -> judge_mod.JudgeVerdict:
    return judge_mod.evaluate_l3_deterioration(
        s_ret, b_ret, candidate_id=cid, strategy_family=f"fam_{cid}", track="A",
        source_sha256="a" * 64, lockbox_start="2026-01-01", lockbox_end="2026-03-31", **kw,
    )


def test_l3_eprocess_single_stream_alpha_001_and_shadow_3stream_unchanged() -> None:
    sh_rep = judge_mod.compute_incumbent_e_process([-0.04] * 60, [0.002] * 60, alpha=0.01)
    assert set(sh_rep.streams.keys()) == {"vs_cash", "vs_passive_null", "excess_adverse_cost"}
    assert sh_rep.threshold == pytest.approx(300.0)

    jitter = np.random.default_rng(11).normal(0.0, 0.002, 60)
    v_det = _eval_l3_pair((-0.03 + jitter).tolist(), (0.005 + jitter).tolist(), "det", round_trips=3)
    assert (v_det.gate_mode, v_det.status, v_det.promoted, v_det.burnable) == (
        judge_mod.L3_GATE_MODE_EPROCESS, judge_mod.L3_STATUS_REJECTED, False, True,
    )
    ep = v_det.e_process or {}
    assert (ep.get("streams"), ep.get("alpha"), ep.get("threshold"), ep.get("demote")) == (
        ["vs_benchmark"], pytest.approx(0.01), pytest.approx(100.0), True,
    )

    v_bear = _eval_l3_pair((-0.01 + jitter).tolist(), (-0.02 + jitter).tolist(), "bear", round_trips=4)
    assert (v_bear.promoted, v_bear.status, v_bear.pbo, v_bear.pairwise_lcb) == (True, judge_mod.L3_STATUS_PASSED, None, {})

    v_miss = _eval_l3_pair([], [], "miss")
    assert (v_miss.promoted, v_miss.status, v_miss.burnable) == (False, judge_mod.L3_STATUS_MISSING_EVIDENCE, False)

    v_const = _eval_l3_pair((0.005 + jitter).tolist(), (0.001 + jitter).tolist(), "con", round_trips=2, constraint_violations=["Negative cash balance"])
    assert (v_const.promoted, v_const.status) == (False, judge_mod.L3_STATUS_REJECTED)


def test_track_b_l3_benchmark_uses_filter_first_one_slot() -> None:
    dates = _trading_dates("2025-01-02", 25)
    codes = ("sh.600001", "sh.600002", "sz.000001")
    daily_df = _make_panel_df(
        dates, codes,
        base_prices={"sh.600001": 80.0, "sh.600002": 28.5, "sz.000001": 12.0},
        amounts={"sh.600001": 900_000_000.0, "sh.600002": 500_000_000.0, "sz.000001": 200_000_000.0},
        drifts={"sh.600001": 0.0, "sh.600002": 0.0, "sz.000001": 0.0},
        seed=5,
    )
    panel = build_anonymized_panel(daily_df, [], free_float_band=None)
    w_b = research_mod._build_track_b_l3_benchmark_weights(panel)
    idx_affordable = panel.codes.index("sz.000001")
    idx_high = panel.codes.index("sh.600001")
    # sh.600001 (>29.50) and sh.600002 (limit_up > 29.50) must be filtered out BEFORE ranking
    assert np.all(w_b[:, idx_high] == 0.0)
    assert np.any(w_b[:, idx_affordable] > 0.0)
    assert np.all(np.sum(w_b > 0.0, axis=1) <= 1)


# ---------------------------------------------------------------------------
# 4. NO_TRADES and INFEASIBLE_AT_TRACK_B without burn or touching Track A
# ---------------------------------------------------------------------------

def test_no_trades_does_not_burn_lockbox_and_allows_subsequent_real_strategy(tmp_path: Path) -> None:
    dates = _trading_dates("2025-01-02", 60)
    daily_df = _make_active_vs_weak_df(dates)
    panel = build_anonymized_panel(daily_df, [], free_float_band=None)
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"

    zero_spec = _spec("zero_strat", "def policy(panel):\n    return zeros_like(panel['ret_5d'])\n")
    res_zero = research_mod.run_judge(
        zero_spec, tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="A", register_challenger=True, max_symbols=2,
        ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert (res_zero["passed"], res_zero["status"], res_zero["burned"], res_zero["challenger_registered"]) == (
        False, judge_mod.L3_STATUS_NO_TRADES, False, False,
    )
    ledger = judge_mod.TrialLedger(ledger_db)
    assert (ledger.list_cohorts(), ledger.find_overlapping_cohort(dates[0], dates[-1])) == ([], None)

    active_spec = _spec("active_strat", "def policy(panel):\n    return cs_top_k(panel['ret_1d'], 1)\n")
    res_act = research_mod.run_judge(
        active_spec, tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="A", register_challenger=True, max_symbols=2,
        ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert res_act["status"] in (judge_mod.L3_STATUS_PASSED, judge_mod.L3_STATUS_REJECTED)
    assert res_act["round_trips"] >= 1 and res_act["burned"] is True and len(ledger.list_cohorts()) == 1


def test_infeasible_at_track_b_requires_positive_engine_evidence_and_leaves_track_a_untouched(tmp_path: Path) -> None:
    dates = _trading_dates("2025-01-02", 60)
    daily_df = _make_panel_df(
        dates, ("sh.600519", "sh.600036"),
        base_prices={"sh.600519": 80.0, "sh.600036": 45.0},
        drifts={"sh.600519": 0.004, "sh.600036": 0.001}, seed=9,
    )
    panel = build_anonymized_panel(daily_df, [], free_float_band=None)
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    spec = _spec("high_px_strat", "def policy(panel):\n    return cs_top_k(panel['ret_5d'], 1)\n", tracks=("A", "B"))

    bt_b = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, np.where(panel.buy_eligible, 0.5, 0.0), track_mode="B", is_alpha_incumbent=True, lcb_gross_h=0.05,
    )
    assert any("TRACK_B_PRICE_CAP_EXCEEDED" in r for r in bt_b.track_b_reject_reasons)

    res_b = research_mod.run_judge(
        spec, tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="B", register_challenger=True, max_symbols=2,
        ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert (res_b["status"], res_b["passed"], res_b["burned"], res_b["challenger_registered"]) == (
        judge_mod.L3_STATUS_INFEASIBLE_AT_TRACK_B, False, False, False,
    )
    assert judge_mod.TrialLedger(ledger_db).find_overlapping_cohort(dates[0], dates[-1]) is None

    res_a = research_mod.run_judge(
        spec, tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="A", register_challenger=True, max_symbols=2,
        ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert res_a["status"] in (judge_mod.L3_STATUS_PASSED, judge_mod.L3_STATUS_REJECTED) and res_a["burned"] is True

    v_no_sig = judge_mod.evaluate_l3_deterioration(
        [0.0] * 60, [0.001] * 60, candidate_id="c_ns", strategy_family="fam_ns", track="B",
        source_sha256="e" * 64, lockbox_start=dates[0], lockbox_end=dates[-1],
        round_trips=0, track_b_infeasible=False, track_b_reject_reasons=(),
    )
    assert v_no_sig.status == judge_mod.L3_STATUS_NO_TRADES


def _assert_binding_row_append_only(ledger_db: Path, expected: tuple[Any, ...]) -> None:
    with closing(sqlite3.connect(str(ledger_db))) as conn:
        row = conn.execute(
            "SELECT strategy_family, track, source_sha256, lockbox_start, lockbox_end, gate_mode FROM l3_receipt_bindings"
        ).fetchone()
        assert row == expected
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE l3_receipt_bindings SET passed = 0")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM l3_receipt_bindings")


def test_family_track_source_window_binding_prevents_hash_change_replay_and_is_append_only(tmp_path: Path) -> None:
    dates, dates_later = _trading_dates("2025-01-02", 60), _trading_dates("2025-06-02", 60)
    daily_df, daily_later = _make_active_vs_weak_df(dates), _make_active_vs_weak_df(dates_later)
    panel, panel_later = build_anonymized_panel(daily_df, [], free_float_band=None), build_anonymized_panel(daily_later, [], free_float_band=None)
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    code_v1 = "def policy(panel):\n    return cs_top_k(panel['ret_1d'], 1)\n"
    code_v2 = "def policy(panel):\n    return cs_top_k(panel['ret_1d'] + 0.0001, 1)\n"

    r1 = research_mod.run_judge(
        _spec("fam_bind", code_v1), tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="A", register_challenger=True, max_symbols=2, ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert (r1["burned"], r1["gate_mode"]) == (True, judge_mod.L3_GATE_MODE_EPROCESS)

    ledger = judge_mod.TrialLedger(ledger_db)
    assert ledger.is_family_track_burned("fam_bind", "A") is True
    assert ledger.find_overlapping_cohort(dates[0], dates[-1]) is not None

    r2_same = research_mod.run_judge(
        _spec("fam_bind", code_v2), tmp_path / "lake", shadow_db, dates[0], dates[-1],
        track="A", register_challenger=True, max_symbols=2, ledger_db=ledger_db, panel=panel, daily_df=daily_df,
    )
    assert (r2_same["passed"], r2_same["burned"]) == (False, False)
    assert any("COHORT_LOCKBOX_ERROR" in r for r in r2_same["reject_reasons"])

    r2_later = research_mod.run_judge(
        _spec("fam_bind", code_v2), tmp_path / "lake", shadow_db, dates_later[0], dates_later[-1],
        track="A", register_challenger=True, max_symbols=2, ledger_db=ledger_db, panel=panel_later, daily_df=daily_later,
    )
    assert (r2_later["passed"], r2_later["burned"]) == (False, False)

    sha1 = hashlib.sha256(code_v1.encode("utf-8")).hexdigest()
    _assert_binding_row_append_only(ledger_db, ("fam_bind", "A", sha1, dates[0], dates[-1], judge_mod.L3_GATE_MODE_EPROCESS))


def test_legacy_receipt_verifiable_under_original_version_but_new_version_required_for_new_approvals(tmp_path: Path) -> None:
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    ledger = judge_mod.TrialLedger(ledger_db)
    lb_dates = _trading_dates("2025-01-02", 60)

    # Seed a legacy DSR/LCB cohort receipt (no l3_receipt_bindings row)
    leg_verdict = judge_mod.JudgeVerdict(
        "cand_leg", "fam_leg", "combined", 0.03, 0.99, 2.0, 0.05, 1, True,
        {"passive_null:cap100_slip15": 0.02}, {"passive_null:cap100_slip15": 0.03},
    )
    ledger.seal_cohort("legacy_c1", [{"candidate_id": "cand_leg", "track": "A", "policy_hash": "hash_leg"}], lb_dates)
    ledger.consume_cohort("legacy_c1", lambda _i: {("cand_leg", "A", "hash_leg"): leg_verdict})

    # Legacy receipt remains verifiable under original version
    assert ledger.has_sealed_cohort_pass("cand_leg", "A", "hash_leg") is not None
    # But NOT accepted as a new-version e-process receipt
    assert ledger.has_sealed_cohort_pass("cand_leg", "A", "hash_leg", require_new_version=True) is None
    assert ledger.has_bound_l3_pass(
        strategy_family="fam_leg", track="A", source_sha256="hash_leg",
    ) is None

    # New-version approval must fail closed when e_process evidence is missing
    incomplete = judge_mod.JudgeVerdict(
        "cand_inc", "fam_inc", "combined", 0.02, 0.0, 0.0, None, 1, True, {}, {},
        gate_mode=judge_mod.L3_GATE_MODE_EPROCESS, status=judge_mod.L3_STATUS_PASSED,
        burnable=True, e_process=None, track="A", source_sha256="f" * 64,
        lockbox_start="2025-06-02", lockbox_end="2025-08-22",
    )
    lb_dates_2 = _trading_dates("2025-06-02", 60)
    ledger.seal_cohort("new_inc", [{"candidate_id": "cand_inc", "track": "A", "policy_hash": "f" * 16}], lb_dates_2)
    out = ledger.consume_cohort("new_inc", lambda _i: {("cand_inc", "A", "f" * 16): incomplete})
    assert out["receipts"][0]["passed"] is False
    assert ledger.has_sealed_cohort_pass("cand_inc", "A", "f" * 16) is None


def test_shadow_binding_fails_closed_on_incomplete_l3_evidence(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).ensure_core_arms()
    # Missing source code -> refused
    with pytest.raises(ValueError, match="MISSING_JUDGED_SOURCE"):
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_x", "x",
            {"passed": True, "status": "PASSED", "gate_mode": judge_mod.L3_GATE_MODE_EPROCESS, "e_process": {"demote": False}},
            judged_source_code="",
        )
    # Non-PASSED status -> refused
    code = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    with pytest.raises(ValueError, match="INCOMPLETE_L3_EVIDENCE"):
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_x", "x",
            {"passed": True, "status": "NO_TRADES", "gate_mode": judge_mod.L3_GATE_MODE_EPROCESS, "e_process": {"demote": False}},
            judged_source_code=code,
        )
    # Missing e_process payload on new-version gate -> refused
    with pytest.raises(ValueError, match="INCOMPLETE_L3_EVIDENCE"):
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_x", "x",
            {"passed": True, "status": "PASSED", "gate_mode": judge_mod.L3_GATE_MODE_EPROCESS, "e_process": None},
            judged_source_code=code,
        )


def test_mcp_check_promotion_gate_supports_new_eprocess_and_legacy_receipts(tmp_path: Path) -> None:
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    ledger = judge_mod.TrialLedger(ledger_db)
    shadow = ShadowLedger(shadow_db)
    shadow.init_arena(challenger_ids=("arm_new", "arm_leg"))

    # Register & consume a new-version e-process approval
    lb_new = _trading_dates("2025-01-02", 60)
    src_new = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    sha_new = hashlib.sha256(src_new.encode("utf-8")).hexdigest()
    cid_new = judge_mod.compute_candidate_id("fam_new", "combined", src_new, {})
    v_new = judge_mod.JudgeVerdict(
        cid_new, "fam_new", "combined", 0.002, 0.0, 0.0, None, 1, True, {}, {"vs_benchmark": 0.002},
        gate_mode=judge_mod.L3_GATE_MODE_EPROCESS, status=judge_mod.L3_STATUS_PASSED,
        burnable=True,
        e_process={
            "demote": False, "alpha": 0.01, "threshold": 100.0, "d": 1,
            "e_value": 1.0, "max_e_value": 1.2, "streams": ["vs_benchmark"],
            "triggered": False, "trigger_index": None,
        },
        track="A", source_sha256=sha_new, lockbox_start=lb_new[0], lockbox_end=lb_new[-1], round_trips=3,
    )
    ledger.register_trial(strategy_family="fam_new", feature_mode="combined", source_code=src_new, verdict=v_new)
    ledger.seal_cohort(
        "c_new",
        [{"candidate_id": cid_new, "track": "A", "policy_hash": cid_new[:16], "strategy_family": "fam_new", "source_sha256": sha_new}],
        lb_new, gate_mode=judge_mod.L3_GATE_MODE_EPROCESS,
    )
    ledger.consume_cohort("c_new", lambda _i: {(cid_new, "A", cid_new[:16]): v_new})
    ledger.bind_shadow_arm(cid_new, arm_id="arm_new", track="A")
    gate_new = refiner_mod.check_promotion_gate(ledger_db, shadow_db, cid_new, challenger_id="arm_new", track="A")
    assert gate_new["trial_promoted"] is True
    assert gate_new["cohort_lockbox_passed"] is True
    assert "TRIAL_LEDGER_REJECTED" not in gate_new["reasons"]
    assert "COHORT_LOCKBOX_RECEIPT_MISSING" not in gate_new["reasons"]

    # Register & consume a legacy DSR/LCB approval on a disjoint window
    lb_leg = _trading_dates("2025-06-02", 60)
    src_leg = "def policy(panel):\n    return cs_rank(panel['ret_20d'])\n"
    cid_leg = judge_mod.compute_candidate_id("fam_leg2", "combined", src_leg, {})
    v_leg = judge_mod.JudgeVerdict(
        cid_leg, "fam_leg2", "combined", 0.02, 0.99, 2.0, 0.05, 1, True,
        {"passive_null:cap100_slip15": 0.01}, {"passive_null:cap100_slip15": 0.02},
    )
    ledger.register_trial(strategy_family="fam_leg2", feature_mode="combined", source_code=src_leg, verdict=v_leg)
    ledger.seal_cohort("c_leg", [{"candidate_id": cid_leg, "track": "A", "policy_hash": cid_leg[:16]}], lb_leg)
    ledger.consume_cohort("c_leg", lambda _i: {(cid_leg, "A", cid_leg[:16]): v_leg})
    ledger.bind_shadow_arm(cid_leg, arm_id="arm_leg", track="A")
    gate_leg = refiner_mod.check_promotion_gate(ledger_db, shadow_db, cid_leg, challenger_id="arm_leg", track="A")
    assert gate_leg["trial_promoted"] is True
    assert gate_leg["cohort_lockbox_passed"] is True
    assert "TRIAL_LEDGER_REJECTED" not in gate_leg["reasons"]
    assert "COHORT_LOCKBOX_RECEIPT_MISSING" not in gate_leg["reasons"]
