"""Strategy Refiner & Postmortem tool suite and optional FastMCP server backed by TapeLock P2 sandbox & judge."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd

from tapelock.events import EventFeature, EventType, parse_cninfo_row  # CHANGED
from tapelock.intel import IntelStore, build_daily_postmortem_summary, load_intel_snapshot
from tapelock.judge import (
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_LOCKBOX_DAYS,
    LEGACY_DSR_THRESHOLD,
    LEGACY_PBO_THRESHOLD,
    L3_GATE_MODE_EPROCESS,
    L3_STATUS_PASSED,
    CohortAlreadyConsumedError,
    DuplicateTrialError,
    JudgeVerdict,
    LockboxAlreadyBurnedError,
    TrialLedger,
    compute_candidate_id,
    evaluate_candidate,
    legacy_verdict_passes_thresholds,
    purged_walk_forward_splits,
    validate_eprocess_evidence,
)
DEFAULT_DSR_THRESHOLD = LEGACY_DSR_THRESHOLD
DEFAULT_PBO_THRESHOLD = LEGACY_PBO_THRESHOLD
from tapelock.lake import DEFAULT_LAKE_DIR
from tapelock.rules import normalize_date_str, q2
from tapelock.sandbox import (
    DEFAULT_STRESS_SCENARIOS,
    AnonymizedPanel,
    AnonymizedPanelRunner,
    BacktestHarness,
    BacktestResult,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
    compile_sanitized_policy,
    default_capital_for_track,
    run_regime_stress_replays,
    slice_panel,
    validate_policy_ast,
)
from tapelock.shadow import ShadowLedger
from tapelock.universe import build_passive_null_weight_matrix

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


def audit_candidate_formula(
    source_code: str,
    *,
    max_nodes: int = 256,
    max_depth: int = 16,
) -> Dict[str, Any]:
    """Run P2 AST sanitization audit on candidate alpha formula source code."""
    res = validate_policy_ast(source_code, max_nodes=max_nodes, max_depth=max_depth)
    return {
        "valid": res.valid,
        "reasons": list(res.reasons),
        "node_count": res.node_count,
        "max_depth": res.max_depth,
        "sha256": res.sha256,
    }


def _slice_panel(panel: AnonymizedPanel, start_idx: int, end_idx: int) -> AnonymizedPanel:
    return slice_panel(panel, start_idx, end_idx)


def _compute_wf_splits_summary(
    strat_rets: Mapping[str, np.ndarray],
    null_rets: Mapping[str, np.ndarray],
    eval_t: int,
    train_min: Optional[int],
    test_block: Optional[int],
    embargo_days: int,
) -> List[Dict[str, Any]]:
    if train_min is None or test_block is None or eval_t < (train_min + embargo_days + test_block):
        return []
    splits = purged_walk_forward_splits(
        eval_t, train_min=int(train_min), test_block=int(test_block), embargo_days=int(embargo_days)
    )
    base_scen = sorted(strat_rets.keys())[0]
    s_vec, n_vec = strat_rets[base_scen], null_rets[base_scen]
    return [
        {
            "split_id": sp.split_id,
            "train_end": sp.train_end,
            "test_start": sp.test_start,
            "test_end": sp.test_end,
            "oos_mean_excess": float(np.mean(s_vec[sp.test_slice] - n_vec[sp.test_slice])),
        }
        for sp in splits
    ]


def _panel_corp_actions(lake_dir: Optional[Path], panel: AnonymizedPanel) -> Dict[str, List[Tuple[str, Any]]]:
    """Load ex-date corporate actions covering the evaluated panel window (A-P0-4)."""
    if lake_dir is None or not panel.trade_dates:
        return {}
    from tapelock.corp_actions_feed import apply_corp_actions_map_by_date, load_corp_actions_by_date

    try:
        by_date = load_corp_actions_by_date(
            Path(lake_dir), start_date=panel.trade_dates[0], end_date=panel.trade_dates[-1]
        )
    except Exception:
        return {}
    return apply_corp_actions_map_by_date(by_date, panel.trade_dates)


def _run_stress_eval_pair(
    runner: AnonymizedPanelRunner,
    bt: BacktestHarness,
    source_code: str,
    panel: AnonymizedPanel,
    universe_df: Optional[pd.DataFrame],
    *,
    feature_mode: str,
    scenarios: Sequence[Tuple[str, float, float]],
    track_mode: str,
    execution_lag: int,
    seed: int,
    lake_dir: Optional[Path] = None,
) -> Tuple[Dict[str, BacktestResult], Dict[str, BacktestResult]]:
    from tapelock.strategies.passive_null import (
        PASSIVE_NULL_MAX_POSITIONS_A,
        PASSIVE_NULL_REBALANCE_INTERVAL_DAYS,
    )

    corp_actions = _panel_corp_actions(lake_dir, panel)
    weights, _ = runner.run_policy(source_code, panel, feature_mode=feature_mode, seed=seed)
    # Passive null shares the panel's own PIT eligibility and the live benchmark's top_n / rebalance shape.
    null_weights = build_passive_null_weight_matrix(
        universe_df if universe_df is not None else pd.DataFrame(),
        panel.trade_dates, panel.codes,
        top_n=PASSIVE_NULL_MAX_POSITIONS_A,
        rebalance_every=PASSIVE_NULL_REBALANCE_INTERVAL_DAYS,
        buy_eligible=panel.buy_eligible,
        median_amount_20d=panel.median_amount_20d,
    )
    strat_grid = bt.run_stress_grid(
        panel, weights, scenarios=scenarios, track_mode=track_mode, execution_lag=execution_lag,
        corp_actions_by_date=corp_actions, auto_lcb_gross_h=True,
    )
    null_grid = bt.run_stress_grid(
        panel, null_weights, scenarios=scenarios, track_mode=track_mode, is_passive_null=True,
        execution_lag=execution_lag, corp_actions_by_date=corp_actions, auto_lcb_gross_h=True,
    )
    return strat_grid, null_grid


def _build_optional_pbo_matrix(
    peer_returns_matrix: Optional[np.ndarray],
    strat_rets: Mapping[str, np.ndarray],
    null_rets: Mapping[str, np.ndarray],
    eval_t: int,
) -> Optional[np.ndarray]:
    if peer_returns_matrix is not None or eval_t < 8:
        return peer_returns_matrix
    first_key = sorted(strat_rets.keys())[0]
    mat = np.column_stack([strat_rets[first_key], null_rets[first_key]])
    return None if np.all(mat == mat[:, [0]]) else mat


def _run_blind_lockbox_step(
    ledger: TrialLedger,
    runner: AnonymizedPanelRunner,
    bt: BacktestHarness,
    lb_panel: AnonymizedPanel,
    source_code: str,
    strategy_family: str,
    feature_mode: str,
    cand_id: str,
    universe_df: Optional[pd.DataFrame],
    scenarios: Sequence[Tuple[str, float, float]],
    track_mode: str,
    execution_lag: int,
    dsr_threshold: float,
    lockbox_days: int,
    seed: int,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    def _eval_lb() -> JudgeVerdict:
        lb_s, lb_n = _run_stress_eval_pair(
            runner, bt, source_code, lb_panel, universe_df,
            feature_mode=feature_mode, scenarios=scenarios, track_mode=track_mode, execution_lag=execution_lag, seed=seed,
            lake_dir=lake_dir,
        )
        lb_s_r = {k: v.daily_returns for k, v in lb_s.items()}
        lb_n_r = {k: v.daily_returns for k, v in lb_n.items()}
        lb_c_r = {k: np.zeros_like(v.daily_returns) for k, v in lb_n.items()}
        return evaluate_candidate(
            lb_s_r, lb_n_r, cash_returns=lb_c_r, candidate_id=cand_id, strategy_family=strategy_family,
            feature_mode=feature_mode, n_trials=max(1, ledger.n_trials),
            trial_sr_variance=ledger.get_trial_sr_variance(), dsr_threshold=dsr_threshold, seed=seed,
            constraint_violations=[m for r in lb_s.values() for m in r.constraint_violations],
        )

    try:
        lb_verdict = ledger.evaluate_lockbox(
            strategy_family=strategy_family, candidate_id=cand_id,
            lockbox_dates=lb_panel.trade_dates, eval_fn=_eval_lb, expected_lockbox_days=lockbox_days,
        )
        return {
            "burned": True, "j_pi": lb_verdict.j_pi, "dsr": lb_verdict.dsr,
            "promoted": lb_verdict.promoted, "reject_reasons": list(lb_verdict.reject_reasons),
        }
    except (LockboxAlreadyBurnedError, CohortAlreadyConsumedError) as exc:
        return {
            "burned": False,
            "error": str(exc),
            "already_burned": True,
            "cohort_consumed": isinstance(exc, CohortAlreadyConsumedError),
        }


def _validate_eval_panel(audit: Mapping[str, Any], panel: AnonymizedPanel, burn_lockbox: bool, lockbox_days: int) -> Optional[Dict[str, Any]]:
    if not audit["valid"]:
        return {"ok": False, "ast_audit": audit, "promoted": False, "reject_reasons": list(audit["reasons"])}
    t_len = len(panel.trade_dates)
    if t_len < 3:
        return {"ok": False, "ast_audit": audit, "promoted": False, "reject_reasons": [f"INSUFFICIENT_PANEL_DAYS:{t_len}<3"]}
    if burn_lockbox and t_len <= lockbox_days:
        return {"ok": False, "ast_audit": audit, "promoted": False, "reject_reasons": [f"INSUFFICIENT_DAYS_FOR_LOCKBOX:{t_len}<={lockbox_days}"]}
    return None


def _register_trial_safe(
    ledger: TrialLedger, cand_id: str, strategy_family: str, feature_mode: str, source_code: str, verdict: Any, params: Optional[Mapping[str, Any]]
) -> bool:
    already_reg = ledger.is_registered(cand_id)
    if already_reg:
        return True
    try:
        ledger.register_trial(strategy_family=strategy_family, feature_mode=feature_mode, source_code=source_code, verdict=verdict, params=params)
        return False
    except DuplicateTrialError:
        return True


def _build_eval_response(
    audit: Mapping[str, Any],
    cand_id: str,
    already_reg: bool,
    ledger: TrialLedger,
    strategy_family: str,
    feature_mode: str,
    verdict: JudgeVerdict,
    wf_splits: List[Dict[str, Any]],
    first_res: BacktestResult,
    lockbox_out: Optional[Dict[str, Any]],
    *,
    track_mode: str = "A",
    initial_capital: float = 1_000_000.0,
    regime_replays: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "ok": True, "ast_audit": dict(audit), "candidate_id": cand_id, "already_registered": already_reg,
        "n_trials": ledger.n_trials, "strategy_family": strategy_family, "feature_mode": feature_mode,
        "track_mode": track_mode, "initial_capital": float(initial_capital),
        "j_pi": verdict.j_pi, "dsr": verdict.dsr, "sample_sr": verdict.sample_sr, "pbo": verdict.pbo,
        "promoted": verdict.promoted, "pairwise_lcb": dict(verdict.pairwise_lcb), "pairwise_mean": dict(verdict.pairwise_mean),
        "leakage_violations": list(verdict.leakage_violations),
        "reject_reasons": list(verdict.reject_reasons), "wf_cv_splits": wf_splits,
        "regime_replays": dict(regime_replays or {}),
        "total_fees": float(first_res.total_fees), "total_dividend_tax": float(first_res.total_dividend_tax),
        "lockbox": lockbox_out,
    }


def _evaluate_in_sample_verdict(
    ledger: TrialLedger,
    strat_grid: Mapping[str, BacktestResult],
    null_grid: Mapping[str, BacktestResult],
    cand_id: str,
    strategy_family: str,
    feature_mode: str,
    eval_t: int,
    dsr_threshold: float,
    pbo_blocks: int,
    peer_returns_matrix: Optional[np.ndarray],
    seed: int,
    *,
    leakage_violations: Sequence[str] = (),
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> Tuple[JudgeVerdict, Dict[str, np.ndarray], Dict[str, np.ndarray], bool]:
    strat_rets = {k: v.daily_returns for k, v in strat_grid.items()}
    null_rets = {k: v.daily_returns for k, v in null_grid.items()}
    cash_rets = {k: np.zeros_like(v.daily_returns) for k, v in null_grid.items()}
    already_reg = ledger.is_registered(cand_id)
    violations = [msg for res in strat_grid.values() for msg in res.constraint_violations]
    pbo_mat = _build_optional_pbo_matrix(peer_returns_matrix, strat_rets, null_rets, eval_t)
    verdict = evaluate_candidate(
        strat_rets, null_rets, cash_returns=cash_rets, candidate_id=cand_id,
        strategy_family=strategy_family, feature_mode=feature_mode,
        n_trials=ledger.n_trials + (0 if already_reg else 1), trial_sr_variance=ledger.get_trial_sr_variance(),
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
        peer_returns_matrix=pbo_mat, require_pbo=pbo_mat is not None,
        pbo_blocks=pbo_blocks, seed=seed,
        leakage_violations=list(leakage_violations),
        constraint_violations=violations,
    )
    return verdict, strat_rets, null_rets, already_reg


def _collect_dev_diagnostics(
    runner: AnonymizedPanelRunner,
    eval_panel: AnonymizedPanel,
    source_code: str,
    feature_mode: str,
    track_mode: str,
    arena_capital: Optional[Decimal],
    scenarios: Sequence[Tuple[str, float, float]],
    seed: int,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    _, prefix_errs = check_prefix_causality(runner, source_code, eval_panel, feature_mode=feature_mode, seed=seed)
    _, perm_errs = check_asset_permutation_invariance(runner, source_code, eval_panel, feature_mode=feature_mode)
    regime_replays = run_regime_stress_replays(
        runner, eval_panel, source_code,
        feature_mode=feature_mode, track_mode=track_mode, arena_capital=arena_capital,
        scenarios=scenarios[:1], seed=seed,
    )
    return [*prefix_errs, *perm_errs], regime_replays


def _score_and_register_candidate(
    ledger: TrialLedger,
    runner: AnonymizedPanelRunner,
    bt: BacktestHarness,
    panel: AnonymizedPanel,
    eval_panel: AnonymizedPanel,
    source_code: str,
    strategy_family: str,
    feature_mode: str,
    params: Optional[Mapping[str, Any]],
    universe_df: Optional[pd.DataFrame],
    track_mode: str,
    arena_capital: Optional[Decimal],
    execution_lag: int,
    scenarios: Sequence[Tuple[str, float, float]],
    embargo_days: int,
    train_min: Optional[int],
    test_block: Optional[int],
    dsr_threshold: float,
    pbo_threshold: float,
    pbo_blocks: int,
    peer_returns_matrix: Optional[np.ndarray],
    burn_lockbox: bool,
    lockbox_days: int,
    register_trial: bool,
    seed: int,
    lake_dir: Optional[Path] = None,
) -> Tuple[Any, ...]:
    t_len = len(panel.trade_dates)
    strat_grid, null_grid = _run_stress_eval_pair(
        runner, bt, source_code, eval_panel, universe_df,
        feature_mode=feature_mode, scenarios=scenarios, track_mode=track_mode, execution_lag=execution_lag, seed=seed,
        lake_dir=lake_dir,
    )
    leak_errs, regime_replays = _collect_dev_diagnostics(
        runner, eval_panel, source_code, feature_mode, track_mode, arena_capital, scenarios, seed,
    )
    cand_id = compute_candidate_id(strategy_family, feature_mode, source_code, params)
    verdict, strat_rets, null_rets, already_reg = _evaluate_in_sample_verdict(
        ledger, strat_grid, null_grid, cand_id, strategy_family, feature_mode,
        len(eval_panel.trade_dates), dsr_threshold, pbo_blocks, peer_returns_matrix, seed,
        leakage_violations=leak_errs, pbo_threshold=pbo_threshold,
    )
    if register_trial:
        already_reg = _register_trial_safe(ledger, cand_id, strategy_family, feature_mode, source_code, verdict, params)
    lockbox_out = (
        _run_blind_lockbox_step(
            ledger, runner, bt, _slice_panel(panel, t_len - lockbox_days, t_len), source_code, strategy_family,
            feature_mode, cand_id, universe_df, scenarios, track_mode, execution_lag, dsr_threshold, lockbox_days, seed,
            lake_dir=lake_dir,
        ) if burn_lockbox else None
    )
    wf_splits = _compute_wf_splits_summary(strat_rets, null_rets, len(eval_panel.trade_dates), train_min, test_block, embargo_days)
    return cand_id, already_reg, verdict, wf_splits, strat_grid[sorted(strat_grid.keys())[0]], lockbox_out, regime_replays


def evaluate_candidate_strategy(
    ledger_db: Path,
    *,
    panel: AnonymizedPanel,
    source_code: str,
    strategy_family: str,
    feature_mode: str = "combined",
    params: Optional[Mapping[str, Any]] = None,
    universe_df: Optional[pd.DataFrame] = None,
    track_mode: str = "A",
    arena_capital: Optional[Decimal] = None,
    execution_lag: int = 1,
    scenarios: Sequence[Tuple[str, float, float]] = DEFAULT_STRESS_SCENARIOS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    train_min: Optional[int] = None,
    test_block: Optional[int] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    pbo_blocks: int = 8,
    peer_returns_matrix: Optional[np.ndarray] = None,
    burn_lockbox: bool = False,
    lockbox_days: int = DEFAULT_LOCKBOX_DAYS,
    register_trial: bool = True,
    seed: int = 42,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate candidate alpha through P2 AST sandbox, stress-grid BacktestHarness, and TrialLedger."""
    audit = audit_candidate_formula(source_code)
    if (err_out := _validate_eval_panel(audit, panel, burn_lockbox, lockbox_days)) is not None:
        return err_out
    eval_panel = _slice_panel(panel, 0, len(panel.trade_dates) - lockbox_days) if burn_lockbox else panel
    init_cap = default_capital_for_track(track_mode, arena_capital)
    ledger, runner, bt = TrialLedger(ledger_db), AnonymizedPanelRunner(seed=seed), BacktestHarness(initial_cash=init_cap)
    cand_id, already_reg, verdict, wf_splits, first_res, lockbox_out, regime_replays = _score_and_register_candidate(
        ledger, runner, bt, panel, eval_panel, source_code, strategy_family, feature_mode, params, universe_df,
        track_mode, arena_capital, execution_lag, scenarios, embargo_days, train_min, test_block,
        dsr_threshold, pbo_threshold, pbo_blocks, peer_returns_matrix, burn_lockbox, lockbox_days, register_trial, seed,
        lake_dir=lake_dir,
    )
    return _build_eval_response(
        audit, cand_id, already_reg, ledger, strategy_family, feature_mode, verdict, wf_splits, first_res, lockbox_out,
        track_mode=str(track_mode or "A").upper(), initial_capital=float(init_cap), regime_replays=regime_replays,
    )


def _normalize_cohort_inputs(candidates: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    specs: List[Dict[str, str]] = []
    norm_cands: List[Dict[str, Any]] = []
    for item in candidates:
        src = str(item["source_code"])
        fam = str(item.get("strategy_family") or "cohort_cand")
        fmode = str(item.get("feature_mode") or "combined")
        tr = str(item.get("track") or "A").strip().upper()
        cid = str(item.get("candidate_id") or compute_candidate_id(fam, fmode, src, item.get("params")))
        phash = str(item.get("policy_hash") or hashlib.sha256(src.encode("utf-8")).hexdigest())
        specs.append({"candidate_id": cid, "track": tr, "policy_hash": phash})
        norm_cands.append({"candidate_id": cid, "track": tr, "policy_hash": phash, "source_code": src, "strategy_family": fam, "feature_mode": fmode})
    return specs, norm_cands


def _evaluate_cohort_candidate(
    runner: AnonymizedPanelRunner,
    lb_panel: AnonymizedPanel,
    c: Mapping[str, Any],
    *,
    universe_df: Optional[pd.DataFrame],
    arena_capital: Optional[Decimal],
    scenarios: Sequence[Tuple[str, float, float]],
    execution_lag: int,
    n_trials: int,
    sr_var: Optional[float],
    dsr_threshold: float,
    pbo_threshold: float,
    cand_alpha: float,
    seed: int,
    lake_dir: Optional[Path] = None,
) -> JudgeVerdict:
    bt = BacktestHarness(initial_cash=default_capital_for_track(c["track"], arena_capital))
    lb_s, lb_n = _run_stress_eval_pair(
        runner, bt, c["source_code"], lb_panel, universe_df,
        feature_mode=c["feature_mode"], scenarios=scenarios, track_mode=c["track"],
        execution_lag=execution_lag, seed=seed, lake_dir=lake_dir,
    )
    lb_s_r = {k: v.daily_returns for k, v in lb_s.items()}
    lb_n_r = {k: v.daily_returns for k, v in lb_n.items()}
    lb_c_r = {k: np.zeros_like(v.daily_returns) for k, v in lb_n.items()}
    pbo_mat = _build_optional_pbo_matrix(None, lb_s_r, lb_n_r, len(lb_panel.trade_dates))
    return evaluate_candidate(
        lb_s_r, lb_n_r, cash_returns=lb_c_r, candidate_id=c["candidate_id"],
        strategy_family=c["strategy_family"], feature_mode=c["feature_mode"],
        n_trials=n_trials, trial_sr_variance=sr_var, dsr_threshold=dsr_threshold,
        pbo_threshold=pbo_threshold, peer_returns_matrix=pbo_mat, require_pbo=pbo_mat is not None,
        alpha=cand_alpha, seed=seed,
        constraint_violations=[m for r in lb_s.values() for m in r.constraint_violations],
    )


def evaluate_cohort_lockbox(
    ledger_db: Path,
    *,
    cohort_id: str,
    panel: AnonymizedPanel,
    candidates: Sequence[Mapping[str, Any]],
    lockbox_days: int = DEFAULT_LOCKBOX_DAYS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    universe_df: Optional[pd.DataFrame] = None,
    arena_capital: Optional[Decimal] = None,
    execution_lag: int = 1,
    scenarios: Sequence[Tuple[str, float, float]] = DEFAULT_STRESS_SCENARIOS,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    seed: int = 42,
    lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Seal up to 3 candidate-track specs and atomically consume an embargoed >=60d cohort tail once."""
    if len(panel.trade_dates) < int(embargo_days) + int(lockbox_days):
        raise ValueError(
            f"Panel requires at least embargo_days + lockbox_days ({embargo_days + lockbox_days}) days, got {len(panel.trade_dates)}"
        )
    lb_panel = slice_panel(panel, len(panel.trade_dates) - int(lockbox_days), len(panel.trade_dates))
    ledger, runner = TrialLedger(ledger_db), AnonymizedPanelRunner(seed=seed)
    specs, norm_cands = _normalize_cohort_inputs(candidates)
    seal_info = ledger.seal_cohort(
        cohort_id, specs, lb_panel.trade_dates, purged_embargo_days=embargo_days, min_lockbox_days=lockbox_days,
    )

    def _eval_batch(seal: Dict[str, Any]) -> Dict[Tuple[str, str, str], JudgeVerdict]:
        cand_alpha, n_tr, sr_var = float(seal["candidate_alpha"]), max(1, ledger.n_trials), ledger.get_trial_sr_variance()
        return {
            (c["candidate_id"], c["track"], c["policy_hash"]): _evaluate_cohort_candidate(
                runner, lb_panel, c, universe_df=universe_df, arena_capital=arena_capital,
                scenarios=scenarios, execution_lag=execution_lag, n_trials=n_tr, sr_var=sr_var,
                dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, cand_alpha=cand_alpha, seed=seed,
                lake_dir=lake_dir,
            )
            for c in norm_cands
        }

    consumed = ledger.consume_cohort(cohort_id, _eval_batch)
    return {"ok": True, "seal": seal_info, **consumed}


def list_trials(ledger_db: Path, *, limit: int = 50) -> Dict[str, Any]:
    """Query registered trials and lockbox burn history from TrialLedger."""
    ledger = TrialLedger(ledger_db)
    with closing(ledger._connect()) as conn:
        rows = conn.execute(
            "SELECT trial_seq, candidate_id, strategy_family, feature_mode, sample_sr, j_pi, dsr, pbo, promoted, created_at "
            "FROM trials ORDER BY trial_seq DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        burns = conn.execute(
            "SELECT strategy_family, candidate_id, lockbox_start, lockbox_end, lockbox_days, j_pi, dsr, promoted, burned_at "
            "FROM lockbox_burns ORDER BY burned_at DESC"
        ).fetchall()
    return {
        "ok": True,
        "n_trials": ledger.n_trials,
        "trials": [dict(r) for r in rows],
        "lockbox_burns": [dict(b) for b in burns],
    }


def save_postmortem_review(
    intel_db: Path,
    report_date: str,
    report_type: str,
    title: str,
    content_md: str,
    *,
    summary: str = "",
) -> Dict[str, Any]:
    """Persist a daily or weekend empirical postmortem review idempotently into IntelStore."""
    store = IntelStore(intel_db)
    key = store.upsert_audit_review(
        report_date=report_date,
        report_type=report_type,
        title=title,
        content_md=content_md,
        summary=summary,
        source="Refiner",
    )
    return {
        "ok": True,
        "review_key": key,
        "report_date": normalize_date_str(report_date),
        "report_type": str(report_type).strip().lower(),
        "title": title,
    }


def get_postmortem_package(
    shadow_db: Path,
    *,
    trade_date: Optional[str] = None,
    limit: int = 30,
) -> Dict[str, Any]:
    """Return closed-trade attribution breakdown, leaderboard snapshot, and saved audit reviews."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect()) as conn:
        arms = conn.execute("SELECT track, arm_id, arm_role, initial_cash, cash_balance FROM shadow_arms ORDER BY track, arm_id").fetchall()
        realized = conn.execute(
            "SELECT * FROM shadow_realized_trades ORDER BY trade_date DESC, trade_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    snap = load_intel_snapshot(shadow_db, trade_date=dt, limit=limit)
    daily_summary = build_daily_postmortem_summary(shadow_db, dt, persist=False)
    anti_playbook = ledger.list_anti_playbook_entries(limit=max(1, int(limit)))
    rsi_scoreboard = ledger.get_arena_rsi_scoreboard(limit=max(1, int(limit)))
    return {
        "ok": True,
        "trade_date": dt,
        "arms": [dict(a) for a in arms],
        "recent_closed_trades": [dict(r) for r in realized],
        "postmortems": snap["postmortems"],
        "audit_reviews": snap["audit_reviews"],
        "daily_summary": daily_summary,
        "anti_playbook": anti_playbook,
        "rsi_scoreboard": rsi_scoreboard,
        "market_regime": snap.get("market_regime") or {},
        "sector_strength": snap.get("sector_strength") or {},
        "redteam_challenges": list_redteam_challenges(shadow_db, limit=max(1, int(limit)))["challenges"],
    }


def _now_iso_bjt() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _week_key(dt: Optional[str] = None) -> str:
    txt = normalize_date_str(dt)[:10] if dt else _today_bjt()
    iso = date.fromisoformat(txt).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _text_or_empty(raw: Any) -> str:
    return "" if raw is None else str(raw)


def _normalize_redteam_direction(direction: Any) -> Optional[str]:
    raw = str(direction if direction is not None else "TOP").strip().upper()
    if raw in ("TOP", "TOP_RULE", "BEST"):
        return "TOP"
    if raw in ("BOTTOM", "BOTTOM_RULE", "WORST"):
        return "BOTTOM"
    return None


def _normalize_bot_choice(bot_choice: Any) -> Optional[str]:
    raw = str(bot_choice if bot_choice is not None else "PENDING").strip().upper()
    return raw if raw in ("PENDING", "PATCH_PLAYBOOK", "HOLD_HYPOTHESIS") else None


def log_redteam_challenge(
    shadow_db: Path,
    *,
    rule_id: str,
    challenge_text: str,
    track: str = "A",
    arm_id: str = "",
    direction: str = "TOP",
    falsification_condition: str = "",
    bot_choice: str = "PENDING",
    bot_rationale: str = "",
    challenge_week: str = "",
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """S1 weekend Devil's Advocate step 1+2: log a challenge on a top/bottom rule_id and the
    challenged bot's autonomous choice (PATCH_PLAYBOOK vs HOLD_HYPOTHESIS + falsification cond)."""
    rid = _text_or_empty(rule_id).strip()
    text = _text_or_empty(challenge_text).strip()
    if not rid or not text:
        return {"ok": False, "error": "rule_id and challenge_text are required"}
    direction_u = _normalize_redteam_direction(direction)
    choice_u = _normalize_bot_choice(bot_choice)
    if direction_u is None or choice_u is None:
        return {"ok": False, "error": f"Invalid direction={direction!r} or bot_choice={bot_choice!r}"}
    week = _text_or_empty(challenge_week).strip() or _week_key(trade_date)
    ledger = ShadowLedger(shadow_db)
    now_ts = _now_iso_bjt()
    with closing(ledger._connect(immediate=True)) as conn, conn:
        cur = conn.execute(
            """
            INSERT INTO redteam_challenges (
                created_at, challenge_week, track, arm_id, rule_id, direction,
                challenge_text, falsification_condition, bot_choice, bot_rationale, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            (now_ts, week, str(track).strip().upper(), _text_or_empty(arm_id).strip(),
             rid, direction_u, text[:500], _text_or_empty(falsification_condition)[:500],
             choice_u, _text_or_empty(bot_rationale)[:500]),
        )
        challenge_id = int(cur.lastrowid)
    return {"ok": True, "challenge_id": challenge_id, "challenge_week": week, "rule_id": rid,
            "direction": direction_u, "bot_choice": choice_u, "status": "OPEN"}


def list_redteam_challenges(shadow_db: Path, *, status: str = "", limit: int = 20) -> Dict[str, Any]:
    """List Devil's Advocate challenges newest first."""
    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect()) as conn:
        if str(status or "").strip():
            rows = conn.execute(
                "SELECT * FROM redteam_challenges WHERE status = ? ORDER BY challenge_id DESC LIMIT ?",
                (str(status).strip().upper(), max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM redteam_challenges ORDER BY challenge_id DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
    return {"ok": True, "challenges": [dict(r) for r in rows], "gating": False}


def _rule_realized_pnl_since(
    conn: sqlite3.Connection, ch: Mapping[str, Any], *, end_date: Optional[str] = None,
) -> float:
    sql = (
        "SELECT COALESCE(SUM(rt.net_pnl), 0.0) AS pnl FROM shadow_realized_trades rt "
        "JOIN shadow_orders o ON o.order_id = rt.sell_order_id "
        "WHERE o.rule_id = ? AND rt.track = ? AND rt.trade_date >= ?"
    )
    params: List[Any] = [str(ch["rule_id"]), str(ch["track"]), str(ch["created_at"])[:10]]
    if end_date:
        sql += " AND rt.trade_date <= ?"
        params.append(str(end_date)[:10])
    if str(ch["arm_id"] or "").strip():
        sql += " AND rt.arm_id = ?"
        params.append(str(ch["arm_id"]))
    try:
        row = conn.execute(sql, params).fetchone()
    except sqlite3.Error:
        return 0.0
    return float(row["pnl"] or 0.0) if row is not None else 0.0


def _resolve_direction(direction: str, realized_pnl: float) -> str:
    """TOP challenge is UPHELD when the top rule lost money; BOTTOM is UPHELD when it made money."""
    if str(direction).upper() == "TOP":
        return "UPHELD" if realized_pnl <= 0.0 else "FALSIFIED"
    return "UPHELD" if realized_pnl > 0.0 else "FALSIFIED"


def resolve_redteam_challenges(
    shadow_db: Path, *, trade_date: Optional[str] = None, challenge_week: str = "",
) -> Dict[str, Any]:
    """Step 3: resolve prior-week challenges from realized rule_id PnL since the challenge date."""
    week = str(challenge_week or "").strip() or _week_key(trade_date)
    cutoff = normalize_date_str(trade_date)[:10] if trade_date else None
    ledger = ShadowLedger(shadow_db)
    resolved: List[Dict[str, Any]] = []
    now_ts = _now_iso_bjt()
    with closing(ledger._connect(immediate=True)) as conn, conn:
        open_rows = conn.execute(
            "SELECT * FROM redteam_challenges WHERE status = 'OPEN' AND challenge_week < ? ORDER BY challenge_id ASC",
            (week,),
        ).fetchall()
        for ch in open_rows:
            pnl = _rule_realized_pnl_since(conn, ch, end_date=cutoff)
            resolution = _resolve_direction(str(ch["direction"]), pnl)
            conn.execute(
                "UPDATE redteam_challenges SET resolved_at = ?, resolution = ?, realized_pnl = ?, status = 'RESOLVED' "
                "WHERE challenge_id = ?",
                (now_ts, resolution, round(pnl, 2), int(ch["challenge_id"])),
            )
            resolved.append({"challenge_id": int(ch["challenge_id"]), "rule_id": str(ch["rule_id"]),
                             "direction": str(ch["direction"]), "resolution": resolution,
                             "realized_pnl": round(pnl, 2), "challenge_week": str(ch["challenge_week"])})
        remaining = int(conn.execute("SELECT COUNT(*) FROM redteam_challenges WHERE status = 'OPEN'").fetchone()[0])
    return {"ok": True, "challenge_week": week, "resolved": resolved,
            "resolved_count": len(resolved), "remaining_open": remaining, "gating": False}


def _duck_sql_path(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "''")


def _date_range_sql(col: str, start_date: Optional[str], end_date: Optional[str]) -> Tuple[str, List[Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if start_date:
        clauses.append(f"CAST({col} AS VARCHAR) >= ?")
        params.append(start_date)
    if end_date:
        clauses.append(f"CAST({col} AS VARCHAR) <= ?")
        params.append(end_date)
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), params


def _open_lake_con(lake_path: Path) -> Tuple[Any, bool]:
    duck_path = lake_path / "ashare_lake.duckdb"
    has_duck = duck_path.exists()
    con = duckdb.connect(str(duck_path), read_only=True) if has_duck else duckdb.connect(":memory:")
    return con, has_duck


def _row_to_event_feature(r: Tuple[Any, ...]) -> EventFeature:
    return EventFeature(
        code=str(r[0]), event_type=EventType(str(r[1])), direction=float(r[2] or 0.0),
        magnitude=float(r[3] or 0.0), effective_trade_date=str(r[4]),
        first_seen_ts=str(r[5]) if r[5] is not None else None,
        source_id=str(r[6] or ""), ann_date=str(r[7] or r[4]), title=str(r[8] or ""),
    )


def _flat_lake_source(path: Path, tables: set[str]) -> Optional[str]:  # CHANGED
    if path.stem in tables:
        return path.stem
    return f"read_parquet('{_duck_sql_path(path)}')" if path.exists() else None


def _lake_trading_dates(con: Any, lake_path: Path, has_duck: bool) -> List[str]:  # CHANGED
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if calendar := _flat_lake_source(lake_path / "dim_calendar.parquet", tables):
        sql = f"SELECT CAST(calendar_date AS VARCHAR) FROM {calendar} WHERE is_trading_day = 1"
    else:
        daily = lake_path / "fact_daily_bfq" / "year=*" / "*.parquet"
        source = "fact_daily_bfq" if has_duck else f"read_parquet('{_duck_sql_path(daily)}')"
        sql = f"SELECT DISTINCT CAST(trade_date AS VARCHAR) FROM {source}"
    return [row[0] for row in con.execute(sql).fetchall()]


def _parse_native_lake_events(
    con: Any, source: str, dates: List[str], start_date: Optional[str], end_date: Optional[str],
) -> List[EventFeature]:  # CHANGED
    where, params = _date_range_sql("ann_date", None, end_date)
    query = con.execute(f"SELECT * FROM {source}{where}", params)
    names = [col[0] for col in query.description]
    events = (parse_cninfo_row(dict(zip(names, row)), dates) for row in query.fetchall())
    return [
        event for event in events if event is not None
        and (start_date is None or event.effective_trade_date >= start_date)
        and (end_date is None or event.effective_trade_date <= end_date)
    ]


def _load_lake_events(lake_path: Path, start_date: Optional[str], end_date: Optional[str]) -> List[EventFeature]:
    ev_dir = lake_path / "fact_cninfo_events"
    duck_path = lake_path / "ashare_lake.duckdb"
    if not (ev_dir.exists() and list(ev_dir.glob("year=*/*.parquet"))) and not duck_path.exists():
        return []
    con, has_duck = _open_lake_con(lake_path)
    try:
        src = "fact_cninfo_events" if has_duck else f"read_parquet('{_duck_sql_path(ev_dir / 'year=*' / '*.parquet')}', hive_partitioning=true)"
        columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}  # CHANGED
        if not {"event_type", "direction", "magnitude", "source_id"} <= columns:
            dates = _lake_trading_dates(con, lake_path, has_duck)
            return _parse_native_lake_events(con, src, dates, start_date, end_date)
        where, params = _date_range_sql("effective_trade_date", start_date, end_date)
        rows = con.execute(
            f"SELECT code, event_type, direction, magnitude, CAST(effective_trade_date AS VARCHAR), first_seen_ts, source_id, CAST(ann_date AS VARCHAR), title FROM {src}{where}",
            params,
        ).fetchall()
        return [_row_to_event_feature(r) for r in rows]
    except duckdb.CatalogException:
        return []
    finally:
        con.close()


def _load_lake_daily_and_fin(lake_path: Path, start_date: Optional[str], end_date: Optional[str]) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    bfq_dir, inst_p, fin_p = lake_path / "fact_daily_bfq", lake_path / "dim_instrument.parquet", lake_path / "fact_financials_pit.parquet"
    con, has_duck = _open_lake_con(lake_path)
    try:
        bfq_src = "fact_daily_bfq" if has_duck else f"read_parquet('{_duck_sql_path(bfq_dir / 'year=*' / '*.parquet')}', hive_partitioning=true)"
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}  # CHANGED
        inst_src = _flat_lake_source(inst_p, tables)
        where, params = _date_range_sql("b.trade_date", start_date, end_date)
        join_sql, sel_list = "", ""
        if inst_src:
            columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {inst_src}").fetchall()}
            list_column = "ipo_date" if "ipo_date" in columns else "list_date"
            join_sql = f" LEFT JOIN {inst_src} i ON b.code = i.code"
            sel_list = f", i.{list_column} AS list_date"
        daily_df = con.execute(f"SELECT b.*{sel_list} FROM {bfq_src} b{join_sql}{where} ORDER BY b.code, b.trade_date", params).df()
        fin_src = _flat_lake_source(fin_p, tables)
        fin_df = con.execute(f"SELECT * FROM {fin_src}").df() if fin_src else None
        return daily_df, fin_df
    finally:
        con.close()


def evaluate_candidate_from_lake(
    ledger_db: Path,
    lake_dir: Path,
    *,
    source_code: str,
    strategy_family: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    feature_mode: str = "combined",
    params: Optional[Mapping[str, Any]] = None,
    track_mode: str = "A",
    execution_lag: int = 1,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    train_min: Optional[int] = None,
    test_block: Optional[int] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    burn_lockbox: bool = False,
    lockbox_days: int = DEFAULT_LOCKBOX_DAYS,
    register_trial: bool = True,
    free_float_band: Optional[Tuple[float, float]] = None,
    require_float_mcap: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load PIT daily bars & CNINFO events from TapeLock DuckDB/Parquet lake and evaluate candidate policy."""
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        return {"ok": False, "error": f"Lake directory not found: {lake_path}"}
    s_dt = normalize_date_str(start_date) if start_date else None
    e_dt = normalize_date_str(end_date) if end_date else None
    daily_df, fin_df = _load_lake_daily_and_fin(lake_path, s_dt, e_dt)
    if daily_df.empty:
        return {"ok": False, "error": "EMPTY_LAKE_SLICE"}
    events = _load_lake_events(lake_path, s_dt, e_dt)
    panel = build_anonymized_panel(
        daily_df, events, financials_pit_df=fin_df,
        free_float_band=free_float_band, require_float_mcap=require_float_mcap,
    )
    return evaluate_candidate_strategy(
        ledger_db, panel=panel, source_code=source_code, strategy_family=strategy_family,
        feature_mode=feature_mode, params=params, universe_df=daily_df, track_mode=track_mode,
        execution_lag=execution_lag, embargo_days=embargo_days, train_min=train_min,
        test_block=test_block, dsr_threshold=dsr_threshold, burn_lockbox=burn_lockbox,
        lockbox_days=lockbox_days, register_trial=register_trial, seed=seed, lake_dir=lake_path,
    )


def _resolve_track_arena_capital(shadow: ShadowLedger, track: str, arena_capital: Optional[Decimal]) -> str:
    if arena_capital is not None:
        return str(q2(arena_capital))
    tr = str(track or "A").upper()
    if tr == "B":
        return str(default_capital_for_track("B"))
    with closing(shadow._connect()) as conn:
        row = conn.execute(
            "SELECT initial_equity, initial_cash FROM shadow_arms "
            "WHERE track = 'A' AND arm_id IN ('cash', 'incumbent') ORDER BY CASE WHEN arm_id = 'cash' THEN 0 ELSE 1 END LIMIT 1"
        ).fetchone()
    if row is not None:
        raw = row["initial_equity"] if float(row["initial_equity"] or 0) > 0 else row["initial_cash"]
        if raw is not None and float(raw) > 0:
            return str(q2(raw))
    return str(default_capital_for_track("A"))


def bind_candidate_shadow_arm(
    ledger_db: Path,
    shadow_db: Path,
    candidate_id: str,
    *,
    arm_id: Optional[str] = None,
    track: str = "A",
    arena_capital: Optional[Decimal] = None,
) -> Dict[str, Any]:
    """Bind a registered TrialLedger candidate_id to its own ShadowLedger challenger arm."""
    ledger = TrialLedger(ledger_db)
    target = (str(track or "A").upper(), str(arm_id or candidate_id))  # CHANGED
    shadow = ShadowLedger(shadow_db)
    arms = {(a["track"], a["arm_id"]): a["arm_role"] for a in shadow.list_arms()}
    if target in arms and arms[target] != "challenger":
        raise ValueError(f"Shadow arm {target[0]}:{target[1]} is not a challenger")
    bound_track, bound_arm = ledger.bind_shadow_arm(candidate_id, arm_id=arm_id, track=track)
    if (bound_track, bound_arm) not in arms:
        cap = _resolve_track_arena_capital(shadow, bound_track, arena_capital)
        with closing(shadow._connect(immediate=True)) as conn, conn:
            conn.execute(
                "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, total_fees, total_dividend_tax, started_date, updated_at) "
                "VALUES (?, ?, 'challenger', ?, ?, ?, '0.00', '0.00', ?, ?) ON CONFLICT(track, arm_id) DO NOTHING",  # CHANGED
                (bound_track, bound_arm, cap, cap, cap, _today_bjt(), datetime.now(BJT).isoformat(timespec="seconds")),
            )
    return {"ok": True, "candidate_id": candidate_id, "track": bound_track, "arm_id": bound_arm}


def _check_bound_challenger(
    ledger: TrialLedger, shadow: ShadowLedger, candidate_id: str, track: str, arm_id: str,
) -> List[str]:  # CHANGED
    if not ledger.owns_shadow_arm(candidate_id, track, arm_id):
        return ["SHADOW_ARM_OWNERSHIP_CONFLICT"]
    challengers = {(a["track"], a["arm_id"]) for a in shadow.list_arms() if a["arm_role"] == "challenger"}
    return [] if (track, arm_id) in challengers else ["SHADOW_CHALLENGER_UNAVAILABLE"]


def _resolve_bound_arm(
    ledger: TrialLedger,
    shadow: ShadowLedger,
    candidate_id: str,
    challenger_id: Optional[str],
    track: str,
) -> Tuple[Optional[str], Optional[str], List[str]]:
    binding = ledger.get_bound_shadow_arm(candidate_id)
    if binding is not None:
        b_track, b_arm = binding
        if challenger_id is not None and str(challenger_id) != b_arm:
            return None, None, [f"SHADOW_ARM_MISMATCH:expected={b_arm},got={challenger_id}"]
        if b_track != str(track or "A").upper():  # CHANGED
            return None, None, [f"SHADOW_TRACK_MISMATCH:expected={b_track},got={track}"]
        if reasons := _check_bound_challenger(ledger, shadow, candidate_id, b_track, b_arm):  # CHANGED
            return None, None, reasons
        return b_track, b_arm, []
    if challenger_id is not None and str(challenger_id) != candidate_id:
        return None, None, [f"SHADOW_ARM_MISMATCH_OR_UNBOUND:expected={candidate_id},got={challenger_id}"]
    return None, None, ["SHADOW_CANDIDATE_UNBOUND"]  # CHANGED


def _parse_trial_verdict_json(trial_row: sqlite3.Row) -> Dict[str, Any]:
    try:
        raw = trial_row["verdict_json"]
    except (IndexError, KeyError):
        return {}
    try:
        parsed = json.loads(str(raw or "{}"))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _has_complete_eprocess_identity(v_json: Mapping[str, Any]) -> bool:
    rt = v_json.get("round_trips")
    rt_ok = isinstance(rt, int) and not isinstance(rt, bool) and rt >= 1
    src_sha = str(v_json.get("source_sha256") or "").strip().lower()
    sha_ok = len(src_sha) == 64 and all(ch in "0123456789abcdef" for ch in src_sha)
    fields_ok = all(str(v_json.get(k) or "").strip() for k in ("strategy_family", "track", "lockbox_start", "lockbox_end"))
    return rt_ok and sha_ok and fields_ok


def _is_eprocess_trial_passing(promoted_int: int, v_json: Mapping[str, Any]) -> bool:
    no_violations = not v_json.get("leakage_violations") and not v_json.get("constraint_violations")
    passed = promoted_int == 1 and v_json.get("status") == L3_STATUS_PASSED and v_json.get("burnable") is True
    return bool(passed and no_violations and _has_complete_eprocess_identity(v_json) and validate_eprocess_evidence(v_json.get("e_process")))


def _is_trial_row_passing(
    trial_row: sqlite3.Row,
    *,
    dsr_threshold: float = LEGACY_DSR_THRESHOLD,
    pbo_threshold: float = LEGACY_PBO_THRESHOLD,
) -> bool:
    """Validate legacy DSR/LCB trial rows under original strict >0.95 / <=0.20 rules and new-mode rows under v1."""
    v_json = _parse_trial_verdict_json(trial_row)
    promoted_int = int(trial_row["promoted"] or 0)
    if v_json.get("gate_mode") == L3_GATE_MODE_EPROCESS:
        return _is_eprocess_trial_passing(promoted_int, v_json)
    return legacy_verdict_passes_thresholds(
        promoted=(promoted_int == 1),
        j_pi=float(trial_row["j_pi"] or 0.0),
        dsr=float(trial_row["dsr"] or 0.0),
        pbo=trial_row["pbo"],
        require_pbo=False,
        dsr_threshold=dsr_threshold,
        pbo_threshold=pbo_threshold,
    )


def _receipt_matches_trial(receipt: Optional[Dict[str, Any]], v_json: Mapping[str, Any], src_sha: str, require_new: bool) -> bool:
    if receipt is None:
        return False
    if not require_new:
        return True
    pairs = (
        (receipt.get("source_sha256"), src_sha, lambda x: str(x).lower()),
        (receipt.get("lockbox_start"), v_json.get("lockbox_start"), str),
        (receipt.get("lockbox_end"), v_json.get("lockbox_end"), str),
        (receipt.get("strategy_family"), v_json.get("strategy_family"), str),
    )
    return all(norm(a or "") == norm(b or "") for a, b, norm in pairs)


def _resolve_cohort_receipt(
    ledger: TrialLedger,
    candidate_id: str,
    req_track: str,
    trial_row: sqlite3.Row,
    policy_hash: Optional[str],
) -> Tuple[str, Optional[Dict[str, Any]]]:
    src_sha = str(trial_row["source_sha256"] or "")
    v_json = _parse_trial_verdict_json(trial_row)
    require_new = v_json.get("gate_mode") == L3_GATE_MODE_EPROCESS
    explicit = str(policy_hash).strip() if policy_hash is not None else ""
    if explicit:
        rec = ledger.has_sealed_cohort_pass(candidate_id, req_track, explicit, require_new_version=require_new)
        return explicit, (rec if _receipt_matches_trial(rec, v_json, src_sha, require_new) else None)
    for ph in dict.fromkeys(h for h in (src_sha, candidate_id[:16], src_sha[:16], candidate_id) if h):
        rec = ledger.has_sealed_cohort_pass(candidate_id, req_track, ph, require_new_version=require_new)
        if _receipt_matches_trial(rec, v_json, src_sha, require_new):
            return ph, rec
    return src_sha or candidate_id[:16], None


def _evaluate_stage1_state(
    ledger: TrialLedger,
    candidate_id: str,
    trial_row: sqlite3.Row,
    req_track: str,
    policy_hash: Optional[str],
) -> Dict[str, Any]:
    trial_ok = _is_trial_row_passing(trial_row)
    eff_policy_hash, cohort_receipt = _resolve_cohort_receipt(ledger, candidate_id, req_track, trial_row, policy_hash)
    cohort_ok = cohort_receipt is not None
    inc_state_row = ledger.get_incumbent_state(req_track)
    inc_state = inc_state_row["state"] if inc_state_row is not None else "ACTIVE"
    demoted_block = (inc_state == "DEMOTED_SELL_ONLY" and inc_state_row is not None and inc_state_row.get("candidate_id") == candidate_id)
    reasons = [
        msg for failed, msg in (
            (not trial_ok, "TRIAL_LEDGER_REJECTED"),
            (not cohort_ok, "COHORT_LOCKBOX_RECEIPT_MISSING"),
            (demoted_block, "CANDIDATE_DEMOTED_SELL_ONLY"),
        ) if failed
    ]
    return {
        "trial_ok": trial_ok, "cohort_ok": cohort_ok, "inc_state": inc_state, "reasons": reasons,
        "eff_policy_hash": eff_policy_hash, "demoted_block": demoted_block, "cohort_receipt": cohort_receipt,
    }


def _unbound_promotion_response(candidate_id: str, req_track: str, s1: Mapping[str, Any], bind_reasons: Sequence[str]) -> Dict[str, Any]:
    return {
        "ok": True, "candidate_id": candidate_id, "eligible_for_live": False,
        "trial_promoted": s1["trial_ok"], "cohort_lockbox_passed": s1["cohort_ok"],
        "shadow_gate_passed": False, "sessions_completed": 0, "min_sessions": (5 if req_track == "B" else 10),
        "round_trips_completed": 0, "min_round_trips": (1 if req_track == "B" else 2),
        "incumbent_state": s1["inc_state"], "reasons": [*s1["reasons"], *bind_reasons],
    }


def _paired_lock_summary(
    shadow_res: Any, alpha_check: Mapping[str, Any], bind_reasons: Sequence[str],
) -> Tuple[Optional[float], List[str], bool]:
    """Wave 5 paired-incumbent lock: positive LCB required, reasons always explicit."""
    paired_lcb = shadow_res.vs_incumbent_lcb
    paired_ok = paired_lcb is not None and float(paired_lcb) > 0.0
    reasons = [*shadow_res.reject_reasons]
    if not paired_ok:
        reasons.append(f"NONPOSITIVE_PAIRED_INCUMBENT_LCB:{paired_lcb}")
    return paired_lcb, reasons, bool(shadow_res.gate_passed and not bind_reasons and paired_ok)


def check_promotion_gate(
    ledger_db: Path,
    shadow_db: Path,
    candidate_id: str,
    *,
    challenger_id: Optional[str] = None,
    track: str = "A",
    policy_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Two-stage live promotion gate: Stage 1 (Trial + Sealed Cohort Receipt) AND Stage 2 (Per-Track Parity ShadowGate)."""
    req_track = str(track or "A").strip().upper()
    ledger = TrialLedger(ledger_db)
    with closing(ledger._connect()) as conn:
        trial_row = conn.execute(
            "SELECT source_sha256, promoted, j_pi, dsr, pbo, verdict_json FROM trials WHERE candidate_id = ? ORDER BY trial_seq DESC LIMIT 1",
            (candidate_id,),
        ).fetchone()
    if trial_row is None:
        return {"ok": True, "eligible_for_live": False, "trial_promoted": False, "cohort_lockbox_passed": False, "shadow_gate_passed": False, "reasons": ["TRIAL_NOT_REGISTERED"]}
    s1 = _evaluate_stage1_state(ledger, candidate_id, trial_row, req_track, policy_hash)
    shadow = ShadowLedger(shadow_db)
    eff_track, eff_arm, bind_reasons = _resolve_bound_arm(ledger, shadow, candidate_id, challenger_id, req_track)
    if eff_arm is None or eff_track is None:
        return _unbound_promotion_response(candidate_id, req_track, s1, bind_reasons)
    alpha_check = ledger.record_challenger_promotion_check(eff_track, candidate_id=candidate_id)
    shadow_res = shadow.evaluate_shadow_gate(
        eff_arm, track=eff_track, n_trials=max(1, ledger.n_trials), trial_sr_variance=ledger.get_trial_sr_variance(),
        alpha=float(alpha_check["alpha_k"]),
    )
    paired_lcb, gate_reasons, shadow_ok = _paired_lock_summary(shadow_res, alpha_check, bind_reasons)
    return {
        "ok": True, "candidate_id": candidate_id, "bound_arm_id": eff_arm, "bound_track": eff_track,
        "policy_hash": s1["eff_policy_hash"],
        "eligible_for_live": bool(s1["trial_ok"] and s1["cohort_ok"] and not s1["demoted_block"] and shadow_ok),
        "trial_promoted": s1["trial_ok"], "cohort_lockbox_passed": s1["cohort_ok"], "cohort_receipt": s1["cohort_receipt"],
        "shadow_gate_passed": shadow_ok, "sessions_completed": shadow_res.sessions_completed,
        "min_sessions": shadow_res.min_sessions, "round_trips_completed": shadow_res.round_trips_completed,
        "min_round_trips": shadow_res.min_round_trips, "incumbent_state": s1["inc_state"],
        "paired_incumbent_lcb": paired_lcb, "challenger_look_index": alpha_check["look_index"],
        "alpha_k": alpha_check["alpha_k"],
        "reasons": [*s1["reasons"], *bind_reasons, *gate_reasons],
    }


def _register_mcp_eval_tools(mcp: Any, ledger_db: Path, shadow_db: Optional[Path], target_lake: Path) -> None:
    @mcp.tool()
    def mcp_audit_candidate_formula(source_code: str) -> Dict[str, Any]:
        return audit_candidate_formula(source_code)

    @mcp.tool()
    def mcp_register_candidate_strategy(
        strategy_id: str,
        source_code: str,
        name: str = "",
        description: str = "",
        tracks: str = "A,B",
    ) -> Dict[str, Any]:
        """AST-audit a candidate policy and register it into StrategyRegistry(shadow_db)."""
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        audit = audit_candidate_formula(source_code)
        if not audit.get("valid"):
            return {"ok": False, "registered": False, "audit": audit, "error": "FORMULA_AUDIT_FAILED"}
        track_list = tuple(t.strip().upper() for t in str(tracks or "A,B").replace("+", ",").split(",") if t.strip())
        if not track_list:
            track_list = ("A",)
        try:
            from tapelock.strategies.protocol import StrategySpec
            from tapelock.strategies.registry import StrategyRegistry
            registry = StrategyRegistry(Path(shadow_db))
            signal_fn, _compiled = compile_sanitized_policy(source_code)
            spec = StrategySpec(
                strategy_id=str(strategy_id).strip(),
                name=str(name or strategy_id).strip(),
                description=str(description or ""),
                source_code=source_code,
                signal_fn=signal_fn,
                params={},
                tracks=track_list,
            )
            reg = registry.register_candidate(spec, source="s1_agent")
            return {"ok": True, "registered": True, "audit": audit, "strategy": reg}
        except Exception as exc:
            return {"ok": False, "registered": False, "audit": audit, "error": f"REGISTER_FAILED:{exc}"}

    @mcp.tool()
    def mcp_list_registered_strategies(status: str = "") -> Dict[str, Any]:
        """List strategies registered in StrategyRegistry(shadow_db)."""
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        try:
            from tapelock.strategies.registry import StrategyRegistry
            registry = StrategyRegistry(Path(shadow_db))
            strategies = registry.list_strategies(status=status or None)
            return {"ok": True, "count": len(strategies), "strategies": strategies}
        except Exception as exc:
            return {"ok": False, "error": f"LIST_FAILED:{exc}"}

    @mcp.tool()
    def mcp_evaluate_candidate_strategy(
        source_code: str,
        strategy_family: str,
        start_date: str = "",
        end_date: str = "",
        feature_mode: str = "combined",
        track_mode: str = "A",
        burn_lockbox: bool = False,
    ) -> Dict[str, Any]:
        # S1 can never hide a trial: every evaluation is recorded in the append-only ledger.
        return evaluate_candidate_from_lake(
            ledger_db, target_lake, source_code=source_code, strategy_family=strategy_family,
            start_date=start_date or None, end_date=end_date or None, feature_mode=feature_mode,
            track_mode=track_mode, burn_lockbox=burn_lockbox, register_trial=True,
        )

    @mcp.tool()
    def mcp_bind_candidate_shadow_arm(candidate_id: str, arm_id: str = "", track: str = "A") -> Dict[str, Any]:
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        return bind_candidate_shadow_arm(ledger_db, shadow_db, candidate_id, arm_id=arm_id or None, track=track)

    @mcp.tool()
    def mcp_list_trials(limit: int = 50) -> Dict[str, Any]:
        return list_trials(ledger_db, limit=limit)

    @mcp.tool()
    def mcp_check_promotion_gate(
        candidate_id: str,
        challenger_id: str = "",
        track: str = "A",
        policy_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        eff_hash = (str(policy_hash).strip() or None) if policy_hash is not None else None
        return check_promotion_gate(
            ledger_db, shadow_db, candidate_id,
            challenger_id=challenger_id or None, track=track, policy_hash=eff_hash,
        )


def _register_mcp_postmortem_tools(mcp: Any, shadow_db: Optional[Path], target_intel: Path) -> None:
    @mcp.tool()
    def mcp_save_postmortem_review(
        report_date: str, report_type: str, title: str, content_md: str, summary: str = "",
    ) -> Dict[str, Any]:
        return save_postmortem_review(target_intel, report_date, report_type, title, content_md, summary=summary)

    @mcp.tool()
    def mcp_get_postmortem_package(trade_date: str = "", limit: int = 30) -> Dict[str, Any]:
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        return get_postmortem_package(shadow_db, trade_date=trade_date or None, limit=limit)

    @mcp.tool()
    def mcp_log_redteam_challenge(
        rule_id: str, challenge_text: str, track: str = "A", arm_id: str = "",
        direction: str = "TOP", falsification_condition: str = "", bot_choice: str = "PENDING",
        bot_rationale: str = "", challenge_week: str = "", trade_date: str = "",
    ) -> Dict[str, Any]:
        """Log a weekly Devil's Advocate challenge on a top/bottom rule_id and the bot's choice."""
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        return log_redteam_challenge(
            shadow_db, rule_id=rule_id, challenge_text=challenge_text, track=track, arm_id=arm_id,
            direction=direction, falsification_condition=falsification_condition,
            bot_choice=bot_choice, bot_rationale=bot_rationale,
            challenge_week=challenge_week, trade_date=trade_date or None,
        )

    @mcp.tool()
    def mcp_resolve_redteam_challenges(trade_date: str = "", challenge_week: str = "") -> Dict[str, Any]:
        """Resolve prior-week challenges from realized rule_id PnL since each challenge date."""
        if shadow_db is None:
            return {"ok": False, "error": "shadow_db not configured"}
        return resolve_redteam_challenges(shadow_db, trade_date=trade_date or None, challenge_week=challenge_week)


def create_refiner_mcp_server(
    ledger_db: Path,
    *,
    shadow_db: Optional[Path] = None,
    intel_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> Any:
    """Create a FastMCP stdio/SSE server exposing TapeLock Strategy Refiner tools."""
    from mcp.server.fastmcp import FastMCP  # type: ignore

    mcp = FastMCP("tapelock-refiner", host=host, port=port)
    _register_mcp_eval_tools(mcp, ledger_db, shadow_db, lake_dir or DEFAULT_LAKE_DIR)
    _register_mcp_postmortem_tools(mcp, shadow_db, intel_db or shadow_db or ledger_db)
    return mcp


def run_refiner_mcp(
    *,
    ledger_db: Path,
    shadow_db: Optional[Path] = None,
    intel_db: Optional[Path] = None,
    lake_dir: Optional[Path] = None,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
) -> None:
    """Start the TapeLock Strategy Refiner FastMCP server."""
    server = create_refiner_mcp_server(
        ledger_db,
        shadow_db=shadow_db,
        intel_db=intel_db,
        lake_dir=lake_dir,
        host=host,
        port=port,
    )
    server.run(transport=transport)


def main() -> None:
    parser = argparse.ArgumentParser(description="TapeLock Strategy Refiner MCP Server")
    parser.add_argument("--ledger-db", type=Path, default=Path(r"D:\Orca\tapelock\data\trial_ledger.db"))
    parser.add_argument("--shadow-db", type=Path, default=Path(r"D:\Orca\tapelock\data\shadow.db"))
    parser.add_argument("--intel-db", type=Path, default=None)
    parser.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    run_refiner_mcp(
        ledger_db=args.ledger_db,
        shadow_db=args.shadow_db,
        intel_db=args.intel_db,
        lake_dir=args.lake_dir,
        transport=args.transport,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
