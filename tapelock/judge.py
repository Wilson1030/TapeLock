"""L3 Immutable Trial Ledger, Purged/Embargoed WF-CV, and Dual-Comparator J(pi) Judge."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from tapelock.sandbox import (
    AnonymizedPanel,
    AnonymizedPanelRunner,
    BacktestHarness,
    BacktestResult,
    DEFAULT_STRESS_SCENARIOS,
)
from tapelock.rules import normalize_date_str
from tapelock.universe import build_passive_null_weight_matrix

BJT = timezone(timedelta(hours=8))
EULER_GAMMA = 0.5772156649015329
DEFAULT_EMBARGO_DAYS = 40
DEFAULT_L2_TRAIN_MIN_DAYS = 252
DEFAULT_L2_TEST_BLOCK_DAYS = 63
DEFAULT_LOCKBOX_DAYS = 60
DEFAULT_DSR_THRESHOLD = 0.95
DEFAULT_PBO_THRESHOLD = 0.50
LEGACY_DSR_THRESHOLD = 0.95
LEGACY_PBO_THRESHOLD = 0.20
MIN_PBO_STRATEGIES = 4
DEFAULT_PBO_BLOCKS = 8
DEFAULT_COHORT_ALPHA = 0.05
MAX_COHORT_CANDIDATES = 3
DEFAULT_DEMOTE_ALPHA = 0.01
DEFAULT_L3_EPROCESS_ALPHA = 0.01
L3_GATE_MODE_LEGACY = "legacy_dsr_lcb"
L3_GATE_MODE_EPROCESS = "e_process_single_benchmark_v1"
L3_STATUS_PASSED = "PASSED"
L3_STATUS_REJECTED = "REJECTED"
L3_STATUS_NO_TRADES = "NO_TRADES"
L3_STATUS_INFEASIBLE_AT_TRACK_B = "INFEASIBLE_AT_TRACK_B"
L3_STATUS_MISSING_EVIDENCE = "MISSING_EVIDENCE"
# Wave 5: a moving-block bootstrap needs >= 3-day blocks to preserve serial dependence.
MIN_BOOTSTRAP_BLOCK_LENGTH = 3
# Wave 5: Bonferroni/alpha-spending across repeated challenger promotion checks per track.
DEFAULT_CHALLENGER_ALPHA_BASE = 0.05
# Single authoritative trial ledger location; nothing may implicitly fall back to shadow.db.
DEFAULT_LEDGER_DB = Path(r"D:\Orca\tapelock\data\trial_ledger.db")
BOOTSTRAP_BOT_WEEKLY_CAP = 2
BOOTSTRAP_GLOBAL_WEEKLY_CAP = 6
STEADY_BOT_WEEKLY_CAP = 1
STEADY_GLOBAL_WEEKLY_CAP = 3


def verdict_passes_thresholds(
    *,
    promoted: bool,
    j_pi: float,
    dsr: float,
    pbo: Optional[float],
    require_pbo: bool = False,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> bool:
    """Single threshold authority shared by judge receipts and refiner promotion gates.

    - j_pi must be strictly positive
    - DSR must clear ``dsr_threshold`` (default 0.95, inclusive >=)
    - PBO must be finite and <= ``pbo_threshold`` (default 0.50); a missing PBO fails closed
      whenever ``require_pbo`` is set
    """
    if not promoted or not (float(j_pi) > 0.0) or not (float(dsr) >= float(dsr_threshold)):
        return False
    if pbo is None:
        return not bool(require_pbo)
    return bool(math.isfinite(float(pbo)) and float(pbo) <= float(pbo_threshold))


def legacy_verdict_passes_thresholds(
    *,
    promoted: bool,
    j_pi: float,
    dsr: float,
    pbo: Optional[float],
    require_pbo: bool = False,
    dsr_threshold: float = LEGACY_DSR_THRESHOLD,
    pbo_threshold: float = LEGACY_PBO_THRESHOLD,
) -> bool:
    """Original pre-e-process DSR/LCB semantics: strict DSR > 0.95 and PBO <= 0.20."""
    if not promoted or not (float(j_pi) > 0.0) or not (float(dsr) > float(dsr_threshold)):
        return False
    if pbo is None:
        return not bool(require_pbo)
    return bool(math.isfinite(float(pbo)) and float(pbo) <= float(pbo_threshold))


def _is_hex_sha256(val: Any) -> bool:
    s = str(val or "").strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _positive_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = int(val)
    except (TypeError, ValueError):
        return None
    return num if num >= 1 else None


def _finite_nonneg_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if (math.isfinite(num) and num >= 0.0) else None


def _validate_eprocess_bounds(ep: Mapping[str, Any], alpha: float, threshold: float, d_val: int) -> bool:
    expected_t = e_process_threshold(1, d_val, alpha)
    if not math.isclose(alpha, DEFAULT_L3_EPROCESS_ALPHA, rel_tol=0.0, abs_tol=1e-12):
        return False
    if not math.isclose(threshold, expected_t, rel_tol=1e-9, abs_tol=1e-9):
        return False
    e_val = _finite_nonneg_float(ep.get("e_value"))
    max_e = _finite_nonneg_float(ep.get("max_e_value"))
    if e_val is None or max_e is None:
        return False
    return (e_val <= max_e + 1e-12) and (max_e < threshold)


def validate_eprocess_evidence(ep: Any) -> bool:
    """Validate single-benchmark L3 e-process contract and finite consistent trajectory."""
    if not isinstance(ep, Mapping):
        return False
    if ep.get("demote") is not False or ep.get("triggered") is not False or ep.get("trigger_index") is not None:
        return False
    streams = ep.get("streams")
    if not isinstance(streams, (list, tuple)) or list(streams) != ["vs_benchmark"]:
        return False
    d_val = _positive_int(ep.get("d"))
    alpha = _finite_nonneg_float(ep.get("alpha"))
    threshold = _finite_nonneg_float(ep.get("threshold"))
    if d_val != 1 or alpha is None or threshold is None:
        return False
    return _validate_eprocess_bounds(ep, alpha, threshold, d_val)


class LockboxAlreadyBurnedError(RuntimeError):
    """Raised when attempting to evaluate the single-burn Blind Lockbox twice for a strategy family."""


class CohortAlreadyConsumedError(LockboxAlreadyBurnedError):
    """Raised when attempting to open or consume a sealed lockbox cohort more than once."""


class CohortSealError(ValueError):
    """Raised when cohort sealing constraints (size, dates, overlap, frozen specs) are violated."""


class DuplicateTrialError(ValueError):
    """Raised when registering an identical candidate_id twice in TrialLedger."""


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def compute_candidate_id(
    strategy_family: str,
    feature_mode: str,
    source_code: str,
    params: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compute immutable SHA-256 candidate_id from canonical strategy specification."""
    payload = {
        "strategy_family": str(strategy_family),
        "feature_mode": str(feature_mode),
        "source_sha256": hashlib.sha256(str(source_code).encode("utf-8")).hexdigest(),
        "params": dict(params or {}),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class WalkForwardSplit:
    """Chronological Purged & Embargoed Walk-Forward CV split."""

    split_id: int
    train_start: int
    train_end: int
    embargo_start: int
    embargo_end: int
    test_start: int
    test_end: int

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start, self.train_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start, self.test_end)


def purged_walk_forward_splits(
    n_days: int,
    train_min: int,
    test_block: int,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> List[WalkForwardSplit]:
    """Generate strict chronological Purged & Embargoed WF-CV splits (embargo_days >= 40)."""
    if embargo_days < DEFAULT_EMBARGO_DAYS:
        raise ValueError(f"embargo_days must be >= {DEFAULT_EMBARGO_DAYS}, got {embargo_days}")
    if train_min <= 0 or test_block <= 0:
        raise ValueError(f"train_min and test_block must be positive, got {train_min}, {test_block}")
    if n_days <= 0:
        return []

    splits: List[WalkForwardSplit] = []
    split_id, train_end = 0, int(train_min)
    while train_end + int(embargo_days) + int(test_block) <= n_days:
        embargo_start = train_end
        test_start = embargo_start + int(embargo_days)
        test_end = test_start + int(test_block)
        splits.append(
            WalkForwardSplit(split_id, 0, train_end, embargo_start, test_start, test_start, test_end)
        )
        split_id += 1
        train_end += int(test_block)
    return splits


@dataclass(frozen=True)
class CSCVResult:
    """Combinatorially Symmetric Cross-Validation / Probability of Backtest Overfitting diagnostic."""

    pbo: float
    median_logit: float
    n_combinations: int
    n_blocks: int
    n_strategies: int


def _evaluate_cscv_combination(
    idx: List[int],
    block_sums: np.ndarray,
    block_sq: np.ndarray,
    total_sum: np.ndarray,
    total_sq: np.ndarray,
    half_n: float,
    k_cnt: int,
) -> Tuple[float, float]:
    is_sum = np.sum(block_sums[idx], axis=0)
    is_sq = np.sum(block_sq[idx], axis=0)
    oos_sum = total_sum - is_sum
    oos_sq = total_sq - is_sq

    is_mean = is_sum / half_n
    is_sr = is_mean / np.sqrt(np.maximum(1e-18, (is_sq / half_n) - (is_mean ** 2)))
    oos_mean = oos_sum / half_n
    oos_sr = oos_mean / np.sqrt(np.maximum(1e-18, (oos_sq / half_n) - (oos_mean ** 2)))

    best_k = int(np.argmax(is_sr))
    less = float(np.sum(oos_sr < oos_sr[best_k]))
    eq = float(np.sum(oos_sr == oos_sr[best_k]))
    omega = min(max((less + 0.5 * (eq + 1.0)) / float(k_cnt + 1), 1e-6), 1.0 - 1e-6)
    return omega, math.log(omega / (1.0 - omega))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF using Acklam approximation + Newton refinement (pure stdlib math)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be strictly in (0, 1), got {p}")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)

    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)

    # Two Newton-Raphson refinement steps to reach ~1e-15 accuracy
    for _ in range(2):
        err = _norm_cdf(x) - p
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        if pdf > 0.0:
            x -= err / pdf
    return x


def _validate_finite_array(arr: Any, name: str, *, ndim: int = 1, min_len: int = 1) -> np.ndarray:  # CHANGED
    vec = np.asarray(arr, dtype=np.float64)
    if vec.ndim != ndim:  # CHANGED
        raise ValueError(f"{name} must be {ndim}D, got shape {vec.shape}")  # CHANGED
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} contains NaN or Inf values")
    if vec.size == 0 or vec.shape[0] < min_len:  # CHANGED
        raise ValueError(f"{name} must be non-empty (length >= {min_len}), got shape {vec.shape}")  # CHANGED
    return vec


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_blocks: int = 8,
) -> CSCVResult:
    """Compute CSCV / PBO over contiguous aligned return blocks for K >= 2 candidate series."""
    mat = _validate_finite_array(returns_matrix, "returns_matrix", ndim=2, min_len=4)  # CHANGED
    if mat.shape[1] < 2:  # CHANGED
        raise ValueError(f"returns_matrix must have shape (T, K) with K >= 2, got {mat.shape}")

    t_len, k_cnt = mat.shape
    s_blocks = int(n_blocks)
    if s_blocks < 4 or s_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be an even integer >= 4, got {n_blocks}")
    if t_len < s_blocks:
        s_blocks = max(4, (t_len // 2) * 2)

    block_len = t_len // s_blocks
    blocks = mat[-(block_len * s_blocks) :, :].reshape(s_blocks, block_len, k_cnt)
    block_sums, block_sq = np.sum(blocks, axis=1), np.sum(blocks ** 2, axis=1)
    total_sum, total_sq = np.sum(block_sums, axis=0), np.sum(block_sq, axis=0)
    half_s = s_blocks // 2
    half_n = float(half_s * block_len)

    pairs = [
        _evaluate_cscv_combination(list(comb), block_sums, block_sq, total_sum, total_sq, half_n, k_cnt)
        for comb in itertools.combinations(range(s_blocks), half_s)
    ]
    omegas = np.asarray([p[0] for p in pairs], dtype=np.float64)
    logits = np.asarray([p[1] for p in pairs], dtype=np.float64)
    return CSCVResult(
        pbo=float(np.mean(omegas <= 0.5)),
        median_logit=float(np.median(logits)),
        n_combinations=len(pairs),
        n_blocks=s_blocks,
        n_strategies=k_cnt,
    )


def _deduplicate_strategy_columns(mat: np.ndarray) -> np.ndarray:
    """Keep only distinct finite strategy return columns (exact/allclose dedup)."""
    kept: List[np.ndarray] = []
    for j in range(mat.shape[1]):
        col = mat[:, j]
        if not any(np.allclose(col, prev) for prev in kept):
            kept.append(col)
    if not kept:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    return np.column_stack(kept)


def compute_eligible_pbo(
    returns_matrix: Optional[np.ndarray],
    *,
    n_blocks: int = DEFAULT_PBO_BLOCKS,
    min_strategies: int = MIN_PBO_STRATEGIES,
) -> Optional[CSCVResult]:
    """Compute CSCV/PBO only when >= min_strategies distinct real series and >= n_blocks nonempty blocks exist.

    Returns None (non-veto) when the matrix is missing, has fewer than ``min_strategies``
    distinct non-constant strategies, or has fewer than ``n_blocks`` samples (cannot form
    ``n_blocks`` nonempty blocks without shrinking). Non-finite values raise ValueError.
    """
    if returns_matrix is None:
        return None
    mat = _validate_finite_array(returns_matrix, "returns_matrix", ndim=2, min_len=1)
    s_blocks = int(n_blocks)
    if s_blocks < 4 or s_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be an even integer >= 4, got {n_blocks}")
    if mat.shape[0] < s_blocks:
        return None
    block_len = mat.shape[0] // s_blocks
    if block_len < 1:
        return None
    trimmed = mat[-(block_len * s_blocks) :, :]
    non_const = [j for j in range(trimmed.shape[1]) if float(np.std(trimmed[:, j])) > 1e-12]
    if len(non_const) < int(min_strategies):
        return None
    dedup = _deduplicate_strategy_columns(trimmed[:, non_const])
    if dedup.shape[1] < int(min_strategies):
        return None
    return compute_cscv_pbo(dedup, n_blocks=s_blocks)


def _sample_moments(r: np.ndarray) -> Tuple[float, float, float]:
    mu, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0, 3.0
    centered = r - mu
    m2 = float(np.mean(centered ** 2))
    skew = float(np.mean(centered ** 3)) / (m2 ** 1.5) if m2 > 1e-24 else 0.0
    kurt_raw = float(np.mean(centered ** 4)) / (m2 ** 2) if m2 > 1e-24 else 3.0
    return mu / sd, skew, kurt_raw


def _expected_max_sr(n_trials: int, t_len: int, trial_sr_variance: Optional[float]) -> float:
    n_t = max(1, int(n_trials))
    if n_t == 1:
        return 0.0
    z1 = _norm_ppf(1.0 - 1.0 / float(n_t))
    z2 = _norm_ppf(1.0 - 1.0 / (float(n_t) * math.e))
    var_sr = max(float(trial_sr_variance or 0.0), 1.0 / float(t_len - 1))
    return math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int = 1,
    trial_sr_variance: Optional[float] = None,
) -> Tuple[float, float]:
    """Compute (Deflated Sharpe Ratio in [0, 1], daily non-annualized sample SR)."""
    r = _validate_finite_array(returns, "returns", min_len=1)
    if trial_sr_variance is not None and (not math.isfinite(float(trial_sr_variance)) or float(trial_sr_variance) < 0.0):
        raise ValueError(f"trial_sr_variance must be finite and >= 0, got {trial_sr_variance}")
    t_len = len(r)
    if t_len < 3:
        return 0.0, 0.0

    sr, skew, kurt_raw = _sample_moments(r)
    if sr == 0.0 and float(np.std(r, ddof=1)) <= 1e-12:
        return 0.0, 0.0

    sr_0 = _expected_max_sr(n_trials, t_len, trial_sr_variance)
    sr_var_term = max(1e-12, 1.0 - skew * sr + 0.25 * (kurt_raw - 1.0) * (sr ** 2))
    z_stat = ((sr - sr_0) * math.sqrt(float(t_len - 1))) / math.sqrt(sr_var_term)
    return _norm_cdf(z_stat), float(sr)


def _daily_log_growth_uplift(r_pi: np.ndarray, r_bench: np.ndarray) -> np.ndarray:
    pi_arr = _validate_finite_array(r_pi, "strategy_returns", min_len=1)
    bench_arr = _validate_finite_array(r_bench, "benchmark_returns", min_len=1)
    a = np.log(np.maximum(1.0 + pi_arr, 1e-12))
    b = np.log(np.maximum(1.0 + bench_arr, 1e-12))
    return a - b


def _simultaneous_block_bootstrap_lcb(
    uplift_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    block_length: int = 10,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synchronized circular moving-block bootstrap simultaneous one-sided (1-alpha) LCB."""
    mat = _validate_finite_array(uplift_matrix, "uplift_matrix", ndim=2, min_len=1)  # CHANGED
    t_len, m_cnt = mat.shape
    mu_hat = np.mean(mat, axis=0)
    if m_cnt == 0:
        return mu_hat, mu_hat, np.zeros_like(mu_hat)
    # Fail-closed: fewer than 3 paired sessions cannot identify a dispersion, so the
    # mean must never be reported as a lower confidence bound (it would promote on noise).
    if t_len < 3:
        return np.minimum(mu_hat, 0.0), mu_hat, np.zeros_like(mu_hat)

    blk = max(MIN_BOOTSTRAP_BLOCK_LENGTH, min(int(block_length), max(1, t_len // 3)))
    n_blk = int(math.ceil(t_len / float(blk)))
    rng = np.random.default_rng(seed)

    boot_means = np.empty((n_bootstrap, m_cnt), dtype=np.float64)
    offsets = np.arange(blk)[None, :]
    for b in range(n_bootstrap):
        starts = rng.integers(0, t_len, size=n_blk)[:, None]
        idx = ((starts + offsets) % t_len).ravel()[:t_len]
        boot_means[b] = np.mean(uplift_matrix[idx], axis=0)

    se_hat = np.std(boot_means, axis=0, ddof=1)
    degenerate = se_hat <= 1e-12
    if np.any(degenerate):
        # Bootstrap dispersion collapsed (e.g. perfectly periodic blocks). Fall back to the
        # analytic standard error so a raw mu_hat is never reported as a lower confidence bound.
        sample_se = np.std(mat, axis=0, ddof=1) / math.sqrt(float(t_len))
        se_hat = np.where(degenerate, sample_se, se_hat)
    active = se_hat > 1e-12
    fail_closed = np.minimum(mu_hat, 0.0)
    if not np.any(active):
        # Zero-dispersion uplift: fail closed instead of echoing the raw mean as LCB.
        return fail_closed, mu_hat, se_hat

    max_t = np.max((boot_means[:, active] - mu_hat[None, active]) / se_hat[None, active], axis=1)
    q_sim = float(np.quantile(max_t, 1.0 - float(alpha)))
    lcb = np.where(active, mu_hat - q_sim * se_hat, fail_closed)
    return lcb, mu_hat, se_hat


@dataclass(frozen=True)
class JudgeVerdict:
    """Immutable L3 promotion verdict and statistical diagnostics."""

    candidate_id: str
    strategy_family: str
    feature_mode: str
    j_pi: float
    dsr: float
    sample_sr: float
    pbo: Optional[float]
    n_trials: int
    promoted: bool
    pairwise_lcb: Dict[str, float]
    pairwise_mean: Dict[str, float]
    leakage_violations: List[str] = field(default_factory=list)
    constraint_violations: List[str] = field(default_factory=list)
    reject_reasons: List[str] = field(default_factory=list)
    require_pbo: bool = False
    gate_mode: str = L3_GATE_MODE_LEGACY
    status: str = ""
    burnable: bool = True
    e_process: Optional[Dict[str, Any]] = None
    track: str = ""
    source_sha256: str = ""
    lockbox_start: str = ""
    lockbox_end: str = ""
    round_trips: Optional[int] = None

    def to_json(self) -> str:
        payload: Dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "strategy_family": self.strategy_family,
            "feature_mode": self.feature_mode,
            "j_pi": self.j_pi,
            "dsr": self.dsr,
            "sample_sr": self.sample_sr,
            "pbo": self.pbo,
            "n_trials": self.n_trials,
            "promoted": self.promoted,
            "pairwise_lcb": self.pairwise_lcb,
            "pairwise_mean": self.pairwise_mean,
            "leakage_violations": self.leakage_violations,
            "constraint_violations": self.constraint_violations,
            "reject_reasons": self.reject_reasons,
            "require_pbo": self.require_pbo,
            "gate_mode": self.gate_mode,
            "status": self.status,
            "burnable": self.burnable,
            "e_process": self.e_process,
            "track": self.track,
            "source_sha256": self.source_sha256,
            "lockbox_start": self.lockbox_start,
            "lockbox_end": self.lockbox_end,
            "round_trips": self.round_trips,
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _build_uplift_matrix(
    strategy_returns: Mapping[str, np.ndarray],
    passive_null_returns: Mapping[str, np.ndarray],
    cash_returns: Optional[Mapping[str, np.ndarray]],
    scenarios: Sequence[str],
) -> Tuple[List[str], np.ndarray]:
    pair_keys: List[str] = []
    uplift_cols: List[np.ndarray] = []
    t_len: Optional[int] = None

    for s in scenarios:
        r_pi = _validate_finite_array(strategy_returns[s], f"strategy_returns[{s!r}]", min_len=1)
        r_null = _validate_finite_array(passive_null_returns[s], f"passive_null_returns[{s!r}]", min_len=1)
        r_cash = (
            _validate_finite_array(cash_returns[s], f"cash_returns[{s!r}]", min_len=1)
            if (cash_returns is not None and s in cash_returns)
            else np.zeros_like(r_pi)
        )
        t_len = len(r_pi) if t_len is None else t_len
        if len(r_pi) != t_len or len(r_null) != t_len or len(r_cash) != t_len:
            raise ValueError(f"Mismatched return lengths on scenario {s!r}")

        pair_keys.extend((f"passive_null:{s}", f"cash:{s}"))
        uplift_cols.extend((_daily_log_growth_uplift(r_pi, r_null), _daily_log_growth_uplift(r_pi, r_cash)))
    return pair_keys, np.column_stack(uplift_cols)


def _collect_reject_reasons(
    j_pi: float,
    min_dsr: float,
    dsr_threshold: float,
    leak_list: Sequence[str],
    const_list: Sequence[str],
    *,
    pbo_val: Optional[float] = None,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    require_pbo: bool = False,
) -> List[str]:
    pbo_failed = (
        (require_pbo and pbo_val is None)
        or (pbo_val is not None and (not math.isfinite(float(pbo_val)) or float(pbo_val) > float(pbo_threshold)))
    )
    pbo_msg = (
        "PBO missing when require_pbo=True"
        if (require_pbo and pbo_val is None)
        else (f"PBO={float(pbo_val):.4f} > threshold={float(pbo_threshold):.4f}" if pbo_val is not None else "")
    )
    checks = (
        (not (j_pi > 0.0), f"J(pi)={j_pi:.6f} <= 0"),
        (not (min_dsr >= dsr_threshold), f"DSR={min_dsr:.4f} < threshold={dsr_threshold:.4f}"),
        (pbo_failed, pbo_msg),
        (bool(leak_list), f"Leakage violations: {list(leak_list)}"),
        (bool(const_list), f"Constraint violations: {list(const_list)}"),
    )
    return [msg for failed, msg in checks if failed]


def _validate_eval_scenarios(
    strategy_returns: Mapping[str, np.ndarray],
    passive_null_returns: Mapping[str, np.ndarray],
) -> List[str]:
    scenarios = sorted(strategy_returns.keys())
    if not scenarios:
        raise ValueError("strategy_returns must include at least one stress scenario")
    missing_passive = [s for s in scenarios if s not in passive_null_returns]
    if missing_passive:
        raise ValueError(f"passive_null_returns missing stress scenarios: {missing_passive}")
    return scenarios


def _compute_optional_pbo(peer_returns_matrix: Optional[np.ndarray], pbo_blocks: int) -> Optional[float]:
    res = compute_eligible_pbo(peer_returns_matrix, n_blocks=pbo_blocks, min_strategies=MIN_PBO_STRATEGIES)
    return res.pbo if res is not None else None


def evaluate_candidate(
    strategy_returns: Mapping[str, np.ndarray],
    passive_null_returns: Mapping[str, np.ndarray],
    *,
    cash_returns: Optional[Mapping[str, np.ndarray]] = None,
    candidate_id: str = "anonymous",
    strategy_family: str = "default",
    feature_mode: str = "combined",
    n_trials: int = 1,
    trial_sr_variance: Optional[float] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    require_pbo: bool = False,
    peer_returns_matrix: Optional[np.ndarray] = None,
    pbo_blocks: int = 8,
    alpha: float = 0.05,
    block_length: int = 10,
    n_bootstrap: int = 1000,
    seed: int = 42,
    leakage_violations: Sequence[str] = (),
    constraint_violations: Sequence[str] = (),
) -> JudgeVerdict:
    """Evaluate a candidate across dual comparators {passive_null, cash} and stress scenarios S."""
    scenarios = _validate_eval_scenarios(strategy_returns, passive_null_returns)
    pair_keys, uplift_mat = _build_uplift_matrix(strategy_returns, passive_null_returns, cash_returns, scenarios)
    lcb_vec, mean_vec, _ = _simultaneous_block_bootstrap_lcb(
        uplift_mat, alpha=alpha, block_length=block_length, n_bootstrap=n_bootstrap, seed=seed
    )
    j_pi = float(np.min(lcb_vec))
    dsr_vals = [
        compute_deflated_sharpe_ratio(strategy_returns[s], n_trials=n_trials, trial_sr_variance=trial_sr_variance)
        for s in scenarios
    ]
    min_dsr, min_sr = min(dsr_vals, key=lambda pair: pair[0])
    pbo_val = _compute_optional_pbo(peer_returns_matrix, pbo_blocks)
    leak_list, const_list = list(leakage_violations), list(constraint_violations)
    reject_reasons = _collect_reject_reasons(
        j_pi,
        min_dsr,
        dsr_threshold,
        leak_list,
        const_list,
        pbo_val=pbo_val,
        pbo_threshold=pbo_threshold,
        require_pbo=require_pbo,
    )

    return JudgeVerdict(
        candidate_id=candidate_id, strategy_family=strategy_family, feature_mode=feature_mode,
        j_pi=j_pi, dsr=min_dsr, sample_sr=min_sr, pbo=pbo_val, n_trials=int(n_trials),
        promoted=(len(reject_reasons) == 0),
        pairwise_lcb={k: float(v) for k, v in zip(pair_keys, lcb_vec)},
        pairwise_mean={k: float(v) for k, v in zip(pair_keys, mean_vec)},
        leakage_violations=leak_list, constraint_violations=const_list, reject_reasons=reject_reasons,
        require_pbo=bool(require_pbo),
    )


_LEDGER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trials (
    trial_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL UNIQUE,
    strategy_family TEXT NOT NULL,
    feature_mode TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    sample_sr REAL NOT NULL,
    j_pi REAL NOT NULL,
    dsr REAL NOT NULL,
    pbo REAL,
    promoted INTEGER NOT NULL,
    verdict_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_trials_update
BEFORE UPDATE ON trials
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on trials');
END;
CREATE TRIGGER IF NOT EXISTS forbid_trials_delete
BEFORE DELETE ON trials
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on trials');
END;

CREATE TABLE IF NOT EXISTS lockbox_claims (
    strategy_family TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_lockbox_claims_update
BEFORE UPDATE ON lockbox_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on lockbox_claims');
END;
CREATE TRIGGER IF NOT EXISTS forbid_lockbox_claims_delete
BEFORE DELETE ON lockbox_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on lockbox_claims');
END;

CREATE TABLE IF NOT EXISTS lockbox_burns (
    strategy_family TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    lockbox_start TEXT NOT NULL,
    lockbox_end TEXT NOT NULL,
    lockbox_days INTEGER NOT NULL,
    j_pi REAL NOT NULL,
    dsr REAL NOT NULL,
    promoted INTEGER NOT NULL,
    verdict_json TEXT NOT NULL,
    burned_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_lockbox_update
BEFORE UPDATE ON lockbox_burns
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on lockbox_burns');
END;
CREATE TRIGGER IF NOT EXISTS forbid_lockbox_delete
BEFORE DELETE ON lockbox_burns
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on lockbox_burns');
END;

CREATE TABLE IF NOT EXISTS candidate_shadow_bindings (
    candidate_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    bound_at TEXT NOT NULL
);
-- CHANGED: Preserve existing rows for audit while rejecting new shared bindings.
CREATE TRIGGER IF NOT EXISTS forbid_shared_shadow_binding
BEFORE INSERT ON candidate_shadow_bindings
WHEN EXISTS (SELECT 1 FROM candidate_shadow_bindings WHERE track = NEW.track AND arm_id = NEW.arm_id)
BEGIN
    SELECT RAISE(ABORT, 'Shadow challenger already bound');
END;
CREATE TRIGGER IF NOT EXISTS forbid_shadow_binding_update
BEFORE UPDATE ON candidate_shadow_bindings
BEGIN
    SELECT RAISE(ABORT, 'Shadow bindings are immutable');
END;

CREATE TABLE IF NOT EXISTS cohort_seals (
    cohort_id TEXT PRIMARY KEY,
    cohort_index INTEGER NOT NULL,
    track TEXT NOT NULL,
    lockbox_start TEXT NOT NULL,
    lockbox_end TEXT NOT NULL,
    lockbox_days INTEGER NOT NULL,
    purged_embargo_days INTEGER NOT NULL,
    k_candidates INTEGER NOT NULL,
    cohort_alpha REAL NOT NULL,
    candidate_alpha REAL NOT NULL,
    specs_json TEXT NOT NULL,
    sealed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_cohort_seals_update
BEFORE UPDATE ON cohort_seals
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on cohort_seals');
END;
CREATE TRIGGER IF NOT EXISTS forbid_cohort_seals_delete
BEFORE DELETE ON cohort_seals
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on cohort_seals');
END;

CREATE TABLE IF NOT EXISTS cohort_claims (
    cohort_id TEXT PRIMARY KEY,
    claimed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_cohort_claims_update
BEFORE UPDATE ON cohort_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on cohort_claims');
END;
CREATE TRIGGER IF NOT EXISTS forbid_cohort_claims_delete
BEFORE DELETE ON cohort_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on cohort_claims');
END;

CREATE TABLE IF NOT EXISTS cohort_consumptions (
    cohort_id TEXT PRIMARY KEY,
    lockbox_start TEXT NOT NULL,
    lockbox_end TEXT NOT NULL,
    results_json TEXT NOT NULL,
    consumed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_cohort_consumptions_update
BEFORE UPDATE ON cohort_consumptions
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on cohort_consumptions');
END;
CREATE TRIGGER IF NOT EXISTS forbid_cohort_consumptions_delete
BEFORE DELETE ON cohort_consumptions
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on cohort_consumptions');
END;

CREATE TABLE IF NOT EXISTS cohort_receipts (
    receipt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cohort_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    track TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    j_pi REAL NOT NULL,
    dsr REAL NOT NULL,
    pbo REAL,
    alpha_budget REAL NOT NULL,
    passed INTEGER NOT NULL,
    verdict_json TEXT NOT NULL,
    consumed_at TEXT NOT NULL,
    UNIQUE (cohort_id, candidate_id, track, policy_hash)
);
CREATE TRIGGER IF NOT EXISTS forbid_cohort_receipts_update
BEFORE UPDATE ON cohort_receipts
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on cohort_receipts');
END;
CREATE TRIGGER IF NOT EXISTS forbid_cohort_receipts_delete
BEFORE DELETE ON cohort_receipts
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on cohort_receipts');
END;

CREATE TABLE IF NOT EXISTS trial_reservations (
    reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    iso_year_week TEXT NOT NULL,
    track TEXT NOT NULL,
    bot_id TEXT NOT NULL,
    playbook_hash TEXT NOT NULL,
    budget_mode TEXT NOT NULL,
    bot_cap INTEGER NOT NULL,
    global_cap INTEGER NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_trial_reservations_update
BEFORE UPDATE ON trial_reservations
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on trial_reservations');
END;
CREATE TRIGGER IF NOT EXISTS forbid_trial_reservations_delete
BEFORE DELETE ON trial_reservations
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on trial_reservations');
END;

CREATE TABLE IF NOT EXISTS track_incumbent_states (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_track_incumbent_states_update
BEFORE UPDATE ON track_incumbent_states
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on track_incumbent_states');
END;
CREATE TRIGGER IF NOT EXISTS forbid_track_incumbent_states_delete
BEFORE DELETE ON track_incumbent_states
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on track_incumbent_states');
END;

-- Wave 5: immutable log of every S1 translation attempt and its decision-time opportunity set.
-- Nothing may be screened out before it lands here (zero pre-ledger screening / hidden trials).
CREATE TABLE IF NOT EXISTS decision_opportunity_sets (
    set_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_date TEXT NOT NULL,
    track TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    candidate_id TEXT NOT NULL DEFAULT '',
    rule_id TEXT NOT NULL DEFAULT '',
    rule_text TEXT NOT NULL DEFAULT '',
    logic_type TEXT NOT NULL DEFAULT 'SEMANTIC',
    opportunity_set_json TEXT NOT NULL DEFAULT '{}',
    outcome TEXT NOT NULL DEFAULT 'RECORDED',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_decision_opportunity_sets_update
BEFORE UPDATE ON decision_opportunity_sets
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on decision_opportunity_sets');
END;
CREATE TRIGGER IF NOT EXISTS forbid_decision_opportunity_sets_delete
BEFORE DELETE ON decision_opportunity_sets
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on decision_opportunity_sets');
END;

-- Wave 5: fixed-look / alpha-spending ledger for repeated challenger promotion checks.
CREATE TABLE IF NOT EXISTS challenger_promotion_checks (
    check_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL,
    candidate_id TEXT NOT NULL DEFAULT '',
    alpha_base REAL NOT NULL,
    alpha_k REAL NOT NULL,
    look_index INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forbid_challenger_promotion_checks_update
BEFORE UPDATE ON challenger_promotion_checks
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on challenger_promotion_checks');
END;
CREATE TRIGGER IF NOT EXISTS forbid_challenger_promotion_checks_delete
BEFORE DELETE ON challenger_promotion_checks
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on challenger_promotion_checks');
END;

-- Approved L3 receipt binding: (strategy_family, track, source_sha256, lockbox_start, lockbox_end).
CREATE TABLE IF NOT EXISTS l3_receipt_bindings (
    binding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cohort_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    strategy_family TEXT NOT NULL,
    track TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    lockbox_start TEXT NOT NULL,
    lockbox_end TEXT NOT NULL,
    lockbox_days INTEGER NOT NULL,
    gate_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    e_value REAL,
    max_e_value REAL,
    threshold REAL,
    alpha REAL,
    passed INTEGER NOT NULL,
    verdict_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (strategy_family, track, source_sha256, lockbox_start, lockbox_end)
);
CREATE TRIGGER IF NOT EXISTS forbid_l3_receipt_bindings_update
BEFORE UPDATE ON l3_receipt_bindings
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on l3_receipt_bindings');
END;
CREATE TRIGGER IF NOT EXISTS forbid_l3_receipt_bindings_delete
BEFORE DELETE ON l3_receipt_bindings
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on l3_receipt_bindings');
END;
CREATE TRIGGER IF NOT EXISTS forbid_l3_binding_duplicate_family_track
BEFORE INSERT ON l3_receipt_bindings
WHEN EXISTS (
    SELECT 1 FROM l3_receipt_bindings
    WHERE strategy_family = NEW.strategy_family AND track = NEW.track
)
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger one-shot violation: (strategy_family, track) already bound');
END;

-- Durable atomic one-shot claim per (strategy_family, track) across disjoint windows and revisions.
CREATE TABLE IF NOT EXISTS family_track_claims (
    strategy_family TEXT NOT NULL,
    track TEXT NOT NULL,
    cohort_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    lockbox_start TEXT NOT NULL,
    lockbox_end TEXT NOT NULL,
    claimed_at TEXT NOT NULL,
    PRIMARY KEY (strategy_family, track)
);
CREATE TRIGGER IF NOT EXISTS forbid_family_track_claims_update
BEFORE UPDATE ON family_track_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: UPDATE forbidden on family_track_claims');
END;
CREATE TRIGGER IF NOT EXISTS forbid_family_track_claims_delete
BEFORE DELETE ON family_track_claims
BEGIN
    SELECT RAISE(ABORT, 'TrialLedger is append-only: DELETE forbidden on family_track_claims');
END;
"""


class TrialLedger:
    """Append-only SQLite Trial Ledger enforcing SHA-256 registration and single-burn Blind Lockbox."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, *, immediate: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path), timeout=30.0, isolation_level=(None if immediate else "")
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(_LEDGER_SCHEMA_SQL)

    @property
    def n_trials(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM trials").fetchone()
            return int(row["cnt"]) if row is not None else 0

    def get_trial_sr_variance(self) -> Optional[float]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT sample_sr FROM trials").fetchall()
        if len(rows) < 2:
            return None
        srs = np.asarray([float(r["sample_sr"]) for r in rows], dtype=np.float64)
        return float(np.var(srs, ddof=1))

    def is_registered(self, candidate_id: str) -> bool:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT 1 FROM trials WHERE candidate_id = ?", (candidate_id,)).fetchone() is not None

    def bind_shadow_arm(self, candidate_id: str, *, arm_id: Optional[str] = None, track: str = "A") -> Tuple[str, str]:
        """Bind a registered candidate_id immutably to a specific (track, arm_id) shadow challenger."""
        target_arm = str(arm_id or candidate_id)
        target_track = str(track or "A").upper()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")  # CHANGED
            if conn.execute("SELECT 1 FROM trials WHERE candidate_id = ?", (candidate_id,)).fetchone() is None:
                raise ValueError(f"Cannot bind unregistered candidate_id: {candidate_id}")
            owner = conn.execute(  # CHANGED
                "SELECT candidate_id FROM candidate_shadow_bindings WHERE track = ? AND arm_id = ? AND candidate_id <> ?",
                (target_track, target_arm, candidate_id),
            ).fetchone()
            if owner is not None:
                raise ValueError(f"Shadow challenger {target_track}:{target_arm} already bound to {owner['candidate_id']}")
            existing = conn.execute(
                "SELECT track, arm_id FROM candidate_shadow_bindings WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if existing is not None:
                ex_track, ex_arm = str(existing["track"]), str(existing["arm_id"])
                if (ex_track, ex_arm) != (target_track, target_arm):
                    raise ValueError(f"Candidate {candidate_id} already bound to {ex_track}:{ex_arm}")
                return ex_track, ex_arm
            conn.execute(
                "INSERT INTO candidate_shadow_bindings (candidate_id, track, arm_id, bound_at) VALUES (?, ?, ?, ?)",
                (candidate_id, target_track, target_arm, _now_iso_bjt()),
            )
        return target_track, target_arm

    def get_bound_shadow_arm(self, candidate_id: str) -> Optional[Tuple[str, str]]:
        """Return (track, arm_id) bound to candidate_id, or None if unbound."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT track, arm_id FROM candidate_shadow_bindings WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return (str(row["track"]), str(row["arm_id"])) if row is not None else None

    def owns_shadow_arm(self, candidate_id: str, track: str, arm_id: str) -> bool:  # CHANGED
        """Confirm exclusive ownership, including for databases predating the constraint."""
        with closing(self._connect()) as conn:
            owners = conn.execute(
                "SELECT candidate_id FROM candidate_shadow_bindings WHERE track = ? AND arm_id = ?",
                (track, arm_id),
            ).fetchall()
        return len(owners) == 1 and owners[0]["candidate_id"] == candidate_id

    def register_trial(
        self,
        *,
        strategy_family: str,
        feature_mode: str,
        source_code: str,
        verdict: JudgeVerdict,
        params: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Append an immutable trial record keyed by SHA-256 candidate_id."""
        cand_id = compute_candidate_id(strategy_family, feature_mode, source_code, params)
        source_sha = hashlib.sha256(str(source_code).encode("utf-8")).hexdigest()
        spec_json = json.dumps(dict(params or {}), sort_keys=True, ensure_ascii=False)
        try:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO trials (
                            candidate_id, strategy_family, feature_mode, source_sha256, spec_json,
                            sample_sr, j_pi, dsr, pbo, promoted, verdict_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cand_id, strategy_family, feature_mode, source_sha, spec_json,
                            float(verdict.sample_sr), float(verdict.j_pi), float(verdict.dsr),
                            verdict.pbo, 1 if verdict.promoted else 0, verdict.to_json(), _now_iso_bjt(),
                        ),
                    )
        except sqlite3.IntegrityError as exc:
            raise DuplicateTrialError(f"Candidate {cand_id} already registered in TrialLedger") from exc
        return cand_id

    def is_lockbox_burned(self, strategy_family: str) -> bool:
        with closing(self._connect()) as conn:
            claimed = conn.execute(
                "SELECT 1 FROM lockbox_claims WHERE strategy_family = ?", (strategy_family,)
            ).fetchone()
            burned = conn.execute(
                "SELECT 1 FROM lockbox_burns WHERE strategy_family = ?", (strategy_family,)
            ).fetchone()
            return (claimed is not None) or (burned is not None)

    def is_family_track_burned(self, strategy_family: str, track: str) -> bool:
        """Return True if this strategy_family or (strategy_family, track) has already claimed/consumed a lockbox."""
        fam = str(strategy_family or "").strip()
        tr = str(track or "A").strip().upper()
        with closing(self._connect()) as conn:
            legacy = conn.execute(
                "SELECT 1 FROM lockbox_claims WHERE strategy_family = ? "
                "UNION ALL SELECT 1 FROM lockbox_burns WHERE strategy_family = ?",
                (fam, fam),
            ).fetchone()
            claimed = conn.execute(
                "SELECT 1 FROM family_track_claims WHERE strategy_family = ? AND track = ? LIMIT 1",
                (fam, tr),
            ).fetchone()
            bound = conn.execute(
                "SELECT 1 FROM l3_receipt_bindings WHERE strategy_family = ? AND track = ? LIMIT 1",
                (fam, tr),
            ).fetchone()
            return (legacy is not None) or (claimed is not None) or (bound is not None)

    def is_candidate_burned(self, candidate_id: str) -> bool:
        with closing(self._connect()) as conn:
            burned = conn.execute(
                "SELECT 1 FROM lockbox_burns WHERE candidate_id = ?", (str(candidate_id),)
            ).fetchone()
            trial = conn.execute(
                "SELECT 1 FROM trials WHERE candidate_id = ?", (str(candidate_id),)
            ).fetchone()
            receipt = conn.execute(
                "SELECT 1 FROM cohort_receipts WHERE candidate_id = ?", (str(candidate_id),)
            ).fetchone()
            return (burned is not None) or (trial is not None) or (receipt is not None)

    # (lockbox window, error class, human label) checked before any blind window is consumed.
    _LOCKBOX_WINDOW_GUARDS: Tuple[Tuple[str, str, type], ...] = (
        (
            "SELECT cohort_id AS ref, lockbox_start, lockbox_end FROM cohort_seals "
            "WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            "sealed cohort", CohortAlreadyConsumedError,
        ),
        (
            "SELECT cohort_id AS ref, lockbox_start, lockbox_end FROM cohort_consumptions "
            "WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            "consumed cohort", CohortAlreadyConsumedError,
        ),
        (
            "SELECT strategy_family AS ref, lockbox_start, lockbox_end FROM lockbox_burns "
            "WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            "burned lockbox", LockboxAlreadyBurnedError,
        ),
        (
            "SELECT cohort_id AS ref, lockbox_start, lockbox_end FROM l3_receipt_bindings "
            "WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            "bound L3 receipt", CohortAlreadyConsumedError,
        ),
        (
            "SELECT cohort_id AS ref, lockbox_start, lockbox_end FROM family_track_claims "
            "WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            "claimed family/track lockbox", CohortAlreadyConsumedError,
        ),
    )

    @classmethod
    def _assert_window_unused_tx(
        cls, conn: sqlite3.Connection, lockbox_start: str, lockbox_end: str
    ) -> None:
        """Refuse a lockbox window already sealed, consumed or burned by either API (Bug #11b)."""
        params = (str(lockbox_end), str(lockbox_start))
        for sql, label, exc_cls in cls._LOCKBOX_WINDOW_GUARDS:
            row = conn.execute(sql, params).fetchone()
            if row is not None:
                raise exc_cls(
                    f"Lockbox window [{lockbox_start}, {lockbox_end}] overlaps already {label} "
                    f"{row['ref']!r} [{row['lockbox_start']}, {row['lockbox_end']}]"
                )

    def _claim_lockbox_atomic(
        self,
        strategy_family: str,
        candidate_id: str,
        *,
        lockbox_start: Optional[str] = None,
        lockbox_end: Optional[str] = None,
    ) -> None:
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if lockbox_start and lockbox_end:
                    self._assert_window_unused_tx(conn, str(lockbox_start), str(lockbox_end))
                existing = conn.execute(
                    "SELECT 1 FROM lockbox_claims WHERE strategy_family = ? "
                    "UNION ALL SELECT 1 FROM lockbox_burns WHERE strategy_family = ?",
                    (strategy_family, strategy_family),
                ).fetchone()
                if existing is not None:
                    raise LockboxAlreadyBurnedError(
                        f"Blind Lockbox already burned for strategy_family={strategy_family!r}"
                    )
                conn.execute(
                    "INSERT INTO lockbox_claims (strategy_family, candidate_id, claimed_at) VALUES (?, ?, ?)",
                    (strategy_family, candidate_id, _now_iso_bjt()),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def _record_lockbox_verdict(
        self,
        strategy_family: str,
        candidate_id: str,
        lockbox_dates: Sequence[str],
        verdict: JudgeVerdict,
    ) -> None:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO lockbox_burns (
                    strategy_family, candidate_id, lockbox_start, lockbox_end,
                    lockbox_days, j_pi, dsr, promoted, verdict_json, burned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    strategy_family, candidate_id, str(lockbox_dates[0]), str(lockbox_dates[-1]),
                    len(lockbox_dates), float(verdict.j_pi), float(verdict.dsr),
                    1 if verdict.promoted else 0, verdict.to_json(), _now_iso_bjt(),
                ),
            )
            conn.execute("COMMIT;")
        finally:
            conn.close()

    def evaluate_lockbox(
        self,
        *,
        strategy_family: str,
        candidate_id: str,
        lockbox_dates: Sequence[str],
        eval_fn: Callable[[], JudgeVerdict],
        expected_lockbox_days: int = DEFAULT_LOCKBOX_DAYS,
    ) -> JudgeVerdict:
        """Enforce atomic BEGIN IMMEDIATE single-burn evaluation on the 60-day Blind Lockbox."""
        if len(lockbox_dates) != int(expected_lockbox_days):
            raise ValueError(
                f"Blind Lockbox requires exactly {expected_lockbox_days} trading days, got {len(lockbox_dates)}"
            )
        dates = [str(d) for d in lockbox_dates]
        self._claim_lockbox_atomic(
            strategy_family, candidate_id, lockbox_start=min(dates), lockbox_end=max(dates)
        )
        verdict = eval_fn()
        self._record_lockbox_verdict(strategy_family, candidate_id, lockbox_dates, verdict)
        return verdict

    @staticmethod
    def _unpack_cohort_tuple(item: Any) -> Tuple[str, str, str]:
        if isinstance(item, Mapping):
            return str(item.get("candidate_id") or "").strip(), str(item.get("track") or "A").strip().upper(), str(item.get("policy_hash") or "").strip()
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            return str(item[0] or "").strip(), str(item[1] or "A").strip().upper(), str(item[2] or "").strip()
        raise CohortSealError(f"Unsupported candidate spec format: {item!r}")

    @classmethod
    def _coerce_cohort_spec(cls, item: Any) -> Dict[str, str]:
        cid, tr, phash = cls._unpack_cohort_tuple(item)
        if not cid or not phash or tr not in ("A", "B"):
            raise CohortSealError(f"Invalid candidate spec (requires candidate_id, track in A/B, policy_hash): {item!r}")
        spec: Dict[str, str] = {"candidate_id": cid, "track": tr, "policy_hash": phash}
        if isinstance(item, Mapping):
            fam = str(item.get("strategy_family") or "").strip()
            sha = str(item.get("source_sha256") or "").strip().lower()
            if fam:
                spec["strategy_family"] = fam
            if sha:
                spec["source_sha256"] = sha
        return spec

    @classmethod
    def _normalize_cohort_specs(cls, candidate_specs: Sequence[Any]) -> List[Dict[str, str]]:
        specs: List[Dict[str, str]] = []
        seen: set[Tuple[str, str, str]] = set()
        for item in candidate_specs:
            spec = cls._coerce_cohort_spec(item)
            key = (spec["candidate_id"], spec["track"], spec["policy_hash"])
            if key in seen:
                raise CohortSealError(f"Duplicate candidate-track spec in cohort: {key!r}")
            seen.add(key)
            specs.append(spec)
        if not (1 <= len(specs) <= MAX_COHORT_CANDIDATES):
            raise CohortSealError(f"Cohort must freeze 1..{MAX_COHORT_CANDIDATES} candidate-track specs, got {len(specs)}")
        return specs

    @staticmethod
    def _check_seal_dates(dates: List[str], min_lockbox_days: int, req_exact: Optional[int]) -> None:
        if req_exact is not None and len(dates) != int(req_exact):
            raise CohortSealError(f"New-mode blind lockbox requires exactly {int(req_exact)} trading sessions, got {len(dates)}")
        if len(dates) < int(min_lockbox_days) or int(min_lockbox_days) < DEFAULT_LOCKBOX_DAYS:
            raise CohortSealError(f"Cohort blind lockbox requires >= {DEFAULT_LOCKBOX_DAYS} sessions, got {len(dates)}")
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise CohortSealError("lockbox_dates must be strictly increasing unique trading dates")

    @staticmethod
    def _validate_seal_inputs(
        cohort_id: str, lockbox_dates: Sequence[str], purged_embargo_days: int, min_lockbox_days: int,
        *, gate_mode: str = L3_GATE_MODE_LEGACY, exact_lockbox_days: Optional[int] = None,
    ) -> Tuple[str, List[str]]:
        cid_clean = str(cohort_id or "").strip()
        if not cid_clean:
            raise CohortSealError("cohort_id must be non-empty")
        if int(purged_embargo_days) < DEFAULT_EMBARGO_DAYS:
            raise CohortSealError(f"purged_embargo_days must be >= {DEFAULT_EMBARGO_DAYS}, got {purged_embargo_days}")
        dates = [str(d) for d in lockbox_dates]
        req_exact = exact_lockbox_days
        if req_exact is None and gate_mode == L3_GATE_MODE_EPROCESS:
            req_exact = DEFAULT_LOCKBOX_DAYS
        TrialLedger._check_seal_dates(dates, min_lockbox_days, req_exact)
        return cid_clean, dates

    @staticmethod
    def _claim_family_track_tx(
        conn: sqlite3.Connection, cid_clean: str, spec: Mapping[str, str],
        lb_start: str, lb_end: str, sealed_at: str,
    ) -> None:
        fam = str(spec.get("strategy_family") or "").strip()
        if not fam:
            return
        tr = str(spec["track"]).upper()
        legacy = conn.execute(
            "SELECT 1 FROM lockbox_claims WHERE strategy_family = ? "
            "UNION ALL SELECT 1 FROM lockbox_burns WHERE strategy_family = ?",
            (fam, fam),
        ).fetchone()
        if legacy is not None:
            raise LockboxAlreadyBurnedError(f"Blind Lockbox already burned for strategy_family={fam!r}")
        existing = conn.execute(
            "SELECT cohort_id, lockbox_start, lockbox_end FROM family_track_claims WHERE strategy_family = ? AND track = ? "
            "UNION ALL SELECT cohort_id, lockbox_start, lockbox_end FROM l3_receipt_bindings WHERE strategy_family = ? AND track = ? LIMIT 1",
            (fam, tr, fam, tr),
        ).fetchone()
        if existing is not None:
            raise CohortAlreadyConsumedError(
                f"One-shot lockbox already claimed/bound for ({fam!r}, {tr!r}) by {existing['cohort_id']!r} "
                f"[{existing['lockbox_start']}, {existing['lockbox_end']}]"
            )
        conn.execute(
            """
            INSERT INTO family_track_claims (
                strategy_family, track, cohort_id, candidate_id, source_sha256,
                lockbox_start, lockbox_end, claimed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (fam, tr, cid_clean, str(spec["candidate_id"]), str(spec.get("source_sha256") or ""), lb_start, lb_end, sealed_at),
        )

    @staticmethod
    def _insert_cohort_seal_tx(
        conn: sqlite3.Connection, cid_clean: str, eff_track: str, dates: Sequence[str],
        purged_embargo_days: int, norm_specs: Sequence[Mapping[str, str]],
    ) -> Tuple[int, float, float, str]:
        lb_start, lb_end = dates[0], dates[-1]
        if conn.execute("SELECT 1 FROM cohort_seals WHERE cohort_id = ?", (cid_clean,)).fetchone() is not None:
            raise CohortSealError(f"Cohort {cid_clean!r} is already sealed")
        overlap = conn.execute(
            "SELECT cohort_id, lockbox_start, lockbox_end FROM cohort_seals WHERE lockbox_start <= ? AND lockbox_end >= ? LIMIT 1",
            (lb_end, lb_start),
        ).fetchone()
        if overlap is not None:
            raise CohortAlreadyConsumedError(
                f"Lockbox window [{lb_start}, {lb_end}] overlaps already sealed cohort "
                f"{overlap['cohort_id']!r} [{overlap['lockbox_start']}, {overlap['lockbox_end']}]"
            )
        TrialLedger._assert_window_unused_tx(conn, lb_start, lb_end)
        sealed_at = _now_iso_bjt()
        for spec in norm_specs:
            TrialLedger._claim_family_track_tx(conn, cid_clean, spec, lb_start, lb_end, sealed_at)
        cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM cohort_seals").fetchone()
        cohort_index = int(cnt_row["cnt"] if cnt_row is not None else 0) + 1
        cohort_alpha = DEFAULT_COHORT_ALPHA / float(cohort_index * (cohort_index + 1))
        cand_alpha = cohort_alpha / float(len(norm_specs))
        conn.execute(
            """
            INSERT INTO cohort_seals (
                cohort_id, cohort_index, track, lockbox_start, lockbox_end, lockbox_days,
                purged_embargo_days, k_candidates, cohort_alpha, candidate_alpha, specs_json, sealed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid_clean, cohort_index, eff_track, lb_start, lb_end, len(dates),
                int(purged_embargo_days), len(norm_specs), cohort_alpha, cand_alpha,
                json.dumps(list(norm_specs), sort_keys=True, ensure_ascii=False), sealed_at,
            ),
        )
        return cohort_index, cohort_alpha, cand_alpha, sealed_at

    def seal_cohort(
        self,
        cohort_id: str,
        candidate_specs: Sequence[Any],
        lockbox_dates: Sequence[str],
        *,
        track: str = "MIXED",
        purged_embargo_days: int = DEFAULT_EMBARGO_DAYS,
        min_lockbox_days: int = DEFAULT_LOCKBOX_DAYS,
        gate_mode: str = L3_GATE_MODE_LEGACY,
        exact_lockbox_days: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Freeze <= 3 candidate-track specs before opening an unexposed purged lockbox tail."""
        cid_clean, dates = self._validate_seal_inputs(
            cohort_id, lockbox_dates, purged_embargo_days, min_lockbox_days,
            gate_mode=gate_mode, exact_lockbox_days=exact_lockbox_days,
        )
        norm_specs = self._normalize_cohort_specs(candidate_specs)
        tracks_set = {s["track"] for s in norm_specs}
        eff_track = next(iter(tracks_set)) if len(tracks_set) == 1 else str(track or "MIXED").upper()

        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cohort_index, cohort_alpha, cand_alpha, sealed_at = self._insert_cohort_seal_tx(
                    conn, cid_clean, eff_track, dates, purged_embargo_days, norm_specs,
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return {
            "cohort_id": cid_clean, "cohort_index": cohort_index, "track": eff_track,
            "lockbox_start": dates[0], "lockbox_end": dates[-1], "lockbox_days": len(dates),
            "purged_embargo_days": int(purged_embargo_days), "k_candidates": len(norm_specs),
            "cohort_alpha": cohort_alpha, "candidate_alpha": cand_alpha, "specs": norm_specs, "sealed_at": sealed_at,
        }

    def _claim_cohort_atomic(self, cohort_id: str) -> Dict[str, Any]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                seal = conn.execute("SELECT * FROM cohort_seals WHERE cohort_id = ?", (cohort_id,)).fetchone()
                if seal is None:
                    raise CohortSealError(f"Unknown cohort_id: {cohort_id!r}")
                existing = conn.execute(
                    "SELECT 1 FROM cohort_claims WHERE cohort_id = ? "
                    "UNION ALL SELECT 1 FROM cohort_consumptions WHERE cohort_id = ?",
                    (cohort_id, cohort_id),
                ).fetchone()
                if existing is not None:
                    raise CohortAlreadyConsumedError(f"Cohort {cohort_id!r} already consumed")
                conn.execute(
                    "INSERT INTO cohort_claims (cohort_id, claimed_at) VALUES (?, ?)",
                    (cohort_id, _now_iso_bjt()),
                )
                conn.execute("COMMIT;")
                return {
                    "cohort_id": str(seal["cohort_id"]),
                    "cohort_index": int(seal["cohort_index"]),
                    "track": str(seal["track"]),
                    "lockbox_start": str(seal["lockbox_start"]),
                    "lockbox_end": str(seal["lockbox_end"]),
                    "lockbox_days": int(seal["lockbox_days"]),
                    "purged_embargo_days": int(seal["purged_embargo_days"]),
                    "k_candidates": int(seal["k_candidates"]),
                    "cohort_alpha": float(seal["cohort_alpha"]),
                    "candidate_alpha": float(seal["candidate_alpha"]),
                    "specs": json.loads(str(seal["specs_json"])),
                }
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    @staticmethod
    def _receipt_pbo_ok(v: JudgeVerdict) -> bool:
        """A missing PBO fails closed whenever the verdict required peer-based PBO."""
        if v.pbo is None:
            return not bool(v.require_pbo)
        return math.isfinite(float(v.pbo)) and float(v.pbo) <= LEGACY_PBO_THRESHOLD

    @staticmethod
    def _has_valid_eprocess_payload(ep: Any) -> bool:
        return validate_eprocess_evidence(ep)

    @staticmethod
    def _matches_optional_spec(fam: str, sha: str, spec: Optional[Mapping[str, Any]]) -> bool:
        if not spec:
            return True
        exp_fam = str(spec.get("strategy_family") or "").strip()
        exp_sha = str(spec.get("source_sha256") or "").strip().lower()
        fam_ok = not exp_fam or fam == exp_fam
        sha_ok = not exp_sha or sha == exp_sha
        return fam_ok and sha_ok

    @staticmethod
    def _seal_window_matches(v: JudgeVerdict, seal_info: Mapping[str, Any]) -> bool:
        return (
            str(v.lockbox_start or "") == str(seal_info["lockbox_start"])
            and str(v.lockbox_end or "") == str(seal_info["lockbox_end"])
            and int(seal_info["lockbox_days"]) == DEFAULT_LOCKBOX_DAYS
        )

    @staticmethod
    def _spec_identity_matches(
        v: JudgeVerdict, cid: str, tr: str, seal_info: Mapping[str, Any], spec: Optional[Mapping[str, Any]],
    ) -> bool:
        fam, sha = str(v.strategy_family or "").strip(), str(v.source_sha256 or "").strip().lower()
        core_ok = (
            bool(fam) and _is_hex_sha256(sha)
            and str(v.candidate_id or "") == str(cid)
            and str(v.track or "").upper() == str(tr).upper()
        )
        return core_ok and TrialLedger._seal_window_matches(v, seal_info) and TrialLedger._matches_optional_spec(fam, sha, spec)

    @staticmethod
    def _eprocess_verdict_passes(
        v: JudgeVerdict,
        *,
        cid: str = "",
        tr: str = "",
        seal_info: Optional[Mapping[str, Any]] = None,
        spec: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Fail-closed validation for a new-version single-benchmark L3 e-process verdict."""
        flags_ok = (
            v.gate_mode == L3_GATE_MODE_EPROCESS and v.promoted and v.burnable
            and v.status == L3_STATUS_PASSED and not v.leakage_violations
            and not v.constraint_violations and _positive_int(v.round_trips) is not None
        )
        if not flags_ok or not validate_eprocess_evidence(v.e_process):
            return False
        if seal_info is not None:
            return TrialLedger._spec_identity_matches(v, cid, tr, seal_info, spec)
        return all((str(v.strategy_family).strip(), str(v.track).strip(), _is_hex_sha256(v.source_sha256)))

    @staticmethod
    def _opt_float(val: Any) -> Optional[float]:
        return float(val) if val is not None else None

    @staticmethod
    def _ensure_binding_claim_tx(
        conn: sqlite3.Connection, cohort_id: str, fam: str, tr: str,
        cid: str, src_sha: str, lb_start: str, lb_end: str, consumed_at: str,
    ) -> None:
        claim = conn.execute(
            "SELECT cohort_id FROM family_track_claims WHERE strategy_family = ? AND track = ?",
            (fam, tr),
        ).fetchone()
        if claim is not None and str(claim["cohort_id"]) != cohort_id:
            raise CohortAlreadyConsumedError(f"One-shot lockbox already claimed for ({fam!r}, {tr!r}) by {claim['cohort_id']!r}")
        if claim is None:
            conn.execute(
                """
                INSERT INTO family_track_claims (
                    strategy_family, track, cohort_id, candidate_id, source_sha256,
                    lockbox_start, lockbox_end, claimed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fam, tr, cohort_id, cid, src_sha, lb_start, lb_end, consumed_at),
            )

    @staticmethod
    def _binding_status_str(v: JudgeVerdict, passed: bool) -> str:
        return str(v.status or (L3_STATUS_PASSED if passed else L3_STATUS_REJECTED))

    @staticmethod
    def _write_l3_binding_tx(
        conn: sqlite3.Connection, cohort_id: str, cid: str, tr: str, phash: str,
        seal_info: Mapping[str, Any], v: JudgeVerdict, consumed_at: str, passed: bool,
    ) -> None:
        fam, src_sha = str(v.strategy_family or "").strip(), str(v.source_sha256 or "").strip().lower()
        if v.gate_mode != L3_GATE_MODE_EPROCESS or not fam or not src_sha:
            return
        lb_start, lb_end = str(seal_info["lockbox_start"]), str(seal_info["lockbox_end"])
        lb_days = int(seal_info["lockbox_days"])
        if lb_days != DEFAULT_LOCKBOX_DAYS:
            raise CohortSealError(f"New-mode binding requires exactly {DEFAULT_LOCKBOX_DAYS} sessions, got {lb_days}")
        TrialLedger._ensure_binding_claim_tx(conn, cohort_id, fam, tr, cid, src_sha, lb_start, lb_end, consumed_at)
        ep = v.e_process if isinstance(v.e_process, Mapping) else {}
        conn.execute(
            """
            INSERT INTO l3_receipt_bindings (
                cohort_id, candidate_id, strategy_family, track, source_sha256, policy_hash,
                lockbox_start, lockbox_end, lockbox_days, gate_mode, status,
                e_value, max_e_value, threshold, alpha, passed, verdict_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cohort_id, cid, fam, tr, src_sha, phash, lb_start, lb_end, lb_days,
                v.gate_mode, TrialLedger._binding_status_str(v, passed),
                TrialLedger._opt_float(ep.get("e_value")), TrialLedger._opt_float(ep.get("max_e_value")),
                TrialLedger._opt_float(ep.get("threshold")), TrialLedger._opt_float(ep.get("alpha")),
                1 if passed else 0, v.to_json(), consumed_at,
            ),
        )

    @staticmethod
    def _score_cohort_receipt(
        v: JudgeVerdict, cid: str, tr: str, seal_info: Mapping[str, Any],
        spec: Optional[Mapping[str, Any]], cand_alpha: float,
    ) -> Tuple[bool, float]:
        if v.gate_mode == L3_GATE_MODE_EPROCESS:
            passed = TrialLedger._eprocess_verdict_passes(v, cid=cid, tr=tr, seal_info=seal_info, spec=spec)
            ep_alpha = _finite_nonneg_float(v.e_process.get("alpha")) if isinstance(v.e_process, Mapping) else None
            return passed, (ep_alpha if (passed and ep_alpha is not None) else DEFAULT_L3_EPROCESS_ALPHA)
        passed = TrialLedger._receipt_pbo_ok(v) and legacy_verdict_passes_thresholds(
            promoted=bool(v.promoted), j_pi=float(v.j_pi), dsr=float(v.dsr), pbo=v.pbo,
            require_pbo=bool(v.require_pbo),
        )
        return passed, cand_alpha

    @staticmethod
    def _write_cohort_receipts_tx(
        conn: sqlite3.Connection, cohort_id: str, seal_info: Mapping[str, Any],
        expected_keys: set[Tuple[str, str, str]], verdicts: Mapping[Tuple[str, str, str], JudgeVerdict],
        consumed_at: str,
    ) -> List[Dict[str, Any]]:
        cand_alpha = float(seal_info["candidate_alpha"])
        spec_map = {(s["candidate_id"], s["track"], s["policy_hash"]): s for s in (seal_info.get("specs") or ())}
        receipts: List[Dict[str, Any]] = []
        for cid, tr, phash in sorted(expected_keys):
            v = verdicts[(cid, tr, phash)]
            passed, eff_alpha = TrialLedger._score_cohort_receipt(
                v, cid, tr, seal_info, spec_map.get((cid, tr, phash)), cand_alpha,
            )
            conn.execute(
                """
                INSERT INTO cohort_receipts (
                    cohort_id, candidate_id, track, policy_hash, j_pi, dsr, pbo,
                    alpha_budget, passed, verdict_json, consumed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cohort_id, cid, tr, phash, float(v.j_pi), float(v.dsr), v.pbo, eff_alpha, 1 if passed else 0, v.to_json(), consumed_at),
            )
            TrialLedger._write_l3_binding_tx(conn, cohort_id, cid, tr, phash, seal_info, v, consumed_at, passed)
            receipts.append({
                "cohort_id": cohort_id, "candidate_id": cid, "track": tr, "policy_hash": phash,
                "j_pi": float(v.j_pi), "dsr": float(v.dsr), "pbo": v.pbo,
                "alpha_budget": eff_alpha, "passed": passed, "gate_mode": v.gate_mode,
                "status": TrialLedger._binding_status_str(v, passed), "consumed_at": consumed_at,
            })
        conn.execute(
            "INSERT INTO cohort_consumptions (cohort_id, lockbox_start, lockbox_end, results_json, consumed_at) VALUES (?, ?, ?, ?, ?)",
            (cohort_id, seal_info["lockbox_start"], seal_info["lockbox_end"], json.dumps(receipts, sort_keys=True, ensure_ascii=False), consumed_at),
        )
        return receipts

    def consume_cohort(
        self,
        cohort_id: str,
        eval_batch_fn: Callable[[Dict[str, Any]], Mapping[Tuple[str, str, str], JudgeVerdict]],
    ) -> Dict[str, Any]:
        """Atomically consume a sealed cohort once and issue per-(candidate_id, track, policy_hash) receipts."""
        seal_info = self._claim_cohort_atomic(cohort_id)
        verdicts = eval_batch_fn(seal_info)
        expected_keys = {(s["candidate_id"], s["track"], s["policy_hash"]) for s in seal_info["specs"]}
        if set(verdicts.keys()) != expected_keys:
            raise CohortSealError(f"Cohort {cohort_id!r} evaluation keys {sorted(verdicts.keys())} != frozen specs {sorted(expected_keys)}")
        consumed_at = _now_iso_bjt()
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                receipts = self._write_cohort_receipts_tx(conn, cohort_id, seal_info, expected_keys, verdicts, consumed_at)
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()
        return {
            "cohort_id": cohort_id, "consumed": True, "cohort_alpha": seal_info["cohort_alpha"],
            "candidate_alpha": float(seal_info["candidate_alpha"]), "receipts": receipts, "consumed_at": consumed_at,
        }

    @staticmethod
    def _persisted_verdict_identity_ok(v: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
        pairs = (
            ("candidate_id", "candidate_id", str),
            ("strategy_family", "strategy_family", str),
            ("track", "track", lambda x: str(x).upper()),
            ("source_sha256", "source_sha256", lambda x: str(x).lower()),
            ("lockbox_start", "lockbox_start", str),
            ("lockbox_end", "lockbox_end", str),
        )
        return all(norm(v.get(vk) or "") == norm(row.get(rk) or "") for vk, rk, norm in pairs)

    @staticmethod
    def _persisted_row_header_ok(row: Mapping[str, Any]) -> bool:
        return (
            str(row.get("gate_mode") or "") == L3_GATE_MODE_EPROCESS
            and str(row.get("status") or "") == L3_STATUS_PASSED
            and int(row.get("passed") or 0) == 1
            and int(row.get("lockbox_days") or 0) == DEFAULT_LOCKBOX_DAYS
        )

    @staticmethod
    def _persisted_verdict_flags_ok(v: Mapping[str, Any]) -> bool:
        return (
            v.get("gate_mode") == L3_GATE_MODE_EPROCESS
            and v.get("status") == L3_STATUS_PASSED
            and v.get("promoted") is True
            and v.get("burnable") is True
            and not v.get("leakage_violations")
            and not v.get("constraint_violations")
            and _positive_int(v.get("round_trips")) is not None
        )

    @staticmethod
    def _persisted_eprocess_row_valid(row: Mapping[str, Any]) -> bool:
        if not TrialLedger._persisted_row_header_ok(row):
            return False
        v = _safe_json_mapping(row.get("verdict_json"))
        return (
            TrialLedger._persisted_verdict_flags_ok(v)
            and validate_eprocess_evidence(v.get("e_process"))
            and TrialLedger._persisted_verdict_identity_ok(v, row)
        )

    @staticmethod
    def _bound_l3_filters(
        fam: str, tr: str, sha: str,
        candidate_id: Optional[str], lockbox_start: Optional[str], lockbox_end: Optional[str],
    ) -> Tuple[str, Tuple[Any, ...]]:
        clauses = [
            "b.strategy_family = ?", "b.track = ?", "LOWER(b.source_sha256) = ?",
            "b.gate_mode = ?", "b.status = ?", "b.passed = 1", "r.passed = 1",
            "s.lockbox_days = ?", "c.lockbox_start = b.lockbox_start", "c.lockbox_end = b.lockbox_end",
        ]
        params: List[Any] = [fam, tr, sha, L3_GATE_MODE_EPROCESS, L3_STATUS_PASSED, DEFAULT_LOCKBOX_DAYS]
        for col, val in (("b.candidate_id", candidate_id), ("b.lockbox_start", lockbox_start), ("b.lockbox_end", lockbox_end)):
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(str(val))
        return " AND ".join(clauses), tuple(params)

    def has_bound_l3_pass(
        self,
        *,
        strategy_family: str,
        track: str,
        source_sha256: str,
        candidate_id: Optional[str] = None,
        lockbox_start: Optional[str] = None,
        lockbox_end: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return a verified new-version passing L3 receipt binding matching (family, track, source_sha256, window)."""
        fam, tr, sha = str(strategy_family or "").strip(), str(track or "A").strip().upper(), str(source_sha256 or "").strip().lower()
        if not fam or not _is_hex_sha256(sha):
            return None
        where, params = self._bound_l3_filters(fam, tr, sha, candidate_id, lockbox_start, lockbox_end)
        sql = (
            "SELECT b.* FROM l3_receipt_bindings AS b "
            "JOIN cohort_consumptions AS c ON c.cohort_id = b.cohort_id "
            "JOIN cohort_seals AS s ON s.cohort_id = b.cohort_id "
            "JOIN cohort_receipts AS r ON r.cohort_id = b.cohort_id "
            "  AND r.candidate_id = b.candidate_id AND r.track = b.track AND r.policy_hash = b.policy_hash "
            f"WHERE {where} ORDER BY b.binding_id DESC LIMIT 1"
        )
        with closing(self._connect()) as conn:
            row = conn.execute(sql, params).fetchone()
        out = dict(row) if row is not None else None
        return out if (out is not None and self._persisted_eprocess_row_valid(out)) else None

    def has_sealed_cohort_pass(
        self, candidate_id: str, track: str, policy_hash: str, *, require_new_version: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Return the passing cohort receipt matching exact (candidate_id, track, policy_hash), or None.

        Legacy receipts remain verifiable when ``require_new_version=False``. New approvals pass
        ``require_new_version=True`` to require a verified bound ``e_process_single_benchmark_v1`` receipt.
        """
        tr = str(track or "A").strip().upper()
        with closing(self._connect()) as conn:
            if require_new_version:
                row = conn.execute(
                    """
                    SELECT r.receipt_id, r.cohort_id, r.candidate_id, r.track, r.policy_hash,
                           r.j_pi, r.dsr, r.pbo, r.alpha_budget, r.passed, r.consumed_at,
                           c.lockbox_start, c.lockbox_end, s.lockbox_days, b.gate_mode, b.status,
                           b.strategy_family, b.source_sha256, b.verdict_json
                    FROM cohort_receipts AS r
                    JOIN cohort_consumptions AS c ON c.cohort_id = r.cohort_id
                    JOIN cohort_seals AS s ON s.cohort_id = r.cohort_id
                    JOIN l3_receipt_bindings AS b
                      ON b.cohort_id = r.cohort_id AND b.candidate_id = r.candidate_id
                     AND b.track = r.track AND b.policy_hash = r.policy_hash
                    WHERE r.candidate_id = ? AND r.track = ? AND r.policy_hash = ?
                      AND r.passed = 1 AND b.passed = 1 AND b.gate_mode = ? AND b.status = ?
                      AND s.lockbox_days = ? AND c.lockbox_start = b.lockbox_start AND c.lockbox_end = b.lockbox_end
                    ORDER BY r.receipt_id DESC LIMIT 1
                    """,
                    (str(candidate_id), tr, str(policy_hash), L3_GATE_MODE_EPROCESS, L3_STATUS_PASSED, DEFAULT_LOCKBOX_DAYS),
                ).fetchone()
                if row is None:
                    return None
                out = dict(row)
                return out if self._persisted_eprocess_row_valid(out) else None
            row = conn.execute(
                """
                SELECT r.receipt_id, r.cohort_id, r.candidate_id, r.track, r.policy_hash,
                       r.j_pi, r.dsr, r.pbo, r.alpha_budget, r.passed, r.consumed_at,
                       c.lockbox_start, c.lockbox_end
                FROM cohort_receipts AS r
                JOIN cohort_consumptions AS c ON c.cohort_id = r.cohort_id
                WHERE r.candidate_id = ? AND r.track = ? AND r.policy_hash = ? AND r.passed = 1
                ORDER BY r.receipt_id DESC LIMIT 1
                """,
                (str(candidate_id), tr, str(policy_hash)),
            ).fetchone()
        return dict(row) if row is not None else None

    def find_overlapping_cohort(self, lockbox_start: str, lockbox_end: str) -> Optional[Dict[str, Any]]:
        """Return the sealed cohort (or burned lockbox) whose window overlaps [start, end]."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT cohort_id, lockbox_start, lockbox_end, sealed_at FROM cohort_seals "
                "WHERE lockbox_start <= ? AND lockbox_end >= ? ORDER BY cohort_index ASC LIMIT 1",
                (str(lockbox_end), str(lockbox_start)),
            ).fetchone()
            if row is not None:
                return dict(row)
            burned = conn.execute(
                "SELECT strategy_family, candidate_id, lockbox_start, lockbox_end, burned_at "
                "FROM lockbox_burns WHERE lockbox_start <= ? AND lockbox_end >= ? "
                "ORDER BY burned_at ASC LIMIT 1",
                (str(lockbox_end), str(lockbox_start)),
            ).fetchone()
            if burned is not None:
                return {
                    "cohort_id": None,
                    "strategy_family": str(burned["strategy_family"]),
                    "candidate_id": str(burned["candidate_id"]),
                    "lockbox_start": str(burned["lockbox_start"]),
                    "lockbox_end": str(burned["lockbox_end"]),
                    "sealed_at": str(burned["burned_at"]),
                }
            bound = conn.execute(
                "SELECT cohort_id, strategy_family, track, source_sha256, candidate_id, lockbox_start, lockbox_end, created_at "
                "FROM l3_receipt_bindings WHERE lockbox_start <= ? AND lockbox_end >= ? "
                "ORDER BY binding_id ASC LIMIT 1",
                (str(lockbox_end), str(lockbox_start)),
            ).fetchone()
            if bound is not None:
                return dict(bound)
        return None

    def list_cohorts(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            seals = conn.execute("SELECT * FROM cohort_seals ORDER BY cohort_index DESC").fetchall()
            cons_map = {
                str(r["cohort_id"]): dict(r)
                for r in conn.execute("SELECT * FROM cohort_consumptions").fetchall()
            }
            rec_by_cohort: Dict[str, List[Dict[str, Any]]] = {}
            for r in conn.execute("SELECT * FROM cohort_receipts ORDER BY receipt_id ASC").fetchall():
                rec_by_cohort.setdefault(str(r["cohort_id"]), []).append(dict(r))
        out: List[Dict[str, Any]] = []
        for s in seals:
            cid = str(s["cohort_id"])
            cons = cons_map.get(cid)
            out.append({
                **dict(s),
                "specs": json.loads(str(s["specs_json"])),
                "consumed": cons is not None,
                "consumed_at": cons["consumed_at"] if cons else None,
                "receipts": rec_by_cohort.get(cid, []),
            })
        return out

    @staticmethod
    def _iso_week_key(trade_date: Optional[str] = None) -> str:
        dt_str = (str(trade_date)[:10] if trade_date else _now_iso_bjt()[:10])
        iso = date.fromisoformat(dt_str).isocalendar()
        return f"{iso.year}-W{iso.week:02d}"

    @staticmethod
    def _is_reservation_consumed(conn: sqlite3.Connection, bid: str, phash: str) -> bool:
        burned = conn.execute("SELECT 1 FROM lockbox_burns WHERE candidate_id LIKE ?", (f"{phash}%",)).fetchone()
        receipt = conn.execute("SELECT 1 FROM cohort_receipts WHERE policy_hash = ?", (phash,)).fetchone()
        trial = conn.execute("SELECT 1 FROM trials WHERE candidate_id LIKE ?", (f"{phash}%",)).fetchone()
        return (burned is not None) or (receipt is not None) or (trial is not None)

    @staticmethod
    def _expire_prior_week_reservations_tx(conn: sqlite3.Connection, iso_wk: str, now_ts: str) -> int:
        """Append EXPIRED markers for prior-week reservations that were never consumed.

        trial_reservations is append-only (UPDATE/DELETE forbidden), so expiry is recorded as a
        new marker row; weekly caps and duplicate detection only ever read the current ISO week.
        """
        rows = conn.execute(
            """
            SELECT reservation_id, iso_year_week, track, bot_id, playbook_hash, budget_mode, bot_cap, global_cap
            FROM trial_reservations
            WHERE status = 'RESERVED' AND iso_year_week <> ?
            ORDER BY reservation_id ASC
            """,
            (iso_wk,),
        ).fetchall()
        # Expiry is append-only, so one reservation can accumulate several markers over time:
        # skip any (week, track, bot, hash) that already carries an expiry/consumption marker.
        already_marked = {
            (str(r["iso_year_week"]), str(r["track"]), str(r["bot_id"]), str(r["playbook_hash"]))
            for r in conn.execute(
                "SELECT iso_year_week, track, bot_id, playbook_hash FROM trial_reservations "
                "WHERE status IN ('EXPIRED', 'CONSUMED')"
            ).fetchall()
        }
        expired = 0
        for row in rows:
            phash = str(row["playbook_hash"])
            key = (str(row["iso_year_week"]), str(row["track"]), str(row["bot_id"]), phash)
            if key in already_marked or TrialLedger._is_reservation_consumed(conn, str(row["bot_id"]), phash):
                continue
            already_marked.add(key)
            conn.execute(
                """
                INSERT INTO trial_reservations (
                    iso_year_week, track, bot_id, playbook_hash, budget_mode, bot_cap, global_cap, status, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'EXPIRED', ?, ?)
                """,
                (
                    str(row["iso_year_week"]), str(row["track"]), str(row["bot_id"]), phash,
                    str(row["budget_mode"]), int(row["bot_cap"]), int(row["global_cap"]),
                    f"PRIOR_WEEK_UNCONSUMED:reservation={int(row['reservation_id'])}", now_ts,
                ),
            )
            expired += 1
        return expired

    @staticmethod
    def _weekly_usage_tx(conn: sqlite3.Connection, iso_wk: str, bid: str) -> Tuple[int, int]:
        global_used = int(conn.execute(
            "SELECT COUNT(*) AS cnt FROM trial_reservations WHERE iso_year_week = ? AND status = 'RESERVED'", (iso_wk,)
        ).fetchone()["cnt"])
        bot_used = int(conn.execute(
            "SELECT COUNT(*) AS cnt FROM trial_reservations WHERE iso_year_week = ? AND bot_id = ? AND status = 'RESERVED'",
            (iso_wk, bid),
        ).fetchone()["cnt"])
        return global_used, bot_used

    @staticmethod
    def _reserve_weekly_slot_tx(
        conn: sqlite3.Connection, iso_wk: str, tr: str, bid: str, phash: str,
        mode: str, bot_cap: int, global_cap: int,
    ) -> Tuple[Optional[int], int, int, str, str, bool]:
        now_ts = _now_iso_bjt()
        TrialLedger._expire_prior_week_reservations_tx(conn, iso_wk, now_ts)
        # Duplicate detection is scoped to this ISO week + track + bot + playbook hash.
        dup = conn.execute(
            "SELECT reservation_id, bot_id FROM trial_reservations "
            "WHERE iso_year_week = ? AND track = ? AND bot_id = ? AND playbook_hash = ? AND status = 'RESERVED' "
            "ORDER BY reservation_id DESC LIMIT 1",
            (iso_wk, tr, bid, phash),
        ).fetchone()
        global_used, bot_used = TrialLedger._weekly_usage_tx(conn, iso_wk, bid)
        if dup is not None:
            if TrialLedger._is_reservation_consumed(conn, str(dup["bot_id"]), phash):
                return None, 0, 0, "DUPLICATE", "PLAYBOOK_HASH_ALREADY_TRIED", True
            # Resuming an existing reservation must still respect the weekly caps.
            other_global, other_bot = max(0, global_used - 1), max(0, bot_used - 1)
            if other_global >= global_cap:
                return int(dup["reservation_id"]), other_bot, other_global, "QUEUED", f"WEEKLY_GLOBAL_CAP_REACHED:{other_global}/{global_cap}", False
            if other_bot >= bot_cap:
                return int(dup["reservation_id"]), other_bot, other_global, "QUEUED", f"WEEKLY_BOT_CAP_REACHED:{other_bot}/{bot_cap}", False
            return int(dup["reservation_id"]), other_bot, other_global, "RESERVED", "RESUMED_UNCONSUMED_RESERVATION", False
        status, reason = (
            ("QUEUED", f"WEEKLY_GLOBAL_CAP_REACHED:{global_used}/{global_cap}") if global_used >= global_cap
            else ("QUEUED", f"WEEKLY_BOT_CAP_REACHED:{bot_used}/{bot_cap}") if bot_used >= bot_cap
            else ("RESERVED", "OK")
        )
        cur = conn.execute(
            """
            INSERT INTO trial_reservations (
                iso_year_week, track, bot_id, playbook_hash, budget_mode, bot_cap, global_cap, status, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (iso_wk, tr, bid, phash, mode, bot_cap, global_cap, status, reason, now_ts),
        )
        return int(cur.lastrowid), bot_used, global_used, status, reason, False

    @staticmethod
    def _weekly_caps(has_active_incumbent: bool) -> Tuple[str, int, int]:
        if has_active_incumbent:
            return "steady_state", STEADY_BOT_WEEKLY_CAP, STEADY_GLOBAL_WEEKLY_CAP
        return "bootstrap", BOOTSTRAP_BOT_WEEKLY_CAP, BOOTSTRAP_GLOBAL_WEEKLY_CAP

    def has_any_active_incumbent(self) -> bool:
        """Return True when ANY track (A or B) currently holds an ACTIVE incumbent."""
        for tr in ("A", "B"):
            st = self.get_incumbent_state(tr)
            if st is not None and str(st.get("state") or "") == "ACTIVE":
                return True
        return False

    def _exec_reserve_weekly_tx(
        self, iso_wk: str, tr: str, bid: str, phash: str, mode: str, bot_cap: int, global_cap: int,
    ) -> Tuple[Optional[int], int, int, str, str, bool]:
        conn = self._connect(immediate=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                out = self._reserve_weekly_slot_tx(conn, iso_wk, tr, bid, phash, mode, bot_cap, global_cap)
                conn.execute("COMMIT;")
                return out
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def reserve_weekly_trial(
        self,
        bot_id: str,
        track: str,
        playbook_hash: str,
        *,
        has_active_incumbent: Optional[bool] = None,
        trade_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically reserve an adaptive ISO-week L3 trial slot (2/6 bootstrap vs 1/3 steady-state)."""
        tr, bid, phash = str(track or "A").strip().upper(), str(bot_id or "").strip(), str(playbook_hash or "").strip()
        if not bid or not phash:
            raise ValueError("bot_id and playbook_hash must be non-empty")
        iso_wk = self._iso_week_key(trade_date)
        mode, bot_cap, global_cap = self._weekly_caps(bool(has_active_incumbent) or self.has_any_active_incumbent())
        res_id, bot_used, global_used, status, reason, is_dup = self._exec_reserve_weekly_tx(
            iso_wk, tr, bid, phash, mode, bot_cap, global_cap,
        )
        reserved = (status == "RESERVED") and not is_dup
        return {
            "reservation_id": res_id, "reserved": reserved, "queued": (not reserved and not is_dup), "duplicate_hash": is_dup,
            "iso_year_week": iso_wk, "track": tr, "bot_id": bid, "playbook_hash": phash, "budget_mode": mode,
            "bot_cap": bot_cap, "global_cap": global_cap,
            "bot_used": bot_used + int(reserved), "global_used": global_used + int(reserved),
            "status": status, "reason": reason,
        }

    def get_weekly_budget_status(
        self, *, has_active_incumbent: Optional[bool] = None, trade_date: Optional[str] = None
    ) -> Dict[str, Any]:
        eff_active = bool(has_active_incumbent) or self.has_any_active_incumbent()
        iso_wk = self._iso_week_key(trade_date)
        mode, bot_cap, global_cap = self._weekly_caps(eff_active)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT bot_id, status FROM trial_reservations WHERE iso_year_week = ?",
                (iso_wk,),
            ).fetchall()
            n_trials = int(conn.execute("SELECT COUNT(*) AS cnt FROM trials").fetchone()["cnt"])
        by_bot: Dict[str, int] = {}
        global_used = 0
        queued_count = 0
        for r in rows:
            st = str(r["status"])
            if st == "RESERVED":
                global_used += 1
                bid = str(r["bot_id"])
                by_bot[bid] = by_bot.get(bid, 0) + 1
            elif st == "QUEUED":
                queued_count += 1
        return {
            "iso_year_week": iso_wk,
            "budget_mode": mode,
            "bot_cap": bot_cap,
            "global_cap": global_cap,
            "global_used": global_used,
            "global_remaining": max(0, global_cap - global_used),
            "by_bot": by_bot,
            "queued_count": queued_count,
            "cumulative_n_trials": n_trials,
        }

    @staticmethod
    def alpha_spending_level(alpha_base: float, look_index: int) -> float:
        """alpha_k = alpha / (k * (k + 1)) so repeated looks cannot inflate false positives."""
        k = max(1, int(look_index))
        return float(alpha_base) / float(k * (k + 1))

    def challenger_promotion_check_count(self, track: str) -> int:
        tr = str(track or "A").strip().upper()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM challenger_promotion_checks WHERE track = ?", (tr,)
            ).fetchone()
        return int(row[0] or 0) if row is not None else 0

    def record_challenger_promotion_check(
        self, track: str, candidate_id: str = "", alpha_base: float = DEFAULT_CHALLENGER_ALPHA_BASE,
    ) -> Dict[str, Any]:
        """Record one challenger promotion look for ``track`` and return its alpha-spent level."""
        tr = str(track or "A").strip().upper()
        base = float(alpha_base)
        with closing(self._connect()) as conn, conn:
            prior = conn.execute(
                "SELECT COUNT(*) FROM challenger_promotion_checks WHERE track = ?", (tr,)
            ).fetchone()
            k = int(prior[0] or 0) + 1
            alpha_k = self.alpha_spending_level(base, k)
            conn.execute(
                "INSERT INTO challenger_promotion_checks (track, candidate_id, alpha_base, alpha_k, look_index, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (tr, str(candidate_id), base, alpha_k, k, _now_iso_bjt()),
            )
        return {"track": tr, "look_index": k, "alpha_base": base, "alpha_k": alpha_k}

    def record_decision_opportunity_set(
        self,
        decision_date: str,
        track: str,
        *,
        source: str = "",
        candidate_id: str = "",
        rule_id: str = "",
        rule_text: str = "",
        logic_type: str = "SEMANTIC",
        opportunity_set: Optional[Mapping[str, Any]] = None,
        outcome: str = "RECORDED",
        notes: str = "",
    ) -> int:
        """Append one S1 translation attempt + decision-time opportunity set (never filtered)."""
        dt = normalize_date_str(decision_date)
        tr = str(track or "A").strip().upper()
        lt = str(logic_type or "SEMANTIC").strip().upper()
        if lt not in ("QUANT", "SEMANTIC"):
            raise ValueError(f"Unsupported logic_type: {logic_type!r}")
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO decision_opportunity_sets (
                    decision_date, track, source, candidate_id, rule_id, rule_text,
                    logic_type, opportunity_set_json, outcome, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dt, tr, str(source), str(candidate_id), str(rule_id), str(rule_text), lt,
                    json.dumps(dict(opportunity_set or {}), sort_keys=True, ensure_ascii=False),
                    str(outcome or "RECORDED"), str(notes), _now_iso_bjt(),
                ),
            )
            return int(cur.lastrowid)

    def list_decision_opportunity_sets(
        self, *, decision_date: Optional[str] = None, track: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if decision_date:
            clauses.append("decision_date = ?")
            params.append(normalize_date_str(decision_date))
        if track:
            clauses.append("track = ?")
            params.append(str(track).strip().upper())
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        params.append(max(1, int(limit)))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM decision_opportunity_sets {where}ORDER BY set_id DESC LIMIT ?", params
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["opportunity_set"] = json.loads(str(item.pop("opportunity_set_json") or "{}"))
            except Exception:
                item["opportunity_set"] = {}
            out.append(item)
        return out

    def record_incumbent_state(
        self,
        track: str,
        arm_id: str,
        candidate_id: str,
        state: str,
        *,
        reason: str = "",
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        tr = str(track or "A").strip().upper()
        st = str(state or "").strip().upper()
        if st not in ("ACTIVE", "DEMOTED_SELL_ONLY", "CASH_IDLE"):
            raise ValueError(f"Unsupported incumbent state: {state!r}")
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO track_incumbent_states (
                    track, arm_id, candidate_id, state, reason, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tr, str(arm_id), str(candidate_id), st, str(reason),
                    json.dumps(dict(details or {}), sort_keys=True, ensure_ascii=False),
                    _now_iso_bjt(),
                ),
            )
            return int(cur.lastrowid)

    def get_incumbent_state(self, track: str) -> Optional[Dict[str, Any]]:
        tr = str(track or "A").strip().upper()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM track_incumbent_states WHERE track = ? ORDER BY event_id DESC LIMIT 1",
                (tr,),
            ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["details"] = json.loads(str(out.get("details_json") or "{}"))
        return out


@dataclass(frozen=True)
class EProcessStreamSpec:
    """Predeclared bounded Hoeffding sub-Gaussian e-process stream specification."""

    name: str
    low: float
    high: float
    lam: float


DEFAULT_EPROCESS_STREAMS: Dict[str, EProcessStreamSpec] = {
    "vs_cash": EProcessStreamSpec("vs_cash", low=-0.05, high=0.05, lam=1.0),
    "vs_passive_null": EProcessStreamSpec("vs_passive_null", low=-0.05, high=0.05, lam=1.0),
    "excess_adverse_cost": EProcessStreamSpec("excess_adverse_cost", low=-0.005, high=0.02, lam=1.0),
}

# Strictly predictable anytime-valid e-process calibration for the degradation guardrail.
# Every step standardises the observation by a scale estimated ONLY from strictly prior
# observations, clips it predictably to [-C, C] (so the bounded log-MGF is exact), and
# multiplies a supermartingale factor exp(lam*z - log cosh(lam*C)). A convex mixture over a
# fixed lambda grid and over a universal prior on the changepoint (restart) index stays a
# supermartingale, so Ville's inequality bounds the false-positive rate for ANY stream
# distribution (Gaussian, heavy-tailed, volatility-regime-shift).
EPROCESS_LAMBDA_MULTS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
EPROCESS_CLIP_BOUND = 1.0
EPROCESS_MIN_STREAM_SCALE = 1e-4
EPROCESS_SCALE_INFLATION = 1.0
EPROCESS_RESTART_PRIOR_POWER = 1.5
# zeta(1.5) so that sum_k k^-1.5 / zeta(1.5) == 1 exactly: the restart weights never exceed 1.
EPROCESS_RESTART_PRIOR_ZETA = 2.612375348685488


@dataclass(frozen=True)
class EProcessStreamResult:
    """Sequential e-process test result for one monitored degradation stream."""

    name: str
    n_obs: int
    e_value: float
    max_e_value: float
    threshold: float
    triggered: bool
    trigger_index: Optional[int]


@dataclass(frozen=True)
class EProcessReport:
    """Combined 3-stream sequential e-process guardrail evaluation."""

    demote: bool
    threshold: float
    d: int
    k: int
    alpha: float
    streams: Dict[str, EProcessStreamResult]
    triggered_streams: List[str]


def e_process_threshold(n_streams: int, d: int = 1, alpha: float = DEFAULT_DEMOTE_ALPHA) -> float:
    """Ville/Bonferroni wealth threshold shared by every guardrail stream."""
    d_int = max(1, int(d))
    return float(max(1, int(n_streams))) * 0.5 * float(d_int) * float(d_int + 1) / float(alpha)


def _predictable_stream_scale(prefix: np.ndarray, *, floor: float, inflation: float) -> float:
    """Scale from strictly prior observations only (RMS), floored so z stays finite."""
    if prefix.size == 0:
        return floor
    rms = math.sqrt(float(np.mean(prefix ** 2)))
    if not math.isfinite(rms):
        return floor
    return max(float(inflation) * rms, float(floor))


def _predictable_standardized_stream(
    clipped: np.ndarray, spec: EProcessStreamSpec,
) -> Tuple[np.ndarray, int]:
    """Clip x_t to the spec range, then predictably standardise to |z_t| <= CLIP_BOUND."""
    n_obs = int(clipped.size)
    z = np.zeros(n_obs, dtype=np.float64)
    init_scale = max(abs(float(spec.low)), abs(float(spec.high)), EPROCESS_MIN_STREAM_SCALE)
    clip = float(EPROCESS_CLIP_BOUND)
    for t in range(n_obs):
        if t == 0:
            scale = init_scale
        else:
            scale = _predictable_stream_scale(
                clipped[:t], floor=EPROCESS_MIN_STREAM_SCALE, inflation=EPROCESS_SCALE_INFLATION
            )
        raw = float(clipped[t]) / max(scale, EPROCESS_MIN_STREAM_SCALE)
        z[t] = min(max(raw, -clip), clip)
    return z, n_obs


def _restart_prior_weights(n_obs: int) -> np.ndarray:
    """Universal changepoint prior w_k = k^-1.5 / zeta(1.5) (partial sums stay <= 1)."""
    k = np.arange(1, n_obs + 1, dtype=np.float64)
    return np.power(k, -float(EPROCESS_RESTART_PRIOR_POWER)) / float(EPROCESS_RESTART_PRIOR_ZETA)


def _log_cosh_bound(lam: float) -> float:
    """Exact worst-case log-MGF for a mean-nonpositive variable bounded in [-C, C]."""
    return math.log(math.cosh(float(lam) * float(EPROCESS_CLIP_BOUND)))


def _mixture_e_log_trajectory(z: np.ndarray, lambdas: Sequence[float]) -> np.ndarray:
    """Log of the restart-mixture e-process M_t over ALL past observations (anytime-valid).

    M_t = sum_{k=1..t} w_k * mean_j prod_{i=k}^{t} exp(lam_j z_i - log cosh(lam_j C)).
    Every component is a supermartingale in t and the weights w_k are constants with
    sum_k w_k <= 1, so M_t itself is a supermartingale with M_0 <= 1 (no sliding window max,
    no look-ahead scaling).
    """
    n_obs = int(z.size)
    if n_obs == 0 or not lambdas:
        return np.zeros(0, dtype=np.float64)
    lams = np.asarray([float(lam) for lam in lambdas], dtype=np.float64)
    factors = z[:, None] * lams[None, :] - np.asarray([_log_cosh_bound(l) for l in lams])[None, :]
    cum = np.cumsum(factors, axis=0)  # (n, n_lam)
    prior = _restart_prior_weights(n_obs)
    log_w = np.log(prior)
    prior_cum = np.cumsum(prior)
    out = np.empty(n_obs, dtype=np.float64)
    block = 256
    for start in range(0, n_obs, block):
        stop = min(n_obs, start + block)
        for t in range(start, stop):
            offsets = np.vstack([np.zeros((1, lams.size)), cum[:t]])  # cum before component start
            comp = (cum[t][None, :] - offsets)[: t + 1]  # components k = 1..t+1
            row_max = np.max(comp, axis=1)
            # convex mixture over the lambda grid for each restart component
            log_mix = row_max + np.log(np.mean(np.exp(comp - row_max[:, None]), axis=1))
            vals = log_w[: t + 1] + log_mix
            # components that have not started yet contribute their initial value 1
            tail = max(0.0, 1.0 - float(prior_cum[t]))
            terms = vals if tail <= 0.0 else np.append(vals, math.log(tail))
            hi = float(np.max(terms))
            out[t] = hi + math.log(float(np.sum(np.exp(terms - hi))))
    return out


def _trigger_verdict(
    name: str, n_obs: int, log_traj: np.ndarray, threshold: float,
) -> EProcessStreamResult:
    if log_traj.size == 0:
        return EProcessStreamResult(name, n_obs, 1.0, 1.0, threshold, False, None)
    peak_idx = int(np.argmax(log_traj))
    peak_log = float(log_traj[peak_idx])
    log_thresh = math.log(max(float(threshold), 1e-12))
    triggered = peak_log >= log_thresh
    return EProcessStreamResult(
        name=name, n_obs=n_obs,
        e_value=float(math.exp(min(float(log_traj[-1]), 700.0))),
        max_e_value=float(math.exp(min(peak_log, 700.0))),
        threshold=float(threshold), triggered=triggered,
        trigger_index=(peak_idx + 1) if triggered else None,
    )


def _eval_single_e_stream(
    name: str,
    raw_obs: Sequence[float],
    spec: EProcessStreamSpec,
    *,
    d: int,
    alpha: float,
    start_k: int,
    scan_changepoints: bool,
    threshold: Optional[float] = None,
) -> Tuple[EProcessStreamResult, int]:
    """Evaluate one degradation stream with the predictable anytime-valid mixture e-process."""
    if not (spec.high > spec.low and spec.lam > 0.0):
        raise ValueError(f"Invalid EProcessStreamSpec for {name!r}: {spec}")
    thresh = float(threshold) if threshold is not None else e_process_threshold(3, d, alpha)
    arr = np.asarray(list(raw_obs), dtype=np.float64)
    if arr.size == 0:
        return EProcessStreamResult(name, 0, 1.0, 1.0, thresh, False, None), start_k
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite observation in e-process stream {name!r}")
    clipped = np.clip(arr, spec.low, spec.high)
    z, n_obs = _predictable_standardized_stream(clipped, spec)
    lambdas = [float(spec.lam) * m for m in EPROCESS_LAMBDA_MULTS]
    log_traj = _mixture_e_log_trajectory(z, lambdas)
    res = _trigger_verdict(name, n_obs, log_traj, thresh)
    k_best = int(res.trigger_index or start_k)
    return res, k_best


def _evaluate_streams_batch(
    stream_observations: Mapping[str, Sequence[float]],
    eff_specs: Mapping[str, EProcessStreamSpec],
    *,
    d_int: int,
    alpha_f: float,
    k_eff: int,
    scan_eff: bool,
    threshold: float,
) -> Tuple[Dict[str, EProcessStreamResult], int]:
    results: Dict[str, EProcessStreamResult] = {}
    best_k, best_ratio = k_eff, -1.0
    for name, raw_obs in stream_observations.items():
        spec = eff_specs.get(name) or EProcessStreamSpec(name, -0.05, 0.05, 1.0)
        res, k_win = _eval_single_e_stream(
            name, raw_obs, spec, d=d_int, alpha=alpha_f, start_k=k_eff,
            scan_changepoints=scan_eff, threshold=threshold,
        )
        results[name] = res
        ratio = res.max_e_value / max(res.threshold, 1e-12)
        if ratio > best_ratio:
            best_ratio, best_k = ratio, k_win
    return results, best_k


def evaluate_e_process(
    stream_observations: Mapping[str, Sequence[float]],
    *,
    d: int = 1,
    k: Optional[int] = None,
    alpha: float = DEFAULT_DEMOTE_ALPHA,
    specs: Optional[Mapping[str, EProcessStreamSpec]] = None,
    scan_changepoints: Optional[bool] = None,
) -> EProcessReport:
    """Evaluate a time-uniform one-sided e-process mixture across degradation streams."""
    d_int, alpha_f = max(1, int(d)), float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k_eff = 1 if k is None else max(1, int(k))
    scan_eff = (k is None or k_eff == 1) if scan_changepoints is None else bool(scan_changepoints)
    eff_specs = {**DEFAULT_EPROCESS_STREAMS, **(dict(specs) if specs else {})}
    threshold = e_process_threshold(len(stream_observations), d_int, alpha_f)
    results, best_k = _evaluate_streams_batch(
        stream_observations, eff_specs, d_int=d_int, alpha_f=alpha_f, k_eff=k_eff,
        scan_eff=scan_eff, threshold=threshold,
    )
    rep_k = best_k if scan_eff else k_eff
    triggered_names = [name for name, res in results.items() if res.triggered]
    rep_k = max(1, int(rep_k))
    return EProcessReport(
        demote=bool(triggered_names), threshold=threshold, d=d_int, k=rep_k,
        alpha=alpha_f, streams=results, triggered_streams=triggered_names,
    )


def compute_incumbent_e_process(
    incumbent_returns: Sequence[float],
    passive_null_returns: Sequence[float],
    cash_returns: Optional[Sequence[float]] = None,
    excess_adverse_costs: Optional[Sequence[float]] = None,
    *,
    d: int = 1,
    k: Optional[int] = None,
    alpha: float = DEFAULT_DEMOTE_ALPHA,
    specs: Optional[Mapping[str, EProcessStreamSpec]] = None,
    scan_changepoints: Optional[bool] = None,
) -> EProcessReport:
    """Build degradation streams (signed positive on underperformance/excess cost) and evaluate e-process."""
    r_inc = _validate_finite_array(incumbent_returns, "incumbent_returns", min_len=1)
    r_null = _validate_finite_array(passive_null_returns, "passive_null_returns", min_len=1)
    r_cash = _validate_finite_array(cash_returns, "cash_returns", min_len=1) if cash_returns is not None else np.zeros_like(r_inc)
    if len(r_inc) != len(r_null) or len(r_inc) != len(r_cash):
        raise ValueError("incumbent_returns, passive_null_returns, and cash_returns must have equal lengths")
    deg_cash, deg_null = -_daily_log_growth_uplift(r_inc, r_cash), -_daily_log_growth_uplift(r_inc, r_null)
    cost_arr = (
        _validate_finite_array(excess_adverse_costs, "excess_adverse_costs", min_len=0)
        if excess_adverse_costs is not None and len(excess_adverse_costs) > 0
        else np.zeros(0, dtype=np.float64)
    )
    return evaluate_e_process(
        {"vs_cash": deg_cash.tolist(), "vs_passive_null": deg_null.tolist(), "excess_adverse_cost": cost_arr.tolist()},
        d=d, k=k, alpha=alpha, specs=specs, scan_changepoints=scan_changepoints,
    )


def _as_of_cutoff(as_of_date: Optional[str]) -> Optional[str]:
    if not as_of_date:
        return None
    return normalize_date_str(as_of_date)[:10]


def _safe_json_mapping(raw: Any) -> Mapping[str, Any]:
    try:
        parsed = json.loads(str(raw or "{}"))
    except Exception:
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def _within_as_of(row_dt: str, cutoff: Optional[str]) -> bool:
    return cutoff is None or not row_dt or row_dt <= cutoff


def _eval_row_l2_hash(row: sqlite3.Row, cutoff: Optional[str]) -> Optional[str]:
    m = _safe_json_mapping(row["metrics_json"])
    sha = str(m.get("source_sha256") or "").strip().lower()
    row_dt = str(m.get("end_date") or m.get("l2_end_date") or row["evaluated_at"] or "")[:10]
    return sha if (sha and _within_as_of(row_dt, cutoff)) else None


def _collect_shadow_l2_hashes(shadow_db: Optional[Path], cutoff: Optional[str]) -> set[str]:
    """Collect distinct non-empty source_sha256 from L2 strategy_evaluations (including rejections)."""
    if shadow_db is None or not Path(shadow_db).exists():
        return set()
    try:
        with closing(sqlite3.connect(f"file:{Path(shadow_db)}?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT metrics_json, evaluated_at FROM strategy_evaluations "
                "WHERE stage IN ('sandbox_l2', 'L2_BACKTEST')"
            ).fetchall()
    except sqlite3.Error:
        return set()
    return {h for r in rows if (h := _eval_row_l2_hash(r, cutoff))}


def _has_l2_provenance(feature_mode: str, verdict: Mapping[str, Any], sha: str, shadow_hashes: set[str]) -> bool:
    if str(feature_mode or "").strip().lower() == "live_shadow":
        return False
    stage = str(verdict.get("stage") or "").strip().upper()
    explicit_l2 = stage in ("SANDBOX_L2", "L2_BACKTEST") or any(
        verdict.get(k) for k in ("l2_provenance", "oos_days", "splits_count", "evaluator_epoch")
    )
    if stage in ("JUDGE_L3", "L3_JUDGE") and not verdict.get("l2_provenance"):
        return sha in shadow_hashes
    return sha in shadow_hashes or explicit_l2


def _trial_row_l2_hash(row: sqlite3.Row, cutoff: Optional[str], shadow_hashes: set[str]) -> Optional[str]:
    sha = str(row["source_sha256"] or "").strip().lower()
    if not sha:
        return None
    v = _safe_json_mapping(row["verdict_json"])
    if not _has_l2_provenance(str(row["feature_mode"] or ""), v, sha, shadow_hashes):
        return None
    row_dt = str(v.get("l2_end_date") or v.get("end_date") or row["created_at"] or "")[:10]
    return sha if _within_as_of(row_dt, cutoff) else None


def _collect_trial_l2_hashes(ledger_db: Optional[Path], cutoff: Optional[str], shadow_hashes: set[str]) -> set[str]:
    if ledger_db is None or not Path(ledger_db).exists():
        return set()
    try:
        with closing(sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT source_sha256, feature_mode, verdict_json, created_at FROM trials"
            ).fetchall()
    except sqlite3.Error:
        return set()
    return {h for r in rows if (h := _trial_row_l2_hash(r, cutoff, shadow_hashes))}


def count_distinct_evaluated_l2_hashes(
    *,
    ledger_db: Optional[Path] = None,
    shadow_db: Optional[Path] = None,
    as_of_date: Optional[str] = None,
    current_source_sha256: Optional[str] = None,
) -> int:
    """Count distinct evaluated L2 source_sha256 across shadow L2 evaluations (incl. rejections)
    and TrialLedger entries with L2 provenance, deduplicated via union with as-of isolation.
    """
    cutoff = _as_of_cutoff(as_of_date)
    shadow_hashes = _collect_shadow_l2_hashes(shadow_db, cutoff)
    trial_hashes = _collect_trial_l2_hashes(ledger_db, cutoff, shadow_hashes)
    all_hashes = shadow_hashes | trial_hashes
    cur = str(current_source_sha256 or "").strip().lower()
    if cur:
        all_hashes.add(cur)
    return max(1, len(all_hashes))


def _l3_non_burn_verdict(
    *,
    status: str,
    candidate_id: str,
    strategy_family: str,
    feature_mode: str,
    track: str,
    source_sha256: str,
    lockbox_start: str,
    lockbox_end: str,
    round_trips: Optional[int],
    reject_reasons: Sequence[str],
    leakage_violations: Sequence[str],
    constraint_violations: Sequence[str],
) -> JudgeVerdict:
    return JudgeVerdict(
        candidate_id=candidate_id, strategy_family=strategy_family, feature_mode=feature_mode,
        j_pi=0.0, dsr=0.0, sample_sr=0.0, pbo=None, n_trials=1, promoted=False,
        pairwise_lcb={}, pairwise_mean={},
        leakage_violations=list(leakage_violations),
        constraint_violations=list(constraint_violations),
        reject_reasons=list(reject_reasons),
        require_pbo=False, gate_mode=L3_GATE_MODE_EPROCESS, status=status, burnable=False,
        e_process=None, track=str(track or "A").strip().upper(),
        source_sha256=str(source_sha256 or "").strip(),
        lockbox_start=str(lockbox_start or ""), lockbox_end=str(lockbox_end or ""),
        round_trips=round_trips,
    )


def _validate_l3_returns(
    strategy_returns: Sequence[float], benchmark_returns: Sequence[float],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    try:
        r_strat = _validate_finite_array(strategy_returns, "strategy_returns", min_len=1)
        r_bench = _validate_finite_array(benchmark_returns, "benchmark_returns", min_len=1)
    except ValueError as exc:
        return None, None, f"MISSING_EVIDENCE:{exc}"
    if len(r_strat) != len(r_bench):
        return None, None, f"MISSING_EVIDENCE:length_mismatch:{len(r_strat)}!={len(r_bench)}"
    return r_strat, r_bench, None


def _l3_eprocess_reject_reasons(
    report: EProcessReport, sr: EProcessStreamResult, leak_list: Sequence[str], const_list: Sequence[str],
) -> List[str]:
    reasons: List[str] = []
    if report.demote:
        reasons.append(f"E_PROCESS_DETERIORATION:vs_benchmark:max_e={sr.max_e_value:.4f}>=threshold={report.threshold:.4f}")
    if leak_list:
        reasons.append(f"Leakage violations: {list(leak_list)}")
    if const_list:
        reasons.append(f"Constraint violations: {list(const_list)}")
    return reasons


def _build_l3_eprocess_verdict(
    r_strat: np.ndarray,
    r_bench: np.ndarray,
    *,
    meta: Mapping[str, Any],
    alpha: float,
    d: int,
    spec: Optional[EProcessStreamSpec],
    leak_list: Sequence[str],
    const_list: Sequence[str],
) -> JudgeVerdict:
    deg_bench = -_daily_log_growth_uplift(r_strat, r_bench)
    eff_spec = spec or EProcessStreamSpec("vs_benchmark", low=-0.05, high=0.05, lam=1.0)
    report = evaluate_e_process(
        {"vs_benchmark": deg_bench.tolist()}, d=d, alpha=alpha, specs={"vs_benchmark": eff_spec},
    )
    sr = report.streams["vs_benchmark"]
    reject_reasons = _l3_eprocess_reject_reasons(report, sr, leak_list, const_list)
    promoted = len(reject_reasons) == 0
    mean_uplift = float(np.mean(-deg_bench))
    return JudgeVerdict(
        candidate_id=str(meta["candidate_id"]), strategy_family=str(meta["strategy_family"]),
        feature_mode=str(meta["feature_mode"]), j_pi=mean_uplift, dsr=0.0, sample_sr=0.0,
        pbo=None, n_trials=1, promoted=promoted, pairwise_lcb={}, pairwise_mean={"vs_benchmark": mean_uplift},
        leakage_violations=list(leak_list), constraint_violations=list(const_list),
        reject_reasons=reject_reasons, require_pbo=False, gate_mode=L3_GATE_MODE_EPROCESS,
        status=(L3_STATUS_PASSED if promoted else L3_STATUS_REJECTED), burnable=True,
        e_process={
            "demote": bool(report.demote), "alpha": float(report.alpha),
            "threshold": float(report.threshold), "d": int(report.d),
            "streams": ["vs_benchmark"], "e_value": float(sr.e_value),
            "max_e_value": float(sr.max_e_value), "triggered": bool(sr.triggered),
            "trigger_index": sr.trigger_index,
        },
        track=str(meta["track"]), source_sha256=str(meta["source_sha256"]),
        lockbox_start=str(meta["lockbox_start"]), lockbox_end=str(meta["lockbox_end"]),
        round_trips=meta["round_trips"],
    )


def _l3_no_trades_reason(round_trips: Optional[int], r_strat: np.ndarray) -> Optional[str]:
    if round_trips is not None and int(round_trips) == 0:
        return "ZERO_ROUND_TRIPS"
    if len(r_strat) < 2 or float(np.std(r_strat, ddof=1)) <= 1e-12:
        return "ZERO_RETURN_VARIABILITY"
    return None


def _track_b_infeas_reasons(
    meta: Mapping[str, Any], track_b_infeasible: bool, raw_reasons: Sequence[str],
) -> List[str]:
    if meta["track"] != "B" or not track_b_infeasible or meta["round_trips"]:
        return []
    return [str(r) for r in raw_reasons if str(r).strip()]


def _check_l3_non_burn(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    meta: Mapping[str, Any],
    *,
    track_b_infeasible: bool,
    track_b_reject_reasons: Sequence[str],
    leak_list: Sequence[str],
    const_list: Sequence[str],
) -> Tuple[Optional[JudgeVerdict], Optional[np.ndarray], Optional[np.ndarray]]:
    pos_b = _track_b_infeas_reasons(meta, track_b_infeasible, track_b_reject_reasons)
    if pos_b:
        return _l3_non_burn_verdict(
            status=L3_STATUS_INFEASIBLE_AT_TRACK_B, **meta,
            reject_reasons=[L3_STATUS_INFEASIBLE_AT_TRACK_B, *pos_b],
            leakage_violations=leak_list, constraint_violations=const_list,
        ), None, None
    r_strat, r_bench, err = _validate_l3_returns(strategy_returns, benchmark_returns)
    if err is not None:
        return _l3_non_burn_verdict(
            status=L3_STATUS_MISSING_EVIDENCE, **meta, reject_reasons=[err],
            leakage_violations=leak_list, constraint_violations=const_list,
        ), None, None
    if meta["round_trips"] is None:
        return _l3_non_burn_verdict(
            status=L3_STATUS_MISSING_EVIDENCE, **meta, reject_reasons=["MISSING_EVIDENCE:round_trips_required"],
            leakage_violations=leak_list, constraint_violations=const_list,
        ), None, None
    detail = _l3_no_trades_reason(meta["round_trips"], r_strat)
    if detail is not None:
        return _l3_non_burn_verdict(
            status=L3_STATUS_NO_TRADES, **meta, reject_reasons=[L3_STATUS_NO_TRADES, detail],
            leakage_violations=leak_list, constraint_violations=const_list,
        ), None, None
    return None, r_strat, r_bench


def evaluate_l3_deterioration(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    candidate_id: str = "anonymous",
    strategy_family: str = "default",
    feature_mode: str = "combined",
    track: str = "A",
    source_sha256: str = "",
    lockbox_start: str = "",
    lockbox_end: str = "",
    alpha: float = DEFAULT_L3_EPROCESS_ALPHA,
    d: int = 1,
    round_trips: Optional[int] = None,
    track_b_infeasible: bool = False,
    track_b_reject_reasons: Sequence[str] = (),
    leakage_violations: Sequence[str] = (),
    constraint_violations: Sequence[str] = (),
    spec: Optional[EProcessStreamSpec] = None,
) -> JudgeVerdict:
    """Single-benchmark L3 deterioration e-process gate (alpha=0.01, no DSR, no 4x2 LCB)."""
    meta: Dict[str, Any] = {
        "candidate_id": candidate_id, "strategy_family": strategy_family, "feature_mode": feature_mode,
        "track": str(track or "A").strip().upper(), "source_sha256": str(source_sha256 or "").strip(),
        "lockbox_start": str(lockbox_start or ""), "lockbox_end": str(lockbox_end or ""),
        "round_trips": round_trips,
    }
    leak_list, const_list = list(leakage_violations), list(constraint_violations)
    non_burn, r_strat, r_bench = _check_l3_non_burn(
        strategy_returns, benchmark_returns, meta,
        track_b_infeasible=track_b_infeasible, track_b_reject_reasons=track_b_reject_reasons,
        leak_list=leak_list, const_list=const_list,
    )
    if non_burn is not None or r_strat is None or r_bench is None:
        return non_burn  # type: ignore[return-value]
    return _build_l3_eprocess_verdict(
        r_strat, r_bench, meta=meta, alpha=alpha, d=d, spec=spec,
        leak_list=leak_list, const_list=const_list,
    )


@dataclass
class AblationReport:
    """Paired ablation results across event_only, numeric_only, combined, passive_null, and cash."""

    verdicts: Dict[str, JudgeVerdict]
    combined_vs_numeric_j: float
    combined_vs_event_j: float


def _paired_min_lcb(
    arm_a: Mapping[str, np.ndarray],
    arm_b: Mapping[str, np.ndarray],
    scen_names: Sequence[str],
    seed: int,
) -> float:
    mat = np.column_stack([_daily_log_growth_uplift(arm_a[s], arm_b[s]) for s in scen_names])
    lcb, _, _ = _simultaneous_block_bootstrap_lcb(mat, seed=seed)
    return float(np.min(lcb))


def run_paired_ablation(
    source_code: str,
    panel: AnonymizedPanel,
    universe_df: Any,
    *,
    strategy_family: str = "ablation_family",
    harness: Optional[BacktestHarness] = None,
    scenarios: Sequence[Tuple[str, float, float]] = DEFAULT_STRESS_SCENARIOS,
    top_n_null: int = 20,
    n_trials: int = 1,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    seed: int = 42,
) -> AblationReport:
    """Run paired ablation across event_only, numeric_only, combined, passive_null, and cash."""
    bt = harness or BacktestHarness()
    runner = AnonymizedPanelRunner(seed=seed)

    null_weights = build_passive_null_weight_matrix(
        universe_df, panel.trade_dates, panel.codes, top_n=top_n_null,
        buy_eligible=panel.buy_eligible, median_amount_20d=panel.median_amount_20d,
    )
    null_res: Dict[str, BacktestResult] = bt.run_stress_grid(panel, null_weights, scenarios=scenarios, is_passive_null=True)
    null_rets = {k: v.daily_returns for k, v in null_res.items()}
    cash_rets = {k: np.zeros_like(v.daily_returns) for k, v in null_res.items()}

    arm_rets: Dict[str, Dict[str, np.ndarray]] = {"passive_null": null_rets, "cash": cash_rets}
    arm_violations: Dict[str, List[str]] = {"passive_null": [], "cash": []}

    for mode in ("event_only", "numeric_only", "combined"):
        w, _ = runner.run_policy(source_code, panel, feature_mode=mode, seed=seed)
        res_grid = bt.run_stress_grid(panel, w, scenarios=scenarios)
        arm_rets[mode] = {k: v.daily_returns for k, v in res_grid.items()}
        arm_violations[mode] = [msg for v in res_grid.values() for msg in v.constraint_violations]

    verdicts: Dict[str, JudgeVerdict] = {}
    for arm_name in ("event_only", "numeric_only", "combined", "passive_null", "cash"):
        src_for_id = source_code if arm_name not in ("passive_null", "cash") else arm_name
        verdicts[arm_name] = evaluate_candidate(
            arm_rets[arm_name], null_rets, cash_returns=cash_rets,
            candidate_id=compute_candidate_id(strategy_family, arm_name, src_for_id),
            strategy_family=strategy_family, feature_mode=arm_name, n_trials=n_trials,
            dsr_threshold=dsr_threshold, seed=seed, constraint_violations=arm_violations[arm_name],
        )

    scen_names = sorted(null_rets.keys())
    return AblationReport(
        verdicts=verdicts,
        combined_vs_numeric_j=_paired_min_lcb(arm_rets["combined"], arm_rets["numeric_only"], scen_names, seed),
        combined_vs_event_j=_paired_min_lcb(arm_rets["combined"], arm_rets["event_only"], scen_names, seed),
    )
