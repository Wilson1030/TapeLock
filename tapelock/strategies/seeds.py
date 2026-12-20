"""Pure anonymous-tensor seed strategy library for TapeLock Main Board A-shares."""

from __future__ import annotations

from typing import Dict, List

from tapelock.sandbox import compile_sanitized_policy
from tapelock.strategies.protocol import StrategySpec

_MOMENTUM_20D_SRC = """
def score(panel):
    ret20 = nan_to_num(panel["ret_20d"])
    vol20 = maximum(nan_to_num(panel["vol_20d"]), 0.01)
    ma_r = nan_to_num(panel["ma_ratio_20d"])
    panic = nan_to_num(panel["mb_lagged_panic"])
    risk_adj = ret20 / vol20
    raw = 0.7 * cs_rank(risk_adj) + 0.3 * cs_rank(ma_r)
    regime_scale = clip(1.0 - 0.5 * panic, 0.25, 1.0)
    gated = where((ret20 > 0.0) * (ma_r > -0.02), raw * regime_scale, 0.0)
    return clip(gated, 0.0, 2.0)
""".strip()

_MEAN_REVERSION_5D_SRC = """
def score(panel):
    ret5 = nan_to_num(panel["ret_5d"])
    ret1 = nan_to_num(panel["ret_1d"])
    amt_r = nan_to_num(panel["amount_ratio_20d"])
    turn = nan_to_num(panel["turn"])
    liq_stress = nan_to_num(panel["mb_lagged_liq_stress"])
    oversold = 0.65 * cs_rank(-ret5) + 0.35 * cs_rank(-ret1)
    liq_ok = (amt_r > -0.5) * (turn > 0.0)
    damp = clip(1.0 - 0.4 * liq_stress, 0.3, 1.0)
    gated = where(liq_ok * (ret5 < 0.0), oversold * damp, 0.0)
    return clip(gated, 0.0, 2.0)
""".strip()

_VOLUME_PRICE_TREND_SRC = """
def score(panel):
    ret5 = nan_to_num(panel["ret_5d"])
    ret20 = nan_to_num(panel["ret_20d"])
    ma_r = nan_to_num(panel["ma_ratio_20d"])
    amt_r = nan_to_num(panel["amount_ratio_20d"])
    turn = nan_to_num(panel["turn"])
    price_mom = 0.5 * cs_rank(ret5) + 0.5 * cs_rank(ret20)
    vol_conf = 0.6 * cs_rank(amt_r) + 0.4 * cs_rank(turn)
    comb = 0.6 * price_mom + 0.4 * vol_conf + 0.2 * clip(cs_zscore(ma_r), -1.0, 1.0)
    gated = where((amt_r > 0.0) * (ret5 > 0.0), comb, 0.0)
    return clip(gated, 0.0, 2.0)
""".strip()

_FUNDAMENTAL_EVENT_COMPOSITE_SRC = """
def score(panel):
    ret20 = nan_to_num(panel["ret_20d"])
    vol20 = maximum(nan_to_num(panel["vol_20d"]), 0.01)
    ma_r = nan_to_num(panel["ma_ratio_20d"])
    base = 0.6 * cs_rank(ret20 / vol20) + 0.4 * cs_rank(ma_r)
    z = zeros_like(ret20)
    ev_earn = nan_to_num(panel["ev_earnings_revision"]) if "ev_earnings_revision" in panel else z
    ev_buy = nan_to_num(panel["ev_buyback"]) if "ev_buyback" in panel else z
    ev_ctr = nan_to_num(panel["ev_major_contract"]) if "ev_major_contract" in panel else z
    ev_risk = nan_to_num(panel["ev_risk_warning"]) if "ev_risk_warning" in panel else z
    ev_net = 0.4 * ev_earn + 0.35 * ev_buy + 0.25 * ev_ctr - 0.5 * abs(ev_risk)
    sig = 0.7 * base + 0.3 * cs_rank(ev_net)
    return clip(where(abs(ev_risk) > 0.5, 0.0, sig), 0.0, 2.0)
""".strip()

_SNIPER_LOW_VOL_QUALITY_B_SRC = """
def score(panel):
    amp = nan_to_num(panel["amp_20d"])
    dvol = nan_to_num(panel["downside_vol_20d"])
    cpos = nan_to_num(panel["close_pos_20d"])
    roe = nan_to_num(panel["pit_roe"])
    ret20 = nan_to_num(panel["ret_20d"])
    vol20 = maximum(nan_to_num(panel["vol_20d"]), 0.01)
    calm = 0.35 * cs_rank(-amp) + 0.30 * cs_rank(-dvol)
    quality = 0.20 * cs_rank(roe) + 0.15 * cs_rank(cpos)
    trend = 0.10 * cs_rank(ret20 / vol20)
    raw = calm + quality + trend
    gated = where((dvol < 0.045) * (amp < 0.12) * (cpos > 0.20), raw, 0.0)
    return clip(gated, 0.0, 2.0)
""".strip()


def _build_seed_spec(
    strategy_id: str,
    name: str,
    description: str,
    source_code: str,
    params: Dict[str, object],
    *,
    tracks: tuple[str, ...] = ("A", "B"),
) -> StrategySpec:
    signal_fn, _ = compile_sanitized_policy(source_code)
    return StrategySpec(
        strategy_id=strategy_id,
        name=name,
        description=description,
        source_code=source_code,
        signal_fn=signal_fn,
        params=params,
        tracks=tracks,
    )


SEED_STRATEGIES: Dict[str, StrategySpec] = {
    "momentum_20d": _build_seed_spec(
        strategy_id="momentum_20d",
        name="20-Day Volatility-Adjusted Momentum",
        description="Cross-sectional 20-day return momentum normalized by 20-day volatility with MA confirmation and panic scaling.",
        source_code=_MOMENTUM_20D_SRC,
        params={"lookback_days": 20, "vol_floor": 0.01, "ma_weight": 0.3},
    ),
    "mean_reversion_5d": _build_seed_spec(
        strategy_id="mean_reversion_5d",
        name="5-Day Liquidity-Filtered Mean Reversion",
        description="Short-term 5-day and 1-day oversold reversal gated by positive turnover and liquidity stress dampening.",
        source_code=_MEAN_REVERSION_5D_SRC,
        params={"lookback_days": 5, "min_amount_ratio": -0.5, "damp_weight": 0.4},
    ),
    "volume_price_trend": _build_seed_spec(
        strategy_id="volume_price_trend",
        name="Volume-Price Trend Confirmation",
        description="Multi-horizon price momentum confirmed by abnormal 20-day amount ratio and turnover expansion.",
        source_code=_VOLUME_PRICE_TREND_SRC,
        params={"short_window": 5, "long_window": 20, "volume_weight": 0.4},
    ),
    "fundamental_event_composite": _build_seed_spec(
        strategy_id="fundamental_event_composite",
        name="PIT Event & Momentum Composite",
        description="Combines PIT L1 corporate event signals with volatility-adjusted momentum, degrading gracefully when events are absent.",
        source_code=_FUNDAMENTAL_EVENT_COMPOSITE_SRC,
        params={"base_weight": 0.7, "event_weight": 0.3, "risk_warning_veto": 0.5},
    ),
    "sniper_low_vol_quality_b": _build_seed_spec(
        strategy_id="sniper_low_vol_quality_b",
        name="Track B Low-Volatility Quality Sniper",
        description="Low-frequency Track B sniper: prefers calm amplitude, low downside volatility, high PIT ROE, and constructive close position while respecting the 5 RMB minimum fee via selective entries.",
        source_code=_SNIPER_LOW_VOL_QUALITY_B_SRC,
        params={"max_downside_vol": 0.045, "max_amp_20d": 0.12, "min_close_pos": 0.20},
        tracks=("B",),
    ),
}


def list_seed_strategies() -> List[StrategySpec]:
    """Return all built-in seed strategy specifications in deterministic order."""
    return [SEED_STRATEGIES[k] for k in SEED_STRATEGIES]


def get_strategy(strategy_id: str) -> StrategySpec:
    """Look up a built-in seed strategy by strategy_id."""
    if strategy_id not in SEED_STRATEGIES:
        raise KeyError(f"Unknown seed strategy_id: {strategy_id!r}")
    return SEED_STRATEGIES[strategy_id]
