"""Wave-3 verification regression tests for the 6 blocking Neon P1 findings + 2 P2 cleanups.

Every test reproduces the exact reported failure mode through the real runner / pipeline
(no mocked-out signal paths):

1. A-P1-1  Track B causal LCB alignment (exec_weights[t-1] * rets[t]) and live plan LCB
           computed from the strategy's actual historical weights.
2. A-P1-4  live plan for dt must expose the dt-1 bars (placeholder dt session through the
           REAL AnonymizedPanelRunner) instead of shifting them off the panel.
3. B-P1-2  repeated reserve_weekly_trial calls must not append duplicate EXPIRED markers.
4. B-P1-6  dim_calendar projection recomputes prev/next trading dates and the daily CNINFO
           sync receives the projected tail so same-day post-close events resolve.
5. B-P0-2  strictly predictable anytime-valid mixture e-process: FP <= 1.5% at alpha=0.01
           under Gaussian / t_3 / vol-regime-shift nulls, reliable demotion on 20-30 bps/day.
6. K2      symbol selection uses only rows <= start_date (no future liquidity displacement).
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from tapelock.judge import (
    TrialLedger,
    _mixture_e_log_trajectory,
    _predictable_standardized_stream,
    compute_incumbent_e_process,
    DEFAULT_EPROCESS_STREAMS,
    e_process_threshold,
)
from tapelock.lake import (
    LakeManager,
    _extend_calendar_forward,
    _next_trading_day_for_date,
    _resolve_subday_effective_date,
)
from tapelock.research import (
    _build_plan_for_strategy,
    _filter_pit_eligible_symbols,
    _track_b_plan_lcb_gross_h,
    _target_weights_to_orders,
    load_pit_panel,
)
from tapelock.sandbox import AnonymizedPanel, AnonymizedPanelRunner, BacktestHarness
from tapelock.strategies.protocol import StrategySpec
from tapelock.models import Lot, PortfolioState, PositionState


def _trading_dates(start: str, n_days: int) -> list[str]:
    d = date.fromisoformat(start)
    out: list[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _spec(sid: str, code: str) -> StrategySpec:
    from tapelock.sandbox import compile_sanitized_policy

    return StrategySpec(
        strategy_id=sid, name=sid, description=sid, source_code=code,
        signal_fn=compile_sanitized_policy(code), params={"lookback": 5}, tracks=("A", "B"),
    )


# ---------------------------------------------------------------------------
# 1. A-P1-1: Track B causal LCB alignment + historical-weight plan LCB
# ---------------------------------------------------------------------------


_CYCLE_RETURNS = (0.05, 0.06, -0.10, -0.08)


def _spike_dump_panel(n_days: int = 64) -> AnonymizedPanel:
    """4-day cycle: +5% signal day, +6% entry day, then -10% / -8% post-entry losses.

    A strategy that buys after the +5% up-day therefore establishes its position on the +6%
    day's close and then holds through the two losing sessions.
    """
    dates = _trading_dates("2026-01-05", n_days)
    closes, precs = [], []
    px = 10.0
    for t in range(n_days):
        prev = px
        px = round(px * (1.0 + _CYCLE_RETURNS[t % len(_CYCLE_RETURNS)]), 4)
        closes.append(px)
        precs.append(prev)
    close = np.asarray(closes)[:, None]
    pre = np.asarray(precs)[:, None]
    # Feature ret_1d must mirror the panel's ts_delay(1) lag semantics.
    ret_raw = close / pre - 1.0
    ret_1d = np.vstack([np.zeros((1, 1)), ret_raw[:-1]])
    tensor = np.zeros((n_days, 1, 8))
    tensor[:, :, 0] = ret_1d
    return AnonymizedPanel(
        trade_dates=tuple(dates), codes=("sh.600030",),
        feature_names=("ret_1d", "ret_5d", "ret_20d", "vol_20d", "ma_ratio_20d", "amount_ratio_20d", "turn_lagged", "mb_dd_120d"),
        tensor=tensor, buy_eligible=np.ones((n_days, 1), dtype=bool),
        close_prices=close, open_prices=close, high_prices=close, low_prices=close,
        preclose_prices=pre, ex_rights_ref_prices=pre,
        amounts=np.full((n_days, 1), 5.0e8), median_amount_20d=np.full((n_days, 1), 5.0e8),
        is_suspended=np.zeros((n_days, 1), dtype=bool), is_st=np.zeros((n_days, 1), dtype=bool),
        trading_day_index=np.full((n_days, 1), 100.0),
    )


def test_track_b_causal_lcb_aligns_holding_return_to_previous_weight() -> None:
    n_days = 64
    panel = _spike_dump_panel(n_days)
    rets = panel.close_prices[:, 0] / panel.preclose_prices[:, 0] - 1.0
    established = np.zeros((n_days, 1))
    for t in range(n_days):
        if t % 4 == 1:  # position established at the close of the +6% entry day
            established[t, 0] = 1.0
    series = BacktestHarness.causal_lcb_gross_h_series(panel, established)
    # Day-t holding return must be exec_weights[t-1] * rets[t] -> the -10% / -8% sessions.
    held_returns = np.zeros(n_days)
    held_returns[1:] = (established[:-1] * rets[1:, None]).sum(axis=1)
    assert float(np.mean(held_returns[20:])) < 0.0
    assert float(series.max()) == 0.0  # losing book -> fail-closed LCB, never positive
    # The pre-entry +6% return on the establishment day must NOT leak into the LCB.
    misaligned = (established * rets[:, None]).sum(axis=1)
    assert float(np.mean(misaligned[20:])) > 0.0

    # Positive control: holding through the +6% entry day does produce a positive LCB.
    held_entry = np.zeros((n_days, 1))
    for t in range(n_days):
        if t % 4 == 0:  # established at the +5% signal day's close, earns the +6% day
            held_entry[t, 0] = 1.0
    assert float(BacktestHarness.causal_lcb_gross_h_series(panel, held_entry).max()) > 0.0


def test_track_b_does_not_buy_after_up_day_when_post_entry_returns_lose() -> None:
    panel = _spike_dump_panel(64)
    code = "def score(panel):\n    return where(panel['ret_1d'] > 0.05, 1.0, 0.0)\n"
    weights, audit = AnonymizedPanelRunner(seed=7).run_policy(code, panel, feature_mode="numeric_only")
    assert audit.valid
    nonzero = np.flatnonzero(weights[:, 0] > 0)
    assert nonzero.size > 0  # the policy really does trade
    result = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, weights, track_mode="B", is_alpha_incumbent=True, is_passive_null=False,
        auto_lcb_gross_h=True,
    )
    assert not any(d.status == "FILLED" and d.side == "BUY" for d in result.decisions)
    assert np.allclose(result.nav_series, 3000.0)


def _rising_panel(n_days: int = 64) -> AnonymizedPanel:
    close = np.linspace(10.0, 14.0, n_days)[:, None]
    pre = np.vstack([np.full((1, 1), 10.0), close[:-1]])
    return AnonymizedPanel(
        trade_dates=tuple(_trading_dates("2026-01-05", n_days)), codes=("sh.600030",),
        feature_names=("ret_1d",), tensor=np.zeros((n_days, 1, 1)),
        buy_eligible=np.ones((n_days, 1), dtype=bool),
        close_prices=close, open_prices=close, high_prices=close, low_prices=close,
        preclose_prices=pre, ex_rights_ref_prices=pre,
        amounts=np.full((n_days, 1), 5.0e8), median_amount_20d=np.full((n_days, 1), 5.0e8),
        is_suspended=np.zeros((n_days, 1), dtype=bool), is_st=np.zeros((n_days, 1), dtype=bool),
        trading_day_index=np.full((n_days, 1), 100.0),
    )


def test_track_b_plan_lcb_uses_historical_weights_not_backfilled_targets() -> None:
    panel = _rising_panel(64)
    n_days = len(panel.trade_dates)
    # A policy that never held anything before today would show a positive book return if the
    # plan tiled today's target weights backwards over history (hindsight selection bias).
    only_today = np.zeros((n_days, 1))
    only_today[-2, 0] = 0.98
    assert _track_b_plan_lcb_gross_h(panel, only_today, panel.trade_dates[-1]) == 0.0

    # A policy that really held through the rising history does get a positive causal LCB.
    held_all_along = np.zeros((n_days, 1))
    held_all_along[:-1, 0] = 1.0
    lcb = _track_b_plan_lcb_gross_h(panel, held_all_along, panel.trade_dates[-1])
    assert lcb > 0.0


# ---------------------------------------------------------------------------
# 2. A-P1-4: live plan must expose dt-1 bars through the real runner
# ---------------------------------------------------------------------------


def _lake_with_dt_minus_1_spike(lake_dir: Path, n_days: int = 150) -> list[str]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    codes = ("sh.600000", "sh.600030")
    rows = []
    for j, code in enumerate(codes):
        px = 10.0 + j * 5.0
        for t, dt in enumerate(dates):
            pre = px
            ret = 0.0
            if code == "sh.600030" and t == n_days - 1:
                ret = 0.09  # +9% on the last ingested session (dt-1)
            px = round(pre * (1.0 + ret), 2)
            amt = 4.0e8
            rows.append({
                "trade_date": dt, "code": code, "open": pre, "high": max(pre, px),
                "low": min(pre, px), "close": px, "preclose": pre, "volume": amt / px,
                "amount": amt, "turn": 1.5, "tradestatus": 1, "is_st_clean": 0,
            })
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bfq_dir / "part-0.parquet", index=False)
    pd.DataFrame([{"code": c, "name": c, "ipo_date": "2010-01-01"} for c in codes]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    pd.DataFrame([{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]).to_parquet(
        lake_dir / "fact_financials_pit.parquet", index=False
    )
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        for tbl in ("dim_instrument", "dim_calendar", "fact_financials_pit"):
            p = (lake_dir / f"{tbl}.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{p}')")
        p = (lake_dir / "fact_daily_bfq" / "year=*" / "*.parquet").resolve().as_posix()
        con.execute(f"CREATE OR REPLACE VIEW fact_daily_bfq AS SELECT * FROM read_parquet('{p}', hive_partitioning=true)")
    finally:
        con.close()
    return dates


def test_live_plan_sees_dt_minus_1_move_through_real_runner(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _lake_with_dt_minus_1_spike(lake_dir, n_days=150)
    dt = (date.fromisoformat(dates[-1]) + timedelta(days=1)).isoformat()  # lake ends at dt-1
    spec = _spec("plan_breakout", "def score(panel):\n    return where(panel['ret_1d'] > 0.05, 1.0, 0.0)\n")

    panel = load_pit_panel(
        lake_dir, start_date="2024-01-02", end_date=dt, max_symbols=4,
        free_float_band=(50e8, 300e8), pad_session_date=dt,
    )
    assert str(panel.trade_dates[-1]) == dt  # placeholder session carries dt-1 features

    plan = _build_plan_for_strategy(dt, lake_dir, "plan_breakout", "A", "incumbent", 300, 4, lambda _sid: spec)
    assert plan is not None
    # The +9% move on dt-1 must produce a non-zero target weight for the dt session.
    assert plan["target_weights"], "dt-1 +9% move was shifted off the panel"
    assert "sh.600030" in plan["target_weights"]
    assert "sh.600000" not in plan["target_weights"]


# ---------------------------------------------------------------------------
# 3. B-P1-2: no duplicate EXPIRED reservation markers
# ---------------------------------------------------------------------------


def test_repeated_week2_reservations_insert_exactly_one_expired_marker(tmp_path) -> None:
    import sqlite3

    ledger = TrialLedger(tmp_path / "ledger.db")
    assert ledger.reserve_weekly_trial("bot_a", "A", "hash_w1", trade_date="2026-01-05")["reserved"] is True
    for _ in range(5):
        res = ledger.reserve_weekly_trial("bot_a", "A", "hash_w2", trade_date="2026-01-12")
        assert res["reserved"] is True
    with closing(sqlite3.connect(str(tmp_path / "ledger.db"))) as conn:
        expired = conn.execute(
            "SELECT COUNT(*) FROM trial_reservations WHERE status = 'EXPIRED' AND iso_year_week = '2026-W02'"
        ).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM trial_reservations").fetchone()[0]
    assert expired == 1
    assert total == 3  # week-1 RESERVED + one EXPIRED marker + week-2 RESERVED


# ---------------------------------------------------------------------------
# 4. B-P1-6: calendar projection prev/next + projected tail for CNINFO
# ---------------------------------------------------------------------------


def test_extended_calendar_recomputes_neighbors_and_projects_forward() -> None:
    df = pd.DataFrame([
        {"calendar_date": "2026-02-12", "is_trading_day": 1},
        {"calendar_date": "2026-02-13", "is_trading_day": 1},
    ])
    out = _extend_calendar_forward(df, "2026-02-13")
    assert len(out) > 10
    # end_dt must carry a projected successor, and every projected row must be resolved
    assert out["next_trading_date"].notna().all()
    end_row = out.loc[out["calendar_date"] == "2026-02-13"].iloc[0]
    assert end_row["next_trading_date"] == "2026-02-24"  # first session after Spring Festival
    projected = out.loc[out["calendar_date"] > "2026-02-13"]
    assert projected["prev_trading_date"].notna().all()
    assert projected["next_trading_date"].notna().all()
    trading = out.loc[out["is_trading_day"] == 1, "calendar_date"].tolist()
    # post-close and DATE_ONLY events on the latest session resolve instead of PENDING_CALENDAR
    assert _resolve_subday_effective_date("2026-02-13", "15:30:00", trading) == ("SUB_DAY", "2026-02-24")
    assert _resolve_subday_effective_date("2026-02-13", "00:00:00", trading) == ("DATE_ONLY", "2026-02-24")


def test_daily_collect_passes_projected_tail_to_cninfo(tmp_path, monkeypatch) -> None:
    import tapelock.lake as lake_mod

    mgr = LakeManager(lake_dir=tmp_path / "lake")
    cal_df = pd.DataFrame([
        {"calendar_date": "2026-02-12", "is_trading_day": 1},
        {"calendar_date": "2026-02-13", "is_trading_day": 1},
    ])
    monkeypatch.setattr(lake_mod, "fetch_dim_calendar", lambda **_kw: cal_df.copy(), raising=False)
    monkeypatch.setattr(lake_mod, "_baostock_session", lambda: _null_ctx())
    monkeypatch.setattr(
        mgr, "_refresh_daily_instruments",
        lambda _path: pd.DataFrame([{"code": "sh.600030", "status": 1}]),
    )
    monkeypatch.setattr(mgr, "_collect_daily_market_data", lambda *a, **kw: ({}, set(), [], True))
    monkeypatch.setattr(mgr, "_resolve_daily_start", lambda _end: "2026-02-12")

    _inst, dim_cal, trading_dates, _start, end_dt, *_ = mgr._collect_daily_in_session(
        Path("unused.parquet"), "2026-02-13", 1, 0.02,
    )
    assert end_dt == "2026-02-13"  # bars only fetched through the requested date
    assert max(trading_dates) > end_dt  # but the projected tail is available to CNINFO
    assert _next_trading_day_for_date("2026-02-13", trading_dates) == "2026-02-24"
    assert dim_cal["next_trading_date"].notna().all()


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# 5. B-P0-2: predictable anytime-valid mixture e-process
# ---------------------------------------------------------------------------


def _e_process(x) -> object:
    n = len(x)
    return compute_incumbent_e_process(list(x), [0.0] * n, [0.0] * n, d=1, alpha=0.01)


def test_e_process_is_predictable_no_lookahead_in_trajectory() -> None:
    spec = DEFAULT_EPROCESS_STREAMS["vs_cash"]
    z_a, _ = _predictable_standardized_stream(
        np.clip(np.asarray([0.002] * 20), spec.low, spec.high), spec
    )
    x_b = np.asarray([0.002] * 20)
    x_b[-1] = 0.05  # future shock on the final observation
    z_b, _ = _predictable_standardized_stream(np.clip(x_b, spec.low, spec.high), spec)
    assert np.allclose(z_a[:19], z_b[:19])  # scale/z at t only depends on strictly prior obs
    traj_a = _mixture_e_log_trajectory(z_a, [0.25, 0.5, 1.0, 2.0, 4.0])
    traj_b = _mixture_e_log_trajectory(z_b, [0.25, 0.5, 1.0, 2.0, 4.0])
    assert np.allclose(traj_a[:19], traj_b[:19])


def test_e_process_false_positive_rate_stays_controlled_at_alpha_001() -> None:
    rng = np.random.default_rng(20260617)
    trials = 120
    families = {
        "gaussian_30bp": lambda r: r.normal(0.0, 0.003, 90),
        "t3_zero_mean": lambda r: r.standard_t(3, 90) * 0.003,
        "vol_regime_shift": lambda r: np.concatenate([r.normal(0.0, 0.003, 45), r.normal(0.0, 0.015, 45)]),
    }
    for name, gen in families.items():
        false_positives = sum(int(_e_process(gen(rng)).demote) for _ in range(trials))
        assert false_positives / trials <= 0.015, f"{name}: FP={false_positives}/{trials}"


def test_e_process_reliably_demotes_sustained_20_30bps_degradation() -> None:
    rng = np.random.default_rng(7)
    cases = {
        "det_20bp_x30": [-0.002] * 30,
        "det_30bp_x35": [-0.003] * 35,
        "noise10bp_25bp_x35": (-0.0025 + rng.normal(0.0, 0.001, 35)).tolist(),
        "noise20bp_30bp_x40": (-0.003 + rng.normal(0.0, 0.002, 40)).tolist(),
    }
    for name, series in cases.items():
        report = _e_process(series)
        assert report.demote is True, name
        assert report.threshold == pytest.approx(e_process_threshold(3, 1, 0.01))
        assert report.streams["vs_cash"].max_e_value >= report.threshold


def test_e_process_does_not_demote_on_short_or_healthy_history() -> None:
    assert _e_process([-0.004] * 6).demote is False  # insufficient evidence
    rng = np.random.default_rng(99)
    assert _e_process(rng.normal(0.0002, 0.006, 60).tolist()).demote is False
    assert _e_process(rng.normal(0.0, 0.006, 60).tolist()).demote is False


# ---------------------------------------------------------------------------
# 6. K2: no future-window liquidity displacement
# ---------------------------------------------------------------------------


def _lake_with_future_only_eligible_leader(lake_dir: Path, n_days: int = 160) -> tuple[list[str], str]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    start_date = dates[120]  # plenty of warm-up rows before it
    codes = ("sh.600000", "sh.600030")
    rows = []
    for t, dt in enumerate(dates):
        # sh.600000: eligible at start_date, moderate liquidity afterwards.
        px = 10.0
        rows.append({
            "trade_date": dt, "code": "sh.600000", "open": px, "high": px, "low": px, "close": px,
            "preclose": px, "volume": 1.0e7, "amount": 1.0e8, "turn": 1.5,
            "tradestatus": 1, "is_st_clean": 0,
        })
        # sh.600030: ST (is_st_clean=1) through start_date, then clean and far more liquid.
        st_flag = 1 if dt <= start_date else 0
        rows.append({
            "trade_date": dt, "code": "sh.600030", "open": 12.0, "high": 12.0, "low": 12.0, "close": 12.0,
            "preclose": 12.0, "volume": 5.0e8, "amount": 5.0e9, "turn": 3.0,
            "tradestatus": 1, "is_st_clean": st_flag,
        })
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bfq_dir / "part-0.parquet", index=False)
    pd.DataFrame([{"code": c, "name": c, "ipo_date": "2010-01-01"} for c in codes]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    pd.DataFrame([{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]).to_parquet(
        lake_dir / "fact_financials_pit.parquet", index=False
    )
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        for tbl in ("dim_instrument", "dim_calendar", "fact_financials_pit"):
            p = (lake_dir / f"{tbl}.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{p}')")
        p = (lake_dir / "fact_daily_bfq" / "year=*" / "*.parquet").resolve().as_posix()
        con.execute(f"CREATE OR REPLACE VIEW fact_daily_bfq AS SELECT * FROM read_parquet('{p}', hive_partitioning=true)")
    finally:
        con.close()
    return dates, start_date


def test_symbol_selection_ignores_future_eligibility_and_liquidity(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates, start_date = _lake_with_future_only_eligible_leader(lake_dir)

    panel = load_pit_panel(lake_dir, start_date=start_date, end_date=dates[-1], max_symbols=1)
    assert list(panel.codes) == ["sh.600000"], "future-window liquidity displaced the start_date-eligible name"

    # Direct unit check on the selector: only rows <= start_date are consulted.
    daily = pd.read_parquet(lake_dir / "fact_daily_bfq" / "year=2024" / "part-0.parquet")
    daily["list_date"] = "2010-01-01"
    daily["float_mcap"] = 120e8
    from tapelock.universe import filter_buy_universe

    elig = filter_buy_universe(daily)
    st_at_start = elig[(elig["code"] == "sh.600030") & (elig["trade_date"] == start_date)].iloc[0]
    assert bool(st_at_start["buy_eligible"]) is False
    later = elig[(elig["code"] == "sh.600030") & (elig["trade_date"] == dates[-1])].iloc[0]
    assert bool(later["buy_eligible"]) is True  # eligible only AFTER start_date

    selected_df, selected_codes = _filter_pit_eligible_symbols(daily, None, 1, start_date=start_date)
    assert selected_codes == {"sh.600000"}
    assert set(selected_df["code"].astype(str).str.lower()) == {"sh.600000"}


# ---------------------------------------------------------------------------
# P2 cleanups
# ---------------------------------------------------------------------------


def test_challenger_l3_verdict_stamps_judged_source_sha(tmp_path) -> None:
    import tapelock.research as research_mod
    from tapelock.strategies.registry import StrategyRegistry

    shadow_db = tmp_path / "shadow.db"
    reg = StrategyRegistry(shadow_db)
    registered = _spec("sha_cand", "def score(panel):\n    return cs_rank(panel['ret_5d'])\n")
    reg.register_candidate(registered)
    judged_code = "def score(panel):\n    return cs_rank(panel['ret_20d'])\n"

    import hashlib
    import json

    expected = hashlib.sha256(judged_code.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="does not match"):
        # The judged source differs from the registered source, so the pin must also fail closed.
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_sha_cand", "sha_cand",
            {"passed": True, "j_pi": 0.03, "dsr": 0.99, "pbo": 0.1},
            judged_source_code=judged_code,
        )
    with closing(reg._connect()) as conn:
        rows = conn.execute(
            "SELECT metrics_json FROM strategy_evaluations WHERE strategy_id = 'sha_cand' AND stage = 'L3_JUDGE'"
        ).fetchall()
    stamped = [json.loads(r["metrics_json"])["source_sha256"] for r in rows]
    assert stamped and stamped[-1] == expected  # stamped with the JUDGED sha, not the registry sha


def test_target_weights_to_orders_nets_sell_costs_before_sizing_buys() -> None:
    lot = Lot(qty=1000, cost_price=Decimal("10.0000"), buy_date="2026-05-06",
              unlock_after_date="2026-05-06", pending_cash_div=Decimal("500.00"))
    pf = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("0.00"), initial_cash=Decimal("20000.00"),
        positions={"sh.600030": PositionState("sh.600030", [lot], 1000, 1000, Decimal("10.0000"))},
    )
    bars = {
        "sh.600030": {"close": 10.0, "trade_date": "2026-05-07", "is_suspended": False},
        "sz.000002": {"close": 10.0, "trade_date": "2026-05-07", "is_suspended": False},
    }
    orders = _target_weights_to_orders(pf, {"sz.000002": 0.90}, bars, "strat_x")
    sell = next(o for o in orders if o.side == "SELL")
    buy = next(o for o in orders if o.side == "BUY")
    gross_proceeds = sell.qty * 10.0
    assert buy.qty * 10.0 < gross_proceeds  # fees + dividend tax + drift reserve reduce sizing
    assert buy.qty * 10.0 <= gross_proceeds - 100.0  # material 20% dividend tax on 500 pending div
