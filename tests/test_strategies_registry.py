"""Tests for tapelock.strategies: seed strategies, passive_null rebalancer, and StrategyRegistry."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tapelock.events import EventFeature, EventType
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.rules import calc_fee, is_main_board_stock
from tapelock.sandbox import (
    AnonymizedPanelRunner,
    BacktestHarness,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
    validate_policy_ast,
)
from tapelock.shadow import ShadowLedger
from tapelock.strategies import (
    SEED_STRATEGIES,
    StrategyRegistry,
    StrategySpec,
    generate_passive_null_orders,
    get_strategy,
    list_seed_strategies,
)


def _make_synthetic_panel_df(n_days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    stocks = [
        ("sh.600030", 20.0, 2.2e8, 120e8, 0.002),
        ("sz.000001", 12.0, 1.6e8, 100e8, 0.001),
        ("sh.600519", 18.0, 1.9e8, 150e8, -0.0005),
        ("sz.000002", 15.0, 1.4e8, 90e8, 0.0015),
        ("sh.600001", 10.0, 1.1e8, 80e8, -0.001),
        ("sz.000063", 24.0, 1.7e8, 110e8, 0.0025),
    ]
    rows = []
    rng = np.random.default_rng(17)
    for code, base_px, base_amt, fcap, drift in stocks:
        px = base_px
        for idx, dt in enumerate(dates):
            prev = px
            ret = drift + float(rng.normal(0.0, 0.015))
            px = round(max(3.0, prev * (1.0 + ret)), 2)
            rows.append(
                {
                    "trade_date": dt,
                    "code": code,
                    "open": round(prev, 2),
                    "high": round(max(prev, px) * 1.01, 2),
                    "low": round(min(prev, px) * 0.99, 2),
                    "close": px,
                    "preclose": round(prev, 2),
                    "ex_rights_ref_price": round(prev, 2),
                    "volume": 1_000_000.0 + 50_000.0 * (idx % 5),
                    "amount": base_amt * (1.0 + 0.15 * ((idx % 5) - 2)),
                    "turn": 1.2 + 0.3 * (idx % 4),
                    "tradestatus": 1,
                    "is_st_clean": 0,
                    "float_mcap": fcap,
                }
            )
    return pd.DataFrame(rows)


def _make_sample_events(dates: list[str]) -> list[EventFeature]:
    return [
        EventFeature(
            code="sh.600030",
            event_type=EventType.EARNINGS_REVISION,
            direction=1.0,
            magnitude=0.8,
            effective_trade_date=dates[25],
            first_seen_ts=f"{dates[25]}T08:00:00+08:00",
            source_id="ev_1",
        ),
        EventFeature(
            code="sz.000001",
            event_type=EventType.BUYBACK,
            direction=1.0,
            magnitude=0.6,
            effective_trade_date=dates[30],
            first_seen_ts=f"{dates[30]}T08:00:00+08:00",
            source_id="ev_2",
        ),
        EventFeature(
            code="sh.600519",
            event_type=EventType.RISK_WARNING,
            direction=-1.0,
            magnitude=1.0,
            effective_trade_date=dates[35],
            first_seen_ts=f"{dates[35]}T08:00:00+08:00",
            source_id="ev_3",
        ),
    ]


# --- 1. Seed Strategy Tests ---


def _verify_single_seed(
    spec: StrategySpec,
    panel: object,
    runner: AnonymizedPanelRunner,
    bt: BacktestHarness,
) -> None:
    assert isinstance(spec, StrategySpec)
    assert get_strategy(spec.strategy_id) == spec

    audit = validate_policy_ast(spec.source_code)
    assert audit.valid is True, f"{spec.strategy_id} failed AST audit: {audit.reasons}"

    causal_ok, causal_reasons = check_prefix_causality(runner, spec.source_code, panel)  # type: ignore[arg-type]
    assert causal_ok is True, f"{spec.strategy_id} failed causality: {causal_reasons}"

    perm_ok, perm_reasons = check_asset_permutation_invariance(runner, spec.source_code, panel)  # type: ignore[arg-type]
    assert perm_ok is True, f"{spec.strategy_id} failed permutation invariance: {perm_reasons}"

    weights, _ = runner.run_policy(spec.source_code, panel, seed=7)  # type: ignore[arg-type]
    assert weights.shape == (len(panel.trade_dates), len(panel.codes))  # type: ignore[attr-defined]
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)

    res = bt.run(panel, weights, scenario_name=spec.strategy_id)  # type: ignore[arg-type]
    assert res.constraint_violations == []


def test_seed_strategies_pass_ast_causality_and_permutation_invariance():
    seeds = list_seed_strategies()
    assert len(seeds) >= 4
    expected_ids = {
        "momentum_20d",
        "mean_reversion_5d",
        "volume_price_trend",
        "fundamental_event_composite",
    }
    assert expected_ids.issubset({s.strategy_id for s in seeds})
    assert set(SEED_STRATEGIES.keys()) == {s.strategy_id for s in seeds}

    df = _make_synthetic_panel_df(80)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(df, events=_make_sample_events(dates))
    runner = AnonymizedPanelRunner(seed=42)
    bt = BacktestHarness(initial_cash=Decimal("1000000.00"))

    for spec in seeds:
        _verify_single_seed(spec, panel, runner, bt)

    with pytest.raises(KeyError):
        get_strategy("non_existent_strategy")


def test_fundamental_event_composite_degrades_gracefully_without_events_or_with_nans():
    spec = get_strategy("fundamental_event_composite")
    t_len, n_len = 15, 4
    rng = np.random.default_rng(99)
    minimal_panel = {
        "ret_20d": rng.normal(0.02, 0.05, size=(t_len, n_len)),
        "vol_20d": np.full((t_len, n_len), 0.02),
        "ma_ratio_20d": rng.normal(0.01, 0.03, size=(t_len, n_len)),
    }
    minimal_panel["ret_20d"][0, 0] = np.nan
    out = spec.signal_fn(minimal_panel)
    assert out.shape == (t_len, n_len)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)


# --- 2. passive_null Rebalancer Tests ---


def _make_bar(
    sym: str,
    dt: str,
    price: float,
    adv: float,
    *,
    is_suspended: bool = False,
    is_st: bool = False,
    in_universe: bool = True,
) -> QuoteBar:
    px = Decimal(str(price))
    return QuoteBar(
        symbol=sym,
        trade_date=dt,
        open=px,
        price=px,
        prev_close=px,
        close=px,
        ex_rights_ref_price=px,
        amount=Decimal(str(adv)),
        adv_20d=Decimal(str(adv)),
        is_suspended=is_suspended,
        is_st=is_st,
        is_closing_auction=True,
        in_universe=in_universe,
    )


def _assert_track_a_buy_orders(orders: list[OrderRequest]) -> None:
    buy_orders = [o for o in orders if o.side == "BUY"]
    assert len(buy_orders) == 5
    expected_top5 = {"sh.600030", "sz.000001", "sh.600519", "sz.000002", "sh.600001"}
    for bo in buy_orders:
        assert is_main_board_stock(bo.symbol)
        assert bo.qty >= 100 and bo.qty % 100 == 0
        assert bo.symbol in expected_top5


def test_passive_null_track_a_filters_lots_fees_and_sell_before_buy():
    dt = "2025-02-10"
    market_bars = {
        "sh.600030": _make_bar("sh.600030", dt, 20.0, 5.0e8),
        "sz.000001": _make_bar("sz.000001", dt, 10.0, 4.0e8),
        "sh.600519": _make_bar("sh.600519", dt, 25.0, 3.0e8),
        "sz.000002": _make_bar("sz.000002", dt, 15.0, 2.0e8),
        "sh.600001": _make_bar("sh.600001", dt, 8.0, 1.5e8),
        "sh.600016": _make_bar("sh.600016", dt, 6.0, 1.0e8),
        "sh.000001": _make_bar("sh.000001", dt, 3200.0, 9.9e11),
        "sz.300750": _make_bar("sz.300750", dt, 180.0, 9.0e8),
        "sh.688001": _make_bar("sh.688001", dt, 50.0, 8.0e8),
        "sz.000003": _make_bar("sz.000003", dt, 5.0, 6.0e8, is_st=True),
        "sh.600009": _make_bar("sh.600009", dt, 12.0, 1.2e8),
    }
    pf = PortfolioState(
        bot_id="passive_null_a",
        cash_balance=Decimal("80000.00"),
        initial_cash=Decimal("100000.00"),
        positions={
            "sh.600009": PositionState(
                symbol="sh.600009",
                lots=[Lot(qty=1000, cost_price=Decimal("12.0000"), buy_date="2025-01-10", unlock_after_date="2025-01-10")],
                total_qty=1000,
                sellable_qty=1000,
                avg_cost=Decimal("12.0000"),
            )
        },
    )
    orders = generate_passive_null_orders(
        dt, "A", pf, market_bars, rebalance_interval_days=20, last_rebalance_date="2025-01-10", max_positions_a=5
    )
    assert len(orders) >= 2
    assert all(isinstance(o, OrderRequest) for o in orders)
    assert orders[0].side == "SELL"
    assert orders[0].symbol == "sh.600009"
    assert orders[0].qty == 1000
    _assert_track_a_buy_orders(orders)
    assert (
        generate_passive_null_orders(
            "2025-02-12", "A", pf, market_bars, rebalance_interval_days=20, last_rebalance_date="2025-02-10"
        )
        == []
    )


def test_passive_null_track_b_respects_price_cap_single_slot_lots_and_t1():
    dt = "2025-02-10"
    market_bars = {
        # Price 28.00 has limit-up 30.80 > 29.50 -> must be skipped in Track B
        "sh.600030": _make_bar("sh.600030", dt, 28.00, 9.0e8),
        # Price 26.00 has limit-up 28.60 <= 29.50 -> eligible and top liquid!
        "sz.000001": _make_bar("sz.000001", dt, 26.00, 5.0e8),
        "sh.600001": _make_bar("sh.600001", dt, 10.00, 3.0e8),
    }

    pf_empty = PortfolioState(
        bot_id="passive_null_b",
        cash_balance=Decimal("3000.00"),
        initial_cash=Decimal("3000.00"),
    )
    orders = generate_passive_null_orders(dt, "B", pf_empty, market_bars)
    assert len(orders) == 1
    assert orders[0].side == "BUY"
    assert orders[0].symbol == "sz.000001"
    assert orders[0].qty == 100
    est_notional = Decimal("28.60") * Decimal(orders[0].qty)
    assert est_notional + calc_fee(est_notional, "BUY") <= pf_empty.cash_balance

    # T+1 locked holding: cannot sell today and cannot buy a second slot
    pf_t1_locked = PortfolioState(
        bot_id="passive_null_b",
        cash_balance=Decimal("2000.00"),
        initial_cash=Decimal("3000.00"),
        positions={
            "sh.600001": PositionState(
                symbol="sh.600001",
                lots=[Lot(qty=100, cost_price=Decimal("10.0000"), buy_date=dt, unlock_after_date=dt)],
                total_qty=100,
                sellable_qty=0,
                avg_cost=Decimal("10.0000"),
            )
        },
    )
    assert generate_passive_null_orders(dt, "B", pf_t1_locked, market_bars) == []


# --- 3. StrategyRegistry Tests ---


def test_strategy_registry_register_and_list(tmp_path: Path):
    reg = StrategyRegistry(tmp_path / "shadow.db")
    for spec in list_seed_strategies():
        row = reg.register_candidate(spec, source="seed")
        assert row["strategy_id"] == spec.strategy_id
        assert row["status"] == "CANDIDATE"

    again = reg.register_candidate(get_strategy("momentum_20d"), source="seed")
    assert again["strategy_id"] == "momentum_20d"
    assert len(reg.list_strategies(status="CANDIDATE")) >= 4


def test_strategy_registry_record_verdict(tmp_path: Path):
    reg = StrategyRegistry(tmp_path / "shadow.db")
    reg.register_candidate(get_strategy("momentum_20d"), source="seed")
    reg.register_candidate(get_strategy("mean_reversion_5d"), source="seed")

    ev_pass = reg.record_verdict(
        "momentum_20d",
        stage="judge_lcb",
        passed=True,
        metrics={"lcb_uplift": 0.041, "dsr": 0.92},
        report_path="reports/momentum_20d.json",
    )
    assert ev_pass["passed"] is True
    assert ev_pass["metrics"]["lcb_uplift"] == pytest.approx(0.041)

    ev_fail = reg.record_verdict(
        "mean_reversion_5d", stage="judge_lcb", passed=False, metrics={"lcb_uplift": -0.01}
    )
    assert ev_fail["passed"] is False
    assert [s["strategy_id"] for s in reg.list_strategies(status="PASSED")] == ["momentum_20d"]
    assert [s["strategy_id"] for s in reg.list_strategies(status="REJECTED")] == ["mean_reversion_5d"]

    with pytest.raises(KeyError):
        reg.record_verdict("missing_id", "sandbox", True, {})


def test_strategy_registry_arm_bindings_and_shadow_coexistence(tmp_path: Path):
    db_path = tmp_path / "shadow.db"
    _ = ShadowLedger(db_path)
    reg = StrategyRegistry(db_path)
    reg.register_candidate(get_strategy("momentum_20d"), source="seed")

    binding = reg.set_active_arm_strategy("A", "incumbent", "momentum_20d", reason="promoted_after_judge")
    assert binding["track"] == "A"
    assert binding["arm_id"] == "incumbent"
    assert binding["strategy_id"] == "momentum_20d"

    loaded = reg.get_active_arm_strategy("a", "incumbent")
    assert loaded is not None
    assert loaded["strategy_id"] == "momentum_20d"
    assert loaded["status"] == "ACTIVE"
    assert loaded["params"]["lookback_days"] == 20
    assert reg.get_active_arm_strategy("B", "incumbent") is None

    with pytest.raises(KeyError):
        reg.set_active_arm_strategy("A", "incumbent", "missing_id")


def _create_legacy_binding_db(db_path: Path, sid: str, reg_code: str, reg_sha: str, l3_sha: str) -> None:
    import json
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE strategy_registry (
                strategy_id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL,
                source_code TEXT NOT NULL, source_sha256 TEXT NOT NULL,
                params_json TEXT NOT NULL, tracks_json TEXT NOT NULL,
                source TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE strategy_evaluations (
                eval_id INTEGER PRIMARY KEY AUTOINCREMENT, strategy_id TEXT NOT NULL,
                stage TEXT NOT NULL, passed INTEGER NOT NULL, metrics_json TEXT NOT NULL,
                report_path TEXT, evaluated_at TEXT NOT NULL
            );
            CREATE TABLE strategy_arm_bindings (
                track TEXT NOT NULL, arm_id TEXT NOT NULL, strategy_id TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '', bound_at TEXT NOT NULL,
                PRIMARY KEY (track, arm_id)
            );
            """
        )
        conn.execute(
            "INSERT INTO strategy_registry VALUES (?, 'leg', 'desc', ?, ?, '{}', '[\"A\"]', 'seed', 'ACTIVE', '2025-01-01', '2025-01-02')",
            (sid, reg_code, reg_sha),
        )
        if l3_sha:
            conn.execute(
                "INSERT INTO strategy_evaluations (strategy_id, stage, passed, metrics_json, evaluated_at) VALUES (?, 'judge_l3', 1, ?, '2025-01-01')",
                (sid, json.dumps({"source_sha256": l3_sha})),
            )
        conn.execute(
            "INSERT INTO strategy_arm_bindings (track, arm_id, strategy_id, reason, bound_at) VALUES ('A', 'incumbent', ?, 'legacy', '2025-01-01')",
            (sid,),
        )


def test_legacy_unpinned_binding_refuses_unjudged_modified_code(tmp_path: Path) -> None:
    import hashlib

    v1_code = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    v2_code = "def policy(panel):\n    return cs_rank(panel['ret_20d'])\n"
    sha_v1 = hashlib.sha256(v1_code.encode("utf-8")).hexdigest()
    sha_v2 = hashlib.sha256(v2_code.encode("utf-8")).hexdigest()

    db_mutated = tmp_path / "legacy_mutated.db"
    _create_legacy_binding_db(db_mutated, "leg_s", v2_code, sha_v2, sha_v1)
    assert StrategyRegistry(db_mutated).get_active_arm_strategy("A", "incumbent") is None

    db_unverified = tmp_path / "legacy_unverified.db"
    _create_legacy_binding_db(db_unverified, "leg_u", v2_code, sha_v2, "")
    assert StrategyRegistry(db_unverified).get_active_arm_strategy("A", "incumbent") is None

    db_verified = tmp_path / "legacy_verified.db"
    _create_legacy_binding_db(db_verified, "leg_ok", v1_code, sha_v1, sha_v1)
    reg_ok = StrategyRegistry(db_verified)
    reg_ok.register_candidate(
        StrategySpec("leg_ok", "leg", "desc", v2_code, lambda _p: np.zeros((1, 1)), {}, ("A",)),
        source="custom",
    )
    served = reg_ok.get_active_arm_strategy("A", "incumbent")
    assert served is not None and served["source_code"] == v1_code and served["source_sha256"] == sha_v1
