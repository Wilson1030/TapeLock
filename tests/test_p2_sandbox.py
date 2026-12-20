"""P2 L2 AST-Sanitized Sandbox, Anonymized Panel, Universe, and Dual-Track Allocator tests."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tapelock.rules import is_main_board_stock
from tapelock.sandbox import (
    AnonymizedPanelRunner,
    BacktestHarness,
    PolicyAuditError,
    TrackAAllocator,
    TrackBAllocator,
    build_anonymized_panel,
    evaluate_track_b_entry_gate,
    validate_policy_ast,
)
from tapelock.universe import (
    build_passive_null_weights,
    compute_main_board_regime_series,
    filter_buy_universe,
    partition_buy_vs_sell_only,
)


def _make_synthetic_daily_df(n_days: int = 90) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    stocks = [
        ("sh.600030", 20.0, 2.0e8, 1, 0, 120e8),
        ("sz.000001", 12.0, 1.5e8, 1, 0, 100e8),
        ("sh.600519", 18.0, 1.8e8, 1, 0, 150e8),
        ("sz.000002", 15.0, 1.3e8, 1, 0, 90e8),
        ("sh.600001", 10.0, 1.1e8, 1, 0, 80e8),
    ]
    rows = []
    rng = np.random.default_rng(7)
    for code, base_px, base_amt, ts, st, fcap in stocks:
        px = base_px
        for idx, dt in enumerate(dates):
            prev = px
            ret = float(rng.normal(0.001, 0.015))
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
                    "volume": 1_000_000.0,
                    "amount": base_amt * (1.0 + 0.1 * ((idx % 5) - 2)),
                    "turn": 1.5,
                    "tradestatus": ts,
                    "is_st_clean": st,
                    "float_mcap": fcap,
                }
            )
    return pd.DataFrame(rows)


# --- Red-Team AST Leakage Tests ---

@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os\nx = panel['ret_1d']",
        "from time import time\nx = panel['ret_1d']",
        "x = open('secret.txt').read()",
        "x = eval('1+1')",
        "x = exec('import os')",
        "x = __import__('os').getcwd()",
        "x = getattr(panel, '__class__')",
        "x = setattr(panel, 'a', 1)",
        "x = ().__class__.__bases__[0].__subclasses__()",
        "x = time.time() + panel['ret_1d']",
        "x = datetime.now() + panel['ret_1d']",
        "x = '600030'\ny = panel['ret_1d']",
        "x = '000001'\ny = panel['ret_1d']",
        "x = 'sh.600030'\ny = panel['ret_1d']",
        "x = 'sz.000001'\ny = panel['ret_1d']",
        "x = 'sh.' + '600030'\ny = panel['ret_1d']",
        "x = '2024'\ny = panel['ret_1d']",
        "x = '1998'\ny = panel['ret_1d']",
        "x = '2035'\ny = panel['ret_1d']",
        "x = '2024-05-06'\ny = panel['ret_1d']",
        "x = f'{panel}'",
        "while True:\n    x = 1",
        "lambda p: p['ret_1d']",
        "import socket\nx = panel['ret_1d']",
        "x = panel['ret_1d'].__dict__",
        "if panel['ret_1d'] == 2024:\n    x = 1",
        "x = 600030 + panel['ret_1d']",
    ],
)
def test_red_team_ast_blocks_100pct_of_leakage_and_escape_attacks(malicious_code: str):
    audit = validate_policy_ast(malicious_code)
    assert audit.valid is False
    assert len(audit.reasons) > 0
    runner = AnonymizedPanelRunner(seed=1)
    panel = build_anonymized_panel(_make_synthetic_daily_df(65))
    with pytest.raises(PolicyAuditError):
        runner.run_policy(malicious_code, panel)


def test_ast_node_and_depth_limits_enforced():
    deep_expr = "panel['ret_1d']"
    for _ in range(25):
        deep_expr = f"abs({deep_expr})"
    res_depth = validate_policy_ast(deep_expr, max_nodes=500, max_depth=10)
    assert res_depth.valid is False
    assert any("max_depth" in r for r in res_depth.reasons)

    res_nodes = validate_policy_ast(deep_expr, max_nodes=10, max_depth=100)
    assert res_nodes.valid is False
    assert any("max_nodes" in r for r in res_nodes.reasons)


def test_anonymized_asset_permutation_invariance():
    policy_src = """
def score(panel):
    mom = cs_rank(panel["ret_5d"])
    rev = cs_rank(-panel["ret_1d"])
    sig = 0.6 * mom + 0.4 * rev + 0.2 * cs_zscore(panel["ev_buyback"])
    return clip(sig, 0.0, 2.0)
"""
    audit = validate_policy_ast(policy_src)
    assert audit.valid is True

    df = _make_synthetic_daily_df(80)
    panel = build_anonymized_panel(df)
    runner = AnonymizedPanelRunner()

    w_ref, _ = runner.run_policy(policy_src, panel, seed=101)
    for seed in (202, 303, 404, 505):
        w_perm, _ = runner.run_policy(policy_src, panel, seed=seed)
        np.testing.assert_allclose(w_perm, w_ref, atol=1e-12)


# --- PIT Universe, Pure Main-Board Benchmark & Passive Null Tests ---

def test_pit_universe_exclusions_gate_buys_only_and_exclude_sh000001():
    dates = pd.bdate_range("2025-01-02", periods=65).strftime("%Y-%m-%d").tolist()
    rows = []
    for idx, dt in enumerate(dates):
        # 1. Valid Main Board
        rows.append({"trade_date": dt, "code": "sh.600030", "close": 20.0, "preclose": 20.0, "amount": 1.2e8, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8})
        # 2. Index sh.000001 must NEVER enter Main Board universe or regime index
        rows.append({"trade_date": dt, "code": "sh.000001", "close": 3200.0, "preclose": 3200.0, "amount": 5e11, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8})
        # 3. ST stock
        rows.append({"trade_date": dt, "code": "sz.000003", "close": 5.0, "preclose": 5.0, "amount": 1.2e8, "tradestatus": 1, "is_st_clean": 1, "float_mcap": 100e8})
        # 4. Penny stock (< 2.00 RMB)
        rows.append({"trade_date": dt, "code": "sh.600001", "close": 1.85, "preclose": 1.85, "amount": 1.2e8, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8})
        # 5. Illiquid (< 80M RMB)
        rows.append({"trade_date": dt, "code": "sz.000002", "close": 10.0, "preclose": 10.0, "amount": 3e7, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8})
        # 6. < 60 days listed (only last 30 days)
        if idx >= 35:
            rows.append({"trade_date": dt, "code": "sh.600999", "close": 12.0, "preclose": 12.0, "amount": 1.2e8, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8})
        # 7. Free-float out of band (600e8 > 300e8)
        rows.append({"trade_date": dt, "code": "sz.000888", "close": 12.0, "preclose": 12.0, "amount": 1.2e8, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 600e8})

    df = pd.DataFrame(rows)
    last_dt = dates[-1]
    uni_band = filter_buy_universe(df, trade_date=last_dt, free_float_band=(50e8, 300e8))
    elig_band = set(uni_band.loc[uni_band["buy_eligible"], "code_str"])
    assert elig_band == {"sh.600030"}

    # Toggleable free-float band allows sz.000888 when disabled
    uni_noband = filter_buy_universe(df, trade_date=last_dt, free_float_band=None)
    elig_noband = set(uni_noband.loc[uni_noband["buy_eligible"], "code_str"])
    assert elig_noband == {"sh.600030", "sz.000888"}

    # Existing ST/penny holdings remain in sell_only_codes (never force-liquidated)
    buy_codes, sell_only = partition_buy_vs_sell_only(uni_band, ["sh.600030", "sz.000003", "sh.600001"])
    assert buy_codes == ["sh.600030"]
    assert sell_only == ["sh.600001", "sz.000003"]

    # Pure Main-Board regime series completely ignores sh.000001
    reg_with_idx = compute_main_board_regime_series(df)
    reg_pure = compute_main_board_regime_series(df[df["code"].map(is_main_board_stock)])
    pd.testing.assert_frame_equal(reg_with_idx, reg_pure)

    # Passive null allocates 98% (2% buy-fee cash buffer) across eligible names
    w_df = build_passive_null_weights(filter_buy_universe(df, free_float_band=None), top_n=2)
    last_w = w_df[w_df["trade_date"] == last_dt]
    assert pytest.approx(last_w["weight"].sum()) == 0.98
    assert set(last_w["code"]) == {"sh.600030", "sz.000888"}


# --- Track A & Track B Allocators and No-Arbitrary-Dogma Tests ---

def test_track_b_limit_price_lot_packing_and_entry_hurdle():
    alloc_b = TrackBAllocator()
    assert alloc_b.max_affordable_lots_at_limit(Decimal("3000.00"), Decimal("29.50")) == 100
    assert alloc_b.max_affordable_lots_at_limit(Decimal("3000.00"), Decimal("29.60")) == 0
    assert alloc_b.max_affordable_lots_at_limit(Decimal("2954.00"), Decimal("29.50")) == 0
    assert alloc_b.max_affordable_lots_at_limit(Decimal("3000.00"), Decimal("14.00")) == 200

    ok_floor, req_floor = evaluate_track_b_entry_gate(
        lcb_gross_h=0.0205, buy_cost=0.002, sell_cost=0.0025, c_uncert=0.005, horizon_h=5, sigma_daily=0.01
    )
    assert req_floor == pytest.approx(0.0205)
    assert ok_floor is False

    ok_vol, req_vol = evaluate_track_b_entry_gate(
        lcb_gross_h=0.0300, buy_cost=0.005, sell_cost=0.006, c_uncert=0.010, horizon_h=10, sigma_daily=0.04
    )
    assert req_vol == pytest.approx(0.029)
    assert ok_vol is True


def test_track_b_verified_incumbent_gate_and_track_a_lot_sizing():
    from tapelock.models import Lot, PortfolioState, PositionState, QuoteBar

    alloc_b = TrackBAllocator()
    p_b = PortfolioState("track_b", Decimal("3000.00"), Decimal("3000.00"))
    quotes_b = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"), close=Decimal("20.00"), in_universe=True)
    }
    ord_unv, _, reason_unv = alloc_b.build_buy_order(
        p_b, {"sh.600030": 0.98}, quotes_b, "2026-05-06", 1,
        is_alpha_incumbent=False, track_a_verified=False, is_passive_null=False, lcb_gross_h=0.05,
    )
    assert ord_unv is None and "100PCT_CASH" in reason_unv

    # Verified Track A alpha incumbent + finite passing LCB(gross_H) enters 1 affordable slot
    ord_alpha, _, _ = alloc_b.build_buy_order(
        p_b, {"sh.600030": 0.98}, quotes_b, "2026-05-06", 1,
        is_alpha_incumbent=True, track_a_verified=True, is_passive_null=False, lcb_gross_h=0.05,
    )
    assert ord_alpha is not None and ord_alpha.qty == 100

    alloc_a = TrackAAllocator(participation_cap=0.01)
    p_a = PortfolioState(
        "track_a", Decimal("5000.00"), Decimal("200000.00"),
        positions={"sz.000001": PositionState("sz.000001", [Lot(1000, Decimal("10.0000"), "2026-04-30", "2026-04-30")], 1000, 1000, Decimal("10.0000"))},
    )
    q_a = {
        "sz.000001": QuoteBar("sz.000001", "2026-05-06", Decimal("10.00"), Decimal("10.00"), Decimal("10.00"), close=Decimal("10.00"), adv_20d=Decimal("50000000.00"), in_universe=True),
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"), close=Decimal("20.00"), adv_20d=Decimal("5000000.00"), in_universe=True),
    }
    sells, nid = alloc_a.build_sell_orders(p_a, {"sh.600030": 0.98}, q_a, "2026-05-06", Decimal("15000.00"), 1)
    assert len(sells) == 1 and sells[0].symbol == "sz.000001" and sells[0].qty == 1000
    p_a_cash = PortfolioState("track_a", Decimal("14900.00"), Decimal("200000.00"))
    buys, _ = alloc_a.build_buy_orders(p_a_cash, {"sh.600030": 0.98}, q_a, "2026-05-06", Decimal("14900.00"), nid)
    assert len(buys) == 1 and buys[0].qty == 700


def _make_drawdown_test_df() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=70).strftime("%Y-%m-%d").tolist()
    prices = [
        20.0 if i < 62 else (round(20.0 * (0.88 ** (i - 61)), 2) if i < 67 else round(10.5 * (1.08 ** (i - 66)), 2))
        for i in range(len(dates))
    ]
    rows = []
    for i, (dt, px) in enumerate(zip(dates, prices)):
        prev = prices[i - 1] if i > 0 else 20.0
        rows.append(
            {
                "trade_date": dt, "code": "sh.600030", "open": px, "high": px, "low": px, "close": px,
                "preclose": prev, "ex_rights_ref_price": prev, "volume": 10_000_000.0,
                "amount": 2.0e8, "turn": 2.0, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
            }
        )
    return pd.DataFrame(rows)


def test_track_b_passive_null_invests_instead_of_forcing_100pct_cash():
    """A-P0-2: Track B passive_null is a benchmark, so it must invest in its top-1 slot."""
    from tapelock.models import PortfolioState, QuoteBar

    alloc_b = TrackBAllocator()
    p_b = PortfolioState("track_b", Decimal("3000.00"), Decimal("3000.00"))
    quotes_b = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"), close=Decimal("20.00"), in_universe=True)
    }

    ord_null, _, reason_null = alloc_b.build_buy_order(
        p_b, {"sh.600030": 0.98}, quotes_b, "2026-05-06", 1,
        is_alpha_incumbent=False, is_passive_null=True, lcb_gross_h=0.05,
    )
    assert ord_null is not None and ord_null.qty == 100
    assert reason_null == ""

    # Benchmark entries skip the alpha entry hurdle but still respect the price cap / affordability.
    ord_no_lcb, _, _ = alloc_b.build_buy_order(
        p_b, {"sh.600030": 0.98}, quotes_b, "2026-05-06", 1,
        is_alpha_incumbent=True, is_passive_null=True, lcb_gross_h=None,
    )
    assert ord_no_lcb is not None and ord_no_lcb.qty == 100
    expensive = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("31.00"), Decimal("31.00"), Decimal("31.00"), close=Decimal("31.00"), in_universe=True)
    }
    ord_capped, _, _ = alloc_b.build_buy_order(
        p_b, {"sh.600030": 0.98}, expensive, "2026-05-06", 1,
        is_alpha_incumbent=True, is_passive_null=True, lcb_gross_h=0.05,
    )
    assert ord_capped is None

    panel = build_anonymized_panel(_make_synthetic_daily_df(70))
    w_all = np.where(panel.buy_eligible, 0.98, 0.0)
    res_null = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, w_all, track_mode="B", is_alpha_incumbent=False, is_passive_null=True, lcb_gross_h=0.05
    )
    assert len(res_null.decisions) > 0
    assert not np.all(res_null.nav_series == 3000.0)


def test_track_b_rejects_missing_or_nonfinite_lcb():
    from tapelock.models import PortfolioState, QuoteBar

    alloc_b = TrackBAllocator()
    p_b = PortfolioState("track_b", Decimal("3000.00"), Decimal("3000.00"))
    quotes_b = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"), close=Decimal("20.00"), in_universe=True)
    }

    for bad_lcb in (None, float("nan"), float("inf")):
        ord_bad, _, reason_bad = alloc_b.build_buy_order(
            p_b, {"sh.600030": 0.98}, quotes_b, "2026-05-06", 1,
            is_alpha_incumbent=True, is_passive_null=False, lcb_gross_h=bad_lcb,
        )
        assert ord_bad is None
        assert "MISSING_OR_NONFINITE_LCB_GROSS_H" in reason_bad

    panel = build_anonymized_panel(_make_synthetic_daily_df(70))
    w_all = np.where(panel.buy_eligible, 0.98, 0.0)
    res_nolcb = BacktestHarness(initial_cash=Decimal("3000.00")).run(
        panel, w_all, track_mode="B", is_alpha_incumbent=True, is_passive_null=False, lcb_gross_h=None
    )
    assert len(res_nolcb.decisions) == 0
    assert np.all(res_nolcb.nav_series == 3000.0)


def test_zero_same_day_close_lookahead():
    df_base = _make_synthetic_daily_df(70)
    df_spike = df_base.copy()
    target_dt = sorted(df_base["trade_date"].unique())[64]
    mask = (df_spike["trade_date"] == target_dt) & (df_spike["code"] == "sh.600030")
    df_spike.loc[mask, "close"] = df_spike.loc[mask, "preclose"] * 1.095

    panel_base = build_anonymized_panel(df_base)
    panel_spike = build_anonymized_panel(df_spike)
    runner = AnonymizedPanelRunner()
    w_base, _ = runner.run_policy("panel['ret_1d']", panel_base, seed=1)
    w_spike, _ = runner.run_policy("panel['ret_1d']", panel_spike, seed=1)

    t_idx = panel_base.trade_dates.index(target_dt)
    # Signal rows before T (including the one used for execution on T) cannot use close(T). CHANGED
    np.testing.assert_allclose(w_spike[:t_idx], w_base[:t_idx], atol=1e-12)  # CHANGED

    # Direct BacktestHarness check: signal triggered solely on day T close cannot execute on day T
    manual_w = np.zeros((len(panel_spike.trade_dates), len(panel_spike.codes)), dtype=np.float64)
    sh_idx = panel_spike.codes.index("sh.600030")
    manual_w[t_idx:, sh_idx] = 0.98
    res = BacktestHarness(initial_cash=Decimal("100000.00")).run(panel_spike, manual_w)
    assert res.nav_series[t_idx] == pytest.approx(100000.0)
    assert res.daily_returns[t_idx] == pytest.approx(0.0)
    assert len(res.decisions) == 1
    assert res.decisions[0].side == "BUY" and res.decisions[0].status == "FILLED"
    assert res.nav_series[t_idx + 1] != pytest.approx(100000.0)


def test_friday_close_signal_executes_on_monday():  # CHANGED
    df = _make_drawdown_test_df()
    dates = df["trade_date"].tolist()
    friday, monday, tuesday = dates[61:64]
    assert pd.Timestamp(friday).dayofweek == 4
    assert pd.Timestamp(monday).dayofweek == 0
    bar_fields = ["open", "high", "low", "close", "preclose", "ex_rights_ref_price"]
    df[bar_fields] = 20.0
    df.loc[df["trade_date"] >= friday, ["open", "high", "low", "close"]] = 21.0
    df.loc[df["trade_date"] >= monday, ["preclose", "ex_rights_ref_price"]] = 21.0
    panel = build_anonymized_panel(df)
    weights, _ = AnonymizedPanelRunner(seed=1).run_policy("panel['ret_1d']", panel)

    result = BacktestHarness(initial_cash=Decimal("100000.00")).run(panel, weights)

    assert result.nav_series[dates.index(friday)] == pytest.approx(100000.0)
    assert result.nav_series[dates.index(monday)] < 100000.0
    assert [(decision.side, decision.status) for decision in result.decisions] == [("BUY", "FILLED"), ("SELL", "FILLED")]
    assert result.nav_series[dates.index(tuesday)] < result.nav_series[dates.index(monday)]


def test_execution_close_does_not_change_submitted_lot_quantity(monkeypatch):  # CHANGED
    from tapelock import sandbox

    df = _make_synthetic_daily_df(66)
    df[["open", "high", "low", "close", "preclose", "ex_rights_ref_price"]] = 20.0
    panel = build_anonymized_panel(df)
    signal_idx, session_idx = 61, 62
    session = panel.trade_dates[session_idx]
    panel.high_prices[session_idx, 0] = 21.0
    panel.low_prices[session_idx, 0] = 18.05
    weights = np.zeros_like(panel.buy_eligible, dtype=np.float64)
    weights[signal_idx:, 0] = 0.80
    submitted = []
    match = sandbox.try_match

    def capture_order(order, *args, **kwargs):
        if order.trade_date == session:
            submitted.append((order.side, order.symbol, order.qty))
        return match(order, *args, **kwargs)

    monkeypatch.setattr(sandbox, "try_match", capture_order)
    harness = BacktestHarness(initial_cash=Decimal("100000.00"))
    harness.run(panel, weights)
    assert submitted == [("BUY", panel.codes[0], 3900)]

    submitted.clear()
    panel.close_prices[session_idx, 0] = 21.0
    harness.run(panel, weights)
    assert submitted == [("BUY", panel.codes[0], 3900)]

    # A same-session sell must also leave the sizing NAV and cash budget independent of close(T). CHANGED
    weights[signal_idx - 1, 0] = 0.80
    weights[signal_idx:, 0] = 0.40
    weights[signal_idx:, 1] = 0.60
    panel.close_prices[session_idx, 0] = 20.0
    submitted.clear()
    harness.run(panel, weights)
    rebalance_orders = [("SELL", panel.codes[0], 2000), ("BUY", panel.codes[1], 2900)]
    assert submitted == rebalance_orders

    panel.close_prices[session_idx, 0] = 18.05
    submitted.clear()
    harness.run(panel, weights)
    assert submitted == rebalance_orders


@pytest.fixture  # CHANGED
def static_rebalance(monkeypatch):
    original_execute = BacktestHarness._execute_orders
    df = _make_synthetic_daily_df(63)
    df[["open", "high", "low", "close", "preclose", "ex_rights_ref_price"]] = 20.0
    dates = sorted(df["trade_date"].unique())
    holding, replacement = sorted(df["code"].unique())[:2]
    rebalance_day = dates[62]
    holding_bar = (df["trade_date"] == rebalance_day) & (df["code"] == holding)
    df.loc[holding_bar, "low"] = 18.0

    def run(close, track, holding_weight, replacement_weight):
        case = df.copy()
        case.loc[holding_bar, "close"] = close
        panel = build_anonymized_panel(case)
        weights = np.zeros_like(panel.buy_eligible, dtype=np.float64)
        weights[60, 0] = 0.98 if track == "B" else 0.80
        weights[61, :2] = holding_weight, replacement_weight
        submitted = []
        ending_states = []

        def capture(harness, orders, quotes, portfolio, dt, *args, **kwargs):
            if dt == rebalance_day:
                submitted.extend((o.order_id, o.side, o.symbol, o.qty) for o in orders)
            out = original_execute(harness, orders, quotes, portfolio, dt, *args, **kwargs)
            if dt == rebalance_day:
                ending_states.append(out)
            return out

        monkeypatch.setattr(BacktestHarness, "_execute_orders", capture)
        cash = Decimal("3000.00") if track == "B" else Decimal("100000.00")
        result = BacktestHarness(initial_cash=cash).run(panel, weights, track_mode=track, lcb_gross_h=0.1)
        decisions = {d.order_id: d for d in result.decisions}
        return submitted, decisions, ending_states[-1]

    return run, holding, replacement


def test_track_a_rebalance_orders_ignore_missing_execution_close(static_rebalance):  # CHANGED
    run, holding, replacement = static_rebalance
    baseline, decisions, _ = run(20.0, "A", 0.40, 0.60)
    assert baseline == [(2, "SELL", holding, 2000), (3, "BUY", replacement, 2900)]
    assert decisions[2].status == decisions[3].status == "FILLED"

    missing, decisions, portfolio = run(np.nan, "A", 0.40, 0.60)
    assert missing == baseline
    assert decisions[2].status == "WAIT"
    assert decisions[3].status == "REJECTED"
    assert portfolio.positions[holding].total_qty == 3900
    assert portfolio.cash_balance >= 0


def test_track_b_submits_replacement_before_limit_down_sell_rejection(static_rebalance):  # CHANGED
    run, holding, replacement = static_rebalance
    baseline, decisions, portfolio = run(20.0, "B", 0.0, 0.98)
    assert baseline == [(2, "SELL", holding, 100), (3, "BUY", replacement, 100)]
    assert decisions[2].status == decisions[3].status == "FILLED"
    assert list(portfolio.positions) == [replacement]

    locked, decisions, portfolio = run(18.0, "B", 0.0, 0.98)
    assert locked == baseline
    assert decisions[2].status == "REJECTED"
    assert "Limit lock" in decisions[2].reject_reason
    rejected = decisions[3]
    assert (rejected.status, rejected.reject_reason, rejected.filled_qty) == ("REJECTED", "MAX_SLOT_1_OCCUPIED", 0)
    assert list(portfolio.positions) == [holding]
    assert portfolio.cash_balance >= 0


def test_sandbox_has_zero_arbitrary_drawdown_or_concentration_dogma():
    panel = build_anonymized_panel(_make_drawdown_test_df())
    weights = np.where(panel.buy_eligible, 1.0, 0.0)  # CHANGED: Full exposure isolates forced selling from cash-target rebalancing.
    grid = BacktestHarness(initial_cash=Decimal("100000.00")).run_stress_grid(panel, weights)
    assert set(grid.keys()) == {"cap100_slip15", "cap050_slip15", "cap100_slip40", "cap050_slip40"}
    sells = [d for d in grid["cap100_slip15"].decisions if d.side == "SELL" and d.status == "FILLED"]
    assert len(sells) == 0
    assert grid["cap100_slip15"].constraint_violations == []
