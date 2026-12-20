"""Wave 6 regression tests: PIT feature expansion, per-bot RSI engine, Track B sniper seed.

Covers:
1. PIT sandbox feature expansion (strict causality, backward PIT financials, permutation invariance).
2. Per-bot rule_id scoreboard math + playbook-version realized attribution (non-gating telemetry).
3. Track B native low-frequency sniper seed (AST, causality, permutation invariance).
4. MCP trader/refiner RSI payload exposure and bot prompt guidance.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from tapelock.bot_runner import BOT_BY_ID, build_bot_prompt
from tapelock.mcp_refiner import get_postmortem_package
from tapelock.mcp_trader import get_bot_performance, get_performance
from tapelock.sandbox import (
    ALL_FEATURE_NAMES,
    NUMERIC_FEATURE_NAMES,
    AnonymizedPanelRunner,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
    validate_policy_ast,
)
from tapelock.shadow import ShadowLedger
from tapelock.strategies.seeds import get_strategy

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))
from test_strategies_registry import _make_sample_events, _make_synthetic_panel_df  # noqa: E402

WAVE6_NEW_FEATURES = (
    "ret_60d",
    "amp_20d",
    "downside_vol_20d",
    "close_pos_20d",
    "pit_roe",
    "pit_profit_yoy",
    "pit_float_mcap_log",
)


def _sample_financials(dates: List[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"code": "sh.600030", "pub_date": dates[10], "stat_date": dates[0], "roe_avg": 0.12, "np_margin": 0.20},
        {"code": "sh.600030", "pub_date": dates[50], "stat_date": dates[40], "roe_avg": 0.18, "np_margin": 0.25},
        {"code": "sz.000001", "pub_date": dates[20], "stat_date": dates[10], "roe_avg": 0.09, "np_margin": 0.10},
        {"code": "sh.600519", "pub_date": dates[30], "stat_date": dates[20], "roe_avg": 0.15, "np_margin": 0.30},
    ])


# ---------------------------------------------------------------------------------------
# 1. PIT feature expansion
# ---------------------------------------------------------------------------------------

def test_wave6_numeric_feature_names_include_all_expansions() -> None:
    for name in WAVE6_NEW_FEATURES:
        assert name in NUMERIC_FEATURE_NAMES
        assert name in ALL_FEATURE_NAMES
    # Wave 7B appended sector_ret_5d + sector_rank_5d (17 -> 19 numeric features).
    assert len(NUMERIC_FEATURE_NAMES) == 19


def test_wave6_new_features_are_finite_and_in_valid_ranges() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(df, events=_make_sample_events(dates), financials_pit_df=_sample_financials(dates))
    n_num = len(NUMERIC_FEATURE_NAMES)
    assert np.isfinite(panel.tensor[:, :, :n_num]).all()

    def _col(name: str) -> np.ndarray:
        return panel.tensor[:, :, panel.feature_names.index(name)]

    assert _col("amp_20d").min() >= 0.0
    assert _col("downside_vol_20d").min() >= 0.0
    assert _col("downside_vol_20d").max() <= 1.0
    assert _col("close_pos_20d").min() >= 0.0
    assert _col("close_pos_20d").max() <= 1.0
    # First row is fully lagged (no fwd info) and ret_60d accumulates over 60 lagged days.
    assert _col("ret_60d")[0].tolist() == [0.0] * len(panel.codes)


def test_wave6_features_are_strictly_prefix_causal() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    events = _make_sample_events(dates)
    fin = _sample_financials(dates)
    panel_full = build_anonymized_panel(df, events=events, financials_pit_df=fin)
    prefix_rows = 50
    df_prefix = df[df["trade_date"].isin(dates[:prefix_rows])].copy()
    panel_prefix = build_anonymized_panel(df_prefix, events=events, financials_pit_df=fin)
    n_num = len(NUMERIC_FEATURE_NAMES)
    assert np.allclose(panel_prefix.tensor[:, :, :n_num], panel_full.tensor[:prefix_rows, :, :n_num], atol=1e-12)


def test_wave6_future_financial_publication_never_changes_past_rows() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    events = _make_sample_events(dates)
    fin = _sample_financials(dates)
    panel = build_anonymized_panel(df, events=events, financials_pit_df=fin)
    future_pub = dates[60]
    mutated = fin.copy()
    mutated.loc[len(mutated)] = {
        "code": "sh.600030", "pub_date": future_pub, "stat_date": dates[50],
        "roe_avg": 9.9, "np_margin": 9.9,
    }
    panel_mut = build_anonymized_panel(df, events=events, financials_pit_df=mutated)
    before = np.arange(len(dates)) < dates.index(future_pub)
    assert np.allclose(panel_mut.tensor[before], panel.tensor[before], atol=1e-12)


def test_wave6_financials_use_strictly_backward_merge_asof() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(
        df, events=_make_sample_events(dates), financials_pit_df=_sample_financials(dates)
    )
    roe = panel.tensor[:, :, panel.feature_names.index("pit_roe")]
    yoy = panel.tensor[:, :, panel.feature_names.index("pit_profit_yoy")]
    code_idx = panel.codes.index("sh.600030")
    pub_idx = dates.index(dates[10])
    assert roe[pub_idx - 1, code_idx] == pytest.approx(0.0)
    assert roe[pub_idx, code_idx] == pytest.approx(0.12)
    assert roe[dates.index(dates[50]), code_idx] == pytest.approx(0.18)
    # Margin-expansion growth proxy is nonzero once a second publication arrives.
    assert yoy[dates.index(dates[50]), code_idx] == pytest.approx(0.05, abs=1e-9)


def test_wave6_pit_financials_accept_camelcase_and_yoy_columns() -> None:
    df = _make_synthetic_panel_df(75)
    dates = sorted(df["trade_date"].unique().tolist())
    fin = pd.DataFrame([
        {"code": "sh.600030", "pub_date": dates[10], "roeAvg": 0.21, "yoyni": 0.37},
    ])
    panel = build_anonymized_panel(df, events=_make_sample_events(dates), financials_pit_df=fin)
    row = dates.index(dates[10]) + 1
    idx = panel.codes.index("sh.600030")
    assert panel.tensor[row, idx, panel.feature_names.index("pit_roe")] == pytest.approx(0.21)
    assert panel.tensor[row, idx, panel.feature_names.index("pit_profit_yoy")] == pytest.approx(0.37)


def test_wave6_financial_features_fall_back_to_zero_when_absent() -> None:
    df = _make_synthetic_panel_df(75).drop(columns=["float_mcap"])
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(df, events=_make_sample_events(dates))
    for name in ("pit_roe", "pit_profit_yoy", "pit_float_mcap_log"):
        assert float(np.max(np.abs(panel.tensor[:, :, panel.feature_names.index(name)]))) == 0.0


def test_wave6_pit_float_mcap_log_is_lagged_scale_free() -> None:
    df = _make_synthetic_panel_df(75)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(df, events=_make_sample_events(dates))
    idx = panel.codes.index("sh.600030")
    col = panel.tensor[:, :, panel.feature_names.index("pit_float_mcap_log")]
    # Lagged: first trading day is 0.0, next day reflects prior day's float_mcap (120e8 -> log1p(120)).
    assert col[0, idx] == pytest.approx(0.0)
    assert col[1, idx] == pytest.approx(float(np.log1p(120.0)), rel=1e-9)


def test_wave6_new_features_are_input_permutation_invariant() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    fin = _sample_financials(dates)
    events = _make_sample_events(dates)
    panel = build_anonymized_panel(df, events=events, financials_pit_df=fin)
    shuffled = df.sample(frac=1.0, random_state=19).reset_index(drop=True)
    panel_shuffled = build_anonymized_panel(shuffled, events=events, financials_pit_df=fin)
    assert panel_shuffled.codes == panel.codes
    assert np.allclose(panel_shuffled.tensor, panel.tensor, atol=1e-12)


def test_wave6_new_feature_policy_is_causal_and_permutation_invariant() -> None:
    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(
        df, events=_make_sample_events(dates), financials_pit_df=_sample_financials(dates)
    )
    source = (
        "def score(panel):\n"
        "    raw = (0.2 * cs_rank(nan_to_num(panel['ret_60d']))\n"
        "           + 0.2 * cs_rank(-nan_to_num(panel['amp_20d']))\n"
        "           + 0.2 * cs_rank(-nan_to_num(panel['downside_vol_20d']))\n"
        "           + 0.1 * cs_rank(nan_to_num(panel['close_pos_20d']))\n"
        "           + 0.15 * cs_rank(nan_to_num(panel['pit_roe']))\n"
        "           + 0.15 * cs_rank(nan_to_num(panel['pit_profit_yoy'])))\n"
        "    return clip(nan_to_num(raw), 0.0, 2.0)\n"
    )
    audit = validate_policy_ast(source)
    assert audit.valid is True, audit.reasons
    runner = AnonymizedPanelRunner(seed=42)
    assert check_prefix_causality(runner, source, panel)[0] is True
    assert check_asset_permutation_invariance(runner, source, panel)[0] is True


# ---------------------------------------------------------------------------------------
# 2. Track B sniper seed
# ---------------------------------------------------------------------------------------

def test_wave6_track_b_sniper_seed_ast_causality_and_permutation() -> None:
    spec = get_strategy("sniper_low_vol_quality_b")
    assert spec.tracks == ("B",)
    for feature in ("amp_20d", "downside_vol_20d", "close_pos_20d", "pit_roe"):
        assert feature in spec.source_code
    audit = validate_policy_ast(spec.source_code)
    assert audit.valid is True, audit.reasons

    df = _make_synthetic_panel_df(90)
    dates = sorted(df["trade_date"].unique().tolist())
    panel = build_anonymized_panel(df, events=_make_sample_events(dates), financials_pit_df=_sample_financials(dates))
    runner = AnonymizedPanelRunner(seed=42)
    assert check_prefix_causality(runner, spec.source_code, panel)[0] is True
    assert check_asset_permutation_invariance(runner, spec.source_code, panel)[0] is True
    weights, _ = runner.run_policy(spec.source_code, panel, seed=7)
    assert weights.shape == (len(panel.trade_dates), len(panel.codes))
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)


# ---------------------------------------------------------------------------------------
# 3. Shadow RSI scoreboard & playbook-version attribution
# ---------------------------------------------------------------------------------------

def _seed_arm(db: Path, track: str = "A", arm_id: str = "A1") -> ShadowLedger:
    ledger = ShadowLedger(db)
    ledger.init_arena()
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, "
            "cash_balance, total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES (?, ?, 'migrated_bot', '100000.00', '100000.00', '100000.00', '0.00', '0.00', '2026-12-01', 'x')",
            (track, arm_id),
        )
    return ledger


def _insert_order(
    conn: sqlite3.Connection, *, dt: str, track: str, arm_id: str, side: str,
    rule_id: str, logic_type: str, symbol: str = "sh.600030", qty: int = 100,
) -> int:
    cur = conn.execute(
        "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, status, "
        "rule_id, logic_type, submitted_at) VALUES (?, ?, ?, ?, ?, 'MARKET', ?, 'FILLED', ?, ?, 'x')",
        (dt, track, arm_id, symbol, side, int(qty), rule_id, logic_type),
    )
    return int(cur.lastrowid)


def _insert_trade(
    conn: sqlite3.Connection, *, dt: str, track: str, arm_id: str, sell_order_id: int,
    net_pnl: float, symbol: str = "sh.600030", qty: int = 100,
) -> None:
    conn.execute(
        "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, "
        "entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) "
        "VALUES (?, ?, ?, ?, ?, ?, 10.0, 11.0, ?, 0.0, 0.0, ?)",
        (dt, track, arm_id, symbol, sell_order_id, qty, net_pnl, net_pnl),
    )


def _insert_nav(
    conn: sqlite3.Connection, *, dt: str, track: str, arm_id: str, daily_return: float,
    quality: str = "CLEAN",
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, "
        "total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) "
        "VALUES (?, ?, ?, 100.0, 0.0, 100.0, ?, 0.0, 0.0, 0.0, ?, '', 'x')",
        (dt, track, arm_id, daily_return, quality),
    )


def _seed_rule_a_trades(db: Path) -> ShadowLedger:
    ledger = _seed_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        # rule_a: 5 closed trades: +10, +10, +10, -5, -5 => wins=3, net=20, PF=30/10=3.0
        for pnl in (10.0, 10.0, 10.0, -5.0, -5.0):
            _insert_order(conn, dt="2026-12-01", track="A", arm_id="A1", side="BUY", rule_id="rule_a", logic_type="momentum")
            sell_id = _insert_order(conn, dt="2026-12-02", track="A", arm_id="A1", side="SELL", rule_id="rule_a", logic_type="momentum")
            _insert_trade(conn, dt="2026-12-02", track="A", arm_id="A1", sell_order_id=sell_id, net_pnl=pnl)
    return ledger


def test_wave6_rule_id_scoreboard_math(tmp_path: Path) -> None:
    ledger = _seed_rule_a_trades(tmp_path / "shadow.db")
    sb = ledger.get_bot_rsi_scoreboard("A", "A1")
    rules = {r["rule_id"]: r for r in sb["rules"]}
    ra = rules["rule_a"]
    assert sb["gating"] is False
    assert ra["closed_trades"] == 5
    assert ra["win_rate"] == pytest.approx(0.6)
    assert ra["avg_net_pnl"] == pytest.approx(4.0)
    assert ra["total_net_pnl"] == pytest.approx(20.0)
    assert ra["profit_factor"] == pytest.approx(3.0)
    assert ra["sample_ready"] is True
    assert ra["logic_type"] == "momentum"


def test_wave6_rule_id_scoreboard_legacy_and_exit_fallback(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = _seed_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        # Legacy trade whose sell_order_id does not exist -> untagged.
        _insert_trade(conn, dt="2026-12-03", track="A", arm_id="A1", sell_order_id=999999, net_pnl=4.0)
        # Exit-order-only attribution: only SELL order carries rule_id.
        sell_only = _insert_order(conn, dt="2026-12-04", track="A", arm_id="A1", side="SELL", rule_id="rule_exit", logic_type="reversion")
        _insert_trade(conn, dt="2026-12-04", track="A", arm_id="A1", sell_order_id=sell_only, net_pnl=6.0)

    sb = ledger.get_bot_rsi_scoreboard("A", "A1")
    rules = {r["rule_id"]: r for r in sb["rules"]}
    assert rules["untagged"]["closed_trades"] == 1
    assert rules["untagged"]["sample_ready"] is False
    assert rules["rule_exit"]["closed_trades"] == 1
    assert rules["rule_exit"]["profit_factor"] is None


def _seed_playbook_evolution(db: Path) -> ShadowLedger:
    ledger = _seed_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS migrated_playbooks (track TEXT NOT NULL, arm_id TEXT NOT NULL, "
            "version INTEGER NOT NULL, content_md TEXT NOT NULL DEFAULT '', nav_at_update REAL, "
            "created_at TEXT NOT NULL, PRIMARY KEY (track, arm_id, version))"
        )
        conn.execute(
            "INSERT INTO migrated_playbooks (track, arm_id, version, content_md, created_at) "
            "VALUES ('A', 'A1', 1, 'v1', '2026-12-01T15:45:00+08:00')"
        )
        conn.execute(
            "INSERT INTO migrated_playbooks (track, arm_id, version, content_md, created_at) "
            "VALUES ('A', 'A1', 2, 'v2', '2026-12-03T15:45:00+08:00')"
        )
        _insert_nav(conn, dt="2026-12-01", track="A", arm_id="A1", daily_return=0.01)
        _insert_nav(conn, dt="2026-12-02", track="A", arm_id="A1", daily_return=-0.02)
        _insert_nav(conn, dt="2026-12-03", track="A", arm_id="A1", daily_return=0.03)
        _insert_nav(conn, dt="2026-12-04", track="A", arm_id="A1", daily_return=0.50, quality="DIRTY")
        _insert_nav(conn, dt="2026-12-01", track="A", arm_id="passive_null", daily_return=0.005)
        _insert_nav(conn, dt="2026-12-02", track="A", arm_id="passive_null", daily_return=0.005)
        _insert_nav(conn, dt="2026-12-03", track="A", arm_id="passive_null", daily_return=0.0)
        sell_id = _insert_order(conn, dt="2026-12-02", track="A", arm_id="A1", side="SELL", rule_id="r", logic_type="l")
        _insert_trade(conn, dt="2026-12-02", track="A", arm_id="A1", sell_order_id=sell_id, net_pnl=5.0)
    return ledger


def test_wave6_playbook_version_attribution_windows(tmp_path: Path) -> None:
    ledger = _seed_playbook_evolution(tmp_path / "shadow.db")
    sb = ledger.get_bot_rsi_scoreboard("A", "A1")
    v1, v2 = sb["playbook_evolution"][0], sb["playbook_evolution"][1]
    assert v1["active_days"] == 2
    assert v1["cum_return_during_version"] == pytest.approx(1.01 * 0.98 - 1.0, abs=1e-6)
    assert v1["excess_vs_passive_null"] == pytest.approx((1.01 * 0.98 - 1.0) - (1.005 * 1.005 - 1.0), abs=1e-6)
    assert v1["trades_count"] == 1
    assert v2["active_days"] == 1
    assert v2["cum_return_during_version"] == pytest.approx(0.03, abs=1e-6)
    assert v2["excess_vs_passive_null"] == pytest.approx(0.03, abs=1e-6)
    assert v2["trades_count"] == 0


def test_wave6_playbook_attribution_excludes_dirty_nav(tmp_path: Path) -> None:
    ledger = _seed_playbook_evolution(tmp_path / "shadow.db")
    sb = ledger.get_bot_rsi_scoreboard("A", "A1")
    # The 2026-12-04 DIRTY +50% row must not appear in either version window.
    assert sb["playbook_evolution"][-1]["cum_return_during_version"] == pytest.approx(0.03, abs=1e-6)
    assert sum(e["active_days"] for e in sb["playbook_evolution"]) == 3


def test_wave6_rsi_scoreboard_is_safe_on_empty_db(tmp_path: Path) -> None:
    ledger = ShadowLedger(tmp_path / "empty.db")
    sb = ledger.get_bot_rsi_scoreboard("A", "nobody")
    assert sb["rules"] == []
    assert sb["playbook_evolution"] == []
    assert sb["anti_playbook_lessons"] == []
    arena = ledger.get_arena_rsi_scoreboard()
    assert arena["arms"] == []
    assert arena["arena_rule_leaderboard"] == []


# ---------------------------------------------------------------------------------------
# 4. MCP RSI payload exposure + prompts
# ---------------------------------------------------------------------------------------

def test_wave6_mcp_trader_exposes_rsi_scoreboard(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        sell_id = _insert_order(conn, dt="2026-12-02", track="A", arm_id="A1", side="SELL", rule_id="breakout", logic_type="trend")
        _insert_trade(conn, dt="2026-12-02", track="A", arm_id="A1", sell_order_id=sell_id, net_pnl=12.0)

    perf = get_bot_performance(db, "A1")
    assert "rsi_scoreboard" in perf
    assert perf["rsi_scoreboard"]["gating"] is False
    assert perf["rsi_scoreboard"]["rules"][0]["rule_id"] == "breakout"
    assert get_performance(db, "A1")["rsi_scoreboard"]["rules"][0]["rule_id"] == "breakout"


def _find_arena_arm(rsi: Dict[str, Any], track: str, arm_id: str) -> Any:
    for arm in rsi["arms"]:
        if arm["track"] == track and arm["arm_id"] == arm_id:
            return arm
    return None


def test_wave6_mcp_refiner_postmortem_exposes_arena_rsi_scoreboard(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_arm(db)
    _seed_arm(db, track="B", arm_id="B1")
    with closing(sqlite3.connect(str(db))) as conn, conn:
        sell_a = _insert_order(conn, dt="2026-12-02", track="A", arm_id="A1", side="SELL", rule_id="r_mom", logic_type="trend")
        _insert_trade(conn, dt="2026-12-02", track="A", arm_id="A1", sell_order_id=sell_a, net_pnl=3.0)
        sell_b = _insert_order(conn, dt="2026-12-02", track="B", arm_id="B1", side="SELL", rule_id="r_sniper", logic_type="trend")
        _insert_trade(conn, dt="2026-12-02", track="B", arm_id="B1", sell_order_id=sell_b, net_pnl=8.0)

    pkg = get_postmortem_package(db, trade_date="2026-12-04", limit=10)
    rsi = pkg["rsi_scoreboard"]
    assert rsi["gating"] is False
    assert _find_arena_arm(rsi, "A", "A1") is not None
    assert _find_arena_arm(rsi, "B", "B1") is not None
    top = rsi["arena_rule_leaderboard"][0]
    assert top["rule_id"] == "r_sniper"
    assert top["total_net_pnl"] == pytest.approx(8.0)


def test_wave6_trader_prompt_guides_autonomous_rsi(tmp_path: Path) -> None:
    trader_prompt = build_bot_prompt(BOT_BY_ID["A1"], "postclose_1515", "2026-12-04", tmp_path / "shadow.db")
    needles = (
        "rsi_scoreboard", "playbook_evolution", "rule_id", "logic_type",
        "MAXIMUM trading autonomy", "herding", "get_bot_performance",
    )
    for needle in needles:
        assert needle in trader_prompt


def test_wave6_s1_prompt_guides_track_a_and_track_b_snipers(tmp_path: Path) -> None:
    s1_prompt = build_bot_prompt(BOT_BY_ID["S1"], "postclose_1545", "2026-12-04", tmp_path / "shadow.db")
    needles = ("rsi_scoreboard", "Track A", "Track B", "sniper", "5 RMB", "mcp_register_candidate_strategy")
    for needle in needles:
        assert needle in s1_prompt


# ---------------------------------------------------------------------------------------
# 5. Deep self-audit regression: attribution survives order-spec normalization
# ---------------------------------------------------------------------------------------

def test_wave6_research_order_spec_normalization_preserves_rule_attribution() -> None:
    from tapelock.research import _to_shadow_order_spec
    from tapelock.shadow import ShadowOrderSpec

    bars = {"sh.600030": {"close": 12.5, "trade_date": "2026-12-04"}}
    spec = ShadowOrderSpec(
        symbol="sh.600030", side="BUY", qty=100, order_type="CLOSING_AUCTION",
        expected_price=None, reason="r", invalidation_rule="inv", rule_id="breakout_v2", logic_type="trend",
    )
    resolved = _to_shadow_order_spec(spec, bars)
    assert resolved.expected_price is not None
    assert resolved.rule_id == "breakout_v2"
    assert resolved.logic_type == "trend"

    from_mapping = _to_shadow_order_spec(
        {
            "symbol": "sh.600030", "side": "SELL", "qty": 100, "order_type": "MARKET",
            "expected_price": 12.5, "reason": "r", "invalidation_rule": "inv",
            "rule_id": "exit_rule", "logic_type": "reversion",
        },
        bars,
    )
    assert from_mapping.rule_id == "exit_rule"
    assert from_mapping.logic_type == "reversion"
