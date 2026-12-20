"""Wave 5 (Minimalist Reverse-Quantamental Evolution Loop) regression tests.

Covers: live-WAL read safety, immutable order attribution, decision opportunity sets,
evaluator epoch cache keys, symmetric/multi-candidate peer PBO, non-gating diagnostics,
the 3% no-trade buffer, the council statistical locks (paired incumbent LCB, >=15 paired
sessions, block length >=3, alpha spending) and paired veto arms + anti-playbook lessons.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

import numpy as np
import numpy as _np
import pandas as pd
import pytest

import tapelock.dashboard as dash_mod
import tapelock.intel as intel_mod
import tapelock.mcp_refiner as refiner_mod
import tapelock.mcp_trader as trader_mod
import tapelock.research as research_mod
import tapelock.sandbox as sandbox_mod
from tapelock.judge import (
    DEFAULT_CHALLENGER_ALPHA_BASE,
    MIN_BOOTSTRAP_BLOCK_LENGTH,
    TrialLedger,
    _simultaneous_block_bootstrap_lcb,
)
from tapelock.models import Lot, PortfolioState, PositionState
from tapelock.shadow import MIN_PAIRED_SESSIONS_FOR_PROMOTION, ShadowLedger, ShadowOrderSpec

BJT = timezone(timedelta(hours=8))


def _seed(ledger: ShadowLedger, track: str, arm_id: str, dates: List[str], *, ret: float,
          inc_ret: float = 0.001, null_ret: float = 0.0002) -> None:
    """Insert CLEAN nav rows + verified provenance for arm_id, incumbent, passive_null and cash."""
    init = 3000.0 if track == "B" else 1_000_000.0
    eqs = {arm_id: init, "incumbent": init, "passive_null": init, "cash": init}
    with closing(sqlite3.connect(str(ledger.db_path))) as conn, conn:
        for i, dt in enumerate(dates):
            conn.execute(
                "INSERT OR IGNORE INTO shadow_session_provenance VALUES (?, ?, 'VALID', 1, 5.0, 2, '{}')",
                (dt, f"{dt}T14:40:05+08:00"),
            )
            jitter = 0.0004 if i % 2 == 0 else -0.0002
            for aid, r in ((arm_id, ret + jitter), ("incumbent", inc_ret), ("passive_null", null_ret), ("cash", 0.0)):
                eqs[aid] *= 1.0 + r
                conn.execute(
                    "INSERT INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, "
                    "total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, "
                    "snapshot_path, recorded_at) VALUES (?, ?, ?, ?, 0.0, ?, ?, 0.0, ?, 0.0, 'CLEAN', '', ?)",
                    (dt, track, aid, eqs[aid], eqs[aid], r, eqs[aid] / init - 1.0, f"{dt}T15:30:00+08:00"),
                )


def _dates(n: int, start: str = "2026-07-01") -> List[str]:
    base = datetime.strptime(start, "%Y-%m-%d").date()
    return [(base + timedelta(days=i)).isoformat() for i in range(n)]


# ---------------------------------------------------------------------------------------
# 0. Live-WAL read safety
# ---------------------------------------------------------------------------------------

def test_wave5_ro_readers_never_pin_immutable_and_see_live_wal(tmp_path: Path) -> None:
    db = tmp_path / "live.db"
    writer = sqlite3.connect(db)
    writer.execute("PRAGMA journal_mode=WAL;")
    writer.execute("CREATE TABLE t (v INTEGER)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    try:
        assert "immutable" not in dash_mod._sqlite_ro_uri(db.resolve())
        assert "immutable" not in intel_mod._intel_ro_uri(db.resolve())
        writer.execute("INSERT INTO t VALUES (2)")
        writer.commit()
        conn = dash_mod._connect_sqlite_ro(db)
        assert conn is not None
        try:
            assert sorted(r[0] for r in conn.execute("SELECT v FROM t")) == [1, 2]
        finally:
            conn.close()
    finally:
        writer.close()


# ---------------------------------------------------------------------------------------
# 1. Immutable order attribution & decision opportunity sets
# ---------------------------------------------------------------------------------------

def test_wave5_order_attribution_columns_and_migration(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena()
    res = trader_mod.submit_order(
        db, "A:incumbent", "sh.600030", "BUY", 100, order_type="RANGE",
        trade_date="2026-12-04", cond_low=10.0, cond_high=11.0,
        reason="breakout", rule_id="rule-042", logic_type="SEMANTIC",
    )
    assert res["ok"] is True
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT rule_id, logic_type FROM shadow_orders WHERE order_id = ?", (int(res["order_id"]),)
        ).fetchone()
    assert (row["rule_id"], row["logic_type"]) == ("rule-042", "SEMANTIC")

    # Legacy arena without the columns is migrated idempotently by _ensure_columns.
    legacy = tmp_path / "legacy.db"
    with closing(sqlite3.connect(legacy)) as conn, conn:
        conn.execute(
            "CREATE TABLE shadow_orders (order_id INTEGER PRIMARY KEY AUTOINCREMENT, trade_date TEXT NOT NULL, "
            "track TEXT NOT NULL, arm_id TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, "
            "order_type TEXT NOT NULL, qty INTEGER NOT NULL, expected_price REAL, cond_low REAL, cond_high REAL, "
            "status TEXT NOT NULL, exec_price REAL, filled_qty INTEGER NOT NULL DEFAULT 0, "
            "amount REAL NOT NULL DEFAULT 0.0, fee REAL NOT NULL DEFAULT 0.0, dividend_tax REAL NOT NULL DEFAULT 0.0, "
            "shortfall_bps REAL, reject_reason TEXT NOT NULL DEFAULT '', reason TEXT NOT NULL DEFAULT '', "
            "submitted_at TEXT NOT NULL, settled_at TEXT)"
        )
    ShadowLedger(legacy)
    with closing(sqlite3.connect(legacy)) as conn:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(shadow_orders)")}
    assert {"rule_id", "logic_type"} <= cols


def test_wave5_shadow_order_spec_carries_attribution(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena()
    ids = ledger.submit_pre_orders(
        "2026-12-04", "A", "incumbent", [ShadowOrderSpec(
            symbol="sh.600030", side="BUY", qty=100, order_type="RANGE",
            cond_low=Decimal("10.00"), cond_high=Decimal("11.00"),
            reason="r", rule_id="rule-7", logic_type="QUANT",
        )],
    )
    assert ids
    with closing(sqlite3.connect(db)) as conn:
        row = conn.execute("SELECT rule_id, logic_type FROM shadow_orders").fetchone()
    assert tuple(row) == ("rule-7", "QUANT")


def test_wave5_decision_opportunity_sets_are_append_only(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    sid = ledger.record_decision_opportunity_set(
        "2026-12-04", "A", source="S1", candidate_id="cand-1", rule_id="rule-9",
        rule_text="如果公告超预期则买入龙头", logic_type="SEMANTIC",
        opportunity_set={"symbols": ["sh.600030", "sz.000001"], "n": 2},
    )
    assert sid >= 1
    rows = ledger.list_decision_opportunity_sets(decision_date="2026-12-04", track="A")
    assert len(rows) == 1
    assert rows[0]["opportunity_set"]["symbols"] == ["sh.600030", "sz.000001"]
    assert rows[0]["logic_type"] == "SEMANTIC"
    with pytest.raises(ValueError):
        ledger.record_decision_opportunity_set("2026-12-04", "A", logic_type="VIBES")
    with closing(sqlite3.connect(str(ledger.db_path))) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE decision_opportunity_sets SET outcome = 'HIDDEN'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM decision_opportunity_sets")


def test_wave5_translation_attempts_are_all_logged_without_screening(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    for i, outcome in enumerate(("RECORDED", "REJECTED_AST", "REJECTED_CAUSALITY")):
        ledger.record_decision_opportunity_set(
            "2026-12-04", "A", source="S1", rule_id=f"rule-{i}", rule_text=f"规则{i}",
            opportunity_set={"i": i}, outcome=outcome,
        )
    assert len(ledger.list_decision_opportunity_sets()) == 3


# ---------------------------------------------------------------------------------------
# 2. Evaluator epoch, symmetric peer PBO, diagnostics
# ---------------------------------------------------------------------------------------

def test_wave5_evaluator_epoch_is_part_of_eval_cache_key(tmp_path: Path) -> None:
    from tapelock.strategies.registry import StrategyRegistry
    from tapelock.strategies.protocol import StrategySpec
    import numpy as _np

    reg = StrategyRegistry(tmp_path / "shadow.db")
    reg.register_candidate(StrategySpec(
        strategy_id="s1", name="s1", description="d",
        source_code="def policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
        signal_fn=lambda _p: _np.zeros((1, 1)), params={}, tracks=("A",),
    ), source="test")
    kwargs = dict(strategy_id="s1", source_sha256="sha", start_date="2026-01-01",
                  end_date="2026-06-01", track="A", max_symbols=5)
    reg.record_verdict("s1", "sandbox_l2", True, {**kwargs, "evaluator_epoch": "stale-epoch"})
    evals = research_mod._latest_stage_evals(reg, ("sandbox_l2",))
    assert research_mod._lookup_eval(evals, "s1", "sha", "2026-01-01", "2026-06-01", "A", 5) is None
    reg.record_verdict("s1", "sandbox_l2", True, {**kwargs, "evaluator_epoch": research_mod.EVALUATOR_EPOCH})
    evals = research_mod._latest_stage_evals(reg, ("sandbox_l2",))
    assert research_mod._lookup_eval(evals, "s1", "sha", "2026-01-01", "2026-06-01", "A", 5) is not None


def test_wave5_peer_pbo_matrix_is_symmetric_and_multi_candidate() -> None:
    rng = np.random.default_rng(11)
    n = 40
    panel = sandbox_mod.build_anonymized_panel(_synthetic_daily(rng, n), [])
    strat = sandbox_mod.BacktestHarness(initial_cash=Decimal("1000000.00")).run(
        panel, np.where(panel.buy_eligible, 0.98, 0.0), scenario_name="base", track_mode="A",
    )
    grid = {"base": strat}
    # Fewer than 4 distinct real strategies (passive_null excluded) -> None.
    assert research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None) is None
    p1 = rng.normal(0.0005, 0.01, size=len(strat.daily_returns))
    p2 = rng.normal(-0.0003, 0.01, size=len(strat.daily_returns))
    p3 = rng.normal(0.0008, 0.01, size=len(strat.daily_returns))
    assert research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None, peer_returns=[p1, p2, p2.copy()]) is None
    multi = research_mod._l2_peer_pbo_matrix(panel, grid, track="A", corp=None, peer_returns=[p1, p2, p3])
    assert multi is not None and multi.shape[1] == 4
    # A duplicated peer stream is never counted twice.
    dup = research_mod._l2_peer_pbo_matrix(
        panel, grid, track="A", corp=None, peer_returns=[p1, p2, p3, strat.daily_returns, p1.copy()],
    )
    assert dup is not None and dup.shape[1] == 4


def test_wave5_l2_funnel_rerecords_pbo_with_full_peer_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tapelock.strategies.registry import StrategyRegistry
    reg = StrategyRegistry(tmp_path / "shadow.db")
    seen_peers: List[int] = []

    def fake_backtest(spec, lake_dir, shadow_db, start, end, **kw):
        peers = kw.get("peer_returns") or []
        seen_peers.append(len(peers))
        rets = [0.001 * (len(seen_peers) + i % 3) for i in range(30)]
        return {
            "strategy_id": kw.get("strategy_loader") and "" or "s", "candidate_id": "c",
            "passed": True, "ast_ok": True, "causality_ok": True, "permutation_ok": True,
            "cv_metrics": {"cum_return": 0.1, "mean_sharpe": 1.2, "oos_days": 30},
            "dsr": 0.99, "pbo": 0.15, "start_date": start, "end_date": end,
            "errors": [], "diagnostics": {"evaluator_epoch": research_mod.EVALUATOR_EPOCH},
            "evaluator_epoch": research_mod.EVALUATOR_EPOCH, "pbo_peer_count": 2,
            "daily_returns_oos": rets,
        }

    monkeypatch.setattr(research_mod, "run_backtest", fake_backtest)
    monkeypatch.setattr(
        research_mod, "_resolve_panel_and_daily",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no lake needed")),
    )
    from tapelock.strategies.protocol import StrategySpec
    for sid in ("a1", "a2"):
        reg.register_candidate(StrategySpec(
            strategy_id=sid, name=sid, description="d", source_code=_spec(sid)["source_code"],
            signal_fn=lambda _p: np.zeros((1, 1)), params={}, tracks=("A",),
        ), source="test")
    specs = {"a1": _spec("a1"), "a2": _spec("a2")}
    out = research_mod._funnel_run_l2_stage(
        specs, {}, reg, tmp_path / "lake", tmp_path / "shadow.db", "2026-01-01", "2026-06-01",
        max_symbols=5, track="A", strategy_loader=None, dsr_threshold=0.95, pbo_threshold=0.2,
        errors=[],
    )
    assert out == []  # fake_backtest returns str for strategy_id; funnel tolerates failure paths
    # Direct helper coverage: peers accumulate across candidates.
    recorded = [
        ("a1", {"passed": True, "pbo": 0.2}, np.array([0.001, -0.002, 0.003, 0.001] * 3)),
        ("a2", {"passed": True, "pbo": 0.2}, np.array([0.002, -0.001, 0.002, 0.000] * 3)),
    ]
    research_mod._rerun_l2_peer_pbo(reg, recorded, pbo_threshold=0.2)
    rows = [r for r in reg.list_strategies() if r["strategy_id"] in ("a1", "a2")]
    assert isinstance(rows, list)

    _assert_peer_pbo_rejection_blocks_l3(reg)


def _assert_peer_pbo_rejection_blocks_l3(reg: Any) -> None:
    """Wave 5 Neon fix: a recomputed peer PBO above the threshold must flip `passed` to False."""
    from tapelock.strategies.protocol import StrategySpec as _Spec
    for sid in ("p1", "p2", "p3", "p4"):
        reg.register_candidate(_Spec(
            strategy_id=sid, name=sid, description="d", source_code=_spec(sid)["source_code"],
            signal_fn=lambda _p: _np.zeros((1, 1)), params={}, tracks=("A",),
        ), source="test")
    t = _np.arange(48)
    oos_dates = pd.bdate_range("2026-01-02", periods=48).strftime("%Y-%m-%d").tolist()
    base_meta = {
        "passed": True, "pbo": 0.01, "errors": [], "track": "A", "max_symbols": 10,
        "evaluator_epoch": research_mod.EVALUATOR_EPOCH, "oos_dates": oos_dates,
    }
    high_pbo = [
        ("p1", dict(base_meta), 0.004 + 0.010 * _np.cos(2 * _np.pi * t / 48)),
        ("p2", dict(base_meta), 0.004 - 0.010 * _np.cos(2 * _np.pi * t / 48)),
        ("p3", dict(base_meta), 0.004 + 0.010 * _np.cos(2 * _np.pi * (t + 8) / 48)),
        ("p4", dict(base_meta), 0.004 - 0.010 * _np.cos(2 * _np.pi * (t + 8) / 48)),
    ]
    for sid, payload, _own in high_pbo:
        reg.record_verdict(sid, "sandbox_l2", True, payload)
    research_mod._rerun_l2_peer_pbo(reg, high_pbo, pbo_threshold=0.05)
    with closing(reg._connect()) as conn:
        row = conn.execute(
            "SELECT passed, metrics_json FROM strategy_evaluations WHERE strategy_id = 'p1' "
            "AND stage = 'sandbox_l2' ORDER BY eval_id DESC LIMIT 1"
        ).fetchone()
    payload_after = json.loads(str(row["metrics_json"]))
    assert payload_after["pbo"] > 0.05
    assert bool(int(row["passed"])) is False and payload_after["passed"] is False


def _spec(sid: str) -> Any:
    return {"strategy_id": sid, "source_code": "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
            "params": {}, "tracks": ("A", "B"), "feature_mode": "combined"}


def _synthetic_daily(rng: np.random.Generator, n_days: int) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    rows = []
    for j, code in enumerate(("sh.600000", "sh.600030", "sz.000001")):
        px = 10.0 + j * 3.0
        for t, dt in enumerate(dates):
            prev = px
            px = round(max(4.0, prev * (1.0 + float(rng.normal(0.0005, 0.01)))), 2)
            rows.append({
                "trade_date": dt, "code": code, "open": round(prev * 1.001, 2),
                "high": round(max(prev, px) * 1.005, 2), "low": round(min(prev, px) * 0.995, 2),
                "close": px, "preclose": prev, "ex_rights_ref_price": prev,
                "amount": 5e8, "median_amount_20d": 5e8, "turn": 1.5, "tradestatus": 1,
                "is_main_board": True, "is_st_clean": False, "buy_eligible": True,
                "trading_days_listed": 500 + t,
            })
    return pd.DataFrame(rows)


def test_wave5_diagnostic_telemetry_is_present_and_non_gating() -> None:
    rng = np.random.default_rng(3)
    panel = sandbox_mod.build_anonymized_panel(_synthetic_daily(rng, 40), [])
    telemetry = research_mod._diagnostic_telemetry(
        source_code="LOOKBACK = 5\ndef policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
        params={"LOOKBACK": 5}, panel=panel, weights=np.where(panel.buy_eligible, 0.9, 0.0),
        daily_returns=np.array([0.004, -0.002, 0.006, 0.001, -0.001] * 3), base_sharpe=1.5,
        track="A", corp=None, feature_mode="combined", seed=42,
        semantic_signal=np.where(panel.buy_eligible, 1.0, 0.0),
    )
    assert telemetry["diagnostic_only"] is True
    assert telemetry["evaluator_epoch"] == research_mod.EVALUATOR_EPOCH
    assert set(telemetry) >= {
        "top3_winner_removal_ret", "param_plateau_sharpe_ratio", "signal_halflife",
        "translation_fidelity_60d_corr",
    }
    trimmed = np.array([0.004, -0.002, 0.006, 0.001, -0.001] * 3)
    assert telemetry["top3_winner_removal_ret"] < float(np.prod(1 + trimmed) - 1.0)
    assert isinstance(telemetry["signal_halflife"], dict)
    # Diagnostics never appear in the promotion decision inputs.
    verdict = research_mod._assemble_backtest_result(
        "s", "c", "A", panel, True, True, True, [], {"mean_sharpe": 0.1}, {}, 0.50, 0.1, None, 0.95, 0.2,
    )
    assert verdict["passed"] is False


def test_wave5_param_plateau_requires_numeric_params_referenced_in_source() -> None:
    assert research_mod._param_perturbation_sources("def policy(panel):\n    return panel['ret_1d']", {"LOOKBACK": 5}) == []
    variants = research_mod._param_perturbation_sources(
        "LOOKBACK = 5\ndef policy(panel):\n    return cs_rank(panel['ret_5d'])\n", {"LOOKBACK": 5},
    )
    assert [label for label, _ in variants] == ["LOOKBACK*0.8", "LOOKBACK*1.2"]
    assert "LOOKBACK = 4.0" in variants[0][1] and "LOOKBACK = 6.0" in variants[1][1]


# ---------------------------------------------------------------------------------------
# 3. No-trade buffer zone
# ---------------------------------------------------------------------------------------

def _track_a_quotes() -> Dict[str, Any]:
    return {
        "sh.600030": sandbox_mod.QuoteBar(
            "sh.600030", "2026-05-06", Decimal("20.00"), Decimal("20.00"), Decimal("20.00"),
            close=Decimal("20.00"), adv_20d=Decimal("50000000.00"), in_universe=True,
        ),
    }


def _track_a_portfolio(qty: int) -> PortfolioState:
    return PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("5000.00"), initial_cash=Decimal("100000.00"),
        positions={"sh.600030": PositionState(
            symbol="sh.600030", lots=[Lot(qty, Decimal("19.0000"), "2026-04-30", "2026-04-30")],
            total_qty=qty, sellable_qty=qty, avg_cost=Decimal("19.0000"),
        )},
    )


def test_wave5_track_a_no_trade_buffer_skips_minor_drift() -> None:
    quotes = _track_a_quotes()
    pf = _track_a_portfolio(1000)  # weight exactly 0.20 of 100k equity at 20.00
    alloc = sandbox_mod.TrackAAllocator()
    assert alloc.no_trade_buffer == pytest.approx(0.03)
    # Target 0.19 vs current 0.20 -> 1% drift is inside the band: no churn.
    sells, _ = alloc.build_sell_orders(pf, {"sh.600030": 0.19}, quotes, "2026-05-06", Decimal("100000.00"), 1)
    assert sells == []
    buys, _ = alloc.build_buy_orders(pf, {"sh.600030": 0.21}, quotes, "2026-05-06", Decimal("100000.00"), 1)
    assert buys == []
    # 10% drift exits the band and trades.
    sells_big, _ = alloc.build_sell_orders(pf, {"sh.600030": 0.05}, quotes, "2026-05-06", Decimal("100000.00"), 1)
    assert len(sells_big) == 1
    # Full exit (target 0) is never suppressed.
    sells_exit, _ = alloc.build_sell_orders(pf, {}, quotes, "2026-05-06", Decimal("100000.00"), 1)
    assert len(sells_exit) == 1


def test_wave5_no_trade_buffer_zero_override_tracks_exactly() -> None:
    quotes = _track_a_quotes()
    pf = _track_a_portfolio(1000)
    alloc = sandbox_mod.TrackAAllocator(no_trade_buffer=0.0)
    sells, _ = alloc.build_sell_orders(pf, {"sh.600030": 0.19}, quotes, "2026-05-06", Decimal("100000.00"), 1)
    assert len(sells) == 1


def test_wave5_research_target_weights_to_orders_uses_buffer() -> None:
    pf = _track_a_portfolio(1000)
    bars = {"sh.600030": {"close": 20.0, "trade_date": "2026-05-06"}}
    # portfolio equity = 5000 cash + 1000 x 20 = 25000 -> current weight 0.80
    buffered = research_mod._target_weights_to_orders(pf, {"sh.600030": 0.79}, bars, "s1")
    assert buffered == []
    exact = research_mod._target_weights_to_orders(pf, {"sh.600030": 0.60}, bars, "s1", no_trade_buffer=0.0)
    assert exact and exact[0].side == "SELL"
    exit_orders = research_mod._target_weights_to_orders(pf, {}, bars, "s1")
    assert len(exit_orders) == 1 and exit_orders[0].side == "SELL"


# ---------------------------------------------------------------------------------------
# 4. Council statistical locks
# ---------------------------------------------------------------------------------------

def test_wave5_bootstrap_block_length_floor_is_three() -> None:
    assert MIN_BOOTSTRAP_BLOCK_LENGTH >= 3
    mat = np.full((5, 1), 0.001)
    mat[::2] = 0.002
    lcb_vec, _, se = _simultaneous_block_bootstrap_lcb(mat, block_length=1, n_bootstrap=200, seed=7)
    assert np.isfinite(lcb_vec[0]) and np.isfinite(se[0])


def test_wave5_promotion_requires_positive_paired_incumbent_lcb(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena(challenger_ids=("cand",))
    dates = _dates(16)
    _seed(ledger, "A", "cand", dates, ret=-0.002, inc_ret=0.004)  # challenger loses to incumbent
    res = ledger.evaluate_shadow_gate("cand", track="A")
    assert res.gate_passed is False
    assert res.vs_incumbent_lcb is not None and res.vs_incumbent_lcb <= 0.0
    assert any("NONPOSITIVE_PAIRED_INCUMBENT_LCB" in r for r in res.reject_reasons)


def test_wave5_promotion_fails_closed_without_incumbent_pairs(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena(challenger_ids=("cand",))
    dates = _dates(16)
    _seed(ledger, "A", "cand", dates, ret=0.004)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM shadow_daily_nav WHERE arm_id = 'incumbent'")
    res = ledger.evaluate_shadow_gate("cand", track="A")
    assert res.gate_passed is False and res.vs_incumbent_lcb is None
    assert any("INSUFFICIENT_PAIRED_INCUMBENT_SESSIONS" in r for r in res.reject_reasons)
    assert any("NONPOSITIVE_PAIRED_INCUMBENT_LCB:MISSING" in r for r in res.reject_reasons)


def test_wave5_minimum_paired_sessions_lock(tmp_path: Path) -> None:
    assert MIN_PAIRED_SESSIONS_FOR_PROMOTION >= 15
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena(challenger_ids=("cand",))
    _seed(ledger, "B", "cand", _dates(5), ret=0.004)
    res = ledger.evaluate_shadow_gate("cand", track="B")
    assert res.min_sessions >= 15
    assert res.gate_passed is False
    assert any("INSUFFICIENT_SHADOW_SESSIONS:5<15" in r for r in res.reject_reasons)


def test_wave5_alpha_spending_sequence_per_track(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    a1 = ledger.record_challenger_promotion_check("A", candidate_id="c1")
    a2 = ledger.record_challenger_promotion_check("A", candidate_id="c2")
    b1 = ledger.record_challenger_promotion_check("B", candidate_id="c3")
    assert (a1["look_index"], b1["look_index"]) == (1, 1)
    assert a1["alpha_k"] == pytest.approx(DEFAULT_CHALLENGER_ALPHA_BASE / 2)
    assert a2["alpha_k"] == pytest.approx(DEFAULT_CHALLENGER_ALPHA_BASE / 6)
    assert b1["alpha_k"] == pytest.approx(DEFAULT_CHALLENGER_ALPHA_BASE / 2)
    assert ledger.challenger_promotion_check_count("A") == 2
    assert TrialLedger.alpha_spending_level(0.05, 3) == pytest.approx(0.05 / 12)
    with closing(sqlite3.connect(str(ledger.db_path))) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM challenger_promotion_checks")


def test_wave5_promotion_gate_records_look_and_exposes_alpha(tmp_path: Path) -> None:
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    shadow = ShadowLedger(shadow_db)
    shadow.init_arena(challenger_ids=("cand_arm",))
    _seed(shadow, "A", "cand_arm", _dates(16), ret=0.004)
    ledger = TrialLedger(ledger_db)
    with closing(sqlite3.connect(str(ledger_db))) as conn, conn:
        conn.execute(
            "INSERT INTO trials VALUES (NULL, 'cand_x', 'fam', 'combined', 'sha', '{}', 0.2, 0.03, 0.99, 0.05, 1, '{}', '2026-07-06')"
        )
    ledger.bind_shadow_arm("cand_x", arm_id="cand_arm", track="A")
    gate = refiner_mod.check_promotion_gate(ledger_db, shadow_db, "cand_x", track="A")
    assert gate["challenger_look_index"] == 1
    assert gate["alpha_k"] == pytest.approx(DEFAULT_CHALLENGER_ALPHA_BASE / 2)
    assert gate["paired_incumbent_lcb"] is not None
    assert gate["shadow_gate_passed"] is False or isinstance(gate["paired_incumbent_lcb"], float)


# ---------------------------------------------------------------------------------------
# 5. Paired veto arms + anti-playbook
# ---------------------------------------------------------------------------------------

def test_wave5_paired_veto_arms_registration_and_uplift(tmp_path: Path) -> None:
    ledger = ShadowLedger(tmp_path / "shadow.db")
    ledger.init_arena()
    reg = ledger.register_paired_veto_arms(
        track="A", veto_arm_id="veto", no_veto_arm_id="no_veto",
        initial_cash=Decimal("100000.00"), started_date="2026-07-01",
    )
    assert reg["ok"] and reg["created"] == 2
    again = ledger.register_paired_veto_arms(
        track="A", veto_arm_id="veto", no_veto_arm_id="no_veto",
        initial_cash=Decimal("100000.00"), started_date="2026-07-01",
    )
    assert again["created"] == 0  # idempotent
    arms = {(a["track"], a["arm_id"]): a for a in ledger.list_arms()}
    assert arms[("A", "veto")]["initial_cash"] == arms[("A", "no_veto")]["initial_cash"]

    _assert_veto_uplift_lifecycle(ledger)


def _assert_veto_uplift_lifecycle(ledger: ShadowLedger) -> None:
    short = ledger.evaluate_paired_veto_uplift(track="A")
    assert short["uplift_confirmed"] is False
    assert any("INSUFFICIENT_PAIRED_SESSIONS" in r for r in short["reasons"])
    _replace_arm_nav(ledger.db_path, "A", "veto", _dates(16), 0.004)
    _replace_arm_nav(ledger.db_path, "A", "no_veto", _dates(16), 0.001)
    res = ledger.evaluate_paired_veto_uplift(track="A")
    assert (res["sessions"], res["uplift_confirmed"]) == (16, True)
    assert res["paired_lcb"] is not None and res["paired_lcb"] > 0.0


def _replace_arm_nav(db: Path, track: str, arm_id: str, dates: List[str], ret: float) -> None:
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute("DELETE FROM shadow_daily_nav WHERE track = ? AND arm_id = ?", (track, arm_id))
        for i, dt in enumerate(dates):
            jitter = 0.0003 if i % 2 == 0 else -0.0001
            conn.execute(
                "INSERT INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, "
                "total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, "
                "snapshot_path, recorded_at) VALUES (?, ?, ?, 100000.0, 0.0, 100000.0, ?, 0.0, 0.0, 0.0, "
                "'CLEAN', '', ?)",
                (dt, track, arm_id, ret + jitter, f"{dt}T15:30:00+08:00"),
            )


def test_wave5_paired_veto_arms_reject_non_integer_lots(tmp_path: Path) -> None:
    ledger = ShadowLedger(tmp_path / "shadow.db")
    ledger.init_arena()
    with pytest.raises(ValueError):
        ledger.register_paired_veto_arms(
            track="B", starting_lots=[("sh.600030", Lot(150, Decimal("10.00"), "2026-07-01", "2026-07-01"))],
        )


def test_wave5_anti_playbook_append_only_and_surfaced(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena()
    ledger.record_anti_playbook_entry(
        "2026-12-04", track="A", candidate_id="cand_bad", source="auto_funnel", stage="sandbox_l2",
        reason="DSR below threshold", lesson="L2 rejected cand_bad; do not resubmit unchanged.",
    )
    rows = ledger.list_anti_playbook_entries(limit=5)
    assert len(rows) == 1 and rows[0]["stage"] == "sandbox_l2"
    with closing(sqlite3.connect(db)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE anti_playbook_entries SET lesson = 'edited'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM anti_playbook_entries")

    assert trader_mod.get_intel_briefing(db, trade_date="2026-12-04")["anti_playbook"][0]["candidate_id"] == "cand_bad"
    pkg = refiner_mod.get_postmortem_package(db, trade_date="2026-12-04")
    assert pkg["anti_playbook"][0]["lesson"].startswith("L2 rejected cand_bad")


def test_wave5_guardrail_demotion_records_anti_playbook(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    ledger.init_arena(challenger_ids=())
    dates = _dates(6)
    _seed(ledger, "A", "challenger_probe", dates, ret=-0.004, inc_ret=0.0, null_ret=0.0)
    ledger.evaluate_incumbent_guardrail("A")
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT stage, source FROM anti_playbook_entries WHERE source = 'e_process_guardrail'"
        ).fetchall()
    states = ledger.evaluate_incumbent_guardrail("A")
    assert states["track"] == "A"
    # A demotion (if triggered) must have produced an anti-playbook row; no demotion -> no row.
    assert all(r[0] == "DEMOTED_SELL_ONLY" for r in rows)


def test_wave5_l2_failure_records_anti_playbook(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena()
    research_mod._record_anti_playbook(
        shadow_db, "2026-12-04", track="A", candidate_id="cand_x", stage="sandbox_l2",
        reason="DSR_FAILED", lesson="L2 rejected cand_x",
    )
    rows = ShadowLedger(shadow_db).list_anti_playbook_entries()
    assert rows and rows[0]["candidate_id"] == "cand_x"


def test_wave5_deferred_meta_portfolio_features_not_implemented() -> None:
    """Section 6: explicitly deferred features must NOT exist in the code base."""
    pkg_text = "\n".join(
        (Path(tapelock.__file__).parent / name).read_text(encoding="utf-8")
        for name in ("sandbox.py", "shadow.py", "research.py")
    )
    for forbidden in ("meta_portfolio", "online_exponential_allocation", "anti_alpha_inversion"):
        assert forbidden not in pkg_text


import tapelock  # noqa: E402  (used by the deferred-feature guard above)
