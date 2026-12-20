"""Comprehensive unit and integration tests for TapeLock Promotion Architecture v2."""

from __future__ import annotations

from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from tapelock.action_card import build_1440_action_card
from tapelock.dashboard import DashboardState, _compact_client_state, build_dashboard_html, load_dashboard_state
from tapelock.engine import Lot, PortfolioState, PositionState
from tapelock.judge import (
    CohortAlreadyConsumedError,
    CohortSealError,
    JudgeVerdict,
    TrialLedger,
    _collect_reject_reasons,
    _simultaneous_block_bootstrap_lcb,
    compute_incumbent_e_process,
    evaluate_candidate,
)
from tapelock.sandbox import (
    ALL_FEATURE_NAMES,
    TRACK_A_DEFAULT_CAPITAL,
    AnonymizedPanel,
    AnonymizedPanelRunner,
    check_asset_permutation_invariance,
    check_prefix_causality,
    default_capital_for_track,
    run_regime_stress_replays,
)
from tapelock.scheduler import DailyScheduler, SchedulerConfig
from tapelock.shadow import ShadowLedger


def _quote(sym: str, dt: str, price: float, prev_close: float, *, ts: str = "") -> dict:
    return {
        "symbol": sym,
        "trade_date": dt,
        "price": str(price),
        "prev_close": str(prev_close),
        "open": str(prev_close),
        "high": str(max(price, prev_close)),
        "low": str(min(price, prev_close)),
        "volume": "5000000",
        "amount": str(5000000 * price),
        "beijing_ts": ts or f"{dt}T14:40:00+08:00",
    }


def _seed_prov_and_nav_row(
    conn: sqlite3.Connection, track: str, arm_id: str, dt: str, idx: int, init_cash: float, eqs: dict[str, float],
    chall_ret: float, null_ret: float, provenance_valid: bool, is_last: bool,
) -> None:
    if not provenance_valid and is_last:
        conn.execute(
            "INSERT OR REPLACE INTO shadow_session_provenance "
            "(trade_date, captured_at, provenance_status, provenance_valid, max_quote_age_sec, checked_count) "
            "VALUES (?, ?, 'POST_CLOSE_SUBSTITUTION', 0, 120.0, 2)",
            (dt, f"{dt}T15:05:00+08:00"),
        )
    else:
        conn.execute(
            "INSERT OR IGNORE INTO shadow_session_provenance "
            "(trade_date, captured_at, provenance_status, provenance_valid, max_quote_age_sec, checked_count) "
            "VALUES (?, ?, 'OK_1440_WINDOW', 1, 5.0, 2)",
            (dt, f"{dt}T14:40:05+08:00"),
        )
    jitter = 0.0007 if idx % 2 == 0 else -0.0003
    rets = {arm_id: chall_ret + jitter, "passive_null": null_ret, "cash": 0.0, "incumbent": 0.0003}
    for aid, r in rets.items():
        eqs[aid] *= 1.0 + r
        conn.execute(
            "INSERT OR REPLACE INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, total_equity, "
            "daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) "
            "VALUES (?, ?, ?, ?, 0.0, ?, ?, 0.0, ?, 0.0, 'CLEAN', '', ?)",
            (dt, track, aid, eqs[aid], eqs[aid], r, eqs[aid] / init_cash - 1.0, f"{dt}T15:00:00+08:00"),
        )


def _seed_round_trips(
    conn: sqlite3.Connection, track: str, arm_id: str, dates: list[str], n_rt: int, buy_px: float, sell_px: float,
) -> None:
    for rt_i in range(n_rt):
        ed, xd = dates[min(rt_i * 2, len(dates) - 2)], dates[min(rt_i * 2 + 1, len(dates) - 1)]
        sym = "sh.600030" if rt_i % 2 == 0 else "sz.000001"
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, "
            "status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) "
            "VALUES (?, ?, ?, ?, 'BUY', 'MARKET', 100, ?, 'FILLED', ?, 100, ?, 1.0, 0.0, 1.0, 'rt_buy', ?, ?)",
            (ed, track, arm_id, sym, buy_px, buy_px, 100 * buy_px, f"{ed}T14:40:00+08:00", f"{ed}T14:40:01+08:00"),
        )
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, "
            "status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) "
            "VALUES (?, ?, ?, ?, 'SELL', 'MARKET', 100, ?, 'FILLED', ?, 100, ?, 1.0, 0.0, 1.0, 'rt_sell', ?, ?)",
            (xd, track, arm_id, sym, sell_px, sell_px, 100 * sell_px, f"{xd}T14:40:00+08:00", f"{xd}T14:40:01+08:00"),
        )
        sell_oid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, "
            "entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) "
            "VALUES (?, ?, ?, ?, ?, 100, ?, ?, ?, 2.0, 0.0, ?)",
            (xd, track, arm_id, sym, sell_oid, buy_px, sell_px, 100 * (sell_px - buy_px), 100 * (sell_px - buy_px) - 2.0),
        )


def _seed_track_arm(
    shadow_db: Path, track: str, arm_id: str, dates: list[str], chall_ret: float, null_ret: float,
    *, buy_price: float = 20.0, sell_price: float = 21.0, n_round_trips: int = 1, provenance_valid: bool = True,
) -> None:
    init_c = 3000.0 if track == "B" else 1_000_000.0
    ShadowLedger(shadow_db).init_arena(challenger_ids=(arm_id,), track_a_cash=Decimal("1000000.00"), track_b_cash=Decimal("3000.00"))
    eqs = {arm_id: init_c, "passive_null": init_c, "cash": init_c, "incumbent": init_c}
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for idx, dt in enumerate(dates):
            _seed_prov_and_nav_row(conn, track, arm_id, dt, idx, init_c, eqs, chall_ret, null_ret, provenance_valid, idx == len(dates) - 1)
        _seed_round_trips(conn, track, arm_id, dates, n_round_trips, buy_price, sell_price)


def test_pbo_0486_strictly_rejected() -> None:
    reasons = _collect_reject_reasons(
        j_pi=0.03, min_dsr=0.99, dsr_threshold=0.95, leak_list=(), const_list=(), pbo_val=0.486, pbo_threshold=0.20,
    )
    assert any("PBO=0.4860 > threshold=0.2000" in r for r in reasons)

    rets = np.full(64, 0.004) + np.where(np.arange(64) % 2 == 0, 0.001, -0.0005)
    flip_peers = np.column_stack([
        np.tile([0.02] * 8 + [-0.02] * 8, 4),
        np.tile([-0.02] * 8 + [0.02] * 8, 4),
        np.tile([0.01] * 8 + [-0.01] * 8, 4),
        np.tile([-0.01] * 8 + [0.01] * 8, 4),
    ])
    v2 = evaluate_candidate(
        {"base": rets}, {"base": np.zeros(64)}, candidate_id="high_pbo_cand",
        strategy_family="overfit_fam", feature_mode="combined", peer_returns_matrix=flip_peers, n_trials=1,
    )
    assert v2.pbo is not None and v2.pbo > 0.20
    assert v2.promoted is False
    assert any("PBO=" in r for r in v2.reject_reasons)


def test_short_series_block_bootstrap_lcb_strictly_conservative() -> None:
    for n in (5, 10):
        series = np.asarray([0.012 if i % 2 == 0 else -0.004 for i in range(n)], dtype=np.float64)[:, None]
        lcb, mean, se = _simultaneous_block_bootstrap_lcb(series, block_length=10, n_bootstrap=600, seed=42)
        assert float(se[0]) > 0.0
        assert float(lcb[0]) < float(mean[0])


def _consume_test_cohort(ledger: TrialLedger, cohort_id: str) -> Dict[str, object]:
    v1 = JudgeVerdict("cand_1", "fam", "combined", 0.02, 0.98, 1.8, 0.08, 1, True, {}, {})
    v2 = JudgeVerdict("cand_2", "fam", "combined", -0.01, 0.40, -0.3, 0.50, 1, False, {}, {})
    return ledger.consume_cohort(cohort_id, lambda _info: {("cand_1", "A", "hash_1"): v1, ("cand_2", "B", "hash_2"): v2})


def _assert_cohort_seal_rejects(ledger: TrialLedger, lb_dates: list[str]) -> None:
    specs_4 = [{"candidate_id": f"c{i}", "track": "A", "policy_hash": f"h{i}"} for i in range(4)]
    with pytest.raises(CohortSealError, match="Cohort must freeze 1..3"):
        ledger.seal_cohort("too_many", specs_4, lb_dates)


def _assert_cohort_receipt_and_no_reuse(ledger: TrialLedger, cohort_id: str, out: Dict[str, object]) -> None:
    receipt = ledger.has_sealed_cohort_pass("cand_1", "A", "hash_1")
    assert receipt is not None
    assert receipt["cohort_id"] == cohort_id
    assert ledger.has_sealed_cohort_pass("cand_2", "B", "hash_2") is None
    assert ledger.has_sealed_cohort_pass("cand_1", "A", "other_hash") is None
    assert out["cohort_id"] == cohort_id
    with pytest.raises(CohortAlreadyConsumedError):
        ledger.consume_cohort(cohort_id, lambda _info: {})


def test_cohort_seal_single_consume_alpha_split_and_no_bypass(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "cohort.db")
    lb_dates = [f"2026-{(i // 28) + 4:02d}-{(i % 28) + 1:02d}" for i in range(60)]
    _assert_cohort_seal_rejects(ledger, lb_dates)
    seal = ledger.seal_cohort(
        "cohort_01",
        [{"candidate_id": "cand_1", "track": "A", "policy_hash": "hash_1"}, {"candidate_id": "cand_2", "track": "B", "policy_hash": "hash_2"}],
        lb_dates,
    )
    assert (seal["cohort_alpha"], seal["candidate_alpha"]) == pytest.approx((0.025, 0.0125))
    with pytest.raises(CohortAlreadyConsumedError):
        ledger.seal_cohort("cohort_overlap", [{"candidate_id": "renamed_cand", "track": "A", "policy_hash": "hash_x"}], lb_dates)
    out = _consume_test_cohort(ledger, "cohort_01")
    _assert_cohort_receipt_and_no_reuse(ledger, "cohort_01", out)


def _build_dev_panel() -> AnonymizedPanel:
    dates = ("2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08")
    codes = ("sh.600030", "sz.000001", "sz.000002")
    t_len, n_len = len(dates), len(codes)
    tensor = np.zeros((t_len, n_len, len(ALL_FEATURE_NAMES)), dtype=np.float64)
    idx_grid = np.arange(n_len)[None, :] + 1.0 + 0.2 * np.arange(t_len)[:, None]
    tensor[:, :, ALL_FEATURE_NAMES.index("ret_5d")] = 0.01 * idx_grid
    closes = 10.0 + 0.2 * np.arange(t_len)[:, None] + np.arange(n_len)[None, :]
    return AnonymizedPanel(
        trade_dates=dates, codes=codes, feature_names=ALL_FEATURE_NAMES, tensor=tensor,
        buy_eligible=np.ones((t_len, n_len), dtype=bool), close_prices=closes, open_prices=closes.copy(),
        high_prices=closes * 1.01, low_prices=closes * 0.99, preclose_prices=closes * 0.995,
        ex_rights_ref_prices=closes * 0.995, amounts=np.full_like(closes, 1e8), median_amount_20d=np.full_like(closes, 1e8),
        is_suspended=np.zeros((t_len, n_len), dtype=bool), is_st=np.zeros((t_len, n_len), dtype=bool),
        trading_day_index=np.full((t_len, n_len), 300, dtype=np.int64),
    )


def test_sandbox_track_capital_prefix_causality_perm_and_regimes() -> None:
    assert default_capital_for_track("B") == Decimal("3000.00")
    assert default_capital_for_track("A") == TRACK_A_DEFAULT_CAPITAL == Decimal("1000000.00")
    assert default_capital_for_track("A", Decimal("40000.00")) == Decimal("40000.00")
    panel = _build_dev_panel()
    runner = AnonymizedPanelRunner(seed=42)
    causal_src = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    assert check_prefix_causality(runner, causal_src, panel)[0] is True
    assert check_asset_permutation_invariance(runner, causal_src, panel)[0] is True
    regimes = run_regime_stress_replays(runner, panel, causal_src, track_mode="B", min_window_days=5)
    assert regimes["2024_microcap_shock"]["days"] == 6


def test_stage2_per_track_execution_parity_and_stale_provenance_extension(tmp_path: Path) -> None:
    # Wave 5 lock: >= 15 independent paired sessions are required before any promotion decision.
    b_dates = [f"2026-07-{d:02d}" for d in range(1, 17)]
    b_pass_db = tmp_path / "b_pass.db"
    _seed_track_arm(b_pass_db, "B", "b_cand", b_dates, 0.005, 0.0001, buy_price=12.0, sell_price=12.6, n_round_trips=1)
    res_b = ShadowLedger(b_pass_db).evaluate_shadow_gate("b_cand", track="B")
    assert (res_b.gate_passed, res_b.min_sessions, res_b.round_trips_completed) == (True, 15, 1)

    b_cap_db = tmp_path / "b_cap.db"
    _seed_track_arm(b_cap_db, "B", "b_cand", b_dates, 0.005, 0.0001, buy_price=32.0, sell_price=33.0, n_round_trips=1)
    res_b_cap = ShadowLedger(b_cap_db).evaluate_shadow_gate("b_cand", track="B")
    assert res_b_cap.gate_passed is False and any("TRACK_B_ENTRY_PRICE_CAP_EXCEEDED" in r for r in res_b_cap.reject_reasons)

    a_dates = [f"2026-07-{d:02d}" for d in range(1, 17)]
    a_stale_db = tmp_path / "a_stale.db"
    _seed_track_arm(a_stale_db, "A", "a_cand", a_dates, 0.004, 0.0001, n_round_trips=2, provenance_valid=False)
    res_a_stale = ShadowLedger(a_stale_db).evaluate_shadow_gate("a_cand", track="A")
    assert (res_a_stale.gate_passed, res_a_stale.provenance_failures) == (False, 1)

    a_pass_db = tmp_path / "a_pass.db"
    _seed_track_arm(a_pass_db, "A", "a_cand", a_dates, 0.004, 0.0001, n_round_trips=2, provenance_valid=True)
    res_a_pass = ShadowLedger(a_pass_db).evaluate_shadow_gate("a_cand", track="A")
    assert (res_a_pass.gate_passed, res_a_pass.min_sessions, res_a_pass.distinct_entry_sessions) == (True, 15, 2)


def test_stage2_rejects_realized_exit_date_mismatch(tmp_path: Path) -> None:  # CHANGED
    shadow_db = tmp_path / "b_exit_date_mismatch.db"
    dates = [f"2026-07-{day:02d}" for day in range(6, 11)]
    _seed_track_arm(shadow_db, "B", "b_cand", dates, 0.005, 0.0001, n_round_trips=0)
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        _seed_round_trips(conn, "B", "b_cand", [dates[0], dates[-1]], 1, 12.0, 12.6)
        conn.execute("UPDATE shadow_realized_trades SET trade_date = ?", (dates[1],))

    result = ShadowLedger(shadow_db).evaluate_shadow_gate("b_cand", track="B")
    assert (result.sessions_completed, result.gate_passed, result.round_trips_completed) == (5, False, 0)
    assert any("ROUND_TRIP_EXIT_DATE_MISMATCH:sh.600030:2026-07-07!=2026-07-10" in reason for reason in result.reject_reasons)


def test_adaptive_weekly_budget_and_unified_eod_manual_gate(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    lake_dir.mkdir(parents=True)
    with closing(sqlite3.connect(str(lake_dir / "ingest_checkpoint.sqlite"))) as c_lk, c_lk:
        c_lk.execute("CREATE TABLE lake_meta (key TEXT PRIMARY KEY, value TEXT)")
        c_lk.execute("INSERT INTO lake_meta VALUES ('last_daily_date', '2026-07-06')")
    ledger_db, shadow_db, out_dir = tmp_path / "trials.db", tmp_path / "shadow.db", tmp_path / "out"
    ShadowLedger(shadow_db).init_arena()
    sched = DailyScheduler(
        SchedulerConfig(
            ledger_db=ledger_db, shadow_db=shadow_db, lake_dir=lake_dir,
            output_dir=out_dir, snapshot_dir=tmp_path / "snap", dashboard_output=tmp_path / "dash.html",
        )
    )
    ledger = TrialLedger(ledger_db)
    with closing(sqlite3.connect(str(ledger_db))) as conn, conn:
        for i in range(5):
            conn.execute(
                "INSERT INTO trials VALUES (NULL, ?, 'fam', 'combined', ?, '{}', 0.1, 0.01, 0.96, 0.1, 1, '{}', '2026-07-05')",
                (f"hist_{i}", f"h_{i}"),
            )

    eod = sched.run_eod_promotion_check(
        "2026-07-06",
        candidates=[
            {"bot_id": "A_1", "track": "A", "source_code": "p1", "dev_uplift_lcb": 0.01},
            {"bot_id": "A_1", "track": "A", "source_code": "p2", "dev_uplift_lcb": 0.01},
            {"bot_id": "A_1", "track": "A", "source_code": "p3", "dev_uplift_lcb": 0.01},
        ],
    )
    assert eod["budget"]["A"]["budget_mode"] == "bootstrap"
    assert (eod["reserved_count"], eod["queued_count"]) == (2, 1)

    ledger.record_incumbent_state("A", "incumbent", "cand_live", "ACTIVE")
    manual_ok = sched.request_l3_trial(bot_id="A_2", track="A", playbook_hash="manual_p1", trade_date="2026-07-07", dev_uplift_lcb=0.02)
    manual_over = sched.request_l3_trial(bot_id="A_3", track="A", playbook_hash="manual_p2", trade_date="2026-07-07", dev_uplift_lcb=0.02)
    assert manual_ok["reserved"] is True
    assert manual_over["queued"] is True and "WEEKLY_GLOBAL_CAP_REACHED" in manual_over["reason"]
    assert ledger.get_weekly_budget_status(has_active_incumbent=True, trade_date="2026-07-07")["cumulative_n_trials"] == 5


def _seed_degraded_incumbent_shadow(shadow_db: Path) -> None:
    sh = ShadowLedger(shadow_db)
    sh.init_arena(challenger_ids=("cand_a",))
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for i in range(1, 66):
            dt = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
            for arm, eq, r, cum in (("incumbent", 500000, -0.049, -0.2), ("passive_null", 1000000, 0.002, 0.05), ("cash", 1000000, 0.0, 0.0)):
                conn.execute(
                    "INSERT INTO shadow_daily_nav VALUES (?, 'A', ?, ?, 0, ?, ?, 0, ?, 0, 'CLEAN', '', ?)",
                    (dt, arm, eq, eq, r, cum, f"{dt}T15:00:00+08:00"),
                )


def _build_demoted_pf_and_quotes() -> tuple[PortfolioState, PortfolioState, dict]:
    pf_a = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("50000.00"), initial_cash=Decimal("1000000.00"),
        positions={
            "sh.600030": PositionState("sh.600030", [Lot(250, Decimal("20.0000"), "2026-06-01", "2026-06-01")], 250, 250, Decimal("20.0000")),
            "sz.000001": PositionState("sz.000001", [Lot(300, Decimal("10.0000"), "2026-07-06", "2026-07-07")], 300, 0, Decimal("10.0000")),
            "sz.000002": PositionState("sz.000002", [Lot(400, Decimal("12.0000"), "2026-06-01", "2026-06-01")], 400, 400, Decimal("12.0000")),
        },
    )
    pf_b = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    quotes = {
        "sh.600030": _quote("sh.600030", "2026-07-06", 24.00, 24.00),
        "sz.000001": _quote("sz.000001", "2026-07-06", 10.50, 10.50),
        "sz.000002": _quote("sz.000002", "2026-07-06", 10.80, 12.00),
    }
    return pf_a, pf_b, quotes


def _assert_demoted_unwind_card(card: object) -> None:
    notes_joined = "\n".join(card.notes)
    assert card.buy_steps == []
    assert [(s["code_6"], s["shares"]) for s in card.sell_steps] == [("600030", 250)]
    assert "T+1 锁定" in notes_joined
    assert "跌停封死" in notes_joined


def test_e_process_guardrail_triggers_demoted_sell_only_orders(tmp_path: Path) -> None:
    report = compute_incumbent_e_process([-0.049] * 65, [0.002] * 65, d=1, k=1, alpha=0.01)
    assert report.demote is True
    assert "vs_cash" in report.triggered_streams

    shadow_db, trial_db = tmp_path / "sh.db", tmp_path / "tr.db"
    _seed_degraded_incumbent_shadow(shadow_db)
    g = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A", ledger_db=trial_db)
    assert (g["demote"], g["state"]) == (True, "DEMOTED_SELL_ONLY")
    assert TrialLedger(trial_db).get_incumbent_state("A")["state"] == "DEMOTED_SELL_ONLY"

    pf_a, pf_b, quotes = _build_demoted_pf_and_quotes()
    card = build_1440_action_card("2026-07-06", quotes, pf_a, pf_b, {"target_weights": {"sh.600030": 0.9}, "candidate_id": "any"}, ledger_db=trial_db, shadow_db=shadow_db)
    _assert_demoted_unwind_card(card)


def test_dashboard_live_position_pct_standby_card_hero_all_and_full_n_trials(tmp_path: Path) -> None:
    trial_db, shadow_db = tmp_path / "trials.db", tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("cand_1",))
    TrialLedger(trial_db)
    with closing(sqlite3.connect(str(trial_db))) as conn, conn:
        for i in range(135):
            conn.execute(
                "INSERT INTO trials VALUES (NULL, ?, 'fam', 'combined', ?, '{}', 0.1, 0.01, 0.96, 0.1, 1, '{}', '2026-07-06')",
                (f"t_{i}", f"ph_{i}"),
            )
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute("INSERT INTO shadow_daily_nav VALUES ('2026-07-05', 'A', 'incumbent', 900000.0, 0.0, 900000.0, 0.0, 0.0, 0.0, 0.0, 'CLEAN', '', '2026-07-05T15:00:00+08:00')")
        conn.execute("INSERT INTO shadow_daily_nav VALUES ('2026-07-06', 'A', 'incumbent', 500000.0, 500000.0, 1000000.0, 0.01, 0.01, 0.01, 0.0, 'CLEAN', '', '2026-07-06T15:00:00+08:00')")
        conn.execute("UPDATE shadow_arms SET cash_balance = '500000.00' WHERE track = 'A' AND arm_id = 'incumbent'")
        conn.execute("INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) VALUES ('A', 'incumbent', 'sh.600030', 20000, '25.0000', '2026-07-06', '2026-07-07', '0.00')")
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) "
            "VALUES ('2026-07-06', 'A', 'incumbent', 'sh.600030', 'BUY', 'MARKET', 20000, 25.0, 'FILLED', 25.0, 20000, 500000.0, 50.0, 0.0, 0.0, 'fill', '2026-07-06T14:40:00+08:00', '2026-07-06T14:40:01+08:00')"
        )

    state: DashboardState = load_dashboard_state(trade_date="2026-07-06", ledger_db=trial_db, shadow_db=shadow_db)
    assert state.trial_ledger["n_trials"] == 135
    assert state.shadow_summary["tracks"]["A"]["incumbent"]["position_pct"] == pytest.approx(50.0, abs=0.2)
    html = build_dashboard_html(state)
    for token in ("当前无调仓信号 · 保持现有持仓", "下次触发窗口", "最近动态", 'data-hero-focus="ALL"', "hero-legend-all", "135"):
        assert token in html
    compact = _compact_client_state(state)
    assert "A:incumbent" in compact["shadow_summary"]["arm_progress"] and compact["trial_ledger"]["n_trials"] == 135


def _setup_track_a_only_ledger(trial_db: Path, shadow_db: Path) -> None:
    a_dates = [f"2026-07-{d:02d}" for d in range(1, 17)]
    _seed_track_arm(shadow_db, "A", "a_arm", a_dates, 0.004, 0.0001, n_round_trips=2)
    ledger = TrialLedger(trial_db)
    with closing(sqlite3.connect(str(trial_db))) as conn, conn:
        conn.execute("INSERT INTO trials VALUES (NULL, 'cand_a', 'fam', 'combined', 'ha', '{}', 0.2, 0.03, 0.99, 0.05, 1, '{}', '2026-07-06')")
    lb = [f"2026-{(i // 28) + 4:02d}-{(i % 28) + 1:02d}" for i in range(60)]
    ledger.seal_cohort("c_b1", [{"candidate_id": "cand_a", "track": "A", "policy_hash": "ha"}], lb)
    v_ok = JudgeVerdict("cand_a", "fam", "combined", 0.03, 0.99, 2.0, 0.05, 1, True, {}, {})
    ledger.consume_cohort("c_b1", lambda _info: {("cand_a", "A", "ha"): v_ok})
    ledger.bind_shadow_arm("cand_a", arm_id="a_arm", track="A")


def test_blocker1_track_b_fails_closed_without_explicit_passing_receipt(tmp_path: Path) -> None:
    trial_db, shadow_db = tmp_path / "b1_trials.db", tmp_path / "b1_shadow.db"
    _setup_track_a_only_ledger(trial_db, shadow_db)
    pf_a = PortfolioState("A:incumbent", Decimal("500000.00"), Decimal("1000000.00"))
    pf_b = PortfolioState("B:incumbent", Decimal("3000.00"), Decimal("3000.00"))
    quotes = {"sz.000002": _quote("sz.000002", "2026-07-06", 12.00, 11.90)}
    card = build_1440_action_card(
        "2026-07-06", quotes, pf_a, pf_b,
        {"target_weights": {"sz.000002": 0.90}, "lcb_gross_h": 0.05, "candidate_id": "cand_a"},
        ledger_db=trial_db, shadow_db=shadow_db,
    )
    a_buys = [b for b in card.buy_steps if b["track"] == "A"]
    b_buys = [b for b in card.buy_steps if b["track"] == "B"]
    assert a_buys
    assert b_buys == []
    assert card.track_b_check["idle"] is True
    assert "TRACK_B" in card.track_b_check["reason"]


def test_blocker2_legacy_evaluate_lockbox_blocks_consumed_cohort_overlap(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "b2.db")
    lb_dates = [f"2026-{(i // 28) + 4:02d}-{(i % 28) + 1:02d}" for i in range(60)]
    ledger.seal_cohort("c_b2", [{"candidate_id": "c1", "track": "A", "policy_hash": "h1"}], lb_dates)
    ledger.consume_cohort("c_b2", lambda _i: {("c1", "A", "h1"): JudgeVerdict("c1", "f1", "combined", 0.02, 0.98, 1.8, 0.05, 1, True, {}, {})})

    called = False

    def _never_run() -> JudgeVerdict:
        nonlocal called
        called = True
        return JudgeVerdict("fresh", "fresh_fam", "combined", 0.02, 0.98, 1.8, 0.05, 1, True, {}, {})

    with pytest.raises(CohortAlreadyConsumedError):
        ledger.evaluate_lockbox(
            strategy_family="fresh_fam", candidate_id="fresh_cid", lockbox_dates=lb_dates, eval_fn=_never_run,
        )
    assert called is False


def _seed_b_skip_rt_db(b_skip_db: Path, b_dates: list[str]) -> None:
    _seed_track_arm(b_skip_db, "B", "b_arm", b_dates, 0.005, 0.0001, buy_price=12.0, sell_price=12.6, n_round_trips=0)
    with closing(sqlite3.connect(str(b_skip_db))) as conn, conn:
        conn.execute("INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) VALUES ('2026-07-01', 'B', 'b_arm', 'sz.000002', 'BUY', 'MARKET', 100, 12.0, 'FILLED', 12.0, 100, 1200.0, 1.0, 0.0, 0.5, 'b', '2026-07-01T14:40:00+08:00', '2026-07-01T14:40:01+08:00')")
        conn.execute("INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) VALUES ('2026-07-05', 'B', 'b_arm', 'sz.000002', 'SELL', 'MARKET', 100, 12.6, 'FILLED', 12.6, 100, 1260.0, 1.0, 0.0, 0.5, 's', '2026-07-05T14:40:00+08:00', '2026-07-05T14:40:01+08:00')")
        s_oid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute("INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) VALUES ('2026-07-05', 'B', 'b_arm', 'sz.000002', ?, 100, 12.0, 12.6, 60.0, 2.0, 0.0, 58.0)", (s_oid,))


def test_blocker3_stage2_missing_provenance_capture_ts_and_rt_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timedelta, timezone
    from tapelock.shadow import _evaluate_quotes_provenance

    no_prov_db = tmp_path / "b3_noprov.db"
    b_dates = [f"2026-07-0{d}" for d in range(1, 6)]
    _seed_track_arm(no_prov_db, "B", "b_arm", b_dates, 0.005, 0.0001, buy_price=12.0, sell_price=12.6, n_round_trips=1)
    with closing(sqlite3.connect(str(no_prov_db))) as conn, conn:
        conn.execute("DELETE FROM shadow_session_provenance")
    res_no_prov = ShadowLedger(no_prov_db).evaluate_shadow_gate("b_arm", track="B")
    assert (res_no_prov.gate_passed, res_no_prov.sessions_completed, res_no_prov.provenance_failures) == (False, 0, 5)

    monkeypatch.setattr("tapelock.shadow._now_iso_bjt", lambda: "2026-07-06T19:52:00+08:00")
    prov = _evaluate_quotes_provenance({"sh.600030": _quote("sh.600030", "2026-07-06", 20.0, 20.0, ts="2026-07-06T14:42:00+08:00")}, "2026-07-06")
    assert (prov["provenance_valid"], prov["provenance_status"]) == (False, "POST_CLOSE_SUBSTITUTION")

    cfg = SchedulerConfig(
        shadow_db=tmp_path / "b3_sched_sh.db", ledger_db=tmp_path / "b3_sched_tr.db",
        snapshot_dir=tmp_path / "snap", output_dir=tmp_path / "out", dashboard_output=tmp_path / "dash.html",
        now_fn=lambda: datetime(2026, 7, 6, 14, 41, 10, tzinfo=timezone(timedelta(hours=8))),
        quote_fetcher=lambda _s: {"sh.600030": _quote("sh.600030", "2026-07-06", 20.0, 20.0, ts="2026-07-06T14:41:00+08:00")},
    )
    DailyScheduler(cfg).run_action_1440("2026-07-06")
    assert "VERIFIED_1440" in Path(tmp_path / "snap" / "2026-07-06.json").read_text(encoding="utf-8")

    b_skip_db = tmp_path / "b3_skip.db"
    long_dates = [f"2026-07-{d:02d}" for d in range(1, 17)]
    _seed_b_skip_rt_db(b_skip_db, long_dates)
    res_skip = ShadowLedger(b_skip_db).evaluate_shadow_gate("b_arm", track="B")
    # Wave 4 removed the blanket 1-day Track B hold ban: a round trip is validated by the
    # price cap, fee parity and slippage envelope instead of a T-1 restriction.
    assert res_skip.gate_passed is True
    assert "TRACK_B_EXIT_NOT_NEXT_ELIGIBLE_SESSION" not in "\n".join(res_skip.reject_reasons)


def _setup_b4_scheduler(tmp_path: Path, hour_box: list[int]) -> tuple[TrialLedger, DailyScheduler, Path]:
    from datetime import datetime, timedelta, timezone
    bjt = timezone(timedelta(hours=8))
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "sh.db", tmp_path / "tr.db"
    lake_dir.mkdir(parents=True)
    with closing(sqlite3.connect(str(lake_dir / "ingest_checkpoint.sqlite"))) as c_lk, c_lk:
        c_lk.execute("CREATE TABLE lake_meta (key TEXT PRIMARY KEY, value TEXT)")
        c_lk.execute("INSERT INTO lake_meta VALUES ('last_daily_date', '2026-07-06')")
    dates = [f"2026-07-{d:02d}" for d in range(1, 7)]
    _seed_track_arm(shadow_db, "B", "b_cand", dates, 0.01, 0.0001, n_round_trips=1)
    sched = DailyScheduler(SchedulerConfig(
        shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir,
        output_dir=tmp_path / "out", snapshot_dir=tmp_path / "snap", dashboard_output=tmp_path / "dash.html",
        now_fn=lambda: datetime(2026, 7, 6, hour_box[0], 5, 0, tzinfo=bjt),
    ))
    return TrialLedger(ledger_db), sched, shadow_db


def test_blocker4_global_cap3_default_provider_and_pre_1830_gate(tmp_path: Path) -> None:
    hour_box = [18]  # 18:05 before 18:30
    ledger, sched, _ = _setup_b4_scheduler(tmp_path, hour_box)
    # 18:05 must NOT mark eod_promotion_1830 DONE
    early = sched.run_step("eod_promotion_1830", trade_date="2026-07-06")
    assert (early["skipped"], early["reason"]) == (True, "BEFORE_1830_WINDOW")

    # Active Track A Incumbent caps global ISO-week reservations at 3 even for Track B
    ledger.record_incumbent_state("A", "incumbent", "live_a", "ACTIVE")
    for idx in range(3):
        r = ledger.reserve_weekly_trial(f"a_{idx}", "A", f"h_{idx}", trade_date="2026-07-06")
        assert r["reserved"] is True
    r_b = ledger.reserve_weekly_trial("b_1", "B", "h_b", trade_date="2026-07-06")
    assert r_b["queued"] is True
    assert "WEEKLY_GLOBAL_CAP_REACHED:3/3" in r_b["reason"]

    # After 18:30 (19:05), default candidate provider discovers shadow_db candidates cleanly
    hour_box[0] = 19
    late = sched.run_step("eod_promotion_1830", trade_date="2026-07-06")
    assert late["candidates_checked"] >= 1
    assert late["budget"]["B"]["global_cap"] == 3
    assert "eod-promotion" in Path("scripts/run_daily_tick.ps1").read_text(encoding="utf-8")
    assert "TapeLock_EOD_Promotion" in Path("scripts/install_windows_scheduler.ps1").read_text(encoding="utf-8")


def test_blocker5_e_process_changepoint_scan_and_daily_cost_agg(tmp_path: Path) -> None:
    shadow_db, trial_db = tmp_path / "b5_sh.db", tmp_path / "b5_tr.db"
    sh = ShadowLedger(shadow_db)
    sh.init_arena()
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for i in range(335):
            y = 2025 + (i // 336)
            m = ((i // 28) % 12) + 1
            d = (i % 28) + 1
            dt = f"{y}-{m:02d}-{d:02d}"
            r_inc = 0.005 if i < 160 else -0.049
            conn.execute("INSERT INTO shadow_daily_nav VALUES (?, 'A', 'incumbent', 500000, 0, 500000, ?, 0, 0, 0, 'CLEAN', '', ?)", (dt, r_inc, f"{dt}T15:00:00+08:00"))
            conn.execute("INSERT INTO shadow_daily_nav VALUES (?, 'A', 'passive_null', 1000000, 0, 1000000, 0.001, 0, 0, 0, 'CLEAN', '', ?)", (dt, f"{dt}T15:00:00+08:00"))
            conn.execute("INSERT INTO shadow_daily_nav VALUES (?, 'A', 'cash', 1000000, 0, 1000000, 0.0, 0, 0, 0, 'CLEAN', '', ?)", (dt, f"{dt}T15:00:00+08:00"))
        # 10 fills on ONE day must aggregate to n_obs == 1 daily adverse-cost observation
        for _ in range(10):
            conn.execute("INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) VALUES ('2025-01-02', 'A', 'incumbent', 'sh.600030', 'BUY', 'MARKET', 100, 20.0, 'FILLED', 20.1, 100, 2010.0, 1.0, 0.0, 45.0, 'slip', '2025-01-02T14:40:00+08:00', '2025-01-02T14:40:01+08:00')")
    res = sh.evaluate_incumbent_guardrail("A", ledger_db=trial_db)
    assert (res["demote"], res["state"]) == (True, "DEMOTED_SELL_ONLY")
    assert res["e_values"]["excess_adverse_cost"]["max_e_value"] > 0.0


def test_blocker6_dashboard_requires_provenance_and_parity(tmp_path: Path) -> None:
    trial_db, shadow_db = tmp_path / "b6_tr.db", tmp_path / "b6_sh.db"
    TrialLedger(trial_db)
    ShadowLedger(shadow_db).init_arena(challenger_ids=("cand_1",))
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute("DROP TABLE IF EXISTS shadow_session_provenance")
        for d in range(1, 7):
            dt = f"2026-07-0{d}"
            conn.execute("INSERT INTO shadow_daily_nav VALUES (?, 'A', 'incumbent', 1000000, 0, 1000000, 0.002, 0, 0.01, 0, 'CLEAN', '', ?)", (dt, f"{dt}T15:00:00+08:00"))
            conn.execute("INSERT INTO shadow_daily_nav VALUES (?, 'B', 'incumbent', 3000, 0, 3000, 0.002, 0, 0.01, 0, 'CLEAN', '', ?)", (dt, f"{dt}T15:00:00+08:00"))
        conn.execute("INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) VALUES ('2026-07-02', 'A', 'incumbent', 'sh.600030', 999, 100, 20.0, 21.0, 100.0, 2.0, 0.0, 98.0)")
    state = load_dashboard_state(trade_date="2026-07-06", ledger_db=trial_db, shadow_db=shadow_db)
    assert state.shadow_summary["track_gates"]["A"]["sessions"] == 0
    assert state.shadow_summary["track_gates"]["B"]["sessions"] == 0
    assert state.shadow_summary["track_gates"]["A"]["round_trips"] == 0
    html = build_dashboard_html(state)
    assert "0/10" in html
    assert "0/5" in html
