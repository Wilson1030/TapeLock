"""Wave-1 PED v6.0 remediation regression tests for all 13 verified P0 blockers.

Each test locks the exact failure mode that was reported so a regression is caught
immediately: live settlement/arena/corporate actions, strategy-to-order execution and
TrialLedger unification, backtest/lockbox market physics, and guardrail integrity.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import sqlite3
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pytest

from tapelock.judge import (
    TrialLedger,
    _simultaneous_block_bootstrap_lcb,
    compute_incumbent_e_process,
    evaluate_candidate,
    e_process_threshold,
)
from tapelock.models import Lot, PortfolioState, PositionState
from tapelock.research import (
    _target_weights_to_orders,
    load_panel_corp_actions,
    _passive_null_weights_for_panel,
    run_auto_funnel,
    _load_lake_tables,
    load_pit_panel,
)
from tapelock.sandbox import BacktestHarness
from tapelock.scheduler import DailyScheduler, SchedulerConfig
from tapelock.shadow import (
    PROVENANCE_KIND_EOD_CLOSE,
    LiveQuote,
    ShadowLedger,
    ShadowOrderSpec,
    load_1440_snapshot,
)
from tapelock.universe import prepare_pit_daily_panel

BJT = timezone(timedelta(hours=8))


def _quote(sym: str, dt: str, px: float, *, ts: str | None = None) -> LiveQuote:
    _, c6 = sym.split(".", 1)
    p = Decimal(f"{px:.2f}")
    return LiveQuote(
        symbol=sym, code_6=c6, name="test", price=p, prev_close=p, open=p, high=p, low=p,
        volume=Decimal("5000000"), amount=Decimal("100000000.00"),
        is_suspended=False, is_st=False,
        beijing_ts=ts or f"{dt}T14:40:00+08:00", trade_date=dt,
    )


def _trading_dates(start: str, n_days: int) -> List[str]:
    d = date.fromisoformat(start)
    out: List[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# Cluster 1 — M-P0-2: migrated_bot arms settle daily; WAIT/PENDING expiry
# ---------------------------------------------------------------------------


def _seed_migrated_arm_arena(db_path) -> ShadowLedger:
    """Arena with only a migrated_bot arm + core arms, exactly like a post-migration shadow.db."""
    ledger = ShadowLedger(db_path)
    ledger.init_arena(started_date="2026-12-01")
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, "
            "total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES ('A', 'legacy_bot', 'migrated_bot', '100000.00', '100000.00', '100000.00', '0.00', '0.00', '2026-12-01', '2026-12-01')"
        )
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'legacy_bot', 'sh.600030', 1000, '20.0000', '2026-11-20', '2026-11-20', '0.00')"
        )
        conn.execute(
            "CREATE TABLE migrated_bots (track TEXT, arm_id TEXT, status TEXT, PRIMARY KEY (track, arm_id))"
        )
        conn.execute("INSERT INTO migrated_bots VALUES ('A', 'legacy_bot', 'ACTIVE')")
    return ledger


def test_migrated_bot_without_local_fills_settles_daily(tmp_path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = _seed_migrated_arm_arena(db_path)
    summary = ledger.run_shadow_session(
        "2026-12-02",
        {"sh.600030": _quote("sh.600030", "2026-12-02", 21.00)},
        snapshot_dir=tmp_path / "snaps",
        captured_at_bjt="2026-12-02T14:42:00+08:00",
    )
    assert summary.nav_by_track_arm[("A", "legacy_bot")] == pytest.approx(100000.0 + 1000 * 21.0)

    # Second session settles again (the old mirror-skip froze every migrated arm forever).
    summary2 = ledger.run_shadow_session(
        "2026-12-03",
        {"sh.600030": _quote("sh.600030", "2026-12-03", 22.00)},
        snapshot_dir=tmp_path / "snaps",
        captured_at_bjt="2026-12-03T14:42:00+08:00",
    )
    assert summary2.nav_by_track_arm[("A", "legacy_bot")] == pytest.approx(100000.0 + 1000 * 22.0)
    with closing(sqlite3.connect(str(db_path))) as conn:
        days = [r[0] for r in conn.execute(
            "SELECT trade_date FROM shadow_daily_nav WHERE arm_id = 'legacy_bot' ORDER BY trade_date"
        ).fetchall()]
    assert days == ["2026-12-02", "2026-12-03"]


def test_dormant_migrated_bot_is_still_skipped(tmp_path) -> None:
    db_path = tmp_path / "shadow.db"
    _seed_migrated_arm_arena(db_path)
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute("UPDATE migrated_bots SET status = 'RETIRED' WHERE arm_id = 'legacy_bot'")
    ledger = ShadowLedger(db_path)
    summary = ledger.run_shadow_session(
        "2026-12-02",
        {"sh.600030": _quote("sh.600030", "2026-12-02", 21.00)},
        snapshot_dir=tmp_path / "snaps",
        captured_at_bjt="2026-12-02T14:42:00+08:00",
    )
    assert ("A", "legacy_bot") not in summary.nav_by_track_arm


def test_untriggered_wait_and_stale_pending_orders_expire(tmp_path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    ledger.init_arena(started_date="2026-12-01")
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        # A stale PENDING carried over from an earlier session
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, "
            "status, reason, submitted_at) VALUES ('2026-12-01', 'A', 'incumbent', 'sh.600030', 'BUY', 'MARKET', "
            "100, 25.0, 'PENDING', 'carry', '2026-12-01T14:40:00+08:00')"
        )
    summary = ledger.run_shadow_session(
        "2026-12-02",
        {"sh.600030": _quote("sh.600030", "2026-12-02", 25.00)},
        orders_by_arm={("A", "incumbent"): [
            # CLOSING_AUCTION cannot trigger on a 14:40 snapshot quote -> WAIT must expire at EOD
            ShadowOrderSpec("sh.600030", "BUY", 200, order_type="CLOSING_AUCTION", expected_price=Decimal("25.00")),
        ]},
        snapshot_dir=tmp_path / "snaps",
        captured_at_bjt="2026-12-02T14:42:00+08:00",
    )
    assert summary.fills_count == 0
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = {
            r[0]: (r[1], r[2]) for r in conn.execute(
                "SELECT trade_date, status, reject_reason FROM shadow_orders WHERE arm_id = 'incumbent'"
            ).fetchall()
        }
    assert rows["2026-12-01"][0] == "EXPIRED"
    assert "STALE_PENDING_EXPIRED" in rows["2026-12-01"][1]
    assert rows["2026-12-02"][0] == "EXPIRED"
    assert "EOD_UNTRIGGERED" in rows["2026-12-02"][1]


# ---------------------------------------------------------------------------
# Cluster 1 — B-P0-1: core arm seeding, honest paired-session screening, fail-closed LCB
# ---------------------------------------------------------------------------


def test_ensure_core_arms_seeds_missing_core_arms_when_arena_non_empty(tmp_path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, "
            "total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES ('A', 'legacy_bot', 'migrated_bot', '100000.00', '100000.00', '100000.00', '0.00', '0.00', NULL, '2026-12-01')"
        )
    assert ledger.list_arms()  # non-empty, so init_arena() would never run
    created = ledger.ensure_core_arms(started_date="2026-12-02")
    assert sorted(created) == [("A", "cash"), ("A", "incumbent"), ("A", "passive_null"), ("B", "cash"), ("B", "incumbent"), ("B", "passive_null")]
    arms = {(a["track"], a["arm_id"]): a for a in ledger.list_arms()}
    assert float(arms[("A", "incumbent")]["initial_equity"]) == pytest.approx(100000.0)
    assert float(arms[("A", "cash")]["initial_cash"]) == pytest.approx(100000.0)
    # Idempotent
    assert ledger.ensure_core_arms(started_date="2026-12-03") == []


def test_eod_screen_distinguishes_missing_paired_sessions_from_zero_lcb(tmp_path) -> None:
    sched = DailyScheduler(SchedulerConfig(shadow_db=tmp_path / "s.db", ledger_db=tmp_path / "l.db"))
    res = sched.request_l3_trial(
        bot_id="A_1", track="A", playbook_hash="hash_missing_baseline", trade_date="2026-12-04",
        dev_returns=[], baseline_returns=[],
    )
    assert res["reserved"] is False
    assert res["reason"] == "INSUFFICIENT_PAIRED_SESSIONS:0"

    ok, lcb, reason = DailyScheduler._screen_paired_uplift_lcb({"dev_returns": [0.001] * 3, "baseline_returns": [0.0] * 3})
    assert (ok, lcb, reason) == (False, None, "INSUFFICIENT_PAIRED_SESSIONS:3")

    # A real (negative) LCB keeps its numeric reason so the two failure modes stay distinguishable.
    ok2, lcb2, reason2 = DailyScheduler._screen_paired_uplift_lcb(
        {"dev_returns": [-0.004, 0.001, -0.003, 0.002, -0.005, 0.001], "baseline_returns": [0.0] * 6}
    )
    assert ok2 is False and lcb2 is not None and reason2.startswith("DEV_PAIRED_LCB_NOT_POSITIVE:")


def test_eod_promotion_not_marked_done_when_all_candidates_miss_baseline(tmp_path) -> None:
    shadow_db, ledger_db, lake_dir = tmp_path / "shadow.db", tmp_path / "ledger.db", tmp_path / "lake"
    lake_dir.mkdir(parents=True)
    with closing(sqlite3.connect(str(lake_dir / "ingest_checkpoint.sqlite"))) as conn, conn:
        conn.execute("CREATE TABLE lake_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO lake_meta VALUES ('last_daily_date', '2026-12-04')")
    ShadowLedger(shadow_db).init_arena(challenger_ids=("cand_alpha",), started_date="2026-11-01")
    sched = DailyScheduler(SchedulerConfig(
        shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir,
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards", dashboard_output=tmp_path / "d.html",
        now_fn=lambda: datetime(2026, 12, 4, 19, 0, tzinfo=BJT),
    ))
    out = sched.run_eod_promotion_check("2026-12-04")
    assert out["done"] is False
    assert out["degraded"] is True
    assert out["reason"] == "DEGRADED_MISSING_BASELINE_DATA"
    assert all(str(r.get("reason") or "").startswith("INSUFFICIENT_PAIRED_SESSIONS") for r in out["results"])
    assert sched._get_step_status("2026-12-04", "eod_promotion_1830") == "DEGRADED"


def test_block_bootstrap_lcb_fails_closed_on_short_or_dispersionless_uplift() -> None:
    short = np.asarray([[0.01], [0.01]], dtype=np.float64)
    lcb_short, mean_short, _ = _simultaneous_block_bootstrap_lcb(short)
    assert float(mean_short[0]) == pytest.approx(0.01)
    assert float(lcb_short[0]) <= 0.0

    constant = np.full((60, 1), 0.004)
    lcb_const, mean_const, _ = _simultaneous_block_bootstrap_lcb(constant)
    assert float(mean_const[0]) == pytest.approx(0.004)
    assert float(lcb_const[0]) <= 0.0

    verdict = evaluate_candidate({"s": np.full(20, 0.01)}, {"s": np.zeros(20)}, n_trials=1)
    assert verdict.j_pi <= 0.0 and verdict.promoted is False


# ---------------------------------------------------------------------------
# Cluster 1 — B-P1-4: official EOD close settlement vs 14:40 provenance
# ---------------------------------------------------------------------------


def _scheduler_for_postclose(tmp_path, now: datetime, quotes: Dict[str, Any]) -> DailyScheduler:
    shadow_db = tmp_path / "shadow.db"
    ledger = ShadowLedger(shadow_db)
    ledger.init_arena(started_date="2026-12-01")
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'incumbent', 'sh.600030', 1000, '20.0000', '2026-11-20', '2026-11-20', '0.00')"
        )
        conn.execute("UPDATE shadow_arms SET cash_balance = '50000.00' WHERE track = 'A' AND arm_id = 'incumbent'")
    return DailyScheduler(SchedulerConfig(
        shadow_db=shadow_db, ledger_db=tmp_path / "ledger.db", lake_dir=tmp_path / "lake",
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards",
        dashboard_output=tmp_path / "dash.html", now_fn=lambda: now,
        quote_fetcher=lambda _syms: quotes, publish_enabled=False, postclose_lake_enabled=False,
        orders_provider=lambda _dt: {("A", "incumbent"): [
            ShadowOrderSpec("sh.600030", "SELL", 500, order_type="CLOSING_AUCTION", expected_price=Decimal("25.80")),
        ]},
    ))


def _stub_postclose_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DailyScheduler, "_rebuild_dashboard", lambda self, dt, force_publish=False: {"ok": True})
    monkeypatch.setattr(DailyScheduler, "_run_lake_daily", lambda self, dt: {"status": "ok"})
    monkeypatch.setattr("tapelock.scheduler.build_daily_postmortem_summary", lambda *a, **kw: {"review_key": "k", "summary": "s"})


def test_postclose_settles_on_official_eod_closes_and_fills_closing_auction(tmp_path, monkeypatch) -> None:
    _stub_postclose_side_effects(monkeypatch)
    dt = "2026-12-04"
    quotes = {"sh.600030": _quote("sh.600030", dt, 25.80, ts=f"{dt}T15:00:03+08:00")}
    sched = _scheduler_for_postclose(tmp_path, datetime(2026, 12, 4, 15, 35, tzinfo=BJT), quotes)
    out = sched.run_postclose_1530(dt)
    assert out["settlement_provenance"] == PROVENANCE_KIND_EOD_CLOSE
    assert out["fills_count"] == 1
    with closing(sqlite3.connect(str(tmp_path / "shadow.db"))) as conn:
        status, exec_px = conn.execute(
            "SELECT status, exec_price FROM shadow_orders WHERE arm_id = 'incumbent' AND side = 'SELL'"
        ).fetchone()
        prov = conn.execute(
            "SELECT provenance_status, provenance_valid FROM shadow_session_provenance WHERE trade_date = ?", (dt,)
        ).fetchone()
    assert status == "FILLED" and float(exec_px) == pytest.approx(25.80, rel=0.002)
    assert (prov[0], prov[1]) == ("VERIFIED_EOD_CLOSE", 1)
    # The 14:40 order-provenance snapshot is never written/overwritten with 15:00 prints.
    assert not (tmp_path / "snaps" / f"{dt}.json").exists()


def test_postclose_falls_back_to_1440_snapshot_when_eod_fetch_unavailable(tmp_path, monkeypatch) -> None:
    _stub_postclose_side_effects(monkeypatch)
    dt = "2026-12-04"
    # 14:40 snapshot exists from the morning step; live EOD fetch yields no >=14:57 prints.
    sched = _scheduler_for_postclose(
        tmp_path, datetime(2026, 12, 4, 15, 35, tzinfo=BJT),
        {"sh.600030": _quote("sh.600030", dt, 25.10)},  # still 14:40-stamped
    )
    (tmp_path / "snaps").mkdir(parents=True, exist_ok=True)
    open_quotes = {"sh.600030": _quote("sh.600030", dt, 25.00)}
    from tapelock.shadow import archive_1440_snapshot
    archive_1440_snapshot(open_quotes, dt, tmp_path / "snaps", captured_at_bjt=f"{dt}T14:41:00+08:00")
    out = sched.run_postclose_1530(dt)
    assert out["settlement_provenance"] == "order_1440"
    assert out["fills_count"] == 0  # CLOSING_AUCTION cannot fill on 14:40 prints
    snap = load_1440_snapshot(dt, tmp_path / "snaps")
    assert float(snap["sh.600030"].price) == pytest.approx(25.00)


# ---------------------------------------------------------------------------
# Cluster 1 — B-P0-3: corporate actions applied per arm before order matching
# ---------------------------------------------------------------------------


def _write_corp_actions_lake(lake_dir, rows: List[Dict[str, Any]]) -> None:
    lake_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(lake_dir / "fact_corp_actions.parquet", index=False)


def test_settlement_applies_corporate_actions_before_matching(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    _write_corp_actions_lake(lake_dir, [{
        "code": "sh.600030", "ex_date": "2026-12-04", "exchange": "sh",
        "cash_div_per_share": 1.0, "bonus_shares_per_share": 0.10, "transfer_shares_per_share": 0.0,
    }])
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path, lake_dir=lake_dir)
    ledger.init_arena(
        track_a_cash=Decimal("50000.00"),
        starting_lots_a=(("sh.600030", Lot(1000, Decimal("22.0000"), "2026-11-20", "2026-11-20")),),
        initial_prices={"sh.600030": Decimal("22.00")},
        started_date="2026-12-01",
    )
    summary = ledger.run_shadow_session(
        "2026-12-04",
        {"sh.600030": _quote("sh.600030", "2026-12-04", 19.09)},
        snapshot_dir=tmp_path / "snaps",
        captured_at_bjt="2026-12-04T14:42:00+08:00",
    )
    # 1000 shares + 10% bonus = 1100 shares, plus 1000.00 cash dividend credited to every long arm
    expected_nav = 50000.0 + 1000.0 + 1100 * 19.09
    assert summary.nav_by_track_arm[("A", "incumbent")] == pytest.approx(expected_nav, rel=1e-6)
    assert summary.nav_by_track_arm[("A", "passive_null")] == pytest.approx(expected_nav, rel=1e-6)
    with closing(sqlite3.connect(str(db_path))) as conn:
        qty = conn.execute(
            "SELECT SUM(qty) FROM shadow_positions WHERE track = 'A' AND arm_id = 'incumbent' AND symbol = 'sh.600030'"
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT SUM(pending_cash_div) FROM shadow_positions WHERE track = 'A' AND arm_id = 'incumbent' AND symbol = 'sh.600030'"
        ).fetchone()[0]
        cash = conn.execute(
            "SELECT cash_balance FROM shadow_arms WHERE track = 'A' AND arm_id = 'incumbent'"
        ).fetchone()[0]
    assert int(qty) == 1100
    # Wave 7A (Bug #9 / 财税〔2015〕101号): the deferred dividend-tax base is the 1000.00 cash
    # dividend PLUS the 1.00 RMB par value of the 100 bonus shares (= 1100.00), allocated across
    # the original and bonus lots. Cash credited stays the real 1000.00 dividend.
    assert float(pending) == pytest.approx(1100.0)
    assert float(cash) == pytest.approx(51000.0)


# ---------------------------------------------------------------------------
# Cluster 2 — M-P0-1: strategy target weights -> orders use PositionState fields
# ---------------------------------------------------------------------------


def _assert_buy_fits_fee_inclusive_cash(buy, cash_after_sells: float) -> None:
    notional = buy.qty * 10.0
    fee = 0.00025 * notional if notional * 0.00025 >= 5.0 else 5.0
    assert buy.qty % 100 == 0
    assert notional + fee <= cash_after_sells + 1e-6
    assert notional + fee + 100 * 10.0 > cash_after_sells  # maximal affordable lot count


def _assert_rebalance_orders(orders) -> None:
    """T+1 locked lots stay put, equity marks holdings to market, and buy fees fit in cash."""
    sells = {o.symbol: o.qty for o in orders if o.side == "SELL"}
    buys = [o for o in orders if o.side == "BUY"]
    assert sells == {"sh.600030": 1000}  # sz.000001 is T+1 locked (sellable_qty=0)
    # Total equity includes both holdings at market: 10_000 + 25_000 + 15_000 = 50_000.
    assert len(buys) == 1 and buys[0].symbol == "sz.000002"
    _assert_buy_fits_fee_inclusive_cash(buys[0], 10_000.0 + 1000 * 25.0)


def test_target_weights_to_orders_respects_position_state_t1_equity_and_fees() -> None:
    pf = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("10000.00"), initial_cash=Decimal("100000.00"),
        positions={
            "sh.600030": PositionState("sh.600030", [Lot(1000, Decimal("20.0000"), "2026-06-01", "2026-06-01")], 1000, 1000, Decimal("20.0000")),
            "sz.000001": PositionState("sz.000001", [Lot(500, Decimal("24.0000"), "2026-06-30", "2026-06-30")], 500, 0, Decimal("24.0000")),
        },
    )
    bars = {
        "sh.600030": {"close": 25.0, "is_suspended": False},
        "sz.000001": {"close": 30.0, "is_suspended": False},
        "sz.000002": {"close": 10.0, "is_suspended": False},
    }
    orders = _target_weights_to_orders(pf, {"sz.000002": 0.90}, bars, "strat_x")
    _assert_rebalance_orders(orders)


def test_target_weights_to_orders_track_b_single_slot_and_price_cap() -> None:
    pf = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    bars = {
        "sh.600030": {"close": 45.0, "is_suspended": False},   # above the Track B price cap
        "sz.000002": {"close": 12.0, "is_suspended": False},
        "sh.601225": {"close": 11.0, "is_suspended": False},
    }
    orders = _target_weights_to_orders(
        pf, {"sh.600030": 0.9, "sz.000002": 0.5, "sh.601225": 0.4}, bars, "strat_b", track="B"
    )
    buys = [o for o in orders if o.side == "BUY"]
    assert len(buys) == 1  # single slot
    assert buys[0].symbol == "sz.000002"  # highest-weight affordable, cap-respecting candidate


# ---------------------------------------------------------------------------
# Cluster 2 — M-P0-3: single authoritative trial_ledger.db
# ---------------------------------------------------------------------------


def test_default_ledger_is_trial_ledger_db_not_shadow_db(tmp_path, monkeypatch) -> None:
    import tapelock.research as research_mod

    ledger_path = tmp_path / "authoritative" / "trial_ledger.db"
    monkeypatch.setattr(research_mod, "DEFAULT_LEDGER_DB", ledger_path)
    lake_dir = tmp_path / "empty_lake"
    lake_dir.mkdir()
    shadow_db = tmp_path / "shadow.db"
    res = run_auto_funnel(lake_dir, shadow_db, "2026-12-04", auto_judge=False)
    assert res["l3_status"] == "NO_LAKE_TRADING_DATES"
    assert ledger_path.exists()
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "trials" not in tables and "trial_reservations" not in tables


def test_cli_judge_and_evolve_expose_ledger_db(tmp_path) -> None:
    from tapelock import cli

    for argv in (
        ["judge", "--strategy", "s", "--lockbox-start", "2026-01-01", "--lockbox-end", "2026-06-30"],
        ["evolve", "--start", "2025-01-01", "--end", "2025-12-31"],
    ):
        parser = cli._build_parser() if hasattr(cli, "_build_parser") else None
        args = cli.build_parser().parse_args(argv) if hasattr(cli, "build_parser") else parser.parse_args(argv)
        assert args.ledger_db == cli.DEFAULT_LEDGER_DB
        parsed = cli.build_parser().parse_args([*argv, "--ledger-db", str(tmp_path / "l.db")])
        assert parsed.ledger_db == tmp_path / "l.db"


# ---------------------------------------------------------------------------
# Cluster 2 — A-P0-3: one multi-candidate cohort per lockbox window
# ---------------------------------------------------------------------------


def _build_synthetic_lake(lake_dir, n_days: int) -> List[str]:
    lake_dir.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates("2024-01-02", n_days)
    codes = ("sh.600000", "sh.600030", "sz.000001", "sz.000002")
    rng = np.random.default_rng(23)
    rows: List[Dict[str, Any]] = []
    for j, code in enumerate(codes):
        px = 10.0 + j * 2.5
        for t, dt in enumerate(dates):
            drift = 0.0028 if j == 1 else (0.0002 * (j - 1))
            ret = drift + float(rng.normal(0.0, 0.011))
            pre = px
            px = max(2.5, round(pre * (1.0 + ret), 2))
            amt = float((120_000_000.0 + j * 25_000_000.0) * (1.0 + 0.1 * np.sin(t)))
            rows.append({
                "trade_date": dt, "code": code, "open": round(pre * (1.0 + 0.2 * ret), 2),
                "high": round(max(pre, px) * 1.01, 2), "low": round(min(pre, px) * 0.99, 2),
                "close": px, "preclose": pre, "volume": amt / px, "amount": amt,
                "turn": 1.5 + 0.2 * j, "tradestatus": 1, "is_st_clean": 0,
            })
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bfq_dir / "part-0.parquet", index=False)
    pd.DataFrame([{"code": c, "name": f"S{i}", "ipo_date": "2010-01-01"} for i, c in enumerate(codes)]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )
    pd.DataFrame([{"calendar_date": dt, "is_trading_day": 1} for dt in dates]).to_parquet(
        lake_dir / "dim_calendar.parquet", index=False
    )
    pd.DataFrame([{"code": c, "pub_date": "2024-01-01", "stat_date": "2023-12-31", "liqa_share": 1.0e9} for c in codes]).to_parquet(
        lake_dir / "fact_financials_pit.parquet", index=False
    )
    events_dir = lake_dir / "fact_cninfo_events" / "year=2024"
    events_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "code": codes[1], "event_type": "BUYBACK", "direction": 1.0, "magnitude": 0.5,
        "effective_trade_date": dates[5], "first_seen_ts": f"{dates[4]}T18:00:00+08:00",
        "source_id": "ev_1", "ann_date": dates[4], "title": "回购股份公告",
    }]).to_parquet(events_dir / "part-0.parquet", index=False)
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        for tbl in ("dim_instrument", "dim_calendar", "fact_financials_pit"):
            p = (lake_dir / f"{tbl}.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {tbl} AS SELECT * FROM read_parquet('{p}')")
        for ptbl in ("fact_daily_bfq", "fact_cninfo_events"):
            p = (lake_dir / ptbl / "year=*" / "*.parquet").resolve().as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {ptbl} AS SELECT * FROM read_parquet('{p}', hive_partitioning=true)")
    finally:
        con.close()
    return dates


def _spec(sid: str, code: str):
    from tapelock.sandbox import compile_sanitized_policy
    from tapelock.strategies.protocol import StrategySpec

    return StrategySpec(
        strategy_id=sid, name=sid, description=sid, source_code=code,
        signal_fn=compile_sanitized_policy(code), params={"lookback": 5}, tracks=("A",),
    )


def test_funnel_seals_one_multi_candidate_cohort_per_lockbox_window(tmp_path) -> None:
    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    specs = [
        _spec("cand_a", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"),
        _spec("cand_b", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_20d']))\n"),
    ]
    res = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
    )
    assert res["errors"] == []
    assert sorted(res["judged_l3"]) == ["cand_a", "cand_b"]
    with closing(TrialLedger(ledger_db)._connect()) as conn:
        seals = conn.execute("SELECT cohort_id, k_candidates FROM cohort_seals").fetchall()
        receipts = conn.execute("SELECT COUNT(*) FROM cohort_receipts").fetchone()[0]
    assert len(seals) == 1 and int(seals[0]["k_candidates"]) == 2
    assert receipts == 2

    # A rolling lockbox window that overlaps an already sealed cohort must skip cleanly.
    res2 = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
    )
    assert res2["l3_status"] in ("SKIPPED", "LOCKBOX_WINDOW_OVERLAP")


def test_lockbox_window_overlap_reports_explicit_status(tmp_path) -> None:
    from tapelock.judge import DEFAULT_LOCKBOX_DAYS

    lake_dir, shadow_db, ledger_db = tmp_path / "lake", tmp_path / "shadow.db", tmp_path / "ledger.db"
    dates = _build_synthetic_lake(lake_dir, n_days=420)
    ledger = TrialLedger(ledger_db)
    # Pre-seal a cohort covering the latest 60-day window
    sealed_lb = dates[-DEFAULT_LOCKBOX_DAYS:]
    ledger.seal_cohort("cohort_manual", [{"candidate_id": "c1", "track": "A", "policy_hash": "h1"}], sealed_lb)
    specs = [_spec("cand_a", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")]
    res = run_auto_funnel(
        lake_dir, shadow_db, dates[-1], trial_ledger_db=ledger_db, auto_judge=True,
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0, strategies_loader=lambda: specs,
    )
    assert res["l3_status"] == "LOCKBOX_WINDOW_OVERLAP"
    assert res["judged_l3"] == []


# ---------------------------------------------------------------------------
# Cluster 3 — K1: trading_days_listed from list_date
# ---------------------------------------------------------------------------


def _daily_frame(dates: List[str], *, list_date: str | None) -> pd.DataFrame:
    rows = []
    for t, dt in enumerate(dates):
        row = {
            "trade_date": dt, "code": "sh.600030", "open": 10.0, "high": 10.2, "low": 9.8,
            "close": 10.0 + 0.01 * t, "preclose": 10.0, "volume": 1e7, "amount": 2.0e8,
            "turn": 1.5, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
        }
        if list_date is not None:
            row["list_date"] = list_date
        rows.append(row)
    return pd.DataFrame(rows)


def test_trading_days_listed_uses_list_date_not_window_cumcount() -> None:
    dates = _trading_dates("2026-01-05", 10)
    seasoned = prepare_pit_daily_panel(_daily_frame(dates, list_date="2010-01-04"))
    assert int(seasoned["trading_days_listed"].iloc[0]) > 60
    assert int(seasoned["trading_days_listed"].iloc[-1]) - int(seasoned["trading_days_listed"].iloc[0]) == 9

    fresh = prepare_pit_daily_panel(_daily_frame(dates, list_date=dates[0]))
    assert int(fresh["trading_days_listed"].iloc[0]) == 1
    assert int(fresh["trading_days_listed"].iloc[-1]) == 10

    # Fallback only when list_date is absent: observed-row cumcount.
    no_listing = prepare_pit_daily_panel(_daily_frame(dates, list_date=None))
    assert no_listing["trading_days_listed"].tolist() == [float(i + 1) for i in range(10)]


def test_new_ipo_is_excluded_and_seasoned_listing_is_eligible() -> None:
    from tapelock.universe import filter_buy_universe

    dates = _trading_dates("2026-01-05", 30)
    fresh = filter_buy_universe(_daily_frame(dates, list_date=dates[-1]))
    assert bool(fresh["buy_eligible"].iloc[-1]) is False
    assert fresh["exclusion_reason"].iloc[-1] == "LISTED_LT_60D"

    seasoned = filter_buy_universe(_daily_frame(dates, list_date="2010-01-04"))
    assert bool(seasoned["buy_eligible"].iloc[-1]) is True


# ---------------------------------------------------------------------------
# Cluster 3 — A-P0-1: >=120 trading days of warm-up before slicing the panel
# ---------------------------------------------------------------------------


def test_pit_panel_loads_warmup_history_then_slices_window(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=210)
    start, end = dates[-20], dates[-1]

    panel = load_pit_panel(lake_dir, start_date=start, end_date=end, max_symbols=4)
    assert list(panel.trade_dates) == dates[-20:]
    assert len(panel.trade_dates) == 20
    # 20d/120d rolling features and 20d median amount are warm, and seasoned listings stay eligible.
    assert np.isfinite(panel.median_amount_20d).all()
    assert float(panel.median_amount_20d.min()) > 0.0
    assert bool(panel.buy_eligible[0].any())
    assert np.isfinite(panel.tensor[:, :, : len(panel.feature_names) // 2]).all()


def test_lake_tables_warmup_extends_load_start_only_when_requested(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=210)
    start, end = dates[-20], dates[-1]
    warm, _, _ = _load_lake_tables(lake_dir, start_date=start, end_date=end, max_symbols=4, warmup_days=120)
    assert list(sorted(warm["trade_date"].unique())) == dates[-20:]
    # Warm-up history is consumed before slicing, so 20d PIT features are already populated.
    assert warm["median_amount_20d"].notna().all()

    cold, _, _ = _load_lake_tables(lake_dir, start_date=start, end_date=end, max_symbols=4, warmup_days=0)
    assert list(sorted(cold["trade_date"].unique())) == dates[-20:]
    assert cold["median_amount_20d"].isna().any()


# ---------------------------------------------------------------------------
# Cluster 3 — K2: PIT eligibility filter before the max_symbols cap
# ---------------------------------------------------------------------------


def test_eligibility_filter_runs_before_max_symbols_cap(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=200)
    # Make one high-turnover symbol fail the free-float band so the old whole-window
    # turnover ranking would have selected it and dropped every eligible name.
    fin_path = lake_dir / "fact_financials_pit.parquet"
    fin = pd.read_parquet(fin_path)
    fin.loc[fin["code"] == "sh.600030", "liqa_share"] = 1.0e11  # float_mcap way above 300e8
    fin.to_parquet(fin_path, index=False)
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        con.execute(
            f"CREATE OR REPLACE VIEW fact_financials_pit AS SELECT * FROM read_parquet('{fin_path.resolve().as_posix()}')"
        )
    finally:
        con.close()

    panel = load_pit_panel(lake_dir, start_date=dates[-30], end_date=dates[-1], max_symbols=2)
    assert len(panel.codes) == 2
    assert "sh.600030" not in panel.codes  # out-of-band liquidity leader is filtered out first
    assert bool(panel.buy_eligible.any())


# ---------------------------------------------------------------------------
# Cluster 3 — A-P0-4: corporate actions flow into L2/L3 backtests
# ---------------------------------------------------------------------------


def test_load_panel_corp_actions_reads_lake_window(tmp_path) -> None:
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(tmp_path / "lake2", n_days=10)
    in_window = dates[3]
    _write_corp_actions_lake(lake_dir, [
        {"code": "sh.600030", "ex_date": in_window, "exchange": "sh",
         "cash_div_per_share": 0.5, "bonus_shares_per_share": 0.0, "transfer_shares_per_share": 0.0},
        {"code": "sz.000001", "ex_date": "2024-12-31", "exchange": "sz",
         "cash_div_per_share": 0.2, "bonus_shares_per_share": 0.0, "transfer_shares_per_share": 0.0},
    ])
    from tapelock.sandbox import AnonymizedPanel

    fake = AnonymizedPanel(
        trade_dates=tuple(dates), codes=("sh.600030",), feature_names=("x",),
        tensor=np.zeros((len(dates), 1, 1)), buy_eligible=np.ones((len(dates), 1), dtype=bool),
        close_prices=np.ones((len(dates), 1)), open_prices=np.ones((len(dates), 1)),
        high_prices=np.ones((len(dates), 1)), low_prices=np.ones((len(dates), 1)),
        preclose_prices=np.ones((len(dates), 1)), ex_rights_ref_prices=np.ones((len(dates), 1)),
        amounts=np.ones((len(dates), 1)), median_amount_20d=np.ones((len(dates), 1)),
        is_suspended=np.zeros((len(dates), 1), dtype=bool), is_st=np.zeros((len(dates), 1), dtype=bool),
        trading_day_index=np.ones((len(dates), 1)),
    )
    actions = load_panel_corp_actions(lake_dir, fake)
    assert list(actions.keys()) == [in_window]  # out-of-window ex_dates are dropped
    assert actions[in_window][0][0] == "sh.600030"
    assert actions[in_window][0][1].cash_div_per_share == Decimal("0.5")


def test_backtest_harness_consumes_corp_actions_from_l2_pipeline(tmp_path, monkeypatch) -> None:
    import tapelock.research as research_mod

    captured: Dict[str, Any] = {}
    orig = BacktestHarness.run_stress_grid

    def _spy(self, panel, weights, **kwargs):
        captured.setdefault("corp", kwargs.get("corp_actions_by_date"))
        return orig(self, panel, weights, **kwargs)

    monkeypatch.setattr(BacktestHarness, "run_stress_grid", _spy)
    lake_dir = tmp_path / "lake"
    dates = _build_synthetic_lake(lake_dir, n_days=360)
    _write_corp_actions_lake(lake_dir, [{
        "code": "sh.600030", "ex_date": dates[-40], "exchange": "sh",
        "cash_div_per_share": 1.5, "bonus_shares_per_share": 0.0, "transfer_shares_per_share": 0.0,
    }])
    spec = _spec("corp_cand", "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n")
    res = research_mod.run_backtest(
        spec, lake_dir, tmp_path / "shadow.db", dates[0], dates[-1],
        max_symbols=4, dsr_threshold=0.0, pbo_threshold=1.0,
    )
    assert res["errors"] == []
    assert captured["corp"] and dates[-40] in captured["corp"]


# ---------------------------------------------------------------------------
# Cluster 3 — A-P0-2: L3 passive null shares panel constraints + benchmark shape
# ---------------------------------------------------------------------------


def _panel_with_eligibility(t_len: int, n_len: int, codes: List[str]):
    from tapelock.sandbox import AnonymizedPanel

    elig = np.zeros((t_len, n_len), dtype=bool)
    elig[:, : min(7, n_len)] = True  # 7 eligible names; top_n must cap selection at 5
    # Second half: a different eligible set so the 20-session rebalance cadence is observable.
    elig[t_len // 2 :, :] = False
    elig[t_len // 2 :, 4:] = True
    med = np.tile(np.arange(n_len, dtype=np.float64) * 1e8, (t_len, 1))
    return AnonymizedPanel(
        trade_dates=tuple(f"2026-01-{i + 1:02d}" for i in range(t_len)), codes=tuple(codes),
        feature_names=("x",), tensor=np.zeros((t_len, n_len, 1)), buy_eligible=elig,
        close_prices=np.ones((t_len, n_len)), open_prices=np.ones((t_len, n_len)),
        high_prices=np.ones((t_len, n_len)), low_prices=np.ones((t_len, n_len)),
        preclose_prices=np.ones((t_len, n_len)), ex_rights_ref_prices=np.ones((t_len, n_len)),
        amounts=np.ones((t_len, n_len)), median_amount_20d=med,
        is_suspended=np.zeros((t_len, n_len), dtype=bool), is_st=np.zeros((t_len, n_len), dtype=bool),
        trading_day_index=np.ones((t_len, n_len)),
    )


def test_l3_passive_null_matrix_uses_panel_eligibility_and_benchmark_shape() -> None:
    codes = [f"sh.60000{i}" for i in range(9)]
    panel = _panel_with_eligibility(41, 9, codes)
    weights = _passive_null_weights_for_panel(pd.DataFrame(), panel)
    assert weights.shape == (41, 9)
    # top_n = 5 (PASSIVE_NULL_MAX_POSITIONS_A)
    assert int((weights[0] > 0).sum()) == 5
    assert np.allclose(weights[0].sum(), 0.98)
    # rebalance_every = 20: holdings frozen inside the window, refreshed on the 21st session
    assert np.allclose(weights[0], weights[19])
    assert not np.allclose(weights[0], weights[20])
    # ineligible columns are never selected
    assert float(weights[:20, 7:].sum()) == 0.0
    assert float((weights[20] > 0).sum()) == 5
    assert float(weights[20, :4].sum()) == 0.0


# ---------------------------------------------------------------------------
# Cluster 4 — B-P0-2: dynamic incumbent resolution, fail-closed UNMONITORED, recalibrated e-process
# ---------------------------------------------------------------------------


def _seed_guardrail_nav(shadow_db, track: str, arm: str, returns: List[float], *, null: float = 0.0) -> None:
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        for i, r in enumerate(returns):
            dt = (date(2026, 1, 5) + timedelta(days=i)).isoformat()
            eq = 1_000_000.0
            conn.execute(
                "INSERT OR REPLACE INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, "
                "total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) "
                "VALUES (?, ?, ?, ?, 0.0, ?, ?, 0.0, 0.0, 0.0, 'CLEAN', '', ?)",
                (dt, track, arm, eq, eq, r, f"{dt}T15:00:00+08:00"),
            )


def _seed_guardrail_arena(shadow_db, incumbent_returns: List[float]) -> None:
    ledger = ShadowLedger(shadow_db)
    ledger.init_arena(started_date="2026-01-05")
    _seed_guardrail_nav(shadow_db, "A", "incumbent", incumbent_returns)
    _seed_guardrail_nav(shadow_db, "A", "passive_null", [0.0] * len(incumbent_returns))
    _seed_guardrail_nav(shadow_db, "A", "cash", [0.0] * len(incumbent_returns))


def test_e_process_recalibrated_triggers_on_sustained_15_30bps_drift() -> None:
    rng = np.random.default_rng(5)
    for drift, noise, n in ((-0.0015, 0.0, 25), (-0.0015, 0.0008, 30), (-0.0030, 0.0020, 35)):
        inc = [drift + (float(rng.normal(0, noise)) if noise > 0 else 0.0) for _ in range(n)]
        report = compute_incumbent_e_process(inc, [0.0] * n, [0.0] * n, d=1, alpha=0.01)
        assert report.demote is True, (drift, noise, n, {k: v.max_e_value for k, v in report.streams.items()})
        assert report.threshold == pytest.approx(e_process_threshold(3, 1, 0.01))


def test_e_process_does_not_demote_on_healthy_or_neutral_series() -> None:
    rng = np.random.default_rng(11)
    neutral = rng.normal(0.0, 0.006, 60).tolist()
    healthy = rng.normal(0.0006, 0.006, 60).tolist()
    for series in (neutral, healthy):
        report = compute_incumbent_e_process(series, [0.0] * 60, [0.0] * 60, d=1, alpha=0.01)
        assert report.demote is False
    # Too few sessions to declare anything
    assert compute_incumbent_e_process([-0.004] * 5, [0.0] * 5, [0.0] * 5).demote is False


def test_guardrail_demotes_sustained_degradation_via_shadow_ledger(tmp_path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    _seed_guardrail_arena(shadow_db, [-0.0020] * 30)
    res = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A", ledger_db=ledger_db)
    assert (res["demote"], res["state"]) == (True, "DEMOTED_SELL_ONLY")
    assert res["e_values"]["vs_cash"]["max_e_value"] > res["threshold"]
    assert TrialLedger(ledger_db).get_incumbent_state("A")["state"] == "DEMOTED_SELL_ONLY"


def test_guardrail_resolves_bound_incumbent_arm_dynamically(tmp_path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(started_date="2026-01-05")
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, "
            "total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES ('A', 'promoted_arm', 'challenger', '1000000.00', '1000000.00', '1000000.00', '0.00', '0.00', '2026-01-05', '2026-01-05')"
        )
    TrialLedger(ledger_db).record_incumbent_state("A", "promoted_arm", "cand_live", "ACTIVE")
    _seed_guardrail_nav(shadow_db, "A", "promoted_arm", [-0.0025] * 30)
    _seed_guardrail_nav(shadow_db, "A", "passive_null", [0.0] * 30)
    _seed_guardrail_nav(shadow_db, "A", "cash", [0.0] * 30)
    res = ShadowLedger(shadow_db).evaluate_incumbent_guardrail("A", ledger_db=ledger_db)
    assert res["arm_id"] == "promoted_arm"
    assert res["arm_source"] == "TRACK_INCUMBENT_STATES"
    assert (res["demote"], res["state"]) == (True, "DEMOTED_SELL_ONLY")


def test_guardrail_fails_closed_unmonitored_when_arms_missing(tmp_path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ledger = ShadowLedger(shadow_db)
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, "
            "total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES ('A', 'only_incumbent', 'incumbent', '100000.00', '100000.00', '100000.00', '0.00', '0.00', NULL, '2026-01-05')"
        )
    res = ledger.evaluate_incumbent_guardrail("A")
    assert res["state"] == "UNMONITORED"
    assert res["risk_block"] is True
    assert "MISSING_INCUMBENT_OR_BENCHMARK_ARM" in res["reason"]
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        row = conn.execute(
            "SELECT state, risk_block, reason FROM shadow_guardrail_events WHERE track = 'A' ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
    assert row[0] == "UNMONITORED" and int(row[1]) == 1

    # No incumbent arm at all also fails closed.
    empty_db = tmp_path / "empty.db"
    res_empty = ShadowLedger(empty_db).evaluate_incumbent_guardrail("B")
    assert res_empty["state"] == "UNMONITORED" and res_empty["risk_block"] is True
