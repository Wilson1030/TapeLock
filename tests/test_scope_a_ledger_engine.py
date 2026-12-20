"""Regression tests for Scope A: ledger, engine, shadow, migrate, and mcp_trader fixes."""

from __future__ import annotations

from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3

import pytest

from tapelock.engine import apply_fill, try_match, unlock_t1_positions
from tapelock.mcp_trader import submit_order
from tapelock.migrate import migrate_ashare_sim
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.shadow import ShadowLedger, ShadowOrderSpec


_SOURCE_SCHEMA_SQL = """
CREATE TABLE bots (
    bot_id TEXT PRIMARY KEY, track TEXT, model_name TEXT, thinking_level TEXT,
    initial_cash REAL, cash_balance REAL, status TEXT, created_at TEXT
);
CREATE TABLE positions (
    bot_id TEXT, symbol TEXT, total_qty INTEGER, sellable_qty INTEGER, avg_cost REAL,
    PRIMARY KEY (bot_id, symbol)
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT, trade_date TEXT, bot_id TEXT, symbol TEXT,
    side TEXT, order_type TEXT, qty INTEGER, cond_low REAL, cond_high REAL, status TEXT,
    exec_price REAL, filled_qty INTEGER, amount REAL, fee REAL, reject_reason TEXT,
    reason TEXT, invalidation_rule TEXT, created_at TEXT, filled_at TEXT
);
CREATE TABLE trades (
    trade_id INTEGER PRIMARY KEY AUTOINCREMENT, bot_id TEXT, symbol TEXT, close_order_id INTEGER,
    qty INTEGER, entry_avg_cost REAL, exit_price REAL, gross_pnl REAL, fees REAL, net_pnl REAL,
    exit_date TEXT, created_at TEXT
);
CREATE TABLE daily_nav (
    trade_date TEXT, bot_id TEXT, total_equity REAL, cum_return REAL, total_fees REAL,
    PRIMARY KEY (trade_date, bot_id)
);
"""


def _create_source_sim_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(_SOURCE_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO bots VALUES ('A1', 'A', 'Alpha-1', 'high', 100000.0, 90000.0, 'active', '2026-12-01')"
        )
        conn.execute("INSERT INTO positions VALUES ('A1', '600030', 1000, 1000, 10.0)")
        conn.execute("INSERT INTO daily_nav VALUES ('2026-12-01', 'A1', 100000.0, 0.0, 5.0)")


def test_split_brain_postclose_and_migrate_consistent(tmp_path: Path) -> None:
    src_db = tmp_path / "ashare_sim.db"
    tgt_db = tmp_path / "shadow.db"
    _create_source_sim_db(src_db)

    rep1 = migrate_ashare_sim(src_db, tgt_db)
    assert rep1.bots_migrated == 1

    # While A1 has no local TapeLock execution/settlement it is still the legacy mirror, so
    # advancing ashare_sim re-imports cash, positions, orders, trades, and nav.
    with closing(sqlite3.connect(src_db)) as conn, conn:
        conn.execute("UPDATE bots SET cash_balance = 84000.0 WHERE bot_id = 'A1'")
        conn.execute("UPDATE positions SET total_qty = 1500, sellable_qty = 1000 WHERE bot_id = 'A1' AND symbol = '600030'")
        conn.execute(
            "INSERT INTO orders (trade_date, bot_id, symbol, side, order_type, qty, status, exec_price, filled_qty, amount, fee, reason, created_at, filled_at) "
            "VALUES ('2026-12-02', 'A1', '600030', 'BUY', 'MARKET', 500, 'FILLED', 12.0, 500, 6000.0, 5.0, 'add', '2026-12-02', '2026-12-02')"
        )
        conn.execute("INSERT INTO daily_nav VALUES ('2026-12-02', 'A1', 102000.0, 0.02, 10.0)")

    rep2 = migrate_ashare_sim(src_db, tgt_db)
    assert rep2.orders_migrated == 1
    assert rep2.nav_rows_migrated == 1
    with closing(sqlite3.connect(tgt_db)) as conn:
        cash = conn.execute("SELECT cash_balance FROM shadow_arms WHERE track='A' AND arm_id='A1'").fetchone()[0]
        qty = conn.execute("SELECT SUM(qty) FROM shadow_positions WHERE track='A' AND arm_id='A1'").fetchone()[0]
        assert float(cash) == pytest.approx(84000.0)
        assert int(qty) == 1500

    # Seed TapeLock-native arms alongside migrated_bot A1 and run postclose shadow session:
    # active migrated bots must settle daily instead of being skipped forever (no Catch-22).
    ledger = ShadowLedger(tgt_db)
    ledger.init_arena(challenger_ids=("challenger",), started_date="2026-12-02")
    _assert_local_settlement_owns_migrated_bot(ledger, src_db, tgt_db, tmp_path / "snaps")


def _assert_local_settlement_owns_migrated_bot(ledger: ShadowLedger, src_db: Path, tgt_db: Path, snap_dir: Path) -> None:
    summary = ledger.run_shadow_session(
        "2026-12-03",
        {"sh.600030": {"open": 10.4, "price": 10.6, "close": 10.6, "prev_close": 10.5, "trade_date": "2026-12-03"}},
        snapshot_dir=snap_dir,
        captured_at_bjt="2026-12-03T14:42:00+08:00",
    )
    assert summary.nav_by_track_arm[("A", "A1")] == pytest.approx(84000.0 + 1500 * 10.6)

    # Re-running the same shadow session is idempotent for every arm, migrated bots included.
    summary2 = ledger.run_shadow_session("2026-12-03", {})
    assert summary2.nav_by_track_arm[("A", "A1")] == pytest.approx(summary.nav_by_track_arm[("A", "A1")])

    # Once TapeLock settles the book locally the legacy source can no longer clobber it.
    with closing(sqlite3.connect(src_db)) as conn, conn:
        conn.execute("UPDATE bots SET cash_balance = 100.0 WHERE bot_id = 'A1'")
    migrate_ashare_sim(src_db, tgt_db)
    with closing(sqlite3.connect(tgt_db)) as conn:
        cash_after = conn.execute("SELECT cash_balance FROM shadow_arms WHERE track='A' AND arm_id='A1'").fetchone()[0]
    assert float(cash_after) == pytest.approx(84000.0)


def test_local_execution_gates_all_migrated_tables_and_missing_source_graceful(tmp_path: Path) -> None:
    missing_src = tmp_path / "does_not_exist.db"
    tgt_db = tmp_path / "shadow.db"
    rep_missing = migrate_ashare_sim(missing_src, tgt_db)
    assert rep_missing.idempotent_noop is True
    assert rep_missing.warning is not None
    with pytest.raises(FileNotFoundError):
        migrate_ashare_sim(missing_src, tgt_db, allow_missing_source=False)

    src_db = tmp_path / "ashare_sim.db"
    _create_source_sim_db(src_db)
    migrate_ashare_sim(src_db, tgt_db)

    # Simulate local TapeLock execution on A1.
    with closing(sqlite3.connect(tgt_db)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, status, filled_qty, submitted_at) "
            "VALUES ('2026-12-02', 'A', 'A1', 'sh.600030', 'BUY', 'MARKET', 100, 'FILLED', 100, '2026-12-02')"
        )
    # Add new source order, trade, nav, cash update -> none should be imported for locally-owned A1.
    with closing(sqlite3.connect(src_db)) as conn, conn:
        conn.execute("UPDATE bots SET cash_balance = 50000.0 WHERE bot_id = 'A1'")
        conn.execute(
            "INSERT INTO orders (trade_date, bot_id, symbol, side, order_type, qty, status, created_at) "
            "VALUES ('2026-12-03', 'A1', '600030', 'BUY', 'MARKET', 100, 'PENDING', '2026-12-03')"
        )
        conn.execute(
            "INSERT INTO trades (bot_id, symbol, close_order_id, qty, entry_avg_cost, exit_price, gross_pnl, fees, net_pnl, exit_date, created_at) "
            "VALUES ('A1', '600030', 1, 100, 10.0, 11.0, 100.0, 5.0, 95.0, '2026-12-03', '2026-12-03')"
        )
        conn.execute("INSERT INTO daily_nav VALUES ('2026-12-03', 'A1', 105000.0, 0.05, 10.0)")

    rep = migrate_ashare_sim(src_db, tgt_db)
    assert rep.orders_migrated == 0
    assert rep.trades_migrated == 0
    assert rep.nav_rows_migrated == 0


def test_missing_price_does_not_zero_market_value_or_corrupt_next_day_return(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    ledger.init_arena(
        challenger_ids=("challenger",),
        started_date="2026-12-01",
        track_a_cash=Decimal("50000.00"),
        starting_lots_a=[("sh.600030", Lot(qty=1000, cost_price=Decimal("20.00"), buy_date="2026-11-20", unlock_after_date="2026-11-20"))],
        initial_prices={"sh.600030": Decimal("20.00")},
    )
    # Day 1: clean quote.
    ledger.run_shadow_session(
        "2026-12-01",
        {"sh.600030": {"open": 20.0, "price": 21.0, "close": 21.0, "prev_close": 20.0, "trade_date": "2026-12-01"}},
    )
    # Day 2: inject a legacy non-Main-Board position with NO quote (MISSING_PRICE).
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'challenger', 'sz.300750', 100, '150.0000', '2026-11-20', '2026-11-21', '0.00')"
        )
    s2 = ledger.run_shadow_session(
        "2026-12-02",
        {"sh.600030": {"open": 21.0, "price": 21.0, "close": 21.0, "prev_close": 21.0, "trade_date": "2026-12-02"}},
    )
    # Market value should include sh.600030 (21000) + sz.300750 avg_cost fallback (15000) = 36000, equity = 86000!
    assert s2.nav_by_track_arm[("A", "challenger")] == pytest.approx(86000.0)
    with closing(sqlite3.connect(db_path)) as conn:
        row2 = conn.execute(
            "SELECT market_value, total_equity, settle_quality FROM shadow_daily_nav WHERE trade_date='2026-12-02' AND track='A' AND arm_id='challenger'"
        ).fetchone()
        assert row2[0] == pytest.approx(36000.0)
        assert row2[1] == pytest.approx(86000.0)
        assert row2[2] == "MISSING_PRICE"
        # Remove legacy position before Day 3 so Day 3 settles CLEAN.
        conn.execute("DELETE FROM shadow_positions WHERE track='A' AND arm_id='challenger' AND symbol='sz.300750'")
        conn.commit()

    # Day 3: prev_equity must skip Day 2's MISSING_PRICE row and use Day 1's 71000.0!
    ledger.run_shadow_session(
        "2026-12-03",
        {"sh.600030": {"open": 21.0, "price": 21.0, "close": 21.0, "prev_close": 21.0, "trade_date": "2026-12-03"}},
    )
    with closing(sqlite3.connect(db_path)) as conn:
        ret3 = conn.execute(
            "SELECT daily_return FROM shadow_daily_nav WHERE trade_date='2026-12-03' AND track='A' AND arm_id='challenger'"
        ).fetchone()[0]
        assert ret3 == pytest.approx(0.0)


def test_limit_order_matching() -> None:
    pf = PortfolioState(bot_id="b1", initial_cash=Decimal("100000.00"), cash_balance=Decimal("100000.00"))
    qb_high = QuoteBar(symbol="sh.600030", trade_date="2026-12-02", open=Decimal("10.50"), price=Decimal("10.50"), prev_close=Decimal("10.00"))
    qb_ok = QuoteBar(symbol="sh.600030", trade_date="2026-12-02", open=Decimal("9.90"), price=Decimal("9.90"), prev_close=Decimal("10.00"))
    buy_lim = OrderRequest(order_id=1, bot_id="b1", trade_date="2026-12-02", symbol="sh.600030", side="BUY", order_type="LIMIT", qty=100, cond_high=Decimal("10.00"))
    assert try_match(buy_lim, qb_high, pf).status == "WAIT"
    dec_buy = try_match(buy_lim, qb_ok, pf)
    assert dec_buy.status == "FILLED"
    pf = unlock_t1_positions(apply_fill(pf, dec_buy, "2026-12-02"), "2026-12-03")
    sell_lim = OrderRequest(order_id=2, bot_id="b1", trade_date="2026-12-03", symbol="sh.600030", side="SELL", order_type="LIMIT", qty=100, cond_low=Decimal("10.50"))
    qb_low = QuoteBar(symbol="sh.600030", trade_date="2026-12-03", open=Decimal("10.20"), price=Decimal("10.20"), prev_close=Decimal("9.90"))
    qb_sell_ok = QuoteBar(symbol="sh.600030", trade_date="2026-12-03", open=Decimal("10.60"), price=Decimal("10.60"), prev_close=Decimal("9.90"))
    assert try_match(sell_lim, qb_low, pf).status == "WAIT"
    assert try_match(sell_lim, qb_sell_ok, pf).status == "FILLED"


def test_mcp_trader_odd_lot_and_shortfall(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    ledger.init_arena(challenger_ids=("challenger",), started_date="2026-12-01")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'challenger', 'sh.600030', 250, '10.0000', '2026-11-20', '2026-11-21', '0.00')"
        )
    odd_rej = submit_order(db_path, "A:challenger", "sh.600030", "SELL", 150, "MARKET", trade_date="2026-12-02")
    assert odd_rej["ok"] is False and "SELL_ODD_LOT_MUST_BE_FULL" in odd_rej["reject_reason"]
    odd_ok = submit_order(
        db_path, "A:challenger", "sh.600030", "SELL", 250, "MARKET",
        trade_date="2026-12-02", expected_price=10.50,
        quote={"open": 10.50, "price": 10.50, "close": 10.50, "prev_close": 10.00, "trade_date": "2026-12-02"},
        execute_now=True,
    )
    assert odd_ok["ok"] is True
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT shortfall_bps FROM shadow_orders WHERE order_id = ?", (odd_ok["order_id"],)).fetchone()[0] is not None


def test_track_b_slot_and_price_cap(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow.db"
    ledger = ShadowLedger(db_path)
    ledger.init_arena(challenger_ids=("challenger",), started_date="2026-12-01")
    cap_rej = submit_order(
        db_path, "B:challenger", "sh.600030", "BUY", 100, "MARKET", trade_date="2026-12-02",
        quote={"open": 29.60, "price": 29.60, "close": 29.60, "prev_close": 29.00, "trade_date": "2026-12-02"}, execute_now=True,
    )
    assert cap_rej["ok"] is False and "TRACK_B_BUY_PRICE_CAP_EXCEEDED" in cap_rej["reject_reason"]
    assert submit_order(
        db_path, "B:challenger", "sh.600030", "BUY", 100, "MARKET", trade_date="2026-12-02",
        quote={"open": 20.00, "price": 20.00, "close": 20.00, "prev_close": 20.00, "trade_date": "2026-12-02"}, execute_now=True,
    )["ok"] is True
    b_slot_rej = submit_order(
        db_path, "B:challenger", "sh.601225", "BUY", 100, "MARKET", trade_date="2026-12-02",
        quote={"open": 15.00, "price": 15.00, "close": 15.00, "prev_close": 15.00, "trade_date": "2026-12-02"}, execute_now=True,
    )
    assert b_slot_rej["ok"] is False and b_slot_rej["reject_reason"] == "MAX_SLOT_1_OCCUPIED"
    s_cap = ledger.run_shadow_session(
        "2026-12-03",
        {"sh.600030": {"open": 29.80, "price": 29.80, "close": 29.80, "prev_close": 29.00, "trade_date": "2026-12-03"}},
        orders_by_arm={("B", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 100)]},
    )
    assert s_cap.rejects_count >= 1
    with closing(sqlite3.connect(db_path)) as conn:
        rej_reason = conn.execute(
            "SELECT reject_reason FROM shadow_orders WHERE trade_date='2026-12-03' AND track='B' AND arm_id='incumbent'"
        ).fetchone()[0]
        assert "TRACK_B_BUY_PRICE_CAP_EXCEEDED" in rej_reason


def test_fifo_lot_cost_basis_for_realized_pnl() -> None:
    pos = PositionState(
        symbol="sh.600030",
        lots=[
            Lot(qty=100, cost_price=Decimal("10.0000"), buy_date="2026-12-01", unlock_after_date="2026-12-01"),
            Lot(qty=100, cost_price=Decimal("20.0000"), buy_date="2026-12-02", unlock_after_date="2026-12-02"),
        ],
    )
    pos.recompute_aggregates(trade_date="2026-12-02")
    assert pos.avg_cost == Decimal("15.0000")
    assert pos.sellable_qty == 100

    pf = PortfolioState(
        bot_id="b1",
        initial_cash=Decimal("100000.00"),
        cash_balance=Decimal("97000.00"),
        positions={"sh.600030": pos},
    )
    qb = QuoteBar(symbol="sh.600030", trade_date="2026-12-02", open=Decimal("12.00"), price=Decimal("12.00"), prev_close=Decimal("11.00"))
    sell_req = OrderRequest(order_id=10, bot_id="b1", trade_date="2026-12-02", symbol="sh.600030", side="SELL", order_type="MARKET", qty=100)
    dec = try_match(sell_req, qb, pf, slippage_rate=Decimal("0"))
    assert dec.status == "FILLED"
    pf_after = apply_fill(pf, dec, "2026-12-02")
    rt = pf_after.realized_trades[-1]
    assert rt.entry_avg_cost == Decimal("10.0000")
    assert rt.gross_pnl == Decimal("200.00")
