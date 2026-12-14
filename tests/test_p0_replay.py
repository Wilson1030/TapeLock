"""P0 replay parity and closing-auction tests against D:\\Orca\\ashare_sim\\data\\sim_trading.db."""

from decimal import Decimal
from pathlib import Path
import sqlite3
import pytest

from tapelock.migrate import _open_source_snapshot  # CHANGED
from tapelock.replay import DEFAULT_ASHARE_SIM_DB, run_replay


@pytest.fixture(scope="module")  # CHANGED
def historical_replay_db():
    if not DEFAULT_ASHARE_SIM_DB.exists():
        pytest.fail(f"Required read-only sim_trading.db not found at {DEFAULT_ASHARE_SIM_DB}")
    with _open_source_snapshot(DEFAULT_ASHARE_SIM_DB) as snapshot:
        # Pin the order counts and settled replay sessions on the private copy.
        with snapshot:
            snapshot.execute("DELETE FROM orders WHERE trade_date > ?", ("2026-12-04",))
            snapshot.execute("DELETE FROM daily_nav WHERE trade_date > ?", ("2026-12-04",))
        yield Path(snapshot.execute("PRAGMA database_list").fetchone()[2])


def test_six_day_replay_source_coverage_and_no_fill_leakage(historical_replay_db):  # CHANGED
    report = run_replay(historical_replay_db, start_date="2026-11-27")  # CHANGED
    expected_dates = ["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    cov_27 = report.source_coverage["2026-11-27"]
    exact_bots = {"A2", "A3", "A4", "A6", "B1", "B2", "B3"}
    assert (report.trade_dates, len(report.bot_ids), len(report.rows)) == (expected_dates, 10, 60)
    assert (cov_27.source_mode, cov_27.quote_ticks_count) == ("eod_prices_only", 0)
    assert all(report.source_coverage[dt].source_mode == "quote_ticks" for dt in expected_dates[1:])
    assert all(r.abs_bps == Decimal("0.0000") for r in report.rows if r.bot_id in exact_bots)
    assert all(r.settle_quality == "CLEAN" for r in report.rows)


def test_tick_covered_five_day_replay_zero_bps_parity(historical_replay_db):  # CHANGED
    report = run_replay(historical_replay_db, start_date="2026-11-30", max_bps_threshold=Decimal("3.0"))
    assert (len(report.rows), report.replayed_fills, report.live_fills) == (50, 70, 70)
    assert report.fill_count_diffs == []
    assert report.max_abs_bps == Decimal("0.0000")


# CHANGED
def test_default_replay_reports_no_source_ticks_outside_parity(historical_replay_db):
    report = run_replay(historical_replay_db, max_bps_threshold=Decimal("3.0"))
    uncovered = report.source_coverage["2026-11-27"]
    assert (uncovered.source_mode, uncovered.quote_ticks_count) == ("unverified_no_source_ticks", 0)
    assert sorted({row.trade_date for row in report.rows}) == [
        "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04",
    ]
    assert sum(cov.quote_ticks_count for cov in report.source_coverage.values()) == 17774
    assert (len(report.rows), report.replayed_fills, report.live_fills) == (50, 70, 70)
    assert (report.max_abs_bps, report.fill_count_diffs) == (Decimal("0.0000"), [])


def _create_closing_auction_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE bots (bot_id TEXT PRIMARY KEY, initial_cash REAL, status TEXT);
        CREATE TABLE daily_nav (trade_date TEXT, bot_id TEXT, total_equity REAL);
        CREATE TABLE daily_equity_breakdown (trade_date TEXT, bot_id TEXT, cash_balance REAL);
        CREATE TABLE eod_prices (trade_date TEXT, symbol TEXT, close_price REAL);
        CREATE TABLE quote_ticks (id INTEGER PRIMARY KEY, trade_date TEXT, ts TEXT, symbol TEXT, open REAL, price REAL, prev_close REAL, is_suspended INTEGER);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, trade_date TEXT, bot_id TEXT, symbol TEXT, side TEXT, order_type TEXT, qty INTEGER, cond_low REAL, cond_high REAL, exec_price REAL, fee REAL, status TEXT, reject_reason TEXT, reason TEXT, invalidation_rule TEXT, created_at TEXT, filled_at TEXT);
        INSERT INTO bots VALUES ('A1', 100000.0, 'ACTIVE');
        INSERT INTO daily_nav VALUES ('2026-12-01', 'A1', 100000.0);
        INSERT INTO daily_equity_breakdown VALUES ('2026-12-01', 'A1', 90000.0);
        INSERT INTO eod_prices VALUES ('2026-12-01', '600030', 25.00);
        INSERT INTO quote_ticks VALUES (1, '2026-12-01', '2026-12-01T14:58:00+08:00', '600030', 24.90, 25.00, 24.80, 0);
        INSERT INTO orders VALUES (1, '2026-12-01', 'A1', '600030', 'BUY', 'CLOSING_AUCTION', 100, NULL, NULL, NULL, 0.0, 'FILLED', '', '', '', '2026-12-01T14:57:30+08:00', NULL);
        """
    )
    conn.commit()
    conn.close()


def test_closing_auction_1458_tick_fills_in_replay(tmp_path: Path):
    db_path = tmp_path / "ca.db"
    _create_closing_auction_db(db_path)
    report = run_replay(db_path, archive_dir=None)
    assert (report.replayed_fills, report.fill_count_diffs) == (1, [])


# CHANGED
def test_first_tick_at_1458_uses_auction_price_with_slippage_and_clamp(tmp_path: Path):
    db_path = tmp_path / "ca_price.db"
    _create_closing_auction_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute("UPDATE quote_ticks SET open=10.00, price=10.30, prev_close=10.00")
            conn.execute("UPDATE orders SET cond_high=10.30")
            conn.execute("UPDATE eod_prices SET close_price=10.30")
            conn.execute("UPDATE daily_nav SET total_equity=99995.00")
            conn.execute("UPDATE daily_equity_breakdown SET cash_balance=98965.00")
    finally:
        conn.close()

    report = run_replay(db_path, archive_dir=None)
    assert (report.replayed_fills, report.fill_count_diffs) == (1, [])
    assert report.rows[0].replayed_cash == Decimal("98965.00")  # 100000 - 100 * 10.30 - 5
    assert report.max_abs_bps == Decimal("0.0000")
