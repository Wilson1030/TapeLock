from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from tapelock.cli import main as cli_main
from tapelock.intel import ensure_intel_schema
from tapelock.mcp_trader import get_orders, get_portfolio
from tapelock.migrate import _MIGRATION_SCHEMA_SQL, reconcile_legacy_shadow
from tapelock.shadow import ShadowLedger

_SIM_SCHEMA_SQL = """
CREATE TABLE bots (
    bot_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    model_name TEXT NOT NULL,
    thinking_level TEXT NOT NULL,
    initial_cash REAL NOT NULL,
    cash_balance REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE TABLE positions (
    bot_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    total_qty INTEGER NOT NULL,
    sellable_qty INTEGER NOT NULL,
    avg_cost REAL NOT NULL,
    PRIMARY KEY (bot_id, symbol)
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    bot_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    qty INTEGER NOT NULL,
    cond_low REAL,
    cond_high REAL,
    exec_price REAL,
    fee REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    reject_reason TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL,
    invalidation_rule TEXT NOT NULL,
    created_at TEXT NOT NULL,
    filled_at TEXT
);
"""


def _create_legacy_sim_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(_SIM_SCHEMA_SQL)
    conn.executemany(
        "INSERT INTO bots (bot_id, track, model_name, thinking_level, initial_cash, cash_balance, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("A1", "MAIN_100K", "ModelA", "high", 100000.0, 31336.02, "ACTIVE"),
            ("A2", "MAIN_100K", "ModelA", "high", 100000.0, 94605.05, "ACTIVE"),
            ("A4", "MAIN_100K", "ModelA", "high", 100000.0, 24233.20, "ACTIVE"),
            ("B1", "SMALL_3K", "ModelB", "medium", 3000.0, 2879.69, "ACTIVE"),
        ],
    )
    conn.executemany(
        "INSERT INTO positions (bot_id, symbol, total_qty, sellable_qty, avg_cost) VALUES (?, ?, ?, ?, ?)",
        [
            ("A1", "000858", 300, 300, 73.96),
            ("A2", "000400", 200, 200, 26.75),
            ("A4", "601179", 1300, 0, 10.77),
            ("A4", "600489", 600, 600, 18.1375),
            ("B1", "000938", 0, 0, 25.00),
        ],
    )
    conn.executemany(
        "INSERT INTO orders (trade_date, bot_id, symbol, side, order_type, qty, cond_low, cond_high, exec_price, fee, status, reject_reason, reason, invalidation_rule, created_at, filled_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("2026-12-14", "A2", "002281", "SELL", "PRICE_BELOW", 100, None, 104.0, 104.0, 5.0, "FILLED", "", "old fill", "", "2026-12-14T09:30:00+08:00", "2026-12-14T10:00:00+08:00"),
            ("2026-12-15", "A1", "000858", "SELL", "PRICE_BELOW", 300, None, 76.05, None, 0.0, "PENDING", "", "A1 stop 000858", "", "2026-12-15T08:25:00+08:00", None),
            ("2026-12-15", "A2", "000400", "SELL", "PRICE_BELOW", 200, None, 26.05, None, 0.0, "PENDING", "", "A2 stop 000400", "", "2026-12-15T08:30:00+08:00", None),
        ],
    )
    conn.commit()
    conn.close()


def _create_drifted_shadow_db(path: Path) -> None:
    ShadowLedger(path).init_arena()
    conn = sqlite3.connect(str(path))
    conn.executescript(_MIGRATION_SCHEMA_SQL)
    ensure_intel_schema(conn)
    conn.executemany(
        "INSERT INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, cash_balance, total_fees, total_dividend_tax, started_date, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("A", "A1", "migrated_bot", "100000.00", "100000.00", "58588.02", "0.00", "0.00", "2026-11-27", "2026-12-14T15:00:00+08:00"),
            ("A", "A2", "migrated_bot", "100000.00", "100000.00", "89260.42", "0.00", "0.00", "2026-11-27", "2026-12-14T15:00:00+08:00"),
            ("A", "A4", "migrated_bot", "100000.00", "100000.00", "15893.39", "0.00", "0.00", "2026-11-27", "2026-12-14T15:00:00+08:00"),
            ("B", "B1", "migrated_bot", "3000.00", "3000.00", "2889.83", "0.00", "0.00", "2026-11-27", "2026-12-14T15:00:00+08:00"),
        ],
    )
    conn.executemany(
        "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) VALUES (?, ?, ?, ?, ?, ?, ?, '0.00')",
        [("A", "A2", "sz.002281", 100, "108.42", "2026-12-09", "2026-12-09"), ("A", "A1", "sz.000858", 100, "70.00", "2026-12-09", "2026-12-09")],
    )
    conn.executemany(
        "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, cond_low, cond_high, status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reject_reason, reason, submitted_at, settled_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, 0, 0.0, 0.0, 0.0, NULL, '', ?, ?, NULL)",
        [
            ("2026-12-09", "A", "A2", "sz.002281", "SELL", "PRICE_BELOW", 100, None, 104.0, "WAIT", "ghost wait", "2026-12-09T09:00:00+08:00"),
            ("2026-12-14", "A", "A2", "sz.000400", "BUY", "RANGE", 200, 26.35, 26.75, "WAIT", "stale buy wait", "2026-12-14T09:00:00+08:00"),
            ("2026-12-14", "A", "A1", "sz.000858", "SELL", "PRICE_BELOW", 300, None, 75.10, "PENDING", "stale pending", "2026-12-14T09:00:00+08:00"),
        ],
    )
    conn.execute("INSERT INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, total_equity, daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) VALUES ('2026-12-14', 'A', 'A1', '58588.02', '40000.00', '98588.02', 0.0, 0.0, -0.0141, '10.00', 'GOOD', '', '2026-12-14T15:05:00+08:00')")
    conn.execute("INSERT INTO migrated_playbooks (track, arm_id, version, content_md, nav_at_update, created_at) VALUES ('A', 'A1', 1, '# Playbook v1', 100000.0, '2026-12-01T00:00:00+08:00')")
    conn.execute("INSERT INTO intel_audit_reviews (review_key, report_date, report_type, title, summary, content_md, source, created_at) VALUES ('daily:2026-12-14', '2026-12-14', 'daily', 'Daily Audit', 'summary', 'Keep this review', 'test', '2026-12-14T16:00:00+08:00')")
    conn.commit()
    conn.close()


def _pf_summary(shadow_db: Path, bot_id: str) -> tuple:
    pf = get_portfolio(shadow_db, bot_id, trade_date="2026-12-15")
    pos = sorted((p["symbol"], p["total_qty"], p["sellable_qty"], p["avg_cost"]) for p in pf["positions"])
    pend = sorted((o["symbol"], o["order_type"], o["cond_high"]) for o in pf["pending_orders"])
    return pf["cash_balance"], pos, pend


def _assert_portfolios_reconciled(shadow_db: Path) -> None:
    actual = {bid: _pf_summary(shadow_db, bid) for bid in ("A1", "A2", "A4", "B1")}
    expected = {
        "A1": (31336.02, [("sz.000858", 300, 300, 73.96)], [("sz.000858", "PRICE_BELOW", 76.05)]),
        "A2": (94605.05, [("sz.000400", 200, 200, 26.75)], [("sz.000400", "PRICE_BELOW", 26.05)]),
        "A4": (24233.20, [("sh.600489", 600, 600, 18.1375), ("sh.601179", 1300, 0, 10.77)], []),
        "B1": (2879.69, [], []),
    }
    assert actual == expected


def _assert_orders_and_history_preserved(shadow_db: Path) -> None:
    wait_orders = get_orders(shadow_db, "A2", status="WAIT")["orders"]
    expired_a2 = get_orders(shadow_db, "A2", status="EXPIRED")["orders"]
    chk = sqlite3.connect(str(shadow_db))
    counts = (
        chk.execute("SELECT COUNT(*) FROM shadow_daily_nav").fetchone()[0],
        chk.execute("SELECT COUNT(*) FROM migrated_playbooks").fetchone()[0],
        chk.execute("SELECT COUNT(*) FROM intel_audit_reviews").fetchone()[0],
    )
    chk.close()
    assert (len(wait_orders), len(expired_a2), {o["reject_reason"] for o in expired_a2}, counts) == (
        0, 2, {"legacy_reconcile_cleanup"}, (1, 1, 1),
    )


def test_reconcile_legacy_shadow_and_idempotency(tmp_path: Path, capsys) -> None:
    sim_db, shadow_db = tmp_path / "sim_trading.db", tmp_path / "shadow.db"
    _create_legacy_sim_db(sim_db)
    _create_drifted_shadow_db(shadow_db)

    rc = cli_main(["reconcile-legacy", "--source-db", str(sim_db), "--target-db", str(shadow_db), "--trade-date", "2026-12-15"])
    payload = json.loads(capsys.readouterr().out)
    backup_path = Path(payload["backup_path"])
    assert (rc, payload["bots_reconciled"], payload["cash_updated"], payload["positions_replaced"],
            payload["orders_expired"], payload["orders_inserted"], payload["idempotent_noop"],
            backup_path.exists(), backup_path.parent == shadow_db.parent / "backups") == (0, 4, 4, 3, 3, 2, False, True, True)

    _assert_portfolios_reconciled(shadow_db)
    _assert_orders_and_history_preserved(shadow_db)

    rep2 = reconcile_legacy_shadow(sim_db, shadow_db, trade_date="2026-12-15")
    assert (rep2.idempotent_noop, rep2.cash_updated, rep2.positions_replaced, rep2.orders_expired,
            rep2.orders_inserted, len(get_orders(shadow_db, "A2", status="EXPIRED")["orders"])) == (True, 0, 0, 0, 0, 2)
