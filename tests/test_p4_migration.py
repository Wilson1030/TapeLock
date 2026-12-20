"""Offline deterministic P4 tests for migration, MCP trader/refiner, live intel, publish, dashboard, and scheduler."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal  # CHANGED
import asyncio  # CHANGED
import base64  # CHANGED
import gzip  # CHANGED
import hashlib
import json
import os
from pathlib import Path
import re  # CHANGED
import sqlite3
import subprocess
import tomllib
from types import SimpleNamespace  # CHANGED
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from tapelock.action_card import build_0845_preview, build_1440_action_card
from tapelock.cli import main as cli_main
from tapelock.dashboard import DashboardConfig, DashboardState, build_dashboard_html, load_dashboard_state
from tapelock.events import EventFeature, EventType
from tapelock import intel as intel_mod
from tapelock import mcp_refiner as refiner_mod  # CHANGED
from tapelock.intel import IntelStore, build_daily_postmortem_summary, build_weekend_review_summary, collect_cctv_briefing, compute_main_board_breadth
from tapelock.judge import TrialLedger
from tapelock.lake import LakeManager
from tapelock.models import PortfolioState, PositionState  # CHANGED
from tapelock.mcp_refiner import audit_candidate_formula, bind_candidate_shadow_arm, check_promotion_gate, create_refiner_mcp_server, evaluate_candidate_from_lake, evaluate_candidate_strategy, get_postmortem_package, list_trials, save_postmortem_review
from tapelock.mcp_trader import cancel_order, create_trader_mcp_server, get_bot_performance, get_intel_briefing, get_live_quotes, get_orders, get_portfolio, read_playbook, save_playbook, submit_order
from tapelock.migrate import migrate_ashare_sim
from tapelock.publish import REPO_ROOT, publish_to_github_pages
from tapelock.sandbox import build_anonymized_panel
from tapelock.scheduler import DailyScheduler, SchedulerConfig, is_ashare_trading_day
from tapelock.shadow import ShadowLedger
from tests.test_p3_dashboard import _assert_no_third_party_brands, _assert_v6_motion, _assert_v6_structure, _dashboard_client_payload  # CHANGED

BJT = timezone(timedelta(hours=8))

_SYNTH_SCHEMA_SQL = """
CREATE TABLE bots (bot_id TEXT PRIMARY KEY, track TEXT NOT NULL, model_name TEXT NOT NULL, thinking_level TEXT NOT NULL, initial_cash REAL NOT NULL, cash_balance REAL NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE');
CREATE TABLE positions (bot_id TEXT NOT NULL, symbol TEXT NOT NULL, total_qty INTEGER NOT NULL, sellable_qty INTEGER NOT NULL, avg_cost REAL NOT NULL, PRIMARY KEY (bot_id, symbol));
CREATE TABLE daily_nav (trade_date TEXT NOT NULL, bot_id TEXT NOT NULL, total_equity REAL NOT NULL, cum_return REAL NOT NULL, max_drawdown REAL NOT NULL, total_fees REAL NOT NULL, fee_erosion_ratio REAL NOT NULL, PRIMARY KEY (trade_date, bot_id));
CREATE TABLE daily_equity_breakdown (trade_date TEXT NOT NULL, bot_id TEXT NOT NULL, cash_balance REAL NOT NULL, market_value REAL NOT NULL, total_equity REAL NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (trade_date, bot_id));
CREATE TABLE orders (order_id INTEGER PRIMARY KEY AUTOINCREMENT, trade_date TEXT NOT NULL, bot_id TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, order_type TEXT NOT NULL, qty INTEGER NOT NULL, cond_low REAL, cond_high REAL, exec_price REAL, fee REAL NOT NULL DEFAULT 0.0, status TEXT NOT NULL, reject_reason TEXT NOT NULL DEFAULT '', reason TEXT NOT NULL, invalidation_rule TEXT NOT NULL, created_at TEXT NOT NULL, filled_at TEXT, stop_price REAL, exit_type TEXT);
CREATE TABLE trades (trade_id INTEGER PRIMARY KEY AUTOINCREMENT, bot_id TEXT NOT NULL, symbol TEXT NOT NULL, open_order_id INTEGER, close_order_id INTEGER NOT NULL, qty INTEGER NOT NULL, entry_avg_cost REAL NOT NULL, exit_price REAL NOT NULL, gross_pnl REAL NOT NULL, fees REAL NOT NULL, net_pnl REAL NOT NULL, holding_days INTEGER NOT NULL DEFAULT 0, reason_open TEXT NOT NULL DEFAULT '', reason_close TEXT NOT NULL DEFAULT '', invalidation_rule TEXT NOT NULL DEFAULT '', entry_date TEXT NOT NULL DEFAULT '', exit_date TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE eod_prices (trade_date TEXT NOT NULL, symbol TEXT NOT NULL, close_price REAL NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (trade_date, symbol));
CREATE TABLE playbooks (id INTEGER PRIMARY KEY AUTOINCREMENT, bot_id TEXT NOT NULL, version INTEGER NOT NULL, content_md TEXT NOT NULL, nav_at_update REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE review_reports (report_id INTEGER PRIMARY KEY AUTOINCREMENT, report_date TEXT NOT NULL, report_type TEXT NOT NULL, title TEXT NOT NULL, content_md TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE trade_postmortems (postmortem_id INTEGER PRIMARY KEY AUTOINCREMENT, trade_id INTEGER NOT NULL UNIQUE, bot_id TEXT NOT NULL, symbol TEXT NOT NULL, holding_days INTEGER NOT NULL, pnl_pct REAL NOT NULL, csi300_pct REAL, excess_pct REAL, mfe_pct REAL, mae_pct REAL, stop_breached INTEGER NOT NULL DEFAULT 0, limit_down_blocked INTEGER NOT NULL DEFAULT 0, exit_type TEXT NOT NULL DEFAULT '', attr_tag TEXT NOT NULL, rule_reason TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE daily_indices (trade_date TEXT NOT NULL, code TEXT NOT NULL, name TEXT NOT NULL, prev_close REAL, open_price REAL, close_price REAL NOT NULL, pct_chg REAL NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (trade_date, code));
CREATE TABLE daily_market_breadth (trade_date TEXT PRIMARY KEY, total INTEGER NOT NULL, advancers INTEGER NOT NULL, decliners INTEGER NOT NULL, flat INTEGER NOT NULL, limit_up INTEGER NOT NULL, limit_down INTEGER NOT NULL, sentiment_json TEXT NOT NULL, updated_at TEXT NOT NULL);
"""

_SYNTH_BOTS = [
    ("A1", "MAIN_100K", "deepseek v4 flash", "High", 100000.0, 59257.10),
    ("A2", "MAIN_100K", "Mimov2.6pro", "High", 100000.0, 100994.72),
    ("A3", "MAIN_100K", "glm5.3flash", "High", 100000.0, 99486.78),
    ("A4", "MAIN_100K", "gemini 4 hydrogen", "High", 100000.0, 82000.00),
    ("A5", "MAIN_100K", "gemini 4 neon", "Medium", 100000.0, 102148.98),
    ("A6", "MAIN_100K", "deepseek v4 flash", "Low", 100000.0, 75000.00),
    ("A7", "MAIN_100K", "gemini 4 hydrogen", "Medium", 100000.0, 96011.41),
    ("B1", "SMALL_3K", "Mimov2.6pro", "High", 3000.0, 1992.28),
    ("B2", "SMALL_3K", "glm5.3flash", "High", 3000.0, 2964.32),
    ("B3", "SMALL_3K", "gemini 4 neon", "Medium", 3000.0, 3195.58),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_nav_and_eod(conn: sqlite3.Connection) -> None:
    for dt, mult in (("2026-12-02", 1.0), ("2026-12-03", 1.005), ("2026-12-04", 1.012)):
        for idx, (bid, _, _, _, init_cash, cash_bal) in enumerate(_SYNTH_BOTS):
            eq = round(init_cash * (mult + (idx - 4) * 0.003), 2)
            mv = round(max(0.0, eq - cash_bal), 2)
            conn.execute("INSERT INTO daily_nav VALUES (?, ?, ?, ?, 0.01, 10.0, 0.0001)", (dt, bid, eq, round(eq / init_cash - 1.0, 6)))
            conn.execute("INSERT INTO daily_equity_breakdown VALUES (?, ?, ?, ?, ?, ?)", (dt, bid, round(eq - mv, 2), mv, eq, f"{dt}T15:30:00+08:00"))
    for sym, px in (("000858", 75.00), ("601225", 27.30), ("600601", 9.90)):
        conn.execute("INSERT INTO eod_prices VALUES ('2026-12-04', ?, ?, '2026-12-04T15:30:00+08:00')", (sym, px))


def _create_synthetic_ashare_sim_db(db_path: Path, *, include_non_main_board: bool = False) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.executescript(_SYNTH_SCHEMA_SQL)
        conn.executemany("INSERT INTO bots (bot_id, track, model_name, thinking_level, initial_cash, cash_balance) VALUES (?, ?, ?, ?, ?, ?)", _SYNTH_BOTS)
        conn.executemany(
            "INSERT INTO orders (trade_date, bot_id, symbol, side, order_type, qty, cond_low, cond_high, exec_price, fee, status, reason, invalidation_rule, created_at, filled_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("2026-12-02", "A1", "000858", "BUY", "RANGE", 300, 73.0, 74.5, 73.96, 5.55, "FILLED", "内需龙头放量", "跌破70", "2026-12-02T10:00:00+08:00", "2026-12-02T10:05:00+08:00"),
                ("2026-12-04", "A1", "601225", "BUY", "RANGE", 600, 26.8, 27.2, 27.10, 5.00, "FILLED", "煤炭期货新高", "跌破25", "2026-12-04T14:30:00+08:00", "2026-12-04T14:31:00+08:00"),
                ("2026-12-02", "A2", "600030", "BUY", "MARKET", 200, None, None, 25.00, 5.00, "FILLED", "券商波段", "跌破23", "2026-12-02T09:35:00+08:00", "2026-12-02T09:36:00+08:00"),
                ("2026-12-04", "A2", "600030", "SELL", "MARKET", 200, None, None, 30.00, 8.00, "FILLED", "止盈离场", "", "2026-12-04T14:35:00+08:00", "2026-12-04T14:36:00+08:00"),
                ("2026-12-04", "B1", "600601", "BUY", "RANGE", 100, 9.40, 9.80, 9.75, 5.00, "FILLED", "回踩低吸", "跌破9.0", "2026-12-04T14:30:00+08:00", "2026-12-04T14:32:00+08:00"),
            ],
        )
        pos_rows = [("A1", "000858", 300, 200, 73.96), ("A1", "601225", 600, 600, 27.10), ("B1", "600601", 100, 0, 9.75)]
        if include_non_main_board:
            pos_rows.append(("A4", "300750", 100, 100, 180.00))
        conn.executemany("INSERT INTO positions VALUES (?, ?, ?, ?, ?)", pos_rows)
        conn.execute("INSERT INTO trades (bot_id, symbol, open_order_id, close_order_id, qty, entry_avg_cost, exit_price, gross_pnl, fees, net_pnl, holding_days, reason_open, reason_close, entry_date, exit_date, created_at) VALUES ('A2', '600030', 3, 4, 200, 25.00, 30.00, 1000.0, 13.0, 987.0, 2, '券商波段', '止盈离场', '2026-12-02', '2026-12-04', '2026-12-04T14:36:00+08:00')")
        _seed_nav_and_eod(conn)
        conn.executemany(
            "INSERT INTO playbooks (bot_id, version, content_md, nav_at_update, created_at) VALUES (?, ?, ?, ?, ?)",
            [("A1", 2, "控制回撤", 97500.0, "2026-12-03T16:00:00+08:00"), ("A1", 3, "顺势低吸，严守T+1纪律", 97933.1, "2026-12-04T16:00:00+08:00"), ("B1", 2, "微盘精选龙头", 3010.0, "2026-12-04T16:00:00+08:00")],
        )
        conn.executemany(
            "INSERT INTO review_reports (report_date, report_type, title, content_md, created_at) VALUES (?, ?, ?, ?, ?)",
            [
                ("2026-12-04", "daily", "【A股研报 2026-12-04】", "主板缩量震荡，高股息与煤炭领涨。", "2026-12-04T16:10:00+08:00"),
                ("2026-12-05", "weekend", "【周末复盘会 2026-12-05】", "全周十位选手复盘：纪律与轮动切换总结。", "2026-12-05T10:30:00+08:00"),
            ],
        )
        conn.execute("INSERT INTO trade_postmortems (trade_id, bot_id, symbol, holding_days, pnl_pct, csi300_pct, excess_pct, mfe_pct, mae_pct, attr_tag, rule_reason, created_at) VALUES (1, 'A2', '600030', 2, 0.1974, 0.01, 0.1874, 0.20, -0.01, 'LOGIC_WIN', 'PROFIT_WITH_DISCIPLINE', '2026-12-04T16:15:00+08:00')")
        conn.execute("INSERT INTO daily_indices VALUES ('2026-12-04', 'sh000001', '上证指数', 3380.0, 3385.0, 3402.5, 0.6657, '2026-12-04T15:05:00+08:00')")
        conn.execute("INSERT INTO daily_market_breadth VALUES ('2026-12-04', 3200, 2100, 980, 120, 65, 8, '{}', '2026-12-04T15:05:00+08:00')")
        conn.commit()


def _assert_migrated_portfolios(tgt_db: Path) -> None:
    pos_a1 = {p["symbol"]: p for p in get_portfolio(tgt_db, "A1", trade_date="2026-12-04")["positions"]}
    assert (pos_a1["sz.000858"]["total_qty"], pos_a1["sz.000858"]["sellable_qty"]) == (300, 200)
    assert pos_a1["sz.000858"]["avg_cost"] == pytest.approx(73.96)
    assert get_portfolio(tgt_db, "B1", trade_date="2026-12-04")["positions"][0]["sellable_qty"] == 0
    assert get_portfolio(tgt_db, "B1", trade_date="2026-12-07")["positions"][0]["sellable_qty"] == 100
    assert "SELL_ONLY_LEGACY_SYMBOL" in submit_order(tgt_db, "A4", "300750", "BUY", 100, trade_date="2026-12-07")["reject_reason"]
    assert submit_order(tgt_db, "A4", "300750", "SELL", 100, trade_date="2026-12-07")["ok"] is True


def test_option_a_migration_10_bots_idempotent_and_sell_only_legacy(tmp_path: Path):
    src_db, tgt_db = tmp_path / "sim_trading.db", tmp_path / "shadow.db"
    _create_synthetic_ashare_sim_db(src_db, include_non_main_board=True)
    src_sha_before = _sha256_file(src_db)

    rep1 = migrate_ashare_sim(src_db, tgt_db)
    counts = (rep1.bots_migrated, rep1.positions_migrated, rep1.nav_rows_migrated, rep1.orders_migrated, rep1.trades_migrated, rep1.reviews_migrated, rep1.playbooks_migrated)
    assert counts == (10, 4, 30, 5, 1, 2, 3)
    assert rep1.sell_only_legacy_symbols == ["sz.300750"] and rep1.idempotent_noop is False
    assert _sha256_file(src_db) == src_sha_before and not (tmp_path / "sim_trading.db-wal").exists()

    _assert_migrated_portfolios(tgt_db)
    rep2 = migrate_ashare_sim(src_db, tgt_db)
    assert (rep2.idempotent_noop, rep2.bots_migrated, rep2.playbooks_migrated) == (True, 0, 0)
    assert len(ShadowLedger(tgt_db).list_arms()) == 10


def _seed_benchmarks(tgt_db: Path) -> None:
    ShadowLedger(tgt_db).init_arena(challenger_ids=(), started_date="2026-11-27")
    with closing(sqlite3.connect(tgt_db)) as conn, conn:
        for dt in ("2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"):
            conn.execute("INSERT OR IGNORE INTO shadow_daily_nav VALUES (?, 'A', 'passive_null', 10000.0, 90000.0, 100500.0, 0.001, 0.005, 0.005, 0.0, 'CLEAN', '', '2026-12-04T15:30:00+08:00')", (dt,))
            conn.execute("INSERT OR IGNORE INTO shadow_daily_nav VALUES (?, 'A', 'cash', 100000.0, 0.0, 100000.0, 0.0, 0.0, 0.0, 0.0, 'CLEAN', '', '2026-12-04T15:30:00+08:00')", (dt,))


def _resolve_smoke_source(tmp_path: Path) -> tuple[Path, Path | None]:
    real_db = Path(r"D:\Orca\ashare_sim\data\sim_trading.db")
    real_cfg = Path(r"D:\Orca\ashare_sim\config.py")
    if real_db.exists():
        return real_db, (real_cfg if real_cfg.exists() else None)
    src_db = tmp_path / "fallback_sim.db"
    _create_synthetic_ashare_sim_db(src_db)
    return src_db, None


def _assert_smoke_dashboard_html(tgt_db: Path) -> None:
    _seed_benchmarks(tgt_db)
    state = load_dashboard_state(shadow_db=tgt_db, trade_date="2026-12-04")
    state.trial_ledger = {
        "n_trials": 1,
        "trials": [{"trial_seq": 1, "candidate_id": "cand-real-01", "strategy_family": "event_mom", "feature_mode": "combined", "j_pi": 0.012, "dsr": 0.96, "pbo": 0.12, "promoted": True, "lockbox_burned": False}],
        "lockbox_burns": [],
    }
    html_out = build_dashboard_html(state)
    assert len(html_out.encode("utf-8")) < 524_288
    styles = _dashboard_client_payload(html_out)["styles"]  # CHANGED
    for tok in ("overscroll-behavior: contain", "--series-c3:", "--series-c10:", 'id="review-modal"', 'id="bot-playbooks-section"', "data-review-idx=", "data-pb-bot=", "sky-leg-lbl", "hoverHalo"):
        assert tok in html_out or tok in styles  # CHANGED
    _assert_v6_structure(html_out)
    _assert_v6_motion(html_out)
    _assert_no_third_party_brands(html_out)


def test_real_ashare_sim_db_readonly_smoke_and_12_book_dashboard(tmp_path: Path):
    src_db, cfg_arg = _resolve_smoke_source(tmp_path)
    before_sha = _sha256_file(src_db)
    before_sidecars = sorted(p.name for p in src_db.parent.glob(f"{src_db.name}*"))
    tgt_db = tmp_path / "real_migrated.db"
    rep1 = migrate_ashare_sim(src_db, tgt_db, config_path=cfg_arg)
    assert rep1.bots_migrated == 10
    assert rep1.sell_only_legacy_symbols == []
    assert rep1.playbooks_migrated >= 3
    assert migrate_ashare_sim(src_db, tgt_db, config_path=cfg_arg).idempotent_noop is True
    assert _sha256_file(src_db) == before_sha
    assert sorted(p.name for p in src_db.parent.glob(f"{src_db.name}*")) == before_sidecars
    _assert_smoke_dashboard_html(tgt_db)


def _sample_quote(sym: str, dt: str, op: float, px: float, prev: float) -> Dict[str, Any]:
    return {"symbol": sym, "trade_date": dt, "open": op, "price": px, "prev_close": prev, "volume": 5000000, "amount": px * 5000000}


def _init_funded_trader_db(shadow_db: Path) -> None:
    ledger = ShadowLedger(shadow_db)
    ledger.init_arena()
    with closing(ledger._connect()) as conn, conn:
        conn.execute("UPDATE shadow_arms SET cash_balance = '750000.00' WHERE track = 'A' AND arm_id = 'incumbent'")


def _assert_trader_orders_and_playbooks(shadow_db: Path) -> None:
    assert submit_order(shadow_db, "A:incumbent", "sh.600030", "BUY", 150, trade_date="2026-07-06")["reject_reason"] == "BUY_LOT_NOT_MULTIPLE_OF_100"
    assert submit_order(shadow_db, "A:incumbent", "sh.600030", "BUY", 1000, order_type="MARKET", trade_date="2026-07-06", execute_now=True, quote=_sample_quote("sh.600030", "2026-07-06", 25.1, 25.5, 25.0))["status"] == "FILLED"
    assert "INSUFFICIENT_SELLABLE_QTY" in submit_order(shadow_db, "A:incumbent", "sh.600030", "SELL", 500, trade_date="2026-07-06")["reject_reason"]
    assert submit_order(shadow_db, "A:incumbent", "sh.600030", "SELL", 500, order_type="MARKET", trade_date="2026-07-07", execute_now=True, quote=_sample_quote("sh.600030", "2026-07-07", 26.0, 26.5, 25.5))["ok"] is True
    assert get_bot_performance(shadow_db, "A:incumbent")["net_realized_pnl"] > 0
    pend = submit_order(shadow_db, "A:incumbent", "sz.000001", "BUY", 200, order_type="RANGE", cond_low=10.0, cond_high=10.5, trade_date="2026-07-07")
    assert cancel_order(shadow_db, "A:incumbent", pend["order_id"])["ok"] is True
    assert cancel_order(shadow_db, "A:incumbent", pend["order_id"])["idempotent"] is True
    assert len(get_orders(shadow_db, "A:incumbent")["orders"]) == 3


def test_mcp_trader_p0_physics_and_zero_arbitrary_dogmas(tmp_path: Path):
    shadow_db = tmp_path / "trader.db"
    _init_funded_trader_db(shadow_db)
    raw_q = (
        'v_sh600030="1~中信证券~600030~25.50~25.00~25.10~1000~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~20260706144000~0.5~2.0~25.80~24.90~0~1000~2550~0";\n'
        'v_sh600519="1~*ST茅台样本~600519~100.00~100.00~100.00~1000~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~0~20260706144000~0.0~0.0~101.00~99.00~0~1000~10000~0";'
    )
    res_quote = get_live_quotes(["600030", "sh.600519", "sz.300750"], trade_date="2026-07-06", fetcher=lambda _u, _t: raw_q)
    assert res_quote["quotes"]["sh.600030"]["limit_up"] == pytest.approx(27.50)
    assert res_quote["quotes"]["sh.600519"]["limit_up"] == pytest.approx(110.00)
    assert len(res_quote["rejected_symbols"]) == 1
    _assert_trader_orders_and_playbooks(shadow_db)
    IntelStore(shadow_db).upsert_news_briefings([{"trade_date": "2026-07-07", "title": "推进设备更新", "summary": "支持制造业升级"}], trade_date="2026-07-07")
    assert len(get_intel_briefing(shadow_db, trade_date="2026-07-07")["news_briefing"]) == 1
    assert save_playbook(shadow_db, "A:incumbent", "顺势突破主升浪，严守T+1。")["version"] == 1
    assert read_playbook(shadow_db, "A:incumbent")["version"] == 1
    assert create_trader_mcp_server(shadow_db) is not None


def _build_synthetic_panel_df(n_days: int = 95) -> tuple[pd.DataFrame, List[EventFeature]]:
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    codes = ["sh.600000", "sh.600030", "sz.000001", "sz.000858"]
    rows, events, rng = [], [], np.random.default_rng(7)
    for j, code in enumerate(codes):
        px = 12.0 + j * 4.0
        for t, dt in enumerate(dates):
            prev = px
            px = round(max(5.0, prev * (1.0 + (0.004 if j == 1 else -0.0005) + float(rng.normal(0.0, 0.005)))), 2)
            rows.append({"trade_date": dt, "code": code, "open": round(prev * 1.001, 2), "high": round(max(prev, px) * 1.005, 2), "low": round(min(prev, px) * 0.995, 2), "close": px, "preclose": prev, "ex_rights_ref_price": prev, "amount": 5e8 + j * 1e7, "median_amount_20d": 5e8, "turn": 1.5, "tradestatus": 1, "is_main_board": True, "is_st_clean": False, "buy_eligible": True, "trading_days_listed": 500 + t})
            if j == 1 and t % 5 == 0:
                events.append(EventFeature(code=code, event_type=EventType.EARNINGS_REVISION, direction=1.0, magnitude=0.8, effective_trade_date=dt, first_seen_ts=f"{dt}T08:00:00+08:00", source_id=f"ev_{code}_{t}", ann_date=dt, title="业绩预增"))
    return pd.DataFrame(rows), events


def _assert_refiner_lockbox_and_gate(ledger_db: Path, shadow_db: Path, panel: Any) -> None:
    res = evaluate_candidate_strategy(ledger_db, panel=panel, source_code="def policy(panel):\n    return cs_rank(panel['ret_5d'] + panel['ev_earnings_revision'])\n", strategy_family="event_mom_p4", feature_mode="combined", train_min=20, test_block=10, embargo_days=40, burn_lockbox=True, lockbox_days=20)
    assert res["ok"] is True
    assert res["lockbox"]["burned"] is True
    assert len(res["wf_cv_splits"]) >= 1

    res2 = evaluate_candidate_strategy(ledger_db, panel=panel, source_code="def policy(panel):\n    return cs_rank(panel['ret_1d'])\n", strategy_family="event_mom_p4", feature_mode="numeric_only", burn_lockbox=True, lockbox_days=20)
    assert res2["lockbox"]["already_burned"] is True
    assert list_trials(ledger_db)["n_trials"] == 2
    gate = check_promotion_gate(ledger_db, shadow_db, res["candidate_id"])
    assert gate["eligible_for_live"] is False
    assert gate["shadow_gate_passed"] is False


def test_mcp_refiner_sandbox_trial_ledger_and_postmortem(tmp_path: Path):
    ledger_db, shadow_db = tmp_path / "trial_ledger.db", tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena()
    assert audit_candidate_formula("import os\ndef policy(panel):\n    return panel['ret_1d']\n")["valid"] is False
    assert audit_candidate_formula("def policy(panel):\n    x = '600030'\n    return panel['ret_1d']\n")["valid"] is False
    df, events = _build_synthetic_panel_df(n_days=95)
    panel = build_anonymized_panel(df, events, require_float_mcap=False)
    _assert_refiner_lockbox_and_gate(ledger_db, shadow_db, panel)
    assert save_postmortem_review(shadow_db, "2026-12-04", "weekend", "【周复盘】", "样本内执行纪律良好。")["ok"] is True
    assert len(get_postmortem_package(shadow_db, trade_date="2026-12-04")["audit_reviews"]) == 1
    assert create_refiner_mcp_server(ledger_db, shadow_db=shadow_db) is not None


def _checkpoint_and_strip_wal(db_path: Path) -> None:
    """Freeze the fixture into a sidecar-free snapshot (journal_mode=DELETE in the DB header).

    Wave 5 reverted the dashboard/intel ``immutable=1`` reader (it would miss live WAL writes),
    so the fixture itself must be non-WAL for the "no new files appeared" assertion to hold.
    """
    with closing(sqlite3.connect(db_path)) as c:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c.execute("PRAGMA journal_mode=DELETE;")
    for sfx in ("-wal", "-shm"):
        Path(str(db_path) + sfx).unlink(missing_ok=True)


def _assert_lake_badge_case(state: DashboardState, fake_lake: Dict[str, Any], expected_toks: tuple[str, ...]) -> None:
    html_case = build_dashboard_html(DashboardState(
        generated_at="2026-12-04T15:35:00+08:00", trade_date="2026-12-04", market_phase="已收盘",
        shadow_summary=state.shadow_summary, research=state.research, market_pulse=state.market_pulse, lake_stats=fake_lake,
    ))
    assert len(html_case.encode("utf-8")) < 524_288
    for tok in expected_toks:
        assert tok in html_case
    _assert_no_third_party_brands(html_case)


def _seed_sample_intel(store: IntelStore) -> None:
    coll = store.collect_all(
        "2026-12-04",
        cctv_fetcher=lambda dt, _to: [{"title": "国务院强调加快集成电路与设备更新", "summary": "支持半导体产业链自主可控", "program": "xwlb", "date": dt}],  # CHANGED
        macro_fetcher=lambda _u, _to: {"data": {"items": [{"title": "央行流动性投放", "content_text": "维持市场流动性充裕", "display_time": 1764810000, "score": 2}]}},
        indices_fetcher=lambda _u, _to: 'v_sh000001="1~上证指数~000001~3405.10~3380.00~3385.00";\nv_sz399001="1~深证成指~399001~10820.00~10700.00~10710.00";',
        breadth_fetcher=lambda: [{"symbol": "sh.600030", "name": "中信证券", "pct_chg": 3.5}, {"symbol": "sh.600519", "name": "贵州茅台", "pct_chg": 10.0}],
    )
    assert coll.news_briefing_count == 1
    assert coll.indices_count == 2
    assert store.poll_wscn_lives_incremental("2026-12-04", macro_fetcher=lambda _u, _to: {"data": {"items": [{"title": "盘中财政发力", "content_text": "专项债加速落地"}]}})["added"] == 1
    assert store.poll_wscn_lives_incremental("2026-12-04", macro_fetcher=lambda _u, _to: {"data": {"items": [{"title": "盘中财政发力", "content_text": "专项债加速落地"}]}})["changed"] is False


def test_intel_wscn_cctv_dashboard_and_lake_ingest_badges(tmp_path: Path):
    db_path = tmp_path / "intel_shadow.db"
    ShadowLedger(db_path).init_arena()
    assert compute_main_board_breadth([{"symbol": "sh.600001", "name": "ST样本", "pct_chg": 5.0}], trade_date="2026-07-03")["limit_up"] == 1
    assert compute_main_board_breadth([{"symbol": "sh.600001", "name": "ST样本", "pct_chg": 5.0}], trade_date="2026-07-06")["limit_up"] == 0

    store = IntelStore(db_path)
    _seed_sample_intel(store)
    build_daily_postmortem_summary(db_path, "2026-12-04", persist=True)
    build_weekend_review_summary(db_path, "2026-12-05", persist=True)
    assert store.collect_all("2026-12-05", cctv_fetcher=lambda *_: (_ for _ in ()).throw(ConnectionError("offline")), macro_fetcher=lambda *_: {}, indices_fetcher=lambda *_: "", breadth_fetcher=lambda: []).offline_fallback is True

    _checkpoint_and_strip_wal(db_path)
    before_files = sorted(os.listdir(tmp_path))
    state = load_dashboard_state(shadow_db=db_path, trade_date="2026-12-04")
    assert os.listdir(tmp_path) == before_files
    assert state.research["macro_news"][0]["source"] == "华尔街见闻"

    for fake_lake, expected_toks in (
        ({"connected": True, "date_max": "2026-12-04", "last_sync_date": "2026-12-04", "last_sync_status": "健康"}, ("今日已入库", "dot-green", "已入库 (2026-12-04)")),
        ({"connected": True, "date_max": "2026-12-03", "last_sync_date": "2026-12-03", "last_sync_status": "健康"}, ("待盘后入库", "dot-amber", "待盘后同步")),
        ({"connected": True, "date_max": "2026-12-03", "last_sync_date": "2026-12-03", "last_sync_status": "RUNNING"}, ("回填中", "dot-blue", "今日行情入库")),
    ):
        _assert_lake_badge_case(state, fake_lake, expected_toks)


def _mock_quote_map(syms: Any) -> Dict[str, Dict[str, Any]]:
    return {s: {"symbol": s, "trade_date": "2026-12-04", "open": 25.0, "price": 25.5, "prev_close": 25.0, "high": 25.8, "low": 24.9, "volume": 1000000, "amount": 25500000, "is_suspended": False, "is_st": False} for s in syms}


def _assert_evening_and_weekend(sched: DailyScheduler, clock_dt: List[datetime], cctv_attempts: List[int]) -> None:
    cctv_attempts[0] = 0
    for hh, mm, exp_done in ((21, 30, False), (21, 40, None), (21, 51, True)):
        clock_dt[0] = datetime(2026, 12, 4, hh, mm, tzinfo=BJT)
        res_ev = [e for e in sched.run_tick()["executed"] if e["step"] == "cctv_evening"]
        assert len(res_ev) == (0 if exp_done is None else 1)
        if exp_done is not None:
            assert res_ev[0]["done"] is exp_done
    clock_dt[0] = datetime(2026, 12, 5, 11, 35, tzinfo=BJT)
    wk_steps = {e["step"] for e in sched.run_tick()["executed"]}
    assert {"weekend_midday_1130", "weekend_review"}.issubset(wk_steps)


def _build_test_scheduler(tmp_path: Path, clock_dt: List[datetime], cctv_attempts: List[int], lake_calls: List[str], pub_calls: List[Any]) -> DailyScheduler:
    shadow_db, ledger_db, lake_dir = tmp_path / "sched_shadow.db", tmp_path / "sched_ledger.db", tmp_path / "lake"
    ShadowLedger(shadow_db).init_arena()
    TrialLedger(ledger_db)

    def _cctv(_dt: str, _to: float) -> List[Dict[str, str]]:
        cctv_attempts[0] += 1
        return [] if cctv_attempts[0] < 2 else [{"title": "晚间新闻联播聚焦科技创新", "summary": "支持人工智能", "program": "xwlb", "date": _dt}]  # CHANGED

    return DailyScheduler(SchedulerConfig(
        shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, snapshot_dir=tmp_path / "snaps",
        output_dir=tmp_path / "cards", dashboard_output=tmp_path / "dashboard.html",
        publish_enabled=True, publish_fn=lambda path, force=False: pub_calls.append((Path(path).name, force)) or {"ok": True},
        now_fn=lambda: clock_dt[0], cctv_retry_interval_seconds=1200, quote_fetcher=_mock_quote_map, cctv_fetcher=_cctv,
        macro_fetcher=lambda _u, _to: {"data": {"items": []}}, indices_fetcher=lambda _u, _to: 'v_sh000001="1~上证指数~000001~3400~3390~3395";',
        breadth_fetcher=lambda: [{"symbol": "sh.600030", "name": "中信证券", "pct_chg": 2.0}],
        lake_updater=lambda dt: lake_calls.append(dt) or {"mode": "daily", "trade_date": dt},
    ))


def test_scheduler_full_cadence_weekend_review_and_cli(tmp_path: Path, monkeypatch):
    lake_calls, pub_calls = [], []
    mgr = LakeManager(lake_dir=tmp_path / "lake")
    monkeypatch.setattr(mgr, "daily_update", lambda **kw: {"mode": "daily", "end_date": kw.get("end_date")})
    assert mgr.update_daily(end_date="2026-12-04")["end_date"] == "2026-12-04"

    clock_dt, cctv_attempts = [datetime(2026, 12, 4, 8, 45, tzinfo=BJT)], [0]
    sched = _build_test_scheduler(tmp_path, clock_dt, cctv_attempts, lake_calls, pub_calls)
    for step_name in ("warmup_0800", "premarket_0845", "open_0930", "open_refresh_0935", "midday_1131", "pre_afternoon_1255", "afternoon_1430", "action_1440"):
        assert sched.run_step(step_name, trade_date="2026-12-04")["step"] == step_name
    r_1530 = sched.run_step("postclose_1530", trade_date="2026-12-04")
    assert lake_calls == ["2026-12-04"]
    assert r_1530["arms_settled"] == 6
    assert len(pub_calls) == 9
    _assert_evening_and_weekend(sched, clock_dt, cctv_attempts)

    src_cli, tgt_cli = tmp_path / "cli_src.db", tmp_path / "cli_tgt.db"
    _create_synthetic_ashare_sim_db(src_cli)
    assert cli_main(["migrate", "--source-db", str(src_cli), "--target-db", str(tgt_cli)]) == 0
    assert cli_main(["schedule", "--step", "premarket_0845", "--trade-date", "2026-12-04", "--shadow-db", str(tgt_cli), "--dry-run"]) == 0
    assert cli_main(["publish", "--html", str(tmp_path / "dashboard.html"), "--dry-run"]) == 0


def _make_mock_git_runner(git_calls: List[List[str]], state_flag: Dict[str, bool]):
    def _mock_git(_dir: Path, args: list[str], _to: int) -> subprocess.CompletedProcess:
        git_calls.append(list(args))
        if args == ["rev-parse", "--verify", "HEAD"]:
            return subprocess.CompletedProcess(args, 0 if state_flag["has_head"] else 1, "", "")
        if args in (["rev-parse", "--verify", "origin/main"], ["remote", "get-url", "origin"]):
            return subprocess.CompletedProcess(args, 1, "", "")
        if "push" in args and "-c" not in args and state_flag["proxy_fail_once"]:
            state_flag["proxy_fail_once"] = False
            return subprocess.CompletedProcess(args, 1, "", "Failed to connect to proxy 127.0.0.1:7890")
        if args[:1] == ["commit"]:
            state_flag["has_head"] = True
        return subprocess.CompletedProcess(args, 0, "", "")
    return _mock_git


def _assert_git_calls_have_proxy_and_author(git_calls: List[List[str]]) -> None:
    flat = [" ".join(c) for c in git_calls]
    assert any("http.proxy=" in line for line in flat)
    assert any("Ethereal" in line for line in flat)


def test_publish_isolated_pages_throttle_unchanged_proxy_and_dry_run(tmp_path: Path):
    html_file, repo_dir = tmp_path / "dashboard.html", tmp_path / "gh_pages_repo"
    html_file.write_text('<!doctype html><script>{"generated_at":"2026-12-04T15:30:00+08:00"}</script>', encoding="utf-8")
    git_calls: List[List[str]] = []
    mock_git = _make_mock_git_runner(git_calls, {"has_head": False, "proxy_fail_once": True})
    clk = [1000.0]

    dry = publish_to_github_pages(html_file, repo_dir=repo_dir, dry_run=True, git_runner=mock_git)
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert git_calls == []

    res1 = publish_to_github_pages(html_file, repo_dir=repo_dir, remote_url="https://example.com/repo.git", min_interval_sec=60.0, git_runner=mock_git, now_fn=lambda: clk[0])
    assert res1["ok"] is True
    assert res1["skipped"] is False
    _assert_git_calls_have_proxy_and_author(git_calls)

    clk[0] = 1015.0
    assert publish_to_github_pages(html_file, repo_dir=repo_dir, min_interval_sec=60.0, git_runner=mock_git, now_fn=lambda: clk[0])["reason"] == "throttled"
    clk[0] = 1200.0
    assert publish_to_github_pages(html_file, repo_dir=repo_dir, min_interval_sec=60.0, git_runner=mock_git, now_fn=lambda: clk[0])["reason"] == "unchanged"


def _index_cso(preview: Any) -> Dict[str, Dict[str, Any]]:
    return {i["symbol"]: i for i in preview.conditional_sell_orders}


def _assert_cso_pre_reform(holdings: Dict[str, Dict[str, Any]]) -> None:
    cso_pre = _index_cso(build_0845_preview("2026-07-03", [], holdings))
    assert "sh.601225" not in cso_pre
    assert cso_pre["sh.600030"]["sellable_qty"] == 300
    assert "dynamic_vol" in cso_pre["sh.600030"]["volatility_basis"]
    assert cso_pre["sz.000001"]["trigger_stop_price"] >= 9.50
    assert cso_pre["sz.000001"]["trigger_take_profit_price"] <= 10.50


def _assert_cso_post_reform(holdings: Dict[str, Dict[str, Any]]) -> None:
    prev_post = build_0845_preview("2026-07-06", [], holdings)
    cso_post = _index_cso(prev_post)
    assert cso_post["sz.000001"]["limit_down"] == pytest.approx(9.00)
    assert cso_post["sz.000001"]["limit_up"] == pytest.approx(11.00)
    assert cso_post["sz.000001"]["trigger_stop_price"] < 9.50
    assert cso_post["sz.000001"]["trigger_take_profit_price"] > 10.50
    assert "盘前卖出条件单建议" in prev_post.to_markdown()


def test_0845_preview_conditional_sell_orders_dynamic_volatility_and_clamped():
    holdings = {
        "sh.600030": {"qty": 500, "sellable_qty": 300, "ref_close": 25.00, "daily_vol": 0.025, "is_st": False},
        "sz.000001": {"qty": 400, "sellable_qty": 400, "ref_close": 10.00, "daily_vol": 0.080, "is_st": True},
        "sh.601225": {"qty": 200, "sellable_qty": 0, "ref_close": 27.00},
    }
    _assert_cso_pre_reform(holdings)
    _assert_cso_post_reform(holdings)


def test_migrate_live_wal_without_shm_preserves_wal_and_creates_no_source_sidecars(tmp_path: Path):
    work_dir, src_dir = tmp_path / "writer", tmp_path / "src_ro"
    work_dir.mkdir()
    src_dir.mkdir()
    work_db, src_db = work_dir / "sim_trading.db", src_dir / "sim_trading.db"
    _create_synthetic_ashare_sim_db(work_db)
    conn = sqlite3.connect(str(work_db))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA wal_autocheckpoint=0;")
        conn.execute(
            "INSERT INTO bots (bot_id, track, model_name, thinking_level, initial_cash, cash_balance, status) "
            "VALUES ('b_wal_only', 'MAIN_100K', 'model-wal', 'High', 100000.0, 100000.0, 'ACTIVE')"
        )
        conn.commit()
        import shutil
        shutil.copy2(work_db, src_db)
        shutil.copy2(work_dir / "sim_trading.db-wal", src_dir / "sim_trading.db-wal")
    finally:
        conn.close()
    assert (src_dir / "sim_trading.db-wal").exists() and not (src_dir / "sim_trading.db-shm").exists()

    snap_before = sorted(p.name for p in src_dir.iterdir())
    tgt_db = tmp_path / "migrated.db"
    rep = migrate_ashare_sim(src_db, tgt_db)
    assert rep.bots_migrated >= 3
    assert sorted(p.name for p in src_dir.iterdir()) == snap_before
    arms = {a["arm_id"] for a in ShadowLedger(tgt_db).list_arms()}
    assert "b_wal_only" in arms


def _make_mini_lake(lake_dir: Path, n_days: int = 95) -> None:
    df, events = _build_synthetic_panel_df(n_days=n_days)
    df["exchange"] = df["code"].str[:2]
    df["year"] = df["trade_date"].str[:4].astype(int)
    df["is_st_raw"] = 0
    df["is_st_clean"] = 0
    bfq_dir = lake_dir / "fact_daily_bfq" / "year=2026"
    bfq_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(bfq_dir / "part-0.parquet", index=False)
    inst = pd.DataFrame([
        {"code": c, "list_date": "2010-01-01", "out_date": "", "status": "1"}
        for c in sorted(df["code"].unique())
    ])
    inst.to_parquet(lake_dir / "dim_instrument.parquet", index=False)


def _assert_mcp_binding_and_card_block(ledger_db: Path, shadow_db: Path, lake_dir: Path, cand_id: str) -> None:
    srv = create_refiner_mcp_server(ledger_db, shadow_db=shadow_db, lake_dir=lake_dir)
    tool_names = set(getattr(srv._tool_manager, "_tools", {}).keys())
    assert {"mcp_evaluate_candidate_strategy", "mcp_bind_candidate_shadow_arm"}.issubset(tool_names)
    assert bind_candidate_shadow_arm(ledger_db, shadow_db, cand_id, track="A")["arm_id"] == cand_id
    pf_a, pf_b, quotes = _sample_action_card_inputs_local()
    blocked = build_1440_action_card(
        "2026-07-06", quotes, pf_a, pf_b,
        {"target_weights": {"sh.600030": 0.5}, "candidate_id": cand_id},
        ledger_db=ledger_db, shadow_db=shadow_db,
    )
    assert blocked.buy_steps == [] and blocked.track_b_check["idle"] is True
    assert any("PROMOTION_GATE" in n for n in blocked.notes)


def test_promotion_gate_strict_binding_lake_eval_and_1440_gate(tmp_path: Path):
    lake_dir = tmp_path / "lake"
    _make_mini_lake(lake_dir)
    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("other_passing_arm",))

    eval_res = evaluate_candidate_from_lake(
        ledger_db, lake_dir,
        source_code="def policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
        strategy_family="lake_p4_test", train_min=20, test_block=10, embargo_days=40,
    )
    assert eval_res["ok"] is True
    cand_id = eval_res["candidate_id"]
    mismatch = check_promotion_gate(ledger_db, shadow_db, cand_id, challenger_id="other_passing_arm")
    assert mismatch["eligible_for_live"] is False
    assert any("SHADOW_ARM_MISMATCH" in r for r in mismatch["reasons"])
    _assert_mcp_binding_and_card_block(ledger_db, shadow_db, lake_dir, cand_id)


def test_promotion_gate_rejects_reused_shadow_book(tmp_path: Path, capsys):  # CHANGED
    from tests.test_p3_shadow import _seed_60d_shadow_returns

    ledger_db, shadow_db = tmp_path / "ledger.db", tmp_path / "shadow.db"
    ledger = TrialLedger(ledger_db)
    _seed_60d_shadow_returns(ShadowLedger(shadow_db), 60, chall_daily=.0035, null_daily=.0002)
    from tapelock.judge import JudgeVerdict

    with closing(sqlite3.connect(ledger_db)) as conn, conn:
        conn.executemany(
            "INSERT INTO trials VALUES (NULL, ?, 'test', 'combined', 'sha', '{}', 0.2, 0.03, 0.99, 0.05, 1, '{}', '2026-07-06')",
            [("owner",), ("other",)],
        )
    lb_dates = [f"2026-{(i // 28) + 4:02d}-{(i % 28) + 1:02d}" for i in range(60)]
    ledger.seal_cohort(
        "cohort_p4_owner",
        [{"candidate_id": "owner", "track": "A", "policy_hash": "sha"}],
        lb_dates,
    )
    ledger.consume_cohort(
        "cohort_p4_owner",
        lambda _info: {
            ("owner", "A", "sha"): JudgeVerdict(
                candidate_id="owner", strategy_family="test", feature_mode="combined",
                j_pi=0.03, dsr=0.99, sample_sr=2.0, pbo=0.05, n_trials=1, promoted=True,
                pairwise_lcb={"cash": 0.02, "passive_null": 0.015}, pairwise_mean={"cash": 0.03, "passive_null": 0.025},
            )
        },
    )
    bind_candidate_shadow_arm(ledger_db, shadow_db, "owner", arm_id="cand_alpha")
    assert check_promotion_gate(ledger_db, shadow_db, "owner")["eligible_for_live"] is True
    with pytest.raises(ValueError, match="already.*owner"):
        bind_candidate_shadow_arm(ledger_db, shadow_db, "other", arm_id="cand_alpha")
    assert ledger.get_bound_shadow_arm("other") is None
    with closing(sqlite3.connect(ledger_db)) as conn, conn:
        sql = "INSERT INTO candidate_shadow_bindings VALUES ('other', 'A', 'cand_alpha', '2026-07-06')"
        with pytest.raises(sqlite3.IntegrityError, match="already bound"):
            conn.execute(sql)
    _assert_cli_accepts_verified_owner(tmp_path, ledger_db, shadow_db, capsys)  # CHANGED
    _assert_legacy_binding_conflict(ledger_db, shadow_db, sql)


def _assert_legacy_binding_conflict(ledger_db: Path, shadow_db: Path, insert_binding: str) -> None:  # CHANGED
    with closing(sqlite3.connect(ledger_db)) as conn, conn:
        conn.execute("DROP TRIGGER forbid_shared_shadow_binding")
        conn.execute(insert_binding)
    for candidate in ("owner", "other"):
        gate = check_promotion_gate(ledger_db, shadow_db, candidate)
        assert gate["eligible_for_live"] is False
        assert "SHADOW_ARM_OWNERSHIP_CONFLICT" in gate["reasons"]


def _assert_cli_accepts_verified_owner(tmp_path: Path, ledger_db: Path, shadow_db: Path, capsys):  # CHANGED
    quotes_path, plan_path = tmp_path / "quotes.json", tmp_path / "plan.json"
    quotes_path.write_text(json.dumps(_sample_action_card_inputs_local()[2]))
    plan_path.write_text(json.dumps({"target_weights": {"sh.600030": .5}, "candidate_id": "owner"}))
    args = [
        "shadow", "--card-1440", "--trade-date", "2026-07-06", "--shadow-db", str(shadow_db),
        "--trial-db", str(ledger_db), "--quotes-json", str(quotes_path), "--plan-json", str(plan_path), "--json",
    ]
    assert cli_main(args) == 0
    assert [step["code_6"] for step in json.loads(capsys.readouterr().out)["buy_steps"]] == ["600030"]


@pytest.mark.parametrize("use_duckdb", [False, True])  # CHANGED
def test_lake_native_cninfo_reaches_combined_panel(tmp_path: Path, monkeypatch, use_duckdb):
    lake = tmp_path / "lake"
    _make_mini_lake(lake)
    instruments = lake / "dim_instrument.parquet"
    pd.read_parquet(instruments).rename(columns={"list_date": "ipo_date"}).to_parquet(instruments, index=False)
    daily = pd.read_parquet(lake / "fact_daily_bfq" / "year=2026" / "part-0.parquet")
    pd.DataFrame({"calendar_date": sorted(daily["trade_date"].unique()), "is_trading_day": 1}).to_parquet(
        lake / "dim_calendar.parquet", index=False,
    )
    event_dir = lake / "fact_cninfo_events" / "year=2025"
    event_dir.mkdir(parents=True)
    pd.DataFrame([{
        "announcement_id": "native-1", "code": "sh.600000", "ann_date": "2025-02-03",
        "ann_ts": "2025-02-03T18:00:00+08:00", "ts_precision": "TIMESTAMP",
        "effective_trade_date": "2025-02-04", "first_seen_ts": "2025-02-04T18:00:00+08:00",
        "title": "\u5e74\u5ea6\u4e1a\u7ee9\u9884\u589e\u516c\u544a", "adjunct_url": "", "year": 2025,
    }]).to_parquet(event_dir / "part.parquet", index=False)
    if use_duckdb:
        LakeManager(lake_dir=lake).register_duckdb_views()
    seen = []

    def build_panel(daily, events, **kwargs):
        seen.extend(events)
        return build_anonymized_panel(daily, events, **kwargs)

    monkeypatch.setattr(refiner_mod, "build_anonymized_panel", build_panel)
    ledger_db = tmp_path / "trials.db"
    server = create_refiner_mcp_server(ledger_db, lake_dir=lake)
    asyncio.run(server.call_tool("mcp_evaluate_candidate_strategy", {
        "source_code": "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
        "strategy_family": "native_cninfo", "feature_mode": "combined",
    }))
    assert TrialLedger(ledger_db).n_trials == 1
    assert [(e.source_id, e.effective_trade_date) for e in seen] == [("native-1", "2025-02-05")]
    assert not refiner_mod._load_lake_events(lake, None, "2025-02-04")
    pd.DataFrame([{
        "code": "sh.600000", "event_type": EventType.EARNINGS_REVISION.value, "direction": 1.0,
        "magnitude": .8, "effective_trade_date": "2025-02-04", "first_seen_ts": None,
        "source_id": "parsed-1", "ann_date": "2025-02-03", "title": "Parsed",
    }]).to_parquet(event_dir / "part.parquet", index=False)
    assert [e.source_id for e in refiner_mod._load_lake_events(lake, "2025-02-04", "2025-02-04")] == ["parsed-1"]


def test_standalone_1440_rejects_anonymous_verified_plan(tmp_path: Path, capsys):  # CHANGED
    shadow_db, trial_db = tmp_path / "shadow.db", tmp_path / "trials.db"
    ShadowLedger(shadow_db).init_arena()
    TrialLedger(trial_db)
    quotes_path, plan_path = tmp_path / "quotes.json", tmp_path / "plan.json"
    quotes_path.write_text(json.dumps(_sample_action_card_inputs_local()[2]))
    plan_path.write_text(json.dumps({"target_weights": {"sh.600030": .5}, "track_a_verified": True}))
    args = [
        "shadow", "--card-1440", "--trade-date", "2026-07-06", "--shadow-db", str(shadow_db),
        "--quotes-json", str(quotes_path), "--plan-json", str(plan_path), "--json",
    ]
    assert cli_main(args) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["buy_steps"] == []
    assert any("MISSING_CANDIDATE_ID" in note for note in card["notes"])
    assert cli_main([*args, "--trial-db", str(trial_db)]) == 0
    assert json.loads(capsys.readouterr().out)["buy_steps"] == []


def _sample_action_card_inputs_local():
    quotes = {"sh.600030": {"price": "24.00", "prev_close": "24.20", "trade_date": "2026-07-06"}}
    return None, None, quotes


def test_0845_conditional_sell_ipo_day6_and_scheduler_regime_populated(tmp_path: Path):
    prev = build_0845_preview(
        "2026-07-06", [],
        {"sh.600030": {"qty": 200, "sellable_qty": 200, "ref_close": 10.00, "daily_vol": 0.09, "event_type": "IPO", "trading_day_index": 6}},  # CHANGED
    )
    cso = _index_cso(prev)["sh.600030"]
    assert (cso["limit_down"], cso["limit_up"]) == (9.00, 11.00)
    assert cso["limit_floor_price"] == 9.01  # CHANGED

    shadow_db = tmp_path / "s.db"
    ShadowLedger(shadow_db).init_arena()
    sched = DailyScheduler(SchedulerConfig(
        shadow_db=shadow_db, ledger_db=tmp_path / "l.db", lake_dir=tmp_path / "no_lake",
        output_dir=tmp_path / "cards", snapshot_dir=tmp_path / "snaps", dashboard_output=tmp_path / "d.html",
        events_provider=lambda _dt: [], cctv_fetcher=lambda _dt, _to: [], macro_fetcher=lambda _dt, _to: {},
        indices_fetcher=lambda _dt, _to: "", breadth_fetcher=lambda: [],
    ))
    with closing(ShadowLedger(shadow_db)._connect(immediate=True)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) VALUES ('A', 'incumbent', 'sh.600030', 300, '25.0000', '2026-12-01', '2026-12-02', '0.00')"
        )
    res_0845 = sched.run_premarket_0845("2026-12-04")
    assert res_0845["sell_only_holdings"] >= 0
    saved = json.loads(Path(res_0845["preview_path"]).read_text(encoding="utf-8"))
    assert "sh.600030" in saved["regime_state"]["ref_closes"]
    assert len(saved["conditional_sell_orders"]) == 1
    _assert_scheduler_ipo_bands(sched)  # CHANGED


def _assert_scheduler_ipo_bands(sched: DailyScheduler) -> None:  # CHANGED
    lake = sched.cfg.lake_dir
    bars_dir = lake / "fact_daily_bfq" / "year=2026"
    bars_dir.mkdir(parents=True)
    listing_days = pd.bdate_range("2026-06-29", periods=6).strftime("%Y-%m-%d")
    pd.DataFrame({"calendar_date": listing_days, "is_trading_day": 1}).to_parquet(lake / "dim_calendar.parquet", index=False)  # CHANGED
    pd.DataFrame({
        "trade_date": listing_days, "code": "sh.600030", "close": 10.00,
        "is_st_clean": 0, "pct_chg": 9.0,
    }).to_parquet(bars_dir / "part.parquet", index=False)
    pd.DataFrame([{"code": "sh.600030", "ipo_date": listing_days[0]}]).to_parquet(lake / "dim_instrument.parquet", index=False)
    pf_a, _ = sched._load_track_portfolios()
    for day, dt in enumerate(listing_days, 1):
        regime = sched._build_0845_regime_state(dt, pf_a)
        assert regime["trading_day_index_by_symbol"]["sh.600030"] == day
        holdings = {"sh.600030": {"qty": 300, "sellable_qty": 300}}
        order = _index_cso(build_0845_preview(dt, [], holdings, regime))["sh.600030"]
        expected = (None, None) if day <= 5 else (9.00, 11.00)
        assert (order["limit_down"], order["limit_up"]) == expected
        if day == 6:
            assert order["limit_floor_price"] == 9.01


def test_scheduler_listing_age_uses_exchange_dates_when_symbol_bars_are_missing(tmp_path: Path):  # CHANGED
    old, ipo = "sh.600031", "sh.600030"
    days = ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-22", "2026-06-23"]
    calendar = pd.date_range(days[0], days[-1]).strftime("%Y-%m-%d")
    pd.DataFrame([
        {"code": old, "list_date": "2008-07-01"}, {"code": ipo, "list_date": days[0]},
    ]).to_parquet(tmp_path / "dim_instrument.parquet", index=False)
    pd.DataFrame({
        "calendar_date": calendar,
        "is_trading_day": calendar.isin(days).astype(int),
    }).to_parquet(tmp_path / "dim_calendar.parquet", index=False)
    bars_dir = tmp_path / "fact_daily_bfq" / "year=2026"
    bars_dir.mkdir(parents=True)
    pd.DataFrame([
        {"code": symbol, "trade_date": dt, "close": 10.00, "is_st_clean": 0, "pct_chg": 9.0}
        for symbol, dates in ((old, days[1:5]), (ipo, days[:2] + days[3:]))
        for dt in dates
    ]).to_parquet(bars_dir / "part.parquet", index=False)
    scheduler = DailyScheduler(SchedulerConfig(
        lake_dir=tmp_path, shadow_db=tmp_path / "shadow.db", ledger_db=tmp_path / "trial.db",
    ))
    portfolio = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("1000.00"),
        positions={symbol: PositionState(symbol=symbol) for symbol in (old, ipo)},
    )
    earlier = scheduler._build_0845_regime_state(days[2], portfolio)
    assert earlier["event_type_by_symbol"] == {ipo: "IPO"}
    regime = scheduler._build_0845_regime_state(days[5], portfolio)
    holdings = {symbol: {"qty": 300, "sellable_qty": 300} for symbol in (old, ipo)}
    orders = _index_cso(build_0845_preview(days[5], [], holdings, regime))
    assert regime["trading_day_index_by_symbol"][ipo] == 6
    assert regime["event_type_by_symbol"] == {}
    for symbol in (old, ipo):
        order = orders[symbol]
        assert (order["limit_down"], order["limit_up"], order["limit_floor_price"]) == (9.00, 11.00, 9.01)


def test_0845_omits_conditional_sell_for_collapsed_price_band():  # CHANGED
    preview = build_0845_preview(
        "2026-07-06", [],
        {"sh.600030": {"qty": 200, "sellable_qty": 200, "ref_close": 0.04, "daily_vol": 0.09}},
    )
    assert preview.conditional_sell_orders == []


def test_breadth_normalizes_dotless_symbols_and_skips_dash_pct():
    res = compute_main_board_breadth(
        [
            {"symbol": "sh600519", "name": "贵州茅台", "pct_chg": 2.5},
            {"symbol": "sz000001", "name": "平安银行", "pct_chg": "--"},
            {"code": "SH601225", "name": "陕西煤业", "pct_chg": -1.2},
            {"symbol": "bj430047", "name": "诺思兰德", "pct_chg": 5.0},
        ],
        trade_date="2026-12-04",
    )
    assert (res["total"], res["advancers"], res["decliners"]) == (2, 1, 1)


def test_cctv_rejects_stale_or_non_xinwen_lianbo_items(monkeypatch):  # CHANGED
    assert not hasattr(intel_mod, "CCTV_JSONP_URL")
    items = collect_cctv_briefing(
        "2026-12-07",
        fetcher=lambda _dt, _to: [
            {"title": "Missing program", "published_at": "2026-12-07 19:00"},
            {"title": "Missing date", "program": "xwlb"},
            {"title": "旧闻回放", "summary": "应剔除", "published_at": "2026-12-04 18:10"},
            {"title": "无关栏目", "summary": "应剔除", "published_at": "2026-12-07 19:00", "program": "国内新闻"},
            {"title": "新闻联播聚焦科技创新", "summary": "支持人工智能", "published_at": "2026-12-07 19:00", "program": "新闻联播"},
        ],
    )
    assert [it["title"] for it in items] == ["新闻联播聚焦科技创新"]
    html = (
        '<a href="https://news.cctv.com/2026/12/07/ARTI123.shtml">Generic news</a>'
        '<a href="https://tv.cctv.com/2026/12/06/VIDE123.shtml">[新闻联播] Stale</a>'
        '<a href="https://tv.cctv.com/2026/12/07/VIDE124.shtml">[新闻联播] Verified</a>'
    )
    monkeypatch.setattr(intel_mod.requests, "get", lambda *_, **_kw: SimpleNamespace(status_code=200, content=html.encode()))
    assert [it["title"] for it in collect_cctv_briefing("2026-12-07")] == ["[新闻联播] Verified"]


def test_cctv_fallback_rejects_dates_in_title_that_conflict_with_href(monkeypatch):  # CHANGED
    dates = ("20261205", "2026-12-05", "2026年12月5日", "20261206 19:00", "20261206 / 20261205")
    titles = [f"完整版 《新闻联播》 {date}" for date in dates]
    html = "".join(
        f'<a href="https://tv.cctv.com/2026/12/06/VIDE{i}.shtml">{title}</a>'
        for i, title in enumerate(titles)
    )
    monkeypatch.setattr(intel_mod.requests, "get", lambda *_, **_kw: SimpleNamespace(status_code=200, content=html.encode()))
    # Wave 7A (Bug #17): only the headline's broadcast-date prefix is authoritative. A conflicting
    # prefix (dates[0..2]) still drops the item, while `20261206 / 20261205` keeps its matching
    # broadcast date and merely mentions a historical date in the copy.
    assert [item["title"] for item in collect_cctv_briefing("2026-12-06")] == [titles[3], titles[4]]


def test_scheduler_skips_national_day_holiday_even_when_weekday(tmp_path: Path):
    assert is_ashare_trading_day("2026-10-01") is False
    assert is_ashare_trading_day("2026-12-04") is True
    sched = DailyScheduler(SchedulerConfig(
        shadow_db=tmp_path / "s.db", ledger_db=tmp_path / "l.db", lake_dir=tmp_path / "no_lake",
        output_dir=tmp_path / "cards", snapshot_dir=tmp_path / "snaps", dashboard_output=tmp_path / "d.html",
        dry_run=True, now_fn=lambda: datetime(2026, 10, 1, 9, 35, tzinfo=BJT),
        macro_fetcher=lambda _dt, _to: {},
    ))
    tick = sched.run_tick()
    assert [e["step"] for e in tick["executed"] if e["step"] in ("warmup_0800", "premarket_0845", "open_0930")] == []


def test_publish_rejects_worktree_root_and_descendant_before_lock(tmp_path: Path):
    html_file = tmp_path / "dashboard.html"
    html_file.write_text("<html><body>test</body></html>", encoding="utf-8")
    nested = REPO_ROOT / "_bad_pages_subdir_test"
    for dry in (True, False):
        res = publish_to_github_pages(html_file, repo_dir=nested, dry_run=dry)
        assert res["ok"] is False
        assert not nested.exists()
        assert not (REPO_ROOT / "gh_pages_publish.lock").exists()


def test_dashboard_full_reviews_playbooks_and_mobile_strat_list_scroll():
    long_daily = "每日全量审计要点：" + ("政策与资金共振。" * 420)
    long_wknd = "周末复盘会决议：" + ("全市场宽度回暖。" * 450)
    state = DashboardState(
        trade_date="2026-12-04", generated_at="2026-12-04 08:45:00", market_phase="开盘前",
        research={
            "reviews": [
                {"date": "2026-12-04", "report_type": "daily", "title": "全量日报", "content_md": long_daily, "source": "Refiner"},
                {"date": "2026-12-04", "report_type": "daily", "title": "全量日报", "content_md": long_daily, "source": "Refiner"},
                {"date": "2026-12-06", "report_type": "weekend", "title": "全量周报", "content_md": long_wknd, "source": "Refiner"},
            ],
            "bot_playbooks": [{"track": "A", "arm_id": "a1", "model_name": "Alpha-1", "version": 3, "content_md": long_daily[:2400]}],
        },
    )
    html_doc = build_dashboard_html(state)
    assert len(html_doc.encode("utf-8")) < 512 * 1024
    encoded = re.search(r'<script id="tapelock-state-json"[^>]*>([^<]+)</script>', html_doc)[1]  # CHANGED
    payload = json.loads(gzip.decompress(base64.b64decode(encoded)))
    assert [review["body"] for review in payload["research"]["reviews"]] == [long_daily, long_wknd]
    assert payload["research"]["playbooks"][0]["content_md"] == long_daily[:2400]
    assert re.findall(r'data-review-idx="(\d+)"', html_doc) == ["0", "1"]
    assert ".strat-list { grid-template-columns: 1fr; max-height: 240px; overflow-y: auto; }" in payload["styles"]  # CHANGED


def test_serve_dashboard_threads_intel_db_and_pyproject_deps(tmp_path: Path):
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = set(pyproject_data["project"]["dependencies"])
    assert {"mcp", "akshare"}.issubset(deps)

    shadow_db, intel_db = tmp_path / "shadow.db", tmp_path / "intel.db"
    ShadowLedger(shadow_db).init_arena()
    IntelStore(intel_db).upsert_audit_review(report_date="2026-12-04", report_type="daily", title="独立情报库日报", content_md="独立情报库正文内容")
    cfg = DashboardConfig(shadow_db=shadow_db, intel_db=intel_db)
    revs = cfg.snapshot().research["reviews"]
    assert any(r["title"] == "独立情报库日报" for r in revs)


def _seed_multidate_macro_and_pulse(store: IntelStore) -> None:
    rows = (("2026-12-05", 3430.0, 3200), ("2026-12-04", 3405.0, 2100), ("2026-12-03", 3380.0, 1500))
    for dt, idx_px, adv in rows:
        store.upsert_macro_flashes([{"trade_date": dt, "published_at": f"{dt} 10:00", "title": f"快讯-{dt}", "summary": f"正文-{dt}"}], trade_date=dt)
        store.upsert_market_pulse(dt, indices=[{"name": "上证指数", "last": idx_px, "pct": 0.01}], breadth={"total": 4000, "advancers": adv, "decliners": 4000 - adv, "limit_up": 50, "limit_down": 5})


def test_backfill_news_briefings_idempotent_and_multi_date_intel_snapshot(tmp_path: Path):
    intel_db = tmp_path / "intel_backfill.db"
    store = IntelStore(intel_db)
    store.upsert_news_briefings([{"trade_date": "2026-12-04", "title": "已存在联播要点", "summary": "支持人工智能"}], trade_date="2026-12-04")
    fetched_calls: List[str] = []

    def _mock_fetcher(dt: str, _to: float):
        fetched_calls.append(dt)
        return [
            {"title": "无关栏目应被过滤", "program": "国内新闻", "published_at": f"{dt} 19:00"},
            {"title": "错期新闻应被过滤", "program": "xwlb", "published_at": "2020-01-01 19:00"},
            {"title": f"联播要点-{dt}", "summary": f"支持半导体-{dt}", "program": "新闻联播", "published_at": f"{dt} 19:00"},
        ]

    res1 = intel_mod.backfill_news_briefings(intel_db, days=3, end_date="2026-12-05", fetcher=_mock_fetcher)
    assert (res1["skipped_dates"], res1["fetched_dates"], res1["items_inserted"]) == (["2026-12-04"], ["2026-12-05", "2026-12-03"], 2)
    assert fetched_calls == ["2026-12-05", "2026-12-03"]

    fetched_calls.clear()
    res2 = intel_mod.backfill_news_briefings(intel_db, days=3, end_date="2026-12-05", fetcher=_mock_fetcher)
    assert (res2["skipped_dates"], res2["fetched_dates"], res2["items_inserted"], fetched_calls) == (["2026-12-05", "2026-12-04", "2026-12-03"], [], 0, [])

    _seed_multidate_macro_and_pulse(store)
    state = load_dashboard_state(intel_db=intel_db, trade_date="2026-12-05")
    assert state.research["news_dates"] == ["2026-12-05", "2026-12-04", "2026-12-03"]
    assert state.research["macro_dates"] == ["2026-12-05", "2026-12-04", "2026-12-03"]
    assert state.research["pulse_dates"] == ["2026-12-05", "2026-12-04", "2026-12-03"]
    assert state.research["news_by_date"]["2026-12-03"][0]["title"] == "联播要点-2026-12-03"
    assert state.research["pulse_by_date"]["2026-12-03"]["advancers"] == 1500
    assert cli_main(["intel", "--backfill-days", "1", "--intel-db", str(intel_db), "--shadow-db", str(tmp_path / "no_shadow.db"), "--lake-dir", str(tmp_path / "no_lake"), "--trade-date", "2026-12-05"]) == 0


def _seed_cninfo_collection_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    import pandas as pd
    from tapelock.shadow import LiveQuote, ShadowOrderSpec

    shadow_db, intel_db, lake_dir = tmp_path / "shadow.db", tmp_path / "intel.db", tmp_path / "lake"
    staging_dir = lake_dir / "_staging" / "cninfo_events"
    staging_dir.mkdir(parents=True)
    sl = ShadowLedger(shadow_db)
    sl.init_arena()
    q = LiveQuote(
        symbol="sh.600030", code_6="600030", name="中信证券",
        price=Decimal("25.50"), prev_close=Decimal("25.00"), open=Decimal("25.10"),
        high=Decimal("25.70"), low=Decimal("25.00"), volume=Decimal("100000"),
        amount=Decimal("25500000.00"), is_suspended=False, is_st=False,
        beijing_ts="2026-12-05T14:40:00+08:00", trade_date="2026-12-05",
    )
    sl.run_shadow_session("2026-12-05", {"sh.600030": q}, {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 100, expected_price=Decimal("25.50"))]})
    pd.DataFrame([{"code": "sh.600030", "symbol": "600030", "code_name": "中信证券", "status": 1}]).to_parquet(lake_dir / "dim_instrument.parquet", index=False)
    pd.DataFrame([
        {"announcement_id": "disk_01", "code": "sh.600030", "ann_date": "2026-12-03", "ann_ts": "2026-12-03T18:00:00+08:00", "ts_precision": "SUB_DAY", "effective_trade_date": "2026-12-04", "first_seen_ts": None, "title": "关于召开临时股东大会的通知", "adjunct_url": "http://static.cninfo.com.cn/finalpage/2026-12-03/disk_01.pdf", "year": 2026},
    ]).to_parquet(staging_dir / "sh.600030.parquet", index=False)
    return shadow_db, intel_db, lake_dir


def _mock_cninfo_session(announcements: List[Dict[str, Any]]):
    import requests as req_mod
    from unittest.mock import Mock

    sess = Mock(spec=req_mod.Session)
    sess.get.return_value.status_code = 200
    sess.get.return_value.json.return_value = {"stockList": [{"code": "600030", "orgId": "gssh0600030"}]}
    sess.post.return_value.status_code = 200
    sess.post.return_value.json.return_value = {"announcements": announcements, "hasMore": False}
    return sess


def test_collect_cninfo_announcements_upsert_dedup_and_cli_backfill(tmp_path: Path, monkeypatch):
    shadow_db, intel_db, lake_dir = _seed_cninfo_collection_fixture(tmp_path)
    live_ann = {"announcementId": "live_01", "secCode": "600030", "announcementTitle": "2026年年度业绩预增公告", "announcementTime": 1796432400000, "adjunctUrl": "finalpage/2026-12-05/live_01.pdf"}
    disk_ann = {"announcementId": "disk_01", "secCode": "600030", "announcementTitle": "关于召开临时股东大会的通知", "announcementTime": 1796292000000, "adjunctUrl": "finalpage/2026-12-03/disk_01.pdf"}

    res1 = intel_mod.collect_cninfo_announcements(
        intel_db, shadow_db=shadow_db, lake_dir=lake_dir, days=14, end_date="2026-12-06", session=_mock_cninfo_session([live_ann, disk_ann])
    )
    res2 = intel_mod.collect_cninfo_announcements(
        intel_db, shadow_db=shadow_db, lake_dir=lake_dir, days=14, end_date="2026-12-06", session=_mock_cninfo_session([live_ann])
    )
    assert (res1["symbols_count"], res1["items_upserted"], res2["items_upserted"]) == (1, 2, 2)

    snap = intel_mod.load_intel_snapshot(intel_db, trade_date="2026-12-06")
    assert len(snap["cninfo_announcements"]) == 2
    by_id = {x["announcement_id"]: x for x in snap["cninfo_announcements"]}
    assert (by_id["live_01"]["event_type"], by_id["live_01"]["direction_label"], by_id["live_01"]["stock_name"], by_id["live_01"]["is_l1"]) == ("EARNINGS_REVISION", "利好", "中信证券", True)
    assert (by_id["disk_01"]["event_type"], by_id["disk_01"]["direction_label"], by_id["disk_01"]["is_l1"]) == ("GENERAL", "中性", False)

    called = []
    monkeypatch.setattr("tapelock.cli.backfill_news_briefings", lambda db, days, end_date: called.append(("cctv", days, end_date)) or {"items_inserted": 0})
    monkeypatch.setattr("tapelock.cli.collect_cninfo_announcements", lambda db, **kw: called.append(("cninfo", kw["days"], kw["end_date"])) or {"items_upserted": 0})
    assert cli_main(["intel", "--backfill-days", "14", "--intel-db", str(intel_db), "--shadow-db", str(shadow_db), "--lake-dir", str(lake_dir), "--trade-date", "2026-12-06"]) == 0
    assert called == [("cctv", 14, "2026-12-06"), ("cninfo", 14, "2026-12-06")]
