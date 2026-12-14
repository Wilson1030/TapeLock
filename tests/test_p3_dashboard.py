"""Offline P3 terminal tests for holdings, XSS safety, the read-only server, and CLI."""  # CHANGED

from __future__ import annotations

import base64  # CHANGED
from contextlib import closing  # CHANGED
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import gzip  # CHANGED
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3  # CHANGED
import threading
import urllib.request

import duckdb
import numpy as np
import pytest

from scripts.serve_dashboard import DashboardConfig, make_handler, parse_args as serve_parse_args
from tapelock.action_card import build_1440_action_card  # CHANGED
from tapelock.cli import main as cli_main
from tapelock.dashboard import (
    DashboardState,
    _create_dashboard_server,
    _fmt_cn_turnover,
    _load_kline_ohlcv,
    _modal_stock_codes,
    _render_markdown,  # CHANGED
    build_dashboard_html,
    compute_beijing_market_phase,
    compute_next_trigger_window_zh,
    load_dashboard_state,
    serve_dashboard,
)
from tapelock.judge import TrialLedger, evaluate_candidate
from tapelock.models import Lot
from tapelock.shadow import LiveQuote, ShadowLedger, ShadowOrderSpec

BJT = timezone(timedelta(hours=8))


def test_beijing_market_phase_pills():
    assert compute_beijing_market_phase(datetime(2026, 12, 4, 8, 45, tzinfo=BJT)) == "开盘前"
    assert compute_beijing_market_phase(datetime(2026, 12, 4, 10, 30, tzinfo=BJT)) == "交易中"
    assert compute_beijing_market_phase(datetime(2026, 12, 4, 14, 40, tzinfo=BJT)) == "14:40 执行窗口"
    assert compute_beijing_market_phase(datetime(2026, 12, 4, 15, 5, tzinfo=BJT)) == "已收盘"
    assert compute_beijing_market_phase(datetime(2026, 12, 5, 11, 0, tzinfo=BJT)) == "已收盘"


def _sample_xss_state() -> DashboardState:
    xss_title = '</script><script>alert("xss1")</script>'
    xss_reason = '<img src=x onerror="alert(2)">'
    return DashboardState(
        generated_at="2026-12-04T14:40:00+08:00",
        trade_date="2026-12-04",
        market_phase="14:40 执行窗口",
        preview_0845={
            "summary_zh": xss_reason,
            "sell_only_holdings": [{"code_6": "600030", "symbol": "sh.600030", "qty": 100, "reason": xss_reason}],
            "overnight_events": [{"code_6": "600030", "event_type": "RISK_WARNING", "direction": -1.0, "title": xss_title}],
        },
        action_card_1440={
            "track_a_summary": {"equity": 100000.0, "cash": 50000.0, "sell_count": 1, "buy_count": 1},
            "track_b_summary": {"equity": 3000.0, "cash": 3000.0, "sell_count": 0, "buy_count": 0},
            "track_b_check": {"idle": True, "status_zh": "100% 现金 / 今日无操作", "max_price_rmb": 29.5, "required_hurdle": 0.0205},
            "sell_steps": [{"track": "A", "code_6": "600030", "shares": 100, "ref_price": 25.0, "limit_band": [24.8, 25.2], "expected_freed_t0_cash": 2493.75, "broker_text": xss_reason}],
            "buy_steps": [{"track": "A", "code_6": "000001", "shares": 200, "lots": 2, "ref_price": 11.0, "limit_band": [10.9, 11.1], "gap_abort_price": 11.33, "est_fee": 5.0, "broker_text": "BUY"}],
        },
        shadow_summary={
            "sessions_completed": 12,
            "min_sessions": 60,
            "tracks": {"A": {"incumbent": {"total_equity": 102000.0, "cum_return": 0.02}}},
            "nav_series": {"A:incumbent": [{"trade_date": "2026-12-04", "cum_return": 0.02}]},
            "recent_orders": [{"trade_date": "2026-12-04", "track": "A", "arm_id": "incumbent", "symbol": "sh.600030", "side": "BUY", "filled_qty": 100, "exec_price": 25.0, "shortfall_bps": 15.0, "status": "FILLED"}],
        },
        trial_ledger={
            "n_trials": 1,
            "trials": [{"trial_seq": 1, "candidate_id": "abc123456789", "strategy_family": xss_title, "feature_mode": "combined", "j_pi": 0.001, "dsr": 0.99, "pbo": 0.1, "lockbox_burned": False, "promoted": True}],
            "lockbox_burns": [],
            "ablation": [{"feature_mode": "combined", "j_pi": 0.001, "dsr": 0.99}],
        },
        lake_stats={"instruments_total": 5, "active_count": 3, "delisted_count": 2, "date_min": "1990-12-19", "date_max": "2026-12-04", "table_counts": {"fact_daily_bfq": 100}, "regime_eras": []},
    )


def test_dashboard_html_offline_zero_cdn_zero_nul_zero_slider():
    html_out = build_dashboard_html(_sample_xss_state())
    assert "\x00" not in html_out
    assert not re.search(r'<script[^>]+src=["\']https?://', html_out, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html_out, re.IGNORECASE)
    assert "@import url(" not in html_out.lower()
    assert 'type="range"' not in html_out.lower()
    assert 'window.location.protocol === "http:"' in html_out


def test_dashboard_html_views_and_xss_safe():
    html_out = build_dashboard_html(_sample_xss_state())
    assert 'id="view-action"' in html_out
    assert 'id="view-shadow"' in html_out
    assert 'id="view-ledger"' in html_out
    assert 'id="view-lake"' in html_out
    assert "<script>alert(" not in html_out
    assert "<img src=x onerror=" not in html_out
    assert "&lt;img src=x onerror=" in html_out


def _seed_dashboard_dbs(tmp_path: Path) -> tuple[Path, Path, Path]:
    shadow_db, ledger_db, lake_dir = tmp_path / "shadow.db", tmp_path / "trial_ledger.db", tmp_path / "lake"
    lake_dir.mkdir()

    sl = ShadowLedger(shadow_db)
    sl.init_arena(challenger_ids=("chall_1",))
    q = LiveQuote(
        symbol="sh.600030", code_6="600030", name="中信证券",
        price=Decimal("25.50"), prev_close=Decimal("25.00"), open=Decimal("25.10"),
        high=Decimal("25.70"), low=Decimal("25.00"), volume=Decimal("100000"),
        amount=Decimal("25500000.00"), is_suspended=False, is_st=False,  # CHANGED
        beijing_ts="2026-12-04T14:40:00+08:00", trade_date="2026-12-04",
    )
    sl.run_shadow_session("2026-12-04", {"sh.600030": q}, {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 1000, expected_price=Decimal("25.50"))]})

    tl = TrialLedger(ledger_db)
    r_pi = np.full(30, 0.004) + np.tile([0.001, -0.0005], 15)
    r_null = np.full(30, 0.0005) + np.tile([0.0002, -0.0001], 15)
    verdict = evaluate_candidate({"base": r_pi}, {"base": r_null}, candidate_id="cid_p3", strategy_family="mom_v1")
    tl.register_trial(strategy_family="mom_v1", feature_mode="combined", source_code="x = panel['ret_1d']", verdict=verdict)

    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        con.execute("CREATE TABLE dim_instrument AS SELECT 'sh.600030' AS code, 1 AS status, '中信证券' AS code_name UNION ALL SELECT 'sz.000003', 0, '退市样本'")  # CHANGED
        con.execute("CREATE TABLE dim_calendar AS SELECT '1990-12-19' AS trade_date UNION ALL SELECT '2026-12-04'")
        con.execute("CREATE TABLE fact_daily_bfq AS SELECT '1990-12-19' AS trade_date, 'sh.600601' AS code UNION ALL SELECT '2026-12-04', 'sh.600030'")
        con.execute("""CREATE TABLE fact_cninfo_events AS
            SELECT 'sh.600030' AS code, '可见公告' AS title, '2026-12-04' AS ann_date,
                   '2026-12-04T08:30:00+08:00' AS ann_ts, '2026-12-04' AS effective_trade_date, NULL::VARCHAR AS first_seen_ts
            UNION ALL SELECT 'sh.600030', '次日才采集', '2026-12-04', '2026-12-04T08:30:00+08:00',
                             '2026-12-04', '2026-12-05T07:00:00+08:00'""")  # CHANGED
    finally:
        con.close()
    return shadow_db, ledger_db, lake_dir


def _assert_http_readonly_endpoints(shadow_db: Path, ledger_db: Path, lake_dir: Path) -> None:
    cfg = DashboardConfig(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, trade_date="2026-12-04")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert "TapeLock" in resp.read().decode("utf-8")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state.json", timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["lake_stats"]["instruments_total"] == 2
    finally:
        srv.shutdown()
        srv.server_close()


def _assert_loaded_state(state: DashboardState) -> None:
    sh, tl, lk = state.shadow_summary, state.trial_ledger, state.lake_stats
    assert (sh["connected"], sh["sessions_completed"], sh["positions"][0]["name"]) == (True, 1, "中信证券")
    assert sh["nav_series"]["A:incumbent"][0]["net_pnl"] < 0
    assert [e["title"] for e in state.research["held_stock_announcements"]] == ["可见公告"]
    assert (tl["connected"], tl["n_trials"]) == (True, 1)
    assert (lk["connected"], lk["instruments_total"], lk["date_min"], lk["date_max"]) == (True, 2, "1990-12-19", "2026-12-04")


def test_dashboard_loads_real_sqlite_and_duckdb_and_serves_readonly(tmp_path: Path):
    shadow_db, ledger_db, lake_dir = _seed_dashboard_dbs(tmp_path)
    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, trade_date="2026-12-04")
    _assert_loaded_state(state)
    _assert_http_readonly_endpoints(shadow_db, ledger_db, lake_dir)


@pytest.mark.parametrize("argv", [["--help"], ["replay", "--help"], ["lake", "--help"], ["shadow", "--help"], ["dashboard", "--help"]])
def test_cli_help_commands(argv):
    with pytest.raises(SystemExit) as exc:
        cli_main(argv)
    assert exc.value.code == 0


def test_cli_shadow_and_dashboard_build_smoke(tmp_path: Path):
    shadow_db, snap_dir, quotes_json = tmp_path / "shadow.db", tmp_path / "snaps", tmp_path / "quotes.json"
    quotes_json.write_text(json.dumps({"sh.600030": {"symbol": "sh.600030", "trade_date": "2026-12-04", "open": 25.10, "price": 25.50, "prev_close": 25.00}}), encoding="utf-8")

    assert cli_main(["shadow", "--preview-0845", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db), "--snapshot-dir", str(snap_dir)]) == 0  # CHANGED
    assert cli_main(["shadow", "--card-1440", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db), "--snapshot-dir", str(snap_dir), "--quotes-json", str(quotes_json)]) == 0  # CHANGED
    assert cli_main(["shadow", "--settle", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db), "--snapshot-dir", str(snap_dir), "--quotes-json", str(quotes_json)]) == 0
    assert (snap_dir / "2026-12-04.json").exists()

    out_html = tmp_path / "dashboard.html"
    assert cli_main(["dashboard", "--build", "--shadow-db", str(shadow_db), "--ledger-db", str(tmp_path / "trial.db"), "--lake-dir", str(tmp_path / "lake"), "--output", str(out_html), "--trade-date", "2026-12-04"]) == 0  # CHANGED
    content = out_html.read_text(encoding="utf-8")
    assert "\x00" not in content and "TapeLock" in content


def test_dashboard_rejects_non_loopback_hosts():
    with pytest.raises(ValueError, match="loopback"):
        serve_dashboard(host="0.0.0.0")
    assert cli_main(["dashboard", "--serve", "--host", "0.0.0.0"]) == 2
    with pytest.raises(SystemExit) as exc:
        serve_parse_args(["--host", "0.0.0.0"])
    assert exc.value.code == 2


def test_cli_shadow_settle_preserves_range_bounds(tmp_path: Path, monkeypatch):  # CHANGED
    shadow_db, quotes_json, orders_json = tmp_path / "s.db", tmp_path / "q.json", tmp_path / "o.json"
    snap_dir, default_snaps = tmp_path / "snaps", tmp_path / "unused-default-snaps"  # CHANGED
    monkeypatch.setattr("tapelock.cli.DEFAULT_SNAPSHOT_DIR", default_snaps)  # CHANGED
    quotes_json.write_text(
        json.dumps({"sh.600030": {"symbol": "sh.600030", "trade_date": "2026-12-04", "open": 25.10, "price": 25.50, "prev_close": 25.00}}),
        encoding="utf-8",
    )
    orders_json.write_text(
        json.dumps({"A:incumbent": [{"symbol": "sh.600030", "side": "BUY", "qty": 100, "order_type": "RANGE", "cond_low": 25.00, "cond_high": 25.60}]}),
        encoding="utf-8",
    )
    assert cli_main(["shadow", "--settle", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db), "--snapshot-dir", str(snap_dir), "--quotes-json", str(quotes_json), "--orders-json", str(orders_json)]) == 0  # CHANGED
    assert (snap_dir / "2026-12-04.json").is_file() and not default_snaps.exists()  # CHANGED
    row = ShadowLedger(shadow_db).get_recent_orders(limit=5)[0]
    assert (row["order_type"], row["cond_low"], row["cond_high"], row["status"]) == ("RANGE", 25.0, 25.6, "FILLED")


def test_cli_card_1440_no_plan_preserves_seeded_holdings(tmp_path: Path):
    shadow_db, quotes_json, out_json = tmp_path / "s_hold.db", tmp_path / "q.json", tmp_path / "card.json"
    ledger = ShadowLedger(shadow_db)
    lot_a = ("sh.600030", Lot(qty=1000, cost_price=Decimal("20.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20"))
    ledger.init_arena(starting_lots_a=(lot_a,), started_date="2026-12-04")
    quotes_json.write_text(
        json.dumps({"sh.600030": {"symbol": "sh.600030", "trade_date": "2026-12-04", "open": 25.10, "price": 25.50, "prev_close": 25.00}}),
        encoding="utf-8",
    )
    assert cli_main(["shadow", "--card-1440", "--trade-date", "2026-12-04", "--shadow-db", str(shadow_db), "--snapshot-dir", str(tmp_path / "snaps"), "--quotes-json", str(quotes_json), "--output", str(out_json), "--json"]) == 0  # CHANGED
    card_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert card_data["sell_steps"] == []
    assert card_data["buy_steps"] == []
    assert card_data["track_b_check"]["reason"] == "NO_PLAN_HOLD_EXISTING"


@pytest.mark.parametrize("has_position", [True, False])
def test_track_b_idle_cash_label_matches_holdings_in_markdown_and_html(has_position):  # CHANGED
    positions = {"sh.600030": {"qty": 100, "cost_price": "10.00"}} if has_position else {}
    card = build_1440_action_card("2026-12-04", {}, None, {"cash_balance": 994, "positions": positions}, None)
    assert card.buy_steps == card.sell_steps == []
    state = DashboardState(
        generated_at=card.generated_at, trade_date=card.trade_date, market_phase="14:40 执行窗口",
        action_card_1440=card.to_dict(),
    )
    for output in (card.to_markdown(), build_dashboard_html(state)):
        assert ("维持持仓（今日无调仓）" in output) is has_position
        assert ("100% 现金" in output) is not has_position


def _assert_redesigned_tokens(html_out: str) -> None:
    html_out += _dashboard_client_payload(html_out)["styles"]  # CHANGED
    assert "2.532%" in html_out
    assert "#FF453A" in html_out
    assert "#30D158" in html_out
    assert "#D70015" in html_out
    assert "#00893D" in html_out
    assert "复制全部执行单" in html_out
    assert "2026-07-06" in html_out


def _assert_redesigned_safety(html_out: str) -> None:
    html_out += _dashboard_client_payload(html_out)["styles"]  # CHANGED
    assert not re.search(r"#(?:00d4ff|38bdf8|a855f7|e2c799|d4b982|f3f2ee)|feGaussianBlur|drop-shadow", html_out, re.I)
    assert '<input type="range"' not in html_out
    scrubbed = html_out
    for allowed_url in (
        "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=global-channel&client=pc&limit=30",
        "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=a-stock-channel&client=pc&limit=30",
        "https://api-one-wscn.awtmt.com/apiv1/content/information-flow?channel=global&accept=article&limit=10",
        "https://api.cntv.cn/NewVideo/getVideoListByColumn?id=TOPC1451528971114112&n=10&sort=desc&p=1&mode=0&serviceId=tvcctv&cb=",
    ):
        scrubbed = scrubbed.replace(allowed_url, "")
    assert "https://" not in scrubbed
    assert "http://" not in scrubbed


def test_redesigned_dashboard_renders_exact_hurdle_semantic_colors_and_era():
    state = DashboardState(
        generated_at="2026-12-04T14:40:05+08:00",
        trade_date="2026-12-04",
        market_phase="14:40 执行窗口",
        action_card_1440={
            "generated_at": "2026-12-04T14:40:00+08:00",
            "trade_date": "2026-12-04",
            "regime_state": {"post_2026_07_06": True, "stamp_duty": 0.0005, "slippage_bps": 10.0},
            "sell_steps": [],
            "buy_steps": [{
                "track": "A",
                "code_6": "600030",
                "shares": 100,
                "lots": 1,
                "ref_price": 25.5,
                "limit_band": [25.24, 25.76],
                "gap_abort_price": 26.27,
                "est_fee": 5.2,
                "broker_text": "BUY 600030 100 @ 25.24-25.76",
            }],
            "track_b_check": {
                "symbol": "sh.600030",
                "passed": False,
                "reason": "HURDLE_NOT_MET",
                "predicted_alpha": 0.021,
                "required_hurdle": 0.02532,
                "has_position": False,
            },
        },
        shadow_summary={
            "sessions": 12,
            "arms": {"A:incumbent": {"nav": 1.0185, "cum_return": 0.0185, "cash": 450.0, "equity": 1018.5}},
            "nav_series": {"A:incumbent": [{"trade_date": "2026-12-03", "nav": 1.0}, {"trade_date": "2026-12-04", "nav": 1.0185}]},
        },
        trial_ledger={
            "n_trials": 5,
            "lockbox_burns": [],
            "ablation": [{"feature_mode": "combined", "j_pi": 0.0312, "dsr": 0.912}],
            "trials": [{"trial_index": 5, "candidate_sha": "abc12345def", "strategy_family": "event_mom", "feature_mode": "combined", "j_pi": 0.0312, "dsr": 0.912, "pbo": 0.14, "lockbox_burned": False, "promoted": True}],
        },
        lake_stats={"instruments_total": 3420, "active_count": 3180, "delisted_count": 240, "date_min": "1990-12-19", "date_max": "2026-12-04", "table_counts": {"fact_daily_bfq": 18500000}},
    )
    html_out = build_dashboard_html(state)
    _assert_redesigned_tokens(html_out)
    _assert_redesigned_safety(html_out)


def test_v2_cockpit_market_pulse_positions_and_attribution_xss_safe():
    state = DashboardState(
        generated_at="2026-12-04T14:40:05+08:00",
        trade_date="2026-12-04",
        market_phase="14:40 执行窗口",
        market_pulse={
            "indices": [{"name": "上证指数", "last": 3421.55, "pct": 0.0112}, {"name": "沪深300", "last": 4018.2, "pct": 0.0135}],
            "advancers": 3210,
            "decliners": 1820,
            "limit_up": 74,
            "limit_down": 11,
            "updated_at": "2026-12-04 14:40",
        },
        shadow_summary={
            "sessions_completed": 42,
            "positions": [{
                "track": "A", "symbol": "sh.600030", "name": '<script>alert("p")</script>', "qty": 1200, "sellable_qty": 800,
                "avg_cost": 24.5, "live_price": 25.5, "market_value": 30600.0, "weight_pct": 18.4,
                "unrealized_pnl": 1200.0, "unrealized_pct": 0.0408, "holding_days": 6, "sell_only": True,
            }],
            "recent_orders": [{
                "trade_date": "2026-12-04", "track": "A", "arm_id": "challenger", "symbol": "sh.600030",
                "side": "BUY", "filled_qty": 1200, "exec_price": 25.5, "shortfall_bps": 1.2,
                "status": "FILLED", "commission": 15.3, "stamp_duty": 0.0, "dividend_tax": 0.0, "rationale": "PIT break",
            }],
            "closed_trades": [{
                "entry_date": "2026-11-26", "trade_date": "2026-12-04", "symbol": "sz.000858", "name": "五粮液",
                "holding_days": 6, "net_pnl": 1840.0, "return_pct": 0.068, "benchmark_excess_pct": 0.049,
                "mfe_pct": 0.082, "mae_pct": -0.014, "track": "A", "commission": 12.0, "stamp_duty": 14.0,
                "dividend_tax": 28.0, "rationale": '<img src=x onerror="bad()">',
            }],
        },
    )
    html_out = build_dashboard_html(state)
    for token in (
        'data-theme="dark"', "上证指数", "3,421.55", "+1.12%", "涨 3,210 / 跌 1,820",
        "positions-tbody", "只卖不买", "shadow-date-filters", "blotter-date-pick",  # CHANGED
    ):
        assert token in html_out
    assert '<script>alert("p")</script>' not in html_out
    assert '<img src=x onerror=' not in html_out
    _, closed_columns = _dashboard_client_payload(html_out)["tables"]["closed"]  # CHANGED
    closed_row = [values[indices[0]] for values, indices in closed_columns]
    assert "+1,840.00" in closed_row
    closed_text = " ".join(closed_row)
    assert "红利税 ¥28.00" in closed_text
    assert "&lt;img" in closed_text


def _seed_multi_book_lots(shadow_db: Path) -> None:
    with closing(sqlite3.connect(shadow_db)) as conn, conn:
        conn.executemany(
            """INSERT INTO shadow_positions
               (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div)
               VALUES (?, ?, 'sh.600030', ?, ?, ?, ?, '0')""",
            [
                ("A", "incumbent", 200, "22.00", "2026-12-01", "2026-12-01"),
                ("A", "chall_1", 100, "24.00", "2026-12-02", "2026-12-02"),
                ("B", "incumbent", 100, "25.00", "2026-12-04", "2026-12-04"),
            ],
        )
        conn.execute("UPDATE shadow_orders SET reason = 'CNINFO 业绩快报'")


def test_v3_live_shadow_groups_lots_and_preserves_every_book(tmp_path: Path):  # CHANGED
    shadow_db, _, _ = _seed_dashboard_dbs(tmp_path)
    _seed_multi_book_lots(shadow_db)
    state = load_dashboard_state(shadow_db=shadow_db, trade_date="2026-12-04")
    books = {(p["track"], p["arm_id"]): p for p in state.shadow_summary["positions"]}
    incumbent = books["A", "incumbent"]
    assert (incumbent["qty"], incumbent["sellable_qty"], incumbent["holding_days"], incumbent["entry_reason"]) == (1200, 200, 3, "CNINFO 业绩快报")
    assert (books["A", "chall_1"]["sellable_qty"], books["B", "incumbent"]["sellable_qty"]) == (100, 0)
    next_day = load_dashboard_state(shadow_db=shadow_db, trade_date="2026-12-07")
    assert {(p["track"], p["sellable_qty"]) for p in next_day.shadow_summary["positions"]} >= {("B", 100)}
    rendered = build_dashboard_html(state)
    assert rendered.count('data-pos-filter="all"') == 2
    tokens = ('id="view-holdings"', "CNINFO 业绩快报", "浮动盈亏 (¥ / %)", "开仓依据 / 来源", "T+1 锁定")
    assert all(tok in rendered for tok in tokens)


def test_v3_research_renders_deduplicated_held_filings_and_escapes_text():  # CHANGED
    state = _sample_xss_state()
    state.shadow_summary["positions"] = [{"track": "A", "arm_id": "incumbent", "symbol": "sh.600030"}]
    filing = {"code_6": "600030", "title": "持仓公告", "body": "<script>alert(4)</script>"}
    state.research = {
        "held_stock_announcements": [filing, {**filing, "symbol": "sh.600030"}, {"symbol": "sz.000001", "title": "其他股票"}],
        "reviews": [{"title": "周末审计纪要", "summary": "<img src=x onerror=alert(5)>"}],
    }
    rendered = build_dashboard_html(state)
    held_panel = rendered.split('id="held-events-list"', 1)[1].split("</ul>", 1)[0]  # CHANGED
    assert held_panel.count("持仓公告") == 1  # CHANGED
    assert "600030" in held_panel and "其他股票" not in held_panel  # CHANGED
    assert "<script>alert(4)" not in rendered
    assert "&lt;img src=x onerror=alert(5)&gt;" in rendered
    assert rendered.count("data-start=") == 8
    assert 'data-date-mode="today" aria-pressed="true"' in rendered


def _v5_sample_state() -> DashboardState:
    return DashboardState(
        generated_at="2026-12-04T14:40:05+08:00",
        trade_date="2026-12-04",
        market_phase="14:40 执行窗口",
        shadow_summary={
            "sessions_completed": 42,
            "min_sessions": 60,
            "tracks": {
                "A": {
                    "incumbent": {"name": "Incumbent", "total_equity": 1041800.0, "cum_return": 0.0418, "cash_balance": 364815.0},
                    "challenger-01": {"name": "Challenger-01", "total_equity": 1064200.0, "cum_return": 0.0642, "cash_balance": 251554.0},
                    "passive_null": {"name": "Passive Null", "total_equity": 1019500.0, "cum_return": 0.0195, "cash_balance": 106804.0},
                    "cash": {"name": "Cash", "total_equity": 1000000.0, "cum_return": 0.0, "cash_balance": 1000000.0},
                },
                "B": {"micro_canary": {"name": "Micro-Canary", "total_equity": 2958.9, "cum_return": -0.0137, "cash_balance": 1774.9}},
            },
            "nav_series": {
                "A:incumbent": [
                    {"trade_date": "2026-12-02", "cum_return": 0.01},
                    {"trade_date": "2026-12-03", "cum_return": 0.025},
                    {"trade_date": "2026-12-04", "cum_return": 0.0418},
                ],
                "A:cash": [
                    {"trade_date": "2026-12-02", "cum_return": 0.0},
                    {"trade_date": "2026-12-03", "cum_return": 0.0},
                    {"trade_date": "2026-12-04", "cum_return": 0.0},
                ],
            },
        },
        trial_ledger={
            "n_trials": 2,
            "trials": [
                {"trial_seq": 1, "candidate_id": "cand-alpha01", "strategy_family": "trend_vol", "feature_mode": "full", "j_pi": 0.0182, "dsr": 0.91, "pbo": 0.08, "promoted": True, "lockbox_burned": True},
                {"trial_seq": 2, "candidate_id": "cand-beta02", "strategy_family": "event_mom", "feature_mode": "ohlcv_only", "j_pi": 0.0045, "dsr": 0.62, "pbo": 0.21, "promoted": False, "lockbox_burned": False},
            ],
            "lockbox_burns": [{"trial_seq": 1}],
        },
    )


def _assert_v6_chrome(rendered: str) -> None:
    assert "<polyline" not in rendered
    assert 'id="void-particles"' not in rendered
    assert 'class="ambient-field"' in rendered
    assert 'class="ticker-strip"' in rendered
    assert 'class="nav-tab-pill"' in rendered
    assert 'id="pulse-popover"' in rendered
    assert 'class="progress-arc"' in rendered


def _assert_v6_structure(rendered: str) -> None:
    _assert_v6_chrome(rendered)
    rendered = _dashboard_client_payload(rendered)["styles"]  # CHANGED
    assert "--canvas: #050608;" in rendered
    assert "--canvas: #F5F5F7;" in rendered
    assert "--series-c1: #FF453A;" in rendered
    assert "--series-c2: #64D2FF;" in rendered
    assert "--series-bench: #FFD60A;" in rendered


_V6_CORE_TOKENS = (
    "--ease-out: cubic-bezier(0.23, 1, 0.32, 1);",
    "--ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);",
    "--ease-drawer: cubic-bezier(0.32, 0.72, 0, 1);",
    "tickerScroll 92s linear infinite",
    "mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent)",
    "blur(28px) saturate(190%)",
    "tabular-nums lining-nums",
    "animation-play-state: paused;",
    "transform: scale(0.97);",
    "transform-origin: top right;",
    "@media (hover: hover) and (pointer: fine)",
    "@media (prefers-reduced-motion: reduce)",
    "@media (prefers-reduced-transparency: reduce)",
    "animateSvgDraw", "syncTabClip", "syncSegPill", "setHeroFocus",
    "openSkyDetail", "showGlassToast", "applyHoldingsView",
    "seg-mini-pill", "bd-up", "bd-down", "areas-layer", "holdings-scroll",
)

_V6_5_FEATURE_TOKENS = (
    "--sticky-th-bg: #0D0F14;", "--sticky-th-bg: #FFFFFF;",
    'id="live-status-btn"', 'data-session-state="trading"', 'data-session-state="auction"',
    "--rise: #FF453A;", "--fall: #30D158;", "--rise: #D70015;", "--fall: #00893D;",
    "--hurdle-fill: #E5E7EB;", "--hurdle-fill: #2C2C2E;",
    'id="skyline-stage"', 'id="skyline-detail"', 'id="ledger-stage"',
    'id="nav-search-wrap"', 'id="cmd-dropdown"', 'id="glass-toast"',
    "data-holdings-quick-filter", 'data-sort-col="pnl"', 'data-sky-angle="iso"',
    'data-sky-mode="2d"', 'data-sky-mode="3d"', 'data-sky-zoom="in"',
    "aspect-ratio: 1 / 1;", "skyline-canvas", "applySkyZoom",
    "hero-legend-pill", "hero-bench-dot",
    'id="stock-modal"', 'id="sm-kline-svg"', 'id="sm-kline-status"', 'id="sm-kline-reset"', 'data-kline-ma="5"',
    "openStockModal", "buildKlineBars", "border-bottom: none;",
    "height: 50px; padding-top: 6px;", "#FF6B63", "#2E9E7E", "#FF9F0A",
)


def _assert_v6_5_invariants(rendered: str, html_bytes: int) -> None:
    assert html_bytes < 512 * 1024
    assert rendered.count('data-i="') == 0
    assert "3D 仓位栈" not in rendered
    assert "pstack-stage" not in rendered
    assert "⌘K" not in rendered
    assert "transition: all" not in rendered
    assert "scale(0)" not in rendered
    assert "card-sheen" not in rendered
    assert "sheen-card" not in rendered


def _assert_v6_7_upgrades(rendered: str) -> None:
    v6_8_tokens = (
        'data-palette="pnl"', "红绿盈亏", "单色热度", ".sky-cell.up-4", ".sky-cell.m-4",
        "breadth-ring-svg", "ring-arc-up", "ring-arc-dn", "pulse-pill-content", "pulse-ring-content",
        "search-open", "theme-text", "beaconRipple", "scrollbar-width: none",
        "--glass-pop: #111319;", "--glass-pop: #FFFFFF;",
        'id="date-popover"', 'id="cal-grid"', "最新交易日", "影子首日",
        "renderSkyline", "sky-right", "pointer-events: auto",
        'id="ledger-trials-json"', "ledger-summary-strip",
        "主板风险警示（ST/*ST）现行涨跌幅为 ±10%", "历史旧规",
        "--font-sans", "--ease-morph", "480ms var(--ease-apple)",
        "pointInPoly", "lake-fill-0", "era-tone-0", "era-tag-st", "lake-health-dot",
    )
    assert all(tok in rendered for tok in v6_8_tokens)
    assert 'type="date"' not in rendered
    assert "theme-label" not in rendered
    assert "阴影首日" not in rendered
    assert "era-highlight td { background:" not in rendered


def _assert_v6_10_polish(rendered: str) -> None:
    assert "caret-color: var(--text)" in rendered
    assert "caret-color: var(--up)" not in rendered
    assert "transform: scale(1.35)" not in rendered
    assert "rgba(255, 255, 255, 0.88)" in rendered
    assert "rgba(15, 23, 42, 0.75)" in rendered


def _assert_v6_11_polish(rendered: str) -> None:
    assert "--era-color:" in rendered
    assert "var(--era-color" in rendered
    assert ".era-node.active .era-marker i { background: var(--era-color" in rendered
    assert ".nav-search-input" in rendered
    assert "rgba(29, 29, 31, 0.52)" in rendered
    assert "beaconRipple 2.4s cubic-bezier(0.22, 1, 0.36, 1) infinite" in rendered
    assert "transform: scale(2.5); opacity: 0;" in rendered


def _assert_v6_12_polish(rendered: str) -> None:
    assert "--ease-apple: cubic-bezier(0.16, 1, 0.3, 1);" in rendered
    assert "minmax(max-content, 1fr) auto minmax(max-content, 1fr)" in rendered  # CHANGED
    assert "grid-template-columns: max-content auto max-content; justify-content: space-between;" in rendered  # CHANGED
    assert "ResizeObserver" in rendered
    assert "search-idle-caret" not in rendered
    assert "caretBreath" not in rendered
    assert 'id="skyline-canvas"' in rendered
    assert "pointInPoly" in rendered


def _assert_no_third_party_brands(rendered: str) -> None:
    no_sc = re.sub(r"<script[^>]*>.*?</script>|<style[^>]*>.*?</style>", "", rendered, flags=re.S)
    attrs_txt = " ".join(re.findall(r'(?:title|aria-label|placeholder)="([^"]*)"', no_sc, flags=re.I))
    visible_lower = (re.sub(r"<[^>]+>", " ", no_sc) + " " + attrs_txt).lower()
    third_party = ("apple", "github", "iphone", "linear", "spacex", "x.ai", "stripe", "robinhood", "macos", "ipados", "visionos")
    assert all(brand not in visible_lower for brand in third_party)
    assert not re.search(r"\bios\b", visible_lower)


def _assert_v6_15_side_rails(rendered: str) -> None:
    assert 'id="rail-left"' in rendered
    assert 'id="rail-right"' in rendered
    assert "scrolled-dock" in rendered
    assert 'id="spotlight-modal"' in rendered
    assert "search-esc-hint" in rendered
    assert "rgba(255, 255, 255, 0.62)" in rendered


def _assert_v6_16_hover_rails(rendered: str) -> None:
    assert "nav-tab-pill" in rendered
    assert "contain: layout paint" in rendered
    assert "scale(1.12)" in rendered
    assert "rail-tip" in rendered


def _assert_v6_17_zero_clip(rendered: str) -> None:
    assert "nav-tabs-active" not in rendered
    assert "clip-path: inset(4px" not in rendered
    assert ".side-rail-left:hover" not in rendered
    assert "lastPillLeft" in rendered


def _assert_v6_18_scroll_ring(rendered: str) -> None:
    for tok in (
        "rail-top-orb", "rail-top-ring", "rail-top-track", "rail-top-arc",
        "rail-breadth-orb", "syncScrollRing", "scheduleScrollRing",
    ):
        assert tok in rendered
    assert 'r="13.5"' in rendered
    assert 'width="34" height="34" viewBox="0 0 34 34"' in rendered
    assert "width: 34px; height: 34px;" in rendered
    assert "stroke-width: 2.8;" in rendered


def _assert_v6_19_rightward_search(rendered: str) -> None:
    for tok in ("justify-self: end;", "lockSearchClusterForOpen", "unlockSearchClusterOnClose", "clearSearchClusterLock"):
        assert tok in rendered


def _assert_mobile_compat(rendered: str) -> None:
    styles = _dashboard_client_payload(rendered)["styles"]
    assert "viewport-fit=cover" in rendered
    assert 'navBar.classList.toggle("scrolled",y>8)' in rendered or 'navBar.classList.toggle("scrolled", y > 8)' in rendered
    for tok in (
        "@media (max-width:768px)",
        ".nav-bar.scrolled",
        "rgba(14,15,18,0.94)",
        "rgba(255,255,255,0.94)",
        "saturate(180%) blur(20px)",
        "-webkit-backdrop-filter:saturate(180%) blur(20px)",
        "env(safe-area-inset-top",
        "-webkit-overflow-scrolling:touch",
        "max-height:85dvh",
    ):
        assert tok in styles.replace(", ", ",").replace(": ", ":").replace(") {", "){")


def test_dashboard_mobile_compat_and_scrolled_navbar_opacity():
    rendered = build_dashboard_html(_v5_sample_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    _assert_mobile_compat(rendered)
    _assert_no_third_party_brands(rendered)


def _assert_v6_motion(rendered: str) -> None:
    raw_bytes = len(rendered.encode("utf-8"))
    rendered = rendered.replace(
        'body{visibility:hidden}</style>', _dashboard_client_payload(rendered)["styles"] + "</style>"
    )  # CHANGED
    assert all(tok in rendered for tok in _V6_CORE_TOKENS)
    assert all(tok in rendered for tok in _V6_5_FEATURE_TOKENS)
    assert ".flag-reason { color: var(--up);" not in rendered
    assert ".flag-reason { color: var(--text-muted);" in rendered
    _assert_v6_5_invariants(rendered, raw_bytes)
    _assert_v6_7_upgrades(rendered)
    _assert_v6_10_polish(rendered)
    _assert_v6_11_polish(rendered)
    _assert_v6_12_polish(rendered)
    _assert_v6_15_side_rails(rendered)
    _assert_v6_16_hover_rails(rendered)
    _assert_v6_17_zero_clip(rendered)
    _assert_v6_18_scroll_ring(rendered)
    _assert_v6_19_rightward_search(rendered)
    _assert_no_third_party_brands(rendered)


def test_v4_sculpted_glass_bezier_and_pure_chinese_copy():
    state = _v5_sample_state()
    state.research = {
        "cctv_news": [{
            "published_at": "19:00 新闻联播",
            "title": "聚焦集成电路自主可控与设备更新",
            "sectors": ["半导体/国产替代", "高端制造"],
            "sentiment": "偏多",
            "summary": "强调产业链韧性与关键核心技术攻关。<img src=x onerror=alert(9)>",
        }]
    }
    rendered = build_dashboard_html(state)
    visible_html = re.sub(r"<script[^>]*>.*?</script>|<style[^>]*>.*?</style>", "", rendered, flags=re.S)
    zh_tokens = (
        "实盘执行台", "现任冠军·大资金", "挑战者01·大资金", "主板被动基准", "纯现金基准",
        "3000元极微轨", "总净值", "委托与成交流水", "已平仓交易归因",
        "历史行情库", "36 年全史行情库", "新闻联播 · 政策情报", "半导体/国产替代",
        "60 日收益热力天际线", "2D 平面", "3D 天际线",
    )
    forbidden_en = (
        "EXECUTION DESK", "Order Blotter", "Closed-Trade Attribution",
        "IMPLEMENTATION SHORTFALL", "STRATEGY BOOKS", "Passive Null", "Micro-Canary", "盘带湖",
    )
    assert all(tok in visible_html for tok in zh_tokens)
    assert all(tok not in visible_html for tok in forbidden_en)
    assert "<img src=x onerror=" not in rendered
    assert "&lt;img src=x onerror=alert(9)&gt;" in rendered
    _assert_v6_structure(rendered)
    _assert_v6_motion(rendered)


def test_dashboard_ro_sqlite_handles_hash_and_percent_filenames(tmp_path: Path):
    names = ("literal#tag.db", "literal%20name.db")
    for fname in names:
        db_path = tmp_path / fname
        ShadowLedger(db_path).init_arena(challenger_ids=("chall_1",))
    for fname in names:
        state = load_dashboard_state(shadow_db=tmp_path / fname, trade_date="2026-12-04")
        assert state.shadow_summary["connected"] is True
        assert "incumbent" in state.shadow_summary["tracks"]["A"]
    existing = {p.name for p in tmp_path.iterdir()}
    assert "literal" not in existing
    assert all(name.startswith(names) for name in existing)


# CHANGED: Cover both a checkpointed arena and one with committed WAL frames.
def test_dashboard_ro_sqlite_creates_no_sidecars(tmp_path: Path):
    db_path = tmp_path / "literal#tag.db"
    ShadowLedger(db_path).init_arena()
    before_mtime = db_path.stat().st_mtime_ns
    state = load_dashboard_state(shadow_db=db_path, trade_date="2026-01-01")
    assert state.shadow_summary["connected"] is True
    assert db_path.stat().st_mtime_ns == before_mtime


def test_dashboard_ro_sqlite_reads_live_wal(tmp_path: Path):  # CHANGED
    db_path = tmp_path / "live.db"
    ShadowLedger(db_path).init_arena()
    with closing(sqlite3.connect(db_path)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("UPDATE shadow_arms SET arm_id = 'wal_incumbent' WHERE track = 'A' AND arm_id = 'incumbent'")
        writer.commit()
        assert (tmp_path / "live.db-wal").stat().st_size > 32
        state = load_dashboard_state(shadow_db=db_path, trade_date="2026-01-01")
        assert "wal_incumbent" in state.shadow_summary["tracks"]["A"]


def _seed_60d_shadow_arena(db_path: Path) -> str:  # CHANGED
    sl = ShadowLedger(db_path)
    sl.init_arena(challenger_ids=("chall_1",))
    cur, dts = date(2026, 1, 1), []
    while len(dts) < 60:
        if cur.weekday() < 5:
            dts.append(cur.isoformat())
        cur += timedelta(days=1)
    px = Decimal("10")
    for i, dt in enumerate(dts):
        symbol = "sh.600030"
        quote = LiveQuote(
            symbol, "600030", "中信证券", px, px, px, Decimal("11"), Decimal("9"),
            Decimal("100000"), Decimal("1000000"), False, False, f"{dt}T14:40:00+08:00", dt,
        )
        order = ShadowOrderSpec(symbol, ("BUY", "SELL")[i % 2], 100, expected_price=px)
        sl.run_shadow_session(dt, {symbol: quote}, {
            (track, arm): [order] for track in ("A", "B") for arm in ("incumbent", "chall_1")
        })
    return dts[-1]


def _full_dashboard_state(tmp_path: Path) -> DashboardState:  # CHANGED
    db_path = tmp_path / "shadow_60d.db"
    last_dt = _seed_60d_shadow_arena(db_path)
    state = load_dashboard_state(shadow_db=db_path, trade_date=last_dt)
    assert state.shadow_summary["sessions_completed"] == 60
    assert sum(map(len, state.shadow_summary["tracks"].values())) == 8
    assert len(state.shadow_summary["recent_orders"]) == 240
    assert all(o["status"] == "FILLED" for o in state.shadow_summary["recent_orders"])
    assert len(state.shadow_summary["closed_trades"]) == 120
    state.trial_ledger = {"n_trials": 100, "trials": [
        {"trial_seq": i, "candidate_id": f"candidate_{i:03d}", "strategy_family": "mom_v1",
         "feature_mode": "combined", "j_pi": 0.001, "dsr": 0.99, "pbo": 0.1,
         "lockbox_burned": False, "promoted": False}
        for i in range(1, 101)
    ]}
    return state


def _dashboard_client_payload(rendered: str) -> dict:  # CHANGED
    encoded = rendered.split('data-encoding="gzip-base64">', 1)[1].split("</script>", 1)[0]  # CHANGED
    return json.loads(gzip.decompress(base64.b64decode(encoded)))


def test_dashboard_markdown_blocks_and_inline_html_are_safe():  # CHANGED
    markdown = """# 一级
## 二级
### 三级
#### 四级
**重点与 `x < y`** *斜体* <img src=x onerror=alert(1)> &
> 引用
- 第一项
* 第二项
1. 有序
---
| 标题 | 值 |
| --- | :---: |
| **风险** | <script>alert(1)</script> |
```python
if x > y:
    print("**literal**")
```"""
    rendered = _render_markdown(markdown)
    assert rendered == (
        '<h1>一级</h1><h2>二级</h2><h3>三级</h3><h4>四级</h4>'
        '<p><strong>重点与 <code>x &lt; y</code></strong> <em>斜体</em> &lt;img src=x onerror=alert(1)&gt; &amp;</p>'
        '<blockquote>引用</blockquote><ul><li>第一项</li><li>第二项</li></ul><ol><li>有序</li></ol><hr>'
        '<table><thead><tr><th scope="col">标题</th><th scope="col">值</th></tr></thead><tbody><tr>'
        '<td><strong>风险</strong></td><td>&lt;script&gt;alert(1)&lt;/script&gt;</td></tr></tbody></table>'
        '<pre><code>if x &gt; y:&#10;    print(&quot;**literal**&quot;)</code></pre>'
    )
    assert _render_markdown('&#60;script&#62;') == '<p>&amp;#60;script&amp;#62;</p>'


def test_playbooks_and_reviews_use_safe_markdown_and_canonical_bot_labels():  # CHANGED
    state = _sample_xss_state()
    names = {"A1": "deepseek-v4-flash", "A2": "Mimov2.6pro", "A3": "glm5.3flash", "A5": "gemini 4 neon"}
    markdown = '## 执行纪律\n**glm 5.3 flash** / A:A1 / B:B3\n<script>alert(1)</script>'
    state.research = {
        "bot_playbooks": [{"arm_id": arm, "model_name": model, "content_md": markdown} for arm, model in names.items()],
        "reviews": [{"report_type": kind, "date": state.trade_date, "title": kind, "content_md": markdown} for kind in ("daily", "weekend")],
    }
    html = build_dashboard_html(state)
    visible = re.sub(r'<[^>]+>', '', html.split('<script id="tapelock-state-json"', 1)[0])
    labels = ('A1 · Deepseek V4 Flash', 'A2 · Mimo V2.6 Pro', 'A3 · GLM 5.3 Flash', 'A5 · Gemini 4 Neon')
    assert all(label in visible for label in labels)
    assert not re.search(r'A:A\d|B:B\d|glm5\.3flash|mimov2\.6pro', visible, re.IGNORECASE)
    payload = _dashboard_client_payload(html)["research"]
    for item in payload["playbooks"] + payload["reviews"]:
        assert item['body_html'] == ('<h2>执行纪律</h2><p><strong>GLM 5.3 Flash</strong> / A1 / B3'
                                     '<br>&lt;script&gt;alert(1)&lt;/script&gt;</p>')
    assert all(f'id="{button}"' in html for button in ('pb-read', 'pb-wk-read'))


# CHANGED: Decode the column dictionaries independently of the browser.
def _dashboard_table_columns(rendered: str) -> dict:
    payload = _dashboard_client_payload(rendered)
    tables = {}
    for name, (count, columns) in payload["tables"].items():
        assert count == {"blotter": 240, "closed": 120, "trial": 100}[name]
        assert all(len(indices) == count for _, indices in columns)
        tables[name] = [[values[i] for i in indices] for values, indices in columns]
    return tables


def _assert_full_shadow_history(tables: dict, state: DashboardState) -> None:  # CHANGED
    expected_orders = [(row["trade_date"], row["status"], row["symbol"]) for row in state.shadow_summary["recent_orders"]]
    dates, statuses, symbols = (tables["blotter"][i] for i in (0, 1, 4))
    assert list(zip(dates, statuses, symbols)) == expected_orders
    assert sum(row == ("2026-01-01", "FILLED") for row in zip(dates, statuses)) == 4
    expected_closes = [(row["trade_date"], row["symbol"]) for row in state.shadow_summary["closed_trades"]]
    assert list(zip(tables["closed"][0], tables["closed"][3])) == expected_closes


def test_60_day_full_arena_and_100_trials_html_under_512kib(tmp_path: Path):  # CHANGED
    state = _full_dashboard_state(tmp_path)
    rendered = build_dashboard_html(state)
    assert len(rendered.encode("utf-8")) < 524_288
    tables = _dashboard_table_columns(rendered)
    _assert_full_shadow_history(tables, state)
    assert tables["trial"][:2] == [list(range(1, 101)), [f"candidate_{i:03d}" for i in range(1, 101)]]


def test_serve_dashboard_ipv6_loopback(monkeypatch):
    srv = _create_dashboard_server("::1", 0, DashboardConfig())
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://[::1]:{port}/healthz", timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}
    finally:
        srv.shutdown()
        srv.server_close()

    called = {}
    monkeypatch.setattr("tapelock.dashboard._ThreadingHTTPServerV6.serve_forever", lambda self: called.setdefault("host", self.server_address[0]))
    serve_dashboard(host="::1", port=0)
    assert called["host"] == "::1"


def test_cli_dashboard_build_reports_utf8_byte_count(tmp_path: Path, capsys):
    out_html = tmp_path / "dash_bytes.html"
    rc = cli_main(["dashboard", "--build", "--shadow-db", str(tmp_path / "missing_s.db"), "--ledger-db", str(tmp_path / "missing_t.db"), "--lake-dir", str(tmp_path / "missing_l"), "--output", str(out_html), "--trade-date", "2026-12-04"])
    assert rc == 0
    stdout = capsys.readouterr().out
    m = re.search(r"Wrote dashboard HTML \((\d+) bytes\)", stdout)
    assert m is not None
    actual_bytes = len(out_html.read_bytes())
    char_count = len(out_html.read_text(encoding="utf-8"))
    assert int(m.group(1)) == actual_bytes
    assert actual_bytes > char_count


def _seed_scroll_test_state() -> DashboardState:
    state = _v5_sample_state()
    state.shadow_summary["positions"] = [{"track": "A", "arm_id": "incumbent", "symbol": "sh.600030"}]
    state.preview_0845 = {
        "sell_only_holdings": [],
        "overnight_events": [{"code_6": "600030", "event_type": "ANNOUNCEMENT", "direction": 1.0, "title": f"隔夜公告-{i:02d}"} for i in range(1, 11)],
    }
    state.research = {
        "cctv_news": [
            {"published_at": f"2026-12-06 19:{i:02d}", "source": "CCTV", "title": f"新闻联播测试条目-{i:02d}", "summary": f"央视摘要全文-{i:02d}", "sectors": ["高端制造"], "sentiment": "偏多"}
            for i in range(1, 11)
        ],
        "macro_news": [
            {"published_at": f"2026-12-07 10:{i:02d}", "source": "WSCN", "title": f"华尔街见闻快讯-{i:02d}", "summary": f"见闻快讯正文-{i:02d}"}
            for i in range(1, 21)
        ],
        "held_stock_announcements": [
            {"symbol": "sh.600030", "published_at": f"2026-12-06 08:{i:02d}", "source": "CNINFO", "title": f"持仓公告-{i:02d}", "summary": f"持仓摘要-{i:02d}"}
            for i in range(1, 13)
        ],
        "reviews": [
            {"date": f"2026-12-0{i}", "report_type": "daily", "source": "TapeLock", "title": f"审计复盘-{i:02d}", "summary": f"复盘摘要-{i:02d}", "content_md": f"复盘正文-{i:02d}"}
            for i in range(1, 9)
        ],
    }
    return state


def _assert_all_news_items_rendered(rendered: str) -> None:
    prefixes = (
        ("新闻联播测试条目", 10),
        ("央视摘要全文", 10),
        ("隔夜公告", 10),
        ("华尔街见闻快讯", 20),
        ("见闻快讯正文", 20),
        ("持仓公告", 12),  # CHANGED
        ("审计复盘", 8),
    )
    for prefix, count in prefixes:
        for i in range(1, count + 1):
            assert f"{prefix}-{i:02d}" in rendered
    assert "notes.slice(0,4)" not in rendered and "notes.slice(0, 4)" not in rendered


def _assert_scrollable_news_css(rendered: str) -> None:
    norm_css = re.sub(r"\s*([{:;,>])\s*", r"\1", _dashboard_client_payload(rendered)["styles"])
    for sel in (".cctv-grid{", ".digest-scroll{", ".digest-wrap{", ".intel-panel>.table-wrap{", ".sm-list{"):
        idx = norm_css.find(sel)
        assert idx != -1, f"missing CSS rule for {sel}"
        rule_block = norm_css[idx:norm_css.find("}", idx) + 1]
        assert all(prop in rule_block for prop in ("overflow-y:auto", "min-height:0", "-webkit-overflow-scrolling:touch", "overscroll-behavior:contain"))


def test_news_announcements_and_macro_flashes_untruncated_and_scrollable():
    rendered = build_dashboard_html(_seed_scroll_test_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    _assert_no_third_party_brands(rendered)
    _assert_all_news_items_rendered(rendered)
    _assert_scrollable_news_css(rendered)


def _sample_multidate_dashboard_state() -> DashboardState:
    state = _v5_sample_state()
    state.market_pulse = {
        "trade_date": "2026-12-04",
        "indices": [{"name": "上证指数", "last": 3420.0, "pct": 0.012}],
        "advancers": 3100, "decliners": 1900, "limit_up": 65, "limit_down": 8, "updated_at": "2026-12-04 15:00",
    }
    state.shadow_summary["recent_orders"] = [
        {"trade_date": "2026-12-04", "track": "A", "arm_id": "incumbent", "symbol": "sh.600030", "side": "BUY", "filled_qty": 100, "exec_price": 25.0, "status": "FILLED"},
        {"trade_date": "2026-12-03", "track": "A", "arm_id": "incumbent", "symbol": "sz.000001", "side": "BUY", "filled_qty": 200, "exec_price": 11.5, "status": "FILLED"},
    ]
    state.shadow_summary["closed_trades"] = [
        {"entry_date": "2026-12-01", "trade_date": "2026-12-04", "symbol": "sh.600030", "net_pnl": 350.0, "holding_days": 3, "track": "A", "arm_id": "incumbent"},
        {"entry_date": "2026-11-28", "trade_date": "2026-12-02", "symbol": "sz.000858", "net_pnl": -120.0, "holding_days": 2, "track": "A", "arm_id": "incumbent"},
    ]
    state.research = {
        "cctv_news": [{"trade_date": f"2026-12-{d:02d}", "published_at": f"2026-12-{d:02d} 19:00", "source": "CCTV", "title": f"新闻联播-{d:02d}", "summary": f"政策摘要-{d:02d}"} for d in range(1, 17)],
        "macro_news": [{"trade_date": f"2026-12-{d:02d}", "published_at": f"2026-12-{d:02d} 10:00", "source": "WSCN", "title": f"宏观快讯-{d:02d}", "summary": f"快讯正文-{d:02d}"} for d in (2, 3, 4)],
        "pulse_by_date": {
            "2026-12-03": {"trade_date": "2026-12-03", "indices": [{"name": "上证指数", "last": 3380.0, "pct": -0.005}], "advancers": 1800, "decliners": 3200, "limit_up": 28, "limit_down": 19, "updated_at": "2026-12-03 15:00"},
            "2026-12-02": {"trade_date": "2026-12-02", "indices": [{"name": "上证指数", "last": 3396.0, "pct": 0.002}], "advancers": 2600, "decliners": 2400, "limit_up": 41, "limit_down": 9, "updated_at": "2026-12-02 15:00"},
        },
        "reviews": [
            {"date": "2026-12-04", "report_type": "daily", "title": "每日复盘-1204", "content_md": "1204复盘全文"},
            {"date": "2026-12-03", "report_type": "daily", "title": "每日复盘-1203", "content_md": "1203复盘全文"},
            {"date": "2026-12-06", "report_type": "weekend", "title": "周末复盘-1206", "content_md": "1206周末纪要"},
        ],
    }
    return state


def _assert_multidate_research_payload(res: dict) -> None:
    assert (len(res["news_dates"]), res["news_dates"][0], res["news_dates"][-1]) == (14, "2026-12-16", "2026-12-03")
    assert res["macro_dates"] == ["2026-12-04", "2026-12-03", "2026-12-02"]
    assert res["pulse_dates"] == ["2026-12-04", "2026-12-03", "2026-12-02"]
    assert res["review_dates"] == ["2026-12-06", "2026-12-04", "2026-12-03"]
    assert res["news_by_date"]["2026-12-16"][0]["title"] == "新闻联播-16"
    assert res["macro_by_date"]["2026-12-02"][0]["title"] == "宏观快讯-02"
    assert res["pulse_by_date"]["2026-12-03"]["advancers"] == 1800


def test_multi_date_grouping_and_date_switcher_html_controls():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    _assert_no_third_party_brands(rendered)
    _assert_scrollable_news_css(rendered)
    _assert_multidate_research_payload(_dashboard_client_payload(rendered)["research"])
    assert all(f'data-date-switcher="{k}"' in rendered for k in ("cctv", "events", "held-events", "macro", "pulse", "review", "weekend", "blotter", "closed"))  # CHANGED
    assert "<select" not in rendered
    assert rendered.count("data-ds-trigger data-value=") == 9  # CHANGED
    assert 'id="shared-date-popover"' in rendered
    assert 'id="shared-cal-grid"' in rendered
    assert "全部日期" in rendered
    assert "bindDateSwitcher" in rendered


def test_right_rail_ring_symmetry_midpoint_and_thick_scroll_stroke():
    rendered = build_dashboard_html(_v5_sample_state())
    compact_css = _dashboard_client_payload(rendered)["styles"].replace(" ", "")
    assert "stroke-width:2.8" in compact_css
    assert "width:34px;height:34px" in compact_css
    assert "left:50%;top:50%" in compact_css
    assert 'id="rail-breadth-btn"' in rendered
    assert "rail-breadth-orb" in rendered
    assert 'id="rail-top-btn"' in rendered
    assert 'r="13.5"' in rendered


def test_unified_segmented_date_pills_and_macro_audit_divider():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    html_only = rendered.split('<script id="tapelock-state-json"', 1)[0]
    assert (html_only.count('data-ds-mode="today"'), html_only.count('data-ds-mode="all"')) == (9, 9)  # CHANGED
    assert all(tok not in rendered for tok in ("data-ds-prev", "data-ds-next", "ds-chev"))
    assert 'class="digest-divider"' in rendered
    styles_norm = _dashboard_client_payload(rendered)["styles"].replace(" ", "")
    assert "grid-template-columns:minmax(0,1fr)1pxminmax(0,1fr)" in styles_norm
    assert ".digest-divider{width:1px;align-self:stretch;background:var(--hairline-strong);}" in styles_norm
    assert ".digest-divider{width:auto;height:1px;margin:2px0;}" in styles_norm


def test_announcements_keep_bjt_today_separate_from_historical_filing_date():  # CHANGED
    state = _sample_xss_state()
    state.trade_date = '2026-12-08'
    state.preview_0845 = None
    state.shadow_summary['positions'] = [{'track': 'A', 'arm_id': 'A3', 'symbol': 'sh.600030', 'qty': 100}]
    state.research = {
        'bot_playbooks': [{'track': 'A', 'arm_id': 'A3', 'model_name': 'glm5.3flash'}],
        'cninfo_announcements': [{'code': 'sh.600030', 'stock_name': '中信证券', 'ann_date': '2026-12-05',
                                  'effective_trade_date': '2026-12-07', 'title': '分红公告'}],
    }
    rendered = build_dashboard_html(state)
    for key in ('events', 'held-events'):
        assert f'data-date-switcher="{key}" data-include-all="1" data-value="2026-12-05" data-today="2026-12-08"' in rendered
    held = rendered.split('id="held-events-list"', 1)[1].split('</ul>', 1)[0]
    assert 'data-ann-date="2026-12-05"' in held and '>2026-12-05</time>' in held
    assert '2026-12-07' not in held and 'A3 · GLM 5.3 Flash' in held
    assert _dashboard_client_payload(rendered)['research']['cninfo_dates'] == ['2026-12-05']


def test_smooth_svg_rings_geometric_precision():
    rendered = build_dashboard_html(_v5_sample_state())
    assert rendered.count('shape-rendering="geometricPrecision"') >= 5
    assert 'viewBox="0 0 100 100" shape-rendering="geometricPrecision" class="progress-arc"' in rendered
    assert 'class="breadth-ring-svg" width="30" height="30" viewBox="0 0 100 100" shape-rendering="geometricPrecision"' in rendered


def test_ticker_marquee_resolves_chinese_stock_names_without_duckdb(tmp_path: Path):
    import pandas as pd

    shadow_db = tmp_path / "shadow.db"
    lake_dir = tmp_path / "lake"
    lake_dir.mkdir()
    sl = ShadowLedger(shadow_db)
    sl.init_arena()
    quote = LiveQuote(
        symbol="sh.601225", code_6="601225", name="陕西煤业",
        price=Decimal("27.23"), prev_close=Decimal("27.10"), open=Decimal("27.15"),
        high=Decimal("27.40"), low=Decimal("27.00"), volume=Decimal("100000"),
        amount=Decimal("2723000.00"), is_suspended=False, is_st=False,
        beijing_ts="2026-12-07T14:40:00+08:00", trade_date="2026-12-07",
    )
    sl.run_shadow_session("2026-12-07", {"sh.601225": quote}, {("A", "incumbent"): [ShadowOrderSpec("sh.601225", "BUY", 100, expected_price=Decimal("27.23"))]})
    pd.DataFrame([{"code": "sh.601225", "symbol": "601225", "code_name": "陕西煤业", "status": 1}]).to_parquet(
        lake_dir / "dim_instrument.parquet", index=False
    )

    state = load_dashboard_state(shadow_db=shadow_db, lake_dir=lake_dir, trade_date="2026-12-07")
    assert state.shadow_summary["positions"][0]["name"] == "陕西煤业"
    rendered = build_dashboard_html(state)
    assert '<span class="ticker-name">陕西煤业</span>' in rendered

    # Also verify fallback resolution when lake_dir is omitted and name equals raw symbol.
    state.shadow_summary["positions"][0]["name"] = "sh.601225"
    rendered_fallback = build_dashboard_html(state)
    assert '<span class="ticker-name">陕西煤业</span>' in rendered_fallback


def test_expanded_rationale_and_fees_renders_full_width_subrow_card():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    assert "rationale-box" not in rendered
    assert "rationale-toggle" in rendered
    assert "rationale-subrow" in rendered
    assert 'colspan="9"' in rendered and 'colspan="8"' in rendered
    assert "交易理由 / 策略依据" in rendered
    assert "平仓归因 / 策略依据" in rendered
    assert "税费明细" in rendered
    assert "fee-chip" in rendered


def test_date_picker_label_matches_date_font_weight_and_style():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    styles_norm = _dashboard_client_payload(rendered)["styles"].replace(" ", "")
    for rule_prefix in (
        ".date-pick-btn{",
        ".date-switcher.ds-pick-btn{",
        ".date-pick-btn:disabled{",
        ".ds-pick-label,#date-pick-label{",
        ".date-switcher.seg-mini-btn{",
    ):
        idx = styles_norm.find(rule_prefix)
        assert idx != -1, f"missing rule {rule_prefix}"
        block = styles_norm[idx:styles_norm.find("}", idx) + 1]
        assert "font-weight:700;" in block
        assert "font-weight:600" not in block
        assert "font-weight:500" not in block
    assert ".date-toolbar.seg-mini-btn,.date-toolbar.seg-mini-btn.active," in styles_norm
    assert 'data-ds-label>选择日期</span>' in rendered
    assert "MicrosoftYaHeiUI" in styles_norm[styles_norm.find(".ds-pick-label,#date-pick-label{"):styles_norm.find("}", styles_norm.find(".ds-pick-label,#date-pick-label{")) + 1]


def test_active_nav_tab_and_segmented_pills_preserve_hover_contrast():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    styles = _dashboard_client_payload(rendered)["styles"]
    styles_norm = styles.replace(" ", "").replace("\n", "")
    assert ".tab-btn:hover" not in styles_norm
    assert '.tab-btn:not([aria-selected="true"]):hover' in styles_norm
    assert '.tab-btn[aria-selected="true"],.tab-btn[aria-selected="true"]:hover,.tab-btn[aria-selected="true"]:focus-visible{color:var(--seg-active-ink);background:transparent;font-weight:600;}' in styles_norm
    assert "--seg-active-bg:#F5F5F7;--seg-active-ink:#050608;" in styles_norm
    assert "--seg-active-bg:#1D1D1F;--seg-active-ink:#FFFFFF;" in styles_norm
    for tok in (
        ".seg-mini-btn:not(.active):hover",
        ".seg-mini-btn.active,.seg-mini-btn.active:hover,.seg-mini-btn.active:focus-visible",
        ".filter-chip:not(.active):hover",
        ".filter-chip.active,.filter-chip.active:hover,.filter-chip.active:focus-visible",
        ".date-pick-btn:not(.active):not(:disabled):hover",
        ".cal-quick-btn:not(.active):not(:disabled):hover",
        ".cal-quick-btn.active,.cal-quick-btn.active:hover,.cal-quick-btn.active:focus-visible",
        '.rationale-toggle:not([aria-expanded="true"]):hover',
        '.rail-btn:not([aria-selected="true"]):hover',
    ):
        assert tok in styles_norm, f"missing hover guard {tok}"


def test_stock_kline_modal_wheel_zoom_replaces_fixed_range_buttons():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    assert "data-kline-range" not in rendered
    assert ">20日<" not in rendered and ">40日<" not in rendered
    assert 'id="sm-kline-status"' in rendered
    assert 'id="sm-kline-reset"' in rendered
    assert "滚轮缩放 / 拖动平移" in rendered
    rendered_compact = rendered.replace(", ", ",")
    for tok in ('addEventListener("wheel"', "zoomKlineAt", "smViewStart", "smViewEnd", "resetKlineView", "normalizeKlineBars(provided.slice(-90))"):  # CHANGED
        assert tok in rendered_compact


def _seed_staged_cninfo_dashboard_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Dict[str, Any]]:
    import pandas as pd
    from tapelock.intel import IntelStore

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
        beijing_ts="2026-12-06T14:40:00+08:00", trade_date="2026-12-06",
    )
    sl.run_shadow_session("2026-12-06", {"sh.600030": q}, {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 100, expected_price=Decimal("25.50"))]})
    pd.DataFrame([{"code": "sh.600030", "symbol": "600030", "code_name": "中信证券", "status": 1}]).to_parquet(lake_dir / "dim_instrument.parquet", index=False)
    pd.DataFrame([
        {"announcement_id": "lake_1", "code": "sh.600030", "ann_date": "2026-12-05", "ann_ts": "2026-12-05T08:00:00+08:00", "ts_precision": "SUB_DAY", "effective_trade_date": "2026-12-05", "first_seen_ts": None, "title": "关于回购股份进展的公告", "adjunct_url": "http://static.cninfo.com.cn/finalpage/2026-12-05/lake_1.pdf", "year": 2026},
        {"announcement_id": "lake_future", "code": "sh.600030", "ann_date": "2026-12-06", "ann_ts": "2026-12-06T08:00:00+08:00", "ts_precision": "SUB_DAY", "effective_trade_date": "2026-12-06", "first_seen_ts": "2026-12-08T09:00:00+08:00", "title": "未来才采集的公告", "adjunct_url": "", "year": 2026},
    ]).to_parquet(staging_dir / "sh.600030.parquet", index=False)
    IntelStore(intel_db).upsert_cninfo_announcements([
        {"announcement_id": "lake_1", "code": "sh.600030", "stock_name": "中信证券", "ann_date": "2026-12-05", "title": "关于回购股份进展的公告", "adjunct_url": "http://static.cninfo.com.cn/finalpage/2026-12-05/lake_1.pdf"},
        {"announcement_id": "intel_2", "code": "sh.600030", "stock_name": "中信证券", "ann_date": "2026-12-04", "title": "第九届董事会第二十次会议决议公告"},
    ])
    preview = {"sell_only_holdings": [], "overnight_events": [
        {"code": "sh.600030", "code_6": "600030", "ann_date": "2026-12-06", "event_type": "EARNINGS_REVISION", "direction": 1.0, "title": "2026年年度业绩预增公告"},
    ]}
    return shadow_db, intel_db, lake_dir, preview


def _assert_events_card_rendered(rendered: str) -> None:
    expected = ("关于回购股份进展的公告", "第九届董事会第二十次会议决议公告", "2026年年度业绩预增公告", "中信证券", "L1 · 股份回购", "一般公告")
    assert all(tok in rendered for tok in expected)
    assert "未来才采集的公告" not in rendered
    events = rendered.split('id="events-tbody"', 1)[1].split("</tbody>", 1)[0]  # CHANGED
    assert events.count("关于回购股份进展的公告") == 1  # CHANGED
    assert 'data-date-switcher="events"' in rendered
    assert 'id="events-tbody"' in rendered


def test_events_card_multi_date_grouping_dedup_and_staged_lake_loading(tmp_path: Path):
    shadow_db, intel_db, lake_dir, preview = _seed_staged_cninfo_dashboard_fixture(tmp_path)
    state = load_dashboard_state(shadow_db=shadow_db, intel_db=intel_db, lake_dir=lake_dir, preview_0845=preview, trade_date="2026-12-06")
    rendered = build_dashboard_html(state)
    assert len(rendered.encode("utf-8")) < 512 * 1024
    _assert_no_third_party_brands(rendered)
    _assert_scrollable_news_css(rendered)
    _assert_events_card_rendered(rendered)
    payload = _dashboard_client_payload(rendered)
    assert payload["research"]["cninfo_dates"] == ["2026-12-06", "2026-12-05", "2026-12-04"]
    assert len(payload["research"]["cninfo_announcements"]) == 3
    html_only = rendered.split('<script id="tapelock-state-json"', 1)[0]
    assert (html_only.count('class="event-row"'), html_only.count('class="event-row" data-ann-date="2026-12-06"')) == (3, 1)  # CHANGED
    assert 'data-ann-date="2026-12-05" hidden' in html_only
    assert 'data-ann-date="2026-12-04" hidden' in html_only


def test_stock_kline_modal_ma10_line_legend_and_tooltip():
    rendered = build_dashboard_html(_sample_multidate_dashboard_state())
    assert len(rendered.encode("utf-8")) < 512 * 1024
    styles = _dashboard_client_payload(rendered)["styles"]
    for tok in (".sm-ma-dot.ma10", ".k-ma10", "--ma10: #C084FC;", "--ma10: #7C3AED;"):
        assert tok in styles, f"missing MA10 style token {tok}"
    rendered_compact = rendered.replace(", ", ",")
    for tok in (
        'data-kline-ma="10"',
        'id="sm-ma10"',
        "calcMA(smFullBars,10)",
        "smFullMa10.slice",
        "MA5 / MA10 / MA20",
        'setText("sm-ma10"',
    ):
        assert tok in rendered_compact, f"missing MA10 token {tok}"


def test_cn_turnover_magnitude_units_boundaries():
    cases = (
        (1.25e8, "¥1.25 亿"),
        (1e8, "¥1.00 亿"),
        (2.7e7, "¥2.70 千万"),
        (1e7, "¥1.00 千万"),
        (3.85e6, "¥3.85 百万"),
        (1e6, "¥1.00 百万"),
        (4.5e5, "¥45.00 万"),
        (1e4, "¥1.00 万"),
        (8500, "¥8500"),
        (None, "—"),
        (float("nan"), "—"),
    )
    assert [(_fmt_cn_turnover(v), exp) for v, exp in cases] == [(exp, exp) for _, exp in cases]
    compact = build_dashboard_html(_sample_multidate_dashboard_state()).replace(", ", ",").replace(" ", "")
    assert 'setT("sm-amt",quotesMatchDate?formatCnTurnover(' in compact and 'setT("sm-amt","¥"' not in compact


def _sample_dual_track_state() -> DashboardState:
    orders = [
        {
            "order_id": 100 - idx, "trade_date": "2026-12-07",
            "track": "A" if idx % 2 == 0 else "B",
            "arm_id": f"A{(idx % 4) + 1}" if idx % 2 == 0 else f"B{(idx % 3) + 1}",
            "symbol": f"sh.6000{idx:02d}", "name": f"样本标的{idx:02d}",
            "side": "BUY" if idx % 3 else "SELL", "filled_qty": 100,
            "exec_price": 12.5 + idx * 0.2, "status": "FILLED",
        }
        for idx in range(25)
    ]
    nav_a = [{"trade_date": "2026-12-04", "cum_return": 0.0, "total_equity": 100000.0}, {"trade_date": "2026-12-07", "cum_return": 0.05, "total_equity": 105000.0}]
    nav_b = [{"trade_date": "2026-12-04", "cum_return": 0.0, "total_equity": 3000.0}, {"trade_date": "2026-12-07", "cum_return": 0.04, "total_equity": 3120.0}]
    return DashboardState(
        generated_at="2026-12-07T15:05:00+08:00", trade_date="2026-12-07", market_phase="已收盘",
        shadow_summary={
            "sessions_completed": 2, "min_sessions": 10, "mean_shortfall_bps": -1.25,
            "tracks": {
                "A": {
                    "A1": {"name": "A1 · 动量甲", "total_equity": 112000.0, "live_cash": 40000.0, "cum_return": 0.12, "position_pct": 64.3},
                    "A2": {"name": "A2 · 动量乙", "total_equity": 108000.0, "live_cash": 54000.0, "cum_return": 0.08, "position_pct": 50.0},
                    "A3": {"name": "A3 · 动量丙", "total_equity": 105000.0, "live_cash": 70000.0, "cum_return": 0.05, "position_pct": 33.3},
                    "A4": {"name": "A4 · 动量丁", "total_equity": 99000.0, "live_cash": 99000.0, "cum_return": -0.01, "position_pct": 0.0},
                },
                "B": {
                    "B1": {"name": "B1 · 极微甲", "total_equity": 3120.0, "live_cash": 1000.0, "cum_return": 0.04, "position_pct": 67.9},
                    "B2": {"name": "B2 · 极微乙", "total_equity": 3050.0, "live_cash": 2000.0, "cum_return": 0.0167, "position_pct": 34.4},
                    "B3": {"name": "B3 · 极微丙", "total_equity": 2980.0, "live_cash": 2980.0, "cum_return": -0.0067, "position_pct": 0.0},
                },
            },
            "nav_series": {"A:A1": nav_a, "A:A2": nav_a, "A:A3": nav_a, "A:A4": nav_a, "B:B1": nav_b, "B:B2": nav_b, "B:B3": nav_b},
            "positions": [{"track": "A", "arm_id": "A1", "symbol": "sh.600000", "qty": 100, "market_value": 72000.0}, {"track": "B", "arm_id": "B1", "symbol": "sh.600001", "qty": 100, "market_value": 2120.0}],
            "recent_orders": orders,
            "track_gates": {"A": {"sessions": 2, "target_sessions": 10, "round_trips": 1, "target_round_trips": 2}, "B": {"sessions": 2, "target_sessions": 5, "round_trips": 0, "target_round_trips": 1}},
            "guardrails": {"A": {"state": "ACTIVE"}},
        },
        trial_ledger={"n_trials": 2, "cohort_receipts_passed": 1, "weekly_budget": {"mode_zh": "冷启动 2/6", "global_used": 2, "global_cap": 6}},
    )


def _assert_recent_box_and_styles(html_only: str, styles: str) -> None:
    assert 'class="exec-recent-box"' in html_only
    assert "近 20 笔 · 可下滑" in html_only
    assert html_only.count('class="exec-recent-row"') == 20
    for tok in (".exec-recent-feed {", "max-height:156px", "overflow-y:auto", "min-height:0", "overscroll-behavior:contain", "mask-image:linear-gradient(to bottom"):  # CHANGED
        assert tok in styles
    assert ".micro-track-seg .seg-mini-btn" in styles
    assert "font-weight:700" in styles


def _assert_dual_track_micro_panel(html_only: str) -> None:
    expected = (
        'data-micro-track-seg', 'class="seg-mini-btn active" data-micro-track="A"',  # CHANGED
        'data-micro-pane="A">', 'data-micro-pane="B" hidden',  # CHANGED
        "B 轨活跃探索榜", "A 轨 Top 3 领跑快照",
        "2/5 日 · ≥1 闭环", "2/10 日", "≥2 闭环", "滑点 -1.25 bps · 包络 ≤ 15 bps",
        'data-micro-focus="A:A1"', 'data-micro-focus="B:B1"',
        "B1 · 极微甲", "B2 · 极微乙", "B3 · 极微丙", "A1 · 动量甲", "A2 · 动量乙", "A3 · 动量丙",
    )
    for tok in expected:
        assert tok in html_only
    track_switcher = html_only.split("data-micro-track-seg", 1)[1].split("</div>", 1)[0]  # CHANGED
    assert re.findall(r'data-micro-track="([^"]+)"', track_switcher) == ["A", "B"]  # CHANGED
    micro_a_pane = html_only.split('data-micro-pane="A"', 1)[1].split('data-micro-pane="B"', 1)[0]  # CHANGED
    assert "A4 · 动量丁" not in micro_a_pane


def test_hero_right_panels_scrollable_recent_fills_and_dual_track_micro_panel():
    rendered = build_dashboard_html(_sample_dual_track_state())
    _assert_no_third_party_brands(rendered)
    styles = _dashboard_client_payload(rendered)["styles"].replace(": ", ":")
    html_only = rendered.split('<script id="tapelock-state-json"', 1)[0]
    _assert_recent_box_and_styles(html_only, styles)
    _assert_dual_track_micro_panel(html_only)


def test_client_live_wscn_and_cctv_sync_hooks():
    rendered = build_dashboard_html(_sample_dual_track_state())
    _assert_no_third_party_brands(rendered)
    for token in (
        "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=global-channel&client=pc&limit=30",
        "https://api-one-wscn.awtmt.com/apiv1/content/lives?channel=a-stock-channel&client=pc&limit=30",
        "https://api-one-wscn.awtmt.com/apiv1/content/information-flow?channel=global&accept=article&limit=10",
        "https://api.cntv.cn/NewVideo/getVideoListByColumn?id=TOPC1451528971114112",
        "function syncWallstreetCnLive()",
        "function syncCctvLive()",
        "function beijingPartsFromEpochSec(",
        "function stripHtmlSafe(",
        "function mergeMacroItems(",
        "function parseCctvBriefItems(",
        "document.addEventListener(\"visibilitychange\"",
        "setDates(nextDates)",
        "setToday(nextToday)",
        "hasUserPicked()",
    ):
        assert token in rendered


def _unpack_blotter_col(cols: list, offset: int) -> list:
    vals, indices = cols[offset]
    return [vals[i] for i in indices]


def test_orders_and_trades_ledger_renders_stock_names_not_codes():
    state = _sample_dual_track_state()
    state.research["symbol_names"] = {"sh.601225": "陕西煤业", "601225": "陕西煤业"}
    state.shadow_summary["recent_orders"] = [
        {
            "trade_date": "2026-12-08", "track": "A", "arm_id": "A1",
            "symbol": "sz.000858", "side": "BUY", "qty": 100, "filled_qty": 100,
            "exec_price": 145.5, "shortfall_bps": -1.2, "status": "FILLED",
        },
        {
            "trade_date": "2026-12-08", "track": "B", "arm_id": "B1",
            "symbol": "sh.601225", "side": "SELL", "qty": 100, "filled_qty": 100,
            "exec_price": 27.2, "shortfall_bps": 0.5, "status": "FILLED",
        },
    ]
    rendered = build_dashboard_html(state)
    html_only = rendered.split('<script id="tapelock-state-json"', 1)[0]
    assert "<th>股票名称</th>" in html_only
    assert "<th>代码</th>" not in html_only
    assert ">五粮液</button>" in html_only
    assert ">陕西煤业</button>" in html_only
    assert ">000858</button>" not in html_only
    assert ">601225</button>" not in html_only
    count, cols = _dashboard_client_payload(rendered)["tables"]["blotter"]
    assert count == 2
    assert _unpack_blotter_col(cols, -1) == ["五粮液", "陕西煤业"]
    assert _unpack_blotter_col(cols, -2) == ["000858", "601225"]


def test_next_trigger_window_dynamic_beijing_logic():
    cal = {"min": "2026-01-01", "max": "2026-12-31", "open": ["2026-12-07", "2026-12-08"]}
    assert compute_next_trigger_window_zh(datetime(2026, 12, 8, 9, 20, tzinfo=BJT), cal) == "当前交易日 14:40"
    assert compute_next_trigger_window_zh(datetime(2026, 12, 8, 14, 39, tzinfo=BJT), cal) == "当前交易日 14:40"
    assert compute_next_trigger_window_zh(datetime(2026, 12, 8, 14, 40, tzinfo=BJT), cal) == "下个交易日 14:40"
    assert compute_next_trigger_window_zh(datetime(2026, 12, 8, 15, 5, tzinfo=BJT), cal) == "下个交易日 14:40"
    assert compute_next_trigger_window_zh(datetime(2026, 12, 5, 10, 0, tzinfo=BJT), cal) == "下个交易日 14:40"
    assert compute_next_trigger_window_zh(datetime(2026, 10, 1, 10, 0, tzinfo=BJT), cal) == "下个交易日 14:40"

    state = _sample_dual_track_state()
    state.generated_at = "2026-12-08T09:20:00+08:00"
    state.trade_date = "2026-12-08"
    state.lake_stats = {"trading_calendar": cal}
    rendered = build_dashboard_html(state)
    assert 'id="next-trigger-window" data-next-trigger-window>当前交易日 14:40</strong>' in rendered
    assert "function computeNextTriggerWindow(" in rendered
    payload = _dashboard_client_payload(rendered)
    assert payload["trading_calendar"] == cal


def _seed_kline_lake(lake_dir: Path) -> None:  # CHANGED
    """Rewrite the fixture lake's fact_daily_bfq with real OHLCV columns and dated bars."""
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        con.execute("DROP TABLE IF EXISTS fact_daily_bfq")
        con.execute(
            "CREATE TABLE fact_daily_bfq (trade_date VARCHAR, code VARCHAR, exchange VARCHAR,"
            " open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, preclose DOUBLE,"
            " volume DOUBLE, amount DOUBLE, turn DOUBLE, pct_chg DOUBLE)"
        )
        rows = []
        for code, exch, base in (("sh.600030", "sh", 25.0), ("sz.000858", "sz", 120.0), ("sh.600009", "sh", 20.0)):
            for i in range(95):
                day = (date(2026, 8, 1) + timedelta(days=i)).isoformat()
                close = round(base + i * 0.537, 2)
                suspended = i == 10
                rows.append((
                    day, code, exch, round(close - 0.30, 2), round(close + 0.40, 2), round(close - 0.55, 2),
                    close, round(close - 0.25, 2),
                    float("nan") if suspended else float(100000 + i * 1000),
                    float("nan") if suspended else float(2500000 + i * 1000),
                    float("nan") if suspended else round(0.25 + i / 1000, 4),
                    float("nan") if suspended else 0.2,
                ))
            rows.append(  # bar after the dashboard cutoff must never be embedded
                ("2026-12-10", code, exch, close, close, close, close, close, 1.0, 1.0, 0.01, 0.0)
            )
        con.executemany(
            "INSERT INTO fact_daily_bfq VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
    finally:
        con.close()


def _assert_kline_window(bars: list[dict], expected_close: float) -> None:
    dates = [bar["date"] for bar in bars]
    last = bars[-1]
    assert len(bars) == 90  # at most 90 bars per code
    assert dates == sorted(dates)  # ascending for the chart
    assert last["date"] == "2026-11-03"
    assert isinstance(last["vol"], int)
    assert isinstance(last["amount"], int)
    assert last["close"] == expected_close  # prices rounded to the fen
    assert last["pct"] == 0.002  # percent lake column converted to a fraction


def test_lake_kline_ohlcv_bars_ascending_bounded_and_cutoff(tmp_path: Path):
    lake_dir = tmp_path / "lake"
    lake_dir.mkdir()
    _seed_kline_lake(lake_dir)
    cutoff = datetime(2026, 12, 4, 15, 0, tzinfo=BJT)
    expected_close = {"sh.600030": round(25.0 + 94 * 0.537, 2), "sz.000858": round(120.0 + 94 * 0.537, 2)}

    series = _load_kline_ohlcv(lake_dir, ["sh.600030", "sz.000858", "sh.601225"], cutoff)

    assert set(series) == {"sh.600030", "sz.000858"}  # both exchanges, missing code omitted
    assert "600030" not in series  # no bare-code alias duplication
    for code, bars in series.items():
        _assert_kline_window(bars, expected_close[code])
        assert "2026-12-10" not in [b["date"] for b in bars]  # post-cutoff bar excluded
        assert bars[-1]["date"] <= "2026-12-04"  # strict dashboard cutoff
    suspended = next(b for b in series["sh.600030"] if b["date"] == "2026-08-11")
    assert (suspended["vol"], suspended["amount"], suspended["turn"]) == (0, 0, None)
    json.dumps(series, allow_nan=False)  # non-finite lake values never reach the page


def test_dashboard_state_embeds_lake_kline_for_modal_targets(tmp_path: Path):
    shadow_db, ledger_db, lake_dir = _seed_dashboard_dbs(tmp_path)
    _seed_kline_lake(lake_dir)

    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, trade_date="2026-12-04")

    assert "sh.600030" in state.market_pulse["ohlcv"]  # held symbol is a clickable modal target
    assert "600030" not in state.market_pulse["ohlcv_missing"]
    assert "600519" in state.market_pulse["ohlcv_missing"]  # uncovered ticker target is reported, not hidden
    assert len(state.market_pulse["ohlcv"]["sh.600030"]) == 90
    payload = _dashboard_client_payload(build_dashboard_html(state))
    assert len(payload["market_pulse"]["ohlcv"]["sh.600030"]) == 90


def test_dashboard_kline_absent_or_legacy_lake_degrades(tmp_path: Path):
    shadow_db, ledger_db, lake_dir = _seed_dashboard_dbs(tmp_path)  # legacy two-column fact_daily_bfq

    legacy = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, trade_date="2026-12-04")
    absent = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=None, trade_date="2026-12-04")

    assert "ohlcv" not in legacy.market_pulse
    assert "ohlcv" not in absent.market_pulse
    assert "暂无历史行情" in build_dashboard_html(legacy)
    assert "暂无历史行情" in build_dashboard_html(absent)


def test_modal_candle_targets_skip_closed_only_symbols():
    state = DashboardState(
        generated_at="2026-12-04T15:00:00+08:00",
        trade_date="2026-12-04",
        market_phase="已收盘",
        shadow_summary={
            "positions": [{"symbol": "sh.600010", "code_6": "600010"}],
            "closed_trades": [{"symbol": "sh.600009"}, {"symbol": "sh.600004"}],
            "recent_orders": [{"symbol": "sh.600004", "code_6": "600004"}],
        },
    )

    codes = _modal_stock_codes(state)

    assert "600010" in codes  # holding is a modal target
    assert "600004" in codes  # closed trade, still reachable through its blotter row
    assert "600009" not in codes  # closed-only: the closed table renders plain text, no modal button


def test_dashboard_skips_closed_only_series_in_payload(tmp_path: Path):
    shadow_db, ledger_db, lake_dir = _seed_dashboard_dbs(tmp_path)
    _seed_kline_lake(lake_dir)
    with sqlite3.connect(shadow_db) as con:
        order_id = con.execute("SELECT order_id FROM shadow_orders ORDER BY order_id DESC LIMIT 1").fetchone()[0]
        con.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty,"
            " entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl)"
            " VALUES ('2026-12-04', 'A', 'incumbent', 'sh.600009', ?, 100, 10, 11, 100, 1, 0, 99)",
            (order_id,),
        )

    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, lake_dir=lake_dir, trade_date="2026-12-04")

    assert [trade["symbol"] for trade in state.shadow_summary["closed_trades"]] == ["sh.600009"]
    assert "sh.600009" not in state.market_pulse["ohlcv"]  # closed-only code, no modal entry
    assert "600009" not in state.market_pulse["ohlcv_missing"]
    assert _load_kline_ohlcv(lake_dir, ["sh.600009"], datetime(2026, 12, 4, 15, 0, tzinfo=BJT))  # lake does have it


def test_stock_modal_quote_strip_shares_header_date_guard():
    rendered = build_dashboard_html(_v5_sample_state())

    assert "const quotesMatchDate=Boolean(last)&&barDate === priceDate;" in rendered
    assert "quotesMatchDate&&last[field]!=null" in rendered
    assert 'setT("sm-amt",quotesMatchDate?formatCnTurnover(last.amount):"—");' in rendered
    assert 'last.date+"  开 "' in rendered  # the dated chart line keeps its own bar date




