"""Regression tests for the final surgical polish pass."""

from __future__ import annotations

import base64
from contextlib import closing
import gzip
import json
from pathlib import Path
import re
import sqlite3
import subprocess
from typing import Any, Dict

import duckdb
import pandas as pd
import pytest

from tapelock import dashboard as dash_mod
from tapelock import intel as intel_mod
from tapelock.dashboard import DashboardState, _derive_skyline_days, _extract_shadow_overview, build_dashboard_html
from tapelock.intel import IntelStore, compute_portfolio_risk_xray, fetch_margin_balance, load_intel_snapshot
from tapelock.mcp_refiner import log_redteam_challenge, resolve_redteam_challenges
from tapelock.mcp_trader import scan_intraday_movers
from tapelock.shadow import ShadowLedger

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Dashboard Hero & 60-Day Skyline Default Arm Fallback
# ---------------------------------------------------------------------------

def test_shadow_overview_falls_back_when_incumbent_is_unstarted_shell() -> None:
    sh = {
        "tracks": {
            "A": {
                "incumbent": {"total_equity": 100000.0, "cum_return": 0.0},
                "A1": {"total_equity": 99200.0, "cum_return": -0.008},
                "A2": {"total_equity": 102500.0, "cum_return": 0.025},
                "passive_null": {"total_equity": 100500.0, "cum_return": 0.005},
            }
        },
        "nav_series": {
            "A:incumbent": [
                {"trade_date": "2026-12-04", "total_equity": 100000.0, "daily_return": 0.0,
                 "cum_return": 0.0, "settle_quality": "BOOK_MARK"},
            ],
            "A:A1": [
                {"trade_date": "2026-12-02", "total_equity": 100000.0, "daily_return": 0.0,
                 "cum_return": 0.0, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-03", "total_equity": 99500.0, "daily_return": -0.005,
                 "cum_return": -0.005, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-04", "total_equity": 99200.0, "daily_return": -0.003,
                 "cum_return": -0.008, "settle_quality": "COMPLETE"},
            ],
            "A:A2": [
                {"trade_date": "2026-12-02", "total_equity": 100000.0, "daily_return": 0.0,
                 "cum_return": 0.0, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-03", "total_equity": 101000.0, "daily_return": 0.01,
                 "cum_return": 0.01, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-04", "total_equity": 102500.0, "daily_return": 0.01485,
                 "cum_return": 0.025, "settle_quality": "COMPLETE"},
            ],
        },
    }
    ov = _extract_shadow_overview(sh)
    assert ov["inc_key"] == "A:A2"
    assert ov["inc"]["cum_return"] == pytest.approx(0.025)
    days, _ = _derive_skyline_days(sh)
    assert len(days) == 3

    # Even when the only real Track A bot has negative return, do not fall back to 0.0% shell incumbent
    sh_neg = {
        "tracks": {
            "A": {
                "incumbent": {"total_equity": 100000.0, "cum_return": 0.0},
                "A1": {"total_equity": 99200.0, "cum_return": -0.008},
            }
        },
        "nav_series": {
            "A:incumbent": sh["nav_series"]["A:incumbent"],
            "A:A1": sh["nav_series"]["A:A1"],
        },
    }
    assert _extract_shadow_overview(sh_neg)["inc_key"] == "A:A1"


def test_shadow_overview_keeps_incumbent_when_it_has_real_history() -> None:
    sh = {
        "tracks": {
            "A": {
                "incumbent": {"total_equity": 101000.0, "cum_return": 0.01},
                "A2": {"total_equity": 105000.0, "cum_return": 0.05},
            }
        },
        "nav_series": {
            "A:incumbent": [
                {"trade_date": "2026-12-03", "total_equity": 100000.0, "daily_return": 0.0,
                 "cum_return": 0.0, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-04", "total_equity": 101000.0, "daily_return": 0.01,
                 "cum_return": 0.01, "settle_quality": "COMPLETE"},
            ],
            "A:A2": [
                {"trade_date": "2026-12-03", "total_equity": 100000.0, "daily_return": 0.0,
                 "cum_return": 0.0, "settle_quality": "COMPLETE"},
                {"trade_date": "2026-12-04", "total_equity": 105000.0, "daily_return": 0.05,
                 "cum_return": 0.05, "settle_quality": "COMPLETE"},
            ],
        },
    }
    ov = _extract_shadow_overview(sh)
    assert ov["inc_key"] == "A:incumbent"
    assert ov["inc"]["cum_return"] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 2. Playbook Preview Completeness
# ---------------------------------------------------------------------------

def test_static_max_playbook_chars_preserves_full_6000_char_playbook() -> None:
    assert dash_mod.STATIC_MAX_PLAYBOOK_CHARS == 12000
    body_6k = "策略规则段落。核心纪律与止损条件完整保留。\n" * 280  # ~6,160 chars
    body_15k = "长文测试。" * 3000  # 15,000 chars
    state = DashboardState(
        trade_date="2026-12-04",
        generated_at="2026-12-04 15:30:00",
        market_phase="已收盘",
        research={
            "bot_playbooks": [
                {"track": "A", "arm_id": "A2", "model_name": "M2", "version": 2, "content_md": body_6k},
                {"track": "A", "arm_id": "A1", "model_name": "M1", "version": 1, "content_md": body_15k},
            ]
        },
    )
    html_out = build_dashboard_html(state)
    payload = json.loads(gzip.decompress(base64.b64decode(
        re.search(r'<script id="tapelock-state-json"[^>]*>([^<]+)</script>', html_out)[1]
    )))
    by_arm = {pb["arm_id"]: pb["content_md"] for pb in payload["research"]["playbooks"]}
    assert by_arm["A2"] == body_6k
    assert len(by_arm["A1"]) <= 12000 + 40
    assert "已截断" in by_arm["A1"]
    assert len(html_out.encode("utf-8")) < 512 * 1024


# ---------------------------------------------------------------------------
# 3. PIT & Isolation Edge Cases
# ---------------------------------------------------------------------------

def _write_lake_daily(lake_dir: Path, df: pd.DataFrame) -> None:
    lake_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        con.register("df_in", df)
        con.execute("CREATE OR REPLACE TABLE fact_daily_bfq AS SELECT * FROM df_in")
    finally:
        con.close()


def test_risk_lake_corr_beta_respects_end_date_pit(tmp_path: Path) -> None:
    dates = pd.bdate_range("2026-10-15", "2026-12-10").strftime("%Y-%m-%d").tolist()
    rows = []
    for i, d in enumerate(dates):
        # Perfectly correlated up to 2026-12-04, then violently diverging afterwards
        base = 10.0 + 0.1 * i
        if d <= "2026-12-04":
            c1, c2 = base, 20.0 + 0.2 * i
        else:
            c1 = base * (1.25 if i % 2 == 0 else 0.75)
            c2 = (20.0 + 0.2 * i) * (0.75 if i % 2 == 0 else 1.25)
        for code, close in (("sh.600001", c1), ("sh.600002", c2)):
            rows.append({
                "code": code, "trade_date": d, "open": close, "high": close, "low": close,
                "close": close, "preclose": close, "volume": 1e6, "amount": 1e8,
                "turn": 1.0, "tradestatus": 1, "is_st_clean": 0,
            })
    df_all = pd.DataFrame(rows)
    lake_full = tmp_path / "lake_full"
    lake_cut = tmp_path / "lake_cut"
    _write_lake_daily(lake_full, df_all)
    _write_lake_daily(lake_cut, df_all[df_all["trade_date"] <= "2026-12-04"])

    res_full = compute_portfolio_risk_xray({"sh.600001": 0.5, "sh.600002": 0.5}, lake_full, trade_date="2026-12-04")
    res_cut = compute_portfolio_risk_xray({"sh.600001": 0.5, "sh.600002": 0.5}, lake_cut, trade_date="2026-12-04")
    assert res_full["available"] is True
    assert res_full["avg_pairwise_corr_20d"] == pytest.approx(res_cut["avg_pairwise_corr_20d"], abs=1e-9)
    assert res_full["portfolio_beta_vs_mainboard"] == pytest.approx(res_cut["portfolio_beta_vs_mainboard"], abs=1e-9)


def test_resolve_redteam_challenges_anchors_pnl_to_trade_date(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ledger = ShadowLedger(shadow_db)
    ledger.init_arena(started_date="2026-12-01")

    logged = log_redteam_challenge(
        shadow_db, track="A", arm_id="A2", rule_id="R-MOM-1", direction="TOP",
        challenge_text="Rule may mean-revert", challenge_week="2026-W49", trade_date="2026-12-01",
    )
    assert logged["ok"] is True

    with closing(ledger._connect(immediate=True)) as conn, conn:
        conn.execute("UPDATE redteam_challenges SET created_at = '2026-12-01T10:00:00+08:00' WHERE challenge_id = ?", (logged["challenge_id"],))
        cur1 = conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, rule_id, status, submitted_at) "
            "VALUES ('2026-12-03', 'A', 'A2', 'sh.600030', 'SELL', 'MARKET', 100, 'R-MOM-1', 'FILLED', '2026-12-03T10:00:00+08:00')"
        )
        conn.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl, sell_order_id) "
            "VALUES ('2026-12-03', 'A', 'A2', 'sh.600030', 100, 10.0, 9.0, -100.0, 0.0, 0.0, -100.0, ?)",
            (cur1.lastrowid,),
        )
        # Future trade after trade_date cutoff (2026-12-07) should NOT leak into resolution
        cur2 = conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, rule_id, status, submitted_at) "
            "VALUES ('2026-12-10', 'A', 'A2', 'sh.600030', 'SELL', 'MARKET', 100, 'R-MOM-1', 'FILLED', '2026-12-10T10:00:00+08:00')"
        )
        conn.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl, sell_order_id) "
            "VALUES ('2026-12-10', 'A', 'A2', 'sh.600030', 100, 10.0, 15.0, 500.0, 0.0, 0.0, 500.0, ?)",
            (cur2.lastrowid,),
        )

    out = resolve_redteam_challenges(shadow_db, trade_date="2026-12-07")
    assert out["resolved_count"] == 1
    assert out["resolved"][0]["realized_pnl"] == pytest.approx(-100.0)
    assert out["resolved"][0]["resolution"] == "UPHELD"


def test_exit_acc_conn_widens_ohlc_lookback_to_earliest_entry_dt(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    rows = [
        {"code": "sh.600030", "trade_date": "2026-10-01", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "preclose": 10.0, "volume": 1e6, "amount": 1e7, "turn": 1.0, "tradestatus": 1, "is_st_clean": 0},
        # Early peak >45 days before exit (would be missed by first_exit - 20d)
        {"code": "sh.600030", "trade_date": "2026-10-15", "open": 13.0, "high": 15.0, "low": 12.5, "close": 14.0, "preclose": 10.0, "volume": 1e6, "amount": 1e7, "turn": 1.0, "tradestatus": 1, "is_st_clean": 0},
        {"code": "sh.600030", "trade_date": "2026-12-04", "open": 11.0, "high": 11.2, "low": 10.8, "close": 11.0, "preclose": 11.0, "volume": 1e6, "amount": 1e7, "turn": 1.0, "tradestatus": 1, "is_st_clean": 0},
    ]
    _write_lake_daily(lake_dir, pd.DataFrame(rows))

    shadow_db = tmp_path / "shadow.db"
    ledger = ShadowLedger(shadow_db, lake_dir=lake_dir)
    ledger.init_arena(started_date="2026-10-01")
    with closing(ledger._connect(immediate=True)) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, filled_qty, status, submitted_at) "
            "VALUES ('2026-10-01', 'A', 'A2', 'sh.600030', 'BUY', 'MARKET', 100, 100, 'FILLED', '2026-10-01T10:00:00+08:00')"
        )
        cur_sell = conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, filled_qty, status, submitted_at) "
            "VALUES ('2026-12-04', 'A', 'A2', 'sh.600030', 'SELL', 'MARKET', 100, 100, 'FILLED', '2026-12-04T14:40:00+08:00')"
        )
        conn.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, qty, entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl, sell_order_id) "
            "VALUES ('2026-12-04', 'A', 'A2', 'sh.600030', 100, 10.0, 11.0, 100.0, 0.0, 0.0, 100.0, ?)",
            (cur_sell.lastrowid,),
        )
        eff = ledger._exit_efficiency_conn(conn, "A", "A2")

    assert eff["sample_size"] == 1
    # Peak high was 15.0 on entry 10.0 -> MFE = +50%, captured +10% / +50% = 0.2
    assert eff["avg_mfe_pct"] == pytest.approx(0.5, abs=1e-4)
    assert eff["avg_mfe_capture_ratio"] == pytest.approx(0.2, abs=1e-4)


def test_read_auction_snapshot_ro_fallback_enforces_pit_cutoff(tmp_path: Path) -> None:
    db_path = tmp_path / "intel.db"
    IntelStore(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO intel_auction_snapshots (trade_date, captured_at, quotes_json, stats_json, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("2026-12-02", "2026-12-02T09:26:00+08:00", "[]", '{"quote_count": 2}', "2026-12-02T09:26:00+08:00"),
        )
        conn.execute(
            "INSERT INTO intel_auction_snapshots (trade_date, captured_at, quotes_json, stats_json, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("2026-12-05", "2026-12-05T09:26:00+08:00", "[]", '{"quote_count": 5}', "2026-12-05T09:26:00+08:00"),
        )
    snap_mid = load_intel_snapshot(db_path, trade_date="2026-12-04")["auction_snapshot"]
    assert snap_mid["trade_date"] == "2026-12-02"
    snap_early = load_intel_snapshot(db_path, trade_date="2026-12-01")["auction_snapshot"]
    assert snap_early == {}


def test_default_margin_rows_isolates_sse_and_szse_outages(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_akshare_sse_down(fn_name: str, kwargs: Dict[str, Any], timeout: float) -> pd.DataFrame:
        if fn_name == "stock_margin_sse":
            raise RuntimeError("SSE timeout")
        return pd.DataFrame([{"融资余额": 8.5e11, "融券余额": 1.2e10, "融资融券余额": 8.62e11}])

    monkeypatch.setattr(intel_mod, "_bounded_akshare", fake_akshare_sse_down)
    rows = fetch_margin_balance("2026-12-04")
    assert len(rows) == 1
    assert rows[0]["exchange"] == "szse"
    assert rows[0]["margin_balance"] == pytest.approx(8.5e11)

    def fake_akshare_szse_down(fn_name: str, kwargs: Dict[str, Any], timeout: float) -> pd.DataFrame:
        if fn_name == "stock_margin_szse":
            raise RuntimeError("SZSE timeout")
        return pd.DataFrame([{"融资余额": 9.1e11, "融券余额": 1.5e10, "融资融券余额": 9.25e11}])

    monkeypatch.setattr(intel_mod, "_bounded_akshare", fake_akshare_szse_down)
    rows2 = fetch_margin_balance("2026-12-04")
    assert len(rows2) == 1
    assert rows2[0]["exchange"] == "sse"
    assert rows2[0]["margin_balance"] == pytest.approx(9.1e11)


def test_scan_intraday_movers_filters_non_main_board_symbols(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    rows = []
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    for code in ("sh.600030", "sz.300750", "sh.688981", "sh.510300", "bj.430047"):
        for i, d in enumerate(dates):
            close = 10.0 if i < 3 else 10.6  # +6% on 2026-12-04
            vol = 1e6 if i < 3 else 3e6      # 3x volume surge
            rows.append({
                "code": code, "trade_date": d, "open": 10.0, "high": close, "low": 10.0,
                "close": close, "preclose": 10.0, "volume": vol, "amount": vol * close,
                "turn": 2.0, "tradestatus": 1, "is_st_clean": 0,
            })
    _write_lake_daily(lake_dir, pd.DataFrame(rows))
    res = scan_intraday_movers(lake_dir, min_pct=2.0, max_pct=9.8, min_vol_ratio=1.5, trade_date="2026-12-04")
    assert res["ok"] is True
    assert [m["symbol"] for m in res["movers"]] == ["sh.600030"]


# ---------------------------------------------------------------------------
# 4. Scheduled Task 22:15 Stagger & PS 5.1 Compatibility
# ---------------------------------------------------------------------------

def test_eod_promotion_fallback_staggered_to_2225_after_daily_lake_2215() -> None:
    script = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").resolve()
    text = script.read_text(encoding="utf-8")
    lake_blk = re.search(r"Name\s*=\s*'TapeLock_Daily_Lake_Ingest'.*?Triggers\s*=\s*([^\r\n]+)", text, re.S)
    eod_blk = re.search(r"Name\s*=\s*'TapeLock_EOD_Promotion'.*?Triggers\s*=\s*([^\r\n]+)", text, re.S)
    assert lake_blk and eod_blk
    assert "'22:15'" in lake_blk.group(1)
    assert "'22:25'" in eod_blk.group(1)
    assert "'22:15'" not in eod_blk.group(1)
    assert "??" not in text and "?." not in text

    exe = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    cmd = (
        "$errs = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errs); "
        "if ($errs -and $errs.Count -gt 0) { $errs | ForEach-Object { Write-Output $_.Message }; exit 3 } "
        "Write-Output 'PARSE_OK'"
    )
    proc = subprocess.run(
        [str(exe), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", cmd],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert proc.returncode == 0 and "PARSE_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Shadow Arena Chart Click-to-Solo Unification
# ---------------------------------------------------------------------------

def _shadow_solo_state() -> DashboardState:
    return DashboardState(
        trade_date="2026-12-04",
        generated_at="2026-12-04 15:30:00",
        market_phase="已收盘",
        shadow_summary={
            "tracks": {
                "A": {
                    "incumbent": {"total_equity": 101000.0, "cum_return": 0.01},
                    "A1": {"total_equity": 102500.0, "cum_return": 0.025},
                }
            },
            "nav_series": {
                "A:incumbent": [
                    {"trade_date": "2026-12-03", "total_equity": 100000.0, "net_pnl": 0.0, "cum_return": 0.0},
                    {"trade_date": "2026-12-04", "total_equity": 101000.0, "net_pnl": 1000.0, "cum_return": 0.01},
                ],
                "A:A1": [
                    {"trade_date": "2026-12-03", "total_equity": 100000.0, "net_pnl": 0.0, "cum_return": 0.0},
                    {"trade_date": "2026-12-04", "total_equity": 102500.0, "net_pnl": 2500.0, "cum_return": 0.025},
                ],
            },
        },
    )


def test_shadow_chart_ssr_and_css_support_all_focus_mode() -> None:
    html = build_dashboard_html(_shadow_solo_state())
    assert 'class="shadow-chart-pane" data-metric="return" data-shadow-focus="ALL"' in html
    assert 'class="shadow-chart-pane" data-metric="net_pnl" data-shadow-focus="ALL"' in html
    assert 'class="shadow-chart-pane" data-metric="total_equity" data-shadow-focus="ALL"' in html
    assert 'data-series="ALL"' in html
    assert '<i class="legend-swatch series-all"></i><span>全部</span>' in html
    assert not re.search(r"\.legend-pill:not\(\.active\)\s*\{\s*opacity:\s*0\.36", html)


def test_shadow_chart_unifies_hero_click_to_solo_js() -> None:
    html = build_dashboard_html(_shadow_solo_state())
    assert "function setShadowFocus(seriesKey)" in html
    assert re.search(r'setShadowFocus\(\s*cur\s*===\s*key\s*\?\s*"ALL"\s*:\s*key\s*\)', html)
    assert re.search(r'if\s*\(\s*key\s*===\s*"ALL"\s*\)\s*\{\s*setShadowFocus\("ALL"\)', html)
    assert "hiddenKeys.add" not in html
    assert "hiddenKeys" not in html

