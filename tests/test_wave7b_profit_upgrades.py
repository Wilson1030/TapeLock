"""Wave 7B regression tests for the 13 profit-maximizing upgrades.

Covers (one section per upgrade):
 1. 4-dim market regime compass + per-regime rule_id attribution
 2. Free LHB (Dragon-Tiger) + margin balance intel collectors/tables
 3. Weekend Devil's Advocate red-team 3-step adjudication loop
 4. 30-second executive daily card on dashboard top
 5. 09:26 opening auction snapshot (scheduler step + intel + scripts)
 6. Sector strength + 1->2->3 limit-up ladder + PIT sector features
 7. TRAILING_STOP order type (engine + shadow ledger + mcp validation)
 8. find_main_board_stocks event-to-ticker resolver
 9. CNINFO earnings/buyback magnitude extraction + report-season minefield
10. Read-only half-Kelly conviction sizing reference
11. scan_intraday_movers full Main Board scanner
12. Exit capture efficiency (MFE/MAE) + post-exit T+5 drift
13. Read-only portfolio_risk_xray hidden factor concentration
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import sqlite3
import subprocess
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from tapelock import dashboard, events, intel, mcp_refiner, mcp_trader, sandbox
from tapelock.engine import QuoteBar, try_match
from tapelock.intel import (
    IntelStore,
    compute_market_regime_compass,
    compute_report_season_minefield,
    compute_sector_strength,
)
from tapelock.mcp_refiner import log_redteam_challenge, resolve_redteam_challenges
from tapelock.mcp_trader import (
    find_main_board_stocks,
    get_bot_performance,
    get_intel_briefing,
    get_portfolio,
    scan_intraday_movers,
    submit_order,
)
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState
from tapelock.sandbox import (
    AnonymizedPanelRunner,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
)
from tapelock.scheduler import ALL_STEPS, BJT, DailyScheduler, SchedulerConfig
from tapelock.shadow import LiveQuote, ShadowLedger

REPO_ROOT = Path(__file__).resolve().parents[1]
DT = "2026-12-04"


# ---------------------------------------------------------------------------
# Shared fixtures/helpers
# ---------------------------------------------------------------------------

def _live_quote(sym: str, dt: str, price: float, prev_close: float, *, ts: str = "",
                high: float | None = None, low: float | None = None, volume: float = 5_000_000.0) -> LiveQuote:
    p, ref = Decimal(f"{price:.2f}"), Decimal(f"{prev_close:.2f}")
    hi = high if high is not None else max(price, prev_close)
    lo = low if low is not None else min(price, prev_close)
    return LiveQuote(
        symbol=sym, code_6=sym.split(".")[1], name="test", price=p, prev_close=ref, open=ref,
        high=Decimal(f"{hi:.2f}"), low=Decimal(f"{lo:.2f}"),
        volume=Decimal(str(volume)), amount=Decimal(str(volume * price)),
        is_suspended=False, is_st=False,
        beijing_ts=ts or f"{dt}T14:40:00+08:00", trade_date=dt,
    )


def _write_lake(lake_dir: Path, daily_rows: List[Dict[str, Any]],
                instruments: List[Dict[str, Any]] | None = None) -> None:
    lake_dir.mkdir(parents=True, exist_ok=True)
    part_dir = lake_dir / "fact_daily_bfq" / "year=2024"
    part_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(daily_rows).to_parquet(part_dir / "part-0.parquet", index=False)
    if instruments is not None:
        pd.DataFrame(instruments).to_parquet(lake_dir / "dim_instrument.parquet", index=False)


def _series_or(closes: Dict[str, List[float]] | None, code: str, n: int, default_step: float) -> List[float]:
    if closes and closes.get(code):
        return [float(x) for x in closes[code]]
    return [float(10.0 + default_step * t) for t in range(n)]


def _vec_or(mapping: Dict[str, List[float]] | None, code: str, n: int, default: float) -> List[float]:
    if mapping and mapping.get(code):
        return [float(x) for x in mapping[code]]
    return [float(default)] * n


def _daily_rows(
    codes: List[str], dates: List[str], *, closes: Dict[str, List[float]] | None = None,
    industries: Dict[str, str] | None = None, volumes: Dict[str, List[float]] | None = None,
    amounts: Dict[str, List[float]] | None = None, turns: Dict[str, List[float]] | None = None,
    include_industry: bool = True,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = len(dates)
    for code in codes:
        series = _series_or(closes, code, n, 0.1)
        vols = _vec_or(volumes, code, n, 1_000_000.0)
        amts = amounts[code] if (amounts and amounts.get(code)) else [vols[t] * series[t] for t in range(n)]
        trns = _vec_or(turns, code, n, 1.5)
        industry = (industries or {}).get(code, "未分类")
        for t, dt in enumerate(dates):
            close = series[t]
            pre = series[t - 1] if t > 0 else close
            row = {
                "code": code, "trade_date": dt, "open": pre, "high": max(pre, close) * 1.005,
                "low": min(pre, close) * 0.995, "close": close, "preclose": pre,
                "volume": vols[t], "amount": float(amts[t]), "turn": trns[t],
                "tradestatus": 1, "is_st_clean": 0,
            }
            if include_industry:
                row["industry"] = industry
            rows.append(row)
    return rows


def _seed_shadow_arm(db: Path, track: str = "A", arm_id: str = "A1") -> ShadowLedger:
    ledger = ShadowLedger(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO shadow_arms (track, arm_id, arm_role, initial_cash, initial_equity, "
            "cash_balance, total_fees, total_dividend_tax, started_date, updated_at) "
            "VALUES (?, ?, 'migrated_bot', '100000.00', '100000.00', '100000.00', '0.00', '0.00', '2026-12-01', 'x')",
            (track, arm_id),
        )
    return ledger


def _insert_order(conn: sqlite3.Connection, *, dt: str, track: str, arm_id: str, side: str,
                  rule_id: str, symbol: str = "sh.600030", qty: int = 100) -> int:
    cur = conn.execute(
        "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, status, "
        "rule_id, logic_type, submitted_at) VALUES (?, ?, ?, ?, ?, 'MARKET', ?, 'FILLED', ?, 'trend', 'x')",
        (dt, track, arm_id, symbol, side, int(qty), rule_id),
    )
    return int(cur.lastrowid)


def _insert_trade(conn: sqlite3.Connection, *, dt: str, track: str, arm_id: str, sell_order_id: int,
                  net_pnl: float, symbol: str = "sh.600030", qty: int = 100,
                  entry_avg_cost: float = 10.0, exit_price: float = 11.0) -> None:
    conn.execute(
        "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, "
        "entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?)",
        (dt, track, arm_id, symbol, sell_order_id, qty, entry_avg_cost, exit_price, net_pnl, net_pnl),
    )


def _seed_closed_rule(conn: sqlite3.Connection, rule_id: str, pnls: List[float], *, dt: str = "2026-12-02") -> None:
    for pnl in pnls:
        sell = _insert_order(conn, dt=dt, track="A", arm_id="A1", side="SELL", rule_id=rule_id)
        _insert_trade(conn, dt=dt, track="A", arm_id="A1", sell_order_id=sell, net_pnl=pnl)


# ---------------------------------------------------------------------------
# 1. 4-dim market regime compass + per-regime rule attribution
# ---------------------------------------------------------------------------

_COMPASS_DATES = [f"2026-11-{d:02d}" for d in range(2, 28)]
_COMPASS_CODES = ["sh.600001", "sh.600002", "sh.600003", "sh.600004",
                  "sz.000001", "sz.000002", "sz.000003", "sz.000004"]


def _compass_series(i: int, n: int) -> List[float]:
    series, px = [], 10.0
    for t in range(n):
        if i < 4 and t >= n - 5:
            px *= 1.03  # large caps bid up into the close
        elif i >= 4 and t >= n - 5:
            px *= 0.99
        else:
            px *= 1.001
        series.append(px)
    if i == 0:  # two consecutive limit-ups ending today
        series[-2] = series[-3] * 1.10
        series[-1] = series[-2] * 1.10
    return series


def _compass_frame() -> pd.DataFrame:
    n = len(_COMPASS_DATES)
    closes = {c: _compass_series(i, n) for i, c in enumerate(_COMPASS_CODES)}
    amounts = {c: [8e8 if i < 4 else 2e8 for _ in _COMPASS_DATES] for i, c in enumerate(_COMPASS_CODES)}
    amounts["sh.600001"] = [8e8] * (n - 1) + [2.5e9]
    return pd.DataFrame(_daily_rows(_COMPASS_CODES, _COMPASS_DATES, closes=closes, amounts=amounts,
                                    include_industry=False))


def test_regime_compass_four_dimensions() -> None:
    compass = compute_market_regime_compass(_compass_frame(), _COMPASS_DATES[-1])
    dims = compass["dimensions"]
    assert set(dims) >= {"size_spread_5d", "turnover_spread_5d", "limit_up_next_day_premium",
                         "limit_up_continuation_rate", "market_turnover_pct_60d"}
    assert dims["size_spread_5d"] > 0.0
    assert dims["limit_up_count"] == 1
    assert 0.0 < dims["market_turnover_pct_60d"] <= 1.0
    assert compass["regime"] == "RISK_ON" and compass["favorable"] is True and compass["score"] > 0.2


def test_regime_compass_empty_frame() -> None:
    empty = compute_market_regime_compass(pd.DataFrame(), "2026-12-04")
    assert empty["regime"] == "UNKNOWN" and empty["notes"] == ["EMPTY_DAILY_FRAME"]


def test_regime_persisted_and_scoreboard_regime_breakdown(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    store = IntelStore(db)
    store.record_market_regime("2026-12-01", {"regime": "RISK_ON", "score": 0.5, "dimensions": {}})
    store.record_market_regime("2026-12-02", {"regime": "RISK_OFF", "score": -0.4, "dimensions": {}})
    _seed_shadow_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        _seed_closed_rule(conn, "trend", [10.0], dt="2026-12-01")
        _seed_closed_rule(conn, "trend", [-5.0], dt="2026-12-02")
    rules = ShadowLedger(db).get_bot_rsi_scoreboard("A", "A1")["rules"]
    rb = rules[0]["regime_breakdown"]
    assert rb["favorable"]["closed_trades"] == 1 and rb["favorable"]["total_net_pnl"] == 10.0
    assert rb["adverse"]["closed_trades"] == 1 and rb["adverse"]["total_net_pnl"] == -5.0
    assert rb["favorable_minus_adverse_per_trade"] == pytest.approx(15.0)
    assert get_intel_briefing(db, trade_date="2026-12-02")["market_regime"]["regime"] == "RISK_OFF"


# ---------------------------------------------------------------------------
# 2. Free LHB + margin balance intel
# ---------------------------------------------------------------------------

_LHB_FETCH = lambda _day: [
    {"代码": "600030", "名称": "中信证券", "上榜原因": "涨幅偏离值达7%", "净买额": 1.2e8, "买入额": 2.0e8, "卖出额": 0.8e8},
    {"代码": "300750", "名称": "宁德时代", "上榜原因": "创业板", "净买额": 1.0e8},
]
_MARGIN_FETCH = lambda _day: [
    {"exchange": "sse", "融资余额": 9.5e11, "融资买入额": 5.0e10, "融券余额": 1.0e9, "融资融券余额": 9.51e11},
    {"exchange": "szse", "融资余额": 8.0e11, "融资买入额": 4.0e10, "融券余额": 5.0e8, "融资融券余额": 8.005e11},
]


def test_lhb_and_margin_collectors_persist_and_expose(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    store = IntelStore(db)
    lhb_res = store.collect_lhb(DT, fetcher=_LHB_FETCH)
    assert lhb_res == {"ok": True, "trade_date": DT, "rows": 1, "status": "ok"}
    margin_res = store.collect_margin(DT, fetcher=_MARGIN_FETCH)
    assert margin_res["rows"] == 2 and margin_res["status"] == "ok"
    briefing = get_intel_briefing(db, trade_date=DT)
    assert briefing["lhb_daily"][0]["code"] == "sh.600030"
    assert briefing["lhb_daily"][0]["net_buy_amt"] == pytest.approx(1.2e8)
    assert {r["exchange"] for r in briefing["margin_balance"]} == {"sse", "szse"}


def test_lhb_failure_is_graceful_and_collect_all_counts_extras(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    store = IntelStore(db)
    store.collect_lhb(DT, fetcher=_LHB_FETCH)

    def _boom(_day: str) -> Any:
        raise RuntimeError("endpoint unreachable")

    failed = store.collect_lhb("2026-12-05", fetcher=_boom)
    assert failed["ok"] is True and failed["rows"] == 0 and failed["status"] == "empty"
    assert get_intel_briefing(db, trade_date="2026-12-05")["lhb_daily"][0]["trade_date"] == DT
    res = store.collect_all(
        "2026-12-08", cctv_fetcher=lambda _dt, _to: [], macro_fetcher=lambda _dt, _to: {},
        indices_fetcher=lambda _dt, _to: "", breadth_fetcher=lambda: [],
        lhb_fetcher=lambda _day: [{"代码": "600519", "名称": "贵州茅台", "上榜原因": "r", "净买额": 1.0}],
        margin_fetcher=lambda _day: [{"exchange": "sse", "融资余额": 1.0}], extras=True,
    )
    assert (res.lhb_count, res.margin_count) == (1, 1)


# ---------------------------------------------------------------------------
# 3. Weekend Devil's Advocate 3-step adjudication loop
# ---------------------------------------------------------------------------

def test_redteam_log_validation_and_choices(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_shadow_arm(db)
    ch = log_redteam_challenge(
        db, rule_id="breakout", challenge_text="Top rule may be overfit", track="A", arm_id="A1",
        direction="TOP", falsification_condition="rule pnl resumes > 0", bot_choice="HOLD_HYPOTHESIS",
        bot_rationale="Edge is structural", challenge_week="2026-W48",
    )
    assert ch["ok"] is True and ch["status"] == "OPEN" and ch["bot_choice"] == "HOLD_HYPOTHESIS"
    bottom = log_redteam_challenge(db, rule_id="meanrev", challenge_text="Bottom mispriced",
                                   direction="BOTTOM", bot_choice="PATCH_PLAYBOOK", challenge_week="2026-W48")
    assert bottom["ok"] is True and bottom["direction"] == "BOTTOM"
    assert log_redteam_challenge(db, rule_id="x", challenge_text="", direction="TOP")["ok"] is False
    assert log_redteam_challenge(db, rule_id="x", challenge_text="t", direction="SIDEWAYS")["ok"] is False


def _seed_redteam_trades(db: Path) -> None:
    res_dt = (datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).date()
              + timedelta(days=1)).isoformat()
    with closing(sqlite3.connect(str(db))) as conn, conn:
        _seed_closed_rule(conn, "breakout", [-3.0], dt=res_dt)
        _seed_closed_rule(conn, "meanrev", [4.0], dt=res_dt)


def test_redteam_resolution_from_realized_rule_pnl(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_shadow_arm(db)
    log_redteam_challenge(db, rule_id="breakout", challenge_text="c1", direction="TOP",
                          bot_choice="HOLD_HYPOTHESIS", challenge_week="2026-W48")
    log_redteam_challenge(db, rule_id="meanrev", challenge_text="c2", direction="BOTTOM",
                          bot_choice="PATCH_PLAYBOOK", challenge_week="2026-W48")
    _seed_redteam_trades(db)
    resolved = resolve_redteam_challenges(db, challenge_week="2026-W49")
    by_rule = {r["rule_id"]: r for r in resolved["resolved"]}
    assert by_rule["breakout"]["resolution"] == "UPHELD" and by_rule["breakout"]["realized_pnl"] == -3.0
    assert by_rule["meanrev"]["resolution"] == "UPHELD" and by_rule["meanrev"]["realized_pnl"] == 4.0
    assert resolved["remaining_open"] == 0
    assert len(mcp_refiner.list_redteam_challenges(db, status="RESOLVED")["challenges"]) == 2


def test_redteam_same_week_not_resolved_early_and_mcp_wiring(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_shadow_arm(db)
    log_redteam_challenge(db, rule_id="breakout", challenge_text="fresh", challenge_week="2026-W50")
    assert resolve_redteam_challenges(db, challenge_week="2026-W50")["resolved_count"] == 0
    server = mcp_refiner.create_refiner_mcp_server(tmp_path / "ledger.db", shadow_db=db)
    tools = server._tool_manager.list_tools() if hasattr(server, "_tool_manager") else []
    names = {t.name for t in tools}
    assert {"mcp_log_redteam_challenge", "mcp_resolve_redteam_challenges"} <= names
    from tapelock.bot_runner import BOT_BY_ID, build_bot_prompt

    prompt = build_bot_prompt(BOT_BY_ID["S1"], "weekend_review", DT, db)
    assert "mcp_log_redteam_challenge" in prompt and "HOLD_HYPOTHESIS" in prompt
    assert "market_regime" in mcp_refiner.get_postmortem_package(db, trade_date=DT)


# ---------------------------------------------------------------------------
# 4. 30-second executive daily card on dashboard top
# ---------------------------------------------------------------------------

def _exec_state(**over) -> dashboard.DashboardState:
    state = dashboard.DashboardState(
        generated_at="2026-12-04T15:40:00+08:00", trade_date=DT, market_phase="已收盘",
        shadow_summary={
            "connected": True,
            "tracks": {
                "A": {"incumbent": {"cum_return": 0.05}, "passive_null": {"cum_return": 0.02}},
                "B": {"incumbent": {"cum_return": -0.01}, "passive_null": {"cum_return": 0.0}},
            },
            "guardrails": {"A": {"state": "ACTIVE"}, "B": {"state": "ACTIVE"}},
            "rule_leaderboard": [
                {"rule_id": "breakout", "closed_trades": 8, "total_net_pnl": 120.0, "excess_pnl": 40.0},
                {"rule_id": "pullback", "closed_trades": 4, "total_net_pnl": 10.0, "excess_pnl": -5.0},
            ],
        },
        strategy_funnel={
            "summary": {"total_candidates": 3, "l2_passed_count": 2},
            "candidates": [
                {"source": "research", "l2": {"passed": True}, "l3": {"passed": True}},
                {"source": "seed", "l2": {"passed": True}, "l3": {"passed": False}},
                {"source": "s1", "l2": {"passed": False}, "l3": {}},
            ],
        },
        trial_ledger={},
    )
    for key, val in over.items():
        setattr(state, key, val)
    return state


def test_exec_daily_card_four_metrics() -> None:
    card = dashboard._build_exec_daily_card(_exec_state())
    assert card["gating"] is False
    assert card["track_a"]["leader"] == "A:incumbent" and card["track_a"]["cum_return"] == pytest.approx(0.05)
    assert card["track_b"]["leader"] == "B:passive_null"
    assert card["top_rule_id"]["rule_id"] == "breakout"
    funnel = card["funnel"]
    assert (funnel["status"], funnel["l2_passed"], funnel["l3_passed"]) == ("GREEN", 2, 1)
    assert funnel["s1_synthesized_candidates"] == 2


def test_exec_daily_card_html_top_and_amber_guardrail() -> None:
    html = dashboard.build_dashboard_html(_exec_state())
    assert 'id="exec-daily-card"' in html and "30秒高管每日卡" in html
    assert "breakout" in html and "超额 +40.00" in html
    assert html.index('id="exec-daily-card"') < html.index('id="view-action"')
    amber_state = _exec_state()
    amber_state.shadow_summary = {**amber_state.shadow_summary,
                                  "guardrails": {"A": {"state": "DEMOTED_SELL_ONLY"}, "B": {"state": "ACTIVE"}}}
    amber = dashboard._build_exec_daily_card(amber_state)
    assert amber["funnel"]["status"] == "AMBER"
    assert any("TRACK_A_GUARDRAIL:DEMOTED_SELL_ONLY" in a for a in amber["alerts"])
    assert 'data-status="AMBER"' in dashboard.build_dashboard_html(amber_state)


def test_exec_daily_card_rule_leaderboard_reads_shadow_db(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_shadow_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        _seed_closed_rule(conn, "alpha", [20.0, 20.0, 20.0])
        _seed_closed_rule(conn, "beta", [-2.0])
    state = dashboard.load_dashboard_state(shadow_db=db, trade_date=DT)
    board = state.shadow_summary["rule_leaderboard"]
    assert board[0]["rule_id"] == "alpha" and board[0]["excess_pnl"] > 0
    assert dashboard._build_exec_daily_card(state)["top_rule_id"]["rule_id"] == "alpha"


# ---------------------------------------------------------------------------
# 5. 09:26 opening auction snapshot
# ---------------------------------------------------------------------------

def _auction_scheduler(tmp_path: Path, shadow_db: Path, quotes: Dict[str, LiveQuote], *, dry_run: bool = False):
    cfg = SchedulerConfig(
        shadow_db=shadow_db, ledger_db=tmp_path / "ledger.db", lake_dir=tmp_path / "no_lake",
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards",
        dashboard_output=tmp_path / "dash.html", watchlist_symbols=tuple(quotes),
        dry_run=dry_run, now_fn=lambda: datetime(2026, 12, 4, 9, 26, 30, tzinfo=BJT),
        quote_fetcher=lambda syms: {s: quotes[s] for s in syms if s in quotes},
        publish_enabled=False, postclose_lake_enabled=False,
    )
    return DailyScheduler(cfg)


def _auction_quotes() -> Dict[str, LiveQuote]:
    return {
        "sh.600030": _live_quote("sh.600030", DT, 10.20, 10.00, ts=f"{DT}T09:26:00+08:00"),
        "sz.000001": _live_quote("sz.000001", DT, 9.80, 10.00, ts=f"{DT}T09:26:00+08:00"),
    }


def test_scheduler_auction_0926_records_snapshot(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date=DT)
    assert "auction_0926" in ALL_STEPS
    out = _auction_scheduler(tmp_path, shadow_db, _auction_quotes()).run_step("auction_0926", trade_date=DT)
    stats = out["stats"]
    assert (out["step"], out["quotes_count"]) == ("auction_0926", 2)
    assert stats["avg_gap_pct"] == pytest.approx(0.0, abs=1e-9)
    assert (stats["gap_up_count"], stats["gap_down_count"]) == (1, 1)


def test_scheduler_auction_0926_snapshot_visible_in_briefing(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date=DT)
    _auction_scheduler(tmp_path, shadow_db, _auction_quotes()).run_step("auction_0926", trade_date=DT)
    snap = get_intel_briefing(shadow_db, trade_date=DT)["auction_snapshot"]
    by_symbol = {q["symbol"]: q for q in snap["quotes"]}
    assert snap["stats"]["quote_count"] == 2
    assert by_symbol["sh.600030"]["gap_pct"] == pytest.approx(0.02)
    assert by_symbol["sz.000001"]["gap_pct"] == pytest.approx(-0.02)


def test_scheduler_auction_0926_dry_run_never_persists(tmp_path: Path) -> None:
    dry_db = tmp_path / "dry.db"
    quotes = {"sh.600030": _auction_quotes()["sh.600030"]}
    out = _auction_scheduler(tmp_path, dry_db, quotes, dry_run=True).run_step("auction_0926", trade_date=DT)
    assert out["dry_run"] is True
    assert get_intel_briefing(dry_db, trade_date=DT)["auction_snapshot"] == {}


def test_auction_0926_scripts_wire_scheduler_trigger_and_ps51_parse() -> None:
    runner = (REPO_ROOT / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")
    installer = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").read_text(encoding="utf-8")
    assert "'auction-0926'" in runner and "'auction_0926'" in runner
    assert "TapeLock_Auction_0926" in installer and "'09:26'" in installer
    assert "??" not in installer and "?." not in installer
    exe = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    script = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").resolve()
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
    assert "PARSE_OK" in proc.stdout and proc.returncode == 0


# ---------------------------------------------------------------------------
# 6. Sector strength + limit-up ladder + PIT sector features
# ---------------------------------------------------------------------------

_SECTOR_SPEC = {
    "sh.600001": ("半导体", [10.0, 10.0, 11.0, 12.1]),   # streak 2 at the end
    "sh.600002": ("半导体", [10.0, 10.0, 10.0, 11.0]),   # 1 board today
    "sh.600003": ("银行", [10.0, 10.0, 11.0, 11.0]),     # yesterday board only
    "sz.000001": ("银行", [10.0, 10.0, 10.0, 10.1]),
    "sz.000002": ("医药", [10.0, 10.0, 10.0, 9.8]),
    "sz.000003": ("医药", [10.0, 10.0, 10.0, 9.9]),
}


def _sector_board_frame() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    for code, (ind, closes) in _SECTOR_SPEC.items():
        for t, dt in enumerate(dates):
            close = closes[t]
            pre = closes[t - 1] if t > 0 else close
            rows.append({
                "code": code, "trade_date": dt, "open": pre, "high": max(pre, close), "low": min(pre, close),
                "close": close, "preclose": pre, "volume": 1e6, "amount": 1e8, "turn": 1.5,
                "tradestatus": 1, "is_st_clean": 0, "industry": ind,
            })
    return pd.DataFrame(rows)


def test_sector_strength_ranking_and_clustering() -> None:
    res = compute_sector_strength(_sector_board_frame(), "2026-12-04")
    sectors = {s["sector"]: s for s in res["sectors"]}
    assert res["sectors"][0]["sector"] == "半导体" and res["sectors"][0]["rank"] == 1
    assert sectors["半导体"]["limit_up_count"] == 2
    assert sectors["半导体"]["ret_5d"] > sectors["银行"]["ret_5d"] > sectors["医药"]["ret_5d"]
    assert res["notes"] == []


def test_limit_up_ladder_rates_and_no_industry_fallback() -> None:
    df = _sector_board_frame()
    ladder = compute_sector_strength(df, "2026-12-04")["limit_up_ladder"]
    assert (ladder["limit_up_count"], ladder["one_board"], ladder["two_board"]) == (2, 1, 1)
    assert ladder["max_consecutive_boards"] == 2
    assert ladder["promotion_1_to_2_rate"] == pytest.approx(0.5)
    no_ind = compute_sector_strength(df.drop(columns=["industry"]), "2026-12-04")
    assert no_ind["notes"] == ["INDUSTRY_UNAVAILABLE"] and no_ind["sectors"][0]["sector"] == "未分类"


def test_sector_strength_persisted_and_exposed_via_briefing(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    _write_lake(
        lake, _sector_board_frame().to_dict("records"),
        instruments=[{"code": c, "code_name": c, "industry": i} for c, i in
                     [("sh.600001", "半导体"), ("sh.600002", "半导体"), ("sh.600003", "银行")]],
    )
    db = tmp_path / "shadow.db"
    out = IntelStore(db).collect_market_structure("2026-12-04", lake)
    assert out["market_regime"]["trade_date"] == "2026-12-04"
    assert out["sector_strength"]["sectors"][0]["sector"] == "半导体"
    briefing = get_intel_briefing(db, trade_date="2026-12-04", lake_dir=lake)
    assert briefing["sector_strength"]["sectors"][0]["sector"] == "半导体"
    assert briefing["sector_strength"]["limit_up_ladder"]["two_board"] == 1


def _sector_feature_frame(include_industry: bool) -> pd.DataFrame:
    dates = [f"2026-{1 + t // 28:02d}-{1 + t % 28:02d}" for t in range(30)]
    industries = {"sh.600001": "A", "sh.600002": "A", "sz.000001": "B", "sz.000002": "B"}
    df = _sector_frame_for_features(dates, industries, include_industry)
    for col in ("ex_rights_ref_price", "trading_days_listed", "median_amount_20d"):
        fill = df["preclose"] if col == "ex_rights_ref_price" else (30.0 if col == "trading_days_listed" else 5e8)
        df[col] = fill
    return df


def _sector_frame_for_features(dates: List[str], industries: Dict[str, str], include_industry: bool) -> pd.DataFrame:
    closes = {}
    for code, ind in industries.items():
        px, series = 10.0, []
        for _ in dates:
            series.append(px)
            px *= 1.01 if ind == "A" else 0.99
        closes[code] = series
    rows = _daily_rows(list(industries), dates, closes=closes, industries=industries,
                       amounts={c: [5e8] * len(dates) for c in industries}, include_industry=include_industry)
    return pd.DataFrame(rows)


def test_pit_sector_features_lagged_values() -> None:
    names = list(sandbox.NUMERIC_FEATURE_NAMES)
    assert "sector_ret_5d" in names and "sector_rank_5d" in names
    ret_idx, rank_idx = names.index("sector_ret_5d"), names.index("sector_rank_5d")
    panel = build_anonymized_panel(_sector_feature_frame(True), free_float_band=None, require_float_mcap=False)
    codes = list(panel.codes)
    a_col, b_col = codes.index("sh.600001"), codes.index("sz.000001")
    assert panel.tensor[-1, a_col, ret_idx] == pytest.approx(0.05, abs=1e-6)
    assert panel.tensor[-1, b_col, ret_idx] == pytest.approx(-0.05, abs=1e-6)
    assert panel.tensor[-1, a_col, rank_idx] == pytest.approx(1.0, abs=1e-6)
    assert panel.tensor[-1, b_col, rank_idx] == pytest.approx(-1.0, abs=1e-6)
    assert panel.tensor[0, a_col, ret_idx] == 0.0


def test_pit_sector_features_causality_permutation_and_fallback() -> None:
    panel = build_anonymized_panel(_sector_feature_frame(True), free_float_band=None, require_float_mcap=False)
    code = "def policy(p):\n    return cs_rank(p['sector_ret_5d']) + 0.1 * cs_rank(p['sector_rank_5d'])\n"
    runner = AnonymizedPanelRunner(seed=7)
    caus_ok, caus_errs = check_prefix_causality(runner, code, panel, feature_mode="numeric_only", seed=7)
    perm_ok, perm_errs = check_asset_permutation_invariance(runner, code, panel, feature_mode="numeric_only")
    assert caus_ok is True, caus_errs
    assert perm_ok is True, perm_errs
    names = list(sandbox.NUMERIC_FEATURE_NAMES)
    ret_idx = names.index("sector_ret_5d")
    panel_no = build_anonymized_panel(_sector_feature_frame(False), free_float_band=None, require_float_mcap=False)
    assert np.all(panel_no.tensor[:, :, ret_idx] == 0.0)


# ---------------------------------------------------------------------------
# 7. TRAILING_STOP order type
# ---------------------------------------------------------------------------

def _trailing_pf(unlock: str = "2026-11-01", sellable: int = 1000) -> PortfolioState:
    pos = PositionState("sh.600030", [Lot(1000, Decimal("9.0000"), unlock, unlock)], 1000, sellable, Decimal("9.0"))
    return PortfolioState("T1", Decimal("10000.00"), positions={"sh.600030": pos})


def _retrace_bar() -> QuoteBar:
    return QuoteBar("sh.600030", DT, open=Decimal("11.5"), price=Decimal("11.0"),
                    prev_close=Decimal("12.0"), high=Decimal("12.0"), low=Decimal("10.9"), close=Decimal("11.0"))


def test_trailing_stop_engine_triggers_on_retrace() -> None:
    pf = _trailing_pf()
    sell = OrderRequest(1, "T1", DT, "sh.600030", "SELL", "TRAILING_STOP", 500,
                        stop_price=Decimal("12.0"), trail_pct=Decimal("0.05"))
    filled = try_match(sell, _retrace_bar(), pf, slippage_rate=Decimal("0.0015"))
    assert filled.status == "FILLED" and filled.exec_price is not None and filled.exec_price >= Decimal("10.8")
    calm = QuoteBar("sh.600030", DT, open=Decimal("12.0"), price=Decimal("11.5"), prev_close=Decimal("12.0"),
                    high=Decimal("12.1"), low=Decimal("11.4"), close=Decimal("11.5"))
    assert try_match(sell, calm, pf, slippage_rate=Decimal("0.0015")).status == "WAIT"
    fresh = OrderRequest(2, "T1", DT, "sh.600030", "SELL", "TRAILING_STOP", 500, trail_pct=Decimal("0.05"))
    assert try_match(fresh, _retrace_bar(), pf, slippage_rate=Decimal("0.0015")).status == "FILLED"


def test_trailing_stop_respects_t1_and_limit_down_lock() -> None:
    sell = OrderRequest(1, "T1", DT, "sh.600030", "SELL", "TRAILING_STOP", 500,
                        stop_price=Decimal("12.0"), trail_pct=Decimal("0.05"))
    rejected = try_match(sell, _retrace_bar(), _trailing_pf(unlock=DT, sellable=0), slippage_rate=Decimal("0.0015"))
    assert rejected.status == "REJECTED" and "Insufficient sellable_qty" in rejected.reject_reason
    locked = QuoteBar("sh.600030", DT, open=Decimal("10.8"), price=Decimal("10.8"), prev_close=Decimal("12.0"),
                      high=Decimal("10.8"), low=Decimal("10.8"), close=Decimal("10.8"))
    assert "Limit lock" in try_match(sell, locked, _trailing_pf(), slippage_rate=Decimal("0.0015")).reject_reason


def _trailing_ledger(db: Path) -> ShadowLedger:
    ledger = ShadowLedger(db)
    lot = Lot(100, Decimal("9.0000"), "2026-11-01", "2026-11-01")
    ledger.init_arena(track_a_cash=Decimal("50000.00"), starting_lots_a=(("sh.600030", lot),),
                      initial_prices={"sh.600030": Decimal("10.00")}, started_date="2026-11-02")
    return ledger


def test_trailing_stop_submit_validation_and_column_persist(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _trailing_ledger(db)
    assert submit_order(db, "A:incumbent", "sh.600030", "BUY", 100, "TRAILING_STOP", trade_date=DT,
                        trail_pct=0.05)["reject_reason"] == "TRAILING_STOP_SELL_ONLY"
    assert submit_order(db, "A:incumbent", "sh.600030", "SELL", 100, "TRAILING_STOP", trade_date=DT,
                        trail_pct=1.5)["reject_reason"] == "INVALID_TRAIL_PCT"
    assert submit_order(db, "A:incumbent", "sh.600030", "SELL", 100, "TRAILING_STOP",
                        trade_date=DT)["reject_reason"] == "INVALID_TRAIL_PCT"
    placed = submit_order(db, "A:incumbent", "sh.600030", "SELL", 100, "TRAILING_STOP", trade_date=DT, trail_pct=0.05)
    assert placed["ok"] is True and placed["status"] == "PENDING"
    with closing(sqlite3.connect(str(db))) as conn:
        row = conn.execute("SELECT trail_pct FROM shadow_orders WHERE order_id = ?", (placed["order_id"],)).fetchone()
    assert row[0] == pytest.approx(0.05)


def test_trailing_stop_session_ratchets_peak_and_fills(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = _trailing_ledger(db)
    placed = submit_order(db, "A:incumbent", "sh.600030", "SELL", 100, "TRAILING_STOP", trade_date=DT, trail_pct=0.05)
    quotes = {"sh.600030": _live_quote("sh.600030", DT, 11.00, 12.00, high=12.00, low=10.90)}
    ledger.run_shadow_session(DT, quotes, snapshot_dir=tmp_path / "snaps", captured_at_bjt=f"{DT}T14:42:00+08:00")
    with closing(sqlite3.connect(str(db))) as conn:
        status, peak = conn.execute(
            "SELECT status, peak_price FROM shadow_orders WHERE order_id = ?", (placed["order_id"],)
        ).fetchone()
    assert status == "FILLED" and peak == pytest.approx(12.0)


def test_trailing_stop_non_retrace_expires_with_peak_persisted(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ledger = _trailing_ledger(db)
    placed = submit_order(db, "A:incumbent", "sh.600030", "SELL", 100, "TRAILING_STOP", trade_date=DT, trail_pct=0.05)
    quotes = {"sh.600030": _live_quote("sh.600030", DT, 11.90, 12.00, high=12.00, low=11.80)}
    ledger.run_shadow_session(DT, quotes, snapshot_dir=tmp_path / "snaps2", captured_at_bjt=f"{DT}T14:42:00+08:00")
    with closing(sqlite3.connect(str(db))) as conn:
        status, peak = conn.execute(
            "SELECT status, peak_price FROM shadow_orders WHERE order_id = ?", (placed["order_id"],)
        ).fetchone()
    assert status == "EXPIRED" and peak == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# 8. find_main_board_stocks event-to-ticker resolver
# ---------------------------------------------------------------------------

def _stocks_lake(tmp_path: Path) -> Path:
    lake = tmp_path / "lake"
    dates = ["2026-12-02", "2026-12-03", "2026-12-04"]
    codes = ["sh.600030", "sh.600519", "sz.000001", "sz.300750"]
    instruments = [
        {"code": "sh.600030", "code_name": "中信证券", "industry": "证券"},
        {"code": "sh.600519", "code_name": "贵州茅台", "industry": "白酒"},
        {"code": "sz.000001", "code_name": "平安银行", "industry": "银行"},
        {"code": "sz.300750", "code_name": "宁德时代", "industry": "电池"},
    ]
    amounts = {"sh.600030": [5e8] * 3, "sh.600519": [9e8] * 3, "sz.000001": [2e8] * 3, "sz.300750": [9.9e8] * 3}
    _write_lake(lake, _daily_rows(codes, dates, amounts=amounts, include_industry=False), instruments)
    return lake


def test_find_main_board_stocks_keyword_and_industry_matching(tmp_path: Path) -> None:
    lake = _stocks_lake(tmp_path)
    sec = find_main_board_stocks(None, lake, "证券")
    assert [m["symbol"] for m in sec["matches"]] == ["sh.600030"]
    assert sec["matches"][0]["name"] == "中信证券" and sec["matches"][0]["matched_on"] == "证券"
    assert [m["symbol"] for m in find_main_board_stocks(None, lake, "银行")["matches"]] == ["sz.000001"]


def test_find_main_board_stocks_liquidity_and_policy_expansion(tmp_path: Path) -> None:
    lake = _stocks_lake(tmp_path)
    assert find_main_board_stocks(None, lake, "白酒", min_amount=1e9)["count"] == 0
    top = find_main_board_stocks(None, lake, "白", limit=1)
    assert top["count"] == 1 and top["matches"][0]["symbol"] == "sh.600519"
    assert find_main_board_stocks(None, lake, "宁德时代")["count"] == 0  # ChiNext never resolvable
    lake2 = tmp_path / "lake2"
    _write_lake(lake2, _daily_rows(["sh.600100"], ["2026-12-02", "2026-12-03"], include_industry=False),
                [{"code": "sh.600100", "code_name": "中芯示例", "industry": "半导体"}])
    assert [m["symbol"] for m in find_main_board_stocks(None, lake2, "芯片")["matches"]] == ["sh.600100"]
    assert find_main_board_stocks(None, tmp_path / "no_lake", "银行")["note"] == "LAKE_DATA_UNAVAILABLE"


def test_new_trader_tools_registered(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    ShadowLedger(db).init_arena(started_date=DT)
    server = mcp_trader.create_trader_mcp_server(db)
    tools = server._tool_manager.list_tools() if hasattr(server, "_tool_manager") else []
    assert {"find_main_board_stocks", "scan_intraday_movers"} <= {t.name for t in tools}


# ---------------------------------------------------------------------------
# 9. CNINFO magnitude extraction + report-season minefield
# ---------------------------------------------------------------------------

def test_earnings_growth_midpoint_extraction() -> None:
    assert events.extract_earnings_growth_midpoint_pct("预计净利润同比增长50%-80%") == pytest.approx(65.0)
    assert events.extract_earnings_growth_midpoint_pct("业绩预告：净利润同比增长50%至80%") == pytest.approx(65.0)
    assert events.extract_earnings_growth_midpoint_pct("业绩预增公告，净利润增长约90%") == pytest.approx(90.0)
    assert events.extract_earnings_growth_midpoint_pct("业绩预增公告") is None
    typ, direction, mag = events.classify_cninfo_title("2026年业绩预告：净利润同比增长50%-80%")
    assert typ == events.EventType.EARNINGS_REVISION and direction == 1.0 and mag == pytest.approx(0.65)


def test_buyback_amount_midpoint_and_metadata() -> None:
    assert events.extract_buyback_amount_yi("回购金额不低于2亿元不超过4亿元") == pytest.approx(3.0)
    assert events.extract_buyback_amount_yi("拟回购股份5000万元") == pytest.approx(0.5)
    typ, _, mag = events.classify_cninfo_title("关于回购公司股份方案的公告（不低于2亿元不超过4亿元）")
    assert typ == events.EventType.BUYBACK and mag == pytest.approx(0.3)
    meta = events.extract_cninfo_magnitude_meta("业绩预告同比增长50%-80%，拟回购不超过3亿元")
    assert meta == {"growth_midpoint_pct": 65.0, "buyback_amount_yi": 3.0}


def test_report_season_minefield_pure_logic() -> None:
    mine = compute_report_season_minefield("2026-01-15", [
        {"title": "2025年度业绩预告：续亏"}, {"title": "关于公司股票实施*ST的公告"},
    ])
    assert mine["earnings_window"] is True and mine["gating"] is False
    assert (mine["consecutive_loss_count"], mine["st_risk_count"]) == (1, 1)
    assert any("EARNINGS_WINDOW" in w for w in mine["warnings"])
    calm = compute_report_season_minefield("2026-06-15", [])
    assert calm["earnings_window"] is False and calm["warnings"] == []


def test_report_season_minefield_surfaced_in_briefing(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(
            "CREATE TABLE intel_cninfo_announcements (announcement_id TEXT PRIMARY KEY, code TEXT NOT NULL, "
            "stock_name TEXT NOT NULL DEFAULT '', ann_date TEXT NOT NULL, effective_trade_date TEXT NOT NULL DEFAULT '', "
            "event_type TEXT NOT NULL DEFAULT 'GENERAL', direction REAL NOT NULL DEFAULT 0.0, title TEXT NOT NULL, "
            "adjunct_url TEXT NOT NULL DEFAULT '', fetched_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO intel_cninfo_announcements (announcement_id, code, ann_date, effective_trade_date, title, fetched_at) "
            "VALUES ('a1', 'sh.600030', '2026-01-14', '2026-01-15', '2025年度业绩预告：续亏', 'x')"
        )
    briefing = get_intel_briefing(db, trade_date="2026-01-15")
    assert briefing["minefield"]["earnings_window"] is True
    assert briefing["minefield"]["consecutive_loss_count"] == 1


# ---------------------------------------------------------------------------
# 10. Read-only half-Kelly sizing reference
# ---------------------------------------------------------------------------

def _seed_kelly_db(db: Path) -> None:
    _seed_shadow_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        _seed_closed_rule(conn, "rule_a", [10.0, 10.0, 10.0, -5.0, -5.0])
        _seed_closed_rule(conn, "rule_b", [8.0, 8.0])


def test_half_kelly_sizing_reference_advisory_only(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_kelly_db(db)
    rules = {r["rule_id"]: r for r in ShadowLedger(db).get_bot_rsi_scoreboard("A", "A1")["rules"]}
    ra = rules["rule_a"]
    assert (ra["avg_win"], ra["avg_loss"], ra["payoff_ratio"]) == (pytest.approx(10.0), pytest.approx(5.0), pytest.approx(2.0))
    assert ra["suggested_half_kelly_pct"] == pytest.approx(20.0) and ra["sizing_advisory_only"] is True
    assert rules["rule_b"]["suggested_half_kelly_pct"] is None


def test_half_kelly_exposed_via_get_performance(tmp_path: Path) -> None:
    db = tmp_path / "shadow.db"
    _seed_kelly_db(db)
    perf = get_bot_performance(db, "A1")
    assert perf["rsi_scoreboard"]["gating"] is False
    board = {r["rule_id"]: r for r in perf["rsi_scoreboard"]["rules"]}
    assert board["rule_a"]["suggested_half_kelly_pct"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# 11. scan_intraday_movers full Main Board scanner
# ---------------------------------------------------------------------------

def _movers_lake(tmp_path: Path) -> Path:
    lake = tmp_path / "lake"
    dates = [f"2026-12-{d:02d}" for d in range(1, 7)]
    codes = ["sh.600030", "sh.600519", "sz.000001"]
    closes = {
        "sh.600030": [10.0, 10.0, 10.0, 10.0, 10.0, 10.40],   # +4% breakout today
        "sh.600519": [10.0, 10.0, 10.0, 10.0, 10.0, 10.40],   # +4% but volume flat
        "sz.000001": [10.0, 10.0, 10.0, 10.0, 10.0, 10.05],   # +0.5% outside band
    }
    volumes = {"sh.600030": [1e6, 1e6, 1e6, 1e6, 1e6, 3e6], "sh.600519": [1e6] * 6,
               "sz.000001": [1e6, 1e6, 1e6, 1e6, 1e6, 3e6]}
    _write_lake(lake, _daily_rows(codes, dates, closes=closes, volumes=volumes, include_industry=False),
                [{"code": "sh.600030", "code_name": "中信证券"}, {"code": "sh.600519", "code_name": "贵州茅台"}])
    return lake


def test_scan_intraday_movers_filters_band_and_volume_surge(tmp_path: Path) -> None:
    res = scan_intraday_movers(_movers_lake(tmp_path), min_pct=2.0, max_pct=9.8, min_vol_ratio=1.5,
                               trade_date="2026-12-06")
    assert res["count"] == 1
    mover = res["movers"][0]
    assert mover["symbol"] == "sh.600030" and mover["name"] == "中信证券"
    assert mover["pct_chg"] == pytest.approx(4.0) and mover["vol_ratio"] == pytest.approx(3.0)


def test_scan_intraday_movers_empty_band_and_missing_lake(tmp_path: Path) -> None:
    lake = _movers_lake(tmp_path)
    assert scan_intraday_movers(lake, min_pct=5.0, max_pct=9.8, trade_date="2026-12-06")["count"] == 0
    assert scan_intraday_movers(tmp_path / "no_lake", trade_date="2026-12-06")["note"] == "LAKE_DATA_UNAVAILABLE"


# ---------------------------------------------------------------------------
# 12. Exit capture efficiency (MFE/MAE) + post-exit T+5 drift
# ---------------------------------------------------------------------------

_EXIT_DATES = [f"2026-12-{d:02d}" for d in range(1, 11)]
_EXIT_CLOSES = [10.0, 11.5, 11.0, 11.05, 11.1, 11.2, 11.3, 11.4, 11.5, 12.1]


def _exit_fixture(tmp_path: Path) -> tuple[Path, Path]:
    db = tmp_path / "shadow.db"
    _seed_shadow_arm(db)
    with closing(sqlite3.connect(str(db))) as conn, conn:
        _insert_order(conn, dt="2026-12-01", track="A", arm_id="A1", side="BUY", rule_id="trend", qty=100)
        sell = _insert_order(conn, dt="2026-12-03", track="A", arm_id="A1", side="SELL", rule_id="trend", qty=100)
        _insert_trade(conn, dt="2026-12-03", track="A", arm_id="A1", sell_order_id=sell, net_pnl=95.0,
                      qty=100, entry_avg_cost=10.0, exit_price=11.0)
    lake = tmp_path / "lake"
    rows = _daily_rows(["sh.600030"], _EXIT_DATES, closes={"sh.600030": _EXIT_CLOSES}, include_industry=False)
    for row in rows:
        if row["trade_date"] == "2026-12-02":
            row["high"] = 12.0  # MFE +20% during the holding window
        if row["trade_date"] == "2026-12-03":
            row["low"] = 11.0
    _write_lake(lake, rows)
    return db, lake


def test_exit_capture_mfe_mae_capture_ratio_and_drift(tmp_path: Path) -> None:
    db, lake = _exit_fixture(tmp_path)
    ee = ShadowLedger(db, lake_dir=lake).get_bot_rsi_scoreboard("A", "A1")["exit_efficiency"]
    assert ee["gating"] is False and ee["sample_size"] == 1
    assert ee["avg_mfe_pct"] == pytest.approx(0.20, abs=1e-6) and ee["avg_mae_pct"] == pytest.approx(-0.005, abs=1e-3)
    assert ee["avg_mfe_capture_ratio"] == pytest.approx(0.095 / 0.20, abs=1e-3)
    assert ee["avg_post_exit_5d_return"] == pytest.approx(11.4 / 11.0 - 1.0, abs=1e-6)
    assert ee["premature_exit_flag"] is True


def test_exit_efficiency_exposed_via_performance_and_graceful_without_lake(tmp_path: Path) -> None:
    db, lake = _exit_fixture(tmp_path)
    perf = get_bot_performance(db, "A1", lake_dir=lake)
    assert perf["exit_efficiency"]["avg_mfe_capture_ratio"] == pytest.approx(0.475, abs=1e-3)
    no_lake_ee = ShadowLedger(db).get_bot_rsi_scoreboard("A", "A1")["exit_efficiency"]
    assert no_lake_ee["avg_mfe_capture_ratio"] is None and no_lake_ee["gating"] is False


# ---------------------------------------------------------------------------
# 13. Read-only portfolio_risk_xray hidden factor concentration
# ---------------------------------------------------------------------------

def _xray_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    db = tmp_path / "shadow.db"
    ledger = ShadowLedger(db)
    lots = (("sh.600000", Lot(100, Decimal("10.0000"), "2026-11-02", "2026-11-02")),
            ("sh.600001", Lot(100, Decimal("10.0000"), "2026-11-02", "2026-11-02")))
    ledger.init_arena(track_a_cash=Decimal("50000.00"), starting_lots_a=lots,
                      initial_prices={"sh.600000": Decimal("10.00"), "sh.600001": Decimal("10.00")},
                      started_date="2026-11-02")
    dates = [f"2026-{11 + t // 28:02d}-{1 + t % 28:02d}" for t in range(25)]
    steps = [1.015, 1.004, 1.018, 0.996, 1.009]
    series = [10.0]
    for t in range(1, len(dates)):
        series.append(series[-1] * steps[t % len(steps)])
    lake = tmp_path / "lake"
    rows = _daily_rows(["sh.600000", "sh.600001"], dates,
                       closes={"sh.600000": series, "sh.600001": series}, include_industry=False)
    _write_lake(lake, rows, [
        {"code": "sh.600000", "code_name": "浦发银行", "industry": "银行"},
        {"code": "sh.600001", "code_name": "邯郸钢铁", "industry": "银行"},
    ])
    return db, lake, dates[-1]


def test_portfolio_risk_xray_industry_correlation_beta(tmp_path: Path) -> None:
    db, lake, dt = _xray_fixture(tmp_path)
    xray = get_portfolio(db, "A:incumbent", trade_date=dt, lake_dir=lake)["risk_xray"]
    assert xray["available"] is True and xray["gating"] is False
    conc = xray["industry_concentration"]
    assert conc["top_sector"] == "银行" and conc["top_weight_pct"] == pytest.approx(100.0)
    assert conc["hhi"] == pytest.approx(1.0)
    assert xray["avg_pairwise_corr_20d"] == pytest.approx(1.0, abs=1e-6)
    assert xray["portfolio_beta_vs_mainboard"] == pytest.approx(1.0, abs=0.05)


def test_portfolio_risk_xray_degrades_gracefully(tmp_path: Path) -> None:
    db, _, dt = _xray_fixture(tmp_path)
    bare = get_portfolio(db, "A:incumbent", trade_date=dt)["risk_xray"]
    assert bare["available"] is False and bare["gating"] is False
    no_pos = intel.compute_portfolio_risk_xray({}, None, dt)
    assert no_pos["available"] is False and no_pos["reason"] == "NO_POSITIONS"
    no_lake = intel.compute_portfolio_risk_xray({"sh.600000": 1000.0}, None, dt)
    assert no_lake["available"] is False and no_lake["reason"] == "NO_LAKE_DATA"
