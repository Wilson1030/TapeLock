"""Regression tests for the Gemini 4 Neon verification findings on Wave 5 (HEAD 5847dd73).

Fixes covered:
1. [P0] lake._prior_stage_close batch precompute (single DuckDB scan, not O(N^2) globbing).
2. [P1] research._rerun_l2_peer_pbo must re-apply the pbo_threshold gate after recomputation.
3. [P1] install_windows_scheduler.ps1 must parse under Windows PowerShell 5.1 (no `??`).
4. [P1] mcp_trader._intel_cninfo_events must read intel_cninfo_announcements (real columns).
Cleanups: symmetric strategy-vs-null PBO stress scenario; reachable WSCN 300s outage backoff.
"""

from __future__ import annotations

from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import subprocess
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import tapelock.intel as intel_mod
import tapelock.lake as lake_mod
import tapelock.research as research_mod
import tapelock.sandbox as sandbox_mod
from tapelock.intel import IntelStore
from tapelock.lake import LakeManager

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------
# 1. [P0] single-pass prior close map
# ---------------------------------------------------------------------------------------

def _seed_daily_stage(lake_dir: Path, mgr: LakeManager, codes: List[str]) -> None:
    for i, code in enumerate(codes):
        frame = pd.DataFrame([
            {"code": code, "trade_date": "2026-12-03", "close": 10.0 + i, "year": 2026},
            {"code": code, "trade_date": "2026-12-04", "close": 11.0 + i, "year": 2026},
        ])
        lake_mod._atomic_write_parquet(frame, mgr._stage_path("daily_bfq", code))


def test_prior_stage_close_map_scans_once_for_many_symbols(tmp_path: Path) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    codes = [f"sh.6000{i:02d}" for i in range(6)]
    _seed_daily_stage(tmp_path, mgr, codes)
    prior = mgr._prior_stage_close_map(codes, "2026-12-04")
    assert prior == {code: 10.0 + i for i, code in enumerate(codes)}
    # Symbols without a staging file are simply absent (never globbed per symbol).
    assert mgr._prior_stage_close_map(["sh.600999"], "2026-12-04") == {}
    # Standalone single-symbol fallback still works.
    assert mgr._prior_stage_close("sh.600002", "2026-12-04") == pytest.approx(12.0)
    assert mgr._prior_stage_close("sh.600999", "2026-12-04") is None


def test_collect_daily_bfq_uses_one_batch_prior_close_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = LakeManager(lake_dir=tmp_path)
    codes = [f"sh.6000{i:02d}" for i in range(5)]
    _seed_daily_stage(tmp_path, mgr, codes)
    calls: List[int] = []
    real_map = lake_mod.LakeManager._prior_stage_close_map

    def spy(self: LakeManager, wanted_codes: Any, start_dt: str) -> Dict[str, float]:
        calls.append(len(list(wanted_codes)))
        return real_map(self, wanted_codes, start_dt)

    def boom(self: LakeManager, code: str, start_dt: str) -> Any:  # pragma: no cover - must never run
        raise AssertionError("per-symbol _prior_stage_close must not be called from the batch loop")

    monkeypatch.setattr(lake_mod.LakeManager, "_prior_stage_close_map", spy)
    monkeypatch.setattr(lake_mod.LakeManager, "_prior_stage_close", boom)
    monkeypatch.setattr(lake_mod, "_refresh_baostock", lambda: None)
    seen_priors: Dict[str, Any] = {}

    def fake_fetch(code: str, start_dt: str, end_dt: str, corp: Any, *, initial_prev_close: Any = None) -> pd.DataFrame:
        seen_priors[code] = initial_prev_close
        return pd.DataFrame([{
            "trade_date": "2026-12-04", "code": code, "exchange": "sh", "open": 11.0, "high": 11.5,
            "low": 10.8, "close": 11.2, "preclose": 11.0, "ex_rights_ref_price": 11.0, "volume": 1e6,
            "amount": 1.1e7, "turn": 1.0, "tradestatus": 1, "pct_chg": 1.0, "is_st_raw": 0,
            "is_st_clean": 0, "year": 2026,
        }])

    monkeypatch.setattr(lake_mod, "_fetch_symbol_daily_bfq", fake_fetch)
    staged, _years, errors = mgr._collect_daily_bfq(codes, "2026-12-04", "2026-12-04")
    assert errors == []
    assert len(calls) == 1, "prior closes must be computed in ONE batch scan, not per symbol"
    assert calls[0] == len(codes)
    assert set(staged) == set(codes)
    assert seen_priors == {code: 10.0 + i for i, code in enumerate(codes)}


# ---------------------------------------------------------------------------------------
# 2. [P1] peer-PBO recomputation must re-apply the promotion gate
# ---------------------------------------------------------------------------------------

def _register(reg: Any, sid: str) -> None:
    from tapelock.strategies.protocol import StrategySpec
    reg.register_candidate(StrategySpec(
        strategy_id=sid, name=sid, description="d",
        source_code="def policy(panel):\n    return cs_rank(panel['ret_5d'])\n",
        signal_fn=lambda _p: np.zeros((1, 1)), params={}, tracks=("A",),
    ), source="test")


def _latest_l2_payload(reg: Any, sid: str) -> Dict[str, Any]:
    with closing(reg._connect()) as conn:
        row = conn.execute(
            "SELECT passed, metrics_json FROM strategy_evaluations "
            "WHERE strategy_id = ? AND stage = 'sandbox_l2' ORDER BY eval_id DESC LIMIT 1",
            (sid,),
        ).fetchone()
    return {"passed": bool(int(row["passed"])), **json.loads(str(row["metrics_json"])), "row_passed": int(row["passed"])}


def _rank_flip_streams(n: int = 48) -> List[np.ndarray]:
    """Phase-shifted streams whose rank order flips across blocks -> CSCV PBO ~ 1.0."""
    t = np.arange(n)
    cand = 0.004 + 0.010 * np.cos(2 * np.pi * t / n)
    return [cand, 0.004 - 0.010 * np.cos(2 * np.pi * t / n), 0.004 + 0.010 * np.cos(2 * np.pi * (t + 8) / n)]


def _four_aligned_rank_flip_records() -> List[tuple[str, Dict[str, Any], np.ndarray]]:
    cand, peer_a, peer_b = _rank_flip_streams()
    n = len(cand)
    peer_c = 0.004 - 0.010 * np.cos(2 * np.pi * (np.arange(n) + 8) / n)
    oos_dates = pd.bdate_range("2026-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    meta = {
        "passed": True, "pbo": 0.10, "errors": [], "track": "A", "max_symbols": 10,
        "evaluator_epoch": research_mod.EVALUATOR_EPOCH, "oos_dates": oos_dates,
    }
    return [
        ("cand_a", dict(meta), cand), ("cand_b", dict(meta), peer_a),
        ("cand_c", dict(meta), peer_b), ("cand_d", dict(meta), peer_c),
    ]


def test_rerun_l2_peer_pbo_flips_passed_false_when_peer_pbo_exceeds_threshold(tmp_path: Path) -> None:
    from tapelock.strategies.registry import StrategyRegistry

    reg = StrategyRegistry(tmp_path / "shadow.db")
    recorded = _four_aligned_rank_flip_records()
    for sid, payload, _own in recorded:
        _register(reg, sid)
        reg.record_verdict(sid, "sandbox_l2", True, payload)
    research_mod._rerun_l2_peer_pbo(reg, recorded, pbo_threshold=0.05)
    after = _latest_l2_payload(reg, "cand_a")
    assert after["pbo_peer_matrix"] is True
    assert after["pbo_peer_count"] >= 4
    assert after["pbo"] > 0.05
    # The stricter peer PBO must block L3 advancement.
    assert after["passed"] is False and after["row_passed"] == 0
    assert any("PEER_PBO_ABOVE_THRESHOLD" in e for e in after["errors"])


def test_rerun_l2_peer_pbo_keeps_passed_when_peer_pbo_within_threshold(tmp_path: Path) -> None:
    from tapelock.strategies.registry import StrategyRegistry

    reg = StrategyRegistry(tmp_path / "shadow.db")
    _register(reg, "cand_a")
    _register(reg, "cand_b")
    n = 48
    own = np.full(n, 0.004)
    other = np.tile([0.001, -0.0005], n // 2)
    recorded = [
        ("cand_a", {"passed": True, "pbo": 0.10, "errors": []}, own),
        ("cand_b", {"passed": True, "pbo": 0.10, "errors": []}, other),
    ]
    for sid, payload, _own in recorded:
        reg.record_verdict(sid, "sandbox_l2", True, payload)
    research_mod._rerun_l2_peer_pbo(reg, recorded, pbo_threshold=0.50)
    after = _latest_l2_payload(reg, "cand_a")
    assert after["pbo"] <= 0.50
    assert after["passed"] is True and after["row_passed"] == 1


def test_peer_pbo_passed_helper_respects_previous_failures() -> None:
    assert research_mod._peer_pbo_passed(True, 0.10, 0.20) is True
    assert research_mod._peer_pbo_passed(True, 0.30, 0.20) is False
    assert research_mod._peer_pbo_passed(True, None, 0.20) is True
    # A candidate that already failed for another reason never becomes passing.
    assert research_mod._peer_pbo_passed(False, 0.01, 0.20) is False


def test_pbo_strategy_and_null_legs_use_the_same_stress_scenario(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2025-01-02", periods=40).strftime("%Y-%m-%d").tolist()
    rows = []
    for j, code in enumerate(("sh.600000", "sh.600030")):
        px = 10.0 + j * 3.0
        for t, dt in enumerate(dates):
            prev = px
            px = round(max(4.0, prev * (1.0 + float(rng.normal(0.0005, 0.01)))), 2)
            rows.append({
                "trade_date": dt, "code": code, "open": prev, "high": max(prev, px), "low": min(prev, px),
                "close": px, "preclose": prev, "ex_rights_ref_price": prev, "amount": 5e8,
                "median_amount_20d": 5e8, "turn": 1.5, "tradestatus": 1, "is_main_board": True,
                "is_st_clean": False, "buy_eligible": True, "trading_days_listed": 500 + t,
            })
    panel = sandbox_mod.build_anonymized_panel(pd.DataFrame(rows), [])
    harness = sandbox_mod.BacktestHarness(initial_cash=Decimal("1000000.00"))
    strat_grid = harness.run_stress_grid(
        panel, np.where(panel.buy_eligible, 0.98, 0.0), track_mode="A", auto_lcb_gross_h=True,
    )
    first_scen = sorted(strat_grid.keys())[0]
    captured: Dict[str, Any] = {}
    real_run_stress_grid = sandbox_mod.BacktestHarness.run_stress_grid

    def spy(self: Any, panel_arg: Any, weights: Any, **kw: Any) -> Any:
        grid = real_run_stress_grid(self, panel_arg, weights, **kw)
        if kw.get("is_passive_null"):
            captured["scenarios"] = sorted(grid.keys())
            captured["null_rets"] = grid[first_scen].daily_returns
        return grid

    monkeypatch.setattr(sandbox_mod.BacktestHarness, "run_stress_grid", spy)
    # Without >=3 distinct real peer strategies, PBO excludes passive_null and returns None.
    assert research_mod._l2_peer_pbo_matrix(panel, strat_grid, track="A", corp=None) is None
    assert "null_rets" not in captured
    # With 3 distinct real peer strategies, matrix has 4 real strategy columns and never runs passive_null.
    peers = [rng.normal(0.0005 * i, 0.01, size=len(dates)) for i in (1, -1, 2)]
    mat = research_mod._l2_peer_pbo_matrix(panel, strat_grid, track="A", corp=None, peer_returns=peers)
    assert mat is not None and mat.shape[1] == 4
    assert "null_rets" not in captured


# ---------------------------------------------------------------------------------------
# 3. [P1] Windows PowerShell 5.1 parse check for the scheduler installer
# ---------------------------------------------------------------------------------------

def test_install_windows_scheduler_ps1_has_no_ps7_only_operators() -> None:
    text = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").read_text(encoding="utf-8")
    assert "??" not in text, "PowerShell 7 null-coalescing operator does not parse under PS 5.1"
    assert "?." not in text, "PowerShell 7 null-conditional operator does not parse under PS 5.1"
    assert "$null -ne $task['MultipleInstances']" in text
    assert "$null -ne $task['ExecutionTimeLimit']" in text


def test_install_windows_scheduler_ps1_parses_under_windows_powershell_51() -> None:
    script = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").resolve()
    exe = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    assert exe.exists(), f"Windows PowerShell 5.1 must be present at {exe}"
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
    assert "PARSE_OK" in proc.stdout, f"PS 5.1 parse failed: {proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0


# ---------------------------------------------------------------------------------------
# 4. [P1] intel CNINFO fallback reads intel_cninfo_announcements
# ---------------------------------------------------------------------------------------

def test_intel_cninfo_fallback_reads_real_table_and_columns(tmp_path: Path) -> None:
    db = tmp_path / "intel.db"
    store = IntelStore(db)
    store.upsert_cninfo_announcements([
        {"announcement_id": "A1", "code": "sh.600030", "stock_name": "中信证券", "ann_date": "2026-12-04",
         "effective_trade_date": "2026-12-04", "event_type": "EARNINGS", "direction": 1.0,
         "title": "2026年三季度业绩预增公告", "adjunct_url": "http://static.cninfo.com.cn/a.pdf"},
        {"announcement_id": "A2", "code": "sz.000001", "stock_name": "平安银行", "ann_date": "2026-12-09",
         "effective_trade_date": "2026-12-09", "event_type": "GENERAL", "direction": 0.0,
         "title": "未来公告应被 PIT 过滤", "adjunct_url": ""},
    ])
    events = __import__("tapelock.mcp_trader", fromlist=["_intel_cninfo_events"])._intel_cninfo_events(db, "2026-12-04", 10)
    assert [e["announcement_id"] for e in events] == ["A1"]
    assert events[0]["symbol"] == "sh.600030"
    assert events[0]["ann_date"] == "2026-12-04"


def test_get_intel_briefing_surfaces_intel_cninfo_events(tmp_path: Path) -> None:
    from tapelock.mcp_trader import get_intel_briefing

    db = tmp_path / "intel.db"
    store = IntelStore(db)
    store.upsert_cninfo_announcements([
        {"announcement_id": "A1", "code": "sh.600030", "stock_name": "中信证券", "ann_date": "2026-12-04",
         "effective_trade_date": "2026-12-04", "event_type": "EARNINGS", "direction": 1.0,
         "title": "2026年三季度业绩预增公告", "adjunct_url": ""},
    ])
    briefing = get_intel_briefing(db, trade_date="2026-12-04")
    titles = [e["title"] for e in briefing["cninfo_events"]]
    assert "2026年三季度业绩预增公告" in titles
    first = next(e for e in briefing["cninfo_events"] if e["title"].startswith("2026年三季度"))
    assert first["symbol"] == "sh.600030"
    assert first["event_label"] and first["direction_label"]


def test_intel_cninfo_fallback_missing_table_returns_empty(tmp_path: Path) -> None:
    from tapelock.mcp_trader import _intel_cninfo_events

    db = tmp_path / "empty.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE other (x INTEGER)")
    assert _intel_cninfo_events(db, "2026-12-04", 10) == []


# ---------------------------------------------------------------------------------------
# cleanup: reachable WSCN 300s outage backoff
# ---------------------------------------------------------------------------------------

def test_wscn_poll_takes_300s_backoff_when_all_channels_fail(tmp_path: Path) -> None:
    db = tmp_path / "intel.db"
    store = IntelStore(db)

    def failing_fetcher(_url: str, _timeout: float) -> Dict[str, Any]:
        raise ConnectionError("WSCN unreachable")

    res = store.poll_wscn_lives_incremental("2026-12-04", macro_fetcher=failing_fetcher)
    assert res["ok"] is False
    assert res["next_delay_sec"] == 300.0
    assert res["offline_fallback"] is True
    assert res["added"] == 0


def test_wscn_poll_keeps_120s_delay_when_channels_are_up_but_empty(tmp_path: Path) -> None:
    db = tmp_path / "intel.db"
    store = IntelStore(db)
    res = store.poll_wscn_lives_incremental(
        "2026-12-04", macro_fetcher=lambda _u, _t: {"data": {"items": []}},
    )
    assert res["ok"] is True and res["next_delay_sec"] == 120.0


def test_collect_macro_flashes_partial_outage_still_returns_items() -> None:
    def fetcher(url: str, _timeout: float) -> Dict[str, Any]:
        if "global" in url:
            raise ConnectionError("global channel down")
        return {"data": {"items": [{"title": "A股快讯", "content_text": "a", "display_time": 1764800000}]}}

    rows = intel_mod.collect_macro_flashes("2026-12-04", fetcher=fetcher, raise_on_total_outage=True)
    assert [r["title"] for r in rows] == ["A股快讯"]
    with pytest.raises(RuntimeError, match="WSCN total outage"):
        intel_mod.collect_macro_flashes(
            "2026-12-04", fetcher=lambda _u, _t: (_ for _ in ()).throw(ConnectionError("down")),
            raise_on_total_outage=True,
        )
