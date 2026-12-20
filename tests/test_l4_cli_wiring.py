"""Tests for L4 CLI subcommands (backtest, judge, evolve, bots) and 14:40/15:30 provider wiring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from tapelock import cli
from tapelock.scheduler import DailyScheduler, SchedulerConfig
from tapelock.shadow import LiveQuote, ShadowOrderSpec

BJT = timezone(timedelta(hours=8))


def _make_quote(sym: str, price: str, dt: str) -> LiveQuote:
    px = Decimal(price)
    return LiveQuote(
        symbol=sym,
        code_6=sym.split(".")[0],
        name=sym,
        price=px,
        prev_close=px,
        open=px,
        high=px,
        low=px,
        volume=Decimal("1000"),
        amount=Decimal("10000"),
        is_suspended=False,
        is_st=False,
        beijing_ts=f"{dt}T14:41:00+08:00",
        trade_date=dt,
    )


def test_cli_backtest_dispatch_and_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_run_backtest(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return {"strategy_id": kwargs["strategy_id"], "passed": kwargs["strategy_id"] == "s_ok", "sharpe": 1.5}

    monkeypatch.setitem(sys.modules, "tapelock.research", SimpleNamespace(run_backtest=fake_run_backtest))

    rc_ok = cli.main([
        "backtest",
        "--strategy", "s_ok",
        "--start", "2024-01-01",
        "--end", "2025-12-31",
        "--lake-dir", str(tmp_path / "lake"),
        "--shadow-db", str(tmp_path / "shadow.db"),
        "--max-symbols", "60",
        "--output-dir", str(tmp_path / "out"),
    ])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["passed"] is True
    assert calls[0] == {
        "strategy_id": "s_ok",
        "lake_dir": tmp_path / "lake",
        "shadow_db": tmp_path / "shadow.db",
        "start_date": "2024-01-01",
        "end_date": "2025-12-31",
        "max_symbols": 60,
        "output_dir": tmp_path / "out",
        # Wave 4 added --track / --ledger-db to the backtest subcommand.
        "track": "A",
        "ledger_db": cli.DEFAULT_LEDGER_DB,
    }

    rc_fail = cli.main([
        "backtest",
        "--strategy", "s_bad",
        "--start", "2024-01-01",
        "--end", "2025-12-31",
    ])
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["passed"] is False


def test_cli_judge_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_run_judge(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return {"strategy_id": kwargs["strategy_id"], "gate_passed": True}

    monkeypatch.setitem(sys.modules, "tapelock.research", SimpleNamespace(run_judge=fake_run_judge))

    rc = cli.main([
        "judge",
        "--strategy", "strat_a",
        "--lockbox-start", "2026-01-01",
        "--lockbox-end", "2026-06-30",
        "--track", "B",
        "--lake-dir", str(tmp_path / "lake"),
        "--shadow-db", str(tmp_path / "shadow.db"),
        "--max-symbols", "80",
        "--no-register",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gate_passed"] is True
    assert calls[0] == {
        "strategy_id": "strat_a",
        "lake_dir": tmp_path / "lake",
        "shadow_db": tmp_path / "shadow.db",
        "lockbox_start": "2026-01-01",
        "lockbox_end": "2026-06-30",
        "track": "B",
        "register_challenger": False,
        "max_symbols": 80,
        "ledger_db": cli.DEFAULT_LEDGER_DB,
    }


def test_cli_evolve_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_run_evolve(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return {"winner": "strat_1", "promoted": kwargs["promote"]}

    monkeypatch.setitem(sys.modules, "tapelock.research", SimpleNamespace(run_evolve=fake_run_evolve))

    rc = cli.main([
        "evolve",
        "--start", "2024-01-01",
        "--end", "2025-12-31",
        "--lockbox-start", "2026-01-01",
        "--lockbox-end", "2026-06-30",
        "--strategies", "strat_1, strat_2",
        "--track", "A",
        "--lake-dir", str(tmp_path / "lake"),
        "--shadow-db", str(tmp_path / "shadow.db"),
        "--max-symbols", "100",
        "--promote",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"winner": "strat_1", "promoted": True}
    assert calls[0] == {
        "lake_dir": tmp_path / "lake",
        "shadow_db": tmp_path / "shadow.db",
        "start_date": "2024-01-01",
        "end_date": "2025-12-31",
        "lockbox_start": "2026-01-01",
        "lockbox_end": "2026-06-30",
        "strategy_ids": ["strat_1", "strat_2"],
        "track": "A",
        "max_symbols": 100,
        "promote": True,
        "ledger_db": cli.DEFAULT_LEDGER_DB,
    }


def test_cli_bots_status_and_window_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    status_calls: List[Dict[str, Any]] = []
    window_calls: List[Dict[str, Any]] = []

    def fake_status(**kwargs: Any) -> Dict[str, Any]:
        status_calls.append(kwargs)
        return {"bots": ["bot_a", "bot_b"]}

    def fake_run_window(**kwargs: Any) -> Dict[str, Any]:
        window_calls.append(kwargs)
        return {"window": kwargs["window_name"], "ok": True}

    monkeypatch.setitem(
        sys.modules,
        "tapelock.bot_runner",
        SimpleNamespace(list_bot_schedule_status=fake_status, run_bot_window=fake_run_window),
    )

    rc_status = cli.main([
        "bots",
        "--window", "status",
        "--trade-date", "2026-12-14",
        "--shadow-db", str(tmp_path / "shadow.db"),
    ])
    assert rc_status == 0
    assert json.loads(capsys.readouterr().out) == {"bots": ["bot_a", "bot_b"]}
    assert status_calls[0] == {"shadow_db": tmp_path / "shadow.db", "trade_date": "2026-12-14"}

    rc_win = cli.main([
        "bots",
        "--window", "morning_0820",
        "--trade-date", "2026-12-14",
        "--shadow-db", str(tmp_path / "shadow.db"),
        "--bots", "bot_a,bot_b",
        "--dry-run",
    ])
    assert rc_win == 0
    assert json.loads(capsys.readouterr().out) == {"window": "morning_0820", "ok": True}
    assert window_calls[0] == {
        "window_name": "morning_0820",
        "shadow_db": tmp_path / "shadow.db",
        "trade_date": "2026-12-14",
        "dry_run": True,
        "bot_ids": ["bot_a", "bot_b"],
    }


def test_cli_schedule_wires_default_and_plan_json_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cfgs: List[SchedulerConfig] = []

    class FakeScheduler:
        def __init__(self, cfg: SchedulerConfig) -> None:
            captured_cfgs.append(cfg)

        def run_step(self, step: str, trade_date: str | None = None, force: bool = False) -> Dict[str, Any]:
            return {"step": step, "trade_date": trade_date, "force": force}

    monkeypatch.setattr(cli, "DailyScheduler", FakeScheduler)
    monkeypatch.setitem(
        sys.modules,
        "tapelock.research",
        SimpleNamespace(
            make_default_plan_provider=lambda _l, _s: (lambda dt: {"plan_date": dt, "source": "research"}),
            make_default_orders_provider=lambda _l, _s: (lambda dt: {("A", "passive_null"): []}),
        ),
    )

    rc_default = cli.main([
        "schedule",
        "--step", "action_1440",
        "--trade-date", "2026-12-14",
        "--lake-dir", str(tmp_path / "lake"),
        "--shadow-db", str(tmp_path / "shadow.db"),
    ])
    assert rc_default == 0
    assert captured_cfgs[0].plan_provider is not None
    assert captured_cfgs[0].orders_provider is not None
    assert captured_cfgs[0].plan_provider("2026-12-14") == {"plan_date": "2026-12-14", "source": "research"}
    assert captured_cfgs[0].orders_provider("2026-12-14") == {("A", "passive_null"): []}

    plan_path = tmp_path / "custom_plan.json"
    plan_path.write_text(json.dumps({"source": "plan_json", "orders": []}), encoding="utf-8")
    rc_override = cli.main([
        "schedule",
        "--step", "action_1440",
        "--trade-date", "2026-12-14",
        "--plan-json", str(plan_path),
    ])
    assert rc_override == 0
    assert captured_cfgs[1].plan_provider is not None
    assert captured_cfgs[1].plan_provider("2026-12-14") == {"source": "plan_json", "orders": []}


def _setup_scheduler_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trade_date: str, **cfg_overrides: Any
) -> tuple[DailyScheduler, List[Any]]:
    seen_plans: List[Any] = []
    monkeypatch.setattr(
        "tapelock.scheduler.build_1440_action_card",
        lambda dt, quotes, pf_a, pf_b, plan, **_kw: seen_plans.append(plan) or SimpleNamespace(
            sell_steps=[], buy_steps=[], track_b_check={"idle": True}, to_json=lambda: "{}"
        ),
    )
    monkeypatch.setattr(DailyScheduler, "_rebuild_dashboard", lambda self, dt, force_publish=False: {"ok": True})
    monkeypatch.setattr(DailyScheduler, "_run_lake_daily", lambda self, dt: {"status": "ok"})
    monkeypatch.setattr(
        "tapelock.scheduler.build_daily_postmortem_summary",
        lambda *a, **kw: {"review_key": "k", "summary": "s"},
    )
    cfg_kwargs: Dict[str, Any] = {
        "shadow_db": tmp_path / "shadow.db",
        "ledger_db": tmp_path / "ledger.db",
        "lake_dir": tmp_path / "lake",
        "snapshot_dir": tmp_path / "snap",
        "output_dir": tmp_path / "out",
        "dashboard_output": tmp_path / "dash.html",
        "now_fn": lambda: datetime(2026, 7, 6, 14, 41, 0, tzinfo=BJT),
        "quote_fetcher": lambda _s: {"sh.600030": _make_quote("sh.600030", "20.0", trade_date)},
    }
    cfg_kwargs.update(cfg_overrides)
    return DailyScheduler(SchedulerConfig(**cfg_kwargs)), seen_plans


def test_scheduler_default_providers_fallback_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sched, seen_plans = _setup_scheduler_stubs(tmp_path, monkeypatch, "2026-07-06")

    def boom(_lake: Path, _db: Path) -> Any:
        raise RuntimeError("research unavailable")

    monkeypatch.setitem(
        sys.modules,
        "tapelock.research",
        SimpleNamespace(make_default_plan_provider=boom, make_default_orders_provider=boom),
    )
    with caplog.at_level(logging.WARNING):
        sched.run_action_1440("2026-07-06")
        res_post = sched.run_postclose_1530("2026-07-06")
    assert seen_plans == [None]
    assert res_post["fills_count"] == 0
    assert "falling back to HOLD" in caplog.text
    assert "falling back to empty orders" in caplog.text


def test_scheduler_default_providers_invoked_and_overridable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sched, seen_plans = _setup_scheduler_stubs(tmp_path, monkeypatch, "2026-07-07")
    order_calls: List[str] = []
    monkeypatch.setitem(
        sys.modules,
        "tapelock.research",
        SimpleNamespace(
            make_default_plan_provider=lambda _l, _s: (lambda dt: {"date": dt, "action": "BUY"}),
            make_default_orders_provider=lambda _l, _s: (
                lambda dt: order_calls.append(dt) or {("A", "passive_null"): [
                    ShadowOrderSpec(symbol="sh.600030", side="BUY", qty=100, order_type="MARKET")
                ]}
            ),
        ),
    )
    sched.run_action_1440("2026-07-07")
    sched.run_postclose_1530("2026-07-07")
    assert seen_plans == [{"date": "2026-07-07", "action": "BUY"}]
    assert order_calls == ["2026-07-07"]

    custom_sched, custom_plans = _setup_scheduler_stubs(
        tmp_path / "custom", monkeypatch, "2026-07-08", plan_provider=lambda dt: {"custom": dt}
    )
    custom_sched.run_action_1440("2026-07-08")
    assert custom_plans == [{"custom": "2026-07-08"}]
