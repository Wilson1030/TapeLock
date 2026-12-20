"""Tests for TapeLock L5 native 10-bot + S1 refiner runner and ashare_sim cutover script."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import subprocess
from typing import Any, List
from unittest import mock

import pytest

from tapelock.bot_runner import (
    ALL_BOT_IDS,
    BOT_BY_ID,
    BOT_ROSTER,
    TRADER_BOT_IDS,
    TRADING_WINDOWS,
    WINDOW_BOTS,
    build_bot_prompt,
    default_orca_invoker,
    list_bot_schedule_status,
    normalize_bot_id,
    run_bot_window,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CUTOVER_SCRIPT = REPO_ROOT / "scripts" / "cutover_from_ashare_sim.ps1"


def test_roster_track_a_and_b_and_refiner() -> None:
    assert len(BOT_ROSTER) == 11
    assert len(TRADER_BOT_IDS) == 10
    assert TRADER_BOT_IDS == ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "B2", "B3")
    assert ALL_BOT_IDS == (*TRADER_BOT_IDS, "S1")


def test_roster_bot_metadata() -> None:
    assert BOT_BY_ID["A1"].track == "A"
    assert BOT_BY_ID["A7"].orca_name == "AShare-A7"
    assert BOT_BY_ID["B1"].track == "B"
    assert BOT_BY_ID["B3"].orca_name == "AShare-B3"
    assert BOT_BY_ID["S1"].track == "REFINER"
    assert BOT_BY_ID["S1"].role == "refiner"
    assert BOT_BY_ID["S1"].orca_name == "AShare-S1"


def test_normalize_bot_id_and_window_mapping() -> None:
    assert normalize_bot_id("a1") == "A1"
    assert normalize_bot_id("AShare-B2") == "B2"
    assert normalize_bot_id("ashare-s1") == "S1"
    with pytest.raises(ValueError):
        normalize_bot_id("Z9")

    assert TRADING_WINDOWS == ("morning_0820", "intraday_1030", "intraday_1330", "postclose_1515")
    assert WINDOW_BOTS["morning_0820"] == TRADER_BOT_IDS
    assert WINDOW_BOTS["intraday_1030"] == TRADER_BOT_IDS
    assert WINDOW_BOTS["intraday_1330"] == TRADER_BOT_IDS
    assert WINDOW_BOTS["postclose_1515"] == ALL_BOT_IDS


def _assert_wal_and_completed_count(shadow_db: Path, trade_date: str, window_name: str, expected: int) -> None:
    conn = sqlite3.connect(str(shadow_db))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
        cnt = conn.execute(
            "SELECT COUNT(*) FROM bot_window_runs WHERE trade_date=? AND window_name=? AND status='COMPLETED'",
            (trade_date, window_name),
        ).fetchone()[0]
        assert cnt == expected
    finally:
        conn.close()


def test_idempotency_and_wal_persistence(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    calls: List[str] = []

    def fake_invoker(bot: Any, window_name: str, trade_date: str, prompt: str) -> dict:
        calls.append(f"{trade_date}:{window_name}:{bot.bot_id}")
        return {"accepted": True}

    res1 = run_bot_window("morning_0820", shadow_db, trade_date="2026-12-14", invoker=fake_invoker)
    assert res1["ok"] is True
    assert res1["invoked"] == list(TRADER_BOT_IDS)
    assert len(calls) == 10
    _assert_wal_and_completed_count(shadow_db, "2026-12-14", "morning_0820", 10)

    res2 = run_bot_window("morning_0820", shadow_db, trade_date="2026-12-14", invoker=fake_invoker)
    assert res2["ok"] is True
    assert res2["invoked"] == []
    assert res2["skipped"] == list(TRADER_BOT_IDS)
    assert len(calls) == 10


def test_per_bot_error_isolation_and_retry(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    fail_bots = {"A3"}
    calls: List[str] = []

    def flaky_invoker(bot: Any, window_name: str, trade_date: str, prompt: str) -> dict:
        calls.append(bot.bot_id)
        if bot.bot_id in fail_bots:
            raise TimeoutError("simulated bot timeout")
        return {"ok": True}

    res1 = run_bot_window("intraday_1030", shadow_db, trade_date="2026-12-14", invoker=flaky_invoker)
    assert res1["ok"] is False
    assert res1["failed"] == ["A3"]
    assert len(res1["invoked"]) == 9
    assert "TimeoutError" in res1["results"]["A3"]["error"]

    fail_bots.clear()
    calls.clear()
    res2 = run_bot_window("intraday_1030", shadow_db, trade_date="2026-12-14", invoker=flaky_invoker)
    assert res2["ok"] is True
    assert calls == ["A3"]
    assert res2["invoked"] == ["A3"]
    assert len(res2["skipped"]) == 9


def test_dry_run_prompts_and_no_completion(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    calls: List[str] = []

    dry_res = run_bot_window(
        "postclose_1515",
        shadow_db,
        trade_date="2026-12-14",
        dry_run=True,
        invoker=lambda b, w, d, p: calls.append(b.bot_id),
    )
    assert dry_res["ok"] is True
    assert dry_res["dry_run"] is True
    assert calls == []
    assert set(dry_res["planned_prompts"].keys()) == set(ALL_BOT_IDS)
    assert "mcp-trader" in dry_res["planned_prompts"]["A1"]
    assert "mcp-refiner" in dry_res["planned_prompts"]["S1"]


@pytest.mark.parametrize("bot_id", ["A1", "B2", "S1"])
def test_build_bot_prompt_disables_orchestration_reply_for_headless_scheduler(
    tmp_path: Path, bot_id: str
) -> None:
    prompt = build_bot_prompt(BOT_BY_ID[bot_id], "postclose_1515", "2026-12-16", tmp_path / "shadow.db")
    assert "Do NOT call `orca orchestration reply`" in prompt
    assert "term_tapelock_scheduler" in prompt
    assert "no reply mailbox" in prompt
    assert "current chat" in prompt


def test_list_bot_schedule_status_transitions(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    before = list_bot_schedule_status(shadow_db, trade_date="2026-12-14")
    assert before["windows"]["postclose_1515"]["A1"]["status"] == "PENDING"
    assert before["windows"]["postclose_1515"]["S1"]["status"] == "PENDING"

    real_res = run_bot_window(
        "postclose_1515",
        shadow_db,
        trade_date="2026-12-14",
        invoker=lambda b, w, d, p: {"ok": True},
    )
    assert real_res["ok"] is True
    assert len(real_res["invoked"]) == 11
    after = list_bot_schedule_status(shadow_db, trade_date="2026-12-14")
    assert after["windows"]["postclose_1515"]["S1"]["status"] == "COMPLETED"
    assert after["windows"]["morning_0820"]["A1"]["status"] == "PENDING"


def test_non_trading_day_skip_and_override(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    calls: List[str] = []

    res_skip = run_bot_window(
        "morning_0820",
        shadow_db,
        trade_date="2026-12-13",
        invoker=lambda b, w, d, p: calls.append(b.bot_id),
    )
    assert res_skip["ok"] is True and res_skip["skipped_non_trading_day"] is True and calls == []

    res_override = run_bot_window(
        "morning_0820",
        shadow_db,
        trade_date="2026-12-13",
        allow_non_trading_day=True,
        bot_ids=["A1"],
        invoker=lambda b, w, d, p: calls.append(b.bot_id) or {"ok": True},
    )
    assert res_override["ok"] is True and calls == ["A1"]


def _assert_new_chat_cmd(cmd: List[str], expected_subject: str) -> None:
    assert cmd[:6] == ["orca", "orchestration", "send", "--to", "bot:AShare-A1", "--type"]
    assert "handoff" in cmd
    assert "--body-file" in cmd
    assert cmd[cmd.index("--chat") + 1] == "new"
    assert cmd[cmd.index("--subject") + 1] == expected_subject


def test_default_orca_invoker_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORCA_TERMINAL_HANDLE", "term_test_123")
    fake_proc = subprocess.CompletedProcess(
        args=["orca"],
        returncode=0,
        stdout=json.dumps({"ok": True, "result": {"messageId": "msg_123", "chatId": "chat-live-new"}}),
        stderr="",
    )
    with mock.patch("tapelock.bot_runner.subprocess.run", return_value=fake_proc) as run_mock:
        res = default_orca_invoker(BOT_BY_ID["A1"], "morning_0820", "2026-12-14", "hello prompt")
    assert res["dispatched"] is True
    assert res["chat_mode"] == "new"
    assert res["chat_id"] == "chat-live-new"
    assert "sender_handle" not in res
    cmd = run_mock.call_args.args[0]
    _assert_new_chat_cmd(cmd, "[TapeLock morning_0820] 2026-12-14 A1")
    assert "--from" not in cmd
    assert run_mock.call_args.kwargs["input"] == "hello prompt"


def test_default_orca_invoker_headless_without_terminal_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORCA_TERMINAL_HANDLE", raising=False)
    send_payload = {"ok": True, "result": {"messageId": "msg_456", "chat": {"id": "chat-fresh-456"}}}
    fake_proc = subprocess.CompletedProcess(args=["orca"], returncode=0, stdout=json.dumps(send_payload), stderr="")
    with mock.patch("tapelock.bot_runner.subprocess.run", return_value=fake_proc) as run_mock:
        res = default_orca_invoker(BOT_BY_ID["A1"], "postclose_1515", "2026-12-14", "hello headless")
    assert res["dispatched"] is True
    assert res["chat_mode"] == "new"
    assert res["chat_id"] == "chat-fresh-456"
    assert res["sender_handle"] == "term_tapelock_scheduler"
    cmd = run_mock.call_args.args[0]
    _assert_new_chat_cmd(cmd, "[TapeLock postclose_1515] 2026-12-14 A1")
    assert cmd[-2:] == ["--from", "term_tapelock_scheduler"]
    assert run_mock.call_args.kwargs["input"] == "hello headless"


def _fetch_bot_run_row(shadow_db: Path, bot_id: str) -> tuple[str, str, dict[str, Any]]:
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        row = conn.execute(
            "SELECT status, error, response_json FROM bot_window_runs WHERE trade_date='2026-12-14' AND bot_id=?",
            (bot_id,),
        ).fetchone()
    return str(row[0]), str(row[1]), json.loads(row[2])


def test_run_bot_window_headless_records_chat_id_and_handles_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORCA_TERMINAL_HANDLE", raising=False)
    shadow_db = tmp_path / "shadow.db"
    ok_proc = subprocess.CompletedProcess(
        args=["orca"], returncode=0, stdout=json.dumps({"ok": True, "result": {"messageId": "msg_1", "chat_id": "chat-a1-win"}}), stderr=""
    )
    err_proc = subprocess.CompletedProcess(args=["orca"], returncode=1, stdout="", stderr="error: runtime_error: bot offline")
    with mock.patch("tapelock.bot_runner.subprocess.run", side_effect=[ok_proc, err_proc]):
        res = run_bot_window("morning_0820", shadow_db, trade_date="2026-12-14", bot_ids=["A1", "A2"], allow_non_trading_day=True)
    assert res["ok"] is False
    assert res["invoked"] == ["A1"]
    assert res["failed"] == ["A2"]
    s1, _, resp1 = _fetch_bot_run_row(shadow_db, "A1")
    s2, err2, _ = _fetch_bot_run_row(shadow_db, "A2")
    assert s1 == "COMPLETED"
    assert resp1["chat_id"] == "chat-a1-win"
    assert s2 == "FAILED"
    assert "bot offline" in err2


def test_cutover_ps1_task_names() -> None:
    assert CUTOVER_SCRIPT.exists()
    text = CUTOVER_SCRIPT.read_text(encoding="utf-8")
    assert "launch_hidden.vbs" in text
    assert "wscript.exe" in text
    assert "--target-db" in text
    for name in (
        "TapeLock_Bots_Morning_0820",
        "TapeLock_Bots_Intraday_1030",
        "TapeLock_Bots_Intraday_1330",
        "TapeLock_Bots_Postclose_1515",
        "TapeLock_Dashboard_Server",
        "AShareSimScheduler",
        "AShareSim_Dashboard_Server",
        "AShareSim_Scheduler_Watchdog",
    ):
        assert name in text


def test_cutover_ps1_uses_wscript_not_powershell_command() -> None:
    text = CUTOVER_SCRIPT.read_text(encoding="utf-8")
    exec_commands = re.findall(r"<Command>(.*?)</Command>", text, flags=re.IGNORECASE | re.DOTALL)
    assert len(exec_commands) >= 1
    for cmd_expr in exec_commands:
        assert "powershell" not in cmd_expr.lower()
        assert "wscript" in cmd_expr.lower()


def test_cutover_ps1_syntax_and_dry_run() -> None:
    syntax_cmd = (
        "$errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{CUTOVER_SCRIPT}', [ref]$null, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_ }; exit 1 }"
    )
    syntax = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", syntax_cmd], capture_output=True, text=True, encoding="utf-8")
    assert syntax.returncode == 0, syntax.stderr

    dry_cutover = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(CUTOVER_SCRIPT), "-DryRun"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert dry_cutover.returncode == 0, dry_cutover.stderr
    assert "[DRY-RUN]" in dry_cutover.stdout and "TapeLock_Bots_Morning_0820" in dry_cutover.stdout

    dry_rollback = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(CUTOVER_SCRIPT), "-Rollback", "-DryRun"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert dry_rollback.returncode == 0, dry_rollback.stderr
    assert "[DRY-RUN] Enable scheduled task: AShareSimScheduler" in dry_rollback.stdout


def test_cli_bots_exits_nonzero_on_dispatch_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tapelock.cli import main as cli_main

    shadow_db = tmp_path / "shadow.db"
    monkeypatch.setattr(
        "tapelock.bot_runner.run_bot_window",
        lambda **_kw: {"ok": False, "failed": ["tech_a"], "invoked": [], "skipped": []},
    )
    rc = cli_main(["bots", "--window", "morning_0820", "--shadow-db", str(shadow_db), "--trade-date", "2025-01-10"])
    assert rc == 1


def test_cutover_ps1_orders_tasks_before_legacy_disable_and_uses_sqlite_backup() -> None:
    ps1_text = (Path(__file__).resolve().parents[1] / "scripts" / "cutover_from_ashare_sim.ps1").read_text(encoding="utf-8")
    idx_reg = ps1_text.index("Register-ScheduledTask")
    idx_disable = ps1_text.index("Set-ScheduledTaskState -TaskName $legacyName -State 'Disable'")
    idx_migrate = ps1_text.index("tapelock.cli")
    idx_backup = ps1_text.index("src.backup(dst)")
    # Wave 7A (Bug #16): shadow.db must be backed up BEFORE `tapelock migrate` rewrites it.
    assert idx_reg < idx_disable < idx_backup < idx_migrate
    assert "Unregister-ScheduledTask" in ps1_text


@pytest.mark.parametrize("fail_mode", ["stop_task", "disable_task", "stop_process"])
def test_cutover_ps1_aborts_before_migrate_on_task_or_process_stop_failure(tmp_path: Path, fail_mode: str) -> None:
    log_file = tmp_path / f"events_{fail_mode}.log"
    src_db = tmp_path / "src.db"
    src_db.write_text("dummy", encoding="utf-8")
    shadow_db = tmp_path / "shadow.db"
    backup_dir = tmp_path / "backups"

    script_posix = str(CUTOVER_SCRIPT).replace("'", "''")
    log_posix = str(log_file).replace("'", "''")
    src_posix = str(src_db).replace("'", "''")
    sh_posix = str(shadow_db).replace("'", "''")
    bk_posix = str(backup_dir).replace("'", "''")

    ps_harness = f"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$log = '{log_posix}'
function Register-ScheduledTask {{ param($TaskName, $Xml, [switch]$Force) Add-Content $log "REG:$TaskName" }}
function Unregister-ScheduledTask {{ param($TaskName, [switch]$Confirm) Add-Content $log "UNREG:$TaskName" }}
function Get-ScheduledTask {{ param($TaskName) return @{{ TaskName = $TaskName }} }}
function Enable-ScheduledTask {{ param($TaskName) Add-Content $log "ENABLE:$TaskName" }}
function Stop-ScheduledTask {{
    param($TaskName)
    if ('{fail_mode}' -eq 'stop_task') {{ throw "injected Stop-ScheduledTask failure for $TaskName" }}
    Add-Content $log "STOP_TASK:$TaskName"
}}
function Disable-ScheduledTask {{
    param($TaskName)
    if ('{fail_mode}' -eq 'disable_task') {{ throw "injected Disable-ScheduledTask failure for $TaskName" }}
    Add-Content $log "DISABLE_TASK:$TaskName"
}}
function Get-CimInstance {{
    param($ClassName)
    return @([PSCustomObject]@{{ Name = 'python.exe'; CommandLine = 'D:\\Orca\\ashare_sim\\run.py'; ProcessId = 99999 }})
}}
function Stop-Process {{
    param($Id, [switch]$Force)
    if ('{fail_mode}' -eq 'stop_process') {{ throw "injected Stop-Process failure for $Id" }}
    Add-Content $log "STOP_PROC:$Id"
}}
& '{script_posix}' -SourceDb '{src_posix}' -ShadowDb '{sh_posix}' -BackupDir '{bk_posix}'
"""
    proc = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps_harness],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode != 0
    assert "Run final migration" not in proc.stdout
    events = log_file.read_text(encoding="utf-8").splitlines()
    assert any(e.startswith("REG:TapeLock_") for e in events)
    assert any(e.startswith("UNREG:TapeLock_") for e in events)
    if fail_mode == "stop_process":
        assert any(e.startswith("ENABLE:AShareSim") for e in events)


@pytest.mark.parametrize(
    "get_task_body",
    [
        'Write-Error "Access is denied" -Category PermissionDenied; return $null',
        'Write-Error "Access denied while resolving prior diagnostic: No MSFT_ScheduledTask objects found" -Category PermissionDenied; return $null',
        'throw [System.UnauthorizedAccessException]::new("Access is denied")',
    ],
)
def test_cutover_ps1_aborts_and_rolls_back_on_get_scheduled_task_permission_error(
    tmp_path: Path, get_task_body: str,
) -> None:
    log_file = tmp_path / "perm_events.log"
    src_db = tmp_path / "src.db"
    src_db.write_text("dummy", encoding="utf-8")
    shadow_db = tmp_path / "shadow.db"
    backup_dir = tmp_path / "backups"

    script_posix = str(CUTOVER_SCRIPT).replace("'", "''")
    log_posix = str(log_file).replace("'", "''")
    src_posix = str(src_db).replace("'", "''")
    sh_posix = str(shadow_db).replace("'", "''")
    bk_posix = str(backup_dir).replace("'", "''")

    ps_harness = f"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$log = '{log_posix}'
function Register-ScheduledTask {{ param($TaskName, $Xml, [switch]$Force) Add-Content $log "REG:$TaskName" }}
function Unregister-ScheduledTask {{ param($TaskName, [switch]$Confirm) Add-Content $log "UNREG:$TaskName" }}
function Get-ScheduledTask {{ param($TaskName) {get_task_body} }}
function Stop-ScheduledTask {{ param($TaskName) Add-Content $log "STOP:$TaskName" }}
function Disable-ScheduledTask {{ param($TaskName) Add-Content $log "DISABLE:$TaskName" }}
function Enable-ScheduledTask {{ param($TaskName) Add-Content $log "ENABLE:$TaskName" }}
& '{script_posix}' -SourceDb '{src_posix}' -ShadowDb '{sh_posix}' -BackupDir '{bk_posix}'
"""
    proc = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps_harness],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode != 0
    assert "Run final migration" not in proc.stdout
    events = log_file.read_text(encoding="utf-8").splitlines()
    reg_tasks = [e for e in events if e.startswith("REG:TapeLock_")]
    unreg_tasks = [e for e in events if e.startswith("UNREG:TapeLock_")]
    assert len(reg_tasks) == 5
    assert len(unreg_tasks) == 5
