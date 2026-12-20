"""Regression tests for Scope C: scheduler, publish, dashboard, intel, and PowerShell scripts."""

from __future__ import annotations

import concurrent.futures
from contextlib import closing
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
import types
from urllib.request import urlopen

import duckdb
import pytest

from tapelock import dashboard, intel, publish, scheduler
from tapelock.shadow import LiveQuote, ShadowLedger

BJT = timezone(timedelta(hours=8))
REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Scheduler DuckDB column mismatches
# ---------------------------------------------------------------------------


def test_dim_calendar_flag_supports_calendar_date_and_trade_date(tmp_path: Path) -> None:
    lake_cal = tmp_path / "lake_cal"
    lake_cal.mkdir()
    con = duckdb.connect(str(lake_cal / "ashare_lake.duckdb"))
    try:
        con.execute("CREATE TABLE dim_calendar (calendar_date DATE, is_trading_day INTEGER)")
        con.execute("INSERT INTO dim_calendar VALUES ('2026-12-14', 1), ('2026-12-15', 0)")
    finally:
        con.close()

    assert scheduler._query_dim_calendar_flag("2026-12-14", lake_cal) is True
    assert scheduler._query_dim_calendar_flag("2026-12-15", lake_cal) is False
    assert scheduler.is_ashare_trading_day("2026-12-15", lake_dir=lake_cal) is False

    # Fallback to legacy trade_date column in parquet
    lake_legacy = tmp_path / "lake_legacy"
    lake_legacy.mkdir()
    con2 = duckdb.connect(":memory:")
    try:
        pq = (lake_legacy / "dim_calendar.parquet").resolve().as_posix()
        con2.execute(f"COPY (SELECT DATE '2026-12-14' AS trade_date, 1 AS is_trading_day) TO '{pq}' (FORMAT PARQUET)")
    finally:
        con2.close()

    assert scheduler._query_dim_calendar_flag("2026-12-14", lake_legacy) is True


def test_load_overnight_events_handles_missing_optional_columns(tmp_path: Path) -> None:
    lake_dir = tmp_path / "lake"
    lake_dir.mkdir()
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"))
    try:
        # Matches the live schema from the 08:55:14 Binder Error: no event_type/direction/magnitude/first_seen_ts
        con.execute(
            "CREATE TABLE fact_cninfo_events "
            "(code VARCHAR, ann_date DATE, effective_trade_date DATE, adjunct_url VARCHAR, title VARCHAR)"
        )
        con.execute(
            "INSERT INTO fact_cninfo_events VALUES "
            "('600519.SH', '2026-12-10', '2026-12-11', 'http://example.com/1.pdf', '关于回购股份的公告')"
        )
    finally:
        con.close()

    cfg = scheduler.SchedulerConfig(
        lake_dir=lake_dir,
        shadow_db=tmp_path / "shadow.db",
        ledger_db=tmp_path / "ledger.db",
        output_dir=tmp_path / "cards",
        snapshot_dir=tmp_path / "snaps",
        dashboard_output=tmp_path / "dashboard.html",
        dry_run=True,
    )
    sched = scheduler.DailyScheduler(cfg)
    events = sched._load_overnight_events("2026-12-11")
    assert len(events) == 1
    assert events[0]["code"] == "600519.SH"
    assert events[0]["event_type"] == ""
    assert events[0]["direction"] == 0.0
    assert events[0]["magnitude"] == 0.0
    assert events[0]["effective_trade_date"] == "2026-12-11"
    assert events[0]["title"] == "关于回购股份的公告"


# ---------------------------------------------------------------------------
# 2. Scheduler intraday quote persistence & run_loop resilience
# ---------------------------------------------------------------------------


def _make_quote(sym: str, price: str, dt: str, *, suspended: bool = False) -> LiveQuote:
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
        is_suspended=suspended,
        is_st=False,
        beijing_ts=f"{dt}T10:00:00+08:00",
        trade_date=dt,
    )


def _build_quote_test_scheduler(
    tmp_path: Path, shadow_db: Path, now_dt: datetime, quotes: dict
) -> scheduler.DailyScheduler:
    cfg = scheduler.SchedulerConfig(
        lake_dir=tmp_path / "lake",
        shadow_db=shadow_db,
        ledger_db=tmp_path / "ledger.db",
        output_dir=tmp_path / "cards",
        snapshot_dir=tmp_path / "snaps",
        dashboard_output=tmp_path / "dashboard.html",
        watchlist_symbols=("sh.600519", "sz.000001", "sh.600036"),
        dry_run=False,
        now_fn=lambda: now_dt,
        quote_fetcher=lambda syms: quotes,
        cctv_fetcher=lambda *args: [],
        macro_fetcher=lambda *args: [],
        indices_fetcher=lambda *args: {},
        breadth_fetcher=lambda *args: [],
        publish_enabled=False,
    )
    return scheduler.DailyScheduler(cfg)


def _read_last_closes(ledger: ShadowLedger) -> dict[str, tuple[str, str]]:
    with closing(ledger._connect()) as conn:
        return {
            r["symbol"]: (r["close_price"], r["trade_date"])
            for r in conn.execute("SELECT symbol, close_price, trade_date FROM shadow_last_closes").fetchall()
        }


def test_intraday_quotes_persisted_and_never_clobber_newer_eod(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ledger = ShadowLedger(shadow_db)
    with closing(ledger._connect(immediate=True)) as conn:
        with conn:
            conn.executemany(
                "INSERT INTO shadow_last_closes (symbol, close_price, trade_date) VALUES (?, ?, ?)",
                [("sh.600519", "1500.00", "2026-12-11"), ("sz.000001", "12.50", "2026-12-15")],
            )

    quotes = {
        "sh.600519": _make_quote("sh.600519", "1525.50", "2026-12-14"),
        "sz.000001": _make_quote("sz.000001", "11.00", "2026-12-14"),
        "sh.600036": _make_quote("sh.600036", "35.00", "2026-12-14", suspended=True),
    }
    now_dt = datetime(2026, 12, 14, 10, 15, 0, tzinfo=BJT)
    sched = _build_quote_test_scheduler(tmp_path, shadow_db, now_dt, quotes)

    res1 = sched._run_intel_refresh_window("midday_1131", "2026-12-14", fetch_quotes=True)
    assert res1["quotes_count"] == 3
    rows = _read_last_closes(ledger)
    assert rows["sh.600519"] == ("1525.50", "2026-12-14")
    assert rows["sz.000001"] == ("12.50", "2026-12-15")
    assert "sh.600036" not in rows

    quotes["sh.600519"] = _make_quote("sh.600519", "1530.00", "2026-12-14")
    res2 = sched._maybe_intraday_rt_refresh("2026-12-14", "10:20:00", now_dt.timestamp() + 1000)
    assert res2 is not None and res2["quotes_count"] == 3
    assert _read_last_closes(ledger)["sh.600519"] == ("1530.00", "2026-12-14")


def test_run_loop_catches_transient_tick_error(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = scheduler.SchedulerConfig(
        lake_dir=tmp_path / "lake",
        shadow_db=tmp_path / "shadow.db",
        ledger_db=tmp_path / "ledger.db",
        output_dir=tmp_path / "cards",
        snapshot_dir=tmp_path / "snaps",
        dashboard_output=tmp_path / "dashboard.html",
        dry_run=True,
        sleep_fn=lambda _: None,
    )
    sched = scheduler.DailyScheduler(cfg)
    calls = {"n": 0}

    def flaky_tick() -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient network failure")
        return {"trade_date": "2026-12-14", "executed": []}

    sched.run_tick = flaky_tick  # type: ignore[method-assign]
    with caplog.at_level("ERROR"):
        ticks = sched.run_loop(interval_seconds=0.0, max_iterations=2)

    assert len(ticks) == 2
    assert "error" in ticks[0]
    assert ticks[1] == {"trade_date": "2026-12-14", "executed": []}
    assert "Scheduler tick failed" in caplog.text


# ---------------------------------------------------------------------------
# 3. Publish defaults & run_daily_tick.ps1
# ---------------------------------------------------------------------------


def test_publish_defaults_outside_worktree_and_tapelock_remote() -> None:
    validated = publish._validate_target_repo(publish.DEFAULT_REPO_DIR)
    assert not validated.is_relative_to(publish.REPO_ROOT.resolve())
    assert publish.DEFAULT_REMOTE_URL == "https://github.com/Wilson1030/TapeLock.git"
    assert publish.DEFAULT_BRANCH == "gh-pages"
    ps1 = (REPO_ROOT / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")
    assert "$pagesBranch = 'gh-pages'" in ps1


def test_publish_migrates_existing_main_checkout_to_gh_pages(tmp_path: Path) -> None:
    import subprocess

    remote = tmp_path / "remote.git"
    repo = tmp_path / "gh_pages_repo"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)

    # First publish on legacy 'main' branch
    html_v1 = tmp_path / "v1.html"
    html_v1.write_text("<html>v1</html>", encoding="utf-8")
    res_main = publish.publish_to_github_pages(
        html_v1, repo_dir=repo, remote_url=remote.as_posix(), branch="main", min_interval_sec=0
    )
    assert res_main["ok"] is True

    # Subsequent publish on 'gh-pages' in the same existing repo dir migrates cleanly
    html_v2 = tmp_path / "v2.html"
    html_v2.write_text("<html>v2</html>", encoding="utf-8")
    res_pages = publish.publish_to_github_pages(
        html_v2, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )
    assert res_pages["ok"] is True
    cur_branch = subprocess.check_output(["git", "-C", str(repo), "symbolic-ref", "--short", "HEAD"], text=True).strip()
    assert cur_branch == "gh-pages"
    remote_html = subprocess.check_output(["git", "-C", str(remote), "show", "gh-pages:index.html"], text=True)
    assert remote_html == "<html>v2</html>"


def test_publish_single_branch_main_repo_creates_and_amends_gh_pages(tmp_path: Path) -> None:
    import subprocess

    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    repo = tmp_path / "gh_pages_repo"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(seed)], check=True)
    subprocess.run(["git", "-C", str(seed), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(seed), "config", "user.email", "test@example.com"], check=True)
    (seed / "README.md").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(seed), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(seed), "commit", "-q", "-m", "init main"], check=True)
    subprocess.run(["git", "-C", str(seed), "push", "-q", "origin", "main"], check=True)

    # Match the production cache's single-branch main clone.
    subprocess.run(["git", "clone", "-q", "--single-branch", "--branch", "main", str(remote), str(repo)], check=True)
    fetch_cfg = subprocess.check_output(["git", "-C", str(repo), "config", "--get-all", "remote.origin.fetch"], text=True).strip()
    assert fetch_cfg == "+refs/heads/main:refs/remotes/origin/main"

    # 1st publish: remote gh-pages does not exist yet -> push -u origin gh-pages
    html_v1 = tmp_path / "v1.html"
    html_v1.write_text("<html>v1</html>", encoding="utf-8")
    res1 = publish.publish_to_github_pages(
        html_v1, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )
    assert res1["ok"] is True, res1  # CHANGED
    assert subprocess.check_output(["git", "-C", str(remote), "show", "gh-pages:index.html"], text=True) == "<html>v1</html>"

    # 2nd publish (amend): fetches +refs/heads/gh-pages:refs/remotes/origin/gh-pages and pushes with --force-with-lease
    html_v2 = tmp_path / "v2.html"
    html_v2.write_text("<html>v2</html>", encoding="utf-8")
    res2 = publish.publish_to_github_pages(
        html_v2, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )
    assert res2["ok"] is True, res2  # CHANGED
    assert subprocess.check_output(["git", "-C", str(remote), "show", "gh-pages:index.html"], text=True) == "<html>v2</html>"

    # Leave the cache's tracking ref stale by publishing from another checkout.  # CHANGED
    assert publish.publish_to_github_pages(  # CHANGED
        html_v1, repo_dir=tmp_path / "other_pages", remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )["ok"] is True

    # 3rd publish must refresh origin/gh-pages despite the existing tracking ref.  # CHANGED
    html_v3 = tmp_path / "v3.html"
    html_v3.write_text("<html>v3</html>", encoding="utf-8")
    res3 = publish.publish_to_github_pages(
        html_v3, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )
    assert res3["ok"] is True, res3  # CHANGED
    assert subprocess.check_output(["git", "-C", str(remote), "show", "gh-pages:index.html"], text=True) == "<html>v3</html>"


@pytest.mark.parametrize("diverged", [False, True], ids=["remote-only", "diverged-local"])  # CHANGED
def test_publish_single_branch_main_repo_uses_existing_gh_pages(tmp_path: Path, diverged: bool) -> None:  # CHANGED
    import subprocess

    remote = tmp_path / "remote.git"
    other = tmp_path / "other_publisher"
    repo = tmp_path / "gh_pages_repo"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True)
    subprocess.run(["git", "-C", str(other), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(other), "config", "user.email", "test@example.com"], check=True)
    (other / "README.md").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(other), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(other), "commit", "-q", "-m", "init main"], check=True)
    subprocess.run(["git", "-C", str(other), "push", "-q", "origin", "main"], check=True)

    # Create remote gh-pages from another publisher
    html_remote = tmp_path / "remote.html"
    html_remote.write_text("<html>remote-v1</html>", encoding="utf-8")
    assert publish.publish_to_github_pages(
        html_remote, repo_dir=tmp_path / "seed_pages", remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )["ok"] is True

    # Both fixtures start without origin/gh-pages.  # CHANGED
    subprocess.run(["git", "clone", "-q", "--single-branch", "--branch", "main", str(remote), str(repo)], check=True)
    if diverged:  # CHANGED
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--orphan", "gh-pages"], check=True)
        (repo / "index.html").write_text("<html>stale-local</html>", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "index.html"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "stale local"], check=True)

    html_new = tmp_path / "new.html"
    html_new.write_text("<html>2026-12-15</html>", encoding="utf-8")
    res = publish.publish_to_github_pages(
        html_new, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0
    )
    assert res["ok"] is True, res  # CHANGED
    assert subprocess.check_output(["git", "-C", str(remote), "show", "gh-pages:index.html"], text=True) == "<html>2026-12-15</html>"
    assert subprocess.check_output(["git", "-C", str(remote), "show", "main:README.md"], text=True) == "seed\n"  # CHANGED


def test_run_daily_tick_ps1_serializes_publish_and_defers_cache_migration() -> None:  # CHANGED
    ps1 = (REPO_ROOT / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")

    # tick and eod-promotion must NOT pass $publishArgs to schedule (avoids double-publish outside mutex)
    tick_block = re.search(r"'tick'\s*\{(?P<body>.*?)\n        \}", ps1, re.DOTALL)
    eod_block = re.search(r"'eod-promotion'\s*\{(?P<body>.*?)\n        \}", ps1, re.DOTALL)
    assert tick_block and eod_block
    assert "$publishArgs" not in tick_block.group("body")
    assert "$publishArgs" not in eod_block.group("body")

    # Legacy migration was retired. The publisher handles switching the Pages cache branch.  # CHANGED
    assert "'migrate'" not in tick_block.group("body")  # CHANGED
    sync_block = ps1.split("function Sync-PagesRepo {", 1)[1].split("function Publish-Dashboard", 1)[0]  # CHANGED
    assert re.search(r"\$branch -ne \$pagesBranch\) \{[^\n]*\n\s+return\b", sync_block)  # CHANGED
    assert '"+refs/heads/${pagesBranch}:refs/remotes/origin/${pagesBranch}"' in sync_block  # CHANGED
    assert sync_block.count("fetch origin $fetchRefspec") == 2  # CHANGED

    # Sync-PagesRepo only called inside Publish-Dashboard (which holds $publishMutex) or cctv-evening ($publishMutex)
    assert len(re.findall(r"Sync-PagesRepo", ps1)) == 3  # 1 def + Publish-Dashboard + cctv-evening


# ---------------------------------------------------------------------------
# 4. install_windows_scheduler.ps1 static checks
# ---------------------------------------------------------------------------


def test_install_windows_scheduler_ps1_triggers_and_hidden_launcher() -> None:
    ps1 = (REPO_ROOT / "scripts" / "install_windows_scheduler.ps1").read_text(encoding="utf-8")

    # Must launch through wscript.exe + launch_hidden.vbs, never direct powershell.exe in <Exec><Command>
    assert "launch_hidden.vbs" in ps1
    assert "<Command>$([Security.SecurityElement]::Escape($wscript))</Command>" in ps1
    assert "<Command>$([Security.SecurityElement]::Escape($powershell))" not in ps1

    # open_0930 coverage (09:31 weekdays), weekend triggers (11:30, 18:30), and eod-promotion retry (20:45)
    assert "'09:31'" in ps1
    assert "$weekends" in ps1
    assert "<Saturday/><Sunday/>" in ps1
    assert "'11:30'" in ps1
    assert "'18:30'" in ps1
    assert "'20:45'" in ps1


# ---------------------------------------------------------------------------
# 5. Dashboard & Intel hardening
# ---------------------------------------------------------------------------


def test_dashboard_phase_and_trigger_respect_statutory_holidays() -> None:
    # 2026-10-01 is Thursday (National Day holiday)
    holiday_morning = datetime(2026, 10, 1, 10, 0, 0, tzinfo=BJT)
    assert dashboard.compute_beijing_market_phase(holiday_morning) == "已收盘"
    assert dashboard.compute_next_trigger_window_zh(holiday_morning) == "下个交易日 14:40"

    # 2026-12-14 is Monday (normal trading day)
    workday_morning = datetime(2026, 12, 14, 10, 0, 0, tzinfo=BJT)
    assert dashboard.compute_beijing_market_phase(workday_morning) == "交易中"
    assert dashboard.compute_next_trigger_window_zh(workday_morning) == "当前交易日 14:40"


def test_serve_dashboard_version_json_matches_pages_schema() -> None:
    state = dashboard.DashboardState(
        generated_at="2026-12-14T10:00:00+08:00",
        trade_date="2026-12-14",
        market_phase="交易中",
    )
    cfg = dashboard.DashboardConfig()
    cfg.snapshot = lambda: state  # type: ignore[method-assign]
    server = dashboard._create_dashboard_server("127.0.0.1", 0, cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(f"{url}/version.json", timeout=5) as resp:
            ver = json.loads(resp.read().decode("utf-8"))
        with urlopen(f"{url}/index.html", timeout=5) as resp:
            html_bytes = resp.read()
        assert ver["sha256"] == hashlib.sha256(html_bytes).hexdigest()
        assert ver["generated_at"] == "2026-12-14T10:00:00+08:00"
        assert "revision" in ver and len(ver["revision"]) == 64
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_ro_connections_omit_immutable_and_see_checkpointed_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "intel.db"
    conn_rw = sqlite3.connect(str(db_path))
    conn_rw.execute("PRAGMA journal_mode=WAL;")
    conn_rw.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
    conn_rw.execute("INSERT INTO items VALUES (1, 'v1')")
    conn_rw.commit()
    # Force a clean WAL checkpoint & close so no -wal/-shm sidecars remain
    conn_rw.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn_rw.close()

    ro_dash = dashboard._connect_sqlite_ro(db_path)
    ro_intel = intel._connect_ro(db_path)
    assert ro_dash is not None and ro_intel is not None
    try:
        # Concurrent write after ro connections opened without sidecars
        w = sqlite3.connect(str(db_path))
        w.execute("INSERT INTO items VALUES (2, 'v2')")
        w.commit()
        w.close()

        assert ro_dash.execute("SELECT val FROM items WHERE id=2").fetchone()["val"] == "v2"
        assert ro_intel.execute("SELECT val FROM items WHERE id=2").fetchone()["val"] == "v2"
    finally:
        ro_dash.close()
        ro_intel.close()


def test_fetch_akshare_tx_rows_enforces_bounded_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()

    def slow_spot_tx():
        gate.wait(timeout=5.0)
        return None

    fake_ak = types.SimpleNamespace(stock_zh_a_spot_tx=slow_spot_tx)
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)

    t0 = time.monotonic()
    with pytest.raises(concurrent.futures.TimeoutError):
        intel._fetch_akshare_tx_rows(timeout=0.15)
    elapsed = time.monotonic() - t0
    gate.set()
    assert elapsed < 1.5

    # collect_market_breadth catches the timeout and returns fallback dict promptly
    gate.clear()
    t1 = time.monotonic()
    breadth = intel.collect_market_breadth("2026-12-14", timeout=0.15)
    elapsed2 = time.monotonic() - t1
    gate.set()
    assert breadth["total"] == 0
    assert elapsed2 < 1.5
