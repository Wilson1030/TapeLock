"""Focused regressions for CCTV acquisition status, evening retries, version.json publication, and browser auto-refresh."""

from __future__ import annotations

import json
from hashlib import sha256  # CHANGED
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # CHANGED
import re  # CHANGED
import subprocess
from threading import Thread  # CHANGED
from datetime import datetime
from pathlib import Path
from time import perf_counter  # CHANGED
from types import SimpleNamespace  # CHANGED
from typing import Dict, List
from urllib.parse import urlsplit  # CHANGED

import pytest  # CHANGED

from tapelock import intel, publish  # CHANGED
from tapelock.dashboard import DashboardState, _cctv_revision, build_dashboard_html, load_dashboard_state  # CHANGED
from tapelock.intel import IntelStore, collect_cctv_briefing_with_status, load_intel_snapshot
from tapelock.publish import publish_to_github_pages
from tapelock.scheduler import BJT, DailyScheduler, SchedulerConfig
from tapelock.shadow import ShadowLedger, TrialLedger


def _collect_day(store: IntelStore, dt: str, cctv_fetcher) -> int:
    res = store.collect_all(
        dt,
        cctv_fetcher=cctv_fetcher,
        macro_fetcher=lambda *_: {},
        indices_fetcher=lambda *_: "",
        breadth_fetcher=lambda: [],
    )
    return res.news_briefing_count


def _raise_conn_err(_dt: str, _to: float):
    raise ConnectionError("TLS EOF")


def test_cctv_status_distinguishes_outage_from_empty() -> None:
    items_err, st_err, err_msg = collect_cctv_briefing_with_status("2026-12-08", fetcher=_raise_conn_err)
    assert (items_err, st_err) == ([], "error")
    assert "ConnectionError" in err_msg

    items_empty, st_empty, empty_err = collect_cctv_briefing_with_status("2026-12-08", fetcher=lambda *_: [])
    assert (items_empty, st_empty, empty_err) == ([], "empty", "")


def test_cctv_failed_day_index_is_retryable(monkeypatch) -> None:  # CHANGED
    def unavailable(*_args, **_kwargs):
        raise ConnectionError("day index unreachable")

    monkeypatch.setattr(intel.requests, "get", unavailable)
    items, status, error = collect_cctv_briefing_with_status("2026-12-08")
    assert (items, status) == ([], "error")
    assert "day index unreachable" in error


def test_cctv_bad_link_and_timeout_preserve_episode_fallback(monkeypatch) -> None:  # CHANGED
    date = "2026-12-08"
    clip = "https://tv.cctv.com/2026/12/08/VIDEclip.shtml"
    episode = '<a href="https://tv.cctv.com/2026/12/08/VIDEepisode.shtml">完整版 《新闻联播》20261208</a>'
    index = '<li><a href="https://&#91;bad">[视频] Broken</a></li>' + f'<li><a href="{clip}">[视频] Clip</a></li>'

    def fetch(url, **_kwargs):
        if url == clip:
            raise intel.requests.ReadTimeout("transcript timed out")
        return SimpleNamespace(status_code=200, content=(index + episode).encode())

    monkeypatch.setattr(intel.requests, "get", fetch)
    items, status, error = collect_cctv_briefing_with_status(date)
    assert (status, error, [item["title"] for item in items]) == ("ok", "", ["完整版 《新闻联播》20261208"])
    episode = ""
    items, status, error = collect_cctv_briefing_with_status(date)
    assert (items, status) == ([], "error")
    assert "ReadTimeout" in error


@pytest.mark.parametrize("clip_date,final_date", [("07", "07"), ("08", "07"), ("08", "08")])  # CHANGED
def test_cctv_uses_article_url_date_before_crediting_transcript(monkeypatch, clip_date, final_date) -> None:
    day_url = intel.CCTV_XWLB_DAY_URL.format(yyyymmdd="20261208")
    clip = f"https://tv.cctv.com/2026/12/{clip_date}/VIDEclip.shtml"
    episode = "https://tv.cctv.com/2026/12/08/VIDEepisode.shtml"
    html = f'<li><a href="{clip}">[视频] News without a date</a></li><a href="{episode}">《新闻联播》20261208</a>'
    requested = []

    def fetch(url, **_kwargs):
        requested.append(url)
        if url == day_url:
            return SimpleNamespace(status_code=200, content=html.encode())
        assert url == clip
        content = '<h3>News without a date</h3><div class="cnt_bd">Transcript</div>'
        final = f"https://tv.cctv.com/2026/12/{final_date}/VIDEclip.shtml"
        return SimpleNamespace(status_code=200, content=content.encode(), url=final)

    monkeypatch.setattr(intel.requests, "get", fetch)
    items, status, error = collect_cctv_briefing_with_status("2026-12-08")
    assert (status, error, len(items)) == ("ok", "", 1)
    assert requested == ([day_url] if clip_date == "07" else [day_url, clip])
    assert items[0]["published_at"] == "2026-12-08 19:00"
    assert items[0]["summary"] == ("Transcript" if final_date == "08" else "《新闻联播》20261208")


def test_cctv_outage_preserves_prior_data_and_records_status(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow.db"
    ShadowLedger(db_path).init_arena()
    store = IntelStore(db_path)

    assert _collect_day(
        store,
        "2026-12-07",
        lambda dt, _to: [{"title": "新闻联播：支持集成电路发展", "summary": "政策要点", "program": "xwlb", "date": dt}],
    ) == 1
    assert load_intel_snapshot(db_path, trade_date="2026-12-07")["cctv_status"]["status"] == "ok"

    assert _collect_day(store, "2026-12-08", _raise_conn_err) == 0
    snap_err = load_intel_snapshot(db_path, trade_date="2026-12-08")
    assert snap_err["cctv_status"]["status"] == "error"
    assert snap_err["cctv_status"]["last_success_date"] == "2026-12-07"
    assert "2026-12-07" in snap_err["news_by_date"]

    assert _collect_day(store, "2026-12-08", lambda *_: []) == 0
    snap_empty = load_intel_snapshot(db_path, trade_date="2026-12-08")
    assert (snap_empty["cctv_status"]["status"], snap_empty["cctv_status"]["error"]) == ("empty", "")


@pytest.mark.parametrize("status,fetcher", [("error", _raise_conn_err), ("empty", lambda *_: [])])  # CHANGED
def test_dashboard_keeps_cctv_history_without_acquisition_banner(tmp_path: Path, status, fetcher) -> None:  # CHANGED
    db_path = tmp_path / "shadow.db"
    ShadowLedger(db_path).init_arena()
    store = IntelStore(db_path)
    _collect_day(
        store,
        "2026-12-07",
        lambda dt, _to: [{"title": "新闻联播：支持集成电路发展", "summary": "政策要点", "program": "xwlb", "date": dt}],
    )
    before = load_dashboard_state(shadow_db=db_path, trade_date="2026-12-08")  # CHANGED
    store.collect_cctv("2026-12-08", fetcher=fetcher)  # CHANGED
    after = load_dashboard_state(shadow_db=db_path, trade_date="2026-12-08")  # CHANGED
    assert after.research["cctv_status"]["status"] == status  # CHANGED
    assert _cctv_revision(before) == _cctv_revision(after)  # CHANGED
    html_doc = build_dashboard_html(after)  # CHANGED
    assert 'id="cctv-status-banner"' not in html_doc  # CHANGED
    assert "未能采集 2026-12-08 新闻联播" not in html_doc  # CHANGED
    assert "最后成功日期 2026-12-07" not in html_doc  # CHANGED
    assert "央视源暂未返回" not in html_doc  # CHANGED
    assert "新闻联播：支持集成电路发展" in html_doc


def test_same_day_cctv_failure_preserves_briefing(tmp_path: Path) -> None:  # CHANGED
    db_path = tmp_path / "shadow.db"
    store = IntelStore(db_path)
    date = "2026-12-07"
    store.collect_cctv(date, fetcher=lambda *_: [{"title": "央视联播", "program": "xwlb", "date": date}])
    before = load_intel_snapshot(db_path, trade_date=date)
    assert store.collect_cctv(date, fetcher=_raise_conn_err) == 0
    after = load_intel_snapshot(db_path, trade_date=date)
    assert before["news_by_date"][date] == after["news_by_date"][date]
    assert after["cctv_status"]["status"] == "error"


def test_publish_extracts_generated_at_and_writes_version_json(tmp_path: Path) -> None:
    state = DashboardState(generated_at="2026-12-08T21:50:12+08:00", trade_date="2026-12-08", market_phase="晚间")
    html_path = tmp_path / "dashboard.html"
    html_path.write_text(build_dashboard_html(state), encoding="utf-8")
    html_path.with_name("version.json").write_text('{"generated_at":"stale","sha256":"stale"}', encoding="utf-8")  # CHANGED
    repo_dir = tmp_path / "pages_repo"

    def _mock_git(_dir: Path, args: List[str], _to: int) -> subprocess.CompletedProcess:
        code = 1 if args[:2] == ["rev-parse", "--verify"] else 0
        return subprocess.CompletedProcess(args, code, "", "")

    res = publish_to_github_pages(
        html_path, repo_dir=repo_dir, remote_url="https://github.com/example/repo.git", git_runner=_mock_git
    )
    assert res["ok"] is True
    ver = json.loads((repo_dir / "version.json").read_text(encoding="utf-8"))
    published = (repo_dir / "index.html").read_bytes()  # CHANGED
    embedded = re.search(rb'<meta name="tapelock-revision" content="([0-9a-f]{64})"', published)
    assert embedded is not None
    assert ver == {
        "sha256": sha256(published).hexdigest(),
        "generated_at": "2026-12-08T21:50:12+08:00",
        "revision": embedded[1].decode(),
    }
    updated = DashboardState(generated_at=state.generated_at, trade_date=state.trade_date, market_phase="收盘")
    assert ver["revision"] not in build_dashboard_html(updated)
    assert _cctv_revision(state) == _cctv_revision(updated)


def _build_evening_scheduler(tmp_path: Path, cctv_fetcher, pub_calls: List[bool]) -> DailyScheduler:
    shadow_db, ledger_db = tmp_path / "s.db", tmp_path / "l.db"
    ShadowLedger(shadow_db).init_arena()
    TrialLedger(ledger_db)
    return DailyScheduler(
        SchedulerConfig(
            shadow_db=shadow_db,
            ledger_db=ledger_db,
            lake_dir=tmp_path / "lake",
            snapshot_dir=tmp_path / "snaps",
            output_dir=tmp_path / "cards",
            dashboard_output=tmp_path / "dashboard.html",
            publish_enabled=True,
            publish_fn=lambda _p, force=False: pub_calls.append(force) or {"ok": True},
            now_fn=lambda: datetime(2026, 12, 8, 21, 30, tzinfo=BJT),
            cctv_fetcher=cctv_fetcher,
            macro_fetcher=lambda *_: {},
            indices_fetcher=lambda *_: "",
            breadth_fetcher=lambda: [],
        )
    )


def test_evening_retry_stays_retryable_on_failure_and_publishes_on_success(tmp_path: Path) -> None:
    pub_calls: List[bool] = []
    attempts = [0]

    def _cctv(dt: str, _to: float) -> List[Dict[str, str]]:
        attempts[0] += 1
        if attempts[0] == 1:
            raise ConnectionError("upstream down")
        return [{"title": "晚间新闻联播更新", "summary": "科技创新", "program": "xwlb", "date": dt}]

    sched = _build_evening_scheduler(tmp_path, _cctv, pub_calls)
    r1 = sched.run_step("cctv_evening", trade_date="2026-12-08")
    assert (r1["done"], r1["item_count"], pub_calls) == (False, 0, [False])
    assert load_intel_snapshot(sched.cfg.shadow_db, trade_date="2026-12-08")["cctv_status"]["status"] == "error"  # CHANGED
    assert "未能采集 2026-12-08 新闻联播" not in (tmp_path / "dashboard.html").read_text(encoding="utf-8")  # CHANGED

    r2 = sched.run_step("cctv_evening", trade_date="2026-12-08")
    assert (r2["done"], r2["item_count"], pub_calls) == (True, 1, [False, True])
    assert "晚间新闻联播更新" in (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert sched.run_step("cctv_evening", trade_date="2026-12-08").get("skipped_already_done") is True


def test_windows_scheduler_scripts_wire_cctv_evening_retries() -> None:
    root = Path(__file__).resolve().parent.parent
    install_ps1 = (root / "scripts" / "install_windows_scheduler.ps1").read_text(encoding="utf-8")
    tick_ps1 = (root / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")
    assert all(tok in install_ps1 for tok in ("TapeLock_CCTV_Evening", "cctv-evening", "21:30", "PT20M", "PT2H1M"))  # CHANGED
    assert "'cctv-evening'" in tick_ps1 and "'cctv_evening'" in tick_ps1


def test_evening_retries_failed_publication(tmp_path: Path) -> None:  # CHANGED
    def cctv(dt: str, _timeout: float) -> List[Dict[str, str]]:
        return [{"title": "晚间新闻联播更新", "program": "xwlb", "date": dt}]

    sched = _build_evening_scheduler(tmp_path, cctv, [])
    responses = iter(({"ok": False, "error": "push failed"}, {"ok": True}))
    sched.cfg.publish_fn = lambda *_args, **_kwargs: next(responses)
    first = sched.run_step("cctv_evening", trade_date="2026-12-08")
    assert (first["item_count"], first["done"]) == (1, False)
    second = sched.run_step("cctv_evening", trade_date="2026-12-08")
    assert (second["item_count"], second["done"]) == (1, True)


def test_evening_retries_real_publisher_lock_after_restart(tmp_path, monkeypatch) -> None:  # CHANGED
    repo, remote = tmp_path / "pages", tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", f"--initial-branch={publish.DEFAULT_BRANCH}", str(remote)], check=True)
    baseline = tmp_path / "old.html"
    baseline.write_text("<html>Earlier release</html>", encoding="utf-8")

    def publish_local(path, force=False):
        return publish_to_github_pages(path, repo, remote.as_posix(), force=force, min_interval_sec=0)

    def released_html():
        return subprocess.check_output(["git", "-C", str(remote), "show", f"{publish.DEFAULT_BRANCH}:index.html"])

    assert publish_local(baseline)["ok"]
    cfg = _build_evening_scheduler(
        tmp_path, lambda dt, _: [{"title": "CCTV update", "program": "xwlb", "date": dt}], []
    ).cfg
    cfg.publish_fn = publish_local
    acquire = publish._acquire_publish_lock
    monkeypatch.setattr(publish, "_acquire_publish_lock", lambda path: acquire(path, timeout_seconds=0.1))
    lock = acquire(tmp_path / "gh_pages_publish.lock")
    assert lock is not None
    try:
        result = DailyScheduler(cfg).run_step("cctv_evening", trade_date="2026-12-08")
        assert result["dashboard"]["publish"]["reason"] == "locked" and not result["done"]
        assert released_html() == baseline.read_bytes()
    finally:
        publish._release_publish_lock(lock)
    result = DailyScheduler(cfg).run_step("cctv_evening", trade_date="2026-12-08")
    assert result["done"] and b"CCTV update" in released_html()


def test_evening_reconciles_remote_after_done_write_fails(tmp_path, monkeypatch) -> None:  # CHANGED
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", f"--initial-branch={publish.DEFAULT_BRANCH}", str(remote)], check=True)
    date = "2026-12-08"
    cfg = _build_evening_scheduler(
        tmp_path, lambda dt, _: [{"title": "CCTV update", "program": "xwlb", "date": dt}], []
    ).cfg
    cfg.publish_fn = None
    cfg.publish_repo_dir = tmp_path / "pages"
    cfg.publish_remote_url = remote.as_posix()
    record = DailyScheduler._record_step_status

    def interrupt(sched, trade_date, step, status, details):
        if status == "DONE":
            raise OSError("status write failed after push")
        return record(sched, trade_date, step, status, details)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Published CCTV artifact was rendered or pushed again")

    with monkeypatch.context() as patch:
        patch.setattr(DailyScheduler, "_record_step_status", interrupt)
        with pytest.raises(OSError, match="status write failed"):
            DailyScheduler(cfg).run_step("cctv_evening", trade_date=date)
    monkeypatch.setattr("tapelock.scheduler.build_dashboard_html", forbidden)
    monkeypatch.setattr(publish, "_commit_and_push_pages", forbidden)
    result = DailyScheduler(cfg).run_step("cctv_evening", trade_date=date)
    assert result["done"] and result["dashboard"]["publish"]["remote_verified"] is True


def _cctv_test_page(*, current: bool) -> tuple[bytes, str]:  # CHANGED
    prior, date = "2026-12-07", "2026-12-08"
    news = {prior: [{"title": "Prior CCTV", "trade_date": prior}]}
    if current:
        news[date] = [{"title": "Current CCTV", "trade_date": date}]
    state = DashboardState(
        trade_date=date, generated_at=date + "T21:30:00+08:00", market_phase="晚间",
        research={"news_by_date": news, "news_dates": sorted(news, reverse=True)},
    )
    html = build_dashboard_html(state).encode()
    revision = re.search(rb'name="tapelock-revision" content="([0-9a-f]{64})"', html)
    assert revision
    return html, revision[1].decode()


@pytest.fixture  # CHANGED
def cctv_navigation_site():
    old, old_revision = _cctv_test_page(current=False)
    new, new_revision = _cctv_test_page(current=True)
    site = SimpleNamespace(mode="old", current=new_revision, stale_navigations=0)  # CHANGED

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path)
            if path.path.endswith("/version.json"):
                revision = old_revision if site.mode == "old" else new_revision
                digest = sha256(old if site.mode == "old" else new).hexdigest()  # CHANGED
                self.send_body(json.dumps({"revision": revision, "sha256": digest}).encode(), "application/json")  # CHANGED
            elif site.mode == "split" and "tl_revision=" in path.query and self.headers.get("Sec-Fetch-Mode") == "navigate":
                site.stale_navigations += 1
                self.send_body(old, "text/html; charset=utf-8")
            elif site.mode == "malformed":  # CHANGED
                self.send_body(new[:new.index(b"</head>")], "text/html; charset=utf-8")
            else:
                self.send_body(old if site.mode == "old" else new, "text/html; charset=utf-8")

        def send_body(self, body, content_type):
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Security-Policy", "script-src 'self' 'unsafe-inline'; connect-src 'self'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        site.url = f"http://127.0.0.1:{server.server_port}/TapeLock/?keep=1#history"
        try:
            yield site
        finally:
            server.shutdown()


def _assert_malformed_cctv_refresh_keeps_view(page, site) -> None:  # CHANGED
    with page.expect_response(lambda r: "tl_revision=" in r.url) as malformed:
        site.mode = "malformed"
    assert malformed.value.status == 200
    assert page.url == site.url
    assert page.locator("#tab-holdings").get_attribute("aria-selected") == "true"
    assert page.evaluate("sessionStorage.getItem('tapelock_reload_ui_state:/TapeLock/')") is None


def test_cctv_refresh_installs_verified_body_at_original_url(cctv_navigation_site) -> None:  # CHANGED
    playwright = pytest.importorskip("playwright.sync_api")
    site = cctv_navigation_site
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome")
        except playwright.Error:
            browser = pw.chromium.launch()
        page = browser.new_page()
        page.add_init_script("""const nativeInterval = window.setInterval;
        window.setInterval = (fn, ms, ...args) => {
          if (fn.name === "checkDashboardVersion") {
            window.cctvPollInterval = ms;
            return nativeInterval(fn, 900, ...args);
          }
          return nativeInterval(fn, ms, ...args);
        };""")
        page.goto(site.url)
        assert page.evaluate("window.cctvPollInterval") == 60000
        page.locator("#cctv-date-select").click()
        page.locator('[data-shared-cal-quick="first"]').click()
        page.locator("#cctv-grid details summary").click()
        page.locator("#tab-holdings").click()
        _assert_malformed_cctv_refresh_keeps_view(page, site)  # CHANGED
        site.mode = "split"  # CHANGED
        retry_at = perf_counter()  # CHANGED
        page.wait_for_function("(rev) => document.querySelector('meta[name=tapelock-revision]')?.content === rev", arg=site.current)  # CHANGED
        page.wait_for_function("document.querySelector('#tab-holdings')?.getAttribute('aria-selected') === 'true'")  # CHANGED
        assert page.url == site.url  # CHANGED
        assert site.stale_navigations == 0  # CHANGED
        restored = (
            page.locator('meta[name="tapelock-revision"]').get_attribute("content"),
            page.locator("#tab-holdings").get_attribute("aria-selected"),
            page.locator('[data-date-switcher="cctv"]').get_attribute("data-value"),
            page.locator("#cctv-grid details[open]").count(),
        )
        assert restored == (site.current, "true", "2026-12-07", 1)
        print(f"CCTV browser recovered in {perf_counter() - retry_at:.3f}s at the accelerated 900ms cadence")
        page.locator("#tab-action").click()
        page.locator('[data-date-switcher="cctv"] [data-ds-mode="today"]').click()
        assert "Current CCTV" in page.locator("#cctv-grid").inner_text()
        browser.close()
