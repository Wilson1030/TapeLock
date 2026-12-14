"""P1 PIT historical lake unit and smoke integration tests."""

import contextlib
from concurrent.futures import Future  # CHANGED
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Lock, get_ident  # CHANGED
import time
from unittest.mock import MagicMock, Mock, call  # CHANGED

import duckdb
import pandas as pd
import pytest  # CHANGED
import requests

import tapelock.lake as lake_mod
from scripts.build_lake import parse_args  # CHANGED
from tapelock.cli import main as tapelock_main  # CHANGED
from tapelock.corp_actions import CorporateAction
from tapelock.lake import (
    CheckpointStore,
    LakeManager,
    SMOKE_CODES,
    _merge_cninfo_frames,
    _parse_bfq_rows,
    classify_cninfo_event_pit,
)

BJT = timezone(timedelta(hours=8))


def test_cninfo_pit_deferral_and_first_seen_ts():
    trading_dates = ["2026-04-30", "2026-05-06", "2026-09-30", "2026-10-09"]

    # Date-only Labor Day eve -> skips holiday to 2026-05-06
    ts_labor = datetime(2026, 4, 30, 0, 0, 0, tzinfo=BJT).timestamp() * 1000.0
    assert classify_cninfo_event_pit(ts_labor, trading_dates, is_forward=False)[:4] == (
        "2026-04-30", "2026-04-30T00:00:00+08:00", "DATE_ONLY", "2026-05-06"
    )

    # Pre-open sub-day on trading day -> effective T; National Day eve evening -> skips to 2026-10-09
    ts_pre = datetime(2026, 5, 6, 8, 30, 0, tzinfo=BJT).timestamp() * 1000.0
    assert classify_cninfo_event_pit(ts_pre, trading_dates)[2:4] == ("SUB_DAY", "2026-05-06")

    ts_nat = datetime(2026, 9, 30, 18, 0, 0, tzinfo=BJT).timestamp() * 1000.0
    assert classify_cninfo_event_pit(ts_nat, trading_dates, is_forward=True, first_seen_ts="2026-09-30T18:00:05+08:00")[2:5] == (
        "SUB_DAY", "2026-10-09", "2026-09-30T18:00:05+08:00"
    )

    # Beyond dim_calendar max trading date -> PENDING_CALENDAR (never guesses weekday)
    ts_beyond = datetime(2026, 10, 9, 18, 0, 0, tzinfo=BJT).timestamp() * 1000.0
    assert classify_cninfo_event_pit(ts_beyond, trading_dates)[2:4] == ("PENDING_CALENDAR", None)


def test_ex_rights_ref_price_no_double_adjust_sh600030_20080424():
    rows = [
        ["2008-04-23", "sh.600030", "55.68", "59.80", "55.00", "58.92", "56.19", "100", "1000", "1.0", "1", "4.86", "0"],
        ["2008-04-24", "sh.600030", "32.13", "32.13", "32.13", "32.13", "29.21", "100", "1000", "1.0", "1", "10.00", "0"],
    ]
    act = CorporateAction(
        ex_date="2008-04-24",
        exchange="sh",
        cash_div_per_share=Decimal("0.50"),
        transfer_shares_per_share=Decimal("1.0"),
    )
    parsed = _parse_bfq_rows(rows, "sh.600030", "sh", {"2008-04-24": act})
    # (58.92 - 0.50) / 2 = 29.21 (single adjustment from lagged close(T-1), NOT 14.36)
    assert parsed[1]["ex_rights_ref_price"] == 29.21


def test_cninfo_http_503_marks_failed_not_done(tmp_path: Path, monkeypatch):
    mgr = LakeManager(lake_dir=tmp_path / "http503_lake")
    monkeypatch.setattr(lake_mod.time, "sleep", lambda _: None)

    class FakeResp:
        def __init__(self, status_code: int, payload=None):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    session = requests.Session()
    monkeypatch.setattr(session, "post", lambda *a, **kw: FakeResp(503))

    _, ex1, _, err1 = mgr._run_stage(
        "sh.600601", "cninfo_events", False,
        lambda: lake_mod._fetch_symbol_cninfo_events(session, "sh.600601", mgr.checkpoint, ["2026-05-06"]),
        mode="full",
    )
    assert (ex1, mgr.checkpoint.is_done("sh.600601", "cninfo_events", mode="full")) == (0, False)
    assert "HTTP 503" in (err1 or "")


# CHANGED
@pytest.mark.parametrize("failure", ["10001001", "10002006", "10002007", ConnectionResetError(10054, "Connection reset")])
def test_baostock_query_recovers_expired_session(monkeypatch, failure):
    successful = Mock(error_code="0")
    successful.next.side_effect = [True, False]
    successful.get_row_data.return_value = ["2026-12-04", "1"]
    first = failure if isinstance(failure, OSError) else Mock(error_code=failure, error_msg="Session expired")
    calls = Mock()
    calls.query.side_effect = [first, successful]
    calls.login.return_value = Mock(error_code="0")
    calls.logout.side_effect = BrokenPipeError("Old socket closed")
    monkeypatch.setattr(lake_mod.bs, "query_trade_dates", calls.query)
    monkeypatch.setattr(lake_mod.bs, "login", calls.login)
    monkeypatch.setattr(lake_mod.bs, "logout", calls.logout)
    monkeypatch.setattr(lake_mod.time, "sleep", calls.sleep)

    calendar = lake_mod.fetch_dim_calendar("2026-12-04", "2026-12-04")
    assert calendar["is_trading_day"].tolist() == [1]
    assert calls.mock_calls == [
        call.query(start_date="2026-12-04", end_date="2026-12-04"),
        call.logout(),
        call.sleep(1.5),
        call.login(),
        call.query(start_date="2026-12-04", end_date="2026-12-04"),
    ]


# CHANGED
def test_baostock_restarts_query_after_pagination_error(monkeypatch):
    partial = Mock(error_code="0", error_msg="Network receive error")
    partial.get_row_data.return_value = ["partial"]

    def next_partial():
        if partial.get_row_data.called:
            partial.error_code = "10002007"
            return False
        return True

    partial.next.side_effect = next_partial
    complete = Mock(error_code="0")
    complete.next.side_effect = [True, False]
    complete.get_row_data.return_value = ["complete"]
    query = Mock(side_effect=[partial, complete])
    monkeypatch.setattr(lake_mod.bs, "logout", Mock())
    monkeypatch.setattr(lake_mod.bs, "login", Mock(return_value=Mock(error_code="0")))
    monkeypatch.setattr(lake_mod.time, "sleep", Mock())

    assert lake_mod._bs_collect(query, "sh.600601") == [["complete"]]
    assert query.call_args_list == [call("sh.600601")] * 2


# CHANGED
@pytest.mark.parametrize("login_code", ["0", "10002006"])
def test_baostock_caps_retries_and_checks_login(monkeypatch, login_code):
    query = Mock(return_value=Mock(error_code="10001001", error_msg="Session expired"))
    logout = Mock()
    login = Mock(return_value=Mock(error_code=login_code, error_msg="Network send error"))
    sleep = Mock()
    monkeypatch.setattr(lake_mod.bs, "logout", logout)
    monkeypatch.setattr(lake_mod.bs, "login", login)
    monkeypatch.setattr(lake_mod.time, "sleep", sleep)

    error = "query error 10001001" if login_code == "0" else "login failed: 10002006"
    with pytest.raises(RuntimeError, match=error):
        lake_mod._bs_collect(query, "sh.600601")
    assert sleep.call_args_list == [call(1.5), call(3.0), call(6.0)]
    assert login.call_count == logout.call_count == 3
    assert query.call_count == (4 if login_code == "0" else 1)


# CHANGED
def test_baostock_refreshes_after_sixty_processed_symbols(tmp_path, monkeypatch):
    manager = LakeManager(tmp_path)
    interval = lake_mod.BAOSTOCK_RELOGIN_INTERVAL
    processed = []
    refreshes = []

    def process_symbol(inst, *args):
        processed.append(inst["code"])
        return 1, 0, []

    monkeypatch.setattr(manager, "_process_symbol_stages", process_symbol)
    monkeypatch.setattr(lake_mod.bs, "logout", lambda: refreshes.append(("logout", len(processed))))
    monkeypatch.setattr(lake_mod.bs, "login", lambda: refreshes.append(("login", len(processed))) or Mock(error_code="0"))
    instruments = pd.DataFrame({"code": range(2 * interval + 1)})

    assert manager._build_symbol_stages(instruments, "2026-12-04", "full", False, "core") == (len(instruments), 0, [])
    assert refreshes == [("logout", 60), ("login", 60), ("logout", 120), ("login", 120)]
    assert processed == instruments["code"].tolist()


# CHANGED
@pytest.mark.parametrize(("out_date", "last_year"), [("", 2026), ("2022-04-10", 2022)])
def test_corp_actions_queries_every_listed_year_without_matching_adjust_factor(monkeypatch, out_date, last_year):
    def query(endpoint, **kwargs):
        if endpoint == lake_mod.bs.query_adjust_factor:
            return [["sh.600006", "2021-06-01", "1.0", "1.0", "1.0"]]
        if kwargs["year"] == str(last_year):
            row = [""] * 14
            row[6], row[9] = f"{last_year}-03-10", "0.0033"
            return [row]
        return []

    collect = Mock(side_effect=query)
    monkeypatch.setattr(lake_mod, "_bs_collect", collect)
    result = lake_mod._fetch_symbol_corp_actions("sh.600006", "2020-08-04", out_date, "2026-12-08")
    assert collect.call_args_list == [
        call(lake_mod.bs.query_dividend_data, code="sh.600006", year=str(year), yearType="operate")
        for year in range(2020, last_year + 1)
    ] + [
        call(lake_mod.bs.query_adjust_factor, code="sh.600006", start_date="2020-08-04", end_date=out_date or "2026-12-08")
    ]
    row = result.set_index("ex_date").loc[f"{last_year}-03-10"]
    assert row["cash_div_per_share"] == 0.0033
    assert pd.isna(row["adjust_factor"])


# CHANGED
def test_baostock_worker_socket_treats_eof_as_disconnect(monkeypatch):
    sock = Mock()
    sock.recv.side_effect = [b"data", b""]
    monkeypatch.setattr(lake_mod.baostock_context, "default_socket", sock, raising=False)
    monkeypatch.setattr(lake_mod.baostock_socketutil.SocketUtil, "connect", Mock())
    monkeypatch.setattr(lake_mod.atexit, "register", Mock())
    monkeypatch.setattr(
        lake_mod, "_bs_login", lambda: lake_mod.baostock_socketutil.SocketUtil().connect(),
    )

    lake_mod._start_baostock_worker()
    guarded = lake_mod.baostock_context.default_socket

    sock.settimeout.assert_called_once_with(45)
    assert guarded.recv(8192) == b"data"
    with pytest.raises(ConnectionResetError, match="BaoStock closed the connection"):
        guarded.recv(8192)


# CHANGED
def test_parallel_core_checkpoints_only_parent_and_resumes_partial_stage(tmp_path, monkeypatch):
    manager = LakeManager(tmp_path)
    first, second, cached = codes = ["sh.600006", "sh.600063", "sh.600108"]
    frame = pd.DataFrame({"code": codes, "ipo_date": "2020-01-01", "out_date": ""})
    corp = pd.DataFrame({"cash_div_per_share": [0.0033]})
    for code, stage in [(second, "corp_actions"), (cached, "corp_actions"), (cached, "daily_bfq")]:
        lake_mod._atomic_write_parquet(corp, manager._stage_path(stage, code))
        manager.checkpoint.mark_task(code, stage, "DONE", len(corp))
    mark = Mock(wraps=manager.checkpoint.mark_task)
    monkeypatch.setattr(manager.checkpoint, "mark_task", mark)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", Mock(return_value=corp))

    def fetch_daily(code, start, end, actions):
        pd.testing.assert_frame_equal(actions, corp)
        if code == first:
            raise RuntimeError("failed daily")
        return pd.DataFrame({"close": [12.0]})

    def submit(fetch, *args):
        future = Future()
        future.set_result(fetch(*args))
        mark.assert_not_called()
        return future

    monkeypatch.setattr(lake_mod, "_fetch_symbol_daily_bfq", fetch_daily)
    monkeypatch.setattr(lake_mod, "_baostock_worker_symbols", 0)
    pool = MagicMock()
    pool.return_value.__enter__.return_value.submit.side_effect = submit
    monkeypatch.setattr(lake_mod, "ProcessPoolExecutor", pool)
    result = manager._build_core_parallel(frame, "2026-12-08", "full", False, 4, False)

    assert result == (2, 3, [f"{first}:daily_bfq:failed daily"])
    options = pool.call_args.kwargs
    assert (options["max_workers"], options["mp_context"].get_start_method(), options["initializer"]) == (
        2, "spawn", lake_mod._start_baostock_worker,
    )
    assert lake_mod._fetch_symbol_corp_actions.call_args_list == [call(first, "2020-01-01", "", "2026-12-08")]
    assert manager.checkpoint.is_done(first, "corp_actions")
    assert not manager.checkpoint.is_done(first, "daily_bfq")
    assert not manager._stage_path("daily_bfq", first).exists()
    assert manager.checkpoint.is_done(second, "daily_bfq")
    pd.testing.assert_frame_equal(pd.read_parquet(manager._stage_path("daily_bfq", second)), pd.DataFrame({"close": [12.0]}))


# CHANGED
def test_only_daily_skips_corp_actions_and_full_build_refreshes_bars(tmp_path, monkeypatch):
    manager = LakeManager(tmp_path)
    code = "sh.600006"
    inst = {"code": code, "ipo_date": "2020-01-01", "out_date": ""}
    corp = Mock(return_value=pd.DataFrame({"cash_div_per_share": [0.0033]}))
    daily = Mock(return_value=pd.DataFrame({"close": [12.0]}))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", corp)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_daily_bfq", daily)

    assert manager._process_symbol_stages(inst, "2026-12-08", "full", False, "core", True) == (1, 0, [])
    corp.assert_not_called()
    assert daily.call_args.args[-1].empty
    assert not manager.checkpoint.is_done(code, "daily_bfq", mode="smoke")
    assert manager._process_symbol_stages(inst, "2026-12-08", "full", False, "core") == (2, 0, [])
    assert manager.checkpoint.is_done(code, "daily_bfq")
    pd.testing.assert_frame_equal(daily.call_args.args[-1], corp.return_value)

    assert parse_args(["--smoke"]).baostock_workers == 1
    options = parse_args(["--full", "--phase", "core", "--baostock-workers", "6", "--only-daily"])
    assert (options.baostock_workers, options.only_daily) == (6, True)


# CHANGED
@pytest.mark.parametrize("status", [403, 429])
def test_cninfo_http_backoff_retries_same_page(monkeypatch, status):
    session = Mock()
    sleep = Mock()
    payload = {"pageNum": 2}
    body = {"announcements": []}
    success = Mock(status_code=200)
    success.json.return_value = body
    session.post.side_effect = [Mock(status_code=status)] * 3 + [success]
    monkeypatch.setattr(lake_mod.time, "sleep", sleep)

    assert lake_mod._post_cninfo_page(session, payload, "sh.600601", 2) == body
    assert sleep.call_args_list == [call(2), call(5), call(10)]
    assert session.post.call_args_list == [
        call("http://www.cninfo.com.cn/new/hisAnnouncement/query", data=payload, timeout=10)
    ] * 4


def test_full_run_reruns_capped_smoke_checkpoint(tmp_path: Path):
    ck = CheckpointStore(tmp_path / "ck.sqlite")
    ck.mark_task("sh.600601", "cninfo_events", "DONE", 150, mode="smoke", max_pages=5)
    assert ck.is_done("sh.600601", "cninfo_events", mode="smoke", max_pages=5) is True
    assert ck.is_done("sh.600601", "cninfo_events", mode="full", max_pages=None) is False
    ck.mark_task("sh.600601", "cninfo_events", "DONE", 1881, mode="full", max_pages=None)
    assert ck.is_done("sh.600601", "cninfo_events", mode="full", max_pages=None) is True


# CHANGED
@pytest.mark.parametrize("top_search", [[], [{"code": "600039", "orgId": None}], [{"code": "600039", "orgId": ""}]])
def test_cninfo_missing_org_id_finishes_without_announcement_query(tmp_path, capsys, top_search):
    manager = LakeManager(lake_dir=tmp_path)
    session = Mock(spec=requests.Session)
    session.post.return_value.status_code = 200
    session.post.return_value.json.return_value = top_search

    frame, executed, _, error = manager._run_stage(
        "sh.600039", "cninfo_events", False,
        lambda: lake_mod._fetch_symbol_cninfo_events(session, "sh.600039", manager.checkpoint, []),
    )

    assert frame.empty and list(frame.columns[:2]) == ["announcement_id", "code"]
    assert (executed, error) == (1, None)
    assert manager.checkpoint.is_done("sh.600039", "cninfo_events")
    session.post.assert_called_once_with(
        "http://www.cninfo.com.cn/new/information/topSearch/query",
        data={"keyWord": "600039", "maxNum": 10}, timeout=8,
    )
    assert "no orgId" in capsys.readouterr().err


# CHANGED
def test_cninfo_preloads_master_stock_ids(tmp_path, monkeypatch):
    db_path = tmp_path / "checkpoint.sqlite"
    checkpoint = CheckpointStore(db_path)
    session = Mock(spec=requests.Session)
    session.get.return_value.json.return_value = {"stockList": [
        {"code": "600039", "orgId": " gssh0600039 "},
        {"code": "000001", "orgId": "gssz0000001"},
        {"code": "600030", "orgId": None},
    ]}

    lake_mod._preload_cninfo_org_ids(session, checkpoint)

    session.get.assert_called_once_with("http://www.cninfo.com.cn/new/data/szse_stock.json", timeout=8)
    persisted = CheckpointStore(db_path)
    assert persisted.get_org_id("600039") == "gssh0600039"
    assert persisted.get_org_id("000001") == "gssz0000001"
    assert persisted.get_org_id("600030") is None
    connection = Mock(side_effect=AssertionError("Preloaded IDs should resolve from memory"))
    monkeypatch.setattr(checkpoint, "_connect", connection)
    assert lake_mod._resolve_cninfo_org_id(session, "600039", checkpoint) == "gssh0600039"
    assert lake_mod._resolve_cninfo_org_id(session, "000001", checkpoint) == "gssz0000001"
    session.post.assert_not_called()


# CHANGED
def test_cninfo_master_request_failure_falls_back_to_top_search(tmp_path):
    checkpoint = CheckpointStore(tmp_path / "checkpoint.sqlite")
    session = Mock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError("offline")
    session.post.return_value.status_code = 200
    session.post.return_value.json.side_effect = [
        [{"code": "600039", "orgId": "gssh0600039"}],
        {"announcements": [{"announcementId": "own", "secCode": "600039"}]},
    ]

    lake_mod._preload_cninfo_org_ids(session, checkpoint)
    frame = lake_mod._fetch_symbol_cninfo_events(session, "sh.600039", checkpoint, [])

    assert frame["announcement_id"].tolist() == ["own"]
    assert session.post.call_args_list[1].kwargs["data"]["stock"] == "600039,gssh0600039"


# CHANGED
@pytest.mark.parametrize("second_page", [
    [{"announcementId": "own", "secCode": "600039"}],
    [{"announcementId": "foreign-new", "secCode": "600030"}],
])
def test_cninfo_stops_on_zero_new_ids_and_filters_other_stocks(tmp_path, second_page):
    checkpoint = CheckpointStore(tmp_path / "checkpoint.sqlite")
    checkpoint.save_org_id("600039", "gssh0600039")
    session = Mock(spec=requests.Session)
    session.post.return_value.status_code = 200
    session.post.return_value.json.side_effect = [
        {"announcements": [
            {"announcementId": "foreign", "secCode": "600030"},
            {"announcementId": "own", "secCode": " 600039 "},
            {"announcementId": "no-sec-code"},
        ], "hasMore": True},
        {"announcements": second_page, "hasMore": True},
    ]

    frame = lake_mod._fetch_symbol_cninfo_events(session, "sh.600039", checkpoint, [])

    assert frame["announcement_id"].tolist() == ["own", "no-sec-code"]
    assert frame["code"].tolist() == ["sh.600039", "sh.600039"]
    assert [call.kwargs["data"]["pageNum"] for call in session.post.call_args_list] == [1, 2]


# CHANGED
@pytest.mark.parametrize(("totals", "max_pages", "expected_pages"), [
    ({"totalAnnouncement": 31}, None, 2),
    ({"totalAnnouncement": 0, "totalRecordNum": "30"}, None, 1),
    ({}, 3, 3),
    ({}, None, 200),
])
def test_cninfo_respects_total_and_page_limit(tmp_path, totals, max_pages, expected_pages):
    checkpoint = CheckpointStore(tmp_path / "checkpoint.sqlite")
    checkpoint.save_org_id("600039", "gssh0600039")
    session = Mock(spec=requests.Session)
    response = session.post.return_value
    response.status_code = 200
    response.json.side_effect = (
        {"announcements": [{"announcementId": str(page), "secCode": "600039"}], "hasMore": True, **totals}
        for page in range(1, expected_pages + 1)
    )

    frame = lake_mod._fetch_symbol_cninfo_events(session, "sh.600039", checkpoint, [], max_pages=max_pages)

    assert len(frame) == expected_pages
    assert [call.kwargs["data"]["pageNum"] for call in session.post.call_args_list] == list(range(1, expected_pages + 1))


def test_first_seen_ts_preserved_across_reingest():
    df1 = pd.DataFrame([{
        "announcement_id": "A1", "code": "sh.600030", "ann_date": "2026-12-01",
        "ann_ts": "2026-12-01T18:00:00+08:00", "ts_precision": "SUB_DAY",
        "effective_trade_date": "2026-12-02", "first_seen_ts": "2026-12-01T18:00:05+08:00",
        "title": "Old title", "adjunct_url": "u1", "year": 2026,
    }])
    df2 = pd.DataFrame([{
        "announcement_id": "A1", "code": "sh.600030", "ann_date": "2026-12-01",
        "ann_ts": "2026-12-01T18:00:00+08:00", "ts_precision": "SUB_DAY",
        "effective_trade_date": "2026-12-02", "first_seen_ts": "2026-12-05T20:00:00+08:00",
        "title": "Updated title", "adjunct_url": "u1", "year": 2026,
    }])
    merged = _merge_cninfo_frames([df1, df2])
    assert len(merged) == 1
    assert merged.iloc[0]["first_seen_ts"] == "2026-12-01T18:00:05+08:00"


def _assert_duckdb_bfq_and_instruments(con: duckdb.DuckDBPyConnection) -> None:
    min_dt, pre98_cnt, pre98_st_sum = con.execute(
        "SELECT MIN(trade_date), COUNT(*), COALESCE(SUM(is_st_clean), 0) "
        "FROM fact_daily_bfq WHERE code = 'sh.600601' AND trade_date < '1998-04-22'"
    ).fetchone()
    assert (min_dt, pre98_st_sum) == ("1990-12-19", 0)
    assert pre98_cnt > 1000
    assert con.execute("SELECT COUNT(*) FROM dim_instrument WHERE code='sh.000001'").fetchone()[0] == 0
    inst_map = dict(con.execute("SELECT code, status FROM dim_instrument").fetchall())
    assert set(inst_map.keys()) == set(SMOKE_CODES)
    assert (inst_map["sz.000003"], inst_map["sh.600001"]) == (0, 0)


def _assert_duckdb_lake_invariants(duckdb_path: Path) -> None:
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        t0 = time.perf_counter()
        _assert_duckdb_bfq_and_instruments(con)
        delisted = dict(con.execute("SELECT code, COUNT(*) FROM fact_daily_bfq WHERE code IN ('sz.000003', 'sh.600001') GROUP BY code").fetchall())
        assert delisted["sz.000003"] > 500
        assert delisted["sh.600001"] > 500
        fin_cnt, null_pub = con.execute(
            "SELECT COUNT(*), SUM(CASE WHEN pub_date IS NULL OR pub_date='' THEN 1 ELSE 0 END) FROM fact_financials_pit"
        ).fetchone()
        assert (fin_cnt > 50, null_pub) == (True, 0)
        assert con.execute(
            "SELECT COUNT(*) FROM fact_cninfo_events WHERE ts_precision='DATE_ONLY' AND effective_trade_date <= ann_date"
        ).fetchone()[0] == 0
        assert (time.perf_counter() - t0) < 0.5
    finally:
        con.close()


def test_smoke_lake_cold_build_and_checkpoint_resume_and_duckdb(tmp_path: Path):
    lake_dir = tmp_path / "lake"
    mgr = LakeManager(lake_dir=lake_dir)

    stats1 = mgr.build(mode="smoke", max_cninfo_pages=2)
    assert (stats1.failed_tasks, stats1.instruments_count) == ([], len(SMOKE_CODES))
    assert (stats1.tasks_executed, stats1.tasks_skipped_cached) == (len(SMOKE_CODES) * 4, 0)

    expected_files = (
        "dim_instrument.parquet", "dim_calendar.parquet", "dim_regime_limits.parquet",
        "fact_corp_actions.parquet", "fact_financials_pit.parquet",
        "ingest_checkpoint.sqlite", "ashare_lake.duckdb",
    )
    assert all((lake_dir / f).exists() for f in expected_files)

    stats2 = mgr.build(mode="smoke", max_cninfo_pages=2)
    assert (stats2.failed_tasks, stats2.tasks_executed, stats2.tasks_skipped_cached) == ([], 0, len(SMOKE_CODES) * 4)
    _assert_duckdb_lake_invariants(lake_dir / "ashare_lake.duckdb")


def _seed_daily_lake_fixture(lake_dir: Path, mgr: LakeManager, monkeypatch) -> None:
    inst = pd.DataFrame([{
        "code": "sh.600030", "exchange": "sh", "symbol": "600030", "code_name": "中信证券",
        "ipo_date": "2003-01-06", "out_date": "", "stock_type": "1", "status": 1,
    }])
    lake_mod._atomic_write_parquet(inst, lake_dir / "dim_instrument.parquet")
    mgr.checkpoint.set_meta("last_build_end_date", "2026-12-03")

    @contextlib.contextmanager
    def fake_bs():
        yield

    monkeypatch.setattr(lake_mod, "_baostock_session", fake_bs)
    monkeypatch.setattr(lake_mod, "_preload_cninfo_org_ids", lambda *args: None)  # CHANGED
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(
        lake_mod, "fetch_dim_calendar",
        lambda start_date, end_date: pd.DataFrame([
            {"calendar_date": "2026-12-03", "is_trading_day": 1, "prev_trading_date": None, "next_trading_date": "2026-12-04"},
            {"calendar_date": "2026-12-04", "is_trading_day": 1, "prev_trading_date": "2026-12-03", "next_trading_date": None},
        ]),
    )
    monkeypatch.setattr(
        lake_mod, "_fetch_symbol_daily_bfq",
        lambda code, s, e, corp, **kw: pd.DataFrame([{
            "trade_date": "2026-12-04", "code": code, "exchange": "sh", "open": 25.66, "high": 25.90,
            "low": 25.50, "close": 25.75, "preclose": 25.62, "ex_rights_ref_price": 25.62,
            "volume": 1000000.0, "amount": 25750000.0, "turn": 1.2, "tradestatus": 1,
            "pct_chg": 0.51, "is_st_raw": 0, "is_st_clean": 0, "year": 2026,
        }]),
    )
    monkeypatch.setattr(
        lake_mod, "_fetch_symbol_cninfo_events",
        lambda *args, **kwargs: pd.DataFrame(columns=[
            "announcement_id", "code", "ann_date", "ann_ts", "ts_precision",
            "effective_trade_date", "first_seen_ts", "title", "adjunct_url", "year",
        ]),
    )


def test_daily_update_spot_check_and_atomic_append(tmp_path: Path, monkeypatch):
    lake_dir = tmp_path / "daily_lake"
    mgr = LakeManager(lake_dir=lake_dir)
    _seed_daily_lake_fixture(lake_dir, mgr, monkeypatch)

    stats = mgr.daily_update(end_date="2026-12-04")
    assert stats.daily_bfq_rows == 1
    con = duckdb.connect(str(lake_dir / "ashare_lake.duckdb"), read_only=True)
    try:
        assert con.execute("SELECT trade_date, close FROM fact_daily_bfq WHERE code='sh.600030'").fetchone() == ("2026-12-04", 25.75)
    finally:
        con.close()


# CHANGED
def test_daily_update_retries_cninfo_http_503_without_advancing_cursor(tmp_path: Path, monkeypatch):
    mgr = LakeManager(lake_dir=tmp_path)
    real_fetch = lake_mod._fetch_symbol_cninfo_events
    _seed_daily_lake_fixture(tmp_path, mgr, monkeypatch)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", real_fetch)
    monkeypatch.setattr(lake_mod.time, "sleep", lambda _: None)
    mgr.checkpoint.save_org_id("600030", "test-org")
    request_dates = []
    response = requests.Response()
    response.status_code = 503
    response._content = b'{"announcements": []}'

    def post(session, url, *, data, timeout):
        request_dates.append(data["seDate"])
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    failed = mgr.daily_update(end_date="2026-12-04")
    assert "HTTP 503" in failed.failed_tasks[0]
    assert mgr.checkpoint.get_meta("last_build_end_date") == "2026-12-03"
    assert mgr.checkpoint.get_meta("last_daily_date") is None  # CHANGED

    response.status_code = 200
    retried = mgr.daily_update(end_date="2026-12-04")
    assert retried.failed_tasks == []
    assert request_dates == ["2026-12-04~2026-12-04"] * 4
    assert mgr.checkpoint.get_meta("last_build_end_date") == "2026-12-04"
    assert mgr.checkpoint.get_meta("last_daily_date") == "2026-12-04"  # CHANGED
    assert mgr.checkpoint.get_meta("last_daily_at").endswith("+08:00")


# CHANGED
def test_daily_update_tencent_http_503_leaves_cursor_unchanged(tmp_path: Path, monkeypatch):
    mgr = LakeManager(lake_dir=tmp_path)
    _seed_daily_lake_fixture(tmp_path, mgr, monkeypatch)
    monkeypatch.setattr(lake_mod, "_today_bjt", lambda: "2026-12-04")
    response = requests.Response()
    response.status_code = 503
    monkeypatch.setattr(requests.Session, "get", lambda *args, **kwargs: response)

    with pytest.raises(requests.HTTPError, match="503"):
        mgr.daily_update()
    assert mgr.checkpoint.get_meta("last_build_end_date") == "2026-12-03"
    assert not mgr._stage_path("daily_bfq", "sh.600030").exists()
    assert not (tmp_path / "dim_calendar.parquet").exists()  # CHANGED


# CHANGED
def _cninfo_fixture():
    return {
        "announcement_id": "A1", "code": "sh.600030", "ann_date": "2026-12-03",
        "ann_ts": "2026-12-03T18:00:00+08:00", "ts_precision": "SUB_DAY",
        "effective_trade_date": "2026-12-04", "first_seen_ts": "2026-12-03T18:00:05+08:00",
        "title": "Announcement", "adjunct_url": "u1", "year": 2026,
    }


# CHANGED
def test_empty_cninfo_reingest_preserves_stage_and_published_first_seen(tmp_path: Path):
    mgr = LakeManager(lake_dir=tmp_path)
    row = _cninfo_fixture()
    stage_path = mgr._stage_path("cninfo_events", row["code"])
    part_path = tmp_path / "fact_cninfo_events/year=2026/data.parquet"
    stage = pd.DataFrame([row, {**row, "announcement_id": "A2", "first_seen_ts": None}])
    published = pd.DataFrame([
        {**row, "first_seen_ts": "2026-12-03T18:00:01+08:00"},
        {**row, "announcement_id": "A3"},
    ]).drop(columns=["year"])
    lake_mod._atomic_write_parquet(stage, stage_path)
    lake_mod._atomic_write_parquet(published, part_path)

    _, executed, _, error = mgr._run_stage(row["code"], "cninfo_events", True, lambda: stage.iloc[:0])
    assert (executed, error) == (1, None)
    pd.testing.assert_frame_equal(pd.read_parquet(stage_path), stage)
    mgr._publish_partitioned_stage(
        "cninfo_events", "fact_cninfo_events", [row["code"]],
        ["code", "announcement_id"], ["ann_date", "code", "announcement_id"],
    )
    persisted = pd.read_parquet(part_path).set_index("announcement_id")
    assert list(persisted.index) == ["A1", "A2", "A3"]
    assert persisted.loc["A1", "first_seen_ts"] == "2026-12-03T18:00:01+08:00"
    assert pd.isna(persisted.loc["A2", "first_seen_ts"])
    assert persisted.loc["A3", "first_seen_ts"] == row["first_seen_ts"]


# CHANGED
@pytest.mark.parametrize("mode", ["build", "daily"])
def test_calendar_update_resolves_persisted_pending_cninfo(tmp_path: Path, monkeypatch, mode):
    mgr = LakeManager(lake_dir=tmp_path)
    _seed_daily_lake_fixture(tmp_path, mgr, monkeypatch)
    next_calendar = lake_mod.fetch_dim_calendar(lake_mod.LAKE_START_DATE, "2026-12-04")
    lake_mod._atomic_write_parquet(next_calendar.iloc[:1], tmp_path / "dim_calendar.parquet")
    row = {**_cninfo_fixture(), "ts_precision": "PENDING_CALENDAR", "effective_trade_date": None}
    part_path = tmp_path / "fact_cninfo_events/year=2026/data.parquet"
    lake_mod._atomic_write_parquet(pd.DataFrame([row]).drop(columns=["year"]), part_path)

    if mode == "build":
        inst = pd.read_parquet(tmp_path / "dim_instrument.parquet")
        monkeypatch.setattr(lake_mod, "fetch_dim_instrument", lambda **kwargs: inst)
        monkeypatch.setattr(mgr, "_process_symbol_stages", lambda *args: (0, 0, []))
        stats = mgr.build(end_date="2026-12-04", skip_cninfo=True)
    else:
        stats = mgr.daily_update(end_date="2026-12-04")
    assert stats.failed_tasks == []

    with duckdb.connect(str(mgr.duckdb_path), read_only=True) as con:
        assert con.execute(
            "SELECT ts_precision, effective_trade_date, first_seen_ts FROM fact_cninfo_events"
        ).fetchone() == ("SUB_DAY", "2026-12-04", row["first_seen_ts"])


def _assert_only_core_is_published(mgr, code, bfq):  # CHANGED
    lake_dir = mgr.lake_dir
    assert (lake_dir / "fact_corp_actions.parquet").exists()
    assert len(pd.read_parquet(bfq)) == 1
    assert not (lake_dir / "fact_financials_pit.parquet").exists()
    assert not (lake_dir / "fact_cninfo_events").exists()
    assert mgr.checkpoint.is_done(code, "daily_bfq")
    assert mgr.checkpoint.is_done(code, "corp_actions")
    assert not mgr.checkpoint.is_done(code, "financials_pit")
    assert not mgr.checkpoint.is_done(code, "cninfo_events")


def test_cli_core_and_enrich_publish_only_their_own_stages(tmp_path, monkeypatch):  # CHANGED
    mgr = LakeManager(tmp_path)
    _seed_daily_lake_fixture(tmp_path, mgr, monkeypatch)
    monkeypatch.setattr(lake_mod, "fetch_dim_instrument", lambda **kw: pd.read_parquet(tmp_path / "dim_instrument.parquet"))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", lambda *a, **kw: pd.DataFrame([_cninfo_fixture()]))
    args = ["lake", "--lake-dir", str(tmp_path), "--end-date", "2026-12-04", "--phase"]
    row = _cninfo_fixture()
    code = row["code"]

    fin_start = Mock(side_effect=AssertionError("Core must not query financials"))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", fin_start)
    assert tapelock_main([*args, "core"]) == 0
    bfq = tmp_path / "fact_daily_bfq/year=2026/data.parquet"
    _assert_only_core_is_published(mgr, code, bfq)
    original_bfq = bfq.read_bytes()
    fin_start.assert_not_called()

    core_fetch = Mock(side_effect=AssertionError("Enrich must not query core facts"))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_daily_bfq", core_fetch)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", core_fetch)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", lambda *a, **kw: pd.DataFrame([{
        "code": code, "pub_date": "2026-12-04", "stat_date": "2026-09-30",
    }]))
    assert tapelock_main([*args, "enrich"]) == 0
    core_fetch.assert_not_called()
    assert bfq.read_bytes() == original_bfq
    assert mgr.checkpoint.is_done(code, "financials_pit")
    assert mgr.checkpoint.is_done(code, "cninfo_events")
    assert len(pd.read_parquet(tmp_path / "fact_financials_pit.parquet")) == 1
    assert len(pd.read_parquet(tmp_path / "fact_cninfo_events/year=2026/data.parquet")) == 1
    assert mgr.build(mode="full", end_date="2026-12-04").tasks_skipped_cached == 4


def _publish_cninfo_test_rows(mgr, codes, workers):  # CHANGED
    assert mgr._build_cninfo(codes, [], "full", False, None, workers) == (8, 0, [])
    assert mgr._build_cninfo(codes, [], "full", False, None, workers) == (0, 8, [])
    assert all(mgr.checkpoint.is_done(code, "cninfo_events") for code in codes)
    assert mgr._publish_partitioned_stage(
        "cninfo_events", "fact_cninfo_events", codes, ["code", "announcement_id"], ["ann_date", "code", "announcement_id"],
    ) == 8
    return pd.read_parquet(mgr.lake_dir / "fact_cninfo_events/year=2026/data.parquet")


def test_cninfo_worker_pool_reuses_sessions_and_preserves_rows(tmp_path, monkeypatch):  # CHANGED
    codes = [f"sh.60000{i}" for i in range(8)]
    parallel = LakeManager(tmp_path / "parallel")
    serial = LakeManager(tmp_path / "serial")
    master_loads, thread_sessions = [], {}
    barrier, lock = Barrier(4, timeout=10), Lock()

    def preload(session, checkpoint):
        master_loads.append(checkpoint)
        checkpoint.save_org_ids({code[3:]: f"org-{code}" for code in codes})

    def fetch(session, code, checkpoint, *args, **kwargs):
        assert checkpoint.get_org_id(code[3:]) == f"org-{code}"
        if checkpoint is parallel.checkpoint:
            with lock:
                previous = thread_sessions.setdefault(get_ident(), session)
                assert previous is session
            barrier.wait()
        row = {**_cninfo_fixture(), "code": code}
        return pd.DataFrame([row, {**row, "first_seen_ts": "2026-12-03T19:00:00+08:00"}])

    monkeypatch.setattr(lake_mod, "_preload_cninfo_org_ids", preload)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", fetch)
    concurrent_rows = _publish_cninfo_test_rows(parallel, codes, 4)
    sequential_rows = _publish_cninfo_test_rows(serial, codes, 1)

    assert master_loads == [parallel.checkpoint, serial.checkpoint]
    assert len(set(thread_sessions.values())) == 4
    pd.testing.assert_frame_equal(concurrent_rows, sequential_rows)
    assert set(concurrent_rows["first_seen_ts"]) == {_cninfo_fixture()["first_seen_ts"]}


def test_daily_publishes_all_four_facts_and_sets_badge_from_checkpoint(tmp_path, monkeypatch):  # CHANGED
    from tapelock.dashboard import _load_lake_stats

    mgr = LakeManager(tmp_path)
    _seed_daily_lake_fixture(tmp_path, mgr, monkeypatch)
    code, day = "sh.600030", "2026-12-04"
    corp = {"code": code, "ex_date": day}
    fin = {"code": code, "pub_date": day, "stat_date": "2026-09-30"}
    cninfo = {**_cninfo_fixture(), "ann_date": day, "ann_ts": day + "T10:00:00+08:00"}
    corporate = Mock(return_value=pd.DataFrame([corp]))
    financial = Mock(return_value=pd.DataFrame([fin]))
    monkeypatch.setattr(lake_mod, "_fetch_symbol_corp_actions", corporate)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_financials_pit", financial)
    monkeypatch.setattr(lake_mod, "_fetch_symbol_cninfo_events", lambda *a, **kw: pd.DataFrame([cninfo]))

    result = mgr.daily_update(end_date=day)
    assert result.failed_tasks == []
    assert (result.daily_bfq_rows, result.corp_actions_rows, result.financials_pit_rows, result.cninfo_events_rows) == (1, 1, 1, 1)
    assert mgr.daily_update(end_date=day).daily_bfq_rows == 0
    corporate.assert_called_once_with(code, "2003-01-06", "", day, start_date=day)
    financial.assert_called_once_with(code, "2003-01-06", "", day, start_date=day)
    cutoff = datetime(2026, 12, 4, 20, tzinfo=BJT)
    stats = _load_lake_stats(tmp_path, [], {}, cutoff)
    assert stats["today_ingested"] and stats["last_daily_date"] == day
