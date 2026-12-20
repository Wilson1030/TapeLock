"""Offline P3 tests for 60-day shadow arena, Tencent quote parser, and 08:45/14:40 action cards."""

from __future__ import annotations

from contextlib import closing  # CHANGED
from dataclasses import replace  # CHANGED
from decimal import Decimal
import math
from pathlib import Path
import re
import sqlite3

import pytest

from tapelock.action_card import build_0845_preview, build_1440_action_card
from tapelock.events import EventFeature, EventType
from tapelock.models import Lot, PortfolioState, PositionState
from tapelock.shadow import (
    LiveQuote,
    ShadowLedger,
    ShadowOrderSpec,
    archive_1440_snapshot,
    fetch_tencent_batch_quotes,
    load_1440_snapshot,
)


def _make_tencent_line(
    tc_code: str,
    name: str,
    code_6: str,
    price: str,
    prev_close: str,
    open_px: str,
    vol_lots: str,
    ts: str = "20261204144000",
    high: str = "",
    low: str = "",
    amt_wan: str = "12500",
) -> str:
    fields = ["0"] * 45
    fields[0] = "1" if tc_code.startswith("sh") else "51"
    fields[1], fields[2] = name, code_6
    fields[3], fields[4], fields[5], fields[6] = price, prev_close, open_px, vol_lots
    fields[30], fields[33], fields[34] = ts, (high or price), (low or price)
    fields[36], fields[37] = vol_lots, amt_wan
    return f'v_{tc_code}="{"~".join(fields)}";'


def test_tencent_batch_quotes_parser_and_filters():
    captured_urls = []

    def fake_fetcher(url: str, timeout: float) -> str:
        captured_urls.append((url, timeout))
        return "\n".join(
            [
                _make_tencent_line("sh600030", "中信证券", "600030", "25.80", "25.30", "25.40", "12000", high="26.10", low="25.20", amt_wan="31000"),
                _make_tencent_line("sz000001", "*ST平安", "000001", "11.20", "11.00", "0.00", "0", high="0.00", low="0.00", amt_wan="0"),
            ]
        )

    quotes = fetch_tencent_batch_quotes(["sh.600030", "sz.000001", "sh.000001", "sz.300750"], timeout=5.0, fetcher=fake_fetcher)
    assert len(captured_urls) == 1
    assert "sh600030,sz000001" in captured_urls[0][0]
    assert set(quotes.keys()) == {"sh.600030", "sz.000001"}

    q1 = quotes["sh.600030"]
    assert (q1.code_6, q1.price, q1.prev_close, q1.open) == ("600030", Decimal("25.80"), Decimal("25.30"), Decimal("25.40"))
    assert (q1.high, q1.low, q1.volume, q1.amount) == (Decimal("26.10"), Decimal("25.20"), Decimal("1200000"), Decimal("310000000.00"))
    assert (q1.is_suspended, q1.is_st, q1.trade_date) == (False, False, "2026-12-04")
    assert q1.beijing_ts == "2026-12-04T14:40:00+08:00"
    assert (quotes["sz.000001"].is_suspended, quotes["sz.000001"].is_st) == (True, True)


def test_1440_snapshot_archive_atomic_roundtrip(tmp_path: Path):
    q = LiveQuote(
        symbol="sh.600030", code_6="600030", name="中信证券",
        price=Decimal("25.80"), prev_close=Decimal("25.30"), open=Decimal("25.40"),
        high=Decimal("26.00"), low=Decimal("25.25"), volume=Decimal("500000"),
        amount=Decimal("12900000.00"), is_suspended=False, is_st=False,
        beijing_ts="2026-12-04T14:40:00+08:00", trade_date="2026-12-04",
    )
    snap_dir = tmp_path / "snapshots"
    out_file = archive_1440_snapshot({"sh.600030": q}, "2026-12-04", snap_dir)
    assert out_file == snap_dir / "2026-12-04.json"
    assert load_1440_snapshot("2026-12-04", snap_dir)["sh.600030"] == q


def _make_quote(sym: str, dt: str, px: float, prev: float, *, is_st: bool = False) -> LiveQuote:
    _, c6 = sym.split(".", 1)
    p, pv = Decimal(f"{px:.2f}"), Decimal(f"{prev:.2f}")
    return LiveQuote(
        symbol=sym, code_6=c6, name=("ST测试" if is_st else "测试股"),
        price=p, prev_close=pv, open=p, high=p, low=p,
        volume=Decimal("5000000"), amount=Decimal("100000000.00"),
        is_suspended=False, is_st=is_st,
        beijing_ts=f"{dt}T14:40:00+08:00", trade_date=dt,
    )


def _setup_concurrent_shadow_ledger(db_path: Path) -> ShadowLedger:
    ledger = ShadowLedger(db_path)
    lot_a = ("sh.600030", Lot(qty=1000, cost_price=Decimal("20.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20"))
    lot_b = ("sz.000001", Lot(qty=200, cost_price=Decimal("10.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20"))
    ledger.init_arena(
        challenger_ids=("challenger_v1",),
        track_a_cash=Decimal("100000.00"),
        track_b_cash=Decimal("500.00"),
        starting_lots_a=(lot_a,),
        starting_lots_b=(lot_b,),
        started_date="2026-12-01",
    )
    return ledger


def _assert_shortfall_in_band(recent_orders) -> None:
    fills = [r for r in recent_orders if r["track"] == "A" and r["status"] == "FILLED"]
    assert len(fills) == 2
    assert 10.0 <= fills[0]["shortfall_bps"] <= 25.0
    assert 10.0 <= fills[1]["shortfall_bps"] <= 25.0


def _sample_shadow_quotes():
    return {
        "sh.600030": _make_quote("sh.600030", "2026-12-01", 25.00, 24.50),
        "sz.000001": _make_quote("sz.000001", "2026-12-01", 11.00, 10.80),
        "sz.000002": _make_quote("sz.000002", "2026-12-01", 10.00, 9.90),
    }


def test_shadow_ledger_concurrent_arms_sell_before_buy(tmp_path: Path):
    db_path = tmp_path / "shadow.db"
    ledger = _setup_concurrent_shadow_ledger(db_path)

    pf_inc_a = ledger.get_portfolio("A", "incumbent")
    pf_chg_a = ledger.get_portfolio("A", "challenger_v1")
    pf_cash_a = ledger.get_portfolio("A", "cash")
    assert pf_inc_a.cash_balance == pf_chg_a.cash_balance == Decimal("100000.00")
    assert pf_cash_a.cash_balance == Decimal("120000.00")
    assert pf_inc_a.positions["sh.600030"].total_qty == pf_chg_a.positions["sh.600030"].total_qty == 1000

    orders_d1 = {
        ("A", "challenger_v1"): [
            ShadowOrderSpec("sz.000002", "BUY", 12000, expected_price=Decimal("10.00")),
            ShadowOrderSpec("sh.600030", "SELL", 1000, expected_price=Decimal("25.00")),
        ],
    }
    summary = ledger.run_shadow_session("2026-12-01", _sample_shadow_quotes(), orders_d1, snapshot_dir=tmp_path / "snaps")
    assert (summary.fills_count, summary.rejects_count) == (2, 0)
    assert Path(summary.snapshot_path).exists()

    reloaded = ShadowLedger(db_path)
    pf_chg_after = reloaded.get_portfolio("A", "challenger_v1")
    assert "sh.600030" not in pf_chg_after.positions
    assert pf_chg_after.positions["sz.000002"].total_qty == 12000
    _assert_shortfall_in_band(reloaded.get_recent_orders(limit=10))


def test_shadow_ledger_track_b_slot_guard(tmp_path: Path):
    db_path = tmp_path / "shadow_b.db"
    ledger = _setup_concurrent_shadow_ledger(db_path)
    orders_d1 = {("B", "challenger_v1"): [ShadowOrderSpec("sz.000002", "BUY", 100, expected_price=Decimal("10.00"))]}
    summary = ledger.run_shadow_session("2026-12-01", _sample_shadow_quotes(), orders_d1)
    assert (summary.fills_count, summary.rejects_count) == (0, 1)

    reloaded = ShadowLedger(db_path)
    assert list(reloaded.get_portfolio("B", "challenger_v1").positions.keys()) == ["sz.000001"]
    b_rej = [r for r in reloaded.get_recent_orders(limit=10) if r["track"] == "B" and r["arm_id"] == "challenger_v1"][0]
    assert (b_rej["status"], b_rej["reject_reason"]) == ("REJECTED", "MAX_SLOT_1_OCCUPIED")


def _insert_seed_order_and_receipt(
    conn: sqlite3.Connection, tr: str, aid: str, sym: str, side: str, dt_leg: str, px: float, tag: str,
) -> int:
    conn.execute(
        "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, expected_price, "
        "status, exec_price, filled_qty, amount, fee, dividend_tax, shortfall_bps, reason, submitted_at, settled_at) "
        "VALUES (?, ?, ?, ?, ?, 'MARKET', 100, ?, 'FILLED', ?, 100, ?, 1.5, 0.0, 0.5, ?, ?, ?)",
        (dt_leg, tr, aid, sym, side, px, px, 100 * px, tag, f"{dt_leg}T14:40:00+08:00", f"{dt_leg}T14:40:01+08:00"),
    )
    oid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        "INSERT INTO shadow_order_receipts (order_id, trade_date, track, arm_id, symbol, side, filled_qty, "
        "exec_price, expected_fee, actual_fee, shortfall_bps, parity_ok, recorded_at) "
        "VALUES (?, ?, ?, ?, ?, ?, 100, ?, 1.5, 1.5, 0.5, 1, ?)",
        (oid, dt_leg, tr, aid, sym, side, px, f"{dt_leg}T14:40:01+08:00"),
    )
    return oid


def _insert_seed_round_trips(conn: sqlite3.Connection) -> None:
    rt_pairs = [
        ("A", "cand_alpha", "sh.600030", "2026-01-01", "2026-01-02", 20.0, 21.0),
        ("A", "cand_alpha", "sz.000001", "2026-01-03", "2026-01-04", 12.0, 12.8),
        ("B", "cand_alpha", "sz.000002", "2026-01-01", "2026-01-02", 12.0, 12.6),
    ]
    for tr, aid, sym, ed, xd, ep, xp in rt_pairs:
        _insert_seed_order_and_receipt(conn, tr, aid, sym, "BUY", ed, ep, "test_rt_buy")
        sell_oid = _insert_seed_order_and_receipt(conn, tr, aid, sym, "SELL", xd, xp, "test_rt_sell")
        conn.execute(
            "INSERT INTO shadow_realized_trades (trade_date, track, arm_id, symbol, sell_order_id, qty, "
            "entry_avg_cost, exit_price, gross_pnl, fee, dividend_tax, net_pnl) "
            "VALUES (?, ?, ?, ?, ?, 100, ?, ?, ?, 3.0, 0.0, ?)",
            (xd, tr, aid, sym, sell_oid, ep, xp, 100 * (xp - ep), 100 * (xp - ep) - 3.0),
        )


def _seed_60d_shadow_returns(ledger: ShadowLedger, n_days: int, chall_daily: float, null_daily: float) -> None:
    ledger.init_arena(challenger_ids=("cand_alpha",))
    conn = sqlite3.connect(str(ledger.db_path))
    eqs_a = {"cand_alpha": 1_000_000.0, "passive_null": 1_000_000.0, "cash": 1_000_000.0, "incumbent": 1_000_000.0}
    eqs_b = {"cand_alpha": 3_000.0, "passive_null": 3_000.0, "cash": 3_000.0, "incumbent": 3_000.0}
    with conn:
        for d in range(n_days):
            dt = f"2026-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}"
            conn.execute(
                "INSERT OR IGNORE INTO shadow_session_provenance VALUES (?, ?, 'VERIFIED_1440', 1, 5.0, 2, '{}')",
                (dt, f"{dt}T14:40:05+08:00"),
            )
            jitter = 0.0008 if (d % 2 == 0) else -0.0004
            rets = {
                "cand_alpha": chall_daily + jitter,
                "passive_null": null_daily + (0.0002 if d % 3 == 0 else -0.0001),
                "incumbent": 0.0005 + jitter * 0.5,
                "cash": 0.0,
            }
            for tr, eqs, init_c in (("A", eqs_a, 1_000_000.0), ("B", eqs_b, 3_000.0)):
                for aid, r in rets.items():
                    eqs[aid] *= 1.0 + r
                    conn.execute(
                        "INSERT INTO shadow_daily_nav (trade_date, track, arm_id, cash_balance, market_value, total_equity, "
                        "daily_return, net_log_nav, cum_return, total_fees, settle_quality, snapshot_path, recorded_at) "
                        "VALUES (?, ?, ?, ?, 0.0, ?, ?, ?, ?, 0.0, 'CLEAN', '', '2026-01-01T15:00:00+08:00')",
                        (dt, tr, aid, eqs[aid], eqs[aid], r, math.log(eqs[aid] / init_c), eqs[aid] / init_c - 1.0),
                    )
        if n_days >= 4:
            _insert_seed_round_trips(conn)
    conn.close()


def test_shadow_gate_60_day_pass_and_fail(tmp_path: Path):
    l_short = ShadowLedger(tmp_path / "short.db")
    _seed_60d_shadow_returns(l_short, 45, chall_daily=0.003, null_daily=0.0002)
    res_short = l_short.evaluate_shadow_gate("cand_alpha", min_sessions=60)
    assert (res_short.gate_passed, res_short.sessions_completed) == (False, 45)
    assert any("INSUFFICIENT_SHADOW_SESSIONS" in r for r in res_short.reject_reasons)

    l_fail_null = ShadowLedger(tmp_path / "fail_null.db")
    _seed_60d_shadow_returns(l_fail_null, 60, chall_daily=0.002, null_daily=0.004)
    res_fail_null = l_fail_null.evaluate_shadow_gate("cand_alpha", min_sessions=60)
    assert res_fail_null.gate_passed is False
    assert res_fail_null.verdict.j_pi < 0.0

    l_pass = ShadowLedger(tmp_path / "pass.db")
    _seed_60d_shadow_returns(l_pass, 60, chall_daily=0.0035, null_daily=0.0002)
    res_pass = l_pass.evaluate_shadow_gate("cand_alpha", min_sessions=60)
    assert res_pass.gate_passed is True
    assert res_pass.verdict.j_pi > 0.0
    assert res_pass.verdict.pairwise_lcb["passive_null:shadow"] > 0.0
    assert res_pass.verdict.pairwise_lcb["cash:shadow"] > 0.0


def test_0845_preview_sell_only_and_regime():
    ev = EventFeature(
        code="sh.600030", event_type=EventType.RISK_WARNING, direction=-1.0, magnitude=1.0,
        effective_trade_date="2026-07-06", first_seen_ts="2026-07-05T19:00:00+08:00",
        source_id="cninfo:1", ann_date="2026-07-05", title="关于公司股票被实施风险警示的公告",
    )
    holdings = {"sh.600030": {"qty": 1000, "sellable_qty": 1000, "is_st": True}, "sz.000001": {"qty": 500, "sellable_qty": 500}}
    preview = build_0845_preview("2026-07-06", [ev], holdings, {"regime_label": "正常轮动", "lagged_dd_120d": -0.08, "lagged_panic_score": 0.25})
    assert len(preview.sell_only_holdings) == 1
    assert preview.sell_only_holdings[0]["code_6"] == "600030"
    assert "±10%" in preview.to_markdown()


def _sample_action_card_inputs():
    pf_a = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("10000.00"), initial_cash=Decimal("100000.00"),
        positions={"sh.600030": PositionState(symbol="sh.600030", lots=[Lot(1000, Decimal("20.0000"), "2026-06-01", "2026-06-01")], total_qty=1000, sellable_qty=1000, avg_cost=Decimal("20.0000"))},
    )
    pf_b = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    quotes = {
        "sh.600030": _make_quote("sh.600030", "2026-07-06", 24.00, 24.20),
        "sz.000001": _make_quote("sz.000001", "2026-07-06", 35.00, 34.80),
        "sz.000002": _make_quote("sz.000002", "2026-07-06", 12.00, 11.90),
    }
    return pf_a, pf_b, quotes


@pytest.fixture(scope="module")  # CHANGED
def verified_card(tmp_path_factory):
    from tapelock.judge import JudgeVerdict, TrialLedger

    root = tmp_path_factory.mktemp("verified_card")
    trial_db, shadow_db = root / "trials.db", root / "shadow.db"
    ledger = TrialLedger(trial_db)
    _seed_60d_shadow_returns(ShadowLedger(shadow_db), 60, chall_daily=.0035, null_daily=.0002)
    with closing(sqlite3.connect(trial_db)) as conn, conn:
        conn.executemany(
            "INSERT INTO trials VALUES (NULL, ?, 'test', 'combined', ?, '{}', 0.2, 0.03, 0.99, 0.05, 1, '{}', '2026-07-06')",
            [("verified", "sha"), ("verified_b", "sha_b")],
        )
    lb_dates = [f"2026-{(i // 28) + 4:02d}-{(i % 28) + 1:02d}" for i in range(60)]
    ledger.seal_cohort(
        "cohort_verified",
        [{"candidate_id": "verified", "track": "A", "policy_hash": "sha"}, {"candidate_id": "verified_b", "track": "B", "policy_hash": "sha_b"}],
        lb_dates,
    )
    ledger.consume_cohort(
        "cohort_verified",
        lambda _info: {
            ("verified", "A", "sha"): JudgeVerdict("verified", "test", "combined", 0.03, 0.99, 2.0, 0.05, 1, True, {"cash": 0.02, "passive_null": 0.015}, {"cash": 0.03, "passive_null": 0.025}),
            ("verified_b", "B", "sha_b"): JudgeVerdict("verified_b", "test", "combined", 0.03, 0.99, 2.0, 0.05, 1, True, {"cash": 0.02, "passive_null": 0.015}, {"cash": 0.03, "passive_null": 0.025}),
        },
    )
    ledger.bind_shadow_arm("verified", arm_id="cand_alpha", track="A")
    ledger.bind_shadow_arm("verified_b", arm_id="cand_alpha", track="B")

    def build(trade_date, quotes, pf_a, pf_b, plan, **kwargs):
        return build_1440_action_card(
            trade_date, quotes, pf_a, pf_b,
            {"track_b_candidate_id": "verified_b", **plan, "candidate_id": "verified"},
            ledger_db=trial_db, shadow_db=shadow_db, **kwargs,
        )

    return build


def test_1440_action_card_step1_sell_step2_buy_and_track_b_idle(verified_card):  # CHANGED
    pf_a, pf_b, quotes = _sample_action_card_inputs()
    card = verified_card("2026-07-06", quotes, pf_a, pf_b, {"target_weights": {"sz.000001": 0.90}, "lcb_gross_h": 0.04})
    assert card.sell_steps[0]["code_6"] == "600030"
    assert card.sell_steps[0]["expected_freed_t0_cash"] > 23900.0
    assert (len(card.buy_steps), card.buy_steps[0]["track"], card.buy_steps[0]["code_6"]) == (1, "A", "000001")
    assert card.track_b_check["idle"] is True
    md = card.to_markdown()
    assert "100% 现金 / 今日无操作" in md
    assert not re.search(r"(?<!\d)0% 现金", md)


def test_1440_action_card_active_track_b_hurdle(verified_card):  # CHANGED
    pf_a, pf_b, quotes = _sample_action_card_inputs()
    card = verified_card("2026-07-06", quotes, pf_a, pf_b, {"target_weights": {"sz.000002": 0.90}, "lcb_gross_h": 0.05})
    track_b_buys = [b for b in card.buy_steps if b["track"] == "B"]
    assert len(track_b_buys) == 1
    assert (track_b_buys[0]["code_6"], track_b_buys[0]["shares"]) == ("000002", 200)
    assert (card.track_b_check["idle"], card.track_b_check["fee_hurdle_ok"]) == (False, True)


def test_tencent_malformed_row_skips_bad_row_keeps_valid_rows():
    def fake_fetcher(url: str, timeout: float) -> str:
        return "\n".join([
            'v_sh600030="1~中信证券~600030~NOT_A_NUMBER~25.30~25.40~12000";',
            'v_sz000001="1~平安银行~000001~11.20";',
            _make_tencent_line("sz000002", "万科A", "000002", "8.50", "8.40", "8.45", "5000"),
        ])

    quotes = fetch_tencent_batch_quotes(["sh.600030", "sz.000001", "sz.000002"], fetcher=fake_fetcher)
    assert list(quotes.keys()) == ["sz.000002"]
    assert quotes["sz.000002"].price == Decimal("8.50")


def test_tencent_rejects_six_fields_before_timestamp():  # CHANGED
    truncated = 'v_sh600030="1~中信证券~600030~25.80~25.30~25.40";'
    assert fetch_tencent_batch_quotes(["sh.600030"], fetcher=lambda *_: truncated) == {}


@pytest.mark.parametrize("bad_ts", ["", "20261204149900", "2026-12-04T99:40:00+08:00", "invalid"])
def test_tencent_invalid_timestamp_cannot_replace_valid_quote(bad_ts):  # CHANGED
    payload = "\n".join([
        _make_tencent_line("sh600030", "中信证券", "600030", "25.80", "25.30", "25.40", "12000"),
        _make_tencent_line("sh600030", "中信证券", "600030", "24.00", "25.30", "25.40", "12000", ts=bad_ts),
    ])
    quote = fetch_tencent_batch_quotes(["sh.600030"], fetcher=lambda *_: payload)["sh.600030"]
    assert (quote.price, quote.beijing_ts) == (Decimal("25.80"), "2026-12-04T14:40:00+08:00")


def test_stale_date_quote_rejected_from_archive_and_session(tmp_path: Path):
    snap_dir = tmp_path / "snaps"
    stale_q = _make_quote("sh.600030", "2026-12-03", 25.00, 24.80)
    fresh_q = _make_quote("sz.000001", "2026-12-04", 11.00, 10.90)
    snap_path = archive_1440_snapshot({"sh.600030": stale_q, "sz.000001": fresh_q}, "2026-12-04", snap_dir)
    loaded = load_1440_snapshot("2026-12-04", snap_dir)
    assert set(loaded.keys()) == {"sz.000001"}
    assert snap_path.exists()

    ledger = ShadowLedger(tmp_path / "stale.db")
    ledger.init_arena(track_a_cash=Decimal("100000.00"))
    summary = ledger.run_shadow_session(
        "2026-12-04",
        {"sh.600030": stale_q, "sz.000001": fresh_q},
        {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 100), ShadowOrderSpec("sz.000001", "BUY", 100)]},
    )
    assert (summary.fills_count, summary.rejects_count) == (1, 1)
    orders = {r["symbol"]: r for r in ledger.get_recent_orders(limit=10)}
    assert (orders["sh.600030"]["status"], orders["sh.600030"]["reject_reason"]) == ("REJECTED", "STALE_QUOTE_DATE")
    assert orders["sz.000001"]["status"] == "FILLED"


@pytest.mark.parametrize("stale_trade_date", ["2026-12-07", ""])
def test_shadow_archive_drops_next_day_quote_bar(tmp_path: Path, stale_trade_date):  # CHANGED
    dt = "2026-12-04"
    ledger = ShadowLedger(tmp_path / "shadow.db")
    ledger.init_arena()
    stale = replace(
        _make_quote("sh.600030", "2026-12-07", 25, 24).to_quote_bar(), trade_date=stale_trade_date
    )
    fresh = _make_quote("sz.000001", dt, 11, 10.9).to_quote_bar()
    snap_dir = tmp_path / "snapshots"
    ledger.run_shadow_session(dt, {stale.symbol: stale, fresh.symbol: fresh}, snapshot_dir=snap_dir)
    assert set(load_1440_snapshot(dt, snap_dir)) == {fresh.symbol}


def test_shadow_session_idempotent_no_double_fill(tmp_path: Path):
    ledger = ShadowLedger(tmp_path / "idem.db")
    ledger.init_arena(track_a_cash=Decimal("100000.00"))
    quotes = {"sh.600030": _make_quote("sh.600030", "2026-12-04", 20.00, 20.00)}
    orders = {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 1000, expected_price=Decimal("20.00"))]}

    s1 = ledger.run_shadow_session("2026-12-04", quotes, orders)
    s2 = ledger.run_shadow_session("2026-12-04", quotes, orders)
    assert (s1.fills_count, s2.fills_count) == (1, 0)
    assert s1.nav_by_track_arm == s2.nav_by_track_arm
    assert ledger.get_portfolio("A", "incumbent").positions["sh.600030"].total_qty == 1000


def test_shadow_retry_cannot_change_next_day_missing_quote_nav(tmp_path: Path):  # CHANGED
    dt, next_dt, sym = "2026-12-04", "2026-12-07", "sh.600030"
    lot = Lot(100, Decimal("10.00"), "2026-11-20", "2026-11-20")
    next_nav = []
    for retry in (False, True):
        ledger = ShadowLedger(tmp_path / f"shadow-{retry}.db")
        ledger.init_arena(track_a_cash=Decimal("994.00"), starting_lots_a=[(sym, lot)])
        original = ledger.run_shadow_session(dt, {sym: _make_quote(sym, dt, 10, 10)})
        if retry:
            repeated = ledger.run_shadow_session(dt, {sym: _make_quote(sym, dt, 15, 10)})
            assert repeated == original
        next_nav.append(ledger.run_shadow_session(next_dt, {}).nav_by_track_arm)
    assert next_nav[0] == next_nav[1]
    assert next_nav[1]["A", "incumbent"] == 1994.0


def test_track_b_init_rejects_two_positions(tmp_path: Path):
    ledger = ShadowLedger(tmp_path / "tb2.db")
    lot1 = Lot(qty=100, cost_price=Decimal("10.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20")
    lot2 = Lot(qty=100, cost_price=Decimal("12.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20")
    with pytest.raises(ValueError, match="N <= 1"):
        ledger.init_arena(starting_lots_b=[("sh.600030", lot1), ("sz.000001", lot2)])


def test_seeded_holdings_baseline_equity_no_phantom_day1_return(tmp_path: Path):
    ledger = ShadowLedger(tmp_path / "seed_eq.db")
    lot = ("sh.600030", Lot(qty=1000, cost_price=Decimal("20.0000"), buy_date="2026-11-20", unlock_after_date="2026-11-20"))
    ledger.init_arena(track_a_cash=Decimal("20000.00"), starting_lots_a=(lot,), started_date="2026-12-04")
    ledger.run_shadow_session("2026-12-04", {"sh.600030": _make_quote("sh.600030", "2026-12-04", 20.00, 20.00)})
    nav_row = ledger.get_nav_series("A", "incumbent")[0]
    assert nav_row["total_equity"] == pytest.approx(40000.0)
    assert nav_row["daily_return"] == pytest.approx(0.0)
    assert nav_row["cum_return"] == pytest.approx(0.0)
    assert nav_row["net_log_nav"] == pytest.approx(0.0)


@pytest.mark.parametrize("legacy_equity, has_cash_arm", [(None, True), ("0.00", False), ("-1.00", True)])
def test_shadow_migrates_seeded_equity_before_first_settlement(tmp_path: Path, legacy_equity, has_cash_arm):  # CHANGED
    db_path = tmp_path / "legacy.db"
    dt, sym = "2026-12-04", "sh.600030"
    lot = Lot(1000, Decimal("20.0000"), "2026-11-20", "2026-11-20")
    ShadowLedger(db_path).init_arena(track_a_cash=Decimal("20000.00"), starting_lots_a=[(sym, lot)])
    with sqlite3.connect(db_path) as conn:
        if legacy_equity is None:
            conn.execute("ALTER TABLE shadow_arms DROP COLUMN initial_equity")
        else:
            conn.execute("UPDATE shadow_arms SET initial_equity = ?", (legacy_equity,))
        if not has_cash_arm:
            conn.execute("DELETE FROM shadow_arms WHERE arm_id = 'cash'")

    ledger = ShadowLedger(db_path)
    ledger.run_shadow_session(dt, {sym: _make_quote(sym, dt, 20, 20)})
    nav_row = ledger.get_nav_series("A", "incumbent")[0]
    assert nav_row["total_equity"] == 40000.0
    assert (nav_row["daily_return"], nav_row["cum_return"], nav_row["net_log_nav"]) == (0.0, 0.0, 0.0)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT DISTINCT initial_equity FROM shadow_arms WHERE track = 'A'").fetchall() == [("40000.00",)]


def test_shadow_gate_hard_floor_60_blocks_45_sessions(tmp_path: Path):
    ledger = ShadowLedger(tmp_path / "floor_v2.db")
    _seed_60d_shadow_returns(ledger, 6, chall_daily=0.004, null_daily=0.0001)
    res = ledger.evaluate_shadow_gate("cand_alpha", track="A")
    assert (res.gate_passed, res.verdict.promoted, res.min_sessions) == (False, False, 15)
    assert any("INSUFFICIENT_SHADOW_SESSIONS:6<15" in r for r in res.reject_reasons)


def test_track_b_checks_use_selected_candidate_not_skipped(verified_card):  # CHANGED
    pf_a, pf_b, quotes = _sample_action_card_inputs()
    card = verified_card(
        "2026-07-06", quotes, pf_a, pf_b,
        {"target_weights": {"sz.000001": 0.60, "sz.000002": 0.40}, "lcb_gross_h": 0.05},
    )
    assert card.track_b_check["idle"] is False
    assert card.track_b_check["top_candidate_symbol"] == "sz.000002"
    assert (card.track_b_check["price_cap_ok"], card.track_b_check["fee_hurdle_ok"]) == (True, True)


@pytest.mark.parametrize("include_transfer_fee", [False, True])
def test_track_b_card_hurdle_uses_allocator_limit_up_notional(include_transfer_fee, verified_card):  # CHANGED
    pf_a, pf_b, quotes = _sample_action_card_inputs()
    card = verified_card(
        "2026-07-06", quotes, pf_a, pf_b,
        {"target_weights": {"sz.000002": 0.90}, "lcb_gross_h": 0.026, "c_uncert": 0.02},
        include_transfer_fee=include_transfer_fee,
    )
    assert [b["shares"] for b in card.buy_steps if b["track"] == "B"] == [200]
    assert card.track_b_check["fee_hurdle_ok"] is True
    # Wave 4: fee ratios are computed from the expected fill notional (prev_close 11.90 x 200 =
    # 2380), not the limit-up sizing notional (13.09 x 200 = 2618).
    round_trip_fees = 11.19 + (0.0476 if include_transfer_fee else 0)
    assert card.track_b_check["required_hurdle"] == pytest.approx(0.021 + round_trip_fees / 2380, abs=1e-5)


def test_1440_action_card_150_share_odd_lot_liquidation(verified_card):  # CHANGED
    pf_a = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("10000.00"), initial_cash=Decimal("100000.00"),
        positions={"sh.600030": PositionState(symbol="sh.600030", lots=[Lot(150, Decimal("20.0000"), "2026-06-01", "2026-06-01")], total_qty=150, sellable_qty=150, avg_cost=Decimal("20.0000"))},
    )
    pf_b = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    quotes = {"sh.600030": _make_quote("sh.600030", "2026-07-06", 24.00, 24.20)}
    card = verified_card("2026-07-06", quotes, pf_a, pf_b, {"target_weights": {}})
    sell = card.sell_steps[0]
    assert (sell["shares"], sell["lots"], sell["odd_lot"]) == (150, 1.5, True)
    assert "150股（含零股清仓）" in sell["broker_text"]


def test_tencent_invalid_tz_offset_does_not_overwrite_valid_quote():
    def fake_fetcher(url: str, timeout: float) -> str:
        return "\n".join([
            _make_tencent_line("sh600030", "中信证券", "600030", "25.80", "25.30", "25.40", "12000", ts="2026-12-04T14:40:00+08:00"),
            _make_tencent_line("sh600030", "中信证券", "600030", "24.00", "25.30", "25.40", "12000", ts="2026-12-04T14:40:00+08:99"),
        ])

    quotes = fetch_tencent_batch_quotes(["sh.600030"], fetcher=fake_fetcher)
    assert quotes["sh.600030"].price == Decimal("25.80")


def test_shadow_retry_already_settled_ignores_missing_price_quotes(tmp_path: Path):
    ledger = ShadowLedger(tmp_path / "retry_empty.db")
    ledger.init_arena(track_a_cash=Decimal("100000.00"))
    dt = "2026-12-04"
    first = ledger.run_shadow_session(
        dt,
        {"sh.600030": _make_quote("sh.600030", dt, 25.00, 24.50)},
        {("A", "incumbent"): [ShadowOrderSpec("sh.600030", "BUY", 100, expected_price=Decimal("25.00"))]},
    )
    retry = ledger.run_shadow_session(dt, {"sh.600030": {"open": 25.00}})
    assert retry.fills_count == 0
    assert retry.nav_by_track_arm == first.nav_by_track_arm


def test_track_b_rejected_entry_surfaces_exact_computed_hurdle(verified_card):  # CHANGED
    pf_a, pf_b, quotes = _sample_action_card_inputs()
    # Wave 4: sz.000002 prev_close=11.90, qty=200 -> fill notional=2380, round-trip fee=11.19 (~0.4702%)
    # With c_uncert=0.02 + vol_drag=0.001 + 0.004702 = 0.025702 (2.570%), LCB=0.0240 (2.40%) is rejected.
    card = verified_card(
        "2026-07-06",
        quotes,
        pf_a,
        pf_b,
        {"target_weights": {"sz.000002": 0.90}, "lcb_gross_h": 0.0240, "c_uncert": 0.02},
    )
    assert card.track_b_check["idle"] is True
    assert card.track_b_check["fee_hurdle_ok"] is False
    assert card.track_b_check["required_hurdle"] == pytest.approx(0.025702, abs=1e-4)
    assert "2.57%" in card.to_markdown()


def test_1440_action_card_rejects_stale_dated_quotes(verified_card):  # CHANGED
    card = verified_card(
        "2026-07-06",
        {"sh.600030": {"price": "10", "prev_close": "10", "trade_date": "2026-07-03"}},
        None,
        None,
        {"target_weights": {"sh.600030": 1.0}, "lcb_gross_h": 0.10},
    )
    assert card.buy_steps == []
    assert card.sell_steps == []
    assert card.track_b_check["reason"] == "STALE_QUOTE_DATE"
    assert any("STALE_QUOTE_DATE" in n for n in card.notes)


def test_1440_action_card_track_b_skips_limit_up_over_cap_candidate(verified_card):  # CHANGED
    card = verified_card(
        "2026-07-06",
        {
            "sh.600030": {"price": "28", "prev_close": "28"},
            "sz.000001": {"price": "10", "prev_close": "10"},
        },
        None,
        None,
        {"target_weights": {"sh.600030": 0.6, "sz.000001": 0.4}, "lcb_gross_h": 0.01, "c_uncert": 0.015, "sigma_daily": 0.06},
    )
    assert [b for b in card.buy_steps if b["track"] == "B"] == []
    assert card.track_b_check["top_candidate_symbol"] == "sz.000001"
    assert card.track_b_check["price_cap_ok"] is True
    assert card.track_b_check["required_hurdle"] == pytest.approx(0.0295, abs=1e-5)
    assert card.track_b_check["reason"] == "ENTRY_HURDLE_NOT_MET:0.0100<=0.0295"
