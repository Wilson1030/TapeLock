"""Verify ten strategy valuations through the migration and rendered dashboard."""

from contextlib import closing
from decimal import Decimal
import re
import sqlite3

import pytest

from tapelock.dashboard import build_dashboard_html, load_dashboard_state
from tapelock.migrate import migrate_ashare_sim
from tests.test_p3_dashboard import _dashboard_client_payload
from tests.test_p4_migration import _create_synthetic_ashare_sim_db


DAY = "2026-12-07"
KEYS = [*(f"A:A{i}" for i in range(1, 8)), *(f"B:B{i}" for i in range(1, 4))]


def _source_settlement(path):
    expected = {}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM positions")
        db.execute("INSERT INTO eod_prices VALUES (?, '000858', 75.13, ?)", (DAY, DAY))
        db.execute("UPDATE review_reports SET title = 'ashare_sim audit', content_md = 'ashare_sim review'")
        db.execute("UPDATE orders SET status = 'FILLED', exec_price = 75.13, filled_at = ? WHERE reason = 'refresh'", (DAY,))
        for i, key in enumerate(KEYS):
            track, arm = key.split(":")
            initial = Decimal(100000 if track == "A" else 3000)
            cash = initial - 2500 + Decimal(i * 181) + Decimal("0.39")
            shares = 100 if i % 2 == 0 else 0
            market = shares * Decimal("75.13")
            equity = cash + market
            pnl = equity - initial
            expected[key] = dict(initial=initial, cash=cash, market=market, total_equity=equity,
                                 net_pnl=pnl, **{"return": round(pnl / initial * 100, 2)})
            db.execute("UPDATE bots SET cash_balance = ? WHERE bot_id = ?", (str(cash), arm))
            if shares:
                db.execute("INSERT INTO positions VALUES (?, '000858', ?, ?, 73.96)", (arm, shares, shares))
            db.execute("INSERT INTO daily_nav VALUES (?, ?, ?, 0, 0, 0, 0)", (DAY, arm, str(equity)))
            db.execute("INSERT INTO daily_equity_breakdown VALUES (?, ?, ?, ?, ?, ?)",
                       (DAY, arm, str(cash), str(market), str(equity), DAY))
    return expected


def _number(text):
    return Decimal(re.sub(r"[^0-9+.-]", "", text.replace("−", "-")))


def _expect_value(locator, value):
    assert _number(locator.inner_text()) == Decimal(str(value)), (locator, locator.inner_text(), value)


def _check_leaderboard(page, view, expected):
    for key, book in expected.items():
        row = page.locator(f'#view-{view} [data-series-key="{key}"]')
        _expect_value(row.locator(".strat-eq"), book["total_equity"])
        _expect_value(row.locator(".strat-ret"), book["return"])


def _check_charts(page, expected, *, hero):
    for mode in ("return", "net_pnl", "total_equity"):
        toggle, metric, key_attr = ("hero-chart", "hero-metric", "hero-series") if hero else ("chart", "metric", "series")
        page.locator(f'[data-{toggle}="{mode}"]').click()
        pane = page.locator(f'[data-{metric}="{mode}"]')
        for key, book in expected.items():
            pill = pane.locator(f'[data-{key_attr}="{key}"]')
            _expect_value(pill.locator("strong"), book[mode])
            if hero:
                pill.hover()
                _expect_value(pane.locator(".tip-compare-row").first.locator(".tip-val"), book[mode])
                _expect_value(page.locator("#hero-focus-equity"), book["total_equity"])
                _expect_value(page.locator("#hero-focus-ret"), book["return"])
                _expect_value(page.locator(".hero-delta-amt"), book["net_pnl"])
                _expect_value(page.locator("#hero-kpi-cash"), book["cash"])
                page.locator("#hero-focus-equity").hover()
        if not hero:
            svg = pane.locator("svg")
            box = svg.bounding_box()
            page.mouse.move(box["x"] + box["width"] * 0.976, box["y"] + box["height"] * 0.5)
            for key, book in expected.items():
                label = pane.locator(f'[data-series="{key}"] span').inner_text()
                tip = pane.locator(".tip-row").filter(has=page.get_by_text(label, exact=True))
                _expect_value(tip.locator("strong"), book[mode])


def _check_tracks(page, expected):
    for track in ("A", "B"):
        page.locator(f'[data-micro-track="{track}"]').click()
        top = sorted((k for k in expected if k.startswith(track)), key=lambda k: -expected[k]["return"])[:3]
        pane = page.locator(f'[data-micro-pane="{track}"]')
        _expect_value(pane.locator(".micro-equity"), expected[top[0]]["total_equity"])
        for key in top:
            row = pane.locator(f'[data-micro-focus="{key}"]')
            _expect_value(row.locator(".micro-bot-nav"), expected[key]["total_equity"])
            _expect_value(row.locator(".micro-bot-ret"), expected[key]["return"])


def _check_positions(page, expected, positions):
    for key, book in expected.items():
        page.locator(f'#view-holdings [data-series-key="{key}"]').click()
        rows = page.locator('#view-holdings tbody tr[data-book]:visible')
        held = [p for p in positions if f"{p['track']}:{p['arm_id']}" == key]
        assert rows.count() == len(held)
        assert sum(_number(r.get_attribute("data-mv")) for r in rows.all()) == book["market"]
        for pos in held:
            code = pos["symbol"].split(".")[-1]
            row = rows.locator(f'xpath=self::tr[@data-code="{code}"]')
            _expect_value(row.locator('td[data-label="浮动盈亏"] strong'), pos["unrealized_pnl"])
            row.locator(".tbl-stock-btn").click()
            modal = page.locator("#stock-modal")
            _expect_value(modal.locator("#sm-price"), pos["live_price"])
            modal_book = modal.locator(f'.sm-hold-row[data-series-key="{key}"]')
            _expect_value(modal_book.locator(".sm-hold-right strong"), pos["unrealized_pnl"])
            assert "ashare_sim" not in modal.inner_text().lower()
            modal.locator("#sm-close").click()


def _visit_tab(page, tab):
    page.locator(f"#tab-{tab}").click()
    assert page.locator(f"#view-{tab}").is_visible()
    assert "ashare_sim" not in page.locator("body").inner_text().lower()


def _check_action(page, expected):
    _check_charts(page, expected, hero=True)
    _check_tracks(page, expected)
    _check_leaderboard(page, "action", expected)
    for review in page.locator(".review-row-btn:visible").all():
        review.click()
        detail = page.locator("#review-modal")
        assert "TapeLock" in detail.locator("#rm-meta").inner_text()
        assert "ashare_sim" not in detail.inner_text().lower()
        detail.locator("#rm-close").click()


def check_rendered_dashboard(page, expected, positions):
    assert page.title() == "TapeLock"
    _visit_tab(page, "action")
    _check_action(page, expected)
    _visit_tab(page, "holdings")
    _check_leaderboard(page, "holdings", expected)
    _check_positions(page, expected, positions)
    _visit_tab(page, "shadow")
    _check_charts(page, expected, hero=False)
    lead = max((key for key in expected if key.startswith("A:")), key=lambda key: expected[key]["return"])
    _expect_value(page.locator(".sky-cum-pill"), expected[lead]["return"])
    _visit_tab(page, "ledger")
    _visit_tab(page, "lake")
    return ["action", "holdings", "shadow", "ledger", "lake"]


@pytest.fixture
def reconciled_dashboard(tmp_path):
    source, target = tmp_path / "source.db", tmp_path / "shadow.db"
    _create_synthetic_ashare_sim_db(source)
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("""INSERT INTO orders
            (trade_date, bot_id, symbol, side, order_type, qty, status, reason, invalidation_rule, created_at)
            VALUES (?, 'A1', '000858', 'BUY', 'MARKET', 100, 'PENDING', 'refresh', '', ?)""", (DAY, DAY))
    migrate_ashare_sim(source, target)
    expected = _source_settlement(source)
    assert not migrate_ashare_sim(source, target).idempotent_noop
    assert migrate_ashare_sim(source, target).idempotent_noop
    with closing(sqlite3.connect(target)) as db:
        assert db.execute("SELECT status, filled_qty, exec_price FROM shadow_orders WHERE reason = 'refresh'").fetchone() == ("FILLED", 100, 75.13)
    state = load_dashboard_state(shadow_db=target, trade_date=DAY, action_card_1440={
        "track_a_summary": {"equity": 999999, "cash": 777777},
        "track_b_summary": {"equity": 999999},
    })
    summary = state.shadow_summary
    document = build_dashboard_html(state)
    return summary, document, expected


def test_incremental_ledger_and_dashboard_reconcile_all_strategies(reconciled_dashboard):
    summary, document, expected = reconciled_dashboard
    payload = _dashboard_client_payload(document)["shadow_summary"]
    assert set(summary["nav_series"]) == set(KEYS)
    for key, book in expected.items():
        track, arm = key.split(":")
        account = summary["tracks"][track][arm]
        fields = {"cash_balance": "cash", "market_value": "market", "total_equity": "total_equity",
                  "cumulative_pnl": "net_pnl", "return_pct": "return"}
        for field, expected_field in fields.items():
            assert Decimal(str(account[field])) == book[expected_field]
        date_idx, ratio, pnl, equity = payload["nav_series"][key][-1]
        assert payload["nav_dates"][date_idx] == DAY
        assert [Decimal(str(ratio)) * 100, Decimal(str(pnl)), Decimal(str(equity))] == [
            book[k] for k in ("return", "net_pnl", "total_equity")
        ]
    assert "<title>TapeLock</title>" in document
    assert "ashare_sim" not in document.lower()


def test_rendered_valuation_all_strategies_and_tabs(tmp_path, reconciled_dashboard):
    summary, document, expected = reconciled_dashboard
    playwright = pytest.importorskip("playwright.sync_api")
    output = tmp_path / "dashboard.html"
    output.write_text(document, encoding="utf-8")
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome")
        except playwright.Error:
            browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.goto(output.as_uri())
        assert len(check_rendered_dashboard(page, expected, summary["positions"])) == 5
        assert errors == []
        browser.close()


def test_incremental_import_preserves_a_locally_executed_book(tmp_path):
    source, target = tmp_path / "source.db", tmp_path / "shadow.db"
    _create_synthetic_ashare_sim_db(source)
    migrate_ashare_sim(source, target)
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("""INSERT INTO shadow_orders
            (trade_date, track, arm_id, symbol, side, order_type, qty, status, filled_qty, submitted_at)
            VALUES (?, 'A', 'A1', 'sz.000858', 'BUY', 'MARKET', 100, 'FILLED', 100, ?)""", (DAY, DAY))
        db.execute("UPDATE shadow_arms SET cash_balance = '51744.10' WHERE arm_id = 'A1'")
        original = db.execute("SELECT * FROM shadow_positions WHERE arm_id = 'A1' ORDER BY lot_id").fetchall()
    _source_settlement(source)
    migrate_ashare_sim(source, target)
    with closing(sqlite3.connect(target)) as db:
        assert db.execute("SELECT cash_balance FROM shadow_arms WHERE arm_id = 'A1'").fetchone() == ("51744.10",)
        assert db.execute("SELECT * FROM shadow_positions WHERE arm_id = 'A1' ORDER BY lot_id").fetchall() == original
