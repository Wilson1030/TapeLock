"""Comprehensive P0 unit tests for China A-share Main Board market physics."""

from decimal import Decimal
import pytest

from tapelock.corp_actions import (
    CorporateAction,
    apply_corporate_action,
    apply_corporate_action_to_portfolio,
    calc_dividend_tax,
    calc_ex_rights_ref_price,
)
from tapelock.engine import (
    MissingSettlePriceError,
    apply_fill,
    compute_reserved_cash,
    match_batch,
    settle_eod_nav,
    try_match,
    unlock_t1_positions,
)
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.rules import calc_fee, get_price_limits, is_main_board_stock


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("sh.600601", True),
        ("sz.000001", True),
        ("SZ.002815", True),
        ("600601", False),
        ("000001", False),
        ("sh.000001", False),
        ("sz.600000", False),
        ("sz.300750", False),
        ("sh.688001", False),
        ("sh.510050", False),
        ("sz.159915", False),
        ("bj.430047", False),
        ("sh.\uff16\uff10\uff10\uff10\uff13\uff10", False),
        ("sz.\uff10\uff10\uff10\uff10\uff10\uff11", False),
        ("\uff16\uff10\uff10\uff10\uff13\uff10", False),
    ],
)
def test_is_main_board_stock_strict_exchange_prefix(code: str, expected: bool):
    assert is_main_board_stock(code) is expected


@pytest.mark.parametrize(
    ("exchange", "dt", "ref", "event_type", "is_st", "day_idx", "expected"),
    [
        ("sh", "1990-12-19", Decimal("185.30"), "NORMAL", False, None, (None, None)),
        ("sz", "1996-12-15", Decimal("10.00"), "NORMAL", False, None, (None, None)),
        ("sh", "1996-12-16", Decimal("10.00"), "NORMAL", False, None, (Decimal("11.00"), Decimal("9.00"))),
        ("sz", "2024-05-10", Decimal("10.05"), "NORMAL", False, None, (Decimal("11.06"), Decimal("9.05"))),
        ("sh", "1998-04-21", Decimal("10.00"), "NORMAL", True, None, (Decimal("11.00"), Decimal("9.00"))),
        ("sh", "1998-04-22", Decimal("10.00"), "NORMAL", True, None, (Decimal("10.50"), Decimal("9.50"))),
        ("sz", "2026-07-05", Decimal("10.00"), "NORMAL", True, None, (Decimal("10.50"), Decimal("9.50"))),
        ("sh", "2026-07-06", Decimal("10.00"), "NORMAL", True, None, (Decimal("11.00"), Decimal("9.00"))),
        ("sz", "2026-07-06", Decimal("10.00"), "RISK_WARNING", False, None, (Decimal("11.00"), Decimal("9.00"))),
        ("sh", "2024-06-01", Decimal("20.00"), "IPO", False, 1, (None, None)),
        ("sh", "2024-06-01", Decimal("20.00"), "IPO", False, 5, (None, None)),
        ("sh", "2024-06-01", Decimal("20.00"), "IPO", False, 6, (Decimal("22.00"), Decimal("18.00"))),
        ("sz", "2021-06-01", Decimal("10.00"), "IPO", False, 1, (Decimal("14.40"), Decimal("6.40"))),
        ("sh", "2025-05-01", Decimal("1.20"), "DELISTING_DAY1", False, None, (None, None)),
        ("sz", "2025-05-01", Decimal("5.00"), "RELISTING_DAY1", False, None, (None, None)),
    ],
)
def test_bitemporal_price_limits(exchange, dt, ref, event_type, is_st, day_idx, expected):
    got = get_price_limits(exchange, dt, ref, event_type, is_st=is_st, trading_day_index=day_idx)
    assert got == expected


def test_calc_fee_exact_decimal():
    assert calc_fee(Decimal("10000.00"), "BUY") == Decimal("5.00")
    assert calc_fee(Decimal("100000.00"), "BUY") == Decimal("25.00")
    assert calc_fee(Decimal("100000.00"), "SELL") == Decimal("75.00")
    assert calc_fee(Decimal("100000.00"), "SELL", include_transfer_fee=True) == Decimal("76.00")


def test_corp_actions_sh_10_bonus_10_zero_phantom_drawdown():
    p_sh = PortfolioState("T1", Decimal("100000.00"), Decimal("100000.00"))
    dec = try_match(
        OrderRequest(1, "T1", "2026-05-01", "sh.600030", "BUY", "MARKET", 1000),
        QuoteBar("sh.600030", "2026-05-01", Decimal("20.00"), Decimal("20.00"), Decimal("20.00")),
        p_sh,
        slippage_rate=Decimal("0"),
    )
    p_sh = unlock_t1_positions(apply_fill(p_sh, dec, "2026-05-01"), "2026-06-01")
    act_sh = CorporateAction("2026-06-01", "sh", bonus_shares_per_share=Decimal("1.0"))
    assert calc_ex_rights_ref_price(Decimal("20.00"), act_sh) == Decimal("10.00")

    p_ex = apply_corporate_action_to_portfolio(p_sh, "sh.600030", act_sh, "2026-06-01")
    pos = p_ex.positions["sh.600030"]
    assert (pos.total_qty, pos.avg_cost, pos.sellable_qty) == (2000, Decimal("10.0000"), 1000)

    nav = settle_eod_nav(p_ex, "2026-06-01", {"sh.600030": Decimal("10.00")})
    assert nav.total_equity == Decimal("99995.00")
    assert unlock_t1_positions(p_ex, "2026-06-02").positions["sh.600030"].sellable_qty == 2000


def test_corp_actions_sz_unlocks_on_ex_date():
    pos_sz = PositionState(
        symbol="sz.000001",
        lots=[Lot(1000, Decimal("20.0000"), "2026-05-01", "2026-05-01")],
        total_qty=1000,
        sellable_qty=1000,
        avg_cost=Decimal("20.0000"),
    )
    act_sz = CorporateAction("2026-06-01", "sz", bonus_shares_per_share=Decimal("1.0"))
    pos_sz_ex, _ = apply_corporate_action(pos_sz, act_sz, "2026-06-01")
    assert (pos_sz_ex.total_qty, pos_sz_ex.sellable_qty) == (2000, 2000)


@pytest.mark.parametrize(
    ("days", "expected_tax"),
    [(15, Decimal("200.00")), (30, Decimal("200.00")), (31, Decimal("100.00")), (365, Decimal("100.00")), (366, Decimal("0.00"))],
)
def test_calc_dividend_tax_schedule(days: int, expected_tax: Decimal):
    assert calc_dividend_tax(Decimal("1000.00"), days) == expected_tax


def test_dividend_tax_booked_strictly_at_sell_fill():
    p = PortfolioState(
        "T1",
        Decimal("90000.00"),
        Decimal("100000.00"),
        positions={
            "sz.000001": PositionState(
                "sz.000001",
                [Lot(1000, Decimal("10.0000"), "2026-05-01", "2026-05-01")],
                1000,
                1000,
                Decimal("10.0000"),
            )
        },
    )
    act = CorporateAction("2026-05-10", "sz", cash_div_per_share=Decimal("1.00"))
    p_ex = apply_corporate_action_to_portfolio(p, "sz.000001", act, "2026-05-10")
    assert (p_ex.cash_balance, p_ex.total_dividend_tax) == (Decimal("91000.00"), Decimal("0.00"))

    sell_dec = try_match(
        OrderRequest(1, "T1", "2026-05-20", "sz.000001", "SELL", "MARKET", 1000),
        QuoteBar("sz.000001", "2026-05-20", Decimal("9.00"), Decimal("9.00"), Decimal("9.00")),
        p_ex,
        slippage_rate=Decimal("0"),
    )
    assert (sell_dec.status, sell_dec.dividend_tax) == ("FILLED", Decimal("200.00"))
    p_sold = apply_fill(p_ex, sell_dec, "2026-05-20")
    assert (p_sold.total_dividend_tax, p_sold.cash_balance) == (Decimal("200.00"), Decimal("99790.50"))


def test_sell_before_buy_same_day_proceeds():
    p = PortfolioState(
        "T1",
        Decimal("0.00"),
        positions={
            "sh.600030": PositionState(
                "sh.600030",
                [Lot(1000, Decimal("10.0000"), "2026-05-01", "2026-05-01")],
                1000,
                1000,
                Decimal("10.0000"),
            )
        },
    )
    orders = [
        OrderRequest(1, "T1", "2026-05-05", "sz.000001", "BUY", "MARKET", 500),
        OrderRequest(2, "T1", "2026-05-05", "sh.600030", "SELL", "MARKET", 1000),
    ]
    quotes = {
        "sh.600030": QuoteBar("sh.600030", "2026-05-05", Decimal("10.00"), Decimal("10.00"), Decimal("10.00")),
        "sz.000001": QuoteBar("sz.000001", "2026-05-05", Decimal("10.00"), Decimal("10.00"), Decimal("10.00")),
    }
    new_p, decisions = match_batch(orders, quotes, p, "2026-05-05", slippage_rate=Decimal("0"))
    assert [d.side for d in decisions] == ["SELL", "BUY"]
    assert all(d.status == "FILLED" for d in decisions)
    assert (new_p.positions["sz.000001"].total_qty, new_p.positions["sz.000001"].sellable_qty) == (500, 0)


def _sample_portfolio() -> PortfolioState:
    return PortfolioState(
        "T1",
        Decimal("50000.00"),
        positions={
            "sh.600601": PositionState(
                "sh.600601",
                [Lot(500, Decimal("10.0000"), "2026-05-01", "2026-05-01")],
                500,
                500,
                Decimal("10.0000"),
            )
        },
    )


def test_limit_locks_and_sell_only_path():
    p = _sample_portfolio()
    assert try_match(
        OrderRequest(1, "T1", "2026-05-05", "sz.000001", "BUY", "MARKET", 100),
        QuoteBar("sz.000001", "2026-05-05", Decimal("10.50"), Decimal("10.50"), Decimal("10.00"), low=Decimal("11.00")),
        p,
    ).status == "REJECTED"
    assert try_match(
        OrderRequest(2, "T1", "2026-05-05", "sh.600601", "SELL", "MARKET", 500),
        QuoteBar("sh.600601", "2026-05-05", Decimal("9.50"), Decimal("9.50"), Decimal("10.00"), high=Decimal("9.00")),
        p,
    ).status == "REJECTED"
    assert try_match(
        OrderRequest(3, "T1", "2026-05-05", "sh.600601", "BUY", "MARKET", 100),
        QuoteBar("sh.600601", "2026-05-05", Decimal("10.00"), Decimal("10.00"), Decimal("10.00"), in_universe=False),
        p,
    ).status == "REJECTED"
    assert try_match(
        OrderRequest(4, "T1", "2026-05-05", "sh.600601", "SELL", "MARKET", 500),
        QuoteBar("sh.600601", "2026-05-05", Decimal("10.00"), Decimal("10.00"), Decimal("10.00"), in_universe=False),
        p,
        slippage_rate=Decimal("0"),
    ).status == "FILLED"


def test_closing_auction_matching():
    p = _sample_portfolio()
    ca_quote = QuoteBar(
        "sz.000001", "2026-05-05", Decimal("10.00"), Decimal("10.20"), Decimal("10.00"),
        close=Decimal("10.25"), is_closing_auction=True, ts="2026-05-05T14:58:00+08:00",
    )
    assert try_match(
        OrderRequest(5, "T1", "2026-05-05", "sz.000001", "BUY", "OPEN_RANGE", 100, Decimal("9.9"), Decimal("10.5")),
        ca_quote,
        p,
    ).status == "WAIT"
    ca_fill = try_match(
        OrderRequest(6, "T1", "2026-05-05", "sz.000001", "BUY", "CLOSING_AUCTION", 100),
        ca_quote,
        p,
        slippage_rate=Decimal("0"),
    )
    assert (ca_fill.status, ca_fill.exec_price) == ("FILLED", Decimal("10.25"))


def test_reserved_cash_trade_date_scoping_and_settle_quality():
    orders = [
        OrderRequest(1, "T1", "2026-05-04", "sh.600030", "BUY", "RANGE", 1000, Decimal("20.0"), Decimal("21.0")),
        OrderRequest(2, "T1", "2026-05-05", "sh.600030", "BUY", "RANGE", 100, Decimal("20.0"), Decimal("21.0")),
    ]
    assert compute_reserved_cash(orders, "2026-05-05") == Decimal("2105.00")

    p = PortfolioState(
        "T1",
        Decimal("10000.00"),
        positions={
            "sh.600030": PositionState(
                "sh.600030", [Lot(100, Decimal("20.0000"), "2026-05-01", "2026-05-01")], 100, 100, Decimal("20.0000")
            )
        },
    )
    with pytest.raises(MissingSettlePriceError):
        settle_eod_nav(p, "2026-05-05", {})
    missing_nav = settle_eod_nav(p, "2026-05-05", {}, allow_missing=True)
    assert (missing_nav.settle_quality, missing_nav.total_equity) == ("MISSING_PRICE", None)
    stale_nav = settle_eod_nav(p, "2026-05-05", {}, stale_close_prices={"sh.600030": Decimal("22.00")})
    assert (stale_nav.settle_quality, stale_nav.total_equity) == ("STALE_CLOSE", Decimal("12200.00"))


def test_ex_rights_ref_price_blocks_buy_at_true_limit_up():
    p = PortfolioState("T1", Decimal("100000.00"))
    # Raw prev_close is 20.00 (10% would be 22.00), but ex_rights_ref_price is 10.00 (true limit_up=11.00)
    bar = QuoteBar(
        "sh.600030",
        "2026-06-01",
        open=Decimal("11.00"),
        price=Decimal("11.00"),
        prev_close=Decimal("20.00"),
        ex_rights_ref_price=Decimal("10.00"),
    )
    dec = try_match(OrderRequest(1, "T1", "2026-06-01", "sh.600030", "BUY", "MARKET", 100), bar, p)
    assert dec.status == "REJECTED"
    assert "Limit lock" in dec.reject_reason
