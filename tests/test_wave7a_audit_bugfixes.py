"""Wave 7A regression tests for the 11 confirmed external-audit real bugs.

Each section pins one audit finding so it can never silently regress:

 1. [Bug #4]   action_card: per-track DEMOTED_SELL_ONLY isolation + Track B sell gate uses
               track_b_verified (never track_a_verified).
 2. [Bug #5]   sandbox TrackBAllocator: deterministic (-weight, symbol) ranking in both the
               sell and buy paths (no equal-weight daily self-churn).
 3. [Bug #7]   engine._is_limit_locked: no future `quote.close` lookahead for intraday matches.
 4. [Bug #8]   events.parse_corp_action_row: NaN ratios can never become magnitude 10.0.
 5. [Bug #9]   LIMIT slippage clamped inside cond bounds, normalize_date_str strips time parts,
               corp_actions pro-rata pending dividend base + bonus-share par value tax base.
 6. [Bug #12]  research live passive_null receives last_rebalance_date (20-day cadence).
 7. [Bug #13]  research run_judge promotions pin the real source code + enforced SHA-256 check
               with a custom strategy_loader.
 8. [Bug #17]  intel CCTV title date filter only inspects the broadcast-date prefix.
 9. [Bug #3]   scheduler 14:40 / 15:30 fetch missing quotes for newly generated plan targets.
10. [Bug #11b] judge evaluate_lockbox <-> seal_cohort cross-window reuse blocked both ways.
11. [Bug #16/#18] cutover backup-before-migrate, run_daily_tick LOCALAPPDATA, publish orphan
               branch creation/push on empty/fresh remotes.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import subprocess
from typing import Any, Dict

import pandas as pd
import pytest

from tapelock import engine as engine_mod
from tapelock import events, intel, publish, research as research_mod
from tapelock.action_card import _build_track_orders, build_1440_action_card
from tapelock.corp_actions import CorporateAction, apply_corporate_action
from tapelock.engine import QuoteBar, try_match
from tapelock.judge import (
    CohortAlreadyConsumedError,
    JudgeVerdict,
    LockboxAlreadyBurnedError,
    TrialLedger,
)
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState
from tapelock.rules import normalize_date_str
from tapelock.sandbox import TrackBAllocator
from tapelock.scheduler import BJT, DailyScheduler, SchedulerConfig
from tapelock.shadow import LiveQuote, ShadowLedger, ShadowOrderSpec, archive_1440_snapshot

REPO_ROOT = Path(__file__).resolve().parents[1]

DT = "2026-07-06"


def _bar(sym: str, dt: str, price: str, prev_close: str, **kw: Any) -> QuoteBar:
    px, ref = Decimal(price), Decimal(prev_close)
    return QuoteBar(
        symbol=sym,
        trade_date=dt,
        open=kw.pop("open", ref),
        price=px,
        prev_close=ref,
        high=kw.pop("high", px),
        low=kw.pop("low", ref),
        close=kw.pop("close", px),
        **kw,
    )


def _quote_dict(sym: str, dt: str, price: float, prev_close: float | None = None) -> Dict[str, Any]:
    ref = price if prev_close is None else prev_close
    return {
        "symbol": sym,
        "trade_date": dt,
        "price": str(price),
        "prev_close": str(ref),
        "open": str(ref),
        "high": str(max(price, ref)),
        "low": str(min(price, ref)),
        "volume": "5000000",
        "amount": str(5000000 * price),
        "adv_20d": str(5000000 * price),
        "in_universe": True,
        "beijing_ts": f"{dt}T14:40:00+08:00",
    }


# ---------------------------------------------------------------------------
# 1. [Bug #4] DEMOTED_SELL_ONLY is strictly per-track
# ---------------------------------------------------------------------------


def _verified_quote(sym: str, dt: str, price: float) -> QuoteBar:
    ref = Decimal(f"{price:.2f}")
    return QuoteBar(
        symbol=sym, trade_date=dt, open=ref, price=ref, prev_close=ref,
        high=ref, low=ref, close=ref, adv_20d=Decimal("100000000.00"), in_universe=True,
    )


def test_track_a_demotion_never_kills_verified_track_b_buy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger_db, shadow_db = tmp_path / "trial_ledger.db", tmp_path / "shadow.db"
    TrialLedger(ledger_db)
    ShadowLedger(shadow_db)
    monkeypatch.setattr(
        "tapelock.mcp_refiner.check_promotion_gate",
        lambda _l, _s, cand_id, **_kw: {"eligible_for_live": True, "reasons": []},
    )
    dt = DT
    pf_a = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("50000.00"), initial_cash=Decimal("1000000.00"),
        positions={
            "sz.000002": PositionState(
                "sz.000002", [Lot(400, Decimal("12.0000"), "2026-06-01", "2026-06-01")], 400, 400, Decimal("12.0000")
            ),
        },
    )
    pf_b = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    quotes = {
        "sz.000002": _quote_dict("sz.000002", dt, 12.00),
        "sh.600030": _quote_dict("sh.600030", dt, 10.00),
    }
    plan = {
        "target_weights": {"sh.600030": 0.98},
        "candidate_id": "cand_a",
        "track_b_candidate_id": "cand_b",
        "lcb_gross_h": 0.2,
        "track_a_demoted": True,
    }
    card = build_1440_action_card(
        dt, quotes, pf_a, pf_b, plan, ledger_db=ledger_db, shadow_db=shadow_db,
    )
    # Track A unwinds its demoted book...
    assert [(s["track"], s["code_6"], s["shares"]) for s in card.sell_steps] == [("A", "000002", 400)]
    # ...while the verified Track B book still gets its buy order (used to be suppressed too).
    assert [(b["track"], b["code_6"]) for b in card.buy_steps] == [("B", "600030")]


def test_track_b_demotion_keeps_verified_track_a_buy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger_db, shadow_db = tmp_path / "trial_ledger.db", tmp_path / "shadow.db"
    TrialLedger(ledger_db)
    ShadowLedger(shadow_db)
    monkeypatch.setattr(
        "tapelock.mcp_refiner.check_promotion_gate",
        lambda _l, _s, cand_id, **_kw: {"eligible_for_live": True, "reasons": []},
    )
    dt = DT
    pf_a = PortfolioState(bot_id="A:incumbent", cash_balance=Decimal("100000.00"), initial_cash=Decimal("100000.00"))
    pf_b = PortfolioState(
        bot_id="B:incumbent", cash_balance=Decimal("100.00"), initial_cash=Decimal("3000.00"),
        positions={
            "sz.000003": PositionState(
                "sz.000003", [Lot(200, Decimal("8.0000"), "2026-06-01", "2026-06-01")], 200, 200, Decimal("8.0000")
            ),
        },
    )
    quotes = {
        "sz.000003": _quote_dict("sz.000003", dt, 8.00),
        "sh.600030": _quote_dict("sh.600030", dt, 10.00),
    }
    plan = {
        "target_weights": {"sh.600030": 0.50},
        "candidate_id": "cand_a",
        "track_b_candidate_id": "cand_b",
        "lcb_gross_h": 0.2,
        "track_b_demoted": True,
    }
    card = build_1440_action_card(dt, quotes, pf_a, pf_b, plan, ledger_db=ledger_db, shadow_db=shadow_db)
    assert [(s["track"], s["code_6"]) for s in card.sell_steps] == [("B", "000003")]
    assert [(b["track"], b["code_6"]) for b in card.buy_steps] == [("A", "600030")]
    assert card.track_b_check["reason"] == "DEMOTED_SELL_ONLY"
    assert card.track_b_check["status_zh"].startswith("已降级")


def test_both_tracks_demoted_still_sell_only(tmp_path: Path) -> None:
    dt = DT
    pf_a = PortfolioState(
        bot_id="A:incumbent", cash_balance=Decimal("0.00"), initial_cash=Decimal("100000.00"),
        positions={
            "sz.000002": PositionState(
                "sz.000002", [Lot(400, Decimal("12.0000"), "2026-06-01", "2026-06-01")], 400, 400, Decimal("12.0000")
            ),
        },
    )
    pf_b = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("0.00"), initial_cash=Decimal("3000.00"))
    quotes = {"sz.000002": _quote_dict("sz.000002", dt, 12.00), "sh.600030": _quote_dict("sh.600030", dt, 10.00)}
    plan = {
        "target_weights": {"sh.600030": 0.98}, "candidate_id": "cand_a",
        "track_b_candidate_id": "cand_b", "demoted": True,
    }
    card = build_1440_action_card(dt, quotes, pf_a, pf_b, plan, ledger_db=tmp_path / "nope.db", shadow_db=tmp_path / "nope2.db")
    assert card.buy_steps == []
    assert [(s["track"], s["shares"]) for s in card.sell_steps] == [("A", 400)]


def test_track_b_sell_gate_uses_track_b_verified_not_track_a() -> None:
    """sells_b must consult plan_meta['track_b_verified']; Track A's flag is irrelevant."""
    dt = DT
    pf_b = PortfolioState(
        bot_id="B:incumbent", cash_balance=Decimal("100.00"), initial_cash=Decimal("3000.00"),
        positions={
            "sz.000001": PositionState(
                "sz.000001", [Lot(100, Decimal("10.0000"), "2026-06-01", "2026-06-01")], 100, 100, Decimal("10.0000")
            ),
        },
    )
    pf_a = PortfolioState(bot_id="A:incumbent", cash_balance=Decimal("1000.00"), initial_cash=Decimal("1000.00"))
    quotes = {"sz.000001": _verified_quote("sz.000001", dt, 10.0)}
    weights = {"sz.000001": 1.0}

    def sells_b_for(track_a_verified: bool, track_b_verified: bool):
        res = _build_track_orders(
            dt, quotes, pf_a, pf_b, Decimal("1000.00"), weights,
            {"track_a_verified": track_a_verified, "track_b_verified": track_b_verified},
            Decimal("0.005"), Decimal("0.03"), False,
        )
        return res["sell_steps_b"]

    # Verified on Track B -> the incumbent slot is kept (no forced exit), regardless of Track A.
    assert sells_b_for(track_a_verified=False, track_b_verified=True) == []
    # Unverified on Track B -> forced exit even though Track A is verified.
    forced = sells_b_for(track_a_verified=True, track_b_verified=False)
    assert [s["code_6"] for s in forced] == ["000001"]


# ---------------------------------------------------------------------------
# 2. [Bug #5] TrackBAllocator deterministic tie-breaking
# ---------------------------------------------------------------------------


def _tb_quote(sym: str, dt: str, price: str = "10.00") -> QuoteBar:
    px = Decimal(price)
    return QuoteBar(
        symbol=sym, trade_date=dt, open=px, price=px, prev_close=px,
        high=px, low=px, close=px, adv_20d=Decimal("100000000.00"), in_universe=True,
    )


def test_track_b_equal_weight_ranking_is_shared_by_sell_and_buy_paths() -> None:
    dt = DT
    weights = {"sh.600000": 0.5, "sz.000001": 0.5}  # equal weights -> tie broken by symbol asc
    quotes = {"sh.600000": _tb_quote("sh.600000", dt), "sz.000001": _tb_quote("sz.000001", dt)}

    # Holding the ascending-first symbol must NOT be sold even at a strict hysteresis threshold,
    # because the buy path also elects that same symbol (used to pick the lexicographically
    # largest symbol in build_sell_orders and the smallest in build_buy_order -> daily churn).
    strict = TrackBAllocator(exit_hysteresis_ratio=1.01)
    pf_small = PortfolioState(
        bot_id="B:incumbent", cash_balance=Decimal("1000.00"), initial_cash=Decimal("3000.00"),
        positions={
            "sh.600000": PositionState(
                "sh.600000", [Lot(100, Decimal("10.0000"), "2026-06-01", "2026-06-01")], 100, 100, Decimal("10.0000")
            ),
        },
    )
    sells, _ = strict.build_sell_orders(
        pf_small, weights, quotes, dt, 1, is_alpha_incumbent=True, track_a_verified=True, is_passive_null=False
    )
    assert sells == []

    # Holding the other equal-weight name: sell path and buy path agree on "sh.600000" as leader,
    # so the runner-up is rotated out and the next session is a stable fixed point.
    pf_large = PortfolioState(
        bot_id="B:incumbent", cash_balance=Decimal("1000.00"), initial_cash=Decimal("3000.00"),
        positions={
            "sz.000001": PositionState(
                "sz.000001", [Lot(100, Decimal("10.0000"), "2026-06-01", "2026-06-01")], 100, 100, Decimal("10.0000")
            ),
        },
    )
    sells_swap, _ = strict.build_sell_orders(
        pf_large, weights, quotes, dt, 1, is_alpha_incumbent=True, track_a_verified=True, is_passive_null=False
    )
    assert [o.symbol for o in sells_swap] == ["sz.000001"]
    pf_empty = PortfolioState(bot_id="B:incumbent", cash_balance=Decimal("3000.00"), initial_cash=Decimal("3000.00"))
    buy, _, reason = strict.build_buy_order(
        pf_empty, weights, quotes, dt, 10, is_alpha_incumbent=True, track_a_verified=True,
        is_passive_null=False, lcb_gross_h=0.2,
    )
    assert reason == "" and buy is not None and buy.symbol == "sh.600000"


# ---------------------------------------------------------------------------
# 3. [Bug #7] no future close lookahead in _is_limit_locked
# ---------------------------------------------------------------------------


def test_is_limit_locked_ignores_future_close_for_intraday_quotes() -> None:
    p = PortfolioState("T1", Decimal("100000.00"))
    # prev_close 10.00 -> limit_up 11.00; intraday print 10.20 with a future locked close 11.00.
    bar = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("10.20"), prev_close=Decimal("10.00"),
        high=Decimal("10.30"), low=Decimal("10.00"), close=Decimal("11.00"), ts="2026-05-06T14:00:00+08:00",
    )
    assert bar.is_closing_auction is False
    dec = try_match(
        OrderRequest(1, "T1", "2026-05-06", "sh.600030", "BUY", "MARKET", 100), bar, p, slippage_rate=Decimal("0"),
    )
    assert dec.status == "FILLED", dec.reject_reason


def test_is_limit_locked_ignores_future_close_for_open_range_orders() -> None:
    p = PortfolioState("T1", Decimal("100000.00"))
    bar = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("10.15"), prev_close=Decimal("10.00"),
        high=Decimal("10.30"), low=Decimal("9.95"), close=Decimal("11.00"),
        ts="2026-05-06T09:31:00+08:00", is_open_tick=True,
    )
    order = OrderRequest(
        1, "T1", "2026-05-06", "sh.600030", "BUY", "OPEN_RANGE", 100,
        cond_low=Decimal("9.90"), cond_high=Decimal("10.30"),
    )
    dec = try_match(order, bar, p, slippage_rate=Decimal("0"))
    assert dec.status == "FILLED", dec.reject_reason


def test_is_limit_locked_still_honours_close_at_closing_auction_and_intraday_bounds() -> None:
    p = PortfolioState("T1", Decimal("100000.00"))
    closing = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("10.20"), prev_close=Decimal("10.00"),
        high=Decimal("11.00"), low=Decimal("10.00"), close=Decimal("11.00"), is_closing_auction=True,
    )
    dec = try_match(
        OrderRequest(1, "T1", "2026-05-06", "sh.600030", "BUY", "MARKET", 100), closing, p, slippage_rate=Decimal("0"),
    )
    assert dec.status == "REJECTED" and "Limit lock" in dec.reject_reason

    # An intraday quote that never traded below limit-up (low == limit_up) is still sealed.
    sealed = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("11.00"), prev_close=Decimal("10.00"),
        high=Decimal("11.00"), low=Decimal("11.00"), close=None, ts="2026-05-06T10:00:00+08:00",
    )
    sealed_dec = try_match(
        OrderRequest(1, "T1", "2026-05-06", "sh.600030", "BUY", "MARKET", 100), sealed, p, slippage_rate=Decimal("0"),
    )
    assert sealed_dec.status == "REJECTED" and "Limit lock" in sealed_dec.reject_reason


# ---------------------------------------------------------------------------
# 4. [Bug #8] events NaN guard
# ---------------------------------------------------------------------------


def test_parse_corp_action_row_rejects_nan_ratios() -> None:
    trading_dates = ["2026-05-06", "2026-05-07", "2026-05-08"]
    row = {
        "code": "sh.600030", "plan_announce_date": "2026-05-06", "ex_date": "2026-05-08",
        "cash_div_per_share": float("nan"),
        "bonus_shares_per_share": float("nan"),
        "transfer_shares_per_share": float("nan"),
    }
    assert events.parse_corp_action_row(row, trading_dates) is None

    partial = {**row, "cash_div_per_share": 0.5}
    feat = events.parse_corp_action_row(partial, trading_dates)
    assert feat is not None
    # NaN bonus/transfer must contribute 0.0, never min(10.0, nan) == 10.0.
    assert feat.magnitude == pytest.approx(0.5)
    assert math.isfinite(feat.magnitude)


# ---------------------------------------------------------------------------
# 5. [Bug #9] LIMIT slippage clamp / date normalization / corp-action tax base
# ---------------------------------------------------------------------------


def test_limit_buy_with_only_cond_low_clamps_slippage_inside_limit() -> None:
    p = PortfolioState("T1", Decimal("100000.00"))
    bar = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("10.00"), prev_close=Decimal("10.00"),
        high=Decimal("10.20"), low=Decimal("9.90"), close=Decimal("10.00"),
    )
    order = OrderRequest(1, "T1", "2026-05-06", "sh.600030", "BUY", "LIMIT", 100, cond_low=Decimal("10.00"))
    dec = try_match(order, bar, p, slippage_rate=Decimal("0.0015"))
    assert dec.status == "FILLED", dec.reject_reason
    assert dec.exec_price == Decimal("10.00")  # never 10.02 above the specified limit


def test_limit_sell_with_only_cond_high_clamps_slippage_inside_limit() -> None:
    pos = PositionState(
        "sh.600030", [Lot(1000, Decimal("9.0000"), "2026-04-01", "2026-04-01")], 1000, 1000, Decimal("9.0000")
    )
    p = PortfolioState("T1", Decimal("10000.00"), positions={"sh.600030": pos})
    bar = QuoteBar(
        "sh.600030", "2026-05-06", open=Decimal("10.00"), price=Decimal("10.00"), prev_close=Decimal("10.00"),
        high=Decimal("10.20"), low=Decimal("9.90"), close=Decimal("10.00"),
    )
    order = OrderRequest(1, "T1", "2026-05-06", "sh.600030", "SELL", "LIMIT", 500, cond_high=Decimal("10.00"))
    dec = try_match(order, bar, p, slippage_rate=Decimal("0.0015"))
    assert dec.status == "FILLED", dec.reject_reason
    assert dec.exec_price == Decimal("10.00")  # never 9.98 below the specified limit


def test_normalize_date_str_always_strips_time_components() -> None:
    assert normalize_date_str(datetime(2026, 1, 5, 14, 40, 0)) == "2026-01-05"
    assert normalize_date_str(pd.Timestamp("2026-01-05 14:40:00")) == "2026-01-05"
    assert normalize_date_str("2026-01-05T14:40:00+08:00") == "2026-01-05"
    assert normalize_date_str("2026-01-05 14:40:00") == "2026-01-05"
    # T+1 bypass guard: a same-day datetime can never look "after" unlock_after_date.
    lot = Lot(100, Decimal("10.0000"), "2026-01-05", "2026-01-05")
    assert lot.is_sellable_on(normalize_date_str(datetime(2026, 1, 5, 14, 40))) is False
    assert lot.is_sellable_on(normalize_date_str(datetime(2026, 1, 6, 0, 0))) is True


def test_corp_action_splits_dividend_tax_base_pro_rata_and_taxes_bonus_par_value() -> None:
    pos = PositionState(
        symbol="sz.000001", lots=[Lot(1000, Decimal("20.0000"), "2026-05-20", "2026-05-20")],
        total_qty=1000, sellable_qty=1000, avg_cost=Decimal("20.0000"),
    )
    act = CorporateAction(
        "2026-06-01", "sz", cash_div_per_share=Decimal("1.00"), bonus_shares_per_share=Decimal("0.10"),
    )
    new_pos, cash = apply_corporate_action(pos, act, "2026-06-01")
    assert cash == Decimal("1000.00")  # only real cash is credited
    assert new_pos.total_qty == 1100
    by_qty = {lot.qty: lot for lot in new_pos.lots}
    # 1000.00 cash dividend + 100 bonus shares * 1.00 RMB par = 1100.00 tax base, allocated pro-rata.
    assert by_qty[1000].pending_cash_div == Decimal("1000.00")
    assert by_qty[100].pending_cash_div == Decimal("100.00")
    assert sum(lot.pending_cash_div for lot in new_pos.lots) == Decimal("1100.00")
    # Selling the bonus lot alone now withholds dividend tax on its allocated base.
    bonus_only = PositionState(symbol="sz.000001", lots=[by_qty[100].copy()], total_qty=100, sellable_qty=100)
    assert engine_mod._estimate_sell_dividend_tax(bonus_only, 100, "2026-06-02") == Decimal("20.00")
    assert engine_mod._estimate_sell_dividend_tax(new_pos, 1100, "2026-06-02") == Decimal("220.00")


def test_corp_action_transfer_shares_lot_carries_allocated_dividend_base() -> None:
    pos = PositionState(
        symbol="sh.600030", lots=[Lot(1000, Decimal("10.0000"), "2026-05-20", "2026-05-20")],
        total_qty=1000, sellable_qty=1000, avg_cost=Decimal("10.0000"),
    )
    act = CorporateAction(
        "2026-06-01", "sh", cash_div_per_share=Decimal("0.50"), transfer_shares_per_share=Decimal("0.20"),
    )
    new_pos, cash = apply_corporate_action(pos, act, "2026-06-01")
    assert cash == Decimal("500.00")
    assert new_pos.total_qty == 1200
    # Transfer (转增) shares are not taxed at par, but the 500.00 cash dividend base is split pro-rata
    # so no lot can be sold tax-free.
    assert sum(lot.pending_cash_div for lot in new_pos.lots) == Decimal("500.00")
    assert any(lot.qty == 200 and lot.pending_cash_div > Decimal("0.00") for lot in new_pos.lots)


# ---------------------------------------------------------------------------
# 6. [Bug #12] live passive_null gets last_rebalance_date
# ---------------------------------------------------------------------------


def _seed_passive_null_position(shadow_db: Path, symbol: str = "sz.000002") -> None:
    ledger = ShadowLedger(shadow_db)
    ledger.init_arena(started_date="2026-11-02")
    with closing(sqlite3.connect(str(shadow_db))) as conn, conn:
        conn.execute(
            "INSERT INTO shadow_positions (track, arm_id, symbol, qty, cost_price, buy_date, unlock_after_date, pending_cash_div) "
            "VALUES ('A', 'passive_null', ?, 100, '10.0000', '2026-11-02', '2026-11-02', '0.00')",
            (symbol,),
        )
        conn.execute("UPDATE shadow_arms SET cash_balance = '10000.00' WHERE track = 'A' AND arm_id = 'passive_null'")
        conn.execute(
            "INSERT INTO shadow_orders (trade_date, track, arm_id, symbol, side, order_type, qty, status, reason, submitted_at) "
            "VALUES ('2026-12-01', 'A', 'passive_null', ?, 'BUY', 'CLOSING_AUCTION', 100, 'FILLED', 'passive_null_rebalance', '2026-12-01T14:40:00+08:00')",
            (symbol,),
        )


def test_orders_for_arm_passes_last_passive_null_rebalance_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shadow_db = tmp_path / "shadow.db"
    _seed_passive_null_position(shadow_db)
    ledger = ShadowLedger(shadow_db)
    import tapelock.strategies.passive_null as pn

    captured: Dict[str, Any] = {}

    def _fake_pn(*, trade_date: str, track: str, portfolio: Any, market_bars: Any, last_rebalance_date: Any = None, **_kw: Any):
        captured["last_rebalance_date"] = last_rebalance_date
        return []

    monkeypatch.setattr(pn, "generate_passive_null_orders", _fake_pn)
    research_mod._orders_for_arm("A", "passive_null", "2026-12-03", tmp_path / "lake", ledger, None, {}, 150, 50)
    assert captured["last_rebalance_date"] == "2026-12-01"


def test_live_passive_null_rebalances_on_20_day_cadence_not_daily(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    _seed_passive_null_position(shadow_db)
    ledger = ShadowLedger(shadow_db)
    bars = {
        "sz.000002": {"symbol": "sz.000002", "trade_date": "2026-12-03", "close": 10.5, "preclose": 10.4,
                      "median_amount_20d": 1.0e8, "amount": 1.0e8, "tradestatus": 1},
        "sh.600030": {"symbol": "sh.600030", "trade_date": "2026-12-03", "close": 10.0, "preclose": 10.0,
                      "median_amount_20d": 9.0e8, "amount": 9.0e8, "tradestatus": 1},
    }
    fresh = research_mod._orders_for_arm("A", "passive_null", "2026-12-03", tmp_path / "lake", ledger, None, bars, 150, 50)
    assert fresh == []  # only 2 business days since the 2026-12-01 rebalance -> no churn

    bars_due = {
        sym: {**bar, "trade_date": "2026-12-31"} for sym, bar in bars.items()
    }
    due = research_mod._orders_for_arm("A", "passive_null", "2026-12-31", tmp_path / "lake", ledger, None, bars_due, 150, 50)
    assert due  # >= 20 business days elapsed -> rebalance orders emitted


# ---------------------------------------------------------------------------
# 7. [Bug #13] run_judge promotion pins real source + SHA enforcement for custom loaders
# ---------------------------------------------------------------------------


def test_register_challenger_arm_pins_judged_source_never_external_placeholder(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).ensure_core_arms()
    code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"
    research_mod._register_challenger_arm(
        shadow_db, "A", "challenger_newstrat", "newstrat",
        {"passed": True, "j_pi": 0.03, "dsr": 0.99, "pbo": 0.05},
        judged_source_code=code,
    )
    expected_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        reg = conn.execute(
            "SELECT source_code, source_sha256 FROM strategy_registry WHERE strategy_id = 'newstrat'"
        ).fetchone()
        binding = conn.execute(
            "SELECT strategy_id, source_sha256, frozen_source_code FROM strategy_arm_bindings "
            "WHERE track = 'A' AND arm_id = 'challenger_newstrat'"
        ).fetchone()
    assert reg == (code, expected_sha)
    assert binding == ("newstrat", expected_sha, code)
    assert "# external" not in binding[2]


def test_pick_plan_spec_enforces_pinned_sha_with_custom_strategy_loader() -> None:
    good_code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_5d']))\n"
    other_code = "def score(panel):\n    return cs_rank(nan_to_num(panel['ret_20d']))\n"
    pinned = {
        "strategy_id": "pinned_strat",
        "source_code": good_code,
        "source_sha256": hashlib.sha256(good_code.encode("utf-8")).hexdigest(),
        "params": {}, "feature_mode": "combined", "tracks": ("A",),
    }
    same_spec = SimpleNamespace(strategy_id="pinned_strat", source_code=good_code, params={},
                                feature_mode="combined", tracks=("A",))
    other_spec = SimpleNamespace(strategy_id="pinned_strat", source_code=other_code, params={},
                                 feature_mode="combined", tracks=("A",))

    # Matching loader code -> pinned (frozen) binding is used.
    assert research_mod._pick_plan_spec("pinned_strat", lambda _s: same_spec, pinned) is pinned
    # Tampered loader code -> refused even though a custom loader was supplied.
    with pytest.raises(ValueError, match="STRATEGY_SOURCE_SHA_MISMATCH"):
        research_mod._pick_plan_spec("pinned_strat", lambda _s: other_spec, pinned)
    # No pinned binding (unbound strategy) -> loader still honoured.
    assert research_mod._pick_plan_spec("pinned_strat", lambda _s: good_spec_or(other_spec), None) is other_spec


def good_spec_or(spec: Any) -> Any:
    return spec


# ---------------------------------------------------------------------------
# 8. [Bug #17] CCTV title date filter keeps policy news with future dates
# ---------------------------------------------------------------------------


def test_cctv_title_date_filter_only_inspects_broadcast_prefix() -> None:
    assert intel._cctv_title_matches_date("2026年7月1日起实施新版办法", "2026-12-08") is True
    assert intel._cctv_title_matches_date("《新闻联播》20261208", "2026-12-08") is True
    assert intel._cctv_title_matches_date("完整版 《新闻联播》20261208", "2026-12-08") is True
    assert intel._cctv_title_matches_date("新闻联播：2025-01-01起施行的政策", "2026-12-08") is True
    assert intel._cctv_title_matches_date("《新闻联播》20261207", "2026-12-08") is False
    assert intel._cctv_title_matches_date("20261207 新闻联播", "2026-12-08") is False


def test_cctv_transcript_keeps_policy_headline_mentioning_future_date(monkeypatch: pytest.MonkeyPatch) -> None:
    date = "2026-12-08"
    day_url = intel.CCTV_XWLB_DAY_URL.format(yyyymmdd="20261208")
    clip = "https://tv.cctv.com/2026/12/08/VIDEpolicy.shtml"
    index_html = f'<li><a href="{clip}">[视频] 2026年7月1日起实施新版管理办法</a></li>'

    def fetch(url, **_kwargs):
        if url == day_url:
            return SimpleNamespace(status_code=200, content=index_html.encode())
        assert url == clip
        page = (
            '<h3>[视频] 2026年7月1日起实施新版管理办法</h3>'
            '<div class="cnt_bd">央视网消息（新闻联播）：国务院常务会议通过新版管理办法，2026年7月1日起施行。</div>'
        )
        return SimpleNamespace(status_code=200, content=page.encode(), url=clip)

    monkeypatch.setattr(intel.requests, "get", fetch)
    items, status, error = intel.collect_cctv_briefing_with_status(date)
    assert (status, error) == ("ok", "")
    assert [item["title"] for item in items] == ["2026年7月1日起实施新版管理办法"]


# ---------------------------------------------------------------------------
# 9. [Bug #3] scheduler fetches missing quotes for new plan / order targets
# ---------------------------------------------------------------------------


def _sched_quote(sym: str, dt: str, price: str = "10.00", ts: str = "") -> LiveQuote:
    px = Decimal(price)
    return LiveQuote(
        symbol=sym, code_6=sym.split(".")[1], name=sym, price=px, prev_close=px, open=px, high=px, low=px,
        volume=Decimal("5000000"), amount=Decimal("100000000.00"), is_suspended=False, is_st=False,
        beijing_ts=ts or f"{dt}T14:40:00+08:00", trade_date=dt,
    )


def test_action_1440_fetches_quotes_for_new_plan_targets(tmp_path: Path) -> None:
    dt = DT
    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date=dt)
    all_quotes = {"sh.600030": _sched_quote("sh.600030", dt)}
    fetched: list[list[str]] = []

    def fetcher(syms):
        syms = list(syms)
        fetched.append(syms)
        return {s: all_quotes[s] for s in syms if s in all_quotes}

    cfg = SchedulerConfig(
        shadow_db=shadow_db, ledger_db=tmp_path / "ledger.db", lake_dir=tmp_path / "lake",
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards",
        dashboard_output=tmp_path / "dash.html", watchlist_symbols=(), dry_run=False,
        now_fn=lambda: datetime(2026, 7, 6, 14, 41, 0, tzinfo=BJT),
        quote_fetcher=fetcher, publish_enabled=False, postclose_lake_enabled=False,
        plan_provider=lambda _dt: {"target_weights": {"sh.600030": 0.98}, "candidate_id": "cand_new"},
    )
    sched = DailyScheduler(cfg)
    out = sched.run_action_1440(dt)
    assert out["quotes_count"] == 1
    assert any("sh.600030" in call for call in fetched)
    assert (tmp_path / "snaps" / f"{dt}.json").exists()


def test_postclose_1530_fetches_missing_quotes_for_new_order_symbols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dt = "2026-12-04"
    monkeypatch.setattr(DailyScheduler, "_rebuild_dashboard", lambda self, d, force_publish=False: {"ok": True})
    monkeypatch.setattr(DailyScheduler, "_run_lake_daily", lambda self, d: {"status": "ok"})
    monkeypatch.setattr("tapelock.scheduler.build_daily_postmortem_summary", lambda *a, **kw: {"review_key": "k", "summary": "s"})

    shadow_db = tmp_path / "shadow.db"
    ShadowLedger(shadow_db).init_arena(started_date=dt)
    all_quotes = {"sh.600030": _sched_quote("sh.600030", dt, "10.00", ts=f"{dt}T14:58:30+08:00")}
    calls = {"n": 0}
    fetched: list[list[str]] = []

    def fetcher(syms):
        syms = list(syms)
        fetched.append(syms)
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("EOD feed unavailable")
        return {s: all_quotes[s] for s in syms if s in all_quotes}

    # A 14:40 snapshot exists but only covers a legacy symbol, never the new target.
    (tmp_path / "snaps").mkdir(parents=True, exist_ok=True)
    archive_1440_snapshot(
        {"sz.000001": _sched_quote("sz.000001", dt, "8.00", ts=f"{dt}T14:41:00+08:00")},
        dt, tmp_path / "snaps", captured_at_bjt=f"{dt}T14:41:00+08:00",
    )
    cfg = SchedulerConfig(
        shadow_db=shadow_db, ledger_db=tmp_path / "ledger.db", lake_dir=tmp_path / "lake",
        snapshot_dir=tmp_path / "snaps", output_dir=tmp_path / "cards",
        dashboard_output=tmp_path / "dash.html", watchlist_symbols=(), dry_run=False,
        now_fn=lambda: datetime(2026, 12, 4, 15, 35, tzinfo=BJT),
        quote_fetcher=fetcher, publish_enabled=False, postclose_lake_enabled=False,
        orders_provider=lambda _dt: {("A", "incumbent"): [
            ShadowOrderSpec(symbol="sh.600030", side="BUY", qty=100, order_type="CLOSING_AUCTION"),
        ]},
    )
    out = DailyScheduler(cfg).run_postclose_1530(dt)
    assert any("sh.600030" in call for call in fetched)
    assert out["fills_count"] >= 1
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        rows = conn.execute(
            "SELECT symbol, status, reject_reason FROM shadow_orders WHERE arm_id = 'incumbent'"
        ).fetchall()
    assert rows and all(r[2] != "MISSING_QUOTE" for r in rows)


# ---------------------------------------------------------------------------
# 10. [Bug #11b] lockbox_burns <-> cohort_seals/cohort_claims window cross-check
# ---------------------------------------------------------------------------


def _lb_dates(n: int = 60) -> list[str]:
    return [f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n)]


def _verdict(cand: str = "cand_1") -> JudgeVerdict:
    return JudgeVerdict(
        candidate_id=cand, strategy_family="fam", feature_mode="combined", j_pi=0.03, dsr=0.99,
        sample_sr=2.0, pbo=0.05, n_trials=1, promoted=True,
        pairwise_lcb={"cash": 0.02}, pairwise_mean={"cash": 0.03},
    )


def test_legacy_lockbox_burn_blocks_cohort_seal_on_the_same_window(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    dates = _lb_dates(60)
    ledger.evaluate_lockbox(
        strategy_family="fam_legacy", candidate_id="legacy_cand", lockbox_dates=dates, eval_fn=_verdict,
    )
    overlapping = dates[20:] + [f"2026-04-{d:02d}" for d in range(1, 21)]
    assert len(overlapping) == 60
    with pytest.raises((CohortAlreadyConsumedError, LockboxAlreadyBurnedError)):
        ledger.seal_cohort(
            "cohort_after_burn",
            [{"candidate_id": "c1", "track": "A", "policy_hash": "h1"}],
            overlapping,
        )
    # A disjoint window stays sealable.
    disjoint = [f"2026-0{m}-{d:02d}" for m in (5, 6, 7) for d in range(1, 21)]
    seal = ledger.seal_cohort(
        "cohort_disjoint", [{"candidate_id": "c1", "track": "A", "policy_hash": "h1"}], disjoint,
    )
    assert seal["cohort_id"] == "cohort_disjoint"


def test_legacy_lockbox_burn_blocks_other_family_reusing_the_window(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    dates = _lb_dates(60)
    ledger.evaluate_lockbox(
        strategy_family="fam_a", candidate_id="cand_a", lockbox_dates=dates, eval_fn=_verdict,
    )
    with pytest.raises(LockboxAlreadyBurnedError):
        ledger.evaluate_lockbox(
            strategy_family="fam_b", candidate_id="cand_b", lockbox_dates=dates, eval_fn=_verdict,
        )


def test_sealed_cohort_blocks_legacy_lockbox_on_the_same_window(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    dates = _lb_dates(60)
    ledger.seal_cohort(
        "cohort_first", [{"candidate_id": "c1", "track": "A", "policy_hash": "h1"}], dates,
    )
    called = {"n": 0}

    def _eval():
        called["n"] += 1
        return _verdict()

    with pytest.raises(LockboxAlreadyBurnedError):
        ledger.evaluate_lockbox(
            strategy_family="fam_after_seal", candidate_id="cand_after", lockbox_dates=dates, eval_fn=_eval,
        )
    assert called["n"] == 0


def test_find_overlapping_cohort_reports_burned_lockbox_window(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger.db")
    dates = _lb_dates(60)
    ledger.evaluate_lockbox(
        strategy_family="fam_burn", candidate_id="cand_burn", lockbox_dates=dates, eval_fn=_verdict,
    )
    found = ledger.find_overlapping_cohort(dates[10], dates[-1])
    assert found is not None
    assert found["cohort_id"] is None
    assert found["strategy_family"] == "fam_burn"
    assert (found["lockbox_start"], found["lockbox_end"]) == (dates[0], dates[-1])


# ---------------------------------------------------------------------------
# 11. [Bug #16] + [Bug #18] scripts & publisher first-time orphan push
# ---------------------------------------------------------------------------


def test_cutover_backs_up_shadow_db_before_migrate() -> None:
    ps1 = (REPO_ROOT / "scripts" / "cutover_from_ashare_sim.ps1").read_text(encoding="utf-8")
    idx_backup = ps1.index("src.backup(dst)")
    idx_migrate = ps1.index("'tapelock.cli', 'migrate'")
    assert idx_backup < idx_migrate
    assert "shadow_pre_cutover_" in ps1


def test_run_daily_tick_uses_localappdata_pages_repo() -> None:
    ps1 = (REPO_ROOT / "scripts" / "run_daily_tick.ps1").read_text(encoding="utf-8")
    assert "$pagesRepo = Join-Path $env:LOCALAPPDATA 'TapeLock\\gh_pages_repo'" in ps1
    assert "C:\\Users\\gx293" not in ps1


def _git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(cwd) if cwd else None, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=True,
    )


def _init_empty_remote(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)
    return remote


def test_publish_first_time_orphan_push_to_empty_remote(tmp_path: Path) -> None:
    remote = _init_empty_remote(tmp_path)
    repo = tmp_path / "gh_pages_repo"
    html = tmp_path / "dash.html"
    html.write_text("<html>v1</html>", encoding="utf-8")
    res = publish.publish_to_github_pages(
        html, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0,
    )
    assert res["ok"] is True, res
    assert _git(["-C", str(remote), "show", "gh-pages:index.html"]).stdout == "<html>v1</html>"


@pytest.mark.parametrize("repo_state", ["fresh_init_main", "clone_of_empty_remote", "unborn_gh_pages"])
def test_publish_first_time_orphan_handles_fresh_repo_states(tmp_path: Path, repo_state: str) -> None:
    remote = _init_empty_remote(tmp_path)
    repo = tmp_path / "gh_pages_repo"
    if repo_state == "fresh_init_main":
        repo.mkdir(parents=True)
        _git(["init", "-q"], repo)
        _git(["symbolic-ref", "HEAD", "refs/heads/main"], repo)
    elif repo_state == "clone_of_empty_remote":
        subprocess.run(
            ["git", "clone", "-q", str(remote), str(repo)], check=True, capture_output=True, text=True,
        )
    else:
        repo.mkdir(parents=True)
        _git(["init", "-q", "--initial-branch=gh-pages"], repo)
        # A stale untracked deploy artifact must not block the first orphan commit.
        (repo / "index.html").write_text("<html>stale</html>", encoding="utf-8")

    html = tmp_path / "dash.html"
    html.write_text("<html>fresh</html>", encoding="utf-8")
    res = publish.publish_to_github_pages(
        html, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0,
    )
    assert res["ok"] is True, res
    assert _git(["-C", str(remote), "show", "gh-pages:index.html"]).stdout == "<html>fresh</html>"
    # Second publish amends the same orphan tip (never creates a stray second root commit).
    html.write_text("<html>fresh-v2</html>", encoding="utf-8")
    res2 = publish.publish_to_github_pages(
        html, repo_dir=repo, remote_url=remote.as_posix(), branch="gh-pages", min_interval_sec=0,
    )
    assert res2["ok"] is True, res2
    assert _git(["-C", str(remote), "show", "gh-pages:index.html"]).stdout == "<html>fresh-v2</html>"
    assert _git(["-C", str(remote), "rev-list", "--count", "gh-pages"]).stdout.strip() == "1"


def _cp(args: list[str], rc: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args, rc, stdout, stderr)


class _RecordingGit:
    """Minimal git_runner stub that serves scripted responses and records every invocation."""

    def __init__(self, rules: list[tuple[str, subprocess.CompletedProcess]]):
        self.rules = rules
        self.calls: list[list[str]] = []

    def __call__(self, repo_dir: Path, args: list[str], timeout: int = 45) -> subprocess.CompletedProcess:
        joined = " ".join(args)
        self.calls.append(list(args))
        for pattern, result in self.rules:
            if pattern in joined:
                if callable(result):
                    return result(args)
                return result
        return _cp(list(args), 0)


def test_ensure_branch_checked_out_repoints_unborn_head_without_orphan(tmp_path: Path) -> None:
    git = _RecordingGit([
        ("symbolic-ref --short HEAD", _cp([], 0, "main\n")),
        ("show-ref --verify --quiet refs/heads/gh-pages", _cp([], 1)),
        ("fetch origin +refs/heads/gh-pages", _cp([], 128, stderr="fatal: couldn't find remote ref\n")),
        ("ls-remote --exit-code origin refs/heads/gh-pages", _cp([], 2)),
        ("rev-parse --verify --quiet HEAD", _cp([], 1)),
        ("checkout -B gh-pages", _cp([], 0)),
    ])
    publish._ensure_branch_checked_out(tmp_path, "gh-pages", git_runner=git)
    called = [" ".join(c) for c in git.calls]
    assert not any("--orphan" in c for c in called)
    assert "checkout -B gh-pages" in called


def test_fetch_remote_branch_treats_empty_ls_remote_as_absent(tmp_path: Path) -> None:
    git = _RecordingGit([
        ("fetch origin +refs/heads/gh-pages", _cp([], 128, stderr="fatal: couldn't find remote ref\n")),
        ("ls-remote --exit-code origin refs/heads/gh-pages", _cp([], 0, stdout="")),  # empty output, rc 0
    ])
    assert publish._fetch_remote_branch(tmp_path, "gh-pages", git_runner=git) is False
    # ...and the caller must never attempt checkout -B against a missing tracking ref.
    git2 = _RecordingGit([
        ("symbolic-ref --short HEAD", _cp([], 0, "main\n")),
        ("show-ref --verify --quiet refs/heads/gh-pages", _cp([], 1)),
        ("fetch origin +refs/heads/gh-pages", _cp([], 128, stderr="fatal: couldn't find remote ref\n")),
        ("ls-remote --exit-code origin refs/heads/gh-pages", _cp([], 0, stdout="")),
        ("rev-parse --verify --quiet HEAD", _cp([], 0, "deadbeef\n")),
        ("checkout --orphan gh-pages", _cp([], 0)),
        ("reset", _cp([], 0)),
    ])
    publish._ensure_branch_checked_out(tmp_path, "gh-pages", git_runner=git2)
    called = [" ".join(c) for c in git2.calls]
    assert not any(c.startswith("checkout -f -B") or c.startswith("checkout -B") for c in called)
    assert "checkout --orphan gh-pages" in called


def test_first_time_push_retries_with_lease_on_rejected_fresh_remote(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    pushes: list[str] = []

    def _push(args: list[str]) -> subprocess.CompletedProcess:
        joined = " ".join(args)
        pushes.append(joined)
        if "--force-with-lease" in joined:
            return _cp(args, 0)
        if joined.startswith("push -u origin gh-pages"):
            return _cp(args, 1, stderr="! [rejected] gh-pages -> gh-pages (fetch first)\nerror: failed to push\n")
        return _cp(args, 0)

    git = _RecordingGit([
        ("push -u origin gh-pages", _push),
        ("push -u --force-with-lease origin gh-pages", _push),
        ("fetch origin +refs/heads/gh-pages", _cp([], 0)),
        ("rev-parse --verify --quiet refs/remotes/origin/gh-pages", _cp([], 0, "abc123\n")),
        ("commit --author=", _cp([], 0)),
        ("add -A", _cp([], 0)),
    ])
    publish._commit_and_push_pages(repo, "gh-pages", False, "Ethereal", "e@example.com", git)
    assert len(pushes) == 2
    assert "--force-with-lease" in pushes[1]
