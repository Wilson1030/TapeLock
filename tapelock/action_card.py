"""08:45 Preview and 14:40 Daily 5-Minute Manual Execution Action Card."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from tapelock.engine import settle_eod_nav, unlock_t1_positions
from tapelock.events import EventFeature
from tapelock.models import Lot, OrderRequest, PortfolioState, PositionState, QuoteBar
from tapelock.rules import (
    calc_fee,
    get_price_limits,
    normalize_date_str,
    normalize_main_board_symbol,
    parse_main_board_code,
    q2,
    q4,
    to_decimal,
)
from tapelock.sandbox import (
    TRACK_B_DEFAULT_CAPITAL,
    TRACK_B_MIN_HURDLE,
    TrackAAllocator,
    TrackBAllocator,
    _sizing_reference,
)
from tapelock.shadow import LiveQuote, _quote_matches_trade_date

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def _coerce_position_entry(canon: str, pinfo: Any, trade_date: str) -> Optional[PositionState]:
    if isinstance(pinfo, PositionState):
        return pinfo.copy()
    if not isinstance(pinfo, Mapping):
        return None
    qty = int(pinfo.get("total_qty", pinfo.get("qty", 0)))
    if qty <= 0:
        return None
    sellable = int(pinfo.get("sellable_qty", qty))
    cost = q4(pinfo.get("avg_cost", pinfo.get("cost_price", "0.0000")))
    buy_dt = str(pinfo.get("buy_date", "1990-12-19"))
    unlock_dt = str(pinfo.get("unlock_after_date", "1990-12-19" if sellable >= qty else trade_date))
    return PositionState(
        symbol=canon,
        lots=[Lot(qty=qty, cost_price=cost, buy_date=buy_dt, unlock_after_date=unlock_dt)],
        total_qty=qty,
        sellable_qty=sellable,
        avg_cost=cost,
    )


def _coerce_portfolio(state: Any, default_bot_id: str, default_cash: Decimal, trade_date: str) -> PortfolioState:
    if isinstance(state, PortfolioState):
        return unlock_t1_positions(state, trade_date)
    if state is None:
        return PortfolioState(bot_id=default_bot_id, cash_balance=q2(default_cash), initial_cash=q2(default_cash))
    if not isinstance(state, Mapping):
        raise TypeError(f"Unsupported portfolio state type: {type(state)!r}")

    cash = q2(state.get("cash_balance", default_cash))
    init_cash = q2(state.get("initial_cash", cash))
    positions: Dict[str, PositionState] = {}
    raw_pos = state.get("positions")
    if isinstance(raw_pos, Mapping):
        for sym, pinfo in raw_pos.items():
            canon = normalize_main_board_symbol(str(sym))
            pos = _coerce_position_entry(canon, pinfo, trade_date)
            if pos is not None:
                positions[canon] = pos
    pf = PortfolioState(
        bot_id=str(state.get("bot_id", default_bot_id)),
        cash_balance=cash,
        initial_cash=init_cash,
        positions=positions,
    )
    return unlock_t1_positions(pf, trade_date)


def _coerce_mapping_holding(val: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    qty = int(val.get("total_qty", val.get("qty", 0)))
    if qty <= 0 and not bool(val.get("sell_only", False)):
        return None
    ref_raw = next(
        (val[k] for k in ("ref_close", "prev_close", "close", "live_price", "avg_cost", "cost_price") if val.get(k) is not None),
        None,
    )
    vol_raw = next((val[k] for k in ("daily_vol", "volatility", "atr_pct") if val.get(k) is not None), None)
    tdi_raw = val.get("trading_day_index")
    return {
        "qty": qty,
        "sellable_qty": int(val.get("sellable_qty", qty)),
        "ref_close": float(ref_raw) if ref_raw is not None else None,
        "daily_vol": float(vol_raw) if vol_raw is not None else None,
        "event_type": str(val.get("event_type", "NORMAL")),
        "is_st": bool(val.get("is_st", False)),
        "is_suspended": bool(val.get("is_suspended", False)),
        "is_delisting": bool(val.get("is_delisting", False)),
        "sell_only": bool(val.get("sell_only", False)),
        "trading_day_index": int(tdi_raw) if tdi_raw is not None else None,
        "reason": str(val.get("reason", "")),
    }


def _coerce_holding_entry(val: Any) -> Optional[Dict[str, Any]]:
    if isinstance(val, PositionState):
        if val.total_qty <= 0:
            return None
        return {
            "qty": val.total_qty,
            "sellable_qty": val.sellable_qty,
            "ref_close": float(val.avg_cost) if val.avg_cost > Decimal("0") else None,
            "is_st": False, "is_suspended": False, "is_delisting": False, "sell_only": False,
        }
    if isinstance(val, Mapping):
        return _coerce_mapping_holding(val)
    if isinstance(val, (int, float)) and int(val) > 0:
        return {"qty": int(val), "sellable_qty": int(val), "ref_close": None, "is_st": False, "is_suspended": False, "is_delisting": False, "sell_only": False}
    return None


def _extract_holdings_map(holdings: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(holdings, PortfolioState):
        for sym, pos in holdings.positions.items():
            entry = _coerce_holding_entry(pos)
            if entry is not None:
                out[normalize_main_board_symbol(sym)] = entry
        return out
    if isinstance(holdings, Mapping):
        for sym, val in holdings.items():
            entry = _coerce_holding_entry(val)
            if entry is not None:
                out[normalize_main_board_symbol(str(sym))] = entry
    return out


def _normalize_event_item(ev: Union[EventFeature, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(ev, EventFeature):
        _, code_6 = parse_main_board_code(ev.code)
        return {
            "code": ev.code, "code_6": code_6, "event_type": ev.event_type.value,
            "direction": float(ev.direction), "magnitude": float(ev.magnitude),
            "effective_trade_date": ev.effective_trade_date, "ann_date": ev.ann_date,
            "first_seen_ts": ev.first_seen_ts, "title": ev.title, "source_kind": ev.source_kind,
        }
    canon = normalize_main_board_symbol(str(ev["code"]))
    _, code_6 = parse_main_board_code(canon)
    etype = ev.get("event_type", "RISK_WARNING")
    return {
        "code": canon, "code_6": code_6,
        "event_type": etype.value if hasattr(etype, "value") else str(etype),
        "direction": float(ev.get("direction", 0.0)), "magnitude": float(ev.get("magnitude", 0.0)),
        "effective_trade_date": str(ev.get("effective_trade_date", "")),
        "ann_date": str(ev.get("ann_date", "")), "first_seen_ts": ev.get("first_seen_ts"),
        "title": str(ev.get("title", "")), "source_kind": str(ev.get("source_kind", "CNINFO")),
    }


@dataclass(frozen=True)
class ActionPreview:
    """08:45 pre-market preview with overnight L1 CNINFO events, regime state, and sell-only holdings."""

    trade_date: str
    generated_at: str
    regime_state: Dict[str, Any]
    overnight_events: List[Dict[str, Any]]
    sell_only_holdings: List[Dict[str, Any]]
    holdings_count: int
    summary_zh: str
    conditional_sell_orders: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "generated_at": self.generated_at,
            "regime_state": self.regime_state,
            "overnight_events": self.overnight_events,
            "sell_only_holdings": self.sell_only_holdings,
            "holdings_count": self.holdings_count,
            "summary_zh": self.summary_zh,
            "conditional_sell_orders": self.conditional_sell_orders,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"# TapeLock 08:45 盘前预览 ({self.trade_date})",
            "",
            f"- **生成时间**: {self.generated_at}",
            f"- **市场状态**: {self.summary_zh}",
            f"- **当前持仓数**: {self.holdings_count} 只 | **只卖不买标记**: {len(self.sell_only_holdings)} 只",
            "",
            "## 1. 只卖不买持仓提醒 (ST / 退市整理 / 停牌 / 风险公告)",
        ]
        if not self.sell_only_holdings:
            lines.append("- 无触发只卖不买规则的持仓。")
        else:
            for item in self.sell_only_holdings:
                lines.append(
                    f"- `{item['code_6']}` ({item['symbol']}): 持仓 {item['qty']} 股 (可卖 {item['sellable_qty']} 股) — **{item['reason']}**"
                )
        lines.extend(["", "## 2. 隔夜 L1 CNINFO 公告事件"])
        if not self.overnight_events:
            lines.append("- 今日生效的隔夜公告事件为 0 条。")
        else:
            for ev in self.overnight_events:
                held_tag = " [持仓]" if ev.get("is_held") else ""
                lines.append(
                    f"- `{ev['code_6']}`{held_tag} [{ev['event_type']}] dir={ev['direction']:+.1f} mag={ev['magnitude']:.2f}: {ev['title']}"
                )
        lines.extend(["", "## 3. 盘前卖出条件单建议 (全天有效 · 限涨跌停板内)"])
        if not self.conditional_sell_orders:
            lines.append("- 暂无可卖持仓或参考价缺失，未生成卖出条件单建议。")
        else:
            for item in self.conditional_sell_orders:
                lines.append(
                    f"- `{item['code_6']}` 可卖 {item['sellable_qty']} 股: "
                    f"止损触发 {item['trigger_stop_price']:.2f} (限价下限 {item['limit_floor_price']:.2f}) / "
                    f"止盈触发 {item['trigger_take_profit_price']:.2f} [{item['volatility_basis']}]"
                )
        return "\n".join(lines) + "\n"


def _collect_sell_only_holdings(
    hmap: Mapping[str, Mapping[str, Any]],
    risk_reasons_by_sym: Mapping[str, Sequence[str]],
) -> List[Dict[str, Any]]:
    sell_only: List[Dict[str, Any]] = []
    for sym, info in sorted(hmap.items()):
        _, code_6 = parse_main_board_code(sym)
        reasons: List[str] = []
        if info.get("is_st"):
            reasons.append("ST/*ST 风险警示")
        if info.get("is_delisting"):
            reasons.append("退市风险/整理")
        if info.get("is_suspended"):
            reasons.append("停牌")
        if info.get("sell_only"):
            reasons.append(str(info.get("reason") or "移出买入池(只卖不买)"))
        for rr in risk_reasons_by_sym.get(sym, ()):
            reasons.append(f"L1公告:{rr}")
        if reasons:
            sell_only.append(
                {
                    "symbol": sym,
                    "code_6": code_6,
                    "qty": int(info["qty"]),
                    "sellable_qty": int(info["sellable_qty"]),
                    "reason": "；".join(reasons),
                }
            )
    return sell_only


def _build_regime_summary_zh(dt: str, reg: Mapping[str, Any]) -> str:
    st_pct = "±10% (2026-07-06 新规)" if dt >= "2026-07-06" else "±5% (ST旧规)"
    parts = [f"主板状态: {reg.get('regime_label', '正常状态')}", f"ST涨跌幅: {st_pct}"]
    if reg.get("lagged_dd_120d") is not None:
        parts.append(f"120日回撤: {float(reg['lagged_dd_120d']):.2%}")
    if reg.get("lagged_panic_score") is not None:
        parts.append(f"恐慌度: {float(reg['lagged_panic_score']):.2f}")
    return " | ".join(parts)


def _clamp_to_limits(val: Decimal, lim_dn: Optional[Decimal], lim_up: Optional[Decimal]) -> Decimal:
    px = q2(val)
    if lim_dn is not None:
        px = max(lim_dn, px)
    if lim_up is not None:
        px = min(lim_up, px)
    return px


def _collect_ref_closes(reg: Mapping[str, Any], ref_closes: Optional[Mapping[str, Any]]) -> Dict[str, Decimal]:
    out: Dict[str, Decimal] = {}
    for src_map in (reg.get("ref_closes"), ref_closes):
        if not isinstance(src_map, Mapping):
            continue
        for k, v in src_map.items():
            if v is not None and float(v) > 0:
                out[normalize_main_board_symbol(str(k))] = q2(v)
    return out


def _positive_finite(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    val = float(raw)
    return val if math.isfinite(val) and val > 0 else None


def _conditional_sell_stop_and_floor(
    stop: Decimal, lower: Optional[Decimal], upper: Optional[Decimal],
) -> Tuple[Decimal, Decimal]:  # CHANGED
    if lower is not None and upper is not None and lower.is_finite() and lower < upper:
        lower = q2(lower + Decimal("0.01"))
    stop = _clamp_to_limits(stop, lower, upper)
    return stop, _clamp_to_limits(stop * Decimal("0.995"), lower, upper)


def _conditional_sell_spans(
    ref_val: Decimal, lim_up: Optional[Decimal], sym_vol: Optional[float],
) -> Tuple[Decimal, Decimal, str]:  # CHANGED
    band_half = ((lim_up - ref_val) / ref_val) if (lim_up is not None and lim_up > ref_val) else Decimal("0.10")
    if sym_vol is None:
        return band_half * Decimal("0.45"), band_half * Decimal("0.75"), f"regime_band_scaled(half_band={float(band_half):.4f})"
    vol_dec = to_decimal(sym_vol)
    stop_span = min(max(vol_dec * Decimal("1.5"), Decimal("0.005")), band_half)
    tp_span = min(max(vol_dec * Decimal("2.0"), Decimal("0.010")), band_half)
    return stop_span, tp_span, f"dynamic_vol({float(vol_dec):.4f})"


def _compute_conditional_sell_item(
    dt: str,
    sym: str,
    info: Mapping[str, Any],
    ref_val: Decimal,
    sym_vol: Optional[float],
) -> Optional[Dict[str, Any]]:  # CHANGED
    try:
        ex, code_6 = parse_main_board_code(sym)
    except ValueError:
        ex, code_6 = ("sh" if sym.startswith("sh.") else "sz"), sym.split(".")[-1]
    lim_up, lim_dn = get_price_limits(
        ex,
        dt,
        ref_val,
        str(info.get("event_type", "NORMAL")),
        is_st=bool(info.get("is_st", False)),
        trading_day_index=info.get("trading_day_index"),
    )
    if lim_dn is not None and lim_up is not None and lim_dn >= lim_up:  # CHANGED
        return None
    stop_span, tp_span, vol_basis = _conditional_sell_spans(ref_val, lim_up, sym_vol)
    stop_px, floor_px = _conditional_sell_stop_and_floor(ref_val * (Decimal("1") - stop_span), lim_dn, lim_up)  # CHANGED
    tp_px = _clamp_to_limits(ref_val * (Decimal("1") + tp_span), lim_dn, lim_up)
    return {
        "symbol": sym,
        "code_6": code_6,
        "sellable_qty": int(info["sellable_qty"]),
        "ref_close": float(ref_val),
        "trigger_stop_price": float(stop_px),
        "trigger_take_profit_price": float(tp_px),
        "limit_floor_price": float(floor_px),
        "limit_down": float(lim_dn) if lim_dn is not None else None,
        "limit_up": float(lim_up) if lim_up is not None else None,
        "volatility_basis": vol_basis,
    }


def _normalize_vol_map(reg: Mapping[str, Any]) -> Dict[str, Decimal]:
    vol_raw = reg.get("volatility_by_symbol")
    if not isinstance(vol_raw, Mapping):
        return {}
    out: Dict[str, Decimal] = {}
    for k, raw in vol_raw.items():
        if (v := _positive_finite(raw)) is not None:
            out[normalize_main_board_symbol(str(k))] = v
    return out


def _enrich_holding_from_regime(sym: str, info: Mapping[str, Any], reg: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(info)
    tdi_map = reg.get("trading_day_index_by_symbol")
    if merged.get("trading_day_index") is None and isinstance(tdi_map, Mapping) and sym in tdi_map:
        merged["trading_day_index"] = int(tdi_map[sym])
    st_map = reg.get("is_st_by_symbol")
    if not merged.get("is_st") and isinstance(st_map, Mapping) and sym in st_map:
        merged["is_st"] = bool(st_map[sym])
    ev_map = reg.get("event_type_by_symbol")
    if merged.get("event_type", "NORMAL") == "NORMAL" and isinstance(ev_map, Mapping) and sym in ev_map:
        merged["event_type"] = str(ev_map[sym])
    return merged


def _build_conditional_sell_orders(
    dt: str,
    hmap: Mapping[str, Mapping[str, Any]],
    reg: Mapping[str, Any],
    ref_closes: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    closes_norm = _collect_ref_closes(reg, ref_closes)
    vol_norm = _normalize_vol_map(reg)
    market_vol = _positive_finite(reg.get("market_daily_vol"))

    out: List[Dict[str, Any]] = []
    for sym, raw_info in sorted(hmap.items()):
        info = _enrich_holding_from_regime(sym, raw_info, reg)
        if int(info.get("sellable_qty") or 0) <= 0 or info.get("is_suspended"):
            continue
        raw_ref = closes_norm.get(sym) or _positive_finite(info.get("ref_close"))
        if raw_ref is None:
            continue
        sym_vol = _positive_finite(info.get("daily_vol")) or vol_norm.get(sym) or market_vol
        if (item := _compute_conditional_sell_item(dt, sym, info, q2(raw_ref), sym_vol)) is not None:  # CHANGED
            out.append(item)
    return out


def build_0845_preview(
    trade_date: str,
    events: Sequence[Union[EventFeature, Mapping[str, Any]]],
    holdings: Any,
    regime_state: Optional[Mapping[str, Any]] = None,
    *,
    ref_closes: Optional[Mapping[str, Any]] = None,
) -> ActionPreview:
    """Build the 08:45 pre-market preview from overnight L1 events, holdings, and regime state."""
    dt = normalize_date_str(trade_date)
    if isinstance(holdings, PortfolioState):
        holdings = unlock_t1_positions(holdings, dt)
    hmap = _extract_holdings_map(holdings)
    norm_events: List[Dict[str, Any]] = []
    risk_reasons_by_sym: Dict[str, List[str]] = {}
    for raw_ev in events or ():
        ev = _normalize_event_item(raw_ev)
        ev["is_held"] = ev["code"] in hmap
        norm_events.append(ev)
        if ev["event_type"] == "RISK_WARNING" and ev["direction"] < 0:
            risk_reasons_by_sym.setdefault(ev["code"], []).append(ev["title"] or "风险警示公告")

    norm_events.sort(key=lambda e: (0 if e["is_held"] else 1, e["code"], e["event_type"]))
    reg = dict(regime_state or {})
    return ActionPreview(
        trade_date=dt,
        generated_at=_now_iso_bjt(),
        regime_state=reg,
        overnight_events=norm_events,
        sell_only_holdings=_collect_sell_only_holdings(hmap, risk_reasons_by_sym),
        holdings_count=len(hmap),
        summary_zh=_build_regime_summary_zh(dt, reg),
        conditional_sell_orders=_build_conditional_sell_orders(dt, hmap, reg, ref_closes),
    )


def _opt_q2(val: Any) -> Optional[Decimal]:
    return q2(val) if val is not None else None


def _coerce_quotes_map(
    quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    trade_date: str,
) -> Tuple[Dict[str, QuoteBar], List[str]]:
    out: Dict[str, QuoteBar] = {}
    stale_syms: List[str] = []
    for sym, q in quotes.items():
        canon = normalize_main_board_symbol(sym)
        if not _quote_matches_trade_date(canon, q, trade_date):
            logger.warning("Rejecting stale-date quote for %s on action card %s", canon, trade_date)
            stale_syms.append(canon)
            continue
        if isinstance(q, QuoteBar):
            out[canon] = q
        elif isinstance(q, LiveQuote):
            out[canon] = q.to_quote_bar()
        else:
            out[canon] = QuoteBar(
                symbol=canon,
                trade_date=trade_date,
                open=q2(q.get("open", q["price"])),
                price=q2(q["price"]),
                prev_close=q2(q.get("prev_close", q["price"])),
                high=_opt_q2(q.get("high")),
                low=_opt_q2(q.get("low")),
                close=q2(q.get("close", q["price"])),
                ex_rights_ref_price=_opt_q2(q.get("ex_rights_ref_price")),
                volume=to_decimal(q["volume"]) if q.get("volume") is not None else None,
                amount=_opt_q2(q.get("amount")),
                adv_20d=_opt_q2(q.get("adv_20d")),
                is_suspended=bool(q.get("is_suspended", False)),
                is_st=bool(q.get("is_st", False)),
                event_type=str(q.get("event_type", "NORMAL")),
                trading_day_index=q.get("trading_day_index"),
                in_universe=bool(q.get("in_universe", True)),
                ts=q.get("ts"),
            )
    return out, stale_syms


def _clamp_band(
    low_px: Decimal,
    high_px: Decimal,
    lim_down: Optional[Decimal],
    lim_up: Optional[Decimal],
) -> Tuple[Decimal, Decimal]:
    lo, hi = q2(low_px), q2(high_px)
    if lim_down is not None:
        lo, hi = max(lim_down, lo), max(lim_down, hi)
    if lim_up is not None:
        lo, hi = min(lim_up, lo), min(lim_up, hi)
    return (lo, hi) if lo <= hi else (hi, lo)


def _resolve_limits_for_quote(sym: str, dt: str, q: QuoteBar) -> Tuple[Optional[Decimal], Optional[Decimal]]:
    ref = q.ex_rights_ref_price if (q.ex_rights_ref_price is not None and q.ex_rights_ref_price > Decimal("0")) else q.prev_close
    if ref <= Decimal("0"):
        return None, None
    ex, _ = parse_main_board_code(sym)
    return get_price_limits(ex, dt, ref, q.event_type, is_st=q.is_st, trading_day_index=q.trading_day_index)


def _format_sell_step(
    track: str,
    ord_req: OrderRequest,
    q: QuoteBar,
    dt: str,
    band_pct: Decimal,
    include_transfer_fee: bool,
) -> Dict[str, Any]:
    _, code_6 = parse_main_board_code(ord_req.symbol)
    lim_up, lim_dn = _resolve_limits_for_quote(ord_req.symbol, dt, q)
    ref_px = q.price if q.price > Decimal("0") else q.prev_close
    lo, hi = _clamp_band(ref_px * (Decimal("1") - band_pct), ref_px * (Decimal("1") + band_pct), lim_dn, lim_up)
    qty = int(ord_req.qty)
    odd_lot = qty % 100 != 0
    lots: Union[int, float] = round(qty / 100.0, 2) if odd_lot else (qty // 100)
    qty_label = f"{qty}股（含零股清仓）" if odd_lot else f"{qty}股"
    notional = q2(ref_px * Decimal(qty))
    est_fee = calc_fee(notional, "SELL", include_transfer_fee=include_transfer_fee)
    freed_cash = max(Decimal("0.00"), q2(notional - est_fee))
    return {
        "track": track, "step": 1, "action": "SELL", "action_zh": "先卖",
        "symbol": ord_req.symbol, "code_6": code_6, "shares": qty, "lots": lots, "odd_lot": odd_lot,
        "ref_price": float(ref_px), "limit_band": [float(lo), float(hi)],
        "limit_down": float(lim_dn) if lim_dn is not None else None,
        "limit_up": float(lim_up) if lim_up is not None else None,
        "est_fee": float(est_fee), "expected_freed_t0_cash": float(freed_cash),
        "broker_text": f"[Track {track}] 卖出 {code_6} {qty_label} | 限价 {lo:.2f}~{hi:.2f} | 预计释放T+0现金 ¥{freed_cash:,.2f}",
    }


def _format_buy_step(
    track: str,
    ord_req: OrderRequest,
    q: QuoteBar,
    dt: str,
    band_pct: Decimal,
    gap_abort_pct: Decimal,
    include_transfer_fee: bool,
) -> Dict[str, Any]:
    _, code_6 = parse_main_board_code(ord_req.symbol)
    lim_up, lim_dn = _resolve_limits_for_quote(ord_req.symbol, dt, q)
    ref_px = q.price if q.price > Decimal("0") else q.prev_close
    lo, hi = _clamp_band(ref_px * (Decimal("1") - band_pct), ref_px * (Decimal("1") + band_pct), lim_dn, lim_up)
    base_ref = q.prev_close if q.prev_close > Decimal("0") else ref_px
    gap_abort = q2(base_ref * (Decimal("1") + gap_abort_pct))
    if lim_up is not None:
        gap_abort = min(lim_up, gap_abort)
    notional = q2(ref_px * Decimal(ord_req.qty))
    est_fee = calc_fee(notional, "BUY", include_transfer_fee=include_transfer_fee)
    return {
        "track": track, "step": 2, "action": "BUY", "action_zh": "后买",
        "symbol": ord_req.symbol, "code_6": code_6, "shares": int(ord_req.qty), "lots": int(ord_req.qty) // 100,
        "ref_price": float(ref_px), "limit_band": [float(lo), float(hi)],
        "gap_abort_price": float(gap_abort),
        "limit_down": float(lim_dn) if lim_dn is not None else None,
        "limit_up": float(lim_up) if lim_up is not None else None,
        "est_fee": float(est_fee), "est_total_cost": float(q2(notional + est_fee)),
        "broker_text": (
            f"[Track {track}] 买入 {code_6} {ord_req.qty}股({ord_req.qty // 100}手) | "
            f"限价 {lo:.2f}~{hi:.2f} | 高开撤单价 >{gap_abort:.2f} | 预估手续费 ¥{est_fee:.2f}"
        ),
    }


def _project_post_sell_cash(pf: PortfolioState, sell_steps: Sequence[Mapping[str, Any]]) -> PortfolioState:
    out = pf.copy()
    freed = sum(to_decimal(s["expected_freed_t0_cash"]) for s in sell_steps)
    out.cash_balance = q2(out.cash_balance + freed)
    for s in sell_steps:
        sym = str(s["symbol"])
        qty = int(s["shares"])
        pos = out.positions.get(sym)
        if pos is None:
            continue
        if pos.total_qty <= qty:
            out.positions.pop(sym, None)
        else:
            pos.total_qty -= qty
            pos.sellable_qty = max(0, pos.sellable_qty - qty)
    return out


def _fmt_hurdle_pct(hurdle: float) -> str:
    txt = f"{float(hurdle) * 100.0:.3f}"
    return (txt[:-1] if txt.endswith("0") else txt) + "%"


def _compute_track_b_hurdle(
    buy_ord: Optional[OrderRequest],
    top_sym: Optional[str],
    top_q: Optional[QuoteBar],
    cash_available: Decimal,
    dt: str,
    plan_meta: Mapping[str, Any],
    include_transfer_fee: bool,
) -> Tuple[bool, float]:
    sym = buy_ord.symbol if buy_ord is not None else top_sym
    if sym is None or top_q is None:
        return False, TRACK_B_MIN_HURDLE
    allocator = TrackBAllocator(include_transfer_fee=include_transfer_fee)
    lim_up = allocator.resolve_limit_up(sym, dt, top_q)
    if lim_up is None:
        return False, TRACK_B_MIN_HURDLE
    qty = buy_ord.qty if buy_ord is not None else allocator.max_affordable_lots_at_limit(cash_available, lim_up, trade_date=dt)
    if qty < 100:
        return False, TRACK_B_MIN_HURDLE
    # Align with sandbox.py: fee ratios come from the expected fill notional, not the limit-up price.
    fill_px = _sizing_reference(top_q) if top_q is not None else None
    passed, hurdle, _ = allocator.evaluate_entry_hurdle(
        lim_up, qty, lcb_gross_h=plan_meta.get("lcb_gross_h"),
        c_uncert=float(plan_meta.get("c_uncert", 0.005)),
        horizon_h=int(plan_meta.get("horizon_h", 5)),
        sigma_daily=float(plan_meta.get("sigma_daily", 0.02)),
        fill_px=fill_px, trade_date=dt,
    )
    return passed, hurdle


def _is_track_b_candidate_eligible(
    allocator: TrackBAllocator,
    sym: str,
    q: Optional[QuoteBar],
    cash_available: Decimal,
    dt: str,
) -> bool:
    if q is None or not q.in_universe or q.is_suspended:
        return False
    lim_up = allocator.resolve_limit_up(sym, dt, q)
    if lim_up is None or lim_up > allocator.max_price_rmb:
        return False
    return allocator.max_affordable_lots_at_limit(cash_available, lim_up) >= 100


def _first_affordable_candidate(
    ranked: Sequence[Tuple[str, float]],
    quotes_map: Mapping[str, QuoteBar],
    allocator: TrackBAllocator,
    cash_available: Decimal,
    dt: str,
) -> Optional[Tuple[str, QuoteBar]]:
    for sym, _ in ranked:
        q = quotes_map.get(sym)
        if _is_track_b_candidate_eligible(allocator, sym, q, cash_available, dt):
            return sym, q
    return None


def _select_track_b_diagnostic_candidate(
    buy_ord: Optional[OrderRequest],
    target_weights: Mapping[str, float],
    quotes_map: Mapping[str, QuoteBar],
    allocator: TrackBAllocator,
    cash_available: Decimal,
    dt: str,
) -> Tuple[Optional[str], Optional[QuoteBar], Optional[float], bool]:
    if buy_ord is not None:
        q = quotes_map.get(buy_ord.symbol)
        return buy_ord.symbol, q, (float(q.price) if q is not None else None), True
    ranked = sorted(
        ((s, float(w)) for s, w in target_weights.items() if float(w) > 0.0),
        key=lambda kv: (-kv[1], kv[0]),
    )
    if not ranked:
        return None, None, None, False
    chosen = _first_affordable_candidate(ranked, quotes_map, allocator, cash_available, dt)
    if chosen is not None:
        return chosen[0], chosen[1], float(chosen[1].price), True
    sym = ranked[0][0]
    q = quotes_map.get(sym)
    lim_up = allocator.resolve_limit_up(sym, dt, q) if q is not None else None
    cap_ok = lim_up is not None and lim_up <= allocator.max_price_rmb
    return sym, q, (float(q.price) if q is not None else None), cap_ok


def _demoted_status_label(has_sell_orders: bool, has_positions: bool) -> str:
    if has_sell_orders:
        return "已降级（只卖不买清仓）"
    return "已降级（受限顺延清仓）" if has_positions else "已降级（空仓待激活）"


def _resolve_track_b_status_and_reason(
    buy_ord: Optional[OrderRequest],
    buy_reason: str,
    has_sell_orders: bool,
    has_positions: bool,
    target_weights: Mapping[str, float],
    stale_syms: Sequence[str],
) -> Tuple[str, str]:
    if buy_ord is not None:
        return f"执行买入 {parse_main_board_code(buy_ord.symbol)[1]}", (buy_reason or "PASS")
    eff_reason = buy_reason or "NO_ORDER"
    if eff_reason == "NO_AFFORDABLE_ELIGIBLE_CANDIDATE" and any(s in stale_syms for s in target_weights):
        eff_reason = "STALE_QUOTE_DATE"
    if eff_reason == "DEMOTED_SELL_ONLY":
        return _demoted_status_label(has_sell_orders, has_positions), eff_reason
    if has_sell_orders:
        return "执行卖出", eff_reason
    return ("维持持仓（今日无调仓）" if has_positions else "100% 现金 / 今日无操作"), eff_reason


def _evaluate_track_b_checks(
    dt: str,
    pf_b_after_sell: PortfolioState,
    target_weights: Mapping[str, float],
    quotes_map: Mapping[str, QuoteBar],
    buy_ord: Optional[OrderRequest],
    buy_reason: str,
    has_sell_orders: bool,  # CHANGED
    plan_meta: Mapping[str, Any],
    include_transfer_fee: bool,
    stale_syms: Sequence[str] = (),
) -> Dict[str, Any]:
    allocator = TrackBAllocator(include_transfer_fee=include_transfer_fee)
    lcb_gross_h = plan_meta.get("lcb_gross_h")
    top_sym, top_q, top_px, cap_ok = _select_track_b_diagnostic_candidate(
        buy_ord, target_weights, quotes_map, allocator, pf_b_after_sell.cash_balance, dt
    )
    hurdle_ok, required_hurdle = _compute_track_b_hurdle(
        buy_ord, top_sym, top_q, pf_b_after_sell.cash_balance, dt, plan_meta, include_transfer_fee
    )
    status_zh, eff_reason = _resolve_track_b_status_and_reason(
        buy_ord, buy_reason, has_sell_orders, bool(pf_b_after_sell.positions), target_weights, stale_syms
    )
    return {
        "idle": buy_ord is None,
        "status_zh": status_zh,
        "reason": eff_reason,
        "max_price_rmb": float(allocator.max_price_rmb),
        "top_candidate_symbol": top_sym,
        "top_candidate_price": top_px,
        "price_cap_ok": cap_ok,
        "lcb_gross_h": float(lcb_gross_h) if lcb_gross_h is not None else None,
        "required_hurdle": required_hurdle,
        "fee_hurdle_ok": hurdle_ok,  # CHANGED
        "cash_available": float(pf_b_after_sell.cash_balance),
    }


def _parse_flat_weights(raw_map: Mapping[str, Any]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for k, v in raw_map.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or float(v) <= 0.0:
            continue
        try:
            weights[normalize_main_board_symbol(str(k))] = float(v)
        except ValueError:
            pass
    return weights


def _parse_incumbent_plan(incumbent_plan: Any) -> Tuple[Optional[Dict[str, float]], Dict[str, Any]]:
    if incumbent_plan is None:
        return None, {}
    if not isinstance(incumbent_plan, Mapping):
        raise TypeError(f"Unsupported incumbent_plan type: {type(incumbent_plan)!r}")
    if "target_weights" in incumbent_plan:
        raw_w = incumbent_plan.get("target_weights") or {}
        return {normalize_main_board_symbol(str(k)): float(v) for k, v in raw_w.items() if float(v) > 0.0}, dict(incumbent_plan)
    return _parse_flat_weights(incumbent_plan), dict(incumbent_plan)


@dataclass(frozen=True)
class ActionCard:
    """14:40 daily 5-minute manual execution card (Step-1 SELL -> Step-2 BUY)."""

    trade_date: str
    generated_at: str
    execution_window: str
    estimated_minutes: int
    track_a_summary: Dict[str, Any]
    track_b_summary: Dict[str, Any]
    track_b_check: Dict[str, Any]
    sell_steps: List[Dict[str, Any]] = field(default_factory=list)
    buy_steps: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "generated_at": self.generated_at,
            "execution_window": self.execution_window,
            "estimated_minutes": self.estimated_minutes,
            "track_a_summary": self.track_a_summary,
            "track_b_summary": self.track_b_summary,
            "track_b_check": self.track_b_check,
            "sell_steps": self.sell_steps,
            "buy_steps": self.buy_steps,
            "notes": self.notes,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"# TapeLock 14:40 执行卡 ({self.trade_date})",
            "",
            f"- **窗口**: {self.execution_window} | **预计耗时**: <= {self.estimated_minutes} 分钟 | **顺序**: 严格先卖后买",
            f"- **Track A (大资金)**: 总资产 ¥{self.track_a_summary['equity']:,.2f} | 可用现金 ¥{self.track_a_summary['cash']:,.2f} | 卖单 {self.track_a_summary['sell_count']} / 买单 {self.track_a_summary['buy_count']}",
            f"- **Track B (3,000元)**: 总资产 ¥{self.track_b_summary['equity']:,.2f} | 状态: **{self.track_b_check['status_zh']}** (股价上限 <= ¥{self.track_b_check['max_price_rmb']:.2f}, 费率门槛 >= {_fmt_hurdle_pct(self.track_b_check['required_hurdle'])})",
            "",
            "## Step 1 (先卖 — 释放 T+0 买入资金)",
        ]
        lines.extend([f"- {item['broker_text']}" for item in self.sell_steps] or ["- 今日无卖出委托。"])
        lines.extend(["", "## Step 2 (后买 — 100股整数手 + 高开撤单保护)"])
        lines.extend([f"- {item['broker_text']}" for item in self.buy_steps] or ["- 今日无买入委托。"])  # CHANGED
        if self.track_b_check["idle"]:
            lines.extend(["", f"> **Track B 检查**: {self.track_b_check['status_zh']} (`{self.track_b_check['reason']}`, 费率门槛 `{_fmt_hurdle_pct(self.track_b_check['required_hurdle'])}`)"])
        return "\n".join(lines) + "\n"


def _build_track_orders(
    dt: str,
    quotes_map: Mapping[str, QuoteBar],
    pf_a: PortfolioState,
    pf_b: PortfolioState,
    eq_a: Decimal,
    weights: Mapping[str, float],
    plan_meta: Mapping[str, Any],
    band_dec: Decimal,
    gap_dec: Decimal,
    include_transfer_fee: bool,
) -> Dict[str, Any]:
    alloc_a = TrackAAllocator(include_transfer_fee=include_transfer_fee)
    alloc_b = TrackBAllocator(include_transfer_fee=include_transfer_fee)
    sells_a, oid = alloc_a.build_sell_orders(pf_a, weights, quotes_map, dt, eq_a, 1)
    # NOTE: TrackBAllocator's `track_a_verified` keyword is the allocator's own-track
    # verification gate; Track B must consult `track_b_verified` so a Track A promotion/verification
    # state never gates Track B exits (and vice versa).
    sells_b, oid = alloc_b.build_sell_orders(
        pf_b, weights, quotes_map, dt, oid,
        is_alpha_incumbent=plan_meta.get("is_alpha_incumbent"),
        track_a_verified=bool(plan_meta.get("track_b_verified", False)),
        is_passive_null=bool(plan_meta.get("is_passive_null", False)),
    )
    sell_steps_a = [_format_sell_step("A", o, quotes_map[o.symbol], dt, band_dec, include_transfer_fee) for o in sells_a]
    sell_steps_b = [_format_sell_step("B", o, quotes_map[o.symbol], dt, band_dec, include_transfer_fee) for o in sells_b]
    pf_a_post = _project_post_sell_cash(pf_a, sell_steps_a)
    pf_b_post = _project_post_sell_cash(pf_b, sell_steps_b)

    buys_a, oid = (
        alloc_a.build_buy_orders(
            pf_a_post, weights, quotes_map, dt, eq_a, oid, slippage_rate=float(plan_meta.get("slippage_rate", 0.0015))
        )
        if plan_meta.get("track_a_verified")
        else ([], oid)
    )
    if plan_meta.get("track_b_verified"):
        buy_b, oid, buy_b_reason = alloc_b.build_buy_order(
            pf_b_post, weights, quotes_map, dt, oid,
            is_alpha_incumbent=plan_meta.get("is_alpha_incumbent"),
            track_a_verified=True,
            is_passive_null=bool(plan_meta.get("is_passive_null", False)),
            lcb_gross_h=plan_meta.get("lcb_gross_h"),
            c_uncert=float(plan_meta.get("c_uncert", 0.005)),
            horizon_h=int(plan_meta.get("horizon_h", 5)),
            sigma_daily=float(plan_meta.get("sigma_daily", 0.02)),
        )
    else:
        buy_b = None
        buy_b_reason = str(plan_meta.get("track_b_gate_reason") or "PROMOTION_GATE_REJECTED:TRACK_B_UNVERIFIED")
    buy_steps_a = [_format_buy_step("A", o, quotes_map[o.symbol], dt, band_dec, gap_dec, include_transfer_fee) for o in buys_a]
    buy_steps_b = [_format_buy_step("B", buy_b, quotes_map[buy_b.symbol], dt, band_dec, gap_dec, include_transfer_fee)] if buy_b is not None else []
    return {
        "sell_steps_a": sell_steps_a, "sell_steps_b": sell_steps_b,
        "buy_steps_a": buy_steps_a, "buy_steps_b": buy_steps_b,
        "pf_a_post": pf_a_post, "pf_b_post": pf_b_post,
        "buy_b": buy_b, "buy_b_reason": buy_b_reason,
    }


def _plan_flag_rejection(plan_meta: Mapping[str, Any]) -> Optional[str]:
    if plan_meta.get("track_a_verified") is False or plan_meta.get("is_alpha_incumbent") is False:
        return "PROMOTION_GATE_REJECTED:TRACK_A_UNVERIFIED"
    if plan_meta.get("is_passive_null"):
        return "PROMOTION_GATE_REJECTED:PASSIVE_NULL_BLOCKED"
    return None


def _dbs_exist(ledger_db: Optional[Path], shadow_db: Optional[Path]) -> bool:
    return bool(ledger_db and shadow_db and Path(ledger_db).exists() and Path(shadow_db).exists())


def _is_sell_limit_down_locked(sym: str, dt: str, q: QuoteBar) -> bool:
    _, lim_dn = _resolve_limits_for_quote(sym, dt, q)
    if lim_dn is None:
        return False
    return any(px <= lim_dn for px in (q.price, q.high, q.close) if px is not None)


def _select_demotion_sell_qty(pos: PositionState) -> int:
    if pos.sellable_qty <= 0:
        return 0
    if pos.sellable_qty == pos.total_qty:
        return pos.sellable_qty
    return (pos.sellable_qty // 100) * 100


def _build_track_demotion_sells(
    track: str,
    pf: PortfolioState,
    quotes_map: Mapping[str, QuoteBar],
    dt: str,
    oid: int,
    band_dec: Decimal,
    include_transfer_fee: bool,
    notes: List[str],
) -> Tuple[List[Dict[str, Any]], int]:
    steps: List[Dict[str, Any]] = []
    for sym, pos in sorted(pf.positions.items()):
        if pos.total_qty <= 0:
            continue
        q = quotes_map.get(sym)
        if q is None or q.is_suspended:
            notes.append(f"DEMOTED_SELL_ONLY[{track}]: {sym} 停牌或无当日行情，顺延清仓。")
            continue
        if pos.sellable_qty <= 0:
            notes.append(f"DEMOTED_SELL_ONLY[{track}]: {sym} 受 T+1 锁定（可卖 0 股），顺延至下一交易日卖出。")
            continue
        if _is_sell_limit_down_locked(sym, dt, q):
            notes.append(f"DEMOTED_SELL_ONLY[{track}]: {sym} 跌停封死，顺延至可成交时卖出。")
            continue
        sell_qty = _select_demotion_sell_qty(pos)
        if sell_qty <= 0:
            notes.append(f"DEMOTED_SELL_ONLY[{track}]: {sym} 可卖不足 100 股整手（可卖 {pos.sellable_qty} / 总持仓 {pos.total_qty}），顺延。")
            continue
        ord_req = OrderRequest(oid, pf.bot_id, dt, sym, "SELL", "CLOSING_AUCTION", sell_qty, reason="DEMOTED_SELL_ONLY_UNWIND")
        oid += 1
        steps.append(_format_sell_step(track, ord_req, q, dt, band_dec, include_transfer_fee))
    return steps, oid


def _build_demoted_sell_only_orders(
    dt: str,
    quotes_map: Mapping[str, QuoteBar],
    pf_a: PortfolioState,
    pf_b: PortfolioState,
    demote_a: bool,
    demote_b: bool,
    band_dec: Decimal,
    include_transfer_fee: bool,
    notes: List[str],
    reason: str,
) -> Dict[str, Any]:
    oid = 1
    sell_steps_a, oid = (
        _build_track_demotion_sells("A", pf_a, quotes_map, dt, oid, band_dec, include_transfer_fee, notes)
        if demote_a
        else ([], oid)
    )
    sell_steps_b, oid = (
        _build_track_demotion_sells("B", pf_b, quotes_map, dt, oid, band_dec, include_transfer_fee, notes)
        if demote_b
        else ([], oid)
    )
    return {
        "sell_steps_a": sell_steps_a,
        "sell_steps_b": sell_steps_b,
        "buy_steps_a": [],
        "buy_steps_b": [],
        "pf_a_post": _project_post_sell_cash(pf_a, sell_steps_a),
        "pf_b_post": _project_post_sell_cash(pf_b, sell_steps_b),
        "buy_b": None,
        "buy_b_reason": reason,
    }


def _plan_flag_demoted(plan_meta: Mapping[str, Any], flag_key: str, state_key: str) -> bool:
    return bool(
        plan_meta.get("demoted")
        or plan_meta.get(flag_key)
        or str(plan_meta.get("action_mode") or "").upper() == "DEMOTED_SELL_ONLY"
        or str(plan_meta.get(state_key) or "").upper() == "DEMOTED_SELL_ONLY"
    )


def _query_track_demoted_flags(
    plan_meta: Mapping[str, Any],
    ledger_db: Optional[Path],
) -> Tuple[bool, bool]:
    demote_a = _plan_flag_demoted(plan_meta, "track_a_demoted", "incumbent_state")
    demote_b = _plan_flag_demoted(plan_meta, "track_b_demoted", "track_b_state")
    if ledger_db is None or not Path(ledger_db).exists():
        return demote_a, demote_b
    from tapelock.judge import TrialLedger

    ledger = TrialLedger(Path(ledger_db))
    st_a, st_b = ledger.get_incumbent_state("A"), ledger.get_incumbent_state("B")
    return (
        demote_a or (st_a is not None and st_a.get("state") == "DEMOTED_SELL_ONLY"),
        demote_b or (st_b is not None and st_b.get("state") == "DEMOTED_SELL_ONLY"),
    )


def _check_track_b_plan_gate(
    plan_meta: Mapping[str, Any], ledger_path: Path, shadow_path: Path
) -> Tuple[bool, Optional[str]]:
    track_b_cand = str(plan_meta.get("track_b_candidate_id") or "").strip()
    if not track_b_cand:
        return False, "PROMOTION_GATE_REJECTED:TRACK_B_MISSING_CANDIDATE_ID"
    from tapelock.mcp_refiner import check_promotion_gate

    gate_b = check_promotion_gate(
        ledger_path, shadow_path, track_b_cand,
        challenger_id=plan_meta.get("track_b_challenger_id"), track="B",
        policy_hash=plan_meta.get("track_b_policy_hash"),
    )
    if gate_b.get("eligible_for_live"):
        return True, None
    reasons = ",".join(str(r) for r in (gate_b.get("reasons") or ("NOT_ELIGIBLE",)))
    return False, f"PROMOTION_GATE_REJECTED:TRACK_B:{reasons}"


def _check_track_a_plan_gate(
    plan_meta: Mapping[str, Any], ledger_path: Path, shadow_path: Path
) -> Tuple[bool, Optional[str]]:
    cand_id = str(plan_meta.get("candidate_id") or "").strip()
    if not cand_id:
        return False, "PROMOTION_GATE_REJECTED:MISSING_CANDIDATE_ID"
    from tapelock.mcp_refiner import check_promotion_gate

    gate_a = check_promotion_gate(
        ledger_path, shadow_path, cand_id,
        challenger_id=plan_meta.get("challenger_id"), track="A",
        policy_hash=plan_meta.get("policy_hash"),
    )
    if gate_a.get("eligible_for_live"):
        return True, None
    reasons = ",".join(str(r) for r in (gate_a.get("reasons") or ("NOT_ELIGIBLE",)))
    return False, f"PROMOTION_GATE_REJECTED:{reasons}"


def _verify_plan_promotion_gate(
    plan_meta: Mapping[str, Any],
    ledger_db: Optional[Path],
    shadow_db: Optional[Path],
) -> Dict[str, Any]:
    if (flag_err := _plan_flag_rejection(plan_meta)) is not None:
        return {"track_a_ok": False, "track_b_ok": False, "reason_a": flag_err, "reason_b": flag_err}
    cand_id = str(plan_meta.get("candidate_id") or "").strip()
    track_b_cand = str(plan_meta.get("track_b_candidate_id") or "").strip()
    if not _dbs_exist(ledger_db, shadow_db):
        err = "PROMOTION_GATE_REJECTED:LEDGER_OR_SHADOW_DB_UNAVAILABLE"
        return {
            "track_a_ok": False, "track_b_ok": False,
            "reason_a": (err if cand_id else "PROMOTION_GATE_REJECTED:MISSING_CANDIDATE_ID"),
            "reason_b": (err if track_b_cand else "PROMOTION_GATE_REJECTED:TRACK_B_MISSING_CANDIDATE_ID"),
        }
    ledger_path, shadow_path = Path(ledger_db), Path(shadow_db)
    track_a_ok, reason_a = _check_track_a_plan_gate(plan_meta, ledger_path, shadow_path)
    track_b_ok, reason_b = _check_track_b_plan_gate(plan_meta, ledger_path, shadow_path)
    return {"track_a_ok": track_a_ok, "track_b_ok": track_b_ok, "reason_a": reason_a, "reason_b": reason_b}


def _build_hold_no_plan_orders(
    pf_a: PortfolioState, pf_b: PortfolioState, reason: str = "NO_PLAN_HOLD_EXISTING"
) -> Dict[str, Any]:
    return {
        "sell_steps_a": [], "sell_steps_b": [],
        "buy_steps_a": [], "buy_steps_b": [],
        "pf_a_post": pf_a.copy(), "pf_b_post": pf_b.copy(),
        "buy_b": None, "buy_b_reason": reason,
    }


def _build_verified_notes(gate: Mapping[str, Any]) -> List[str]:
    notes = [
        "严格遵循先卖后买顺序：卖单成交释放 T+0 资金后再提交买单。",
        "高开超过撤单阈值或涨停封死时放弃买入，留存现金。",
    ]
    if not gate["track_a_ok"] and gate["reason_a"]:
        notes.append(f"Track A 晋级门禁拦截：{gate['reason_a']}")
    if not gate["track_b_ok"] and gate["reason_b"]:
        notes.append(f"Track B 晋级门禁拦截：{gate['reason_b']}")
    return notes


def _resolve_plan_orders_and_notes(
    dt: str,
    quotes_map: Mapping[str, QuoteBar],
    pf_a: PortfolioState,
    pf_b: PortfolioState,
    eq_a: Decimal,
    weights: Optional[Dict[str, float]],
    plan_meta: Mapping[str, Any],
    band_pct: float,
    gap_abort_pct: float,
    include_transfer_fee: bool,
    *,
    ledger_db: Optional[Path] = None,
    shadow_db: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
    """Promotion-gated plan flow (no demotion flags involved)."""
    if weights is None:
        return _build_hold_no_plan_orders(pf_a, pf_b), {}, [
            "未提供目标权重计划 (--plan-json)：保持现有持仓不动 (HOLD / 无调仓委托)。",
            "高开超过撤单阈值或涨停封死时放弃买入，留存现金。",
        ]
    gate = _verify_plan_promotion_gate(plan_meta, ledger_db, shadow_db)
    if not gate["track_a_ok"] and not gate["track_b_ok"]:
        msg = gate["reason_a"] or gate["reason_b"] or "PROMOTION_GATE_REJECTED"
        return _build_hold_no_plan_orders(pf_a, pf_b, reason=msg), {}, [
            f"晋级门禁拦截：{msg}（未通过盲测锁盒批次回执与分轨实盘执行一致性裁决，禁止自动下单）。",
            "高开超过撤单阈值或涨停封死时放弃买入，留存现金。",
        ]
    eff_meta = {**plan_meta, "track_a_verified": bool(gate["track_a_ok"]), "track_b_verified": bool(gate["track_b_ok"])}
    if gate["reason_b"]:
        eff_meta["track_b_gate_reason"] = gate["reason_b"]
    res = _build_track_orders(
        dt, quotes_map, pf_a, pf_b, eq_a, weights, eff_meta, to_decimal(band_pct), to_decimal(gap_abort_pct), include_transfer_fee,
    )
    return res, weights, _build_verified_notes(gate)


def _merge_demoted_survivor(
    demoted: Mapping[str, Any],
    normal: Mapping[str, Any],
    demote_a: bool,
    demote_b: bool,
) -> Dict[str, Any]:
    """Merge a per-track DEMOTED_SELL_ONLY result with the surviving track's plan orders."""
    return {
        "sell_steps_a": demoted["sell_steps_a"] if demote_a else normal["sell_steps_a"],
        "sell_steps_b": demoted["sell_steps_b"] if demote_b else normal["sell_steps_b"],
        "buy_steps_a": demoted["buy_steps_a"] if demote_a else normal["buy_steps_a"],
        "buy_steps_b": demoted["buy_steps_b"] if demote_b else normal["buy_steps_b"],
        "pf_a_post": demoted["pf_a_post"] if demote_a else normal["pf_a_post"],
        "pf_b_post": demoted["pf_b_post"] if demote_b else normal["pf_b_post"],
        "buy_b": None if demote_b else normal["buy_b"],
        "buy_b_reason": "DEMOTED_SELL_ONLY" if demote_b else normal["buy_b_reason"],
    }


def _resolve_card_orders_and_notes(
    dt: str,
    quotes_map: Mapping[str, QuoteBar],
    pf_a: PortfolioState,
    pf_b: PortfolioState,
    eq_a: Decimal,
    weights: Optional[Dict[str, float]],
    plan_meta: Mapping[str, Any],
    band_pct: float,
    gap_abort_pct: float,
    include_transfer_fee: bool,
    *,
    ledger_db: Optional[Path] = None,
    shadow_db: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
    demote_a, demote_b = _query_track_demoted_flags(plan_meta, ledger_db)
    if demote_a or demote_b:
        notes = [
            "策略触发降级保护 (DEMOTED_SELL_ONLY)：停止一切风险增仓，按 T+1 与涨跌停物理约束执行合法只卖不买清仓。",
            "清仓恢复现金后，须由新候选策略通过完整 Stage 1（盲测锁盒）与 Stage 2（实盘对齐）门禁方可重新激活。",
        ]
        demoted = _build_demoted_sell_only_orders(
            dt, quotes_map, pf_a, pf_b, demote_a, demote_b, to_decimal(band_pct), include_transfer_fee, notes, "DEMOTED_SELL_ONLY",
        )
        if demote_a and demote_b:
            return demoted, {}, notes
        # Per-track isolation: DEMOTED_SELL_ONLY is strictly scoped to the demoted track. The
        # surviving track keeps its normal promotion-gated plan flow so a Track A demotion never
        # suppresses a verified Track B buy (and vice versa).
        normal_res, normal_weights, normal_notes = _resolve_plan_orders_and_notes(
            dt, quotes_map, pf_a, pf_b, eq_a, weights, plan_meta, band_pct, gap_abort_pct,
            include_transfer_fee, ledger_db=ledger_db, shadow_db=shadow_db,
        )
        merged = _merge_demoted_survivor(demoted, normal_res, demote_a, demote_b)
        return merged, normal_weights, [*notes, *normal_notes]
    return _resolve_plan_orders_and_notes(
        dt, quotes_map, pf_a, pf_b, eq_a, weights, plan_meta, band_pct, gap_abort_pct,
        include_transfer_fee, ledger_db=ledger_db, shadow_db=shadow_db,
    )


def build_1440_action_card(
    trade_date: str,
    quotes: Mapping[str, Union[LiveQuote, QuoteBar, Mapping[str, Any]]],
    track_a_state: Any,
    track_b_state: Any,
    incumbent_plan: Any,
    *,
    include_transfer_fee: bool = False,
    band_pct: float = 0.005,
    gap_abort_pct: float = 0.03,
    ledger_db: Optional[Path] = None,
    shadow_db: Optional[Path] = None,
) -> ActionCard:
    """Build the 14:40 daily 5-minute manual execution card with Step-1 SELL -> Step-2 BUY."""
    dt = normalize_date_str(trade_date)
    quotes_map, stale_syms = _coerce_quotes_map(quotes, dt)
    closes = {sym: q.price for sym, q in quotes_map.items() if not q.is_suspended and q.price > Decimal("0")}
    pf_a = _coerce_portfolio(track_a_state, "track_a", Decimal("1000000.00"), dt)
    pf_b = _coerce_portfolio(track_b_state, "track_b", TRACK_B_DEFAULT_CAPITAL, dt)
    weights, plan_meta = _parse_incumbent_plan(incumbent_plan)

    nav_a = settle_eod_nav(pf_a, dt, closes, allow_missing=True)
    nav_b = settle_eod_nav(pf_b, dt, closes, allow_missing=True)
    eq_a = nav_a.total_equity if nav_a.total_equity is not None else pf_a.cash_balance
    eq_b = nav_b.total_equity if nav_b.total_equity is not None else pf_b.cash_balance

    res, eff_weights, notes = _resolve_card_orders_and_notes(
        dt, quotes_map, pf_a, pf_b, eq_a, weights, plan_meta, band_pct, gap_abort_pct, include_transfer_fee,
        ledger_db=ledger_db, shadow_db=shadow_db,
    )
    for sym in stale_syms:
        notes.append(f"STALE_QUOTE_DATE: 忽略过期行情 {sym}（非 {dt} 当日报价，已跳过下单）。")
    track_b_check = _evaluate_track_b_checks(
        dt, res["pf_b_post"], eff_weights, quotes_map, res["buy_b"], res["buy_b_reason"],
        bool(res["sell_steps_b"]), plan_meta, include_transfer_fee, stale_syms=stale_syms,  # CHANGED
    )
    return ActionCard(
        trade_date=dt,
        generated_at=_now_iso_bjt(),
        execution_window="14:40 执行窗口",
        estimated_minutes=5,
        track_a_summary={
            "equity": float(eq_a), "cash": float(pf_a.cash_balance),
            "post_sell_cash": float(res["pf_a_post"].cash_balance),
            "sell_count": len(res["sell_steps_a"]), "buy_count": len(res["buy_steps_a"]),
        },
        track_b_summary={
            "equity": float(eq_b), "cash": float(pf_b.cash_balance),
            "post_sell_cash": float(res["pf_b_post"].cash_balance),
            "sell_count": len(res["sell_steps_b"]), "buy_count": len(res["buy_steps_b"]),
        },
        track_b_check=track_b_check,
        sell_steps=res["sell_steps_a"] + res["sell_steps_b"],
        buy_steps=res["buy_steps_a"] + res["buy_steps_b"],
        notes=notes,
    )
