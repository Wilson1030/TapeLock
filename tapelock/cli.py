"""Unified CLI entrypoint (`tapelock`) for replay, PIT lake, shadow arena, and dashboard."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from tapelock.action_card import build_0845_preview, build_1440_action_card
from tapelock.dashboard import (
    build_dashboard_html,
    load_dashboard_state,
    serve_dashboard,
    validate_loopback_host,
)
from tapelock.intel import (
    IntelStore,
    backfill_news_briefings,
    build_daily_postmortem_summary,
    collect_cninfo_announcements,
    load_intel_snapshot,
)
from tapelock.lake import BUILD_PHASES, DEFAULT_CNINFO_WORKERS, DEFAULT_LAKE_DIR, LakeManager  # CHANGED
from tapelock.mcp_refiner import run_refiner_mcp
from tapelock.mcp_trader import run_trader_mcp
from tapelock.migrate import migrate_ashare_sim, reconcile_legacy_shadow
from tapelock.models import PortfolioState
from tapelock.publish import DEFAULT_BRANCH, DEFAULT_REMOTE_URL, DEFAULT_REPO_DIR, publish_to_github_pages
from tapelock.replay import DEFAULT_ARCHIVE_DIR, DEFAULT_ASHARE_SIM_DB, run_replay
from tapelock.rules import normalize_main_board_symbol
from tapelock.sandbox import TRACK_B_DEFAULT_CAPITAL
from tapelock.scheduler import (
    ALL_STEPS,
    DailyScheduler,
    SchedulerConfig,
    default_orders_provider,
    default_plan_provider,
)
from tapelock.shadow import (
    DEFAULT_TRACK_A_CAPITAL,
    ShadowLedger,
    ShadowOrderSpec,
    fetch_tencent_batch_quotes,
    load_1440_snapshot,
)

BJT = timezone(timedelta(hours=8))
DEFAULT_DATA_DIR = Path(r"D:\Orca\tapelock\data")
DEFAULT_SHADOW_DB = DEFAULT_DATA_DIR / "shadow.db"
DEFAULT_LEDGER_DB = DEFAULT_DATA_DIR / "trial_ledger.db"
DEFAULT_SNAPSHOT_DIR = DEFAULT_DATA_DIR / "snapshots_1440"


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


def _load_json_opt(path: Optional[Path]) -> Any:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        # An explicitly requested JSON input that is missing is a hard error, not "no data".
        raise FileNotFoundError(f"JSON input not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _write_output(path: Optional[Path], content: str) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8", newline="\n")


def _to_json_payload(res: Any) -> Any:
    if isinstance(res, Mapping):
        return dict(res)
    if isinstance(res, list):
        return [_to_json_payload(item) for item in res]
    if hasattr(res, "to_dict") and callable(res.to_dict):
        return res.to_dict()
    if hasattr(res, "__dict__"):
        return dict(res.__dict__)
    return res


def _handle_replay(args: argparse.Namespace) -> int:
    report = run_replay(
        db_path=args.db,
        archive_dir=args.archive_dir,
        start_date=args.start_date,
        max_bps_threshold=Decimal(str(args.max_bps)),
    )
    total_ticks = sum(cov.quote_ticks_count for cov in report.source_coverage.values())
    print(
        f"Replay parity: {len(report.rows)} bot-day rows, {total_ticks} quote_ticks, "
        f"fills={report.replayed_fills}/{report.live_fills}, "
        f"max_abs_bps={report.max_abs_bps}, mean_abs_bps={report.mean_abs_bps}"
    )
    return 0


def _handle_lake(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    mgr = LakeManager(lake_dir=args.lake_dir)
    if args.daily:  # CHANGED
        stats = mgr.daily_update(end_date=args.end_date, cninfo_workers=args.cninfo_workers)
    else:
        stats = mgr.build(
            mode="smoke" if args.smoke else "full",
            end_date=args.end_date,
            force=args.force,
            max_cninfo_pages=args.cninfo_pages,
            skip_cninfo=args.skip_cninfo,
            phase=args.phase,
            cninfo_workers=args.cninfo_workers,
        )
    print(json.dumps(stats.__dict__, indent=2, ensure_ascii=False))
    degraded = getattr(stats, "cninfo_status", "ok") == "degraded"  # CHANGED
    if stats.failed_tasks or degraded:
        print(
            f"Lake run incomplete: failed_tasks={len(stats.failed_tasks)} cninfo_status={stats.cninfo_status}",
            file=sys.stderr, flush=True,
        )
        return 1
    return 0


def _load_quotes_for_cli(args: argparse.Namespace, trade_date: str) -> Dict[str, Any]:
    raw_json = _load_json_opt(args.quotes_json)
    if isinstance(raw_json, Mapping):
        if "quotes" in raw_json and isinstance(raw_json["quotes"], Mapping):
            return dict(raw_json["quotes"])
        return dict(raw_json)
    snap_path = Path(args.snapshot_dir) / f"{trade_date}.json"
    if snap_path.exists():
        return load_1440_snapshot(trade_date, args.snapshot_dir)
    symbols = [s.strip() for s in (args.symbols or "").split(",") if s.strip()]
    return fetch_tencent_batch_quotes(symbols) if symbols else {}


def _load_track_states(shadow_db: Path) -> tuple[PortfolioState, PortfolioState]:
    if shadow_db.exists():
        ledger = ShadowLedger(shadow_db)
        arms = {(a["track"], a["arm_id"]) for a in ledger.list_arms()}
        pf_a = ledger.get_portfolio("A", "incumbent") if ("A", "incumbent") in arms else PortfolioState("A:incumbent", DEFAULT_TRACK_A_CAPITAL, DEFAULT_TRACK_A_CAPITAL)
        pf_b = ledger.get_portfolio("B", "incumbent") if ("B", "incumbent") in arms else PortfolioState("B:incumbent", TRACK_B_DEFAULT_CAPITAL, TRACK_B_DEFAULT_CAPITAL)
        return pf_a, pf_b
    return (
        PortfolioState("A:incumbent", DEFAULT_TRACK_A_CAPITAL, DEFAULT_TRACK_A_CAPITAL),
        PortfolioState("B:incumbent", TRACK_B_DEFAULT_CAPITAL, TRACK_B_DEFAULT_CAPITAL),
    )


def _parse_orders_json(orders_raw: Any) -> Dict[tuple[str, str], List[ShadowOrderSpec]]:
    orders_by_arm: Dict[tuple[str, str], List[ShadowOrderSpec]] = {}
    if not isinstance(orders_raw, Mapping):
        return orders_by_arm
    for k, specs in orders_raw.items():
        if ":" not in k or not isinstance(specs, list):
            continue
        tr, aid = k.split(":", 1)
        orders_by_arm[(tr, aid)] = [
            ShadowOrderSpec(
                symbol=normalize_main_board_symbol(str(sp["symbol"])),
                side=str(sp["side"]),
                qty=int(sp["qty"]),
                order_type=str(sp.get("order_type", "MARKET")),
                cond_low=Decimal(str(sp["cond_low"])) if sp.get("cond_low") is not None else None,
                cond_high=Decimal(str(sp["cond_high"])) if sp.get("cond_high") is not None else None,
                expected_price=Decimal(str(sp["expected_price"])) if sp.get("expected_price") is not None else None,
                reason=str(sp.get("reason", "")),
                invalidation_rule=str(sp.get("invalidation_rule", "")),
            )
            for sp in specs
        ]
    return orders_by_arm


def _run_shadow_settle(args: argparse.Namespace, dt: str, quotes: Dict[str, Any]) -> str:
    ledger = ShadowLedger(args.shadow_db, lake_dir=getattr(args, "lake_dir", None))
    if not ledger.list_arms():
        ledger.init_arena(challenger_ids=("challenger",), started_date=dt)
    else:
        # Core arms + idempotent ex-date corporate actions before matching (parity with scheduler).
        ledger.ensure_core_arms(started_date=dt)
    try:
        ledger.apply_corp_actions_for_date(dt)
    except Exception as exc:  # pragma: no cover - feed outages must not block settlement
        print(f"corp actions unavailable for {dt}: {exc}", file=sys.stderr, flush=True)
    orders_by_arm = _parse_orders_json(_load_json_opt(args.orders_json))
    summary = ledger.run_shadow_session(dt, quotes, orders_by_arm, snapshot_dir=args.snapshot_dir)
    out_obj = {
        "trade_date": summary.trade_date,
        "fills_count": summary.fills_count,
        "rejects_count": summary.rejects_count,
        "snapshot_path": summary.snapshot_path,
        "nav": {f"{t}:{a}": v for (t, a), v in summary.nav_by_track_arm.items()},
    }
    return json.dumps(out_obj, indent=2, ensure_ascii=False)


def _handle_shadow(args: argparse.Namespace) -> int:
    dt = args.trade_date or _today_bjt()
    if args.preview_0845:
        pf_a, _ = _load_track_states(args.shadow_db)
        preview = build_0845_preview(dt, _load_json_opt(args.events_json) or [], pf_a, _load_json_opt(args.regime_json) or {})
        out_text = preview.to_json() if args.json else preview.to_markdown()
    elif args.card_1440:
        pf_a, pf_b = _load_track_states(args.shadow_db)
        card = build_1440_action_card(  # CHANGED
            dt, _load_quotes_for_cli(args, dt), pf_a, pf_b, _load_json_opt(args.plan_json),
            ledger_db=args.trial_db, shadow_db=args.shadow_db,
        )
        out_text = card.to_json() if args.json else card.to_markdown()
    else:
        out_text = _run_shadow_settle(args, dt, _load_quotes_for_cli(args, dt))
    _write_output(args.output, out_text)
    print(out_text)
    return 0


def _handle_dashboard(args: argparse.Namespace) -> int:
    if args.serve:
        try:
            bind_host = validate_loopback_host(args.host)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        serve_dashboard(
            host=bind_host,
            port=args.port,
            shadow_db=args.shadow_db,
            ledger_db=args.ledger_db,
            lake_dir=args.lake_dir,
            intel_db=args.intel_db,
            preview_json=args.preview_json,
            card_json=args.card_json,
            trade_date=args.trade_date,
        )
        return 0

    state = load_dashboard_state(
        shadow_db=args.shadow_db,
        ledger_db=args.ledger_db,
        lake_dir=args.lake_dir,
        intel_db=args.intel_db,
        preview_0845=_load_json_opt(args.preview_json),
        action_card_1440=_load_json_opt(args.card_json),
        trade_date=args.trade_date,
    )
    html_doc = build_dashboard_html(state)
    out_path = Path(args.output)
    _write_output(out_path, html_doc)
    print(f"Wrote dashboard HTML ({len(html_doc.encode('utf-8'))} bytes) to {out_path}")
    return 0


def _handle_migrate(args: argparse.Namespace) -> int:
    report = migrate_ashare_sim(
        source_db=args.source_db,
        target_shadow_db=args.target_db,
        config_path=args.config_path,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _handle_reconcile_legacy(args: argparse.Namespace) -> int:
    report = reconcile_legacy_shadow(
        source_db=args.source_db,
        target_shadow_db=args.target_db,
        trade_date=args.trade_date,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _handle_intel(args: argparse.Namespace) -> int:
    dt = args.trade_date or _today_bjt()
    db_target = args.intel_db or args.shadow_db
    if args.show:
        snap = load_intel_snapshot(db_target, trade_date=dt)
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        return 0
    if args.postmortem:
        res = build_daily_postmortem_summary(db_target, dt, persist=True)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.backfill_days is not None:
        cctv_res = backfill_news_briefings(db_target, days=args.backfill_days, end_date=dt)
        cninfo_res = collect_cninfo_announcements(
            db_target,
            shadow_db=args.shadow_db,
            lake_dir=args.lake_dir,
            days=args.backfill_days,
            end_date=dt,
        )
        print(json.dumps({**cctv_res, "cninfo": cninfo_res}, indent=2, ensure_ascii=False))
        return 0
    store = IntelStore(db_target)
    coll = store.collect_all(dt, shadow_db=args.shadow_db, lake_dir=args.lake_dir, extras=not getattr(args, "dry_run", False))
    try:
        structure = store.collect_market_structure(dt, args.lake_dir)
    except Exception:
        structure = {}
    print(json.dumps({**coll.__dict__, "market_structure": structure}, indent=2, ensure_ascii=False))
    return 0


def _handle_schedule(args: argparse.Namespace) -> int:
    plan_provider = (
        (lambda _dt, p=args.plan_json: _load_json_opt(p))
        if getattr(args, "plan_json", None) is not None
        else default_plan_provider(args.lake_dir, args.shadow_db)
    )
    orders_provider = default_orders_provider(args.lake_dir, args.shadow_db)
    cfg = SchedulerConfig(
        shadow_db=args.shadow_db,
        ledger_db=args.ledger_db,
        lake_dir=args.lake_dir,
        snapshot_dir=args.snapshot_dir,
        output_dir=args.output_dir,
        dashboard_output=args.dashboard_out,
        dry_run=args.dry_run,
        publish_enabled=bool(args.publish),
        publish_repo_dir=args.publish_repo,
        publish_remote_url=args.publish_remote_url,
        publish_branch=args.publish_branch,
        plan_provider=plan_provider,
        orders_provider=orders_provider,
        eod_candidates_provider=lambda dt: DailyScheduler.load_default_eod_candidates(args.shadow_db, dt),
        postclose_lake_enabled=not args.defer_lake,  # CHANGED
        intel_market_extras=not args.dry_run,  # Wave 7B: live LHB + margin feeds
    )
    sched = DailyScheduler(cfg)
    if args.step:
        out = sched.run_step(args.step, trade_date=args.trade_date, force=args.force)
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
        return 0
    if args.loop:
        sched.run_loop(interval_seconds=args.interval, max_iterations=args.max_iterations)
        return 0
    out = sched.run_tick()
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return 0


def _handle_publish(args: argparse.Namespace) -> int:
    res = publish_to_github_pages(
        args.html,
        repo_dir=args.repo_dir,
        remote_url=args.remote_url,
        branch=args.branch,
        min_interval_sec=args.min_interval,
        force=args.force,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def _handle_mcp_trader(args: argparse.Namespace) -> int:
    run_trader_mcp(
        shadow_db=args.shadow_db,
        intel_db=args.intel_db,
        lake_dir=args.lake_dir,
        bot_id=args.bot_id,
        transport=args.transport,
        host=args.host,
        port=args.port,
    )
    return 0


def _handle_mcp_refiner(args: argparse.Namespace) -> int:
    run_refiner_mcp(
        ledger_db=args.ledger_db,
        shadow_db=args.shadow_db,
        intel_db=args.intel_db,
        lake_dir=args.lake_dir,
        transport=args.transport,
        host=args.host,
        port=args.port,
    )
    return 0


def _handle_backtest(args: argparse.Namespace) -> int:
    from tapelock.research import run_backtest

    res = run_backtest(
        strategy_id=args.strategy,
        lake_dir=args.lake_dir,
        shadow_db=args.shadow_db,
        start_date=args.start,
        end_date=args.end,
        max_symbols=args.max_symbols,
        output_dir=args.output_dir,
        track=getattr(args, "track", "A"),
        ledger_db=getattr(args, "ledger_db", None),
    )
    payload = _to_json_payload(res)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    passed = payload.get("passed", payload.get("ok", True)) if isinstance(payload, Mapping) else True
    return 0 if passed else 1


def _handle_register_strategy(args: argparse.Namespace) -> int:
    """AST-audit and register a candidate strategy into StrategyRegistry(shadow_db)."""
    from tapelock.mcp_refiner import audit_candidate_formula
    from tapelock.strategies.protocol import StrategySpec
    from tapelock.strategies.registry import StrategyRegistry
    from tapelock.sandbox import compile_sanitized_policy

    source_code = Path(args.source_file).read_text(encoding="utf-8") if args.source_file else str(args.source or "")
    audit = audit_candidate_formula(source_code)
    if not audit.get("valid"):
        print(json.dumps({"ok": False, "audit": audit}, indent=2, ensure_ascii=False))
        return 1
    tracks = tuple(t.strip().upper() for t in str(args.tracks or "A,B").split(",") if t.strip()) or ("A",)
    signal_fn, _compiled = compile_sanitized_policy(source_code)
    registry = StrategyRegistry(Path(args.shadow_db))
    spec = StrategySpec(
        strategy_id=str(args.strategy_id).strip(),
        name=str(args.name or args.strategy_id).strip(),
        description=str(args.description or ""),
        source_code=source_code,
        signal_fn=signal_fn,
        params={},
        tracks=tracks,
    )
    reg = registry.register_candidate(spec, source="cli")
    print(json.dumps({"ok": True, "audit": audit, "strategy": reg}, indent=2, ensure_ascii=False, default=str))
    return 0


def _handle_judge(args: argparse.Namespace) -> int:
    from tapelock.research import run_judge

    res = run_judge(
        strategy_id=args.strategy,
        lake_dir=args.lake_dir,
        shadow_db=args.shadow_db,
        lockbox_start=args.lockbox_start,
        lockbox_end=args.lockbox_end,
        track=args.track,
        register_challenger=not args.no_register,
        max_symbols=args.max_symbols,
        ledger_db=args.ledger_db,
    )
    payload = _to_json_payload(res)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 0


def _handle_evolve(args: argparse.Namespace) -> int:
    from tapelock.research import run_evolve

    strategy_ids = [s.strip() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    res = run_evolve(
        lake_dir=args.lake_dir,
        shadow_db=args.shadow_db,
        start_date=args.start,
        end_date=args.end,
        lockbox_start=args.lockbox_start,
        lockbox_end=args.lockbox_end,
        strategy_ids=strategy_ids,
        track=args.track,
        max_symbols=args.max_symbols,
        promote=bool(args.promote),
        ledger_db=args.ledger_db,
    )
    payload = _to_json_payload(res)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 0


def _handle_bots(args: argparse.Namespace) -> int:
    from tapelock.bot_runner import list_bot_schedule_status, run_bot_window

    if args.window == "status":
        res = list_bot_schedule_status(shadow_db=args.shadow_db, trade_date=args.trade_date)
    else:
        bot_ids = [b.strip() for b in args.bots.split(",") if b.strip()] if args.bots else None
        res = run_bot_window(
            window_name=args.window,
            shadow_db=args.shadow_db,
            trade_date=args.trade_date,
            dry_run=bool(args.dry_run),
            bot_ids=bot_ids,
        )
    payload = _to_json_payload(res)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    if args.window != "status" and isinstance(res, dict) and (not res.get("ok", True) or res.get("failed")):
        return 1
    return 0


def _handle_health_check(args: argparse.Namespace) -> int:
    """08:10 pre-market self-test probe (same checks as scheduler step premarket_health_0810)."""
    dt = args.trade_date or _today_bjt()
    cfg = SchedulerConfig(
        shadow_db=args.shadow_db,
        ledger_db=args.ledger_db,
        lake_dir=args.lake_dir,
        snapshot_dir=args.snapshot_dir,
        output_dir=args.output_dir,
        dashboard_output=args.dashboard_out,
        dry_run=bool(args.dry_run),
    )
    out = DailyScheduler(cfg).run_premarket_health_0810(dt)
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return 0 if out.get("healthy") else 1


def _add_schedule_publish_subparsers(sub: argparse._SubParsersAction) -> None:
    p_sch = sub.add_parser("schedule", help="Run unified daily trading + incremental lake scheduler step or loop.")
    sch_grp = p_sch.add_mutually_exclusive_group()
    sch_grp.add_argument("--step", choices=list(ALL_STEPS), default=None)
    sch_grp.add_argument("--tick", action="store_true")
    sch_grp.add_argument("--loop", action="store_true")
    p_sch.add_argument("--trade-date", type=str, default=None)
    p_sch.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_sch.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_sch.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_sch.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    p_sch.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR / "daily_cards")
    p_sch.add_argument("--dashboard-out", type=Path, default=DEFAULT_DATA_DIR / "dashboard.html")
    p_sch.add_argument("--dry-run", action="store_true")
    p_sch.add_argument("--force", action="store_true")
    p_sch.add_argument("--plan-json", type=Path, default=None)
    p_sch.add_argument("--defer-lake", action="store_true", help="Leave EOD lake ingestion to a separate task.")  # CHANGED
    p_sch.add_argument("--publish", action="store_true")
    p_sch.add_argument("--publish-repo", type=Path, default=DEFAULT_REPO_DIR)
    p_sch.add_argument("--publish-remote-url", type=str, default=DEFAULT_REMOTE_URL)
    p_sch.add_argument("--publish-branch", type=str, default=DEFAULT_BRANCH)
    p_sch.add_argument("--interval", type=float, default=30.0)
    p_sch.add_argument("--max-iterations", type=int, default=None)

    p_hc = sub.add_parser("health-check", help="Run the 08:10 pre-market self-test probe (DBs, lake, paths).")
    p_hc.add_argument("--trade-date", type=str, default=None)
    p_hc.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_hc.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_hc.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_hc.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    p_hc.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR / "daily_cards")
    p_hc.add_argument("--dashboard-out", type=Path, default=DEFAULT_DATA_DIR / "dashboard.html")
    p_hc.add_argument("--dry-run", action="store_true")

    p_pub = sub.add_parser("publish", help="Publish static dashboard HTML into isolated GitHub Pages clone.")
    p_pub.add_argument("--html", type=Path, default=DEFAULT_DATA_DIR / "dashboard.html")
    p_pub.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    p_pub.add_argument("--remote-url", type=str, default=DEFAULT_REMOTE_URL)
    p_pub.add_argument("--branch", type=str, default=DEFAULT_BRANCH)
    p_pub.add_argument("--min-interval", type=float, default=None)
    p_pub.add_argument("--force", action="store_true")
    p_pub.add_argument("--dry-run", action="store_true")


def _add_p4_subparsers(sub: argparse._SubParsersAction) -> None:
    p_mig = sub.add_parser("migrate", help="Idempotently migrate all ashare_sim bots into TapeLock ShadowLedger.")
    p_mig.add_argument("--source-db", type=Path, default=DEFAULT_ASHARE_SIM_DB)
    p_mig.add_argument("--target-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_mig.add_argument("--config-path", type=Path, default=None)

    p_rec = sub.add_parser("reconcile-legacy", help="Authoritatively reconcile shadow.db cash, positions, and pending orders from retired ashare_sim.")
    p_rec.add_argument("--source-db", type=Path, default=DEFAULT_ASHARE_SIM_DB)
    p_rec.add_argument("--target-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_rec.add_argument("--trade-date", type=str, default=None)

    p_int = sub.add_parser("intel", help="Collect or inspect live CCTV briefings, macro flashes, breadth, and postmortems.")
    int_grp = p_int.add_mutually_exclusive_group()
    int_grp.add_argument("--collect", action="store_true")
    int_grp.add_argument("--postmortem", action="store_true")
    int_grp.add_argument("--show", action="store_true")
    int_grp.add_argument("--backfill-days", type=int, default=None)
    p_int.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_int.add_argument("--intel-db", type=Path, default=None)
    p_int.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_int.add_argument("--trade-date", type=str, default=None)
    _add_schedule_publish_subparsers(sub)

    p_tr = sub.add_parser("mcp-trader", help="Start TapeLock AI Trader MCP server.")
    p_tr.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_tr.add_argument("--intel-db", type=Path, default=None)
    p_tr.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_tr.add_argument("--bot-id", type=str, default=None)
    p_tr.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    p_tr.add_argument("--host", type=str, default="127.0.0.1")
    p_tr.add_argument("--port", type=int, default=8765)

    p_rf = sub.add_parser("mcp-refiner", help="Start TapeLock Strategy Refiner MCP server.")
    p_rf.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_rf.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_rf.add_argument("--intel-db", type=Path, default=None)
    p_rf.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_rf.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    p_rf.add_argument("--host", type=str, default="127.0.0.1")
    p_rf.add_argument("--port", type=int, default=8766)


def _add_research_bot_subparsers(sub: argparse._SubParsersAction) -> None:
    p_bt = sub.add_parser("backtest", help="Run strategy walk-forward backtest against PIT lake.")
    p_bt.add_argument("--strategy", required=True, type=str)
    p_bt.add_argument("--start", required=True, type=str)
    p_bt.add_argument("--end", required=True, type=str)
    p_bt.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_bt.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_bt.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_bt.add_argument("--track", choices=["A", "B"], default="A")
    p_bt.add_argument("--max-symbols", type=int, default=120)
    p_bt.add_argument("--output-dir", type=Path, default=None)

    p_jg = sub.add_parser("judge", help="Evaluate strategy on lockbox window and optionally register challenger.")
    p_jg.add_argument("--strategy", required=True, type=str)
    p_jg.add_argument("--lockbox-start", required=True, type=str)
    p_jg.add_argument("--lockbox-end", required=True, type=str)
    p_jg.add_argument("--track", choices=["A", "B"], default="A")
    p_jg.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_jg.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_jg.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_jg.add_argument("--max-symbols", type=int, default=120)
    p_jg.add_argument("--no-register", action="store_true")

    p_ev = sub.add_parser("evolve", help="Run strategy evolution / comparison across candidates.")
    p_ev.add_argument("--start", required=True, type=str)
    p_ev.add_argument("--end", required=True, type=str)
    p_ev.add_argument("--lockbox-start", type=str, default=None)
    p_ev.add_argument("--lockbox-end", type=str, default=None)
    p_ev.add_argument("--strategies", type=str, default=None)
    p_ev.add_argument("--track", choices=["A", "B"], default="A")
    p_ev.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_ev.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_ev.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_ev.add_argument("--max-symbols", type=int, default=120)
    p_ev.add_argument("--promote", action="store_true")

    p_bots = sub.add_parser("bots", help="Run classic AI-bot schedule window or inspect bot schedule status.")
    p_bots.add_argument(
        "--window",
        choices=["morning_0820", "intraday_1030", "intraday_1330", "postclose_1515", "status"],
        default="status",
    )
    p_bots.add_argument("--trade-date", type=str, default=None)
    p_bots.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_bots.add_argument("--bots", type=str, default=None)
    p_bots.add_argument("--dry-run", action="store_true")

    p_reg = sub.add_parser("register-strategy", help="AST-audit and register a candidate strategy into StrategyRegistry.")
    p_reg.add_argument("--strategy-id", required=True, type=str)
    p_reg.add_argument("--source", type=str, default="")
    p_reg.add_argument("--source-file", type=Path, default=None)
    p_reg.add_argument("--name", type=str, default="")
    p_reg.add_argument("--description", type=str, default="")
    p_reg.add_argument("--tracks", type=str, default="A,B")
    p_reg.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)


def _add_core_subparsers(sub: argparse._SubParsersAction) -> None:
    p_rep = sub.add_parser("replay", help="Run read-only tick-covered replay parity check.")
    p_rep.add_argument("--db", type=Path, default=DEFAULT_ASHARE_SIM_DB)
    p_rep.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    p_rep.add_argument("--start-date", type=str, default=None)
    p_rep.add_argument("--max-bps", type=float, default=3.0)

    p_lake = sub.add_parser("lake", help="Build or incrementally update the 1990-2026 PIT lake.")
    lake_grp = p_lake.add_mutually_exclusive_group()  # CHANGED
    lake_grp.add_argument("--smoke", action="store_true")
    lake_grp.add_argument("--full", action="store_true")
    lake_grp.add_argument("--daily", action="store_true")
    p_lake.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_lake.add_argument("--end-date", type=str, default=None)
    p_lake.add_argument("--force", action="store_true")
    p_lake.add_argument("--cninfo-pages", type=int, default=None)
    p_lake.add_argument("--skip-cninfo", action="store_true")
    p_lake.add_argument("--phase", choices=BUILD_PHASES, default="full")  # CHANGED
    p_lake.add_argument("--cninfo-workers", type=int, default=DEFAULT_CNINFO_WORKERS, help="CNINFO HTTP workers (1 to 8).")  # CHANGED

    p_sh = sub.add_parser("shadow", help="Generate 08:45 preview, 14:40 action card, or settle shadow session.")
    sh_grp = p_sh.add_mutually_exclusive_group(required=True)
    sh_grp.add_argument("--preview-0845", action="store_true")
    sh_grp.add_argument("--card-1440", action="store_true")
    sh_grp.add_argument("--settle", action="store_true")
    p_sh.add_argument("--trade-date", type=str, default=None)
    p_sh.add_argument("--symbols", type=str, default="")
    p_sh.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_sh.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_sh.add_argument("--trial-db", "--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)  # CHANGED
    p_sh.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    p_sh.add_argument("--quotes-json", type=Path, default=None)
    p_sh.add_argument("--events-json", type=Path, default=None)
    p_sh.add_argument("--regime-json", type=Path, default=None)
    p_sh.add_argument("--plan-json", type=Path, default=None)
    p_sh.add_argument("--orders-json", type=Path, default=None)
    p_sh.add_argument("--output", type=Path, default=None)
    p_sh.add_argument("--json", action="store_true")

    p_dash = sub.add_parser("dashboard", help="Build static dashboard HTML or serve read-only HTTP UI.")
    dash_grp = p_dash.add_mutually_exclusive_group(required=True)
    dash_grp.add_argument("--build", action="store_true")
    dash_grp.add_argument("--serve", action="store_true")
    p_dash.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    p_dash.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    p_dash.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p_dash.add_argument("--intel-db", type=Path, default=None)
    p_dash.add_argument("--preview-json", type=Path, default=None)
    p_dash.add_argument("--card-json", type=Path, default=None)
    p_dash.add_argument("--trade-date", type=str, default=None)
    p_dash.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR / "dashboard.html")
    p_dash.add_argument("--host", type=str, default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8780)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tapelock",
        description="TapeLock v1: A-share Main Board market-physics engine, PIT lake, shadow arena, and dashboard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_core_subparsers(sub)
    _add_p4_subparsers(sub)
    _add_research_bot_subparsers(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    dispatch = {
        "replay": _handle_replay,
        "lake": _handle_lake,
        "shadow": _handle_shadow,
        "dashboard": _handle_dashboard,
        "migrate": _handle_migrate,
        "reconcile-legacy": _handle_reconcile_legacy,
        "intel": _handle_intel,
        "schedule": _handle_schedule,
        "health-check": _handle_health_check,
        "publish": _handle_publish,
        "mcp-trader": _handle_mcp_trader,
        "mcp-refiner": _handle_mcp_refiner,
        "backtest": _handle_backtest,
        "register-strategy": _handle_register_strategy,
        "judge": _handle_judge,
        "evolve": _handle_evolve,
        "bots": _handle_bots,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
