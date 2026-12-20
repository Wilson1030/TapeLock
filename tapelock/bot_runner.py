"""Native TapeLock 10-bot AI trader + S1 refiner window runner."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from tapelock.rules import normalize_date_str
from tapelock.scheduler import is_ashare_trading_day

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)

DEFAULT_SHADOW_DB = Path(r"D:\Orca\tapelock\data\shadow.db")


@dataclass(frozen=True)
class BotSpec:
    """Canonical definition of a TapeLock Orca trading or refiner bot."""

    bot_id: str
    orca_name: str
    track: str
    role: str
    runtime: str


BOT_ROSTER: Tuple[BotSpec, ...] = (
    BotSpec(bot_id="A1", orca_name="AShare-A1", track="A", role="trader", runtime="pi"),
    BotSpec(bot_id="A2", orca_name="AShare-A2", track="A", role="trader", runtime="pi"),
    BotSpec(bot_id="A3", orca_name="AShare-A3", track="A", role="trader", runtime="pi"),
    BotSpec(bot_id="A4", orca_name="AShare-A4", track="A", role="trader", runtime="antigravity"),
    BotSpec(bot_id="A5", orca_name="AShare-A5", track="A", role="trader", runtime="antigravity"),
    BotSpec(bot_id="A6", orca_name="AShare-A6", track="A", role="trader", runtime="pi"),
    BotSpec(bot_id="A7", orca_name="AShare-A7", track="A", role="trader", runtime="antigravity"),
    BotSpec(bot_id="B1", orca_name="AShare-B1", track="B", role="trader", runtime="pi"),
    BotSpec(bot_id="B2", orca_name="AShare-B2", track="B", role="trader", runtime="pi"),
    BotSpec(bot_id="B3", orca_name="AShare-B3", track="B", role="trader", runtime="antigravity"),
    BotSpec(bot_id="S1", orca_name="AShare-S1", track="REFINER", role="refiner", runtime="antigravity"),
)

BOT_BY_ID: Dict[str, BotSpec] = {b.bot_id: b for b in BOT_ROSTER}
TRADER_BOT_IDS: Tuple[str, ...] = tuple(b.bot_id for b in BOT_ROSTER if b.role == "trader")
ALL_BOT_IDS: Tuple[str, ...] = tuple(b.bot_id for b in BOT_ROSTER)

TRADING_WINDOWS: Tuple[str, ...] = (
    "morning_0820",
    "intraday_1030",
    "intraday_1330",
    "postclose_1515",
)

WINDOW_BOTS: Dict[str, Tuple[str, ...]] = {
    "morning_0820": TRADER_BOT_IDS,
    "intraday_1030": TRADER_BOT_IDS,
    "intraday_1330": TRADER_BOT_IDS,
    "postclose_1515": ALL_BOT_IDS,
}

# Wave 4: the post-close bot window now runs at 15:45 (after the 15:31 EOD settlement).
# ``postclose_1545`` is the canonical alias; ``postclose_1515`` stays supported for existing
# schedules and historical bot_window_runs rows.
CANONICAL_WINDOW_ALIASES: Dict[str, str] = {
    "postclose_1545": "postclose_1515",
    "postclose_1515": "postclose_1515",
}
POSTCLOSE_WINDOW_BJT = "15:45"


def normalize_window_name(window_name: str) -> str:
    """Map the 15:45 post-close window (and its legacy 15:15 alias) to a stored window key."""
    name = str(window_name or "").strip()
    return CANONICAL_WINDOW_ALIASES.get(name, name)

_WINDOW_OBJECTIVES: Dict[str, str] = {
    "morning_0820": (
        "Pre-market planning (08:20 BJT): review your playbook, current portfolio/cash, "
        "and overnight intel briefing; prepare or submit opening/conditional orders."
    ),
    "intraday_1030": (
        "Morning intraday check (10:30 BJT): inspect live quotes, pending/filled orders, "
        "and positions; adjust or cancel stale orders and manage risk."
    ),
    "intraday_1330": (
        "Afternoon intraday check (13:30 BJT): inspect afternoon live quotes, positions, "
        "and available cash; execute or refine afternoon orders."
    ),
    "postclose_1515": (
        "Post-close review (15:45 BJT): review today's fills, performance, and intel; "
        "update your playbook with lessons learned for the next trading day."
    ),
}

_BOT_WINDOW_RUNS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bot_window_runs (
    trade_date TEXT NOT NULL,
    window_name TEXT NOT NULL,
    bot_id TEXT NOT NULL,
    orca_name TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    prompt_sha256 TEXT NOT NULL DEFAULT '',
    response_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, window_name, bot_id)
);
"""


def _today_bjt() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d")


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def _connect_wal(shadow_db: Path, *, immediate: bool = False) -> sqlite3.Connection:
    db_path = Path(shadow_db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    iso = None if immediate else ""
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=iso)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _ensure_schema(shadow_db: Path) -> None:
    with closing(_connect_wal(shadow_db)) as conn:
        with conn:
            conn.executescript(_BOT_WINDOW_RUNS_SCHEMA_SQL)


def normalize_bot_id(raw: str) -> str:
    """Normalize 'A1', 'a1', or 'AShare-A1' into canonical bot_id."""
    cleaned = str(raw or "").strip()
    if cleaned.upper().startswith("ASHARE-"):
        cleaned = cleaned[7:]
    canon = cleaned.upper()
    if canon not in BOT_BY_ID:
        raise ValueError(f"Unknown bot_id: {raw!r}; expected one of {list(ALL_BOT_IDS)}")
    return canon


HEADLESS_SENDER_HANDLE = "term_tapelock_scheduler"
_NO_REPLY_INSTRUCTION = (
    f"5. Do NOT call `orca orchestration reply` (or reply to `{HEADLESS_SENDER_HANDLE}`): "
    f"this window is triggered by the headless scheduler `{HEADLESS_SENDER_HANDLE}` with no reply mailbox. "
    "Output your report directly in the current chat.\n"
)


def _refiner_prompt(bot: BotSpec, window_name: str, trade_date: str, db_str: str) -> str:
    return (
            f"[TapeLock L5] Window={window_name} | TradeDate={trade_date} | Bot={bot.bot_id} ({bot.orca_name})\n"
            f"ShadowDB: {db_str}\n"
            "Role: Chief Empirical Experience Refiner (S1).\n"
            "Instructions:\n"
            "1. Use TapeLock's `mcp-refiner` tools directly against the ShadowDB above "
            "(never legacy ashare_sim SQLite).\n"
            "2. Call `mcp_get_postmortem_package` for today's fills/NAV/intel and `mcp_list_trials` "
            "to inspect active candidate trials.\n"
            "3. Inspect the arena-wide `rsi_scoreboard` (per-bot `rule_id` edge, `playbook_evolution`, "
            "`anti_playbook_lessons`) inside `mcp_get_postmortem_package` to find the highest-edge "
            "quantifiable clauses across all 10 bots.\n"
            "4. Actively synthesize new candidate DSL strategies from high-edge `rule_id`s: supply BOTH "
            "Track A diversified DSLs and Track B low-frequency sniper DSLs (low turnover, high "
            "reward-to-risk, respecting the 5 RMB minimum commission and 100-share lots). Write a "
            "`policy(panel)` formula, audit it with `mcp_audit_candidate_formula`, and register it with "
            "`mcp_register_candidate_strategy` (inspect existing ones with `mcp_list_registered_strategies`).\n"
            "5. Evaluate registered candidates via `mcp_evaluate_candidate_strategy` and "
            "`mcp_check_promotion_gate`; every evaluation is recorded in the trial ledger.\n"
            "6. Weekend Devil's Advocate loop: call `mcp_resolve_redteam_challenges` to settle last "
            "week's challenges from realized `rule_id` PnL, then log this week's challenge on the "
            "arena's top and bottom `rule_id` via `mcp_log_redteam_challenge` (with the challenged "
            "bot's autonomous PATCH_PLAYBOOK vs HOLD_HYPOTHESIS choice and an explicit falsification "
            "condition).\n"
            "7. Persist your structured daily/post-close synthesis via `mcp_save_postmortem_review`.\n"
            f"{_NO_REPLY_INSTRUCTION}"
        )


def _trader_prompt(bot: BotSpec, window_name: str, trade_date: str, db_str: str) -> str:
    objective = _WINDOW_OBJECTIVES.get(window_name, f"Execute window {window_name}.")
    return (
        f"[TapeLock L5] Window={window_name} | TradeDate={trade_date} | "
        f"Bot={bot.bot_id} ({bot.orca_name}) | Track={bot.track}\n"
        f"ShadowDB: {db_str}\n"
        f"Objective: {objective}\n"
        "Instructions:\n"
        "1. Use TapeLock's `mcp-trader` tools directly against the ShadowDB above "
        "(never legacy ashare_sim SQLite).\n"
        f"2. Start by calling `read_playbook(bot_id='{bot.bot_id}')`, "
        f"`get_portfolio(bot_id='{bot.bot_id}', trade_date='{trade_date}')`, "
        f"and `get_intel_briefing(trade_date='{trade_date}')`.\n"
        "3. Fetch live A-share Main-Board quotes with `get_live_quotes` and inspect open orders "
        f"via `get_orders(bot_id='{bot.bot_id}')`.\n"
        "4. Inspect `get_bot_performance` (alias `get_performance`), including your own `rsi_scoreboard` "
        "(per-`rule_id` closed-trade edge and `sample_ready` badge) and `playbook_evolution` "
        "(realized return per playbook version vs passive_null), to learn faster and autonomously "
        "evolve your own independent playbook.\n"
        "5. Submit or cancel orders only via `submit_order` / `cancel_order` with explicit "
        "reason and invalidation_rule, and tag every order with `rule_id` and `logic_type` so your "
        "closed-trade attribution stays measurable. You have MAXIMUM trading autonomy: no artificial "
        "drawdown caps, playbook length limits, or herding constraints beyond real A-share exchange "
        "rules; think independently from your own evidence and never copy other bots.\n"
        "6. Profit-maximizing toolkit: `find_main_board_stocks` maps policy/sector news to liquid "
        "Main Board tickers; `scan_intraday_movers` spots volume-surge breakouts; `get_intel_briefing` "
        "adds the 4-dim market regime compass, sector strength, limit-up ladder, LHB, margin balance, "
        "09:26 auction snapshot and report-season minefield warnings; `get_portfolio.risk_xray` "
        "shows hidden factor concentration; `get_performance` adds a read-only half-Kelly sizing "
        "reference and exit capture (MFE) efficiency; `order_type='TRAILING_STOP'` with `trail_pct` "
        "lets a SELL order trail your peak. All of these are optional/advisory and never restrict you.\n"
        "7. Update your playbook via `save_playbook` when your own evidence warrants it.\n"
        f"{_NO_REPLY_INSTRUCTION}"
    )


def build_bot_prompt(
    bot: BotSpec,
    window_name: str,
    trade_date: str,
    shadow_db: Path,
) -> str:
    """Build the structured TapeLock MCP prompt for a trading or refiner bot."""
    db_str = str(Path(shadow_db))
    if bot.role == "refiner":
        return _refiner_prompt(bot, window_name, trade_date, db_str)
    return _trader_prompt(bot, window_name, trade_date, db_str)


def _run_orca_json(
    cmd: Sequence[str],
    *,
    timeout_seconds: float,
    context: str,
    input_text: Optional[str] = None,
    strict_json: bool = False,
) -> Dict[str, Any]:
    """Run an Orca CLI command and return its parsed JSON output."""
    run_kwargs: Dict[str, Any] = {
        "text": True,
        "capture_output": True,
        "timeout": timeout_seconds,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if input_text is not None:
        run_kwargs["input"] = input_text
    proc = subprocess.run(list(cmd), **run_kwargs)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(f"{context}: {err_msg}")
    stdout = (proc.stdout or "").strip()
    if not stdout:
        return {}
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        if strict_json:
            raise RuntimeError(f"{context} returned invalid JSON: {exc}") from exc
        return {"raw_stdout": stdout}


def _extract_chat_id(parsed: Mapping[str, Any]) -> Optional[str]:
    """Extract a created chat/session ID from Orca's JSON response if present."""
    result = parsed.get("result") if isinstance(parsed.get("result"), Mapping) else {}
    chat_obj = result.get("chat") if isinstance(result.get("chat"), Mapping) else {}
    for obj in (parsed, result, chat_obj):
        for key in ("chatId", "chat_id", "sessionId", "session_id"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    val = chat_obj.get("id")
    return val.strip() if isinstance(val, str) and val.strip() else None


def _invoke_via_orchestration(
    bot: BotSpec,
    window_name: str,
    trade_date: str,
    prompt: str,
    timeout_seconds: float,
    *,
    sender_handle: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatch via `orca orchestration send --chat new` to open an isolated chat per window."""
    subject = f"[TapeLock {window_name}] {trade_date} {bot.bot_id}"
    cmd = [
        "orca",
        "orchestration",
        "send",
        "--to",
        f"bot:{bot.orca_name}",
        "--type",
        "handoff",
        "--chat",
        "new",
        "--subject",
        subject,
        "--body-file",
        "-",
        "--json",
    ]
    if sender_handle:
        cmd.extend(["--from", sender_handle])
    parsed = _run_orca_json(
        cmd,
        timeout_seconds=timeout_seconds,
        context=f"orca orchestration send failed for {bot.orca_name}",
        input_text=prompt,
    )
    out: Dict[str, Any] = {
        "dispatched": True,
        "orca_name": bot.orca_name,
        "chat_mode": "new",
        "response": parsed,
    }
    if sender_handle:
        out["sender_handle"] = sender_handle
    chat_id = _extract_chat_id(parsed)
    if chat_id:
        out["chat_id"] = chat_id
    return out


def default_orca_invoker(
    bot: BotSpec,
    window_name: str,
    trade_date: str,
    prompt: str,
    *,
    timeout_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Dispatch a window prompt to an Orca bot in a fresh isolated chat (live terminal or headless)."""
    if os.environ.get("ORCA_TERMINAL_HANDLE", "").strip():
        return _invoke_via_orchestration(bot, window_name, trade_date, prompt, timeout_seconds)
    return _invoke_via_orchestration(
        bot,
        window_name,
        trade_date,
        prompt,
        timeout_seconds,
        sender_handle=HEADLESS_SENDER_HANDLE,
    )


def _get_existing_status(
    conn: sqlite3.Connection,
    trade_date: str,
    window_name: str,
    bot_id: str,
) -> Optional[str]:
    row = conn.execute(
        "SELECT status FROM bot_window_runs WHERE trade_date = ? AND window_name = ? AND bot_id = ?",
        (trade_date, window_name, bot_id),
    ).fetchone()
    return None if row is None else str(row["status"])


def _upsert_run_record(
    shadow_db: Path,
    *,
    trade_date: str,
    window_name: str,
    bot: BotSpec,
    status: str,
    duration_ms: int,
    error: str,
    prompt_sha256: str,
    response_payload: Any,
) -> None:
    try:
        resp_text = json.dumps(response_payload if response_payload is not None else {}, ensure_ascii=False, default=str)
    except Exception:
        resp_text = json.dumps({"raw": str(response_payload)}, ensure_ascii=False)
    now_ts = _now_iso_bjt()
    with closing(_connect_wal(shadow_db, immediate=True)) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            INSERT INTO bot_window_runs (
                trade_date, window_name, bot_id, orca_name, status,
                duration_ms, error, prompt_sha256, response_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date, window_name, bot_id) DO UPDATE SET
                orca_name = excluded.orca_name,
                status = excluded.status,
                duration_ms = excluded.duration_ms,
                error = excluded.error,
                prompt_sha256 = excluded.prompt_sha256,
                response_json = excluded.response_json,
                updated_at = excluded.updated_at
            """,
            (
                trade_date,
                window_name,
                bot.bot_id,
                bot.orca_name,
                status,
                int(duration_ms),
                error,
                prompt_sha256,
                resp_text,
                now_ts,
            ),
        )
        conn.execute("COMMIT;")


def _resolve_is_trading_day(
    dt: str,
    *,
    lake_dir: Optional[Path],
    allow_non_trading_day: bool,
    trading_day_checker: Optional[Callable[[str], bool]],
) -> bool:
    if allow_non_trading_day:
        return True
    if trading_day_checker is not None:
        return trading_day_checker(dt)
    return is_ashare_trading_day(dt, lake_dir=lake_dir)


def _record_bot_outcome(
    shadow_path: Path,
    *,
    bot: BotSpec,
    window_name: str,
    dt: str,
    status: str,
    duration_ms: int,
    error: str,
    prompt_sha: str,
    response_payload: Any,
) -> Dict[str, Any]:
    _upsert_run_record(
        shadow_path,
        trade_date=dt,
        window_name=window_name,
        bot=bot,
        status=status,
        duration_ms=duration_ms,
        error=error,
        prompt_sha256=prompt_sha,
        response_payload=response_payload,
    )
    out: Dict[str, Any] = {
        "bot_id": bot.bot_id,
        "orca_name": bot.orca_name,
        "status": status,
        "duration_ms": duration_ms,
    }
    if error:
        out["error"] = error
    else:
        out["response"] = response_payload
    return out


def _execute_single_bot(
    shadow_path: Path,
    bot: BotSpec,
    window_name: str,
    dt: str,
    prev_status: Optional[str],
    dry_run: bool,
    effective_invoker: Callable[[BotSpec, str, str, str], Any],
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Run, skip, or dry-run one bot and return (outcome, prompt_or_none, result_dict)."""
    if prev_status in ("COMPLETED", "SUCCEEDED"):
        return "SKIPPED", None, {"bot_id": bot.bot_id, "orca_name": bot.orca_name, "status": "SKIPPED", "reason": "already_completed"}

    prompt = build_bot_prompt(bot, window_name, dt, shadow_path)
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if dry_run:
        return "DRY_RUN", prompt, {"bot_id": bot.bot_id, "orca_name": bot.orca_name, "status": "DRY_RUN", "prompt_sha256": prompt_sha}

    t0 = time.monotonic()
    try:
        resp = effective_invoker(bot, window_name, dt, prompt)
        dur_ms = int((time.monotonic() - t0) * 1000)
        res = _record_bot_outcome(
            shadow_path, bot=bot, window_name=window_name, dt=dt,
            status="COMPLETED", duration_ms=dur_ms, error="", prompt_sha=prompt_sha, response_payload=resp,
        )
        return "COMPLETED", prompt, res
    except Exception as exc:
        dur_ms = int((time.monotonic() - t0) * 1000)
        err_str = f"{type(exc).__name__}: {exc}"
        logger.warning("Bot %s failed in %s (%s): %s", bot.bot_id, window_name, dt, err_str)
        res = _record_bot_outcome(
            shadow_path, bot=bot, window_name=window_name, dt=dt,
            status="FAILED", duration_ms=dur_ms, error=err_str, prompt_sha=prompt_sha, response_payload={},
        )
        return "FAILED", prompt, res


def _run_target_bots(
    shadow_path: Path,
    target_ids: Sequence[str],
    window_name: str,
    dt: str,
    dry_run: bool,
    effective_invoker: Callable[[BotSpec, str, str, str], Any],
) -> Dict[str, Any]:
    with closing(_connect_wal(shadow_path)) as conn:
        existing = {bid: _get_existing_status(conn, dt, window_name, bid) for bid in target_ids}

    invoked: List[str] = []
    skipped: List[str] = []
    failed: List[str] = []
    planned_prompts: Dict[str, str] = {}
    results: Dict[str, Dict[str, Any]] = {}
    buckets = {"COMPLETED": invoked, "SKIPPED": skipped, "FAILED": failed}

    for bid in target_ids:
        outcome, prompt, res_item = _execute_single_bot(
            shadow_path, BOT_BY_ID[bid], window_name, dt, existing.get(bid), dry_run, effective_invoker
        )
        if prompt is not None:
            planned_prompts[bid] = prompt
        results[bid] = res_item
        if outcome in buckets:
            buckets[outcome].append(bid)

    return {
        "ok": len(failed) == 0,
        "trade_date": dt,
        "window_name": window_name,
        "dry_run": bool(dry_run),
        "skipped_non_trading_day": False,
        "invoked": invoked,
        "skipped": skipped,
        "failed": failed,
        "planned_prompts": planned_prompts,
        "results": results,
    }


def run_bot_window(
    window_name: str,
    shadow_db: Path,
    *,
    trade_date: Optional[str] = None,
    dry_run: bool = False,
    bot_ids: Optional[List[str]] = None,
    invoker: Optional[Callable[[BotSpec, str, str, str], Any]] = None,
    lake_dir: Optional[Path] = None,
    allow_non_trading_day: bool = False,
    trading_day_checker: Optional[Callable[[str], bool]] = None,
    timeout_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Run one TapeLock AI bot trading/refiner window idempotently with per-bot isolation."""
    window_name = normalize_window_name(window_name)
    if window_name not in WINDOW_BOTS:
        raise ValueError(f"Unknown window_name {window_name!r}; expected one of {list(TRADING_WINDOWS)}")

    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    shadow_path = Path(shadow_db)
    _ensure_schema(shadow_path)

    if not _resolve_is_trading_day(
        dt, lake_dir=lake_dir, allow_non_trading_day=allow_non_trading_day, trading_day_checker=trading_day_checker
    ):
        return {
            "ok": True, "trade_date": dt, "window_name": window_name, "dry_run": bool(dry_run),
            "skipped_non_trading_day": True, "invoked": [], "skipped": [], "failed": [],
            "planned_prompts": {}, "results": {},
        }

    target_ids = [normalize_bot_id(b) for b in bot_ids] if bot_ids is not None else list(WINDOW_BOTS[window_name])
    effective_invoker: Callable[[BotSpec, str, str, str], Any] = (
        invoker if invoker is not None else (lambda b, w, d, p: default_orca_invoker(b, w, d, p, timeout_seconds=timeout_seconds))
    )
    return _run_target_bots(shadow_path, target_ids, window_name, dt, dry_run, effective_invoker)


def _load_window_run_rows(shadow_path: Path, dt: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    with closing(_connect_wal(shadow_path)) as conn:
        rows = conn.execute(
            """
            SELECT window_name, bot_id, orca_name, status, duration_ms, error, updated_at
            FROM bot_window_runs
            WHERE trade_date = ?
            """,
            (dt,),
        ).fetchall()
    return {
        (str(r["window_name"]), str(r["bot_id"])): {
            "status": str(r["status"]),
            "orca_name": str(r["orca_name"]),
            "duration_ms": int(r["duration_ms"] or 0),
            "error": str(r["error"] or ""),
            "updated_at": str(r["updated_at"] or ""),
        }
        for r in rows
    }


def _build_window_status_map(win: str, row_map: Mapping[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    win_bots: Dict[str, Dict[str, Any]] = {}
    for bid in WINDOW_BOTS[win]:
        bot = BOT_BY_ID[bid]
        rec = row_map.get((win, bid))
        win_bots[bid] = {
            "bot_id": bid,
            "orca_name": rec["orca_name"] if rec else bot.orca_name,
            "track": bot.track,
            "role": bot.role,
            "status": rec["status"] if rec else "PENDING",
            "duration_ms": rec["duration_ms"] if rec else 0,
            "error": rec["error"] if rec else "",
            "updated_at": rec["updated_at"] if rec else "",
        }
    return win_bots


def list_bot_schedule_status(
    shadow_db: Path,
    *,
    trade_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Return per-window, per-bot execution status for the given trade_date."""
    dt = normalize_date_str(trade_date) if trade_date else _today_bjt()
    shadow_path = Path(shadow_db)
    _ensure_schema(shadow_path)
    row_map = _load_window_run_rows(shadow_path, dt)
    return {
        "ok": True,
        "trade_date": dt,
        "roster": [b.bot_id for b in BOT_ROSTER],
        "windows": {win: _build_window_status_map(win, row_map) for win in TRADING_WINDOWS},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TapeLock L5 Native 10-Bot + S1 Refiner Runner")
    parser.add_argument("--window", choices=list(TRADING_WINDOWS), help="Trading window to execute.")
    parser.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    parser.add_argument("--trade-date", type=str, default=None)
    parser.add_argument("--bot", action="append", dest="bots", default=None, help="Limit to specific bot ID(s).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-non-trading-day", action="store_true")
    parser.add_argument("--status", action="store_true", help="Print per-window bot schedule status JSON.")
    args = parser.parse_args(argv)

    if args.status:
        out = list_bot_schedule_status(args.shadow_db, trade_date=args.trade_date)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if not args.window:
        parser.error("--window is required unless --status is passed")

    out = run_bot_window(
        args.window,
        args.shadow_db,
        trade_date=args.trade_date,
        dry_run=args.dry_run,
        bot_ids=args.bots,
        allow_non_trading_day=args.allow_non_trading_day,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
