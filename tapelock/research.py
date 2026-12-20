"""TapeLock L2/L3 Research, Backtest, Blind Lockbox Judge, and Live Plan Providers."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta
import hashlib
import math
import re
import json
import logging
from decimal import Decimal
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import duckdb
import numpy as np
import pandas as pd

from tapelock.corp_actions_feed import load_corp_actions_by_date
from tapelock.events import EventFeature, EventType, extract_event_features
from tapelock.judge import (
    DEFAULT_DSR_THRESHOLD,
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_L2_TEST_BLOCK_DAYS,
    DEFAULT_L2_TRAIN_MIN_DAYS,
    DEFAULT_L3_EPROCESS_ALPHA,
    DEFAULT_LEDGER_DB,
    DEFAULT_LOCKBOX_DAYS,
    DEFAULT_PBO_THRESHOLD,
    L3_GATE_MODE_EPROCESS,
    L3_STATUS_MISSING_EVIDENCE,
    L3_STATUS_PASSED,
    L3_STATUS_REJECTED,
    MIN_PBO_STRATEGIES,
    CohortAlreadyConsumedError,
    CohortSealError,
    JudgeVerdict,
    LockboxAlreadyBurnedError,
    TrialLedger,
    compute_candidate_id,
    compute_deflated_sharpe_ratio,
    compute_eligible_pbo,
    count_distinct_evaluated_l2_hashes,
    evaluate_l3_deterioration,
    purged_walk_forward_splits,
    validate_eprocess_evidence,
)
from tapelock.engine import _estimate_sell_dividend_tax
from tapelock.models import QuoteBar
from tapelock.rules import (
    calc_fee,
    is_main_board_stock,
    normalize_date_str,
    normalize_main_board_symbol,
    q2,
    to_decimal,
)
from tapelock.sandbox import (
    DEFAULT_STRESS_SCENARIOS,
    TRACK_A_NO_TRADE_BUFFER,
    SELL_PROCEEDS_DRIFT_RESERVE_RATE,
    AnonymizedPanel,
    AnonymizedPanelRunner,
    BacktestHarness,
    BacktestResult,
    PolicyAuditError,
    TRACK_B_MAX_PRICE_RMB,
    TrackBAllocator,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
    default_capital_for_track,
    slice_panel,
    validate_policy_ast,
)
from tapelock.shadow import ShadowLedger, ShadowOrderSpec
from tapelock.universe import DEFAULT_FREE_FLOAT_BAND, build_passive_null_weight_matrix

logger = logging.getLogger(__name__)

# Bump whenever the L2/L3 evaluator math changes. It is part of the eval cache key so an
# evaluator upgrade can never be served a verdict produced by the previous evaluator.
EVALUATOR_EPOCH = "l3-eprocess-2026.1"
# Owner-confirmed nominal executable cost baseline for L3 single-benchmark deterioration test.
DEFAULT_L3_EXEC_SCENARIO: Tuple[str, float, float] = DEFAULT_STRESS_SCENARIOS[0]
_TRACK_B_INFEAS_PREFIXES: Tuple[str, ...] = (
    "TRACK_B_PRICE_CAP_EXCEEDED:",
    "TRACK_B_LOT_AFFORDABILITY_FAILED:",
    "ENTRY_HURDLE_NOT_MET:",
)
# PIT warm-up sessions loaded ahead of start_date so rolling features are never NaN-truncated.
PIT_WARMUP_TRADING_DAYS = 120
# Live plan window/symbol budget must match the L2/L3 evaluation configuration (A-P1-4).
PLAN_MIN_LOOKBACK_DAYS = 250
PLAN_MAX_SYMBOLS = 120


def _duck_sql_path(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "''")


def _open_lake_connection(lake_path: Path) -> Tuple[duckdb.DuckDBPyConnection, bool]:
    duck_path = lake_path / "ashare_lake.duckdb"
    has_duck = duck_path.exists()
    con = duckdb.connect(str(duck_path), read_only=True) if has_duck else duckdb.connect(":memory:")
    return con, has_duck


def _date_range_sql(col: str, start_date: Optional[str], end_date: Optional[str]) -> Tuple[str, List[Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if start_date:
        clauses.append(f"LEFT(CAST({col} AS VARCHAR), 10) >= ?")
        params.append(normalize_date_str(start_date))
    if end_date:
        clauses.append(f"LEFT(CAST({col} AS VARCHAR), 10) <= ?")
        params.append(normalize_date_str(end_date))
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), params


def _flat_lake_source(path: Path, tables: set[str]) -> Optional[str]:
    if path.stem in tables:
        return path.stem
    return f"read_parquet('{_duck_sql_path(path)}')" if path.exists() else None


def _partitioned_lake_source(lake_path: Path, name: str, tables: set[str], has_duck: bool) -> Optional[str]:
    if has_duck and name in tables:
        return name
    part_dir = lake_path / name
    if part_dir.exists() and list(part_dir.glob("year=*/*.parquet")):
        return f"read_parquet('{_duck_sql_path(part_dir / 'year=*' / '*.parquet')}', hive_partitioning=true)"
    if part_dir.exists() and list(part_dir.glob("*.parquet")):
        return f"read_parquet('{_duck_sql_path(part_dir / '*.parquet')}')"
    flat = lake_path / f"{name}.parquet"
    return f"read_parquet('{_duck_sql_path(flat)}')" if flat.exists() else None


def _lake_trading_dates(con: duckdb.DuckDBPyConnection, lake_path: Path, tables: set[str], has_duck: bool) -> List[str]:
    cal_src = _flat_lake_source(lake_path / "dim_calendar.parquet", tables)
    if cal_src:
        rows = con.execute(
            f"SELECT DISTINCT LEFT(CAST(calendar_date AS VARCHAR), 10) FROM {cal_src} WHERE is_trading_day = 1 ORDER BY 1"
        ).fetchall()
        return [str(r[0]) for r in rows if r[0] is not None]
    bfq_src = _partitioned_lake_source(lake_path, "fact_daily_bfq", tables, has_duck)
    if not bfq_src:
        return []
    rows = con.execute(f"SELECT DISTINCT LEFT(CAST(trade_date AS VARCHAR), 10) FROM {bfq_src} ORDER BY 1").fetchall()
    return [str(r[0]) for r in rows if r[0] is not None]


def _parse_prebuilt_event_row(row: Tuple[Any, ...], selected_codes: Optional[set[str]]) -> Optional[EventFeature]:
    code = str(row[0]).strip().lower()
    if selected_codes is not None and code not in selected_codes:
        return None
    try:
        return EventFeature(
            code=code,
            event_type=EventType(str(row[1])),
            direction=float(row[2] or 0.0),
            magnitude=float(row[3] or 0.0),
            effective_trade_date=str(row[4]),
            first_seen_ts=str(row[5]) if row[5] is not None else None,
            source_id=str(row[6] or ""),
            ann_date=str(row[7] or row[4]),
            title=str(row[8] or ""),
        )
    except Exception:
        return None


def _query_cninfo_frame(
    con: duckdb.DuckDBPyConnection,
    ev_src: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    selected_codes: Optional[set[str]],
) -> Tuple[Optional[List[EventFeature]], Optional[pd.DataFrame]]:
    if not ev_src:
        return None, None
    try:
        cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {ev_src}").fetchall()}
        if {"event_type", "direction", "magnitude", "source_id"} <= cols:
            where, params = _date_range_sql("effective_trade_date", start_date, end_date)
            sql = (
                "SELECT code, event_type, direction, magnitude, "
                "LEFT(CAST(effective_trade_date AS VARCHAR), 10), first_seen_ts, source_id, "
                f"LEFT(CAST(ann_date AS VARCHAR), 10), title FROM {ev_src}{where}"
            )
            parsed = [_parse_prebuilt_event_row(r, selected_codes) for r in con.execute(sql, params).fetchall()]
            return [ev for ev in parsed if ev is not None], None
        where, params = _date_range_sql("ann_date", None, end_date)
        return None, con.execute(f"SELECT * FROM {ev_src}{where}", params).df()
    except duckdb.Error:
        return None, None


def _query_corp_frame(
    con: duckdb.DuckDBPyConnection, corp_src: Optional[str], end_date: Optional[str]
) -> Optional[pd.DataFrame]:
    if not corp_src:
        return None
    try:
        cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {corp_src}").fetchall()}
        date_col = "ex_date" if "ex_date" in cols else ("ann_date" if "ann_date" in cols else None)
        if date_col and end_date:
            return con.execute(
                f"SELECT * FROM {corp_src} WHERE LEFT(CAST({date_col} AS VARCHAR), 10) <= ?",
                [normalize_date_str(end_date)],
            ).df()
        return con.execute(f"SELECT * FROM {corp_src}").df()
    except duckdb.Error:
        return None


def _filter_events_window(
    events: List[EventFeature],
    start_date: Optional[str],
    end_date: Optional[str],
    selected_codes: Optional[set[str]],
) -> List[EventFeature]:
    s_dt = normalize_date_str(start_date) if start_date else None
    e_dt = normalize_date_str(end_date) if end_date else None
    return [
        ev for ev in events
        if (selected_codes is None or ev.code in selected_codes)
        and (s_dt is None or ev.effective_trade_date >= s_dt)
        and (e_dt is None or ev.effective_trade_date <= e_dt)
    ]


def _load_lake_events_internal(
    con: duckdb.DuckDBPyConnection,
    lake_path: Path,
    tables: set[str],
    has_duck: bool,
    start_date: Optional[str],
    end_date: Optional[str],
    selected_codes: Optional[set[str]],
) -> List[EventFeature]:
    ev_src = _partitioned_lake_source(lake_path, "fact_cninfo_events", tables, has_duck)
    prebuilt, cninfo_df = _query_cninfo_frame(con, ev_src, start_date, end_date, selected_codes)
    if prebuilt is not None:
        return prebuilt

    corp_df = _query_corp_frame(con, _flat_lake_source(lake_path / "fact_corp_actions.parquet", tables), end_date)
    if (cninfo_df is None or cninfo_df.empty) and (corp_df is None or corp_df.empty):
        return []

    dates = _lake_trading_dates(con, lake_path, tables, has_duck)
    return _filter_events_window(extract_event_features(cninfo_df, corp_df, dates), start_date, end_date, selected_codes)


def _query_daily_bfq(
    con: duckdb.DuckDBPyConnection,
    lake_path: Path,
    tables: set[str],
    has_duck: bool,
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    bfq_src = _partitioned_lake_source(lake_path, "fact_daily_bfq", tables, has_duck)
    if not bfq_src:
        return pd.DataFrame()
    inst_src = _flat_lake_source(lake_path / "dim_instrument.parquet", tables)
    where, params = _date_range_sql("b.trade_date", start_date, end_date)
    join_sql, sel_list = "", ""
    if inst_src:
        inst_cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {inst_src}").fetchall()}
        list_col = "ipo_date" if "ipo_date" in inst_cols else ("list_date" if "list_date" in inst_cols else None)
        if list_col:
            join_sql = f" LEFT JOIN {inst_src} i ON b.code = i.code"
            sel_list = f", i.{list_col} AS list_date"
    df = con.execute(f"SELECT b.*{sel_list} FROM {bfq_src} b{join_sql}{where} ORDER BY b.code, b.trade_date", params).df()
    if df.empty:
        return df
    df["code"] = df["code"].astype(str).str.strip().str.lower()
    return df[df["code"].map(is_main_board_stock)].copy()


def _top_liquid_codes(pool: pd.DataFrame, max_symbols: int) -> set[str]:
    """Pick up to max_symbols codes by trailing PIT liquidity (last row of the reference pool)."""
    ordered = pool.sort_values(["code_str", "trade_date"])
    last_rows = ordered.groupby("code_str", as_index=False).last()
    liquid_col = "median_amount_20d" if "median_amount_20d" in last_rows.columns else "amount"
    liquidity = pd.to_numeric(last_rows.get(liquid_col), errors="coerce")
    if liquidity.isna().all() and "amount" in last_rows.columns:
        liquidity = pd.to_numeric(last_rows.get("amount"), errors="coerce")
    ranked = (
        last_rows.assign(_liq=liquidity.fillna(0.0))
        .sort_values(["_liq", "code_str"], ascending=[False, True])
        .head(int(max_symbols))
    )
    return set(ranked["code_str"].astype(str).tolist())


def _pre_window_reference_rows(elig: pd.DataFrame, start_date: Optional[str]) -> pd.DataFrame:
    """Rows observable at start_date: the last row per code with trade_date <= start_date.

    Never consults future window rows, so a name that is ST/suspended at start_date cannot
    borrow later-window liquidity to displace a name that was eligible at start_date.
    """
    if elig.empty:
        return elig
    day = elig["trade_date"].astype(str).str.slice(0, 10)
    if start_date:
        cutoff = normalize_date_str(start_date)
        prefix = elig[day <= cutoff]
        if not prefix.empty:
            return prefix.sort_values(["code_str", "trade_date"]).groupby("code_str", as_index=False).last()
    earliest = str(day.min())
    return elig[day == earliest].sort_values(["code_str", "trade_date"]).groupby("code_str", as_index=False).last()


def _filter_pit_eligible_symbols(
    daily_df: pd.DataFrame,
    fin_df: Optional[pd.DataFrame],
    max_symbols: Optional[int],
    start_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[set[str]]]:
    """K2: apply PIT buy-eligibility (incl. free_float_band) BEFORE capping symbols.

    Eligibility and trailing liquidity are read from the last session at or before start_date
    (pre-window reference), never from future rows inside [start_date, end_date].
    """
    if daily_df.empty or max_symbols is None or int(max_symbols) <= 0:
        return daily_df, None
    from tapelock.universe import filter_buy_universe

    elig = filter_buy_universe(daily_df, financials_pit_df=fin_df)
    reference = _pre_window_reference_rows(elig, start_date)
    pool = reference[reference["buy_eligible"]] if "buy_eligible" in reference.columns else reference
    if pool.empty:
        pool = reference  # never wipe the universe out entirely
    selected = _top_liquid_codes(pool, int(max_symbols)) if not pool.empty else set()
    if not selected:
        return daily_df, None
    codes = daily_df["code"].astype(str).str.strip().str.lower()
    return daily_df[codes.isin(selected)].copy(), selected


def _restrict_financials(fin_df: Optional[pd.DataFrame], selected_codes: Optional[set[str]]) -> Optional[pd.DataFrame]:
    if fin_df is None or fin_df.empty or selected_codes is None or "code" not in fin_df.columns:
        return fin_df
    out = fin_df.copy()
    out["code"] = out["code"].astype(str).str.strip().str.lower()
    return out[out["code"].isin(selected_codes)].copy()


def _query_financials_pit(
    con: duckdb.DuckDBPyConnection,
    lake_path: Path,
    tables: set[str],
    end_date: Optional[str],
    selected_codes: Optional[set[str]],
) -> Optional[pd.DataFrame]:
    fin_src = _flat_lake_source(lake_path / "fact_financials_pit.parquet", tables)
    if not fin_src:
        return None
    fin_where, fin_params = _date_range_sql("pub_date", None, end_date)
    fin_df = con.execute(f"SELECT * FROM {fin_src}{fin_where}", fin_params).df()
    if selected_codes is not None and not fin_df.empty and "code" in fin_df.columns:
        fin_df["code"] = fin_df["code"].astype(str).str.strip().str.lower()
        fin_df = fin_df[fin_df["code"].isin(selected_codes)].copy()
    return fin_df


def _resolve_warmup_start(
    con: duckdb.DuckDBPyConnection, lake_path: Path, tables: set[str], has_duck: bool,
    start_date: Optional[str], warmup_days: int,
) -> Optional[str]:
    """Return the first date to load so >= warmup_days sessions precede start_date."""
    if not start_date or int(warmup_days) <= 0:
        return start_date
    all_dates = _lake_trading_dates(con, lake_path, tables, has_duck)
    target = normalize_date_str(start_date)
    prior = [d for d in all_dates if d < target]
    if not prior:
        return start_date
    return prior[max(0, len(prior) - int(warmup_days))]


def _load_lake_tables(
    lake_dir: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    *,
    max_symbols: Optional[int] = None,
    warmup_days: int = 0,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[EventFeature]]:
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        raise FileNotFoundError(f"Lake directory not found: {lake_path}")
    con, has_duck = _open_lake_connection(lake_path)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        load_start = _resolve_warmup_start(con, lake_path, tables, has_duck, start_date, warmup_days)
        daily_df = _query_daily_bfq(con, lake_path, tables, has_duck, load_start, end_date)
        if daily_df.empty:
            return daily_df, None, []
        fin_df = _query_financials_pit(con, lake_path, tables, end_date, None)
        daily_df, selected_codes = _filter_pit_eligible_symbols(daily_df, fin_df, max_symbols, start_date=start_date)
        fin_df = _restrict_financials(fin_df, selected_codes)
        events = _load_lake_events_internal(con, lake_path, tables, has_duck, start_date, end_date, selected_codes)
        if not daily_df.empty:
            daily_df = _prepare_and_slice_panel_frame(daily_df, fin_df, start_date, end_date)
        return daily_df.reset_index(drop=True), fin_df, events
    finally:
        con.close()


def _append_placeholder_session(daily_df: pd.DataFrame, dt: str) -> pd.DataFrame:
    """Append a synthetic `dt` bar carrying forward the latest ingested session's values.

    AnonymizedPanel numeric features are ts_delay(..., 1) and run_policy lags buy_eligible and
    shifts weights[:-1] = weights[1:]. Without a row for `dt`, the last ingested session (dt-1)
    would be shifted completely off the panel; with the placeholder, row `dt` carries dt-1's
    actual features/eligibility and the shifted weight row is the live signal for `dt`.
    """
    if daily_df.empty:
        return daily_df
    dt_norm = normalize_date_str(dt)
    days = daily_df["trade_date"].astype(str).str.slice(0, 10)
    latest = str(days.max())
    if latest >= dt_norm:
        return daily_df
    last_rows = daily_df[days == latest].copy()
    if last_rows.empty:
        return daily_df
    placeholder = last_rows.copy()
    placeholder["trade_date"] = dt_norm
    last_close = pd.to_numeric(last_rows["close"], errors="coerce").to_numpy()
    for col in ("open", "high", "low", "close", "preclose", "ex_rights_ref_price"):
        if col in placeholder.columns:
            placeholder[col] = last_close
    for col in ("trading_days_listed", "median_amount_20d", "float_mcap"):
        if col in placeholder.columns:
            placeholder[col] = last_rows[col].to_numpy()
    return pd.concat([daily_df, placeholder], ignore_index=True)


def _prepare_and_slice_panel_frame(
    daily_df: pd.DataFrame, fin_df: Optional[pd.DataFrame],
    start_date: Optional[str], end_date: Optional[str],
) -> pd.DataFrame:
    """Compute PIT features on the warmed-up history, then slice to [start_date, end_date]."""
    from tapelock.universe import prepare_pit_daily_panel

    warmed = prepare_pit_daily_panel(daily_df, financials_pit_df=fin_df)
    if not start_date and not end_date:
        return warmed
    mask = pd.Series(True, index=warmed.index)
    if start_date:
        mask &= warmed["trade_date"] >= normalize_date_str(start_date)
    if end_date:
        mask &= warmed["trade_date"] <= normalize_date_str(end_date)
    return warmed[mask].copy()


def _empty_anonymized_panel() -> AnonymizedPanel:
    return AnonymizedPanel(
        trade_dates=(), codes=(), feature_names=(), tensor=np.zeros((0, 0, 0)),
        buy_eligible=np.zeros((0, 0), dtype=bool), close_prices=np.zeros((0, 0)),
        open_prices=np.zeros((0, 0)), high_prices=np.zeros((0, 0)),
        low_prices=np.zeros((0, 0)), preclose_prices=np.zeros((0, 0)),
        ex_rights_ref_prices=np.zeros((0, 0)), amounts=np.zeros((0, 0)),
        median_amount_20d=np.zeros((0, 0)), is_suspended=np.zeros((0, 0), dtype=bool),
        is_st=np.zeros((0, 0), dtype=bool), trading_day_index=np.zeros((0, 0)),
    )


def load_pit_panel(
    lake_dir: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    *,
    max_symbols: Optional[int] = None,
    free_float_band: Optional[Tuple[float, float]] = None,
    require_float_mcap: Optional[bool] = None,
    event_halflife_days: float = 0.0,
    warmup_days: int = PIT_WARMUP_TRADING_DAYS,
    pad_session_date: Optional[str] = None,
) -> AnonymizedPanel:
    """Load strictly PIT Main Board data from DuckDB/Parquet lake into an AnonymizedPanel."""
    daily_df, fin_df, events = _load_lake_tables(
        lake_dir, start_date=start_date, end_date=end_date,
        max_symbols=max_symbols, warmup_days=warmup_days,
    )
    if daily_df.empty:
        return _empty_anonymized_panel()
    if pad_session_date:
        daily_df = _append_placeholder_session(daily_df, pad_session_date)
    return build_anonymized_panel(
        daily_df, events, financials_pit_df=fin_df,
        free_float_band=free_float_band, require_float_mcap=require_float_mcap,
        event_halflife_days=event_halflife_days,
    )


def _try_get_registry(shadow_db: Path) -> Optional[Any]:
    try:
        from tapelock.strategies.registry import StrategyRegistry
        return StrategyRegistry(Path(shadow_db))
    except ImportError:
        return None


def _resolve_strategy(strategy: Union[str, Any], strategy_loader: Optional[Callable[[str], Any]] = None) -> Any:
    if not isinstance(strategy, str):
        return strategy
    if strategy_loader is not None:
        return strategy_loader(strategy)
    from tapelock.strategies.seeds import get_strategy
    return get_strategy(strategy)


def _extract_strategy_fields(spec: Any) -> Dict[str, Any]:
    getter = spec.get if isinstance(spec, Mapping) else (lambda k, d=None: getattr(spec, k, d))
    sid = str(getter("strategy_id", None) or getter("id", None) or "anonymous")
    return {
        "strategy_id": sid,
        "source_code": str(getter("source_code", "") or ""),
        "signal_fn": getter("signal_fn", None),
        "params": dict(getter("params", None) or {}),
        "feature_mode": str(getter("feature_mode", None) or "combined"),
        "tracks": tuple(getter("tracks", None) or ("A",)),
    }


def _run_sandbox_checks(
    source_code: str,
    panel: AnonymizedPanel,
    *,
    feature_mode: str = "combined",
    seed: int = 42,
) -> Tuple[bool, bool, bool, List[str], Optional[np.ndarray]]:
    if not source_code.strip():
        return False, False, False, ["MISSING_SOURCE_CODE"], None
    audit = validate_policy_ast(source_code)
    if not audit.valid:
        return False, False, False, [f"AST_AUDIT_FAILED:{r}" for r in audit.reasons], None

    runner = AnonymizedPanelRunner(seed=seed)
    try:
        weights, _ = runner.run_policy(source_code, panel, feature_mode=feature_mode, seed=seed)
    except (PolicyAuditError, Exception) as exc:
        return False, False, False, [f"POLICY_EXEC_FAILED:{exc}"], None

    causality_ok, caus_errs = check_prefix_causality(runner, source_code, panel, feature_mode=feature_mode, seed=seed)
    perm_ok, perm_errs = check_asset_permutation_invariance(runner, source_code, panel, feature_mode=feature_mode)
    return True, causality_ok, perm_ok, [*caus_errs, *perm_errs], weights


def _resolve_wf_params(
    n_days: int, train_min: Optional[int], test_block: Optional[int], embargo_days: int
) -> Tuple[int, int]:
    eff_train = int(train_min) if train_min is not None else int(DEFAULT_L2_TRAIN_MIN_DAYS)
    eff_test = int(test_block) if test_block is not None else int(DEFAULT_L2_TEST_BLOCK_DAYS)
    return eff_train, eff_test


def _daily_sr(returns: np.ndarray) -> float:
    if len(returns) <= 1:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    return float(np.mean(returns) / sd) if sd > 1e-12 else 0.0


def _run_wf_cv(
    panel: AnonymizedPanel,
    source_code: str,
    *,
    feature_mode: str,
    track: str,
    embargo_days: int,
    train_min: Optional[int],
    test_block: Optional[int],
    seed: int,
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    n_days = len(panel.trade_dates)
    eff_train, eff_test = _resolve_wf_params(n_days, train_min, test_block, embargo_days)
    splits = (
        purged_walk_forward_splits(n_days, eff_train, eff_test, embargo_days=embargo_days)
        if n_days >= eff_train + embargo_days + eff_test
        else []
    )
    if not splits:
        return {"splits_count": 0, "splits": [], "oos_days": 0, "oos_dates": [], "mean_sharpe": 0.0, "cum_return": 0.0}, np.array([], dtype=np.float64)

    runner = AnonymizedPanelRunner(seed=seed)
    cap = default_capital_for_track(track)
    bt = BacktestHarness(initial_cash=cap)
    split_summaries: List[Dict[str, Any]] = []
    oos_rets: List[np.ndarray] = []
    oos_dates: List[str] = []

    for sp in splits:
        w_prefix, _ = runner.run_policy(source_code, slice_panel(panel, 0, sp.test_end), feature_mode=feature_mode, seed=seed)
        test_panel = slice_panel(panel, sp.test_start, sp.test_end)
        res = bt.run(
            test_panel, w_prefix[sp.test_slice], scenario_name=f"wf_{sp.split_id}",
            track_mode=track, corp_actions_by_date=corp_actions_by_date, auto_lcb_gross_h=True,
        )
        cum_ret = float(res.nav_series[-1] / float(cap) - 1.0) if len(res.nav_series) else 0.0
        split_summaries.append({
            "split_id": sp.split_id,
            "test_start": test_panel.trade_dates[0],
            "test_end": test_panel.trade_dates[-1],
            "days": len(test_panel.trade_dates),
            "daily_sr": _daily_sr(res.daily_returns),
            "cum_return": cum_ret,
            "fees": float(res.total_fees),
            "violations": list(res.constraint_violations),
        })
        oos_rets.append(res.daily_returns)
        oos_dates.extend(str(d) for d in test_panel.trade_dates)

    concat_oos = np.concatenate(oos_rets)
    return {
        "splits_count": len(split_summaries),
        "oos_days": int(len(concat_oos)),
        "oos_dates": oos_dates,
        "mean_sharpe": float(np.mean([s["daily_sr"] for s in split_summaries])),
        "cum_return": float(np.prod(1.0 + concat_oos) - 1.0) if len(concat_oos) else 0.0,
        "splits": split_summaries,
    }, concat_oos


def _summarize_stress_grid(grid: Mapping[str, BacktestResult], initial_cash: float) -> Tuple[Dict[str, Any], List[str]]:
    summary: Dict[str, Any] = {}
    violations: List[str] = []
    for name, res in grid.items():
        cum_ret = float(res.nav_series[-1] / initial_cash - 1.0) if len(res.nav_series) and initial_cash > 0 else 0.0
        summary[name] = {
            "cum_return": cum_ret,
            "daily_sr": _daily_sr(res.daily_returns),
            "mean_daily_return": float(np.mean(res.daily_returns)) if len(res.daily_returns) else 0.0,
            "total_fees": float(res.total_fees),
            "constraint_violations": list(res.constraint_violations),
        }
        violations.extend(res.constraint_violations)
    return summary, violations


def _resolve_panel_and_daily(
    lake_dir: Path,
    start_date: str,
    end_date: str,
    max_symbols: int,
    panel: Optional[AnonymizedPanel],
    daily_df: Optional[pd.DataFrame],
) -> Tuple[AnonymizedPanel, pd.DataFrame]:
    if panel is not None and daily_df is not None:
        return panel, daily_df
    loaded_daily, fin_df, events = _load_lake_tables(
        lake_dir, start_date=start_date, end_date=end_date,
        max_symbols=max_symbols, warmup_days=PIT_WARMUP_TRADING_DAYS,
    )
    eff_daily = daily_df if daily_df is not None else loaded_daily
    if panel is not None:
        return panel, eff_daily
    eff_panel = build_anonymized_panel(eff_daily, events, financials_pit_df=fin_df) if not eff_daily.empty else _empty_anonymized_panel()
    return eff_panel, eff_daily


def load_panel_corp_actions(
    lake_dir: Optional[Path], panel: AnonymizedPanel
) -> Dict[str, List[Tuple[str, Any]]]:
    """Load fact_corp_actions restricted to the panel's trading window (A-P0-4)."""
    if lake_dir is None or not panel.trade_dates:
        return {}
    from tapelock.corp_actions_feed import apply_corp_actions_map_by_date

    by_date = load_corp_actions_by_date(
        Path(lake_dir), start_date=panel.trade_dates[0], end_date=panel.trade_dates[-1]
    )
    return apply_corp_actions_map_by_date(by_date, panel.trade_dates)


def _write_backtest_report(output_dir: Optional[Path], sid: str, result: Dict[str, Any]) -> Optional[str]:
    if output_dir is None:
        return None
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r_path = out_dir / f"backtest_{sid}.json"
    result["report_path"] = str(r_path)
    r_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(r_path)


def _record_registry_verdict(
    shadow_db: Path,
    sid: str,
    params: Mapping[str, Any],
    stage: str,
    passed: bool,
    payload: Mapping[str, Any],
    *,
    source_code: str = "",
    tracks: Tuple[str, ...] = ("A", "B"),
) -> None:
    registry = _try_get_registry(shadow_db)
    if registry is None:
        return
    try:
        existing = {s["strategy_id"] for s in registry.list_strategies()}
        if sid not in existing:
            from tapelock.strategies.protocol import StrategySpec
            spec = StrategySpec(
                strategy_id=sid,
                name=sid,
                description=sid,
                source_code=source_code or "# external",
                signal_fn=lambda _p: np.zeros((1, 1)),
                params=dict(params),
                tracks=tuple(tracks),
            )
            registry.register_candidate(spec, source="research")
        registry.record_verdict(sid, stage, passed, dict(payload))
    except Exception as exc:
        logger.debug("StrategyRegistry record skipped: %s", exc)


def _ledger_n_trials(ledger_db: Optional[Path]) -> int:
    """Read the authoritative cumulative trial count without creating the ledger file."""
    if ledger_db is None:
        return 1
    path = Path(ledger_db)
    if not path.exists():
        return 1
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)) as conn:
            row = conn.execute("SELECT COUNT(*) FROM trials").fetchone()
        return max(1, int(row[0] or 0))
    except sqlite3.Error:
        return 1


def _l2_peer_pbo_matrix(
    eff_panel: AnonymizedPanel, strat_grid: Mapping[str, BacktestResult], *,
    track: str, corp: Any,
    financials_pit_df: Optional[pd.DataFrame] = None,
    peer_returns: Optional[Sequence[np.ndarray]] = None,
    own_returns: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """CSCV peer matrix from >= 4 distinct real aligned strategy series (excludes passive_null)."""
    if own_returns is not None:
        strat_rets = np.asarray(own_returns, dtype=np.float64)
    else:
        first_scen = sorted(strat_grid.keys())[0]
        strat_rets = np.asarray(strat_grid[first_scen].daily_returns, dtype=np.float64)
    if len(strat_rets) < 8:
        return None
    cols = _peer_matrix_columns(strat_rets, peer_returns)
    if len(cols) < MIN_PBO_STRATEGIES:
        return None
    return np.column_stack(cols)


def _is_valid_peer_series(arr: np.ndarray, expected_shape: Tuple[int, ...]) -> bool:
    return bool(arr.shape == expected_shape and np.all(np.isfinite(arr)) and float(np.std(arr)) > 1e-12)


def _peer_matrix_columns(
    own: np.ndarray, peer_returns: Optional[Sequence[np.ndarray]],
) -> List[np.ndarray]:
    """Own returns + distinct real peer candidates (identical shape, finite, non-constant; no passive_null)."""
    if own.ndim != 1 or own.size < 8 or not _is_valid_peer_series(own, own.shape):
        return []
    cols: List[np.ndarray] = [own]
    for candidate in (peer_returns or ()):
        arr = np.asarray(candidate, dtype=np.float64)
        if _is_valid_peer_series(arr, own.shape) and not any(np.allclose(arr, c) for c in cols):
            cols.append(arr)
    return cols


def _diag_top3_winner_removal_ret(daily_returns: np.ndarray) -> Optional[float]:
    rets = np.asarray(daily_returns, dtype=np.float64)
    if rets.size == 0:
        return None
    trimmed = rets.copy()
    top_idx = np.argsort(trimmed)[-3:]
    trimmed[top_idx] = 0.0
    return float(np.prod(1.0 + trimmed) - 1.0)


def _diag_signal_halflife(weights: Optional[np.ndarray], panel: AnonymizedPanel) -> Optional[Dict[str, Any]]:
    """Mean T+1 / T+2 close-to-close return of newly-entered names (signal decay probe)."""
    if weights is None or panel.shape[0] < 4:
        return None
    closes = np.asarray(panel.close_prices, dtype=np.float64)
    held = np.asarray(weights, dtype=np.float64) > 0.0
    entries = held[1:] & ~held[:-1]
    rets = np.zeros_like(closes)
    rets[1:] = np.where(closes[:-1] > 0, closes[1:] / np.where(closes[:-1] > 0, closes[:-1], 1.0) - 1.0, 0.0)
    horizon = {"t1": np.zeros(entries.shape), "t2": np.zeros(entries.shape)}
    horizon["t1"][:] = rets[1:]
    if closes.shape[0] > 2:
        horizon["t2"][:-1] = rets[2:]
    out: Dict[str, Any] = {}
    for key, series in horizon.items():
        vals = series[entries]
        out[key] = float(np.mean(vals)) if vals.size else None
    t1 = out.get("t1")
    return {"t1_close": t1, "t1_open": t1, "t2": out.get("t2"), "entries": int(entries.sum())}


def _diag_translation_fidelity_60d_corr(
    weights: Optional[np.ndarray], panel: AnonymizedPanel, semantic_signal: Optional[np.ndarray] = None,
) -> Optional[float]:
    """60-day correlation between the S1 rule direction and realized positioning (telemetry only)."""
    if weights is None or semantic_signal is None or panel.shape[0] == 0:
        return None
    w = np.asarray(weights, dtype=np.float64)[-60:]
    s = np.asarray(semantic_signal, dtype=np.float64)[-60:]
    if w.shape != s.shape or w.size < 3:
        return None
    w_flat, s_flat = w.reshape(-1), s.reshape(-1)
    if np.std(w_flat) == 0 or np.std(s_flat) == 0:
        return None
    return float(np.corrcoef(w_flat, s_flat)[0, 1])


def _diag_param_plateau_sharpe_ratio(
    source_code: str, params: Mapping[str, Any], panel: AnonymizedPanel, base_sharpe: float,
    *, track: str, corp: Any, feature_mode: str, seed: int,
) -> Optional[float]:
    """Worst-case Sharpe under a +-20% numeric-parameter perturbation, relative to base."""
    variants = _param_perturbation_sources(source_code, params)
    if not variants or not math.isfinite(float(base_sharpe)) or float(base_sharpe) <= 0.0:
        return None
    worst: Optional[float] = None
    for _label, perturbed in variants:
        sharpe = _policy_sharpe(
            perturbed, panel, track=track, corp=corp, feature_mode=feature_mode, seed=seed,
        )
        if sharpe is None:
            return None
        worst = sharpe if worst is None else min(worst, sharpe)
    return None if worst is None else float(worst / float(base_sharpe))


def _param_perturbation_sources(source_code: str, params: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """Return [(label, perturbed_source)] for every numeric param referenced as a literal."""
    out: List[Tuple[str, str]] = []
    for key, raw in sorted((params or {}).items()):
        if isinstance(raw, bool):
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        for factor in (0.8, 1.2):
            pattern = re.compile(rf"(\b{re.escape(str(key))}\s*=\s*)-?[0-9]+(?:\.[0-9]+)?")
            if pattern.search(source_code):
                new_val = round(num * factor, 6)
                out.append((f"{key}*{factor}", pattern.sub(rf"\g<1>{new_val}", source_code, count=1)))
    return out


def _policy_sharpe(
    source_code: str, panel: AnonymizedPanel, *, track: str, corp: Any, feature_mode: str, seed: int,
) -> Optional[float]:
    """Annualised-ish Sharpe of a policy variant run through the same harness as the base case."""
    try:
        weights, _audit = AnonymizedPanelRunner(seed=seed).run_policy(
            source_code, panel, feature_mode=feature_mode, seed=seed,
        )
        res = BacktestHarness(initial_cash=default_capital_for_track(track)).run(
            panel, weights, scenario_name="plateau", track_mode=track,
            corp_actions_by_date=corp, auto_lcb_gross_h=True,
        )
    except Exception:
        return None
    rets = np.asarray(res.daily_returns, dtype=np.float64)
    std = float(np.std(rets))
    if rets.size < 2 or std <= 0.0:
        return None
    return float(np.mean(rets) / std * math.sqrt(252.0))


def _diagnostic_telemetry(
    *, source_code: str, params: Optional[Mapping[str, Any]], panel: AnonymizedPanel,
    weights: Optional[np.ndarray], daily_returns: Optional[np.ndarray], base_sharpe: float,
    track: str, corp: Any, feature_mode: str, seed: int,
    semantic_signal: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Non-gating diagnostics attached to L2/L3 payloads (never used as promotion cutoffs)."""
    rets = np.asarray(daily_returns, dtype=np.float64) if daily_returns is not None else np.array([])
    return {
        "evaluator_epoch": EVALUATOR_EPOCH,
        "top3_winner_removal_ret": _diag_top3_winner_removal_ret(rets),
        "param_plateau_sharpe_ratio": _diag_param_plateau_sharpe_ratio(
            source_code, params or {}, panel, base_sharpe, track=track, corp=corp,
            feature_mode=feature_mode, seed=seed,
        ),
        "signal_halflife": _diag_signal_halflife(weights, panel),
        "translation_fidelity_60d_corr": _diag_translation_fidelity_60d_corr(
            weights, panel, semantic_signal=semantic_signal,
        ),
        "diagnostic_only": True,
    }


def _evaluate_backtest_metrics(
    eff_panel: AnonymizedPanel,
    source_code: str,
    weights: np.ndarray,
    *,
    feature_mode: str,
    track: str,
    embargo_days: int,
    train_min: Optional[int],
    test_block: Optional[int],
    seed: int,
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]] = None,
    n_trials: int = 1,
    financials_pit_df: Optional[pd.DataFrame] = None,
    peer_returns: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str], float, float, Optional[float], int]:
    cap = default_capital_for_track(track)
    grid = BacktestHarness(initial_cash=cap).run_stress_grid(
        eff_panel, weights, track_mode=track, corp_actions_by_date=corp_actions_by_date,
        auto_lcb_gross_h=True,
    )
    stress_metrics, const_errs = _summarize_stress_grid(grid, float(cap))
    cv_metrics, oos_rets = _run_wf_cv(
        eff_panel, source_code, feature_mode=feature_mode, track=track,
        embargo_days=embargo_days, train_min=train_min, test_block=test_block, seed=seed,
        corp_actions_by_date=corp_actions_by_date,
    )
    if len(oos_rets) < 3:
        const_errs.append("INSUFFICIENT_WF_OOS_HISTORY")
        cv_metrics["_eval_returns"] = []
        return cv_metrics, stress_metrics, const_errs, 0.0, 0.0, None, 0
    eval_rets = oos_rets
    dsr_val, sample_sr = compute_deflated_sharpe_ratio(eval_rets, n_trials=max(1, int(n_trials)))
    pbo_val, peer_cols = None, 0
    pbo_mat = _l2_peer_pbo_matrix(
        eff_panel, grid, track=track, corp=corp_actions_by_date,
        financials_pit_df=financials_pit_df, peer_returns=peer_returns, own_returns=eval_rets,
    )
    if pbo_mat is not None:
        cscv = compute_eligible_pbo(pbo_mat, n_blocks=8, min_strategies=MIN_PBO_STRATEGIES)
        if cscv is not None:
            pbo_val, peer_cols = cscv.pbo, int(cscv.n_strategies)
    cv_metrics["_eval_returns"] = [float(x) for x in np.asarray(eval_rets, dtype=np.float64)]
    return cv_metrics, stress_metrics, const_errs, dsr_val, sample_sr, pbo_val, peer_cols


def _empty_backtest_result(sid: str, cand_id: str) -> Dict[str, Any]:
    return {
        "strategy_id": sid, "candidate_id": cand_id, "passed": False,
        "ast_ok": False, "causality_ok": False, "permutation_ok": False,
        "cv_metrics": {"splits_count": 0, "oos_days": 0, "mean_sharpe": 0.0, "cum_return": 0.0},
        "dsr": 0.0, "sample_sr": 0.0, "pbo": None, "report_path": None, "errors": ["EMPTY_PANEL"],
        "diagnostics": {"evaluator_epoch": EVALUATOR_EPOCH, "diagnostic_only": True},
        "evaluator_epoch": EVALUATOR_EPOCH, "pbo_peer_count": 0, "daily_returns_oos": [],
    }


def _assemble_backtest_result(
    sid: str,
    cand_id: str,
    track: str,
    eff_panel: AnonymizedPanel,
    ast_ok: bool,
    causality_ok: bool,
    perm_ok: bool,
    errors: List[str],
    cv_metrics: Dict[str, Any],
    stress_metrics: Dict[str, Any],
    dsr_val: float,
    sample_sr: float,
    pbo_val: Optional[float],
    dsr_threshold: float,
    pbo_threshold: float,
) -> Dict[str, Any]:
    pbo_ok = (pbo_val is None) or (pbo_val <= float(pbo_threshold))
    passed = bool(ast_ok and causality_ok and perm_ok and not errors and dsr_val >= float(dsr_threshold) and pbo_ok)
    return {
        "strategy_id": sid, "candidate_id": cand_id, "track": str(track).upper(),
        "start_date": eff_panel.trade_dates[0], "end_date": eff_panel.trade_dates[-1],
        "days": len(eff_panel.trade_dates), "symbols": len(eff_panel.codes),
        "passed": passed, "ast_ok": ast_ok, "causality_ok": causality_ok, "permutation_ok": perm_ok,
        "cv_metrics": cv_metrics, "stress_metrics": stress_metrics,
        "dsr": float(dsr_val), "sample_sr": float(sample_sr),
        "pbo": float(pbo_val) if pbo_val is not None else None,
        "report_path": None, "errors": list(dict.fromkeys(errors)),
    }


def run_backtest(
    strategy_id: Union[str, Any], lake_dir: Path, shadow_db: Path, start_date: str, end_date: str, *,
    max_symbols: int = 120, output_dir: Optional[Path] = None,
    strategy_loader: Optional[Callable[[str], Any]] = None, track: str = "A",
    embargo_days: int = DEFAULT_EMBARGO_DAYS, train_min: Optional[int] = None, test_block: Optional[int] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD, pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    seed: int = 42, panel: Optional[AnonymizedPanel] = None, daily_df: Optional[pd.DataFrame] = None,
    ledger_db: Optional[Path] = None, financials_pit_df: Optional[pd.DataFrame] = None,
    peer_returns: Optional[Sequence[np.ndarray]] = None, semantic_signal: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run L2 AST, causality, permutation, Purged WF-CV, DSR, and CSCV/PBO backtest."""
    fields = _extract_strategy_fields(_resolve_strategy(strategy_id, strategy_loader))
    sid, source_code, feature_mode = fields["strategy_id"], fields["source_code"], fields["feature_mode"]
    cand_id = compute_candidate_id(sid, feature_mode, source_code, fields["params"])
    eff_panel, _ = _resolve_panel_and_daily(lake_dir, start_date, end_date, max_symbols, panel, daily_df)

    if len(eff_panel.trade_dates) == 0 or len(eff_panel.codes) == 0:
        return _empty_backtest_result(sid, cand_id)

    ast_ok, causality_ok, perm_ok, errors, weights = _run_sandbox_checks(
        source_code, eff_panel, feature_mode=feature_mode, seed=seed
    )
    cv_metrics: Dict[str, Any] = {"splits_count": 0, "oos_days": 0, "mean_sharpe": 0.0, "cum_return": 0.0}
    stress_metrics: Dict[str, Any] = {}
    dsr_val, sample_sr, pbo_val = 0.0, 0.0, None
    pbo_peer_count, eval_rets, telemetry = 0, np.array([]), {}
    sha = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
    if ast_ok and weights is not None:
        n_l2_trials = count_distinct_evaluated_l2_hashes(
            ledger_db=ledger_db, shadow_db=shadow_db,
            as_of_date=eff_panel.trade_dates[-1], current_source_sha256=sha,
        )
        block = _backtest_metrics_block(
            lake_dir=lake_dir, eff_panel=eff_panel, source_code=source_code, weights=weights,
            fields=fields, track=track, feature_mode=feature_mode, embargo_days=embargo_days,
            train_min=train_min, test_block=test_block, seed=seed, ledger_db=ledger_db,
            financials_pit_df=financials_pit_df, peer_returns=peer_returns,
            semantic_signal=semantic_signal, n_trials=n_l2_trials,
        )
        cv_metrics, stress_metrics = block["cv_metrics"], block["stress_metrics"]
        dsr_val, sample_sr, pbo_val = block["dsr"], block["sample_sr"], block["pbo"]
        pbo_peer_count, eval_rets, telemetry = block["pbo_peer_count"], block["eval_rets"], block["telemetry"]
        errors.extend(block["errors"])

    result = _assemble_backtest_result(
        sid, cand_id, track, eff_panel, ast_ok, causality_ok, perm_ok, errors,
        cv_metrics, stress_metrics, dsr_val, sample_sr, pbo_val, dsr_threshold, pbo_threshold,
    )
    _attach_backtest_extras(result, max_symbols, telemetry, evaluator_epoch_pbo=pbo_peer_count, eval_rets=eval_rets)
    _write_backtest_report(output_dir, sid, result)
    _record_registry_verdict(
        shadow_db, sid, fields["params"], "L2_BACKTEST", result["passed"],
        {**result, "source_sha256": sha, "track": str(track).upper(), "max_symbols": int(max_symbols)},
        source_code=source_code, tracks=fields["tracks"],
    )
    return result


def _attach_backtest_extras(
    result: Dict[str, Any], max_symbols: int, telemetry: Mapping[str, Any], *,
    evaluator_epoch_pbo: int, eval_rets: np.ndarray,
) -> None:
    """Attach epoch/telemetry fields (kept out of run_backtest for readability)."""
    result["max_symbols"] = int(max_symbols)
    result["diagnostics"] = dict(telemetry)
    result["evaluator_epoch"] = EVALUATOR_EPOCH
    result["pbo_peer_count"] = int(evaluator_epoch_pbo)
    result["daily_returns_oos"] = [float(x) for x in eval_rets]
    result["oos_dates"] = list((result.get("cv_metrics") or {}).get("oos_dates") or [])


def _backtest_metrics_block(
    *, lake_dir: Path, eff_panel: AnonymizedPanel, source_code: str, weights: np.ndarray,
    fields: Mapping[str, Any], track: str, feature_mode: str, embargo_days: int,
    train_min: Optional[int], test_block: Optional[int], seed: int, ledger_db: Optional[Path],
    financials_pit_df: Optional[pd.DataFrame], peer_returns: Optional[Sequence[np.ndarray]],
    semantic_signal: Optional[np.ndarray], n_trials: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate L2 metrics and attach the non-gating Wave-5 diagnostics."""
    corp_actions = load_panel_corp_actions(lake_dir, eff_panel)
    eff_n_trials = int(n_trials) if n_trials is not None else _ledger_n_trials(ledger_db)
    cv_metrics, stress_metrics, const_errs, dsr_val, sample_sr, pbo_val, peers = _evaluate_backtest_metrics(
        eff_panel, source_code, weights, feature_mode=feature_mode, track=track,
        embargo_days=embargo_days, train_min=train_min, test_block=test_block, seed=seed,
        corp_actions_by_date=corp_actions, n_trials=eff_n_trials,
        financials_pit_df=financials_pit_df, peer_returns=peer_returns,
    )
    eval_rets = np.asarray(cv_metrics.pop("_eval_returns", []), dtype=np.float64)
    telemetry = _diagnostic_telemetry(
        source_code=source_code, params=fields["params"], panel=eff_panel, weights=weights,
        daily_returns=eval_rets, base_sharpe=float(cv_metrics.get("mean_sharpe", 0.0) or 0.0),
        track=track, corp=corp_actions, feature_mode=feature_mode, seed=seed,
        semantic_signal=semantic_signal,
    )
    return {
        "cv_metrics": cv_metrics, "stress_metrics": stress_metrics, "errors": const_errs,
        "dsr": dsr_val, "sample_sr": sample_sr, "pbo": pbo_val, "pbo_peer_count": peers,
        "eval_rets": eval_rets, "telemetry": telemetry,
    }


def _registry_source_sha(registry: Any, strategy_id: str) -> str:
    """Best-effort lookup of the registered source sha used to brand an L3 verdict."""
    if registry is None:
        return ""
    try:
        row = next((r for r in registry.list_strategies() if r["strategy_id"] == strategy_id), None)
    except Exception:
        return ""
    return str((row or {}).get("source_sha256") or "")


def _verify_persisted_eprocess_receipt(
    ledger_db: Optional[Path], track: str, strategy_id: str, pinned_sha: str, verdict_dict: Mapping[str, Any],
) -> None:
    if ledger_db is None or not Path(ledger_db).exists():
        raise ValueError("MISSING_PERSISTED_L3_RECEIPT:ledger_db_missing")
    cand_id = verdict_dict.get("candidate_id")
    lb_start = verdict_dict.get("lockbox_start")
    lb_end = verdict_dict.get("lockbox_end")
    if not (lb_start and lb_end):
        raise ValueError("INCOMPLETE_L3_EVIDENCE:missing_lockbox_window")
    receipt = TrialLedger(Path(ledger_db)).has_bound_l3_pass(
        strategy_family=strategy_id, track=str(track or "A").upper(), source_sha256=pinned_sha,
        candidate_id=(str(cand_id) if cand_id else None),
        lockbox_start=str(lb_start), lockbox_end=str(lb_end),
    )
    if receipt is None:
        raise ValueError(f"MISSING_PERSISTED_L3_RECEIPT:{strategy_id}:{track}:{pinned_sha[:12]}")


def _eprocess_verdict_dict_ok(verdict_dict: Mapping[str, Any]) -> bool:
    rt_val = verdict_dict.get("round_trips")
    rt_ok = isinstance(rt_val, int) and not isinstance(rt_val, bool) and rt_val >= 1
    flags_ok = bool(verdict_dict.get("passed", False)) and str(verdict_dict.get("status") or "") == L3_STATUS_PASSED
    return flags_ok and rt_ok and validate_eprocess_evidence(verdict_dict.get("e_process"))


def _assert_binding_evidence_complete(
    verdict_dict: Mapping[str, Any],
    judged_source_code: str,
    *,
    ledger_db: Optional[Path] = None,
    track: str = "A",
    strategy_id: str = "",
) -> None:
    """Fail closed when binding a challenger arm without complete verified persisted L3 evidence."""
    if str(verdict_dict.get("gate_mode") or "") != L3_GATE_MODE_EPROCESS:
        return
    if not str(judged_source_code).strip():
        raise ValueError("MISSING_JUDGED_SOURCE")
    if not _eprocess_verdict_dict_ok(verdict_dict):
        raise ValueError(f"INCOMPLETE_L3_EVIDENCE:status={verdict_dict.get('status')!r}")
    pinned_sha = hashlib.sha256(str(judged_source_code).encode("utf-8")).hexdigest()
    _verify_persisted_eprocess_receipt(ledger_db, track, strategy_id, pinned_sha, verdict_dict)


def _register_challenger_arm(
    shadow_db: Path, track: str, arm_id: str, strategy_id: str, verdict_dict: Mapping[str, Any],
    *, judged_source_code: str = "", ledger_db: Optional[Path] = None,
) -> bool:
    _assert_binding_evidence_complete(
        verdict_dict, judged_source_code, ledger_db=ledger_db, track=track, strategy_id=strategy_id,
    )
    shadow = ShadowLedger(Path(shadow_db))
    tr = str(track or "A").upper()
    # Core benchmark/incumbent arms must exist even when migrated arms already populate the arena.
    shadow.ensure_core_arms()
    arms = shadow.list_arms()
    if not any(a["track"] == tr and a["arm_id"] == arm_id for a in arms):
        cap = str(default_capital_for_track(tr))
        with closing(shadow._connect(immediate=True)) as conn, conn:
            conn.execute(
                """
                INSERT INTO shadow_arms (
                    track, arm_id, arm_role, cash_balance, initial_cash,
                    initial_equity, total_fees, total_dividend_tax, started_date, updated_at
                ) VALUES (?, ?, 'challenger', ?, ?, ?, '0.00', '0.00', NULL, datetime('now'))
                """,
                (tr, arm_id, cap, cap, cap),
            )
    registry = _try_get_registry(shadow_db)
    # Brand the verdict with the sha of the code that was actually judged; only fall back to the
    # registry sha when the caller could not provide the judged source.
    pinned_sha = (
        hashlib.sha256(judged_source_code.encode("utf-8")).hexdigest()
        if str(judged_source_code).strip() else _registry_source_sha(registry, strategy_id)
    )
    _record_registry_verdict(
        shadow_db, strategy_id, {}, "L3_JUDGE", bool(verdict_dict.get("passed", False)),
        {**dict(verdict_dict), "source_sha256": pinned_sha, "track": tr, "arm_id": arm_id},
        # Register the actually-judged source code so a first-time direct run_judge promotion can
        # never bind the placeholder "# external" source into strategy_arm_bindings.
        source_code=str(judged_source_code or ""),
    )
    if registry is not None:
        try:
            registry.set_active_arm_strategy(tr, arm_id, strategy_id)
        except Exception as exc:
            logger.error("StrategyRegistry arm binding failed for (%s, %s, %s): %s", tr, arm_id, strategy_id, exc)
            raise
    return True


def _empty_judge_verdict_dict(
    sid: str, cand_id: str, tr: str, reasons: List[str], cohort_id: Optional[str],
    *, status: str = L3_STATUS_MISSING_EVIDENCE, burned: bool = False,
    gate_mode: str = L3_GATE_MODE_EPROCESS, e_process: Optional[Dict[str, Any]] = None,
    round_trips: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "strategy_id": sid, "candidate_id": cand_id, "track": tr, "passed": False,
        "status": status, "burned": bool(burned), "gate_mode": gate_mode,
        "e_process": e_process, "round_trips": round_trips,
        "j_pi": 0.0, "dsr": 0.0, "sample_sr": 0.0, "pbo": None,
        "pairwise_lcb": {}, "pairwise_mean": {},
        "leakage_violations": reasons, "constraint_violations": [], "reject_reasons": reasons,
        "challenger_registered": False, "arm_id": None, "cohort_id": cohort_id,
    }


def _consume_cohort_verdict(
    ledger_db: Path,
    eff_cohort_id: str,
    cand_id: str,
    sid: str,
    feature_mode: str,
    tr: str,
    trade_dates: Tuple[str, ...],
    embargo_days: int,
    leak_errs: List[str],
    const_violations: List[str],
    eval_fn: Callable[[float, int, Optional[float]], JudgeVerdict],
    *,
    source_sha256: str = "",
) -> JudgeVerdict:
    ledger = TrialLedger(Path(ledger_db))
    policy_hash = cand_id[:16]
    spec = {
        "candidate_id": cand_id, "track": tr, "policy_hash": policy_hash,
        "strategy_family": sid, "source_sha256": str(source_sha256 or "").strip().lower(),
    }
    try:
        ledger.seal_cohort(
            eff_cohort_id, [spec], trade_dates,
            purged_embargo_days=embargo_days, min_lockbox_days=DEFAULT_LOCKBOX_DAYS,
            gate_mode=L3_GATE_MODE_EPROCESS, exact_lockbox_days=DEFAULT_LOCKBOX_DAYS,
        )
        verdict_box: Dict[Tuple[str, str, str], JudgeVerdict] = {}

        def _eval_batch(s_info: Dict[str, Any]) -> Dict[Tuple[str, str, str], JudgeVerdict]:
            verdict_box[(cand_id, tr, policy_hash)] = eval_fn(
                float(s_info["candidate_alpha"]), max(1, ledger.n_trials), ledger.get_trial_sr_variance()
            )
            return verdict_box

        ledger.consume_cohort(eff_cohort_id, _eval_batch)
        return verdict_box[(cand_id, tr, policy_hash)]
    except (LockboxAlreadyBurnedError, CohortAlreadyConsumedError, CohortSealError) as exc:
        return JudgeVerdict(
            candidate_id=cand_id, strategy_family=sid, feature_mode=feature_mode,
            j_pi=0.0, dsr=0.0, sample_sr=0.0, pbo=None, n_trials=1, promoted=False,
            pairwise_lcb={}, pairwise_mean={}, leakage_violations=leak_errs,
            constraint_violations=const_violations, reject_reasons=[f"COHORT_LOCKBOX_ERROR:{exc}"],
            gate_mode=L3_GATE_MODE_EPROCESS, status=L3_STATUS_REJECTED, burnable=False,
            track=tr, source_sha256=source_sha256,
            lockbox_start=trade_dates[0] if trade_dates else "", lockbox_end=trade_dates[-1] if trade_dates else "",
        )


def _passive_null_weights_for_panel(
    eff_daily: pd.DataFrame,
    eff_panel: AnonymizedPanel,
    *,
    financials_pit_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Passive-null weights on the SAME PIT buy-eligibility constraints as the panel."""
    from tapelock.universe import build_passive_null_weight_matrix
    from tapelock.strategies.passive_null import (
        PASSIVE_NULL_MAX_POSITIONS_A,
        PASSIVE_NULL_REBALANCE_INTERVAL_DAYS,
    )

    return build_passive_null_weight_matrix(
        eff_daily, eff_panel.trade_dates, eff_panel.codes,
        top_n=PASSIVE_NULL_MAX_POSITIONS_A,
        rebalance_every=PASSIVE_NULL_REBALANCE_INTERVAL_DAYS,
        financials_pit_df=financials_pit_df,
        buy_eligible=eff_panel.buy_eligible,
        median_amount_20d=eff_panel.median_amount_20d,
    )


def _track_b_row_prices(eff_panel: AnonymizedPanel, t: int, j: int) -> Optional[Tuple[float, float]]:
    if not bool(eff_panel.buy_eligible[t, j]) or bool(eff_panel.is_suspended[t, j]) or bool(eff_panel.is_st[t, j]):
        return None
    close_f = float(eff_panel.close_prices[t, j])
    ex_f, pre_f = float(eff_panel.ex_rights_ref_prices[t, j]), float(eff_panel.preclose_prices[t, j])
    ref_f = ex_f if (math.isfinite(ex_f) and ex_f > 0.0) else pre_f
    ok_close = math.isfinite(close_f) and (0.0 < close_f <= float(TRACK_B_MAX_PRICE_RMB))
    ok_ref = math.isfinite(ref_f) and ref_f > 0.0
    return (close_f, ref_f) if (ok_close and ok_ref) else None


def _track_b_eligible_key(
    eff_panel: AnonymizedPanel, t: int, j: int, dt: str, alloc_b: TrackBAllocator,
) -> Optional[Tuple[float, str]]:
    """Return (-liquidity, code) for one Track B filter-first eligible symbol, else None."""
    prices = _track_b_row_prices(eff_panel, t, j)
    if prices is None:
        return None
    close_f, ref_f = prices
    code = str(eff_panel.codes[j])
    tdi_raw = float(eff_panel.trading_day_index[t, j])
    qb = QuoteBar(
        symbol=code, trade_date=dt, open=q2(close_f), price=q2(close_f),
        prev_close=q2(ref_f), close=q2(close_f), ex_rights_ref_price=q2(ref_f),
        is_st=bool(eff_panel.is_st[t, j]), trading_day_index=(int(tdi_raw) if tdi_raw > 0 else None),
    )
    lim_up = alloc_b.resolve_limit_up(code, dt, qb)
    if lim_up is None or lim_up > TRACK_B_MAX_PRICE_RMB:
        return None
    med, amt = float(eff_panel.median_amount_20d[t, j]), float(eff_panel.amounts[t, j])
    liq = med if (math.isfinite(med) and med > 0.0) else (amt if math.isfinite(amt) else 0.0)
    return (-liq, code)


def _track_b_day_top_candidate(
    eff_panel: AnonymizedPanel, t: int, dt: str, alloc_b: TrackBAllocator,
) -> Optional[int]:
    """Filter-first Track B selection mirroring passive_null._rebalance_track_b."""
    ranked = [
        (key, j) for j in range(len(eff_panel.codes))
        if (key := _track_b_eligible_key(eff_panel, t, j, dt, alloc_b)) is not None
    ]
    return min(ranked, key=lambda item: item[0])[1] if ranked else None


def _build_track_b_l3_benchmark_weights(eff_panel: AnonymizedPanel) -> np.ndarray:
    """Build filter-first one-slot Track B L3 benchmark weights (scoped to L3 comparator only)."""
    from tapelock.strategies.passive_null import PASSIVE_NULL_REBALANCE_INTERVAL_DAYS

    t_len, n_len = len(eff_panel.trade_dates), len(eff_panel.codes)
    mat = np.zeros((t_len, n_len), dtype=np.float64)
    if t_len == 0 or n_len == 0:
        return mat
    alloc_b = TrackBAllocator(max_price_rmb=TRACK_B_MAX_PRICE_RMB)
    interval = max(1, int(PASSIVE_NULL_REBALANCE_INTERVAL_DAYS))
    held_j: Optional[int] = None
    for t, dt in enumerate(eff_panel.trade_dates):
        if held_j is None or (t % interval == 0):
            held_j = _track_b_day_top_candidate(eff_panel, t, dt, alloc_b)
        if held_j is not None:
            mat[t, held_j] = 1.0
    return mat


def _l3_benchmark_weights_for_panel(
    eff_daily: pd.DataFrame,
    eff_panel: AnonymizedPanel,
    track: str,
    *,
    financials_pit_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    if str(track or "A").strip().upper() == "B":
        return _build_track_b_l3_benchmark_weights(eff_panel)
    return _passive_null_weights_for_panel(eff_daily, eff_panel, financials_pit_df=financials_pit_df)


def _count_completed_round_trips(decisions: Sequence[Any]) -> int:
    """Count completed FIFO BUY->SELL round trips from BacktestResult.decisions."""
    open_qty: Dict[str, int] = {}
    round_trips = 0
    for d in decisions:
        if getattr(d, "status", "") != "FILLED":
            continue
        sym = str(getattr(d, "symbol", ""))
        qty = int(getattr(d, "filled_qty", 0) or 0)
        if qty <= 0:
            continue
        side = str(getattr(d, "side", "")).upper()
        if side == "BUY":
            open_qty[sym] = open_qty.get(sym, 0) + qty
        elif side == "SELL":
            avail = open_qty.get(sym, 0)
            if avail > 0:
                matched = min(avail, qty)
                open_qty[sym] = avail - matched
                round_trips += 1
    return round_trips


def _has_filled_buy(decisions: Sequence[Any]) -> bool:
    return any(
        getattr(d, "status", "") == "FILLED" and str(getattr(d, "side", "")).upper() == "BUY"
        for d in decisions
    )


def _extract_track_b_infeasibility(res: BacktestResult, track: str) -> Tuple[bool, List[str]]:
    """Return (True, reasons) ONLY on positive Track B engine affordability/hurdle rejection with 0 buys."""
    if str(track or "A").strip().upper() != "B" or _has_filled_buy(res.decisions):
        return False, []
    reasons = [
        str(r) for r in (res.track_b_reject_reasons or ())
        if any(tok in str(r) for tok in _TRACK_B_INFEAS_PREFIXES)
    ]
    return (True, list(dict.fromkeys(reasons))) if reasons else (False, [])


def _build_judge_eval_closure(
    eff_panel: AnonymizedPanel,
    eff_daily: pd.DataFrame,
    weights: np.ndarray,
    *,
    cand_id: str,
    sid: str,
    feature_mode: str,
    tr: str,
    dsr_threshold: float,
    pbo_threshold: float,
    leak_errs: List[str],
    seed: int,
    source_sha256: str = "",
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]] = None,
    financials_pit_df: Optional[pd.DataFrame] = None,
    exec_scenario: Tuple[str, float, float] = DEFAULT_L3_EXEC_SCENARIO,
) -> Tuple[JudgeVerdict, Callable[[float, int, Optional[float]], JudgeVerdict]]:
    """Run candidate & executable same-track benchmark under cap100_slip15 and score single deterioration e-process."""
    scen_name, cap_rate, slip_rate = exec_scenario
    bt = BacktestHarness(initial_cash=default_capital_for_track(tr))
    strat_res = bt.run(
        eff_panel, weights, participation_cap=cap_rate, slippage_rate=slip_rate,
        scenario_name=scen_name, track_mode=tr, corp_actions_by_date=corp_actions_by_date,
        auto_lcb_gross_h=True,
    )
    bench_weights = _l3_benchmark_weights_for_panel(
        eff_daily, eff_panel, tr, financials_pit_df=financials_pit_df,
    )
    bench_res = bt.run(
        eff_panel, bench_weights, participation_cap=cap_rate, slippage_rate=slip_rate,
        scenario_name=scen_name, track_mode=tr, is_passive_null=True,
        corp_actions_by_date=corp_actions_by_date, auto_lcb_gross_h=True,
    )
    round_trips = _count_completed_round_trips(strat_res.decisions)
    tb_infeas, tb_reasons = _extract_track_b_infeasibility(strat_res, tr)
    lb_start = eff_panel.trade_dates[0] if eff_panel.trade_dates else ""
    lb_end = eff_panel.trade_dates[-1] if eff_panel.trade_dates else ""
    verdict = evaluate_l3_deterioration(
        strat_res.daily_returns, bench_res.daily_returns,
        candidate_id=cand_id, strategy_family=sid, feature_mode=feature_mode,
        track=tr, source_sha256=source_sha256,
        lockbox_start=lb_start, lockbox_end=lb_end,
        alpha=DEFAULT_L3_EPROCESS_ALPHA, d=1,
        round_trips=round_trips,
        track_b_infeasible=tb_infeas, track_b_reject_reasons=tb_reasons,
        leakage_violations=leak_errs, constraint_violations=list(strat_res.constraint_violations),
    )

    def _eval_verdict(_alpha_budget: float = DEFAULT_L3_EPROCESS_ALPHA, _n_trials: int = 1, _sr_var: Optional[float] = None) -> JudgeVerdict:
        return verdict

    return verdict, _eval_verdict


def _run_judge_eval(
    eff_panel: AnonymizedPanel,
    eff_daily: pd.DataFrame,
    weights: np.ndarray,
    *,
    cand_id: str,
    sid: str,
    feature_mode: str,
    tr: str,
    dsr_threshold: float,
    pbo_threshold: float,
    embargo_days: int,
    leak_errs: List[str],
    ledger_db: Optional[Path],
    cohort_id: Optional[str],
    seed: int,
    source_sha256: str = "",
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]] = None,
    financials_pit_df: Optional[pd.DataFrame] = None,
    exec_scenario: Tuple[str, float, float] = DEFAULT_L3_EXEC_SCENARIO,
) -> Tuple[JudgeVerdict, Optional[str], bool]:
    # Replay guard BEFORE evaluating if the window or (family, track) is already consumed.
    if ledger_db is not None and len(eff_panel.trade_dates) >= DEFAULT_LOCKBOX_DAYS:
        ledger = TrialLedger(Path(ledger_db))
        if ledger.is_family_track_burned(sid, tr) or ledger.find_overlapping_cohort(eff_panel.trade_dates[0], eff_panel.trade_dates[-1]) is not None:
            return JudgeVerdict(
                candidate_id=cand_id, strategy_family=sid, feature_mode=feature_mode,
                j_pi=0.0, dsr=0.0, sample_sr=0.0, pbo=None, n_trials=1, promoted=False,
                pairwise_lcb={}, pairwise_mean={}, leakage_violations=leak_errs,
                constraint_violations=[],
                reject_reasons=[f"COHORT_LOCKBOX_ERROR:already burned or overlapping window for ({sid!r}, {tr!r})"],
                gate_mode=L3_GATE_MODE_EPROCESS, status=L3_STATUS_REJECTED, burnable=False,
                track=tr, source_sha256=source_sha256,
                lockbox_start=eff_panel.trade_dates[0], lockbox_end=eff_panel.trade_dates[-1],
            ), cohort_id, False

    pre_verdict, _eval_verdict = _build_judge_eval_closure(
        eff_panel, eff_daily, weights, cand_id=cand_id, sid=sid, feature_mode=feature_mode, tr=tr,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, leak_errs=leak_errs, seed=seed,
        source_sha256=source_sha256, corp_actions_by_date=corp_actions_by_date,
        financials_pit_df=financials_pit_df, exec_scenario=exec_scenario,
    )
    # NO_TRADES, INFEASIBLE_AT_TRACK_B, and MISSING_EVIDENCE MUST NOT burn the lockbox or cohort.
    if not pre_verdict.burnable:
        return pre_verdict, None, False
    const_violations = list(pre_verdict.constraint_violations)
    eff_cohort_id = cohort_id
    if ledger_db is not None and len(eff_panel.trade_dates) == DEFAULT_LOCKBOX_DAYS:
        eff_cohort_id = eff_cohort_id or f"cohort_{sid}_{tr}_{eff_panel.trade_dates[0]}_{eff_panel.trade_dates[-1]}"
        verdict = _consume_cohort_verdict(
            ledger_db, eff_cohort_id, cand_id, sid, feature_mode, tr,
            eff_panel.trade_dates, embargo_days, leak_errs, const_violations, _eval_verdict,
            source_sha256=source_sha256,
        )
        burned = not any("COHORT_LOCKBOX_ERROR" in r for r in verdict.reject_reasons)
        return verdict, eff_cohort_id, burned
    return pre_verdict, eff_cohort_id, False


def _record_judge_in_trial_ledger(
    ledger_db: Optional[Path],
    *,
    sid: str,
    feature_mode: str,
    source_code: str,
    params: Mapping[str, Any],
    cand_id: str,
    trade_dates: Sequence[str],
    verdict: JudgeVerdict,
) -> None:
    if (
        ledger_db is None
        or not verdict.burnable
        or any("COHORT_LOCKBOX_ERROR" in r for r in verdict.reject_reasons)
    ):
        return
    try:
        from tapelock.judge import DuplicateTrialError
        ledger = TrialLedger(Path(ledger_db))
        try:
            ledger.register_trial(
                strategy_family=sid,
                feature_mode=feature_mode,
                source_code=source_code,
                verdict=verdict,
                params=params,
            )
        except DuplicateTrialError:
            pass
        if len(trade_dates) >= DEFAULT_LOCKBOX_DAYS and not ledger.is_lockbox_burned(sid):
            try:
                ledger._record_lockbox_verdict(sid, cand_id, trade_dates, verdict)
            except Exception as exc:
                logger.debug("TrialLedger lockbox burn record skipped: %s", exc)
    except Exception as exc:
        logger.debug("TrialLedger judge record skipped: %s", exc)


def _can_bind_l3_challenger(
    verdict: JudgeVerdict, ledger_db: Optional[Path], register_challenger: bool, burned: bool,
) -> bool:
    ep_ok = verdict.gate_mode != L3_GATE_MODE_EPROCESS or validate_eprocess_evidence(verdict.e_process)
    return bool(
        verdict.promoted and verdict.burnable and verdict.status in ("", L3_STATUS_PASSED)
        and ep_ok and register_challenger and burned and (ledger_db is not None)
    )


def _finalize_judge_verdict(
    shadow_db: Path,
    ledger_db: Optional[Path],
    fields: Mapping[str, Any],
    cand_id: str,
    tr: str,
    trade_dates: Sequence[str],
    verdict: JudgeVerdict,
    eff_cohort_id: Optional[str],
    register_challenger: bool,
    *,
    burned: bool = False,
) -> Dict[str, Any]:
    sid = fields["strategy_id"]
    _record_judge_in_trial_ledger(
        ledger_db, sid=sid, feature_mode=fields["feature_mode"], source_code=fields["source_code"],
        params=fields["params"], cand_id=cand_id, trade_dates=trade_dates, verdict=verdict,
    )
    arm_id = f"challenger_{sid}" if _can_bind_l3_challenger(verdict, ledger_db, register_challenger, burned) else None
    challenger_registered = (
        _register_challenger_arm(shadow_db, tr, arm_id, sid, {
            "passed": verdict.promoted, "status": verdict.status or L3_STATUS_PASSED,
            "gate_mode": verdict.gate_mode, "e_process": verdict.e_process,
            "candidate_id": cand_id, "cohort_id": eff_cohort_id,
            "j_pi": verdict.j_pi, "dsr": verdict.dsr, "pbo": verdict.pbo,
            "round_trips": verdict.round_trips,
            "lockbox_start": verdict.lockbox_start, "lockbox_end": verdict.lockbox_end,
            "exec_scenario": DEFAULT_L3_EXEC_SCENARIO[0],
        }, judged_source_code=str(fields["source_code"]), ledger_db=ledger_db)
        if arm_id else False
    )
    return {
        "strategy_id": sid, "candidate_id": cand_id, "track": tr, "passed": bool(verdict.promoted),
        "status": verdict.status or (L3_STATUS_PASSED if verdict.promoted else L3_STATUS_REJECTED),
        "burned": bool(burned), "gate_mode": verdict.gate_mode, "e_process": verdict.e_process,
        "round_trips": verdict.round_trips,
        "j_pi": float(verdict.j_pi), "dsr": float(verdict.dsr), "sample_sr": float(verdict.sample_sr),
        "pbo": float(verdict.pbo) if verdict.pbo is not None else None,
        "pairwise_lcb": dict(verdict.pairwise_lcb), "pairwise_mean": dict(verdict.pairwise_mean),
        "leakage_violations": list(verdict.leakage_violations),
        "constraint_violations": list(verdict.constraint_violations),
        "reject_reasons": list(verdict.reject_reasons),
        "challenger_registered": challenger_registered, "arm_id": arm_id, "cohort_id": eff_cohort_id,
    }


def run_judge(
    strategy_id: Union[str, Any],
    lake_dir: Path,
    shadow_db: Path,
    lockbox_start: str,
    lockbox_end: str,
    *,
    track: str = "A",
    register_challenger: bool = True,
    max_symbols: int = 120,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    ledger_db: Optional[Path] = None,
    cohort_id: Optional[str] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    seed: int = 42,
    panel: Optional[AnonymizedPanel] = None,
    daily_df: Optional[pd.DataFrame] = None,
    exec_scenario: Tuple[str, float, float] = DEFAULT_L3_EXEC_SCENARIO,
) -> Dict[str, Any]:
    """Run L3 One-Shot 60-day Blind Lockbox with single-benchmark deterioration e-process (alpha=0.01)."""
    fields = _extract_strategy_fields(_resolve_strategy(strategy_id, strategy_loader))
    sid, source_code, feature_mode = fields["strategy_id"], fields["source_code"], fields["feature_mode"]
    tr = str(track or "A").upper()
    ledger_db = Path(ledger_db) if ledger_db is not None else Path(DEFAULT_LEDGER_DB)
    cand_id = compute_candidate_id(sid, feature_mode, source_code, fields["params"])
    src_sha = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
    eff_panel, eff_daily = _resolve_panel_and_daily(lake_dir, lockbox_start, lockbox_end, max_symbols, panel, daily_df)
    if len(eff_panel.trade_dates) == 0 or len(eff_panel.codes) == 0:
        return _empty_judge_verdict_dict(sid, cand_id, tr, ["EMPTY_LOCKBOX_PANEL"], cohort_id)
    if len(eff_panel.trade_dates) < DEFAULT_LOCKBOX_DAYS:
        return _empty_judge_verdict_dict(sid, cand_id, tr, ["INSUFFICIENT_LOCKBOX_HISTORY"], cohort_id)
    if len(eff_panel.trade_dates) != DEFAULT_LOCKBOX_DAYS:
        reason = f"INVALID_LOCKBOX_LENGTH:{len(eff_panel.trade_dates)}!={DEFAULT_LOCKBOX_DAYS}"
        return _empty_judge_verdict_dict(sid, cand_id, tr, [reason], cohort_id)
    ast_ok, _, _, leak_errs, weights = _run_sandbox_checks(source_code, eff_panel, feature_mode=feature_mode, seed=seed)
    if not ast_ok or weights is None:
        return _empty_judge_verdict_dict(sid, cand_id, tr, leak_errs, cohort_id)
    verdict, eff_cohort_id, burned = _run_judge_eval(
        eff_panel, eff_daily, weights, cand_id=cand_id, sid=sid, feature_mode=feature_mode, tr=tr,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, embargo_days=embargo_days,
        leak_errs=leak_errs, ledger_db=ledger_db, cohort_id=cohort_id, seed=seed,
        source_sha256=src_sha, corp_actions_by_date=load_panel_corp_actions(lake_dir, eff_panel),
        exec_scenario=exec_scenario,
    )
    return _finalize_judge_verdict(
        shadow_db, ledger_db, fields, cand_id, tr, eff_panel.trade_dates, verdict, eff_cohort_id, register_challenger,
        burned=burned,
    )


def _load_evolve_specs(
    strategy_ids: Optional[Sequence[str]],
    strategy_loader: Optional[Callable[[str], Any]],
    strategies_loader: Optional[Callable[[], Sequence[Any]]],
) -> List[Any]:
    if strategy_ids is not None:
        return [_resolve_strategy(sid, strategy_loader) for sid in strategy_ids]
    if strategies_loader is not None:
        return list(strategies_loader())
    from tapelock.strategies.seeds import list_seed_strategies
    return list(list_seed_strategies())


def _judge_top_evolve_candidates(
    passing: Sequence[Mapping[str, Any]],
    specs: Sequence[Any],
    lake_dir: Path,
    shadow_db: Path,
    *,
    judge_top_k: int,
    lockbox_start: Optional[str],
    lockbox_end: Optional[str],
    track: str,
    register_challenger: bool,
    max_symbols: int,
    strategy_loader: Optional[Callable[[str], Any]],
    dsr_threshold: float,
    pbo_threshold: float,
    ledger_db: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    if judge_top_k <= 0 or not passing or not lockbox_start or not lockbox_end:
        return []
    spec_by_id = {_extract_strategy_fields(s)["strategy_id"]: s for s in specs}
    return [
        run_judge(
            spec_by_id.get(cand["strategy_id"], cand["strategy_id"]),
            lake_dir, shadow_db, lockbox_start, lockbox_end,
            track=track, register_challenger=register_challenger, max_symbols=max_symbols,
            strategy_loader=strategy_loader, dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
            ledger_db=ledger_db,
        )
        for cand in passing[: int(judge_top_k)]
    ]


def run_evolve(
    lake_dir: Path,
    shadow_db: Path,
    start_date: str,
    end_date: str,
    *,
    strategy_ids: Optional[Sequence[str]] = None,
    track: str = "A",
    max_symbols: int = 120,
    output_dir: Optional[Path] = None,
    judge_top_k: int = 1,
    lockbox_start: Optional[str] = None,
    lockbox_end: Optional[str] = None,
    register_challenger: bool = True,
    promote: Optional[bool] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    strategies_loader: Optional[Callable[[], Sequence[Any]]] = None,
    panel: Optional[AnonymizedPanel] = None,
    daily_df: Optional[pd.DataFrame] = None,
    ledger_db: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate candidate strategies, rank passing ones, and optionally judge top-K on lockbox."""
    if promote is not None:
        register_challenger = bool(promote)
    eff_ledger_db = Path(ledger_db) if ledger_db is not None else Path(DEFAULT_LEDGER_DB)
    specs = _load_evolve_specs(strategy_ids, strategy_loader, strategies_loader)
    eff_panel, eff_daily = _resolve_panel_and_daily(lake_dir, start_date, end_date, max_symbols, panel, daily_df)
    results = [
        run_backtest(
            spec, lake_dir, shadow_db, start_date, end_date,
            max_symbols=max_symbols, output_dir=output_dir, strategy_loader=strategy_loader,
            track=track, dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
            panel=eff_panel, daily_df=eff_daily, ledger_db=eff_ledger_db,
        )
        for spec in specs
    ]
    results.sort(
        key=lambda r: (
            1 if r["passed"] else 0, float(r.get("dsr", 0.0)),
            float(r.get("cv_metrics", {}).get("mean_sharpe", 0.0)),
            float(r.get("cv_metrics", {}).get("cum_return", 0.0)),
        ),
        reverse=True,
    )
    passing = [r for r in results if r["passed"]]
    judge_results = _judge_top_evolve_candidates(
        passing, specs, lake_dir, shadow_db, judge_top_k=judge_top_k,
        lockbox_start=lockbox_start, lockbox_end=lockbox_end, track=track,
        register_challenger=register_challenger, max_symbols=max_symbols,
        strategy_loader=strategy_loader, dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
        ledger_db=eff_ledger_db,
    )
    return {
        "total_count": len(results), "passed_count": len(passing),
        "ranked_ids": [r["strategy_id"] for r in results], "candidates": results,
        "judge_results": judge_results, "promoted_challengers": [j for j in judge_results if j["passed"]],
    }


def _to_strategy_spec(spec: Any) -> Any:
    from tapelock.strategies.protocol import StrategySpec
    if isinstance(spec, StrategySpec):
        return spec
    fields = _extract_strategy_fields(spec)
    sid = fields["strategy_id"]
    getter = spec.get if isinstance(spec, Mapping) else (lambda k, d=None: getattr(spec, k, d))
    return StrategySpec(
        strategy_id=sid,
        name=str(getter("name", None) or sid),
        description=str(getter("description", None) or sid),
        source_code=fields["source_code"],
        signal_fn=fields["signal_fn"] or (lambda _p: np.zeros((1, 1))),
        params=fields["params"],
        tracks=fields["tracks"],
    )


def _resolve_funnel_windows(lake_dir: Path, trade_date: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    dt = normalize_date_str(trade_date)
    con, has_duck = _open_lake_connection(Path(lake_dir))
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()} if has_duck else set()
        all_dates = [d for d in _lake_trading_dates(con, Path(lake_dir), tables, has_duck) if d <= dt]
    finally:
        con.close()
    if len(all_dates) < 2:
        return None, None, None, None
    if len(all_dates) > DEFAULT_LOCKBOX_DAYS:
        lockbox_dates = all_dates[-DEFAULT_LOCKBOX_DAYS:]
        lb_start, lb_end = lockbox_dates[0], lockbox_dates[-1]
        cutoff = (datetime.strptime(lb_start, "%Y-%m-%d").date() - timedelta(days=730)).isoformat()
        pre_dates = [d for d in all_dates[:-DEFAULT_LOCKBOX_DAYS] if d >= cutoff] or all_dates[:-DEFAULT_LOCKBOX_DAYS]
        return pre_dates[0], pre_dates[-1], lb_start, lb_end
    return all_dates[0], all_dates[-1], None, None


EvalCacheKey = Tuple[str, str, str, str, str, str, str]


def _eval_cache_key(
    sid: str, sha: str, start_date: Optional[str], end_date: Optional[str],
    track: Optional[str], max_symbols: Optional[int], epoch: Optional[str] = None,
) -> EvalCacheKey:
    """Evaluation identity: source SHA + window + track + symbol budget + evaluator epoch (A-P1-7)."""
    return (
        str(sid),
        str(sha or ""),
        str(start_date or "")[:10],
        str(end_date or "")[:10],
        str(track or "").strip().upper(),
        "" if max_symbols is None else str(int(max_symbols)),
        str(epoch if epoch is not None else EVALUATOR_EPOCH),
    )


def _latest_stage_evals(registry: Any, stages: Sequence[str]) -> Dict[EvalCacheKey, Dict[str, Any]]:
    placeholders = ",".join("?" for _ in stages)
    out: Dict[EvalCacheKey, Dict[str, Any]] = {}
    with closing(registry._connect()) as conn:
        rows = conn.execute(
            f"SELECT strategy_id, stage, passed, metrics_json, evaluated_at "
            f"FROM strategy_evaluations WHERE stage IN ({placeholders}) ORDER BY eval_id ASC",
            tuple(stages),
        ).fetchall()
    for r in rows:
        key, entry = _eval_row_entry(r)
        out[key] = entry
    return out


def _eval_row_entry(row: Any) -> Tuple[EvalCacheKey, Dict[str, Any]]:
    """Map one strategy_evaluations row to its epoch-scoped cache key + payload."""
    try:
        metrics = json.loads(str(row["metrics_json"] or "{}"))
    except Exception:
        metrics = {}
    m_dict = metrics if isinstance(metrics, dict) else {}
    key = _eval_cache_key(
        str(row["strategy_id"]),
        str(m_dict.get("source_sha256") or ""),
        m_dict.get("start_date") or m_dict.get("lockbox_start"),
        m_dict.get("end_date") or m_dict.get("lockbox_end"),
        m_dict.get("track"),
        m_dict.get("max_symbols"),
        epoch=str(m_dict.get("evaluator_epoch") or ""),
    )
    return key, {
        "stage": str(row["stage"]),
        "passed": bool(int(row["passed"])),
        "metrics": m_dict,
        "evaluated_at": str(row["evaluated_at"]),
    }


def _lookup_eval(
    evals: Mapping[EvalCacheKey, Dict[str, Any]], sid: str, sha: str,
    start_date: Optional[str], end_date: Optional[str], track: Optional[str], max_symbols: Optional[int],
) -> Optional[Dict[str, Any]]:
    return evals.get(_eval_cache_key(sid, sha, start_date, end_date, track, max_symbols))


def _funnel_register_candidates(
    registry: Any, strategy_loader: Optional[Callable[[str], Any]], strategies_loader: Optional[Callable[[], Sequence[Any]]],
) -> Dict[str, Any]:
    specs_raw = _load_evolve_specs(None, strategy_loader, strategies_loader)
    source_tag = "custom" if strategies_loader is not None else "seed"
    spec_map: Dict[str, Any] = {}
    for raw in specs_raw:
        spec_obj = _to_strategy_spec(raw)
        registry.register_candidate(spec_obj, source=source_tag)
        spec_map[spec_obj.strategy_id] = raw
    if strategies_loader is None:
        for row in registry.list_strategies():
            spec_map.setdefault(row["strategy_id"], {
                "strategy_id": row["strategy_id"], "name": row["name"], "description": row["description"],
                "source_code": row["source_code"], "params": row["params"], "tracks": row["tracks"],
            })
    return spec_map


def _funnel_run_l2_stage(
    spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]], registry: Any,
    lake_path: Path, shadow_path: Path, l2_start: str, l2_end: str,
    *, max_symbols: int, track: str, strategy_loader: Optional[Callable[[str], Any]],
    dsr_threshold: float, pbo_threshold: float, errors: List[str],
    ledger_db: Optional[Path] = None,
) -> List[str]:
    import hashlib
    l2_evals = _latest_stage_evals(registry, ("sandbox_l2", "L2_BACKTEST"))
    evaluated_l2: List[str] = []
    panel_cache: Optional[Tuple[AnonymizedPanel, pd.DataFrame]] = None
    peer_returns: List[np.ndarray] = []
    recorded: List[Tuple[str, Dict[str, Any], np.ndarray]] = []
    for sid, raw_spec in spec_map.items():
        fields = _extract_strategy_fields(raw_spec)
        sha = reg_by_id.get(sid, {}).get("source_sha256") or hashlib.sha256(fields["source_code"].encode("utf-8")).hexdigest()
        if _lookup_eval(l2_evals, sid, sha, l2_start, l2_end, track, max_symbols) is not None:
            continue
        try:
            if panel_cache is None:
                panel_cache = _resolve_panel_and_daily(lake_path, l2_start, l2_end, max_symbols, None, None)
            bt = run_backtest(
                raw_spec, lake_path, shadow_path, l2_start, l2_end, max_symbols=max_symbols,
                strategy_loader=strategy_loader, track=track, dsr_threshold=dsr_threshold,
                pbo_threshold=pbo_threshold, panel=panel_cache[0], daily_df=panel_cache[1],
                ledger_db=ledger_db, peer_returns=list(peer_returns),
            )
            payload = _l2_verdict_payload(bt, sha, l2_start, l2_end, track, max_symbols)
            registry.record_verdict(sid, "sandbox_l2", bool(payload["passed"]), payload)
            evaluated_l2.append(sid)
            if not payload["passed"]:
                _record_l2_rejection(registry, sid, payload, l2_end, track)
            rets = np.asarray(bt.get("daily_returns_oos") or [], dtype=np.float64)
            if rets.size:
                recorded.append((sid, payload, rets))
                peer_returns.append(rets)
        except Exception as exc:
            errors.append(f"L2_ERROR:{sid}:{exc}")
    _rerun_l2_peer_pbo(registry, recorded, pbo_threshold=pbo_threshold)
    return evaluated_l2


def _l2_verdict_payload(
    bt: Mapping[str, Any], sha: str, l2_start: str, l2_end: str, track: str, max_symbols: int,
) -> Dict[str, Any]:
    cv = bt.get("cv_metrics") or {}
    return {
        "passed": bool(bt.get("passed", False)), "ast_ok": bool(bt.get("ast_ok", False)),
        "causality_ok": bool(bt.get("causality_ok", False)), "permutation_ok": bool(bt.get("permutation_ok", False)),
        "oos_cum_return": float(cv.get("cum_return", 0.0)),
        "mean_sharpe": float(cv.get("mean_sharpe", 0.0)), "oos_days": int(cv.get("oos_days", 0) or 0),
        "oos_dates": list(bt.get("oos_dates") or cv.get("oos_dates") or []),
        "dsr": float(bt.get("dsr", 0.0)), "pbo": bt.get("pbo"),
        "start_date": bt.get("start_date", l2_start), "end_date": bt.get("end_date", l2_end),
        "track": str(track).upper(), "max_symbols": int(max_symbols), "source_sha256": sha,
        "candidate_id": bt.get("candidate_id"), "errors": list(bt.get("errors", [])),
        "evaluator_epoch": EVALUATOR_EPOCH, "pbo_peer_count": int(bt.get("pbo_peer_count") or 0),
        "diagnostics": dict(bt.get("diagnostics") or {"evaluator_epoch": EVALUATOR_EPOCH}),
    }


def _record_l2_rejection(
    registry: Any, sid: str, payload: Mapping[str, Any], l2_end: str, track: str,
) -> None:
    _record_anti_playbook(
        getattr(registry, "db_path", ""), l2_end, track=track,
        candidate_id=str(payload.get("candidate_id") or sid), stage="sandbox_l2",
        reason=";".join(str(e) for e in payload.get("errors") or []) or "L2_GATE_FAILED",
        lesson=f"L2 rejected {sid}: DSR={payload['dsr']:.4f} PBO={payload['pbo']} "
               f"oos_cum={payload['oos_cum_return']:.4f}; do not re-submit unchanged.",
        details={"dsr": payload["dsr"], "pbo": payload["pbo"], "errors": payload["errors"]},
    )


def _peer_pbo_passed(prev_passed: bool, pbo_val: Optional[float], pbo_threshold: float) -> bool:
    """Re-apply the PBO gate after the multi-candidate peer recomputation."""
    pbo_ok = pbo_val is None or float(pbo_val) <= float(pbo_threshold)
    return bool(prev_passed and pbo_ok)


def _peer_pbo_verdict(
    payload: Mapping[str, Any], pbo_val: float, peer_count: int, pbo_threshold: float,
) -> Tuple[bool, Dict[str, Any]]:
    """Re-gate one L2 verdict on its recomputed multi-candidate peer PBO."""
    prev_passed = bool(payload.get("passed", False))
    passed = _peer_pbo_passed(prev_passed, pbo_val, pbo_threshold)
    updated = {
        **payload, "pbo": pbo_val, "pbo_peer_count": int(peer_count), "pbo_peer_matrix": True,
        "pbo_threshold": float(pbo_threshold), "passed": passed,
    }
    if prev_passed and not passed:
        updated["errors"] = list(dict.fromkeys([
            *(payload.get("errors") or []),
            f"PEER_PBO_ABOVE_THRESHOLD:{pbo_val:.4f}>{float(pbo_threshold):.4f}",
        ]))
    return passed, updated


def _peer_alignment_key(payload: Mapping[str, Any]) -> Tuple[Any, ...]:
    oos_dates = tuple(str(d) for d in (payload.get("oos_dates") or ()))
    return (
        str(payload.get("track") or "").upper(),
        payload.get("max_symbols"),
        str(payload.get("evaluator_epoch") or ""),
        oos_dates,
    )


def _aligned_peer_columns(
    sid: str, payload: Mapping[str, Any], own: np.ndarray,
    recorded: Sequence[Tuple[str, Dict[str, Any], np.ndarray]],
) -> List[np.ndarray]:
    if own.ndim != 1 or own.size < 8 or not _is_valid_peer_series(own, own.shape):
        return []
    own_key = _peer_alignment_key(payload)
    cols: List[np.ndarray] = [own]
    for other, peer_payload, r in recorded:
        aligned = other != sid and _peer_alignment_key(peer_payload) == own_key
        if aligned and _is_valid_peer_series(r, own.shape) and not any(np.allclose(r, c) for c in cols):
            cols.append(r)
    return cols


def _rerun_l2_peer_pbo(
    registry: Any, recorded: Sequence[Tuple[str, Dict[str, Any], np.ndarray]],
    *, pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> None:
    """Recompute PBO ONLY on aligned eligible matrices with >=4 distinct real strategies and >=8 valid blocks."""
    if len(recorded) < MIN_PBO_STRATEGIES:
        return
    for sid, payload, own in recorded:
        cols = _aligned_peer_columns(sid, payload, own, recorded)
        if len(cols) < MIN_PBO_STRATEGIES:
            continue
        cscv = compute_eligible_pbo(np.column_stack(cols), n_blocks=8, min_strategies=MIN_PBO_STRATEGIES)
        if cscv is None:
            continue
        passed, updated = _peer_pbo_verdict(payload, float(cscv.pbo), int(cscv.n_strategies), pbo_threshold)
        registry.record_verdict(sid, "sandbox_l2", passed, updated)


_NON_VERDICT_L3_PREFIXES = ("COHORT_LOCKBOX_ERROR", "INSUFFICIENT_LOCKBOX_HISTORY", "EMPTY_LOCKBOX_PANEL")


def _is_non_verdict_l3_result(reject_reasons: Sequence[str]) -> bool:
    return any(r.startswith(_NON_VERDICT_L3_PREFIXES) or "COHORT_LOCKBOX_ERROR" in r for r in reject_reasons)


def _record_anti_playbook(
    shadow_db_path: Any, trade_date: str, *, track: str, candidate_id: str = "", stage: str,
    reason: str = "", lesson: str = "", details: Optional[Mapping[str, Any]] = None,
) -> None:
    """Append a negative lesson for a failing L2/L3 candidate (best-effort, never raising)."""
    try:
        path = Path(str(shadow_db_path))
        if not str(path.parent):
            return
        ShadowLedger(path).record_anti_playbook_entry(
            str(trade_date)[:10], track=track, candidate_id=candidate_id, source="auto_funnel",
            stage=stage, reason=reason, lesson=lesson, details=details,
        )
    except Exception as exc:  # pragma: no cover - lesson logging must never break the funnel
        logger.debug("anti-playbook record skipped: %s", exc)


def _record_l3_outcome(
    registry: Any, sid: str, sha: str, lb_start: str, lb_end: str, j_res: Mapping[str, Any],
    judged: List[str], promoted: List[str], errors: List[str],
    *, track: str = "", max_symbols: Optional[int] = None,
) -> None:
    reject_reasons = [str(r) for r in (j_res.get("reject_reasons") or [])]
    if _is_non_verdict_l3_result(reject_reasons):
        errors.append(f"L3_ERROR:{sid}:{';'.join(reject_reasons)}")
        return
    passed = bool(j_res.get("passed", False))
    l3_payload = _l3_verdict_payload(
        j_res, sha, lb_start, lb_end, reject_reasons, passed,
        track=track, max_symbols=max_symbols,
    )
    registry.record_verdict(sid, "judge_l3", passed, l3_payload)
    judged.append(sid)
    if passed:
        promoted.append(sid)
    else:
        _record_l3_rejection(registry, sid, l3_payload, lb_end, track or j_res.get("track") or "A", reject_reasons)


def _l3_verdict_payload(
    j_res: Mapping[str, Any], sha: str, lb_start: str, lb_end: str, reject_reasons: Sequence[str],
    passed: bool, *, track: str = "", max_symbols: Optional[int] = None,
) -> Dict[str, Any]:
    """Judge verdict -> registry payload (carries the evaluator epoch + diagnostics)."""
    return {
        "passed": passed, "promoted": passed,
        "status": j_res.get("status") or (L3_STATUS_PASSED if passed else L3_STATUS_REJECTED),
        "burned": bool(j_res.get("burned", True)),
        "gate_mode": j_res.get("gate_mode") or L3_GATE_MODE_EPROCESS,
        "e_process": j_res.get("e_process"),
        "round_trips": j_res.get("round_trips"),
        "j_pi": float(j_res.get("j_pi", 0.0)), "dsr": float(j_res.get("dsr", 0.0)),
        "sample_sr": float(j_res.get("sample_sr", 0.0)), "pbo": j_res.get("pbo"),
        "lockbox_start": lb_start, "lockbox_end": lb_end, "lockbox_window": f"{lb_start} ~ {lb_end}",
        "track": str(track or j_res.get("track") or "").upper(),
        "max_symbols": int(max_symbols) if max_symbols is not None else None,
        "cohort_id": j_res.get("cohort_id"), "arm_id": j_res.get("arm_id"),
        "reject_reasons": list(reject_reasons), "source_sha256": sha, "candidate_id": j_res.get("candidate_id"),
        "evaluator_epoch": EVALUATOR_EPOCH,
        "diagnostics": dict(j_res.get("diagnostics") or {"evaluator_epoch": EVALUATOR_EPOCH}),
    }


def _record_l3_rejection(
    registry: Any, sid: str, l3_payload: Mapping[str, Any], lb_end: str, track: str,
    reject_reasons: Sequence[str],
) -> None:
    _record_anti_playbook(
        getattr(registry, "db_path", ""), lb_end, track=str(track),
        candidate_id=str(l3_payload.get("candidate_id") or sid), stage="judge_l3",
        reason=";".join(reject_reasons) or "L3_LOCKBOX_FAILED",
        lesson=f"L3 lockbox rejected {sid}: j_pi={l3_payload['j_pi']:.5f} dsr={l3_payload['dsr']:.4f} "
               f"pbo={l3_payload['pbo']}; the lockbox is burned, rotate the family hypothesis.",
        details={"j_pi": l3_payload["j_pi"], "dsr": l3_payload["dsr"], "reject_reasons": list(reject_reasons)},
    )


def _prepare_l3_candidate(
    sid: str,
    raw_spec: Any,
    l3_panel: AnonymizedPanel,
    l3_daily: pd.DataFrame,
    *,
    track: str,
    dsr_threshold: float,
    pbo_threshold: float,
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]],
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Score one L3 candidate up to (but not including) the cohort consumption step."""
    fields = _extract_strategy_fields(raw_spec)
    feature_mode = fields["feature_mode"]
    src_sha = hashlib.sha256(fields["source_code"].encode("utf-8")).hexdigest()
    cand_id = compute_candidate_id(sid, feature_mode, fields["source_code"], fields["params"])
    ast_ok, _, _, leak_errs, weights = _run_sandbox_checks(
        fields["source_code"], l3_panel, feature_mode=feature_mode, seed=seed
    )
    if not ast_ok or weights is None:
        return None
    verdict, eval_fn = _build_judge_eval_closure(
        l3_panel, l3_daily, weights, cand_id=cand_id, sid=sid, feature_mode=feature_mode, tr=track,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, leak_errs=leak_errs, seed=seed,
        source_sha256=src_sha, corp_actions_by_date=corp_actions_by_date,
    )
    return {
        "sid": sid, "fields": fields, "cand_id": cand_id, "policy_hash": cand_id[:16],
        "source_sha256": src_sha, "verdict": verdict, "eval": eval_fn,
    }


def _collect_l3_candidates(
    eligible_l3: Sequence[str], spec_map: Mapping[str, Any], ledger: TrialLedger,
    l3_panel: AnonymizedPanel, l3_daily: pd.DataFrame, *,
    track: str, dt: str, dsr_threshold: float, pbo_threshold: float,
    corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, Any]]]],
    errors: List[str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Reserve weekly slots and pre-score at most MAX_COHORT_CANDIDATES candidates."""
    from tapelock.judge import MAX_COHORT_CANDIDATES

    selected: List[Dict[str, Any]] = []
    queued: List[str] = []
    for sid in eligible_l3:
        if len(selected) >= MAX_COHORT_CANDIDATES:
            queued.append(sid)
            continue
        raw_spec = spec_map[sid]
        fields = _extract_strategy_fields(raw_spec)
        cand_id = compute_candidate_id(sid, fields["feature_mode"], fields["source_code"], fields["params"])
        if not ledger.reserve_weekly_trial(sid, track, cand_id[:16], trade_date=dt).get("reserved"):
            queued.append(sid)
            continue
        try:
            prepared = _prepare_l3_candidate(
                sid, raw_spec, l3_panel, l3_daily, track=track, dsr_threshold=dsr_threshold,
                pbo_threshold=pbo_threshold, corp_actions_by_date=corp_actions_by_date,
            )
        except Exception as exc:
            errors.append(f"L3_ERROR:{sid}:{exc}")
            continue
        if prepared is None:
            errors.append(f"L3_ERROR:{sid}:SANDBOX_CHECKS_FAILED")
            continue
        if not prepared["verdict"].burnable:
            # Non-burnable outcomes (NO_TRADES, INFEASIBLE_AT_TRACK_B, MISSING_EVIDENCE) do not consume
            # the cohort and must not pollute `errors` (scheduler treats non-empty errors as tick failure).
            logger.info("L3 non-burn outcome for %s (%s): %s", sid, track, prepared["verdict"].status)
            continue
        selected.append(prepared)
    return selected, queued


def _consume_l3_cohort(
    selected: Sequence[Mapping[str, Any]], ledger: TrialLedger, l3_panel: AnonymizedPanel,
    *, cohort_id: str, track: str, errors: List[str],
) -> Tuple[Dict[Tuple[str, str, str], JudgeVerdict], bool]:
    """Seal ONE multi-candidate cohort and consume it; failures leave zero receipts."""
    specs = [
        {
            "candidate_id": c["cand_id"], "track": track, "policy_hash": c["policy_hash"],
            "strategy_family": c["sid"], "source_sha256": c["source_sha256"],
        }
        for c in selected
    ]
    verdicts: Dict[Tuple[str, str, str], JudgeVerdict] = {}

    def _eval_batch(seal_info: Mapping[str, Any]) -> Dict[Tuple[str, str, str], JudgeVerdict]:
        alpha = float(seal_info["candidate_alpha"])
        n_trials, sr_var = max(1, ledger.n_trials), ledger.get_trial_sr_variance()
        for cand in selected:
            verdicts[(cand["cand_id"], track, cand["policy_hash"])] = cand["eval"](alpha, n_trials, sr_var)
        return verdicts

    try:
        ledger.seal_cohort(
            cohort_id, specs, l3_panel.trade_dates,
            track=track, purged_embargo_days=DEFAULT_EMBARGO_DAYS, min_lockbox_days=DEFAULT_LOCKBOX_DAYS,
            gate_mode=L3_GATE_MODE_EPROCESS, exact_lockbox_days=DEFAULT_LOCKBOX_DAYS,
        )
        ledger.consume_cohort(cohort_id, _eval_batch)
    except Exception as exc:
        for cand in selected:
            errors.append(f"L3_ERROR:{cand['sid']}:{exc}")
        return {}, False
    return verdicts, True


def _record_consumed_l3_candidate(
    cand: Mapping[str, Any], verdict: JudgeVerdict, *, cohort_id: str, track: str,
    spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]], registry: Any,
    shadow_path: Path, eff_ledger_db: Path, l3_panel: AnonymizedPanel,
    lb_start: str, lb_end: str, max_symbols: int,
    judged: List[str], promoted: List[str], errors: List[str],
) -> None:
    sid = str(cand["sid"])
    j_res = _finalize_judge_verdict(
        shadow_path, eff_ledger_db, cand["fields"], cand["cand_id"], track,
        l3_panel.trade_dates, verdict, cohort_id, False, burned=True,
    )
    sha = _candidate_sha(spec_map[sid], reg_by_id, sid)
    _record_l3_outcome(
        registry, sid, sha, lb_start, lb_end, j_res, judged, promoted, errors,
        track=track, max_symbols=max_symbols,
    )
    if verdict.promoted and verdict.status == L3_STATUS_PASSED and verdict.burnable:
        arm_id = f"challenger_{sid}"
        j_res["arm_id"] = arm_id
        j_res["challenger_registered"] = _register_challenger_arm(
            shadow_path, track, arm_id, sid,
            {
                "passed": verdict.promoted, "status": verdict.status,
                "gate_mode": verdict.gate_mode, "e_process": verdict.e_process,
                "candidate_id": cand["cand_id"], "cohort_id": cohort_id,
                "j_pi": verdict.j_pi, "dsr": verdict.dsr, "pbo": verdict.pbo,
                "round_trips": verdict.round_trips, "lockbox_start": lb_start, "lockbox_end": lb_end,
            },
            judged_source_code=str(cand["fields"]["source_code"]), ledger_db=eff_ledger_db,
        )


def _funnel_run_l3_stage(
    eligible_l3: Sequence[str], spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]],
    registry: Any, ledger: TrialLedger, lake_path: Path, shadow_path: Path, eff_ledger_db: Path,
    lb_start: str, lb_end: str, dt: str, *, track: str, max_symbols: int,
    strategy_loader: Optional[Callable[[str], Any]], dsr_threshold: float, pbo_threshold: float,
    errors: List[str],
) -> Tuple[List[str], List[str], List[str], str]:
    """Seal ONE multi-candidate cohort per lockbox window (<= MAX_COHORT_CANDIDATES)."""
    if ledger.find_overlapping_cohort(lb_start, lb_end) is not None:
        return [], [], list(eligible_l3), "LOCKBOX_WINDOW_OVERLAP"
    try:
        l3_panel, l3_daily = _resolve_panel_and_daily(lake_path, lb_start, lb_end, max_symbols, None, None)
    except Exception as exc:
        errors.append(f"L3_PANEL_ERROR:{exc}")
        return [], [], [], "L3_PANEL_ERROR"
    if len(l3_panel.trade_dates) != DEFAULT_LOCKBOX_DAYS or len(l3_panel.codes) == 0:
        return [], [], [], "INSUFFICIENT_LOCKBOX_HISTORY"

    selected, queued = _collect_l3_candidates(
        eligible_l3, spec_map, ledger, l3_panel, l3_daily, track=track, dt=dt,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
        corp_actions_by_date=load_panel_corp_actions(lake_path, l3_panel), errors=errors,
    )
    judged, promoted = [], []
    if not selected:
        return judged, promoted, queued, "OK"
    cohort_id = f"cohort_{lb_start}_{lb_end}"
    verdicts, consumed = _consume_l3_cohort(
        selected, ledger, l3_panel, cohort_id=cohort_id, track=track, errors=errors
    )
    if not consumed:
        return judged, promoted, queued, "OK"
    for cand in selected:
        verdict = verdicts.get((cand["cand_id"], track, cand["policy_hash"]))
        if verdict is None:
            errors.append(f"L3_ERROR:{cand['sid']}:MISSING_COHORT_VERDICT")
            continue
        _record_consumed_l3_candidate(
            cand, verdict, cohort_id=cohort_id, track=track, spec_map=spec_map, reg_by_id=reg_by_id,
            registry=registry, shadow_path=shadow_path, eff_ledger_db=eff_ledger_db, l3_panel=l3_panel,
            lb_start=lb_start, lb_end=lb_end, max_symbols=max_symbols,
            judged=judged, promoted=promoted, errors=errors,
        )
    return judged, promoted, queued, "OK"


def _candidate_sha(raw_spec: Any, reg_by_id: Mapping[str, Mapping[str, Any]], sid: str) -> str:
    import hashlib
    fields = _extract_strategy_fields(raw_spec)
    return str(reg_by_id.get(sid, {}).get("source_sha256") or hashlib.sha256(fields["source_code"].encode("utf-8")).hexdigest())


def _select_l3_eligible(
    spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]], registry: Any, ledger: TrialLedger,
    *, l2_window: Tuple[str, str], lockbox_window: Tuple[Optional[str], Optional[str]],
    track: str, max_symbols: int,
) -> Tuple[List[str], List[str]]:
    l2_evals = _latest_stage_evals(registry, ("sandbox_l2", "L2_BACKTEST"))
    l3_evals = _latest_stage_evals(registry, ("judge_l3", "L3_JUDGE"))

    def _l2(sid: str, sha: str) -> Optional[Dict[str, Any]]:
        return _lookup_eval(l2_evals, sid, sha, l2_window[0], l2_window[1], track, max_symbols)

    passed_l2: List[str] = []
    eligible: List[str] = []
    for sid, raw_spec in spec_map.items():
        sha = _candidate_sha(raw_spec, reg_by_id, sid)
        l2_e = _l2(sid, sha)
        if not (l2_e and l2_e.get("passed")):
            continue
        passed_l2.append(sid)
        fields = _extract_strategy_fields(raw_spec)
        cand_id = compute_candidate_id(sid, fields["feature_mode"], fields["source_code"], fields["params"])
        judged = _lookup_eval(l3_evals, sid, sha, lockbox_window[0], lockbox_window[1], track, max_symbols)
        if judged is None and not ledger.is_candidate_burned(cand_id) and not ledger.is_family_track_burned(sid, track):
            eligible.append(sid)
    eligible.sort(
        key=lambda sid: (
            float((_l2(sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("dsr", 0.0)),
            float((_l2(sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("mean_sharpe", 0.0)),
            float((_l2(sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("oos_cum_return", 0.0)),
        ),
        reverse=True,
    )
    return passed_l2, eligible


def _run_l3_step(
    lb_start: Optional[str], lb_end: Optional[str], auto_judge: bool, eligible_l3: Sequence[str],
    spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]], registry: Any, ledger: TrialLedger,
    lake_path: Path, shadow_path: Path, eff_ledger_db: Path, dt: str, *, track: str, max_symbols: int,
    strategy_loader: Optional[Callable[[str], Any]], dsr_threshold: float, pbo_threshold: float, errors: List[str],
) -> Tuple[List[str], List[str], List[str], str]:
    if not (lb_start and lb_end):
        return [], [], [], "INSUFFICIENT_LOCKBOX_HISTORY"
    if not (auto_judge and eligible_l3):
        return [], [], [], "SKIPPED"
    return _funnel_run_l3_stage(
        eligible_l3, spec_map, reg_by_id, registry, ledger, lake_path, shadow_path, eff_ledger_db,
        lb_start, lb_end, dt, track=track, max_symbols=max_symbols, strategy_loader=strategy_loader,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, errors=errors,
    )


def run_auto_funnel(
    lake_dir: Path,
    shadow_db: Path,
    trade_date: str,
    *,
    track: str = "A",
    tracks: Optional[Sequence[str]] = None,
    max_symbols: int = 120,
    trial_ledger_db: Optional[Path] = None,
    auto_judge: bool = True,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    strategies_loader: Optional[Callable[[], Sequence[Any]]] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> Dict[str, Any]:
    """Run automated L1/L2 sandbox evaluation -> L3 blind lockbox judge -> challenger binding.

    Pass ``tracks=("A", "B")`` to evaluate both tracks in one funnel call; the aggregate
    result exposes per-track payloads under ``by_track`` plus summed funnel lists.
    """
    track_list = [str(t).strip().upper() for t in (tracks if tracks else (track,)) if str(t).strip()]
    if len(track_list) <= 1:
        return _run_auto_funnel_single(
            lake_dir, shadow_db, trade_date, track=(track_list[0] if track_list else str(track or "A").strip().upper()),
            max_symbols=max_symbols, trial_ledger_db=trial_ledger_db, auto_judge=auto_judge,
            strategy_loader=strategy_loader, strategies_loader=strategies_loader,
            dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
        )
    by_track = {
        tr: _run_auto_funnel_single(
            lake_dir, shadow_db, trade_date, track=tr,
            max_symbols=max_symbols, trial_ledger_db=trial_ledger_db, auto_judge=auto_judge,
            strategy_loader=strategy_loader, strategies_loader=strategies_loader,
            dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
        )
        for tr in track_list
    }
    first = next(iter(by_track.values()))
    agg: Dict[str, Any] = {
        "trade_date": first.get("trade_date"),
        "track": "+".join(track_list),
        "tracks": track_list,
        "by_track": by_track,
        "errors": [err for res in by_track.values() for err in (res.get("errors") or [])],
        "l3_status": ",".join(sorted({str(res.get("l3_status")) for res in by_track.values()})),
    }
    for key in ("evaluated_l2", "passed_l2", "judged_l3", "promoted", "queued_weekly_cap"):
        agg[key] = [item for res in by_track.values() for item in (res.get(key) or [])]
    return agg


def _run_auto_funnel_single(
    lake_dir: Path,
    shadow_db: Path,
    trade_date: str,
    *,
    track: str = "A",
    max_symbols: int = 120,
    trial_ledger_db: Optional[Path] = None,
    auto_judge: bool = True,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    strategies_loader: Optional[Callable[[], Sequence[Any]]] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> Dict[str, Any]:
    """Single-track automated L1/L2 sandbox evaluation -> L3 blind lockbox judge."""
    from tapelock.strategies.registry import StrategyRegistry
    dt, tr = normalize_date_str(trade_date), str(track or "A").strip().upper()
    lake_path, shadow_path = Path(lake_dir), Path(shadow_db)
    eff_ledger_db = Path(trial_ledger_db) if trial_ledger_db is not None else Path(DEFAULT_LEDGER_DB)
    registry, ledger = StrategyRegistry(shadow_path), TrialLedger(eff_ledger_db)
    spec_map = _funnel_register_candidates(registry, strategy_loader, strategies_loader)
    l2_start, l2_end, lb_start, lb_end = _resolve_funnel_windows(lake_path, dt)
    if not (l2_start and l2_end):
        return {
            "trade_date": dt, "track": tr, "evaluated_l2": [], "passed_l2": [],
            "judged_l3": [], "promoted": [], "queued_weekly_cap": [], "l3_status": "NO_LAKE_TRADING_DATES",
            "weekly_quota": ledger.get_weekly_budget_status(trade_date=dt), "errors": ["NO_LAKE_TRADING_DATES"],
        }
    errors: List[str] = []
    reg_by_id = {r["strategy_id"]: r for r in registry.list_strategies()}
    evaluated_l2 = _funnel_run_l2_stage(
        spec_map, reg_by_id, registry, lake_path, shadow_path, l2_start, l2_end,
        max_symbols=max_symbols, track=tr, strategy_loader=strategy_loader,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, errors=errors,
        ledger_db=eff_ledger_db,
    )
    passed_l2, eligible_l3 = _select_l3_eligible(
        spec_map, reg_by_id, registry, ledger,
        l2_window=(l2_start, l2_end), lockbox_window=(lb_start, lb_end),
        track=tr, max_symbols=max_symbols,
    )
    judged_l3, promoted, queued_weekly_cap, l3_status = _run_l3_step(
        lb_start, lb_end, auto_judge, eligible_l3, spec_map, reg_by_id, registry, ledger,
        lake_path, shadow_path, eff_ledger_db, dt, track=tr, max_symbols=max_symbols,
        strategy_loader=strategy_loader, dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, errors=errors,
    )
    return {
        "trade_date": dt, "track": tr, "l3_status": l3_status,
        "l2_window": {"start_date": l2_start, "end_date": l2_end},
        "lockbox_window": {"start_date": lb_start, "end_date": lb_end} if (lb_start and lb_end) else None,
        "evaluated_l2": evaluated_l2, "passed_l2": passed_l2, "judged_l3": judged_l3,
        "promoted": promoted, "queued_weekly_cap": queued_weekly_cap,
        "weekly_quota": ledger.get_weekly_budget_status(trade_date=dt), "errors": errors,
    }


def _fallback_challenger_arm(registry: Any, tr: str) -> Optional[str]:
    if registry is None or not hasattr(registry, "_connect"):
        return None
    try:
        with closing(registry._connect()) as conn:
            row = conn.execute(
                "SELECT arm_id FROM strategy_arm_bindings WHERE track = ? ORDER BY bound_at DESC, arm_id ASC LIMIT 1",
                (tr,),
            ).fetchone()
        return str(row["arm_id"]) if row is not None else None
    except Exception:
        return None


def _resolve_plan_binding(registry: Any, tr: str, arm_id: str) -> Tuple[Optional[str], str, Optional[Any]]:
    binding = registry.get_active_arm_strategy(tr, arm_id) if registry is not None else None
    if binding is None and arm_id == "incumbent":
        fb_arm = _fallback_challenger_arm(registry, tr)
        if fb_arm:
            arm_id = fb_arm
            binding = registry.get_active_arm_strategy(tr, arm_id)
    if isinstance(binding, Mapping):
        return str(binding.get("strategy_id") or "").strip() or None, arm_id, binding
    return str(binding or "").strip() or None, arm_id, None


def _pinned_binding_sha(pinned_binding: Mapping[str, Any], pinned_src: str) -> str:
    """Pinned SHA-256 of a binding: explicit hash when present, else hash the frozen source."""
    pinned_sha = str(
        pinned_binding.get("source_sha256") or pinned_binding.get("pinned_source_sha256") or ""
    )
    return pinned_sha or hashlib.sha256(pinned_src.encode("utf-8")).hexdigest()


def _assert_loader_matches_pinned_binding(
    spec: Any, pinned_binding: Mapping[str, Any], strategy_id: str, pinned_sha: str,
) -> Mapping[str, Any]:
    """Refuse loader-supplied code whose SHA-256 differs from the frozen binding (Bug #13)."""
    loader_src = str(_extract_strategy_fields(spec).get("source_code") or "")
    loader_sha = hashlib.sha256(loader_src.encode("utf-8")).hexdigest()
    if loader_sha != pinned_sha:
        raise ValueError(
            f"STRATEGY_SOURCE_SHA_MISMATCH: loader source {loader_sha[:12]} != pinned binding "
            f"{pinned_sha[:12]} for {strategy_id!r}"
        )
    return pinned_binding


def _pick_plan_spec(strategy_id: str, strategy_loader: Optional[Callable[[str], Any]], pinned_binding: Optional[Mapping[str, Any]]) -> Any:
    """Resolve the live plan spec, always honouring the pinned binding's SHA-256 contract.

    A custom `strategy_loader` may only *confirm* the pinned source: when it hands back code
    whose SHA-256 differs from the frozen binding the plan is refused, and when it matches we
    still run the pinned (frozen) source. Without a pinned binding the loader result is used.
    """
    if not isinstance(pinned_binding, Mapping):
        return _resolve_strategy(strategy_id, strategy_loader)
    pinned_src = str(pinned_binding.get("source_code") or "")
    if not pinned_src.strip():
        return _resolve_strategy(strategy_id, strategy_loader)
    if strategy_loader is None:
        return pinned_binding
    spec = _resolve_strategy(strategy_id, strategy_loader)
    pinned_sha = _pinned_binding_sha(pinned_binding, pinned_src)
    return _assert_loader_matches_pinned_binding(spec, pinned_binding, strategy_id, pinned_sha)


def _plan_signal_row(weights: np.ndarray, trade_dates: Sequence[str], dt: str) -> Optional[np.ndarray]:
    """Pick the weight row whose signal is PIT for the dt execution session.

    AnonymizedPanelRunner shifts rows so `weights[i]` holds the signal computed from row i+1.
    The latest session at or before dt is the anchor: with the plan panel padded to `dt` (see
    _append_placeholder_session) this is row dt, whose features come from dt-1 bars and whose
    eligibility comes from dt-1 -- never the stale dt-2 signal.
    """
    session_idx = None
    for idx, day in enumerate(trade_dates):
        if str(day) <= dt:
            session_idx = idx
    if session_idx is None:
        return None
    row_idx = session_idx - 1
    if row_idx < 0 or row_idx >= weights.shape[0]:
        return None
    return weights[row_idx]


def _track_b_plan_lcb_gross_h(
    panel: AnonymizedPanel, signal_weights: np.ndarray, dt: str,
) -> float:
    """Causal Track B LCB(gross_H) from the strategy's ACTUAL historical weights.

    Tiling today's target weights backwards would be hindsight selection bias; the series must
    come from the weights the policy really held on each past session.
    """
    if signal_weights is None or signal_weights.size == 0:
        return 0.0
    series = BacktestHarness.lcb_gross_h_from_signal_weights(panel, signal_weights)
    for idx in range(len(panel.trade_dates) - 1, -1, -1):
        if str(panel.trade_dates[idx]) <= dt:
            return float(series[idx])
    return 0.0


def _build_plan_for_strategy(
    dt: str,
    lake_path: Path,
    strategy_id: str,
    tr: str,
    arm_id: str,
    lookback_days: int,
    max_symbols: int,
    strategy_loader: Optional[Callable[[str], Any]],
    pinned_binding: Optional[Mapping[str, Any]] = None,
) -> Optional[Mapping[str, Any]]:
    try:
        fields = _extract_strategy_fields(_pick_plan_spec(strategy_id, strategy_loader, pinned_binding))
        source_code = fields["source_code"]
        if not source_code.strip():
            return None
        eff_lookback = max(int(lookback_days), PLAN_MIN_LOOKBACK_DAYS)
        start_dt = (datetime.strptime(dt, "%Y-%m-%d").date() - timedelta(days=eff_lookback)).isoformat()
        # Same PIT universe constraints as L2/L3 so live weights match the judged policy.
        panel = load_pit_panel(
            lake_path, start_date=start_dt, end_date=dt,
            max_symbols=min(int(max_symbols), PLAN_MAX_SYMBOLS),
            free_float_band=DEFAULT_FREE_FLOAT_BAND,
            # Pad a placeholder `dt` row so ts_delay(1) exposes dt-1 bars on the signal row.
            pad_session_date=dt,
        )
        if len(panel.trade_dates) < 2 or len(panel.codes) == 0:
            return None
        weights, audit = AnonymizedPanelRunner().run_policy(source_code, panel, feature_mode=fields["feature_mode"])
    except Exception as exc:
        logger.warning("Plan generation failed for %r on %s: %s", strategy_id, dt, exc)
        return None
    row = _plan_signal_row(weights, panel.trade_dates, dt)
    if row is None:
        return None
    target_weights = {normalize_main_board_symbol(panel.codes[j]): float(row[j]) for j in range(len(panel.codes)) if row[j] > 0.0}
    cand_id = compute_candidate_id(strategy_id, fields["feature_mode"], source_code, fields["params"])
    plan: Dict[str, Any] = {
        "trade_date": dt, "strategy_id": strategy_id, "track": tr, "arm_id": arm_id,
        "candidate_id": cand_id,
        "policy_hash": cand_id[:16], "target_weights": target_weights,
    }
    if str(tr or "A").upper() == "B":
        plan["lcb_gross_h"] = _track_b_plan_lcb_gross_h(panel, weights, dt)
    return plan


def make_default_plan_provider(
    lake_dir: Path,
    shadow_db: Path,
    *,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    lookback_days: int = 250,
    max_symbols: int = 120,
    track: str = "A",
    arm_id: str = "incumbent",
) -> Callable[[str], Optional[Mapping[str, Any]]]:
    """Build a DailyScheduler plan_provider using the active strategy in StrategyRegistry."""
    lake_path, shadow_path = Path(lake_dir), Path(shadow_db)
    tr = str(track or "A").upper()

    def _plan_provider(trade_date: str) -> Optional[Mapping[str, Any]]:
        dt = normalize_date_str(trade_date)
        registry = _try_get_registry(shadow_path)
        strategy_id, eff_arm_id, pinned_binding = _resolve_plan_binding(registry, tr, arm_id)
        if not strategy_id:
            return None
        return _build_plan_for_strategy(
            dt, lake_path, strategy_id, tr, eff_arm_id, lookback_days, max_symbols, strategy_loader,
            pinned_binding=pinned_binding,
        )

    return _plan_provider


def _num(val: Any, default: float = 0.0) -> float:
    return float(default if val is None else val)


def _row_to_market_bar(row: Mapping[str, Any], dt: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    sym = normalize_main_board_symbol(str(row.get("code") or ""))
    if not sym:
        return None
    prev_close = _num(row.get("preclose", row.get("pre_close")))
    return sym, {
        "symbol": sym, "trade_date": dt,
        "open": _num(row.get("open")), "high": _num(row.get("high")),
        "low": _num(row.get("low")), "close": _num(row.get("close")),
        # passive_null reads `preclose`; keep the legacy `pre_close` alias for older callers.
        "preclose": prev_close, "pre_close": prev_close,
        "ex_rights_ref_price": _num(row.get("ex_rights_ref_price", row.get("preclose", row.get("pre_close")))),
        "median_amount_20d": _num(row.get("median_amount_20d", row.get("amount"))),
        "volume": _num(row.get("volume")), "amount": _num(row.get("amount")),
        "tradestatus": int(_num(row.get("tradestatus"), 1.0)),
        "is_st": int(_num(row.get("is_st_clean"))) == 1,
        "is_suspended": int(_num(row.get("tradestatus"), 1.0)) != 1,
    }


def _daily_df_to_market_bars(daily_df: pd.DataFrame, dt: str) -> Dict[str, Dict[str, Any]]:
    if daily_df.empty:
        return {}
    df_dt = daily_df[daily_df["trade_date"].astype(str).str.slice(0, 10) == dt]
    if df_dt.empty:
        latest_dt = str(daily_df["trade_date"].astype(str).str.slice(0, 10).max())
        df_dt = daily_df[daily_df["trade_date"].astype(str).str.slice(0, 10) == latest_dt]
    bars: Dict[str, Dict[str, Any]] = {}
    for row in df_dt.to_dict("records"):
        item = _row_to_market_bar(row, dt)
        if item is not None:
            bars[item[0]] = item[1]
    return bars


def _position_total_qty(pos: Any) -> int:
    """PositionState exposes total_qty; tolerate legacy mapping/qty payloads."""
    getter = pos.get if isinstance(pos, Mapping) else (lambda k, d=None: getattr(pos, k, d))
    return int(getter("total_qty", None) or getter("qty", 0) or 0)


def _position_sellable_qty(pos: Any) -> int:
    total = _position_total_qty(pos)
    getter = pos.get if isinstance(pos, Mapping) else (lambda k, d=None: getattr(pos, k, d))
    raw = getter("sellable_qty", None)
    sellable = total if raw is None else int(raw or 0)
    return max(0, min(total, sellable))


def _position_mark_price(pos: Any, bar: Mapping[str, Any]) -> float:
    px = float(bar.get("close") or bar.get("price") or 0.0)
    if px > 0.0:
        return px
    getter = pos.get if isinstance(pos, Mapping) else (lambda k, d=None: getattr(pos, k, d))
    return float(getter("avg_cost", None) or getter("last_price", 0.0) or 0.0)


def _fit_buy_qty_with_fees(px: float, want_qty: int, cash: float) -> int:
    """Largest 100-share lot count <= want_qty whose notional plus buy fees fits in cash."""
    qty = (int(want_qty) // 100) * 100
    while qty >= 100:
        amount = q2(Decimal(str(px)) * Decimal(qty))
        fee = calc_fee(amount, "BUY")
        if float(amount) + float(fee) <= cash + 1e-9:
            return qty
        qty -= 100
    return 0


def _rebalance_sell_qty(
    sym: str, pos: Any, target_weights: Mapping[str, float],
    market_bars: Mapping[str, Mapping[str, Any]], equity: float,
) -> Tuple[int, float]:
    """Return (qty to sell, reference price) for one holding; qty respects T+1 sellable_qty."""
    total_qty, sellable_qty = _position_total_qty(pos), _position_sellable_qty(pos)
    px = float(market_bars.get(sym, {}).get("close") or 0.0)
    if total_qty <= 0 or sellable_qty <= 0 or px <= 0.0 or equity <= 0.0:
        return 0, px
    cur_w, tgt_w = (total_qty * px) / equity, float(target_weights.get(sym, 0.0))
    if cur_w <= tgt_w + 0.02:
        return 0, px
    if tgt_w <= 0:
        return sellable_qty, px  # full exit of unlocked shares (odd lots included)
    return min(sellable_qty, (int((cur_w - tgt_w) * equity / px) // 100) * 100), px


def _build_rebalance_sells(
    positions: Mapping[str, Any], target_weights: Mapping[str, float],
    market_bars: Mapping[str, Mapping[str, Any]], equity: float, strategy_id: str,
) -> List[ShadowOrderSpec]:
    sells: List[ShadowOrderSpec] = []
    for sym, pos in positions.items():
        sell_qty, px = _rebalance_sell_qty(sym, pos, target_weights, market_bars, equity)
        if sell_qty >= 100 or (sell_qty > 0 and float(target_weights.get(sym, 0.0)) <= 0.0):
            sells.append(
                ShadowOrderSpec(
                    symbol=sym, side="SELL", qty=sell_qty, order_type="CLOSING_AUCTION",
                    expected_price=q2(px), reason=f"strategy:{strategy_id}",
                )
            )
    return sells


def _buy_candidate_qty(
    sym: str, pos: Any, tgt_w: float, bar: Mapping[str, Any], equity: float, cash: float, track: str,
) -> int:
    """Return the fee-inclusive affordable 100-lot buy quantity for one target weight."""
    px = float(bar.get("close") or 0.0)
    if px <= 0.0 or bar.get("is_suspended") or float(tgt_w) <= 0.0:
        return 0
    if track == "B" and px > float(TRACK_B_MAX_PRICE_RMB):
        return 0
    cur_qty = _position_total_qty(pos) if pos is not None else 0
    want_qty = (int((float(tgt_w) * equity - cur_qty * px) / px) // 100) * 100
    return _fit_buy_qty_with_fees(px, want_qty, cash)


def _rebalance_buy_order(
    sym: str, tgt_w: float, positions: Mapping[str, Any], market_bars: Mapping[str, Mapping[str, Any]],
    equity: float, cash: float, strategy_id: str, track: str,
) -> Tuple[Optional[ShadowOrderSpec], float]:
    """Return (buy order, cash spent including fees) for one target weight."""
    bar = market_bars.get(sym, {})
    buy_qty = _buy_candidate_qty(sym, positions.get(sym), tgt_w, bar, equity, cash, track)
    if buy_qty < 100:
        return None, 0.0
    px = float(bar.get("close") or 0.0)
    order = ShadowOrderSpec(
        symbol=sym, side="BUY", qty=buy_qty, order_type="CLOSING_AUCTION",
        expected_price=q2(px), reason=f"strategy:{strategy_id}",
    )
    return order, buy_qty * px + float(calc_fee(q2(Decimal(str(px)) * Decimal(buy_qty)), "BUY"))


def _rebalance_buy_limit(track: str, positions: Mapping[str, Any]) -> Optional[int]:
    """Max buys allowed this session (Track B: one slot, and only from a flat book)."""
    if track != "B":
        return None
    return 0 if any(_position_total_qty(p) > 0 for p in positions.values()) else 1


def _build_rebalance_buys(
    positions: Mapping[str, Any], target_weights: Mapping[str, float],
    market_bars: Mapping[str, Mapping[str, Any]], equity: float, cash: float, strategy_id: str,
    *, track: str = "A",
) -> List[ShadowOrderSpec]:
    buys: List[ShadowOrderSpec] = []
    tr = str(track or "A").strip().upper()
    limit = _rebalance_buy_limit(tr, positions)
    ranked = sorted(target_weights.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    for sym, tgt_w in ranked:
        if limit is not None and len(buys) >= limit:
            break
        order, spent = _rebalance_buy_order(sym, tgt_w, positions, market_bars, equity, cash, strategy_id, tr)
        if order is None:
            continue
        buys.append(order)
        cash -= spent
    return buys


def _current_weight_map(positions: Mapping[str, Any], market_bars: Mapping[str, Mapping[str, Any]], equity: float) -> Dict[str, float]:
    if equity <= 0.0:
        return {}
    return {
        sym: (_position_total_qty(pos) * _position_mark_price(pos, market_bars.get(sym, {}))) / equity
        for sym, pos in positions.items()
    }


def _apply_no_trade_buffer(
    sells: Sequence[ShadowOrderSpec], buys: Sequence[ShadowOrderSpec],
    cur_weights: Mapping[str, float], target_weights: Mapping[str, float], buffer: float,
) -> Tuple[List[ShadowOrderSpec], List[ShadowOrderSpec]]:
    """Drop churn below the symmetric no-trade band; a full exit (target 0) is never dropped."""
    if float(buffer) <= 0.0:
        return list(sells), list(buys)

    def _is_drift(sym: str) -> bool:
        tgt_w = float(target_weights.get(sym, 0.0))
        return tgt_w > 0.0 and abs(float(cur_weights.get(sym, 0.0)) - tgt_w) <= float(buffer)

    keep_sells = [o for o in sells if float(target_weights.get(o.symbol, 0.0)) <= 0.0 or not _is_drift(o.symbol)]
    keep_buys = [o for o in buys if not _is_drift(o.symbol)]
    return keep_sells, keep_buys


def _target_weights_to_orders(
    portfolio: Any, target_weights: Mapping[str, float], market_bars: Mapping[str, Mapping[str, Any]],
    strategy_id: str, *, track: str = "A", no_trade_buffer: float = TRACK_A_NO_TRADE_BUFFER,
) -> List[ShadowOrderSpec]:
    cash = float(getattr(portfolio, "cash_balance", 0.0) or 0.0)
    positions = getattr(portfolio, "positions", {}) or {}
    equity = cash + sum(
        _position_total_qty(pos) * _position_mark_price(pos, market_bars.get(sym, {}))
        for sym, pos in positions.items()
    )
    if equity <= 0.0:
        return []
    cur_weights = _current_weight_map(positions, market_bars, equity)
    sells = _apply_no_trade_buffer(
        _build_rebalance_sells(positions, target_weights, market_bars, equity, strategy_id),
        [], cur_weights, target_weights, no_trade_buffer,
    )[0]
    cash_after_sells = cash + sum(
        _estimated_sell_proceeds(s, positions.get(s.symbol), market_bars) for s in sells
    )
    buys = _apply_no_trade_buffer(
        [], _build_rebalance_buys(
            positions, target_weights, market_bars, equity, cash_after_sells, strategy_id, track=track,
        ),
        cur_weights, target_weights, no_trade_buffer,
    )[1]
    return sells + buys


def _estimated_sell_proceeds(
    order: ShadowOrderSpec, pos: Any, market_bars: Mapping[str, Mapping[str, Any]],
) -> float:
    """Net cash a projected SELL should contribute: notional less fee, dividend tax, drift reserve."""
    bar = market_bars.get(order.symbol, {})
    px = float(bar.get("close") or 0.0)
    if px <= 0.0 or order.qty <= 0:
        return 0.0
    notional = q2(Decimal(str(px)) * Decimal(int(order.qty)))
    fee = calc_fee(notional, "SELL")
    drift_reserve = q2(notional * to_decimal(SELL_PROCEEDS_DRIFT_RESERVE_RATE))
    trade_date = str(bar.get("trade_date") or "")
    div_tax = (
        _estimate_sell_dividend_tax(pos, int(order.qty), trade_date)
        if pos is not None and trade_date else Decimal("0.00")
    )
    return float(q2(notional - fee - drift_reserve - div_tax))


def _infer_bar_expected_price(sym: str, market_bars: Mapping[str, Mapping[str, Any]]) -> Optional[Any]:
    bar = market_bars.get(sym) or {}
    raw_px = bar.get("close", bar.get("price", bar.get("open")))
    if raw_px is not None and float(raw_px) > 0.0:
        return q2(raw_px)
    return None


def _resolve_order_expected_price(
    raw_exp: Any, canon: str, market_bars: Mapping[str, Mapping[str, Any]]
) -> Optional[Any]:
    if raw_exp is not None and float(raw_exp) > 0.0:
        return q2(raw_exp)
    return _infer_bar_expected_price(canon, market_bars)


def _order_field_getter(item: Any) -> Any:
    if isinstance(item, Mapping):
        return lambda key, default=None: item.get(key, default)
    return lambda key, default=None: getattr(item, key, default)


def _normalize_dataclass_order_spec(
    item: ShadowOrderSpec, market_bars: Mapping[str, Mapping[str, Any]]
) -> ShadowOrderSpec:
    if item.expected_price is not None and item.expected_price > 0:
        return item
    canon = normalize_main_board_symbol(item.symbol)
    return ShadowOrderSpec(
        symbol=canon, side=item.side, qty=item.qty, order_type=item.order_type,
        cond_low=item.cond_low, cond_high=item.cond_high,
        expected_price=_infer_bar_expected_price(canon, market_bars),
        reason=item.reason, invalidation_rule=item.invalidation_rule,
        rule_id=str(getattr(item, "rule_id", "") or ""),
        logic_type=str(getattr(item, "logic_type", "") or ""),
    )


def _to_shadow_order_spec(item: Any, market_bars: Mapping[str, Mapping[str, Any]]) -> ShadowOrderSpec:
    if isinstance(item, ShadowOrderSpec):
        return _normalize_dataclass_order_spec(item, market_bars)
    getter = _order_field_getter(item)
    canon = normalize_main_board_symbol(str(getter("symbol")))
    return ShadowOrderSpec(
        symbol=canon,
        side=str(getter("side")).upper(),
        qty=int(getter("qty")),
        order_type=str(getter("order_type", "CLOSING_AUCTION") or "CLOSING_AUCTION").upper(),
        cond_low=getter("cond_low", None),
        cond_high=getter("cond_high", None),
        expected_price=_resolve_order_expected_price(getter("expected_price", None), canon, market_bars),
        reason=str(getter("reason", "") or ""),
        invalidation_rule=str(getter("invalidation_rule", "") or ""),
        rule_id=str(getter("rule_id", "") or ""),
        logic_type=str(getter("logic_type", "") or ""),
    )


def _last_passive_null_rebalance_date(ledger: ShadowLedger, tr: str, aid: str, dt: str) -> Optional[str]:
    """Most recent settled session where this arm actually submitted orders (its last rebalance).

    passive_null emits final orders only on rebalance sessions, so the latest `shadow_orders`
    row before `dt` is the true last-rebalance anchor; without it every live session would look
    like a first run and the 20-trading-day cadence would degenerate to daily churn.
    """
    try:
        with closing(ledger._connect()) as conn:
            row = conn.execute(
                "SELECT MAX(trade_date) AS last_dt FROM shadow_orders "
                "WHERE track = ? AND arm_id = ? AND trade_date < ?",
                (str(tr or "A").upper(), str(aid), normalize_date_str(dt)),
            ).fetchone()
    except Exception as exc:  # pragma: no cover - defensive on legacy/empty DBs
        logger.debug("passive_null last_rebalance lookup failed: %s", exc)
        return None
    if row is None:
        return None
    last_dt = row[0] if not isinstance(row, Mapping) else row.get("last_dt")
    return str(last_dt) if last_dt else None


def _orders_for_arm(
    tr: str, aid: str, dt: str, lake_path: Path, ledger: ShadowLedger, registry: Any,
    market_bars: Mapping[str, Mapping[str, Any]], lookback_days: int, max_symbols: int,
) -> Optional[Sequence[ShadowOrderSpec]]:
    from tapelock.strategies.passive_null import generate_passive_null_orders
    pf = ledger.get_portfolio(tr, aid)
    if aid == "passive_null":
        last_rebalance_date = _last_passive_null_rebalance_date(ledger, tr, aid, dt)
        raw_orders = generate_passive_null_orders(
            trade_date=dt, track=tr, portfolio=pf, market_bars=dict(market_bars),
            last_rebalance_date=last_rebalance_date,
        ) or []
        return [_to_shadow_order_spec(item, market_bars) for item in raw_orders]
    binding = registry.get_active_arm_strategy(tr, aid) if registry is not None else None
    if not (isinstance(binding, Mapping) and binding.get("strategy_id")):
        return None
    plan = _build_plan_for_strategy(dt, lake_path, str(binding["strategy_id"]), tr, aid, lookback_days, max_symbols, None, pinned_binding=binding)
    if not (plan and plan.get("target_weights")):
        return None
    return _target_weights_to_orders(pf, plan["target_weights"], market_bars, str(binding["strategy_id"]), track=tr)


def make_default_orders_provider(
    lake_dir: Path,
    shadow_db: Path,
    *,
    lookback_days: int = 150,
    max_symbols: int = 200,
) -> Callable[[str], Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]]:
    """Build a DailyScheduler orders_provider for passive_null and bound challenger/incumbent arms."""
    lake_path, shadow_path = Path(lake_dir), Path(shadow_db)

    def _orders_provider(trade_date: str) -> Optional[Mapping[Tuple[str, str], Sequence[ShadowOrderSpec]]]:
        dt = normalize_date_str(trade_date)
        if not lake_path.exists() or not shadow_path.exists():
            return {}
        start_dt = (datetime.strptime(dt, "%Y-%m-%d").date() - timedelta(days=int(lookback_days))).isoformat()
        try:
            daily_df, _, _ = _load_lake_tables(lake_path, start_date=start_dt, end_date=dt, max_symbols=max_symbols)
        except Exception as exc:
            logger.warning("orders_provider failed loading lake for %s: %s", dt, exc)
            return {}
        market_bars = _daily_df_to_market_bars(daily_df, dt)
        if not market_bars:
            return {}
        ledger, registry = ShadowLedger(shadow_path), _try_get_registry(shadow_path)
        out: Dict[Tuple[str, str], Sequence[ShadowOrderSpec]] = {}
        for arm in ledger.list_arms():
            tr, aid = str(arm["track"]).upper(), str(arm["arm_id"])
            orders = _orders_for_arm(tr, aid, dt, lake_path, ledger, registry, market_bars, lookback_days, max_symbols)
            if orders is not None:
                out[(tr, aid)] = orders
        return out

    return _orders_provider
