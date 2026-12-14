"""TapeLock L2/L3 Research, Backtest, Blind Lockbox Judge, and Live Plan Providers."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import duckdb
import numpy as np
import pandas as pd

from tapelock.events import EventFeature, EventType, extract_event_features
from tapelock.judge import (
    DEFAULT_DSR_THRESHOLD,
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_LOCKBOX_DAYS,
    DEFAULT_PBO_THRESHOLD,
    CohortAlreadyConsumedError,
    CohortSealError,
    JudgeVerdict,
    TrialLedger,
    compute_candidate_id,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    evaluate_candidate,
    purged_walk_forward_splits,
)
from tapelock.rules import is_main_board_stock, normalize_date_str, normalize_main_board_symbol, q2
from tapelock.sandbox import (
    AnonymizedPanel,
    AnonymizedPanelRunner,
    BacktestHarness,
    BacktestResult,
    PolicyAuditError,
    build_anonymized_panel,
    check_asset_permutation_invariance,
    check_prefix_causality,
    default_capital_for_track,
    slice_panel,
    validate_policy_ast,
)
from tapelock.shadow import ShadowLedger, ShadowOrderSpec
from tapelock.universe import build_passive_null_weight_matrix

logger = logging.getLogger(__name__)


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


def _filter_top_liquid_symbols(daily_df: pd.DataFrame, max_symbols: Optional[int]) -> Tuple[pd.DataFrame, Optional[set[str]]]:
    if max_symbols is None or int(max_symbols) <= 0 or daily_df.empty:
        return daily_df, None
    amt_series = pd.to_numeric(daily_df.get("amount", 0.0), errors="coerce").fillna(0.0)
    ranked = (
        daily_df.assign(_amt=amt_series)
        .groupby("code", as_index=False)["_amt"]
        .sum()
        .sort_values(["_amt", "code"], ascending=[False, True])
        .head(int(max_symbols))
    )
    selected = set(ranked["code"].astype(str).tolist())
    return daily_df[daily_df["code"].isin(selected)].copy(), selected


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


def _load_lake_tables(
    lake_dir: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    *,
    max_symbols: Optional[int] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[EventFeature]]:
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        raise FileNotFoundError(f"Lake directory not found: {lake_path}")
    con, has_duck = _open_lake_connection(lake_path)
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        daily_df = _query_daily_bfq(con, lake_path, tables, has_duck, start_date, end_date)
        if daily_df.empty:
            return daily_df, None, []
        daily_df, selected_codes = _filter_top_liquid_symbols(daily_df, max_symbols)
        fin_df = _query_financials_pit(con, lake_path, tables, end_date, selected_codes)
        events = _load_lake_events_internal(con, lake_path, tables, has_duck, start_date, end_date, selected_codes)
        return daily_df.reset_index(drop=True), fin_df, events
    finally:
        con.close()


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
) -> AnonymizedPanel:
    """Load strictly PIT Main Board data from DuckDB/Parquet lake into an AnonymizedPanel."""
    daily_df, fin_df, events = _load_lake_tables(
        lake_dir, start_date=start_date, end_date=end_date, max_symbols=max_symbols
    )
    if daily_df.empty:
        return _empty_anonymized_panel()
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
    if train_min is not None and test_block is not None:
        return int(train_min), int(test_block)
    avail = max(0, n_days - int(embargo_days))
    eff_train = int(train_min) if train_min is not None else max(20, min(60, avail // 2))
    rem = max(0, avail - eff_train)
    eff_test = int(test_block) if test_block is not None else max(10, min(30, rem // 2 if rem >= 20 else rem))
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
) -> Tuple[Dict[str, Any], np.ndarray]:
    n_days = len(panel.trade_dates)
    eff_train, eff_test = _resolve_wf_params(n_days, train_min, test_block, embargo_days)
    splits = (
        purged_walk_forward_splits(n_days, eff_train, eff_test, embargo_days=embargo_days)
        if n_days >= eff_train + embargo_days + eff_test
        else []
    )
    if not splits:
        return {"splits_count": 0, "splits": [], "oos_days": 0, "mean_sharpe": 0.0, "cum_return": 0.0}, np.array([], dtype=np.float64)

    runner = AnonymizedPanelRunner(seed=seed)
    cap = default_capital_for_track(track)
    bt = BacktestHarness(initial_cash=cap)
    split_summaries: List[Dict[str, Any]] = []
    oos_rets: List[np.ndarray] = []

    for sp in splits:
        w_prefix, _ = runner.run_policy(source_code, slice_panel(panel, 0, sp.test_end), feature_mode=feature_mode, seed=seed)
        test_panel = slice_panel(panel, sp.test_start, sp.test_end)
        res = bt.run(test_panel, w_prefix[sp.test_slice], scenario_name=f"wf_{sp.split_id}", track_mode=track)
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

    concat_oos = np.concatenate(oos_rets)
    return {
        "splits_count": len(split_summaries),
        "oos_days": int(len(concat_oos)),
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
        lake_dir, start_date=start_date, end_date=end_date, max_symbols=max_symbols
    )
    eff_daily = daily_df if daily_df is not None else loaded_daily
    if panel is not None:
        return panel, eff_daily
    eff_panel = build_anonymized_panel(eff_daily, events, financials_pit_df=fin_df) if not eff_daily.empty else _empty_anonymized_panel()
    return eff_panel, eff_daily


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
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str], float, float, Optional[float]]:
    cap = default_capital_for_track(track)
    grid = BacktestHarness(initial_cash=cap).run_stress_grid(eff_panel, weights, track_mode=track)
    stress_metrics, const_errs = _summarize_stress_grid(grid, float(cap))
    cv_metrics, oos_rets = _run_wf_cv(
        eff_panel, source_code, feature_mode=feature_mode, track=track,
        embargo_days=embargo_days, train_min=train_min, test_block=test_block, seed=seed,
    )
    first_scen = sorted(grid.keys())[0]
    eval_rets = oos_rets if len(oos_rets) >= 3 else grid[first_scen].daily_returns
    dsr_val, sample_sr = compute_deflated_sharpe_ratio(eval_rets, n_trials=1)
    pbo_val = None
    if len(grid) >= 2 and len(grid[first_scen].daily_returns) >= 4:
        pbo_val = compute_cscv_pbo(np.column_stack([grid[k].daily_returns for k in sorted(grid.keys())]), n_blocks=8).pbo
    return cv_metrics, stress_metrics, const_errs, dsr_val, sample_sr, pbo_val


def _empty_backtest_result(sid: str, cand_id: str) -> Dict[str, Any]:
    return {
        "strategy_id": sid, "candidate_id": cand_id, "passed": False,
        "ast_ok": False, "causality_ok": False, "permutation_ok": False,
        "cv_metrics": {"splits_count": 0, "oos_days": 0, "mean_sharpe": 0.0, "cum_return": 0.0},
        "dsr": 0.0, "sample_sr": 0.0, "pbo": None, "report_path": None, "errors": ["EMPTY_PANEL"],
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
    strategy_id: Union[str, Any],
    lake_dir: Path,
    shadow_db: Path,
    start_date: str,
    end_date: str,
    *,
    max_symbols: int = 120,
    output_dir: Optional[Path] = None,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    track: str = "A",
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    train_min: Optional[int] = None,
    test_block: Optional[int] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
    seed: int = 42,
    panel: Optional[AnonymizedPanel] = None,
    daily_df: Optional[pd.DataFrame] = None,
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
    if ast_ok and weights is not None:
        cv_metrics, stress_metrics, const_errs, dsr_val, sample_sr, pbo_val = _evaluate_backtest_metrics(
            eff_panel, source_code, weights, feature_mode=feature_mode, track=track,
            embargo_days=embargo_days, train_min=train_min, test_block=test_block, seed=seed,
        )
        errors.extend(const_errs)

    result = _assemble_backtest_result(
        sid, cand_id, track, eff_panel, ast_ok, causality_ok, perm_ok, errors,
        cv_metrics, stress_metrics, dsr_val, sample_sr, pbo_val, dsr_threshold, pbo_threshold,
    )
    _write_backtest_report(output_dir, sid, result)
    _record_registry_verdict(
        shadow_db, sid, fields["params"], "L2_BACKTEST", result["passed"], result,
        source_code=source_code, tracks=fields["tracks"],
    )
    return result


def _register_challenger_arm(
    shadow_db: Path, track: str, arm_id: str, strategy_id: str, verdict_dict: Mapping[str, Any]
) -> bool:
    shadow = ShadowLedger(Path(shadow_db))
    tr = str(track or "A").upper()
    arms = shadow.list_arms()
    if not arms:
        shadow.init_arena(challenger_ids=(arm_id,))
    elif not any(a["track"] == tr and a["arm_id"] == arm_id for a in arms):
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
    _record_registry_verdict(
        shadow_db, strategy_id, {}, "L3_JUDGE", bool(verdict_dict.get("passed", False)), verdict_dict,
    )
    registry = _try_get_registry(shadow_db)
    if registry is not None:
        try:
            registry.set_active_arm_strategy(tr, arm_id, strategy_id)
        except Exception as exc:
            logger.error("StrategyRegistry arm binding failed for (%s, %s, %s): %s", tr, arm_id, strategy_id, exc)
            raise
    return True


def _empty_judge_verdict_dict(
    sid: str, cand_id: str, tr: str, reasons: List[str], cohort_id: Optional[str]
) -> Dict[str, Any]:
    return {
        "strategy_id": sid, "candidate_id": cand_id, "track": tr, "passed": False,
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
) -> JudgeVerdict:
    ledger = TrialLedger(Path(ledger_db))
    policy_hash = cand_id[:16]
    try:
        ledger.seal_cohort(
            eff_cohort_id, [(cand_id, tr, policy_hash)], trade_dates,
            purged_embargo_days=embargo_days, min_lockbox_days=DEFAULT_LOCKBOX_DAYS,
        )
        verdict_box: Dict[Tuple[str, str, str], JudgeVerdict] = {}

        def _eval_batch(s_info: Dict[str, Any]) -> Dict[Tuple[str, str, str], JudgeVerdict]:
            verdict_box[(cand_id, tr, policy_hash)] = eval_fn(
                float(s_info["candidate_alpha"]), max(1, ledger.n_trials), ledger.get_trial_sr_variance()
            )
            return verdict_box

        ledger.consume_cohort(eff_cohort_id, _eval_batch)
        return verdict_box[(cand_id, tr, policy_hash)]
    except (CohortAlreadyConsumedError, CohortSealError) as exc:
        return JudgeVerdict(
            candidate_id=cand_id, strategy_family=sid, feature_mode=feature_mode,
            j_pi=0.0, dsr=0.0, sample_sr=0.0, pbo=None, n_trials=1, promoted=False,
            pairwise_lcb={}, pairwise_mean={}, leakage_violations=leak_errs,
            constraint_violations=const_violations, reject_reasons=[f"COHORT_LOCKBOX_ERROR:{exc}"],
        )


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
) -> Tuple[JudgeVerdict, Optional[str]]:
    bt = BacktestHarness(initial_cash=default_capital_for_track(tr))
    strat_grid = bt.run_stress_grid(eff_panel, weights, track_mode=tr)
    null_grid = bt.run_stress_grid(
        eff_panel, build_passive_null_weight_matrix(eff_daily, eff_panel.trade_dates, eff_panel.codes),
        track_mode=tr, is_passive_null=True,
    )
    strat_rets = {k: v.daily_returns for k, v in strat_grid.items()}
    null_rets = {k: v.daily_returns for k, v in null_grid.items()}
    cash_rets = {k: np.zeros_like(v.daily_returns) for k, v in null_grid.items()}
    const_violations = [m for r in strat_grid.values() for m in r.constraint_violations]
    first_scen = sorted(strat_rets.keys())[0]
    pbo_mat = np.column_stack([strat_rets[first_scen], null_rets[first_scen]]) if len(strat_rets[first_scen]) >= 4 else None

    def _eval_verdict(alpha_budget: float = 0.05, n_trials: int = 1, sr_var: Optional[float] = None) -> JudgeVerdict:
        return evaluate_candidate(
            strat_rets, null_rets, cash_returns=cash_rets, candidate_id=cand_id,
            strategy_family=sid, feature_mode=feature_mode, n_trials=n_trials, trial_sr_variance=sr_var,
            dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, peer_returns_matrix=pbo_mat,
            alpha=alpha_budget, seed=seed, leakage_violations=leak_errs, constraint_violations=const_violations,
        )

    eff_cohort_id = cohort_id
    if ledger_db is not None and len(eff_panel.trade_dates) >= DEFAULT_LOCKBOX_DAYS:
        eff_cohort_id = eff_cohort_id or f"cohort_{sid}_{eff_panel.trade_dates[0]}_{eff_panel.trade_dates[-1]}"
        verdict = _consume_cohort_verdict(
            ledger_db, eff_cohort_id, cand_id, sid, feature_mode, tr,
            eff_panel.trade_dates, embargo_days, leak_errs, const_violations, _eval_verdict,
        )
        return verdict, eff_cohort_id
    return _eval_verdict(), eff_cohort_id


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
    if ledger_db is None or any("COHORT_LOCKBOX_ERROR" in r for r in verdict.reject_reasons):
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
) -> Dict[str, Any]:
    sid = fields["strategy_id"]
    _record_judge_in_trial_ledger(
        ledger_db or shadow_db, sid=sid, feature_mode=fields["feature_mode"], source_code=fields["source_code"],
        params=fields["params"], cand_id=cand_id, trade_dates=trade_dates, verdict=verdict,
    )
    arm_id = f"challenger_{sid}" if (verdict.promoted and register_challenger) else None
    challenger_registered = (
        _register_challenger_arm(shadow_db, tr, arm_id, sid, {
            "passed": verdict.promoted, "j_pi": verdict.j_pi, "dsr": verdict.dsr, "pbo": verdict.pbo,
        })
        if arm_id else False
    )
    return {
        "strategy_id": sid, "candidate_id": cand_id, "track": tr, "passed": bool(verdict.promoted),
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
) -> Dict[str, Any]:
    """Run L3 One-Shot Cohort Blind Lockbox + dual-control J(pi) arbitration."""
    fields = _extract_strategy_fields(_resolve_strategy(strategy_id, strategy_loader))
    sid, source_code, feature_mode = fields["strategy_id"], fields["source_code"], fields["feature_mode"]
    tr = str(track or "A").upper()
    cand_id = compute_candidate_id(sid, feature_mode, source_code, fields["params"])
    eff_panel, eff_daily = _resolve_panel_and_daily(lake_dir, lockbox_start, lockbox_end, max_symbols, panel, daily_df)
    if len(eff_panel.trade_dates) == 0 or len(eff_panel.codes) == 0:
        return _empty_judge_verdict_dict(sid, cand_id, tr, ["EMPTY_LOCKBOX_PANEL"], cohort_id)
    if len(eff_panel.trade_dates) < DEFAULT_LOCKBOX_DAYS:
        return _empty_judge_verdict_dict(sid, cand_id, tr, ["INSUFFICIENT_LOCKBOX_HISTORY"], cohort_id)
    ast_ok, _, _, leak_errs, weights = _run_sandbox_checks(source_code, eff_panel, feature_mode=feature_mode, seed=seed)
    if not ast_ok or weights is None:
        return _empty_judge_verdict_dict(sid, cand_id, tr, leak_errs, cohort_id)
    verdict, eff_cohort_id = _run_judge_eval(
        eff_panel, eff_daily, weights, cand_id=cand_id, sid=sid, feature_mode=feature_mode, tr=tr,
        dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, embargo_days=embargo_days,
        leak_errs=leak_errs, ledger_db=ledger_db, cohort_id=cohort_id, seed=seed,
    )
    return _finalize_judge_verdict(
        shadow_db, ledger_db, fields, cand_id, tr, eff_panel.trade_dates, verdict, eff_cohort_id, register_challenger,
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
) -> Dict[str, Any]:
    """Evaluate candidate strategies, rank passing ones, and optionally judge top-K on lockbox."""
    if promote is not None:
        register_challenger = bool(promote)
    specs = _load_evolve_specs(strategy_ids, strategy_loader, strategies_loader)
    eff_panel, eff_daily = _resolve_panel_and_daily(lake_dir, start_date, end_date, max_symbols, panel, daily_df)
    results = [
        run_backtest(
            spec, lake_dir, shadow_db, start_date, end_date,
            max_symbols=max_symbols, output_dir=output_dir, strategy_loader=strategy_loader,
            track=track, dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold,
            panel=eff_panel, daily_df=eff_daily,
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


def _latest_stage_evals(registry: Any, stages: Sequence[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    placeholders = ",".join("?" for _ in stages)
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with closing(registry._connect()) as conn:
        rows = conn.execute(
            f"SELECT strategy_id, stage, passed, metrics_json, evaluated_at "
            f"FROM strategy_evaluations WHERE stage IN ({placeholders}) ORDER BY eval_id ASC",
            tuple(stages),
        ).fetchall()
    for r in rows:
        try:
            metrics = json.loads(str(r["metrics_json"] or "{}"))
        except Exception:
            metrics = {}
        m_dict = metrics if isinstance(metrics, dict) else {}
        sha = str(m_dict.get("source_sha256") or "")
        out[(str(r["strategy_id"]), sha)] = {
            "stage": str(r["stage"]),
            "passed": bool(int(r["passed"])),
            "metrics": m_dict,
            "evaluated_at": str(r["evaluated_at"]),
        }
    return out


def _lookup_eval_by_sha(evals: Mapping[Tuple[str, str], Dict[str, Any]], sid: str, sha: str) -> Optional[Dict[str, Any]]:
    return evals.get((sid, sha))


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
) -> List[str]:
    import hashlib
    l2_evals = _latest_stage_evals(registry, ("sandbox_l2", "L2_BACKTEST"))
    evaluated_l2: List[str] = []
    panel_cache: Optional[Tuple[AnonymizedPanel, pd.DataFrame]] = None
    for sid, raw_spec in spec_map.items():
        fields = _extract_strategy_fields(raw_spec)
        sha = reg_by_id.get(sid, {}).get("source_sha256") or hashlib.sha256(fields["source_code"].encode("utf-8")).hexdigest()
        if _lookup_eval_by_sha(l2_evals, sid, sha) is not None:
            continue
        try:
            if panel_cache is None:
                panel_cache = _resolve_panel_and_daily(lake_path, l2_start, l2_end, max_symbols, None, None)
            bt = run_backtest(
                raw_spec, lake_path, shadow_path, l2_start, l2_end, max_symbols=max_symbols,
                strategy_loader=strategy_loader, track=track, dsr_threshold=dsr_threshold,
                pbo_threshold=pbo_threshold, panel=panel_cache[0], daily_df=panel_cache[1],
            )
            payload = {
                "passed": bool(bt.get("passed", False)), "ast_ok": bool(bt.get("ast_ok", False)),
                "causality_ok": bool(bt.get("causality_ok", False)), "permutation_ok": bool(bt.get("permutation_ok", False)),
                "oos_cum_return": float(bt.get("cv_metrics", {}).get("cum_return", 0.0)),
                "mean_sharpe": float(bt.get("cv_metrics", {}).get("mean_sharpe", 0.0)),
                "dsr": float(bt.get("dsr", 0.0)), "pbo": bt.get("pbo"),
                "start_date": bt.get("start_date", l2_start), "end_date": bt.get("end_date", l2_end),
                "source_sha256": sha, "candidate_id": bt.get("candidate_id"), "errors": list(bt.get("errors", [])),
            }
            registry.record_verdict(sid, "sandbox_l2", bool(payload["passed"]), payload)
            evaluated_l2.append(sid)
        except Exception as exc:
            errors.append(f"L2_ERROR:{sid}:{exc}")
    return evaluated_l2


_NON_VERDICT_L3_PREFIXES = ("COHORT_LOCKBOX_ERROR", "INSUFFICIENT_LOCKBOX_HISTORY", "EMPTY_LOCKBOX_PANEL")


def _is_non_verdict_l3_result(reject_reasons: Sequence[str]) -> bool:
    return any(r.startswith(_NON_VERDICT_L3_PREFIXES) or "COHORT_LOCKBOX_ERROR" in r for r in reject_reasons)


def _record_l3_outcome(
    registry: Any, sid: str, sha: str, lb_start: str, lb_end: str, j_res: Mapping[str, Any],
    judged: List[str], promoted: List[str], errors: List[str],
) -> None:
    reject_reasons = [str(r) for r in (j_res.get("reject_reasons") or [])]
    if _is_non_verdict_l3_result(reject_reasons):
        errors.append(f"L3_ERROR:{sid}:{';'.join(reject_reasons)}")
        return
    passed = bool(j_res.get("passed", False))
    l3_payload = {
        "passed": passed, "promoted": passed,
        "j_pi": float(j_res.get("j_pi", 0.0)), "dsr": float(j_res.get("dsr", 0.0)),
        "sample_sr": float(j_res.get("sample_sr", 0.0)), "pbo": j_res.get("pbo"),
        "lockbox_start": lb_start, "lockbox_end": lb_end, "lockbox_window": f"{lb_start} ~ {lb_end}",
        "cohort_id": j_res.get("cohort_id"), "arm_id": j_res.get("arm_id"),
        "reject_reasons": reject_reasons, "source_sha256": sha, "candidate_id": j_res.get("candidate_id"),
    }
    registry.record_verdict(sid, "judge_l3", passed, l3_payload)
    judged.append(sid)
    if passed:
        promoted.append(sid)


def _funnel_run_l3_stage(
    eligible_l3: Sequence[str], spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]],
    registry: Any, ledger: TrialLedger, lake_path: Path, shadow_path: Path, eff_ledger_db: Path,
    lb_start: str, lb_end: str, dt: str, *, track: str, max_symbols: int,
    strategy_loader: Optional[Callable[[str], Any]], dsr_threshold: float, pbo_threshold: float,
    errors: List[str],
) -> Tuple[List[str], List[str], List[str], str]:
    from tapelock.judge import MAX_COHORT_CANDIDATES
    try:
        l3_panel, l3_daily = _resolve_panel_and_daily(lake_path, lb_start, lb_end, max_symbols, None, None)
    except Exception as exc:
        errors.append(f"L3_PANEL_ERROR:{exc}")
        return [], [], [], "L3_PANEL_ERROR"
    if len(l3_panel.trade_dates) < DEFAULT_LOCKBOX_DAYS or len(l3_panel.codes) == 0:
        return [], [], [], "INSUFFICIENT_LOCKBOX_HISTORY"

    judged, promoted, queued = [], [], []
    for sid in eligible_l3:
        if len(judged) >= MAX_COHORT_CANDIDATES:
            queued.append(sid)
            continue
        raw_spec = spec_map[sid]
        fields = _extract_strategy_fields(raw_spec)
        cand_id = compute_candidate_id(sid, fields["feature_mode"], fields["source_code"], fields["params"])
        if not ledger.reserve_weekly_trial(sid, track, cand_id[:16], trade_date=dt).get("reserved"):
            queued.append(sid)
            continue
        try:
            j_res = run_judge(
                raw_spec, lake_path, shadow_path, lb_start, lb_end, track=track, register_challenger=True,
                max_symbols=max_symbols, strategy_loader=strategy_loader, ledger_db=eff_ledger_db,
                dsr_threshold=dsr_threshold, pbo_threshold=pbo_threshold, panel=l3_panel, daily_df=l3_daily,
            )
            sha = _candidate_sha(raw_spec, reg_by_id, sid)
            _record_l3_outcome(registry, sid, sha, lb_start, lb_end, j_res, judged, promoted, errors)
        except Exception as exc:
            errors.append(f"L3_ERROR:{sid}:{exc}")
    return judged, promoted, queued, "OK"


def _candidate_sha(raw_spec: Any, reg_by_id: Mapping[str, Mapping[str, Any]], sid: str) -> str:
    import hashlib
    fields = _extract_strategy_fields(raw_spec)
    return str(reg_by_id.get(sid, {}).get("source_sha256") or hashlib.sha256(fields["source_code"].encode("utf-8")).hexdigest())


def _select_l3_eligible(
    spec_map: Mapping[str, Any], reg_by_id: Mapping[str, Mapping[str, Any]], registry: Any, ledger: TrialLedger,
) -> Tuple[List[str], List[str]]:
    l2_evals = _latest_stage_evals(registry, ("sandbox_l2", "L2_BACKTEST"))
    l3_evals = _latest_stage_evals(registry, ("judge_l3", "L3_JUDGE"))
    passed_l2: List[str] = []
    eligible: List[str] = []
    for sid, raw_spec in spec_map.items():
        sha = _candidate_sha(raw_spec, reg_by_id, sid)
        l2_e = _lookup_eval_by_sha(l2_evals, sid, sha)
        if not (l2_e and l2_e.get("passed")):
            continue
        passed_l2.append(sid)
        fields = _extract_strategy_fields(raw_spec)
        cand_id = compute_candidate_id(sid, fields["feature_mode"], fields["source_code"], fields["params"])
        if _lookup_eval_by_sha(l3_evals, sid, sha) is None and not ledger.is_candidate_burned(cand_id):
            eligible.append(sid)
    eligible.sort(
        key=lambda sid: (
            float((_lookup_eval_by_sha(l2_evals, sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("dsr", 0.0)),
            float((_lookup_eval_by_sha(l2_evals, sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("mean_sharpe", 0.0)),
            float((_lookup_eval_by_sha(l2_evals, sid, _candidate_sha(spec_map[sid], reg_by_id, sid)) or {}).get("metrics", {}).get("oos_cum_return", 0.0)),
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
    max_symbols: int = 120,
    trial_ledger_db: Optional[Path] = None,
    auto_judge: bool = True,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    strategies_loader: Optional[Callable[[], Sequence[Any]]] = None,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    pbo_threshold: float = DEFAULT_PBO_THRESHOLD,
) -> Dict[str, Any]:
    """Run automated L1/L2 sandbox evaluation -> L3 blind lockbox judge -> challenger binding."""
    from tapelock.strategies.registry import StrategyRegistry
    dt, tr = normalize_date_str(trade_date), str(track or "A").strip().upper()
    lake_path, shadow_path = Path(lake_dir), Path(shadow_db)
    eff_ledger_db = Path(trial_ledger_db) if trial_ledger_db is not None else shadow_path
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
    )
    passed_l2, eligible_l3 = _select_l3_eligible(spec_map, reg_by_id, registry, ledger)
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


def _pick_plan_spec(strategy_id: str, strategy_loader: Optional[Callable[[str], Any]], pinned_binding: Optional[Mapping[str, Any]]) -> Any:
    if strategy_loader is None and pinned_binding is not None and str(pinned_binding.get("source_code") or "").strip():
        return pinned_binding
    return _resolve_strategy(strategy_id, strategy_loader)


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
        start_dt = (datetime.strptime(dt, "%Y-%m-%d").date() - timedelta(days=int(lookback_days))).isoformat()
        panel = load_pit_panel(lake_path, start_date=start_dt, end_date=dt, max_symbols=max_symbols)
        if len(panel.trade_dates) < 2 or len(panel.codes) == 0:
            return None
        weights, audit = AnonymizedPanelRunner().run_policy(source_code, panel, feature_mode=fields["feature_mode"])
    except Exception as exc:
        logger.warning("Plan generation failed for %r on %s: %s", strategy_id, dt, exc)
        return None
    row = weights[-1] if np.sum(weights[-1]) > 0.0 else weights[-2]
    target_weights = {normalize_main_board_symbol(panel.codes[j]): float(row[j]) for j in range(len(panel.codes)) if row[j] > 0.0}
    cand_id = compute_candidate_id(strategy_id, fields["feature_mode"], source_code, fields["params"])
    return {
        "trade_date": dt, "strategy_id": strategy_id, "track": tr, "arm_id": arm_id,
        "candidate_id": cand_id,
        "policy_hash": cand_id[:16], "target_weights": target_weights,
    }


def make_default_plan_provider(
    lake_dir: Path,
    shadow_db: Path,
    *,
    strategy_loader: Optional[Callable[[str], Any]] = None,
    lookback_days: int = 150,
    max_symbols: int = 200,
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
    return sym, {
        "symbol": sym, "trade_date": dt,
        "open": _num(row.get("open")), "high": _num(row.get("high")),
        "low": _num(row.get("low")), "close": _num(row.get("close")),
        "pre_close": _num(row.get("preclose", row.get("pre_close"))),
        "volume": _num(row.get("volume")), "amount": _num(row.get("amount")),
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


def _build_rebalance_sells(
    positions: Mapping[str, Any], target_weights: Mapping[str, float],
    market_bars: Mapping[str, Mapping[str, Any]], equity: float, strategy_id: str,
) -> List[ShadowOrderSpec]:
    sells: List[ShadowOrderSpec] = []
    for sym, pos in positions.items():
        qty, px = int(getattr(pos, "qty", 0) or 0), float(market_bars.get(sym, {}).get("close") or 0.0)
        if qty <= 0 or px <= 0.0:
            continue
        cur_w, tgt_w = (qty * px) / equity, float(target_weights.get(sym, 0.0))
        if cur_w <= tgt_w + 0.02:
            continue
        sell_qty = min(qty, (int((cur_w - tgt_w) * equity / px) // 100) * 100) if tgt_w > 0 else qty
        if sell_qty >= 100 or tgt_w <= 0:
            sells.append(
                ShadowOrderSpec(
                    symbol=sym, side="SELL", qty=sell_qty, order_type="CLOSING_AUCTION",
                    expected_price=q2(px), reason=f"strategy:{strategy_id}",
                )
            )
    return sells


def _build_rebalance_buys(
    positions: Mapping[str, Any], target_weights: Mapping[str, float],
    market_bars: Mapping[str, Mapping[str, Any]], equity: float, cash: float, strategy_id: str,
) -> List[ShadowOrderSpec]:
    buys: List[ShadowOrderSpec] = []
    for sym, tgt_w in sorted(target_weights.items()):
        bar = market_bars.get(sym, {})
        px = float(bar.get("close") or 0.0)
        if px <= 0.0 or bar.get("is_suspended"):
            continue
        cur_qty = int(getattr(positions.get(sym), "qty", 0) or 0)
        buy_qty = (int((float(tgt_w) * equity - cur_qty * px) / px) // 100) * 100
        if buy_qty >= 100 and buy_qty * px <= cash:
            buys.append(
                ShadowOrderSpec(
                    symbol=sym, side="BUY", qty=buy_qty, order_type="CLOSING_AUCTION",
                    expected_price=q2(px), reason=f"strategy:{strategy_id}",
                )
            )
            cash -= buy_qty * px
    return buys


def _target_weights_to_orders(
    portfolio: Any, target_weights: Mapping[str, float], market_bars: Mapping[str, Mapping[str, Any]], strategy_id: str,
) -> List[ShadowOrderSpec]:
    cash = float(getattr(portfolio, "cash_balance", 0.0) or 0.0)
    positions = getattr(portfolio, "positions", {}) or {}
    equity = cash + sum(
        float(getattr(pos, "qty", 0) or 0) * float(market_bars.get(sym, {}).get("close") or getattr(pos, "last_price", 0.0) or 0.0)
        for sym, pos in positions.items()
    )
    if equity <= 0.0:
        return []
    return _build_rebalance_sells(positions, target_weights, market_bars, equity, strategy_id) + _build_rebalance_buys(
        positions, target_weights, market_bars, equity, cash, strategy_id
    )


def _infer_bar_expected_price(sym: str, market_bars: Mapping[str, Mapping[str, Any]]) -> Optional[Any]:
    bar = market_bars.get(sym) or {}
    raw_px = bar.get("close", bar.get("price", bar.get("open")))
    if raw_px is not None and float(raw_px) > 0.0:
        return q2(raw_px)
    return None


def _to_shadow_order_spec(item: Any, market_bars: Mapping[str, Mapping[str, Any]]) -> ShadowOrderSpec:
    if isinstance(item, ShadowOrderSpec):
        if item.expected_price is not None and item.expected_price > 0:
            return item
        canon = normalize_main_board_symbol(item.symbol)
        return ShadowOrderSpec(
            symbol=canon, side=item.side, qty=item.qty, order_type=item.order_type,
            cond_low=item.cond_low, cond_high=item.cond_high,
            expected_price=_infer_bar_expected_price(canon, market_bars),
            reason=item.reason, invalidation_rule=item.invalidation_rule,
        )
    getter = item.get if isinstance(item, Mapping) else (lambda k, d=None: getattr(item, k, d))
    canon = normalize_main_board_symbol(str(getter("symbol")))
    raw_exp = getter("expected_price", None)
    exp_px = q2(raw_exp) if raw_exp is not None and float(raw_exp) > 0.0 else _infer_bar_expected_price(canon, market_bars)
    return ShadowOrderSpec(
        symbol=canon,
        side=str(getter("side")).upper(),
        qty=int(getter("qty")),
        order_type=str(getter("order_type", "CLOSING_AUCTION") or "CLOSING_AUCTION").upper(),
        cond_low=getter("cond_low", None),
        cond_high=getter("cond_high", None),
        expected_price=exp_px,
        reason=str(getter("reason", "") or ""),
        invalidation_rule=str(getter("invalidation_rule", "") or ""),
    )


def _orders_for_arm(
    tr: str, aid: str, dt: str, lake_path: Path, ledger: ShadowLedger, registry: Any,
    market_bars: Mapping[str, Mapping[str, Any]], lookback_days: int, max_symbols: int,
) -> Optional[Sequence[ShadowOrderSpec]]:
    from tapelock.strategies.passive_null import generate_passive_null_orders
    pf = ledger.get_portfolio(tr, aid)
    if aid == "passive_null":
        raw_orders = generate_passive_null_orders(trade_date=dt, track=tr, portfolio=pf, market_bars=dict(market_bars)) or []
        return [_to_shadow_order_spec(item, market_bars) for item in raw_orders]
    binding = registry.get_active_arm_strategy(tr, aid) if registry is not None else None
    if not (isinstance(binding, Mapping) and binding.get("strategy_id")):
        return None
    plan = _build_plan_for_strategy(dt, lake_path, str(binding["strategy_id"]), tr, aid, lookback_days, max_symbols, None, pinned_binding=binding)
    if not (plan and plan.get("target_weights")):
        return None
    return _target_weights_to_orders(pf, plan["target_weights"], market_bars, str(binding["strategy_id"]))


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
