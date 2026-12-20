"""PIT Main-Board universe filter, pure Main-Board lagged regime index, and Passive Null benchmark."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from tapelock.rules import ST_TEN_PCT_EFFECTIVE_DATE, is_main_board_stock, normalize_date_str

DEFAULT_MIN_LISTED_TRADING_DAYS = 60
DEFAULT_MIN_RAW_CLOSE = 2.00
DEFAULT_MIN_MEDIAN_AMOUNT_20D = 80_000_000.0
DEFAULT_FREE_FLOAT_BAND: Tuple[float, float] = (50e8, 300e8)
DEFAULT_BUY_FEE_CASH_BUFFER = 0.02

_REGIME_COLS = [
    "trade_date",
    "mb_ret",
    "mb_index",
    "lagged_dd_120d",
    "lagged_limit_down_breadth",
    "lagged_cs_vol",
    "lagged_liquidity_stress",
    "lagged_panic_score",
    "active_count",
]


def _attach_pit_float_mcap(df: pd.DataFrame, financials_pit_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if "float_mcap" in df.columns:
        return df
    if financials_pit_df is None or financials_pit_df.empty:
        if "liqa_share" in df.columns:
            df["float_mcap"] = pd.to_numeric(df["close"], errors="coerce") * pd.to_numeric(
                df["liqa_share"], errors="coerce"
            )
        return df

    fin = financials_pit_df[["code", "pub_date", "liqa_share"]].copy()
    fin["code_str"] = fin["code"].astype(str).str.strip().str.lower()
    fin["pub_date"] = fin["pub_date"].astype(str).map(normalize_date_str)
    fin["liqa_share"] = pd.to_numeric(fin["liqa_share"], errors="coerce")
    fin = fin.dropna(subset=["liqa_share"]).sort_values(["pub_date", "code_str"])

    left = df.sort_values(["trade_date", "code_str"]).copy()
    left["_td_dt"] = pd.to_datetime(left["trade_date"])
    fin["_pub_dt"] = pd.to_datetime(fin["pub_date"])

    merged = pd.merge_asof(
        left,
        fin[["code_str", "_pub_dt", "liqa_share"]].sort_values("_pub_dt"),
        left_on="_td_dt",
        right_on="_pub_dt",
        by="code_str",
        direction="backward",
        allow_exact_matches=True,
    )
    merged["float_mcap"] = pd.to_numeric(merged["close"], errors="coerce") * merged["liqa_share"]
    return merged.drop(columns=["_td_dt", "_pub_dt"]).sort_values(["code_str", "trade_date"]).reset_index(drop=True)


def _trading_days_listed_series(df: pd.DataFrame) -> pd.Series:
    """Count exchange sessions since `list_date` (fallback: observed-row cumcount)."""
    observed_rows = df.groupby("code_str").cumcount() + 1
    if "list_date" not in df.columns:
        return observed_rows.astype("float64")
    listed = pd.to_datetime(df["list_date"], errors="coerce")
    traded = pd.to_datetime(df["trade_date"], errors="coerce")
    usable = listed.notna() & traded.notna() & (traded >= listed)
    if not bool(usable.any()):
        return observed_rows.astype("float64")
    out = observed_rows.astype("float64")
    out.loc[usable] = (
        np.busday_count(
            listed[usable].values.astype("datetime64[D]"),
            traded[usable].values.astype("datetime64[D]"),
        )
        + 1
    ).astype("float64")
    return out


def prepare_pit_daily_panel(
    daily_df: pd.DataFrame,
    financials_pit_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Enrich daily BFQ bars with strictly causal PIT metrics (days listed, 20d median amount, float_mcap)."""
    if daily_df.empty:
        return daily_df.copy()

    df = daily_df.copy()
    df["trade_date"] = df["trade_date"].astype(str).map(normalize_date_str)
    df["code_str"] = df["code"].astype(str).str.strip().str.lower()
    df["is_main_board"] = df["code_str"].map(is_main_board_stock)
    df = df.sort_values(["code_str", "trade_date"]).reset_index(drop=True)

    if "trading_days_listed" not in df.columns:
        # K1: a window-relative cumcount() understates seasoned listings and overstates new IPOs.
        df["trading_days_listed"] = _trading_days_listed_series(df)

    if "median_amount_20d" not in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        df["median_amount_20d"] = amt.groupby(df["code_str"]).transform(
            lambda s: s.rolling(window=20, min_periods=20).median()
        )

    return _attach_pit_float_mcap(df, financials_pit_df)


def _buy_eligibility_masks(
    panel: pd.DataFrame,
    *,
    min_listed_days: int,
    min_raw_close: float,
    min_median_amount_20d: float,
    free_float_band: Optional[Tuple[float, float]],
    enforce_float_band: bool,
) -> List[Tuple[np.ndarray, str]]:
    """Vectorised PIT buy-eligibility rules in the same precedence order as the row checker."""
    code_str = panel["code_str"].astype(str).str.strip().str.lower()
    close_val = pd.to_numeric(panel["close"], errors="coerce")
    listed_days = pd.to_numeric(panel.get("trading_days_listed"), errors="coerce")
    med_amt = pd.to_numeric(panel.get("median_amount_20d"), errors="coerce")
    ts_val = (
        pd.to_numeric(panel.get("tradestatus"), errors="coerce")
        if "tradestatus" in panel.columns
        # Fail-closed: a missing tradestatus column means we cannot prove the symbol traded,
        # so every row is reported as SUSPENDED instead of raising AttributeError.
        else pd.Series(float("nan"), index=panel.index, dtype="float64")
    )
    st_val = pd.to_numeric(panel.get("is_st_clean", 0), errors="coerce").fillna(0.0)
    main_board = code_str.map(is_main_board_stock).to_numpy(dtype=bool)
    rules: List[Tuple[np.ndarray, str]] = [
        (~main_board, "NON_MAIN_BOARD"),
        (st_val.to_numpy(dtype=float) == 1.0, "ST_RISK_WARNING"),
        (ts_val.isna().to_numpy() | (ts_val.to_numpy(dtype=float) != 1.0), "SUSPENDED"),
        (close_val.isna().to_numpy() | (close_val.to_numpy(dtype=float) < float(min_raw_close)), "RAW_CLOSE_BELOW_MIN"),
        (listed_days.isna().to_numpy() | (listed_days.to_numpy(dtype=float) < float(min_listed_days)), "LISTED_LT_60D"),
        (med_amt.isna().to_numpy() | (med_amt.to_numpy(dtype=float) < float(min_median_amount_20d)), "MEDIAN_AMOUNT_20D_LT_MIN"),
    ]
    if free_float_band is not None and enforce_float_band:
        fm = pd.to_numeric(panel.get("float_mcap"), errors="coerce").to_numpy(dtype=float)
        out_of_band = ~np.isfinite(fm) | (fm < float(free_float_band[0])) | (fm > float(free_float_band[1]))
        rules.append((out_of_band, "FREE_FLOAT_OUT_OF_BAND"))
    return rules


def filter_buy_universe(
    daily_df: pd.DataFrame,
    *,
    trade_date: Optional[str] = None,
    financials_pit_df: Optional[pd.DataFrame] = None,
    min_listed_days: int = DEFAULT_MIN_LISTED_TRADING_DAYS,
    min_raw_close: float = DEFAULT_MIN_RAW_CLOSE,
    min_median_amount_20d: float = DEFAULT_MIN_MEDIAN_AMOUNT_20D,
    free_float_band: Optional[Tuple[float, float]] = DEFAULT_FREE_FLOAT_BAND,
    require_float_mcap: Optional[bool] = None,
) -> pd.DataFrame:
    """Apply PIT buy-universe eligibility rules (gates BUYs only; holdings stay sell-only)."""
    panel = prepare_pit_daily_panel(daily_df, financials_pit_df=financials_pit_df)
    if trade_date is not None:
        panel = panel[panel["trade_date"] == normalize_date_str(trade_date)].copy()

    if panel.empty:
        panel["buy_eligible"] = pd.Series(dtype=bool)
        panel["exclusion_reason"] = pd.Series(dtype=object)
        return panel

    enforce_float = ("float_mcap" in panel.columns) if require_float_mcap is None else bool(require_float_mcap)
    rules = _buy_eligibility_masks(
        panel,
        min_listed_days=min_listed_days,
        min_raw_close=min_raw_close,
        min_median_amount_20d=min_median_amount_20d,
        free_float_band=free_float_band,
        enforce_float_band=enforce_float,
    )
    n_rows = len(panel)
    first_reason = np.full(n_rows, "", dtype=object)
    for mask, reason in reversed(rules):
        first_reason[mask] = reason
    panel["exclusion_reason"] = first_reason
    panel["buy_eligible"] = (first_reason == "")
    return panel.reset_index(drop=True)


def partition_buy_vs_sell_only(
    universe_day_df: pd.DataFrame,
    held_symbols: Iterable[str],
) -> Tuple[List[str], List[str]]:
    """Separate buy-eligible codes from existing holdings that are excluded (sell-only path)."""
    held_set: Set[str] = {str(s).strip().lower() for s in held_symbols}
    buy_eligible = sorted(
        universe_day_df.loc[universe_day_df["buy_eligible"], "code_str"].astype(str).unique().tolist()
    )
    buy_set = set(buy_eligible)
    sell_only = sorted(s for s in held_set if s not in buy_set)
    return buy_eligible, sell_only


def _filter_active_main_board(daily_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.copy()
    df["code_str"] = df["code"].astype(str).str.strip().str.lower()
    df = df[df["code_str"].map(is_main_board_stock)].copy()
    if df.empty:
        return df
    df["trade_date"] = df["trade_date"].astype(str).map(normalize_date_str)
    df["close_num"] = pd.to_numeric(df["close"], errors="coerce")
    df["amount_num"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["tradestatus_num"] = (
        pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0)
        if "tradestatus" in df.columns
        else 0.0  # fail-closed: unknown trading status is never treated as tradable
    )
    df["is_st_num"] = pd.to_numeric(df.get("is_st_clean", 0), errors="coerce").fillna(0)

    ref_src = df["ex_rights_ref_price"] if "ex_rights_ref_price" in df.columns else df.get("preclose")
    df["ref_num"] = pd.to_numeric(ref_src, errors="coerce")
    if "preclose" in df.columns:
        pre_num = pd.to_numeric(df["preclose"], errors="coerce")
        df["ref_num"] = df["ref_num"].where(df["ref_num"] > 0, pre_num)
    return df[(df["tradestatus_num"] == 1) & (df["close_num"] > 0) & (df["ref_num"] > 0)].copy()


def compute_main_board_regime_series(
    daily_df: pd.DataFrame,
    *,
    drawdown_window: int = 120,
    stress_window: int = 60,
) -> pd.DataFrame:
    """Compute Pure Main-Board lagged 120d drawdown and panic/liquidity stress series."""
    if daily_df.empty:
        return pd.DataFrame(columns=_REGIME_COLS)
    active = _filter_active_main_board(daily_df)
    if active.empty:
        return pd.DataFrame(columns=_REGIME_COLS)

    active["stock_ret"] = (active["close_num"] / active["ref_num"]) - 1.0
    st_thresh = np.where(
        (active["is_st_num"] == 1) & (active["trade_date"] < ST_TEN_PCT_EFFECTIVE_DATE),
        -0.045,
        -0.095,
    )
    active["is_limit_down_near"] = (active["stock_ret"] <= st_thresh).astype(float)

    grouped = active.groupby("trade_date", sort=True)
    daily = pd.DataFrame(
        {
            "trade_date": grouped["stock_ret"].mean().index,
            "mb_ret": grouped["stock_ret"].mean().values,
            "limit_down_breadth": grouped["is_limit_down_near"].mean().values,
            "cs_vol": grouped["stock_ret"].std(ddof=0).fillna(0.0).values,
            "med_amount": grouped["amount_num"].median().values,
            "active_count": grouped["code_str"].nunique().values,
        }
    ).reset_index(drop=True)

    daily["mb_index"] = (1.0 + daily["mb_ret"]).cumprod()
    rolling_peak = daily["mb_index"].rolling(window=drawdown_window, min_periods=1).max()
    roll_amt_med = daily["med_amount"].rolling(window=stress_window, min_periods=1).median()
    liq_stress = np.maximum(0.0, 1.0 - (daily["med_amount"] / np.maximum(roll_amt_med, 1e-9)))
    panic = 0.5 * daily["limit_down_breadth"] + 0.5 * np.minimum(1.0, daily["cs_vol"] / 0.05)

    daily["lagged_dd_120d"] = ((daily["mb_index"] / rolling_peak) - 1.0).shift(1).fillna(0.0)
    daily["lagged_limit_down_breadth"] = daily["limit_down_breadth"].shift(1).fillna(0.0)
    daily["lagged_cs_vol"] = daily["cs_vol"].shift(1).fillna(0.0)
    daily["lagged_liquidity_stress"] = liq_stress.shift(1).fillna(0.0)
    daily["lagged_panic_score"] = panic.shift(1).fillna(0.0)
    return daily[_REGIME_COLS]


def _select_top_liquid_weights(
    day_slice: pd.DataFrame, top_n: int, investable: float
) -> Dict[str, float]:
    elig = day_slice[day_slice["buy_eligible"]].sort_values(
        ["median_amount_20d", "code_str"], ascending=[False, True]
    ).head(top_n)
    if elig.empty:
        return {}
    w = investable / float(len(elig))
    return {str(c): w for c in elig["code_str"]}


def build_passive_null_weights(
    universe_df: pd.DataFrame,
    *,
    top_n: int = 20,
    cash_buffer_rate: float = DEFAULT_BUY_FEE_CASH_BUFFER,
    rebalance_every: int = 1,
    financials_pit_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Generate same-constraint Passive Null Benchmark target weights (0% tactical cash)."""
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")
    if not (0.0 <= cash_buffer_rate < 1.0):
        raise ValueError(f"cash_buffer_rate must be in [0, 1), got {cash_buffer_rate}")

    uni = (
        universe_df.copy() if "buy_eligible" in universe_df.columns
        else filter_buy_universe(universe_df, financials_pit_df=financials_pit_df)
    )
    if uni.empty:
        return pd.DataFrame(columns=["trade_date", "code", "weight"])

    uni["code_str"] = uni["code"].astype(str).str.strip().str.lower()
    dates = sorted(uni["trade_date"].astype(str).unique().tolist())
    investable = 1.0 - float(cash_buffer_rate)
    rows: List[Dict[str, object]] = []
    last_weights: Dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx % max(1, rebalance_every) == 0 or not last_weights:
            last_weights = _select_top_liquid_weights(uni[uni["trade_date"] == dt], top_n, investable)
        rows.extend({"trade_date": dt, "code": code_str, "weight": w} for code_str, w in last_weights.items())
    return pd.DataFrame(rows, columns=["trade_date", "code", "weight"])


def _weight_matrix_from_panel(
    buy_eligible: np.ndarray,
    median_amount_20d: np.ndarray,
    codes: Sequence[str],
    *,
    top_n: int,
    cash_buffer_rate: float,
    rebalance_every: int,
) -> np.ndarray:
    """Passive-null (T, N) weights built from the panel's own PIT eligibility + liquidity."""
    elig = np.asarray(buy_eligible, dtype=bool)
    med = np.asarray(median_amount_20d, dtype=np.float64)
    t_len, n_len = elig.shape
    mat = np.zeros((t_len, n_len), dtype=np.float64)
    investable = 1.0 - float(cash_buffer_rate)
    step = max(1, int(rebalance_every))
    last_row = np.zeros(n_len, dtype=np.float64)
    for t in range(t_len):
        if t % step == 0 or not np.any(last_row > 0.0):
            row = np.zeros(n_len, dtype=np.float64)
            cand = [j for j in range(n_len) if elig[t, j]]
            cand.sort(key=lambda j: (-float(med[t, j] if np.isfinite(med[t, j]) else 0.0), str(codes[j])))
            picked = cand[: max(1, int(top_n))]
            if picked:
                row[picked] = investable / float(len(picked))
            last_row = row
        mat[t] = last_row
    return mat


def build_passive_null_weight_matrix(
    universe_df: pd.DataFrame,
    trade_dates: Sequence[str],
    codes: Sequence[str],
    *,
    top_n: int = 20,
    cash_buffer_rate: float = DEFAULT_BUY_FEE_CASH_BUFFER,
    rebalance_every: int = 1,
    financials_pit_df: Optional[pd.DataFrame] = None,
    buy_eligible: Optional[np.ndarray] = None,
    median_amount_20d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return (T, N) target weight matrix for the Passive Null Benchmark.

    When `buy_eligible`/`median_amount_20d` panel matrices are supplied the benchmark is
    built from the exact same PIT eligibility constraints as the evaluated panel.
    """
    if buy_eligible is not None and median_amount_20d is not None:
        if np.asarray(buy_eligible).shape[1] != len(codes):
            raise ValueError("buy_eligible columns must match codes")
        return _weight_matrix_from_panel(
            buy_eligible, median_amount_20d, codes,
            top_n=top_n, cash_buffer_rate=cash_buffer_rate, rebalance_every=rebalance_every,
        )
    w_df = build_passive_null_weights(
        universe_df, top_n=top_n, cash_buffer_rate=cash_buffer_rate,
        rebalance_every=rebalance_every, financials_pit_df=financials_pit_df,
    )
    mat = np.zeros((len(trade_dates), len(codes)), dtype=np.float64)
    if w_df.empty:
        return mat
    d_idx = {d: i for i, d in enumerate(trade_dates)}
    c_idx = {c: j for j, c in enumerate(codes)}
    for r in w_df.itertuples(index=False):
        ti, ci = d_idx.get(str(r.trade_date)), c_idx.get(str(r.code))
        if ti is not None and ci is not None:
            mat[ti, ci] = float(r.weight)
    return mat
