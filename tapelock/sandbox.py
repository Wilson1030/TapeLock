"""L2 AST-sanitized anonymized evolutionary policy sandbox, backtest harness, and dual-track allocators."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace  # CHANGED
from decimal import Decimal, ROUND_DOWN
import hashlib
import math
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tapelock.corp_actions import CorporateAction, apply_corporate_action_to_portfolio
from tapelock.engine import (
    _estimate_sell_dividend_tax,
    apply_fill,
    settle_eod_nav,
    try_match,
    unlock_t1_positions,
)
from tapelock.events import EVENT_TYPES_ORDER, EventFeature, build_event_feature_panel
from tapelock.models import MatchDecision, OrderRequest, PortfolioState, QuoteBar
from tapelock.rules import calc_fee, get_price_limits, normalize_date_str, parse_main_board_code, q2, to_decimal
from tapelock.universe import compute_main_board_regime_series, filter_buy_universe

NUMERIC_FEATURE_NAMES: Tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "ma_ratio_20d",
    "amount_ratio_20d",
    "turn",
    "mb_lagged_dd_120d",
    "mb_lagged_panic",
    "mb_lagged_liq_stress",
    # Wave 6: strictly lagged microstructure / price-volume telemetry.
    "ret_60d",
    "amp_20d",
    "downside_vol_20d",
    "close_pos_20d",
    # Wave 6: strictly backward PIT fundamentals (graceful 0.0 fallback when absent).
    "pit_roe",
    "pit_profit_yoy",
    "pit_float_mcap_log",
    # Wave 7B: strictly lagged PIT industry momentum + cross-sectional sector rank
    # (graceful 0.0 fallback when no industry column is available).
    "sector_ret_5d",
    "sector_rank_5d",
)
EVENT_FEATURE_NAMES: Tuple[str, ...] = tuple(f"ev_{et.value.lower()}" for et in EVENT_TYPES_ORDER)
ALL_FEATURE_NAMES: Tuple[str, ...] = NUMERIC_FEATURE_NAMES + EVENT_FEATURE_NAMES

# Haircut applied to projected Track A sell proceeds for intraday drift (P2 A-P1-9).
SELL_PROCEEDS_DRIFT_RESERVE_RATE = 0.005
DEFAULT_STRESS_SCENARIOS: Tuple[Tuple[str, float, float], ...] = (
    ("cap100_slip15", 0.01, 0.0015),
    ("cap050_slip15", 0.005, 0.0015),
    ("cap100_slip40", 0.01, 0.0040),
    ("cap050_slip40", 0.005, 0.0040),
)

TRACK_A_DEFAULT_CAPITAL = Decimal("1000000.00")
TRACK_B_DEFAULT_CAPITAL = Decimal("3000.00")
TRACK_A_NO_TRADE_BUFFER = 0.03
TRACK_B_MAX_PRICE_RMB = Decimal("29.50")
TRACK_B_MIN_HURDLE = 0.0205
# Track B exit hysteresis: hold the single slot while its target weight stays >= 50% of the leader.
TRACK_B_EXIT_HYSTERESIS_RATIO = 0.5

DEFAULT_REGIME_WINDOWS: Tuple[Tuple[str, str, str], ...] = (
    ("2015_crash", "2015-06-01", "2015-12-31"),
    ("2018_bear", "2018-01-02", "2018-12-28"),
    ("2021_rotation", "2021-01-04", "2021-12-31"),
    ("2024_microcap_shock", "2024-01-02", "2024-12-31"),
)


def default_capital_for_track(
    track_mode: str = "A", arena_capital: Optional[Decimal] = None
) -> Decimal:
    """Return consistent initial capital for Track A (1,000,000 RMB or arena capital) and Track B (3,000 RMB)."""
    tr = str(track_mode or "A").strip().upper()
    if tr == "B":
        return TRACK_B_DEFAULT_CAPITAL
    return to_decimal(arena_capital) if arena_capital is not None else TRACK_A_DEFAULT_CAPITAL

_TICKER_LEAK_RE = re.compile(
    r"(?:(?:sh|sz|bj)\s*\.|\b(?:sh|sz|bj)\s*\d{6}\b|(?<!\d)(?:60|00|30|68)\d{4}(?!\d))",
    re.IGNORECASE,
)
_YEAR_LEAK_RE = re.compile(r"(?<!\d)(?:199\d|20[0-2]\d|203[0-5])(?!\d)")
_DATE_LEAK_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}")
_SAFE_FEATURE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

_FORBIDDEN_NAMES = frozenset(
    {
        "exec", "eval", "compile", "open", "input", "print", "breakpoint", "exit", "quit",
        "getattr", "setattr", "delattr", "hasattr", "globals", "locals", "vars", "dir",
        "type", "object", "super", "staticmethod", "classmethod", "property",
        "memoryview", "bytearray", "bytes", "os", "sys", "socket", "requests", "urllib",
        "http", "subprocess", "pathlib", "shutil", "time", "datetime", "date", "clock",
        "monotonic", "perf_counter", "sqlite3", "duckdb", "baostock", "pandas", "pd",
        "importlib", "builtins", "ctypes", "pickle", "marshal", "inspect", "threading",
        "multiprocessing", "asyncio", "environ", "getenv", "read", "write",
    }
)

_ALLOWED_NP_FUNCS = frozenset(
    {
        "abs", "clip", "exp", "log", "log1p", "maximum", "minimum", "nan_to_num",
        "sign", "sqrt", "tanh", "where", "zeros_like", "ones_like", "mean", "std",
        "sum", "max", "min",
    }
)
_ALLOWED_ARRAY_ATTRS = frozenset({"shape", "ndim", "size", "T"})

_ALLOWED_DSL_CALLS = frozenset(
    {
        "ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min", "ts_delta", "ts_delay", "ts_rank",
        "cs_rank", "cs_zscore", "cs_demean", "cs_top_k",
        "where", "clip", "abs", "log", "exp", "sqrt", "sign", "maximum", "minimum",
        "nan_to_num", "softmax", "zeros_like", "ones_like", "tanh",
        "len", "min", "max", "sum", "float", "int", "bool",
    }
)

_ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.Expr, ast.If, ast.IfExp, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict,
    ast.Constant, ast.Name, ast.Call, ast.Attribute, ast.Load, ast.Store,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.Invert, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot,
    ast.In, ast.NotIn,
)


@dataclass(frozen=True)
class ASTAuditResult:
    """Result of strict static AST audit for candidate alpha expressions/functions."""

    valid: bool
    reasons: List[str]
    node_count: int
    max_depth: int
    sha256: str


def _ast_metrics(node: ast.AST, depth: int = 1) -> Tuple[int, int]:
    count, max_d = 1, depth
    for child in ast.iter_child_nodes(node):
        c_cnt, c_d = _ast_metrics(child, depth + 1)
        count += c_cnt
        max_d = max(max_d, c_d)
    return count, max_d


def _is_forbidden_ident(name: str) -> bool:
    return name.startswith("_") or "__" in name or name in _FORBIDDEN_NAMES


def _check_string_constant(val: str, reasons: List[str]) -> None:
    if _TICKER_LEAK_RE.search(val):
        reasons.append(f"String literal matches stock code / exchange prefix pattern: {val!r}")
    if _YEAR_LEAK_RE.search(val):
        reasons.append(f"String literal matches calendar year pattern (1990..2035): {val!r}")
    if _DATE_LEAK_RE.search(val):
        reasons.append(f"String literal matches date pattern: {val!r}")
    if not _SAFE_FEATURE_KEY_RE.match(val):
        reasons.append(f"String literal not in safe feature-key format: {val!r}")


def _audit_func_def(node: ast.FunctionDef, reasons: List[str], fn_defs: List[str]) -> None:
    fn_defs.append(node.name)
    if node.decorator_list:
        reasons.append("Decorators are forbidden on policy functions")
    if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
        reasons.append("Variadic or keyword-only arguments are forbidden")
    if _is_forbidden_ident(node.name):
        reasons.append(f"Forbidden function name: {node.name!r}")


def _audit_attribute(node: ast.Attribute, reasons: List[str]) -> None:
    if _is_forbidden_ident(node.attr):
        reasons.append(f"Forbidden attribute access: {node.attr!r}")
    elif isinstance(node.value, ast.Name) and node.value.id == "np":
        if node.attr not in _ALLOWED_NP_FUNCS:
            reasons.append(f"Disallowed np attribute: np.{node.attr}")
    elif node.attr not in _ALLOWED_ARRAY_ATTRS:
        reasons.append(f"Disallowed attribute access: .{node.attr}")


def _audit_call(node: ast.Call, reasons: List[str]) -> None:
    func = node.func
    if isinstance(func, ast.Name):
        if func.id not in _ALLOWED_DSL_CALLS:
            reasons.append(f"Disallowed function call: {func.id}")
        return
    is_np = isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "np"
    if is_np:
        if func.attr not in _ALLOWED_NP_FUNCS:
            reasons.append(f"Disallowed numpy call: np.{func.attr}")
        return
    reasons.append("Arbitrary callable invocation is forbidden")


def _check_numeric_constant(val: Any, reasons: List[str]) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return
    if not math.isfinite(float(val)):
        reasons.append(f"Non-finite numeric literal is forbidden: {val!r}")
        return
    if isinstance(val, float) and not val.is_integer():
        return
    ival = int(val)
    if 1990 <= ival <= 2035:
        reasons.append(f"Numeric literal matches calendar year range (1990..2035): {val!r}")
    if (600000 <= ival <= 609999) or (300000 <= ival <= 301999) or (688000 <= ival <= 689999):
        reasons.append(f"Numeric literal matches 6-digit stock code pattern: {val!r}")


def _audit_constant(val: Any, reasons: List[str]) -> None:
    if isinstance(val, bytes):
        reasons.append("Bytes literals are forbidden")
    elif isinstance(val, str):
        _check_string_constant(val, reasons)
    elif isinstance(val, (int, float)):
        _check_numeric_constant(val, reasons)
    elif val is not None:
        reasons.append(f"Disallowed constant type: {type(val).__name__}")


def _audit_constant_or_binop(node: ast.AST, reasons: List[str]) -> None:
    if isinstance(node, ast.Constant):
        _audit_constant(node.value, reasons)
        return
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        has_str = any(
            isinstance(op, ast.Constant) and isinstance(op.value, str) for op in (node.left, node.right)
        )
        if has_str:
            reasons.append("String concatenation/multiplication is forbidden")


def _audit_name_or_arg(node: ast.AST, reasons: List[str]) -> None:
    if isinstance(node, ast.arg) and _is_forbidden_ident(node.arg):
        reasons.append(f"Forbidden argument name: {node.arg!r}")
    elif isinstance(node, ast.Name) and _is_forbidden_ident(node.id):
        reasons.append(f"Forbidden identifier: {node.id!r}")


def _audit_ast_node(node: ast.AST, reasons: List[str], fn_defs: List[str]) -> None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        reasons.append(f"Forbidden import node: {type(node).__name__}")
        return
    if not isinstance(node, _ALLOWED_AST_NODES):
        reasons.append(f"Disallowed AST node: {type(node).__name__}")
        return
    dispatch = {
        ast.FunctionDef: lambda n: _audit_func_def(n, reasons, fn_defs),
        ast.arg: lambda n: _audit_name_or_arg(n, reasons),
        ast.Name: lambda n: _audit_name_or_arg(n, reasons),
        ast.Attribute: lambda n: _audit_attribute(n, reasons),
        ast.Call: lambda n: _audit_call(n, reasons),
        ast.Constant: lambda n: _audit_constant_or_binop(n, reasons),
        ast.BinOp: lambda n: _audit_constant_or_binop(n, reasons),
    }
    handler = dispatch.get(type(node))
    if handler is not None:
        handler(node)


def validate_policy_ast(
    source_code: str,
    *,
    max_nodes: int = 256,
    max_depth: int = 16,
) -> ASTAuditResult:
    """Strictly validate candidate policy source code against an AST whitelist."""
    src = str(source_code or "")
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        return ASTAuditResult(
            valid=False,
            reasons=[f"SyntaxError: {exc.msg} (line {exc.lineno})"],
            node_count=0,
            max_depth=0,
            sha256=digest,
        )

    node_count, depth = _ast_metrics(tree)
    reasons: List[str] = []
    if node_count > max_nodes:
        reasons.append(f"AST node count {node_count} exceeds max_nodes={max_nodes}")
    if depth > max_depth:
        reasons.append(f"AST depth {depth} exceeds max_depth={max_depth}")

    fn_defs: List[str] = []
    for node in ast.walk(tree):
        _audit_ast_node(node, reasons, fn_defs)
    if len(fn_defs) > 1:
        reasons.append("At most one top-level policy function definition is allowed")

    deduped = list(dict.fromkeys(reasons))
    return ASTAuditResult(
        valid=(len(deduped) == 0),
        reasons=deduped,
        node_count=node_count,
        max_depth=depth,
        sha256=digest,
    )


def _as_2d(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (T, N) array, got shape {arr.shape}")
    return arr


def ts_delay(x: Any, periods: int = 1) -> np.ndarray:
    arr = _as_2d(x)
    p = max(0, int(periods))
    if p == 0:
        return arr.copy()
    out = np.zeros_like(arr)
    if p < arr.shape[0]:
        out[p:] = arr[:-p]
    return out


def ts_delta(x: Any, periods: int = 1) -> np.ndarray:
    arr = _as_2d(x)
    return arr - ts_delay(arr, periods)


def _rolling_reduce(x: Any, window: int, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    arr = _as_2d(x)
    w = max(1, int(window))
    out = np.zeros_like(arr)
    for t in range(arr.shape[0]):
        out[t] = fn(arr[max(0, t - w + 1) : t + 1])
    return out


def ts_mean(x: Any, window: int = 5) -> np.ndarray:
    return _rolling_reduce(x, window, lambda sl: np.nanmean(sl, axis=0))


def ts_std(x: Any, window: int = 20) -> np.ndarray:
    return _rolling_reduce(x, window, lambda sl: np.nanstd(sl, axis=0))


def ts_sum(x: Any, window: int = 5) -> np.ndarray:
    return _rolling_reduce(x, window, lambda sl: np.nansum(sl, axis=0))


def ts_max(x: Any, window: int = 20) -> np.ndarray:
    return _rolling_reduce(x, window, lambda sl: np.nanmax(sl, axis=0))


def ts_min(x: Any, window: int = 20) -> np.ndarray:
    return _rolling_reduce(x, window, lambda sl: np.nanmin(sl, axis=0))


def ts_rank(x: Any, window: int = 20) -> np.ndarray:
    arr = _as_2d(x)
    w = max(1, int(window))
    out = np.full(arr.shape, 0.5, dtype=np.float64)
    for t in range(arr.shape[0]):
        sl = arr[max(0, t - w + 1) : t + 1]
        if sl.shape[0] <= 1:
            continue
        less = np.sum(sl < arr[t][None, :], axis=0)
        eq = np.sum(sl == arr[t][None, :], axis=0)
        out[t] = (less + 0.5 * np.maximum(0, eq - 1)) / max(1, sl.shape[0] - 1)
    return out


def _rank_1d_ties(vals: np.ndarray) -> np.ndarray:
    cnt = len(vals)
    order = np.argsort(vals, kind="mergesort")
    sorted_v = vals[order]
    ranks = np.empty(cnt, dtype=np.float64)
    i = 0
    while i < cnt:
        j = i + 1
        while j < cnt and sorted_v[j] == sorted_v[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) / float(cnt - 1)
        i = j
    return ranks


def cs_rank(x: Any) -> np.ndarray:
    """Permutation-invariant cross-sectional percentile rank in [0, 1] per row t."""
    arr = _as_2d(x)
    out = np.zeros_like(arr)
    for t in range(arr.shape[0]):
        row = arr[t]
        finite = np.isfinite(row)
        cnt = int(np.sum(finite))
        if cnt <= 1:
            out[t, finite] = 0.5
        else:
            out[t, finite] = _rank_1d_ties(row[finite])
    return out


def cs_zscore(x: Any) -> np.ndarray:
    """Permutation-invariant cross-sectional z-score per row t."""
    arr = _as_2d(x)
    out = np.zeros_like(arr)
    for t in range(arr.shape[0]):
        row = arr[t]
        finite = np.isfinite(row)
        if np.sum(finite) <= 1:
            continue
        vals = row[finite]
        sd = float(np.std(vals))
        if sd > 1e-12:
            out[t, finite] = (vals - float(np.mean(vals))) / sd
    return out


def cs_demean(x: Any) -> np.ndarray:
    arr = _as_2d(x)
    out = np.zeros_like(arr)
    for t in range(arr.shape[0]):
        finite = np.isfinite(arr[t])
        if np.sum(finite) > 0:
            out[t, finite] = arr[t, finite] - float(np.mean(arr[t, finite]))
    return out


def cs_top_k(x: Any, k: int = 5) -> np.ndarray:
    arr = _as_2d(x)
    k_int = max(1, int(k))
    out = np.zeros_like(arr)
    for t in range(arr.shape[0]):
        finite_idx = np.flatnonzero(np.isfinite(arr[t]))
        if len(finite_idx) == 0:
            continue
        vals = arr[t, finite_idx]
        if len(vals) <= k_int:
            out[t, finite_idx] = 1.0
        else:
            thresh = float(np.partition(vals, -k_int)[-k_int])
            out[t, finite_idx[vals >= thresh]] = 1.0
    return out


def softmax(x: Any) -> np.ndarray:
    arr = _as_2d(x)
    shifted = arr - np.nanmax(arr, axis=1, keepdims=True)
    e = np.nan_to_num(np.exp(np.clip(shifted, -50.0, 50.0)), nan=0.0)
    denom = np.sum(e, axis=1, keepdims=True)
    return np.where(denom > 0, e / np.maximum(denom, 1e-12), 0.0)


def _make_sandbox_globals() -> Dict[str, Any]:
    safe_np = SimpleNamespace(**{name: getattr(np, name) for name in _ALLOWED_NP_FUNCS})
    return {
        "__builtins__": {},
        "np": safe_np,
        "ts_mean": ts_mean, "ts_std": ts_std, "ts_sum": ts_sum, "ts_max": ts_max,
        "ts_min": ts_min, "ts_delta": ts_delta, "ts_delay": ts_delay, "ts_rank": ts_rank,
        "cs_rank": cs_rank, "cs_zscore": cs_zscore, "cs_demean": cs_demean, "cs_top_k": cs_top_k,
        "where": np.where, "clip": np.clip, "abs": np.abs, "log": np.log, "exp": np.exp,
        "sqrt": np.sqrt, "sign": np.sign, "maximum": np.maximum, "minimum": np.minimum,
        "nan_to_num": np.nan_to_num, "softmax": softmax, "zeros_like": np.zeros_like,
        "ones_like": np.ones_like, "tanh": np.tanh, "len": len, "min": min, "max": max,
        "sum": sum, "float": float, "int": int, "bool": bool,
    }


class PolicyAuditError(ValueError):
    """Raised when candidate policy source code fails AST sanitization."""


def compile_sanitized_policy(
    source_code: str,
    *,
    max_nodes: int = 256,
    max_depth: int = 16,
) -> Tuple[Callable[[Mapping[str, np.ndarray]], np.ndarray], ASTAuditResult]:
    """Audit and compile candidate policy code into an isolated zero-builtin callable."""
    audit = validate_policy_ast(source_code, max_nodes=max_nodes, max_depth=max_depth)
    if not audit.valid:
        raise PolicyAuditError("; ".join(audit.reasons))

    tree = ast.parse(source_code, mode="exec")
    fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    env = _make_sandbox_globals()

    if fn_names:
        exec(compile(tree, "<sanitized_policy>", "exec"), env, env)
        fn = env[fn_names[0]]
        return (lambda panel_dict: np.asarray(fn(panel_dict), dtype=np.float64)), audit

    body = list(tree.body)
    if body and isinstance(body[-1], ast.Expr):
        last_expr = body.pop()
        ret_node = ast.Return(value=last_expr.value)
        ast.copy_location(ret_node, last_expr)
        body.append(ret_node)
    wrapper = ast.Module(
        body=[
            ast.FunctionDef(
                name="_policy_entry",
                args=ast.arguments(
                    posonlyargs=[], args=[ast.arg(arg="panel")], vararg=None,
                    kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[],
                ),
                body=body,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(wrapper)
    exec(compile(wrapper, "<sanitized_policy>", "exec"), env, env)
    fn = env["_policy_entry"]
    return (lambda panel_dict: np.asarray(fn(panel_dict), dtype=np.float64)), audit


@dataclass
class AnonymizedPanel:
    """Shift-invariant anonymized (T, N, F) numeric panel with zero tickers or calendar dates."""

    trade_dates: Tuple[str, ...]
    codes: Tuple[str, ...]
    feature_names: Tuple[str, ...]
    tensor: np.ndarray
    buy_eligible: np.ndarray
    close_prices: np.ndarray
    open_prices: np.ndarray
    high_prices: np.ndarray
    low_prices: np.ndarray
    preclose_prices: np.ndarray
    ex_rights_ref_prices: np.ndarray
    amounts: np.ndarray
    median_amount_20d: np.ndarray
    is_suspended: np.ndarray
    is_st: np.ndarray
    trading_day_index: np.ndarray

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(self.tensor.shape)  # type: ignore[return-value]


def slice_panel(panel: AnonymizedPanel, start_idx: int, end_idx: int) -> AnonymizedPanel:
    """Slice an AnonymizedPanel chronologically without altering feature alignment."""
    sl = slice(int(start_idx), int(end_idx))
    return AnonymizedPanel(
        trade_dates=panel.trade_dates[sl],
        codes=panel.codes,
        feature_names=panel.feature_names,
        tensor=panel.tensor[sl],
        buy_eligible=panel.buy_eligible[sl],
        close_prices=panel.close_prices[sl],
        open_prices=panel.open_prices[sl],
        high_prices=panel.high_prices[sl],
        low_prices=panel.low_prices[sl],
        preclose_prices=panel.preclose_prices[sl],
        ex_rights_ref_prices=panel.ex_rights_ref_prices[sl],
        amounts=panel.amounts[sl],
        median_amount_20d=panel.median_amount_20d[sl],
        is_suspended=panel.is_suspended[sl],
        is_st=panel.is_st[sl],
        trading_day_index=panel.trading_day_index[sl],
    )


def _pivot_col(
    uni: pd.DataFrame, col: str, dates: Tuple[str, ...], codes: Tuple[str, ...], default: float = np.nan
) -> np.ndarray:
    t_len, n_len = len(dates), len(codes)
    if col not in uni.columns or t_len == 0 or n_len == 0:
        return np.full((t_len, n_len), default, dtype=np.float64)
    piv = uni.pivot(index="trade_date", columns="code_str", values=col).reindex(index=dates, columns=codes)
    return piv.to_numpy(dtype=np.float64)


def _first_fin_column(fin: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in fin.columns:
            return name
    return None


def _numeric_series(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _prepare_pit_fin_frame(
    financials_pit_df: Optional[pd.DataFrame], codes: Tuple[str, ...]
) -> Optional[pd.DataFrame]:
    if financials_pit_df is None or financials_pit_df.empty:
        return None
    fin = financials_pit_df.copy()
    code_col = _first_fin_column(fin, ("code", "code_str", "symbol"))
    pub_col = _first_fin_column(fin, ("pub_date", "pubDate", "ann_date"))
    if code_col is None or pub_col is None:
        return None
    fin["_code_str"] = fin[code_col].astype(str).str.strip().str.lower()
    fin["_pub_date"] = fin[pub_col].astype(str).map(normalize_date_str)
    fin = fin[fin["_code_str"].isin(codes)].copy()
    return None if fin.empty else fin


def _pit_yoy_series(fin: pd.DataFrame, yoy_col: Optional[str], margin_col: Optional[str]) -> Any:
    if yoy_col is not None:
        return _numeric_series(fin[yoy_col])
    if margin_col is None:
        return np.nan
    margin = _numeric_series(fin[margin_col])
    # PIT margin expansion proxy: period-over-period change in net profit margin per symbol.
    return margin.groupby(fin["_code_str"], sort=False).diff()


def _attach_pit_fin_values(fin: pd.DataFrame) -> Optional[pd.DataFrame]:
    roe_col = _first_fin_column(fin, ("roe_avg", "roeAvg", "roe"))
    yoy_col = _first_fin_column(fin, ("yoyni", "net_profit_yoy", "profit_yoy"))
    margin_col = _first_fin_column(fin, ("np_margin", "npMargin"))
    if roe_col is None and yoy_col is None and margin_col is None:
        return None
    stat_col = _first_fin_column(fin, ("stat_date", "statDate"))
    sort_cols = ["_pub_date"] + ([stat_col] if stat_col else [])
    fin = fin.sort_values(sort_cols, kind="mergesort").drop_duplicates(["_code_str", "_pub_date"], keep="last")
    fin["_roe_val"] = _numeric_series(fin[roe_col]) if roe_col else np.nan
    fin["_yoy_val"] = _pit_yoy_series(fin, yoy_col, margin_col)
    fin["_pub_dt"] = pd.to_datetime(fin["_pub_date"], errors="coerce")
    fin = fin.dropna(subset=["_pub_dt"])
    return None if fin.empty else fin


def _merge_pit_fin_arrays(
    uni: pd.DataFrame, dates: Tuple[str, ...], codes: Tuple[str, ...], fin: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    t_len, n_len = len(dates), len(codes)
    pairs = uni[["trade_date", "code_str"]].drop_duplicates().copy()
    pairs["_td_dt"] = pd.to_datetime(pairs["trade_date"], errors="coerce")
    pairs = pairs.dropna(subset=["_td_dt"]).sort_values(["_td_dt", "code_str"], kind="mergesort")
    merged = pd.merge_asof(
        pairs,
        fin[["_code_str", "_pub_dt", "_roe_val", "_yoy_val"]].sort_values(["_pub_dt", "_code_str"], kind="mergesort"),
        left_on="_td_dt", right_on="_pub_dt", left_by="code_str", right_by="_code_str",
        direction="backward", allow_exact_matches=True,
    )
    out: List[np.ndarray] = []
    for col in ("_roe_val", "_yoy_val"):
        piv = merged.pivot(index="trade_date", columns="code_str", values=col).reindex(index=dates, columns=codes)
        arr = np.nan_to_num(piv.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        out.append(arr if arr.shape == (t_len, n_len) else np.zeros((t_len, n_len), dtype=np.float64))
    return out[0], out[1]


def _build_pit_financial_arrays(
    uni: pd.DataFrame,
    dates: Tuple[str, ...],
    codes: Tuple[str, ...],
    financials_pit_df: Optional[pd.DataFrame],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (T, N) PIT roe and profit-growth arrays via strictly backward merge_asof (zero lookahead)."""
    t_len, n_len = len(dates), len(codes)
    zero = np.zeros((t_len, n_len), dtype=np.float64)
    if t_len == 0 or n_len == 0:
        return zero, zero.copy()
    fin = _prepare_pit_fin_frame(financials_pit_df, codes)
    if fin is None:
        return zero, zero.copy()
    fin = _attach_pit_fin_values(fin)
    if fin is None:
        return zero, zero.copy()
    return _merge_pit_fin_arrays(uni, dates, codes, fin)


def _compute_wave6_micro_features(
    ret_1d: np.ndarray,
    close_arr: np.ndarray,
    pre_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    susp_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ret_60d = ts_sum(ret_1d, 60)
    amp_raw = np.where(
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(pre_arr) & (pre_arr > 0) & (~susp_arr),
        (high_arr - low_arr) / np.maximum(pre_arr, 1e-12), 0.0,
    )
    amp_20d = ts_mean(ts_delay(np.nan_to_num(amp_raw, nan=0.0), 1), 20)
    downside_vol_20d = ts_std(np.minimum(ret_1d, 0.0), 20)
    close_safe = np.where(np.isfinite(close_arr) & (close_arr > 0), close_arr, 0.0)
    high_safe = np.where(np.isfinite(high_arr) & (high_arr > 0), high_arr, close_safe)
    low_safe = np.where(np.isfinite(low_arr) & (low_arr > 0), low_arr, close_safe)
    high_max_20, low_min_20 = ts_max(high_safe, 20), ts_min(low_safe, 20)
    rng_20 = high_max_20 - low_min_20
    close_pos_raw = np.where(rng_20 > 1e-12, (close_safe - low_min_20) / np.maximum(rng_20, 1e-12), 0.5)
    close_pos_20d = ts_delay(np.clip(close_pos_raw, 0.0, 1.0), 1)
    return ret_60d, amp_20d, downside_vol_20d, close_pos_20d


def _compute_pit_feature_arrays(
    uni: pd.DataFrame,
    dates: Tuple[str, ...],
    codes: Tuple[str, ...],
    financials_pit_df: Optional[pd.DataFrame],
    float_mcap_arr: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pit_roe, pit_profit_yoy = _build_pit_financial_arrays(uni, dates, codes, financials_pit_df)
    if float_mcap_arr is None:
        float_mcap_arr = _pivot_col(uni, "float_mcap", dates, codes)
    fm = np.nan_to_num(float_mcap_arr, nan=0.0, posinf=0.0, neginf=0.0)
    pit_float_mcap_log = ts_delay(np.log1p(np.maximum(fm, 0.0) / 1e8), 1)
    return pit_roe, pit_profit_yoy, pit_float_mcap_log


def _code_sector_labels(uni: pd.DataFrame, codes: Tuple[str, ...]) -> Dict[str, str]:
    """Map code_str -> industry label from the panel frame (empty when no industry column)."""
    if "industry" not in uni.columns or "code_str" not in uni.columns:
        return {}
    out: Dict[str, str] = {}
    for code, ind in zip(uni["code_str"].astype(str), uni["industry"].astype(str)):
        label = str(ind).strip()
        if label and label.lower() not in ("nan", "none", "nat"):
            out.setdefault(code, label)
    return {c: out[str(c)] for c in codes if str(c) in out}


def _sector_rank_row(
    row_map: Mapping[str, float], labels: Mapping[str, str], codes: Tuple[str, ...]
) -> np.ndarray:
    out = np.zeros(len(codes), dtype=np.float64)
    ordered = sorted(row_map.values())
    span = float(len(ordered) - 1)
    if len(ordered) < 2 or span <= 0:
        return out
    for j, code in enumerate(codes):
        lab = labels.get(str(code), "")
        if lab in row_map:
            idx = sum(1 for x in ordered if x < row_map[lab])
            out[j] = (idx / span) * 2.0 - 1.0
    return out


def _cross_sector_rank(
    values: np.ndarray, labels: Mapping[str, str], codes: Tuple[str, ...]
) -> np.ndarray:
    """Cross-sectional rank in [-1, 1] of each code's sector value among all sectors per session."""
    out = np.zeros_like(values)
    sectors = {lab for lab in labels.values() if lab}
    if len(sectors) < 2:
        return out
    for t in range(values.shape[0]):
        row_map = {labels[str(c)]: float(values[t, j]) for j, c in enumerate(codes) if labels.get(str(c))}
        if len(row_map) >= 2:
            out[t] = _sector_rank_row(row_map, labels, codes)
    return out


def _compute_sector_factor_arrays(
    uni: pd.DataFrame, dates: Tuple[str, ...], codes: Tuple[str, ...], ret_1d_raw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly lagged PIT sector 5d momentum and sector rank; zero arrays without industry data."""
    zeros = np.zeros_like(ret_1d_raw)
    labels = _code_sector_labels(uni, codes)
    if not labels:
        return zeros, zeros.copy()
    frame = pd.DataFrame(ret_1d_raw, index=pd.Index(dates, name="trade_date"), columns=list(codes))
    sector_series: Dict[str, np.ndarray] = {}
    for sec in sorted(set(labels.values())):
        cols = [c for c in codes if labels.get(str(c)) == sec]
        sector_series[sec] = np.nan_to_num(frame[cols].mean(axis=1).to_numpy(dtype=np.float64), nan=0.0)
    mapped = np.zeros_like(ret_1d_raw)
    for j, code in enumerate(codes):
        sec = labels.get(str(code), "")
        if sec:
            mapped[:, j] = sector_series[sec]
    sector_ret_5d = ts_sum(ts_delay(mapped, 1), 5)
    sector_rank_5d = _cross_sector_rank(sector_ret_5d, labels, codes)
    return sector_ret_5d, sector_rank_5d


def _compute_regime_fields(
    uni: pd.DataFrame, dates: Tuple[str, ...], t_len: int, n_len: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    regime_idx = compute_main_board_regime_series(uni).set_index("trade_date").reindex(dates).fillna(0.0)
    shape = (t_len, n_len)
    return (
        np.broadcast_to(regime_idx["lagged_dd_120d"].to_numpy(dtype=np.float64)[:, None], shape),
        np.broadcast_to(regime_idx["lagged_panic_score"].to_numpy(dtype=np.float64)[:, None], shape),
        np.broadcast_to(regime_idx["lagged_liquidity_stress"].to_numpy(dtype=np.float64)[:, None], shape),
    )


def _compute_numeric_feature_stack(
    uni: pd.DataFrame,
    dates: Tuple[str, ...],
    codes: Tuple[str, ...],
    close_arr: np.ndarray,
    pre_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    ex_ref_arr: np.ndarray,
    amt_arr: np.ndarray,
    med_amt_arr: np.ndarray,
    turn_arr: np.ndarray,
    susp_arr: np.ndarray,
    *,
    financials_pit_df: Optional[pd.DataFrame] = None,
    float_mcap_arr: Optional[np.ndarray] = None,
) -> np.ndarray:
    t_len, n_len = len(dates), len(codes)
    ret_1d_raw = np.where(
        np.isfinite(close_arr) & np.isfinite(ex_ref_arr) & (ex_ref_arr > 0) & (~susp_arr),
        (close_arr / np.maximum(ex_ref_arr, 1e-12)) - 1.0, 0.0,
    )
    ma_20 = ts_mean(np.nan_to_num(close_arr, nan=0.0), 20)
    ma_ratio_raw = np.where(ma_20 > 0, (np.nan_to_num(close_arr, nan=0.0) / np.maximum(ma_20, 1e-12)) - 1.0, 0.0)
    amt_ratio_raw = np.where(med_amt_arr > 0, (amt_arr / np.maximum(med_amt_arr, 1.0)) - 1.0, 0.0)
    # Strictly lag all EOD bar-derived features by 1 trading day (bars through T-1 only)
    ret_1d = ts_delay(ret_1d_raw, 1)
    ma_ratio_20d = ts_delay(ma_ratio_raw, 1)
    amt_ratio_20d = ts_delay(amt_ratio_raw, 1)
    turn_lagged = ts_delay(turn_arr, 1)
    ret_60d, amp_20d, downside_vol_20d, close_pos_20d = _compute_wave6_micro_features(
        ret_1d, close_arr, pre_arr, high_arr, low_arr, susp_arr
    )
    pit_roe, pit_profit_yoy, pit_float_mcap_log = _compute_pit_feature_arrays(
        uni, dates, codes, financials_pit_df, float_mcap_arr
    )
    sector_ret_5d, sector_rank_5d = _compute_sector_factor_arrays(uni, dates, codes, ret_1d_raw)
    mb_dd, mb_panic, mb_liq = _compute_regime_fields(uni, dates, t_len, n_len)
    return np.stack(
        [
            ret_1d, ts_sum(ret_1d, 5), ts_sum(ret_1d, 20), ts_std(ret_1d, 20),
            ma_ratio_20d, amt_ratio_20d, turn_lagged, mb_dd, mb_panic, mb_liq,
            ret_60d, amp_20d, downside_vol_20d, close_pos_20d,
            pit_roe, pit_profit_yoy, pit_float_mcap_log,
            sector_ret_5d, sector_rank_5d,
        ],
        axis=-1,
    )


def build_anonymized_panel(
    daily_df: pd.DataFrame,
    events: Sequence[EventFeature] = (),
    *,
    financials_pit_df: Optional[pd.DataFrame] = None,
    free_float_band: Optional[Tuple[float, float]] = (50e8, 300e8),
    require_float_mcap: Optional[bool] = None,
    event_halflife_days: float = 0.0,
) -> AnonymizedPanel:
    """Construct an anonymized shift-invariant (T, N, F) panel from PIT daily bars & L1 events."""
    uni = filter_buy_universe(
        daily_df, financials_pit_df=financials_pit_df,
        free_float_band=free_float_band, require_float_mcap=require_float_mcap,
    )
    uni = uni[uni["is_main_board"]].copy()
    dates = tuple(sorted(uni["trade_date"].astype(str).unique().tolist()))
    codes = tuple(sorted(uni["code_str"].astype(str).unique().tolist()))

    close_arr = _pivot_col(uni, "close", dates, codes)
    pre_arr = _pivot_col(uni, "preclose", dates, codes)
    ex_raw = _pivot_col(uni, "ex_rights_ref_price", dates, codes)
    ex_ref_arr = np.where(np.isfinite(ex_raw) & (ex_raw > 0), ex_raw, pre_arr)
    amt_arr = np.nan_to_num(_pivot_col(uni, "amount", dates, codes, 0.0), nan=0.0)
    med_amt_arr = np.nan_to_num(_pivot_col(uni, "median_amount_20d", dates, codes, 0.0), nan=0.0)
    turn_arr = np.nan_to_num(_pivot_col(uni, "turn", dates, codes, 0.0), nan=0.0) / 100.0
    ts_arr = np.nan_to_num(_pivot_col(uni, "tradestatus", dates, codes, 0.0), nan=0.0)
    susp_arr = (ts_arr != 1.0) | (~np.isfinite(close_arr)) | (close_arr <= 0.0)

    high_arr = _pivot_col(uni, "high", dates, codes)
    low_arr = _pivot_col(uni, "low", dates, codes)
    num_stack = _compute_numeric_feature_stack(
        uni, dates, codes, close_arr, pre_arr, high_arr, low_arr, ex_ref_arr, amt_arr,
        med_amt_arr, turn_arr, susp_arr,
        financials_pit_df=financials_pit_df,
        float_mcap_arr=_pivot_col(uni, "float_mcap", dates, codes),
    )
    ev_stack = build_event_feature_panel(events, dates, codes, halflife_days=event_halflife_days)

    return AnonymizedPanel(
        trade_dates=dates, codes=codes, feature_names=ALL_FEATURE_NAMES,
        tensor=np.concatenate([num_stack, ev_stack], axis=-1),
        buy_eligible=np.nan_to_num(_pivot_col(uni, "buy_eligible", dates, codes, 0.0), nan=0.0) > 0.5,
        close_prices=close_arr, open_prices=_pivot_col(uni, "open", dates, codes),
        high_prices=high_arr, low_prices=low_arr,
        preclose_prices=pre_arr, ex_rights_ref_prices=ex_ref_arr,
        amounts=amt_arr, median_amount_20d=med_amt_arr, is_suspended=susp_arr,
        is_st=np.nan_to_num(_pivot_col(uni, "is_st_clean", dates, codes, 0.0), nan=0.0) > 0.5,
        trading_day_index=np.nan_to_num(_pivot_col(uni, "trading_days_listed", dates, codes, 0.0), nan=0.0),
    )


class AnonymizedPanelRunner:
    """Runs AST-sanitized candidate policies over randomly permuted, date-stripped (T, N, F) tensors."""

    def __init__(self, *, cash_buffer_rate: float = 0.02, seed: Optional[int] = None) -> None:
        self.cash_buffer_rate = float(cash_buffer_rate)
        self.rng = np.random.default_rng(seed)

    def _build_masked_tensor(self, panel: AnonymizedPanel, feature_mode: str) -> np.ndarray:
        mode = feature_mode.strip().lower()
        tensor = panel.tensor.copy()
        n_num = len(NUMERIC_FEATURE_NAMES)
        if mode == "numeric_only":
            tensor[:, :, n_num:] = 0.0
        elif mode == "event_only":
            tensor[:, :, :n_num] = 0.0
        elif mode != "combined":
            raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")
        return tensor

    def run_policy(
        self,
        source_code: str,
        panel: AnonymizedPanel,
        *,
        feature_mode: str = "combined",
        seed: Optional[int] = None,
        max_nodes: int = 256,
        max_depth: int = 16,
    ) -> Tuple[np.ndarray, ASTAuditResult]:
        """Execute sanitized policy on per-run randomly permuted assets and integer time indices."""
        fn, audit = compile_sanitized_policy(source_code, max_nodes=max_nodes, max_depth=max_depth)
        t_len, n_len, _ = panel.shape
        if t_len == 0 or n_len == 0:
            return np.zeros((t_len, n_len), dtype=np.float64), audit

        rng = np.random.default_rng(seed) if seed is not None else self.rng
        perm = rng.permutation(n_len)
        perm_tensor = self._build_masked_tensor(panel, feature_mode)[:, perm, :]

        sandbox_input: Dict[str, Any] = {
            "tensor": perm_tensor,
            "t_index": np.broadcast_to(np.arange(t_len, dtype=np.float64)[:, None], (t_len, n_len)).copy(),
        }
        for idx, fname in enumerate(panel.feature_names):
            sandbox_input[fname] = perm_tensor[:, :, idx]

        perm_scores = np.asarray(fn(sandbox_input), dtype=np.float64)
        if perm_scores.shape != (t_len, n_len):
            raise ValueError(f"Policy output shape {perm_scores.shape} != expected {(t_len, n_len)}")

        raw_scores = perm_scores[:, np.argsort(perm)]
        lagged_elig = np.zeros_like(panel.buy_eligible, dtype=bool)
        if t_len > 1:
            lagged_elig[1:] = panel.buy_eligible[:-1]
        clean = np.where(lagged_elig & np.isfinite(raw_scores) & (raw_scores > 0.0), raw_scores, 0.0)
        row_sums = np.sum(clean, axis=1, keepdims=True)
        weights = np.where(row_sums > 0.0, clean / np.maximum(row_sums, 1e-12) * (1.0 - self.cash_buffer_rate), 0.0)
        # Panel rows are PIT for the execution session; the harness takes signal-indexed weights. CHANGED
        weights[:-1] = weights[1:]  # CHANGED
        weights[-1] = 0.0  # CHANGED
        return weights, audit


def _sizing_reference(quote: QuoteBar) -> Decimal:  # CHANGED
    ref = quote.ex_rights_ref_price
    return ref if ref is not None and ref > Decimal("0") else quote.prev_close


class TrackAAllocator:
    """Large-capital (100k..5M RMB) integer-lot allocator with sell-before-buy and participation cap."""

    def __init__(
        self,
        *,
        participation_cap: float = 0.01,
        cash_buffer_rate: float = 0.02,
        include_transfer_fee: bool = False,
        no_trade_buffer: float = TRACK_A_NO_TRADE_BUFFER,
    ) -> None:
        self.participation_cap = float(participation_cap)
        self.cash_buffer_rate = float(cash_buffer_rate)
        self.include_transfer_fee = bool(include_transfer_fee)
        # Symmetric no-trade band: |target weight - current weight| <= band skips the churn
        # (fees + slippage) instead of trading a rounding-level drift.
        self.no_trade_buffer = max(0.0, float(no_trade_buffer))

    def _drift_within_buffer(self, cur_w: float, tgt_w: float) -> bool:
        return self.no_trade_buffer > 0.0 and tgt_w > 0.0 and abs(float(cur_w) - float(tgt_w)) <= self.no_trade_buffer

    def _compute_sell_qty(
        self, sellable_qty: int, total_qty: int, tgt_w: float, ref_px: Decimal, total_equity: Decimal  # CHANGED
    ) -> int:
        if tgt_w <= 0.0:
            return sellable_qty
        tgt_shares = int((total_equity * to_decimal(tgt_w) / ref_px / Decimal("100")).to_integral_value(rounding=ROUND_DOWN)) * 100  # CHANGED
        excess = total_qty - tgt_shares
        return min(sellable_qty, (excess // 100) * 100) if excess >= 100 else 0

    def build_sell_orders(
        self,
        portfolio: PortfolioState,
        target_weights: Mapping[str, float],
        quotes: Mapping[str, QuoteBar],
        trade_date: str,
        total_equity: Decimal,
        next_order_id: int,
    ) -> Tuple[List[OrderRequest], int]:
        orders: List[OrderRequest] = []
        oid = next_order_id
        for sym, pos in sorted(portfolio.positions.items()):
            q = quotes.get(sym)
            if pos.sellable_qty <= 0 or q is None or q.is_suspended:  # CHANGED
                continue
            ref_px = _sizing_reference(q)  # CHANGED
            if ref_px <= Decimal("0"):  # CHANGED
                continue
            tgt_w = float(target_weights.get(sym, 0.0))
            cur_w = (float(pos.total_qty) * float(ref_px) / float(total_equity)) if total_equity > 0 else 0.0
            if self._drift_within_buffer(cur_w, tgt_w):
                continue
            sell_qty = self._compute_sell_qty(
                pos.sellable_qty, pos.total_qty, tgt_w, ref_px, total_equity  # CHANGED
            )
            if sell_qty > 0:
                orders.append(OrderRequest(oid, portfolio.bot_id, trade_date, sym, "SELL", "CLOSING_AUCTION", sell_qty))
                oid += 1
        return orders, oid

    def _fit_buy_qty(
        self, avail_cash: Decimal, est_px: Decimal, max_qty: int, trade_date: Optional[str] = None
    ) -> Tuple[int, Decimal]:
        qty = max_qty
        while qty >= 100:
            amt = q2(est_px * Decimal(qty))
            fee = calc_fee(amt, "BUY", include_transfer_fee=self.include_transfer_fee, trade_date=trade_date)
            if amt + fee <= avail_cash:
                return qty, q2(avail_cash - amt - fee)
            qty -= 100
        return 0, avail_cash

    def _target_add_qty(
        self, sym: str, tgt_w: float, q: QuoteBar, portfolio: PortfolioState, total_equity: Decimal, est_px: Decimal
    ) -> int:
        cur_qty = portfolio.positions[sym].total_qty if sym in portfolio.positions else 0
        tgt_shares = int((total_equity * to_decimal(tgt_w) / est_px / Decimal("100")).to_integral_value(rounding=ROUND_DOWN)) * 100
        add_qty = ((tgt_shares - cur_qty) // 100) * 100
        if add_qty >= 100 and self.participation_cap > 0 and q.adv_20d is not None and q.adv_20d > Decimal("0"):
            cap_shares = int((q.adv_20d * to_decimal(self.participation_cap) / est_px / Decimal("100")).to_integral_value(rounding=ROUND_DOWN)) * 100
            add_qty = min(add_qty, cap_shares)
        return add_qty

    def build_buy_orders(
        self,
        portfolio: PortfolioState,
        target_weights: Mapping[str, float],
        quotes: Mapping[str, QuoteBar],
        trade_date: str,
        total_equity: Decimal,
        next_order_id: int,
        *,
        slippage_rate: float = 0.0015,
    ) -> Tuple[List[OrderRequest], int]:
        orders: List[OrderRequest] = []
        oid, avail_cash = next_order_id, portfolio.cash_balance
        slip_dec = to_decimal(slippage_rate)
        ranked = sorted(((s, float(w)) for s, w in target_weights.items() if float(w) > 0.0), key=lambda kv: (-kv[1], kv[0]))

        for sym, tgt_w in ranked:
            order, avail_cash = self._plan_buy_order(
                sym, tgt_w, portfolio, quotes, trade_date, total_equity, oid, avail_cash, slip_dec,
            )
            if order is not None:
                orders.append(order)
                oid += 1
        return orders, oid

    def _plan_buy_order(
        self, sym: str, tgt_w: float, portfolio: PortfolioState, quotes: Mapping[str, QuoteBar],
        trade_date: str, total_equity: Decimal, oid: int, avail_cash: Decimal, slip_dec: Decimal,
    ) -> Tuple[Optional[OrderRequest], Decimal]:
        """Size one BUY candidate, honouring the no-trade band and the cash budget."""
        q = quotes.get(sym)
        if q is None or not q.in_universe or q.is_suspended:
            return None, avail_cash
        ref_px = _sizing_reference(q)
        if ref_px <= Decimal("0"):
            return None, avail_cash
        cur_qty = portfolio.positions[sym].total_qty if sym in portfolio.positions else 0
        cur_w = (float(cur_qty) * float(ref_px) / float(total_equity)) if total_equity > 0 else 0.0
        if self._drift_within_buffer(cur_w, tgt_w):
            return None, avail_cash
        est_px = q2(ref_px * (Decimal("1") + slip_dec))
        add_qty = self._target_add_qty(sym, tgt_w, q, portfolio, total_equity, est_px)
        fitted_qty, left_cash = self._fit_buy_qty(avail_cash, est_px, add_qty, trade_date)
        if fitted_qty < 100:
            return None, avail_cash
        order = OrderRequest(oid, portfolio.bot_id, trade_date, sym, "BUY", "CLOSING_AUCTION", fitted_qty)
        return order, left_cash


def evaluate_track_b_entry_gate(
    *,
    lcb_gross_h: float,
    buy_cost: float,
    sell_cost: float,
    c_uncert: float,
    horizon_h: int,
    sigma_daily: float,
    min_hurdle: float = TRACK_B_MIN_HURDLE,
) -> Tuple[bool, float]:
    """Check Track B entry hurdle: LCB(gross_H) > max(buy_cost + sell_cost + c_uncert + H*sigma_daily^2/2, 0.0205)."""
    vol_drag = 0.5 * float(max(1, int(horizon_h))) * (float(sigma_daily) ** 2)
    required = max(float(buy_cost) + float(sell_cost) + float(c_uncert) + vol_drag, float(min_hurdle))
    return (float(lcb_gross_h) > required), required


class TrackBAllocator:
    """3,000 RMB micro-capital allocator (0..1 slot, mirrors verified Track A incumbent only)."""

    def __init__(
        self,
        *,
        max_price_rmb: Decimal = TRACK_B_MAX_PRICE_RMB,
        min_hurdle: float = TRACK_B_MIN_HURDLE,
        include_transfer_fee: bool = False,
        exit_hysteresis_ratio: float = TRACK_B_EXIT_HYSTERESIS_RATIO,
    ) -> None:
        self.max_price_rmb = to_decimal(max_price_rmb)
        self.min_hurdle = float(min_hurdle)
        self.include_transfer_fee = bool(include_transfer_fee)
        self.exit_hysteresis_ratio = float(exit_hysteresis_ratio)

    def max_affordable_lots_at_limit(
        self, available_cash: Decimal, limit_up_price: Decimal, trade_date: Optional[str] = None,
    ) -> int:
        """Pack exact 100-share lots such that qty * limit_up_price + buy_fees <= available_cash."""
        if limit_up_price <= Decimal("0") or limit_up_price > self.max_price_rmb:
            return 0
        cash = to_decimal(available_cash)
        max_lots = int((cash / (limit_up_price * Decimal("100"))).to_integral_value(rounding=ROUND_DOWN))
        for lots in range(max_lots, 0, -1):
            qty = lots * 100
            amt = q2(limit_up_price * Decimal(qty))
            if amt + calc_fee(amt, "BUY", include_transfer_fee=self.include_transfer_fee, trade_date=trade_date) <= cash:
                return qty
        return 0

    @staticmethod
    def resolve_limit_up(sym: str, trade_date: str, q: QuoteBar) -> Optional[Decimal]:  # CHANGED
        ref = _sizing_reference(q)  # CHANGED
        if ref <= Decimal("0"):
            return None  # CHANGED
        ex, _ = parse_main_board_code(sym)
        up, _ = get_price_limits(ex, trade_date, ref, q.event_type, is_st=q.is_st, trading_day_index=q.trading_day_index)
        return up if up is not None else ref  # CHANGED

    @staticmethod
    def _is_sellable_quote(pos: Any, q: Optional[QuoteBar]) -> bool:
        return pos.total_qty > 0 and pos.sellable_qty > 0 and q is not None and not q.is_suspended

    @staticmethod
    def _is_alpha_allowed(
        is_alpha_incumbent: Optional[bool], track_a_verified: bool, is_passive_null: bool
    ) -> bool:
        """The passive_null benchmark invests unconditionally; other books need a verified alpha."""
        if is_passive_null:
            return True
        if is_alpha_incumbent is not None:
            return bool(is_alpha_incumbent)
        return bool(track_a_verified)

    @staticmethod
    def _rank_targets(target_weights: Mapping[str, float]) -> List[Tuple[str, float]]:
        """Single deterministic ranking shared by the sell and buy paths: (-weight, symbol).

        Equal-weight top candidates therefore resolve to the same symbol in both paths so the
        book never self-churns daily between them (Bug #5).
        """
        return sorted(
            ((str(s), float(w)) for s, w in target_weights.items() if float(w) > 0.0),
            key=lambda kv: (-kv[1], kv[0]),
        )

    def _should_exit_position(
        self, sym: str, top_sym: Optional[str], target_weights: Mapping[str, float], force_exit: bool,
    ) -> bool:
        """Exit rule with hysteresis: keep the slot while its target stays near the leader."""
        if force_exit:
            return True
        if sym == top_sym:
            return False
        top_w = float(target_weights.get(top_sym, 0.0)) if top_sym else 0.0
        cur_w = float(target_weights.get(sym, 0.0) or 0.0)
        return not (cur_w > 0.0 and top_w > 0.0 and cur_w >= self.exit_hysteresis_ratio * top_w)

    def build_sell_orders(
        self,
        portfolio: PortfolioState,
        target_weights: Mapping[str, float],
        quotes: Mapping[str, QuoteBar],
        trade_date: str,
        next_order_id: int,
        *,
        is_alpha_incumbent: Optional[bool] = None,
        track_a_verified: bool = True,
        is_passive_null: bool = False,
    ) -> Tuple[List[OrderRequest], int]:
        orders: List[OrderRequest] = []
        oid = next_order_id
        ranked_targets = self._rank_targets(target_weights)
        top_sym = ranked_targets[0][0] if ranked_targets else None
        force_exit = not self._is_alpha_allowed(is_alpha_incumbent, track_a_verified, is_passive_null)

        for sym, pos in sorted(portfolio.positions.items()):
            if not self._is_sellable_quote(pos, quotes.get(sym)):
                continue
            if self._should_exit_position(sym, top_sym, target_weights, force_exit):
                orders.append(OrderRequest(oid, portfolio.bot_id, trade_date, sym, "SELL", "CLOSING_AUCTION", pos.sellable_qty))
                oid += 1
        return orders, oid

    def evaluate_entry_hurdle(  # CHANGED
        self, lim_up: Decimal, qty: int, lcb_gross_h: Optional[float], c_uncert: float, horizon_h: int, sigma_daily: float,
        *, fill_px: Optional[Decimal] = None, trade_date: Optional[str] = None,
    ) -> Tuple[bool, float, str]:
        """Return the entry decision, required hurdle and rejection reason at the sizing price."""
        if lcb_gross_h is None or not math.isfinite(float(lcb_gross_h)):
            return False, self.min_hurdle, "MISSING_OR_NONFINITE_LCB_GROSS_H"
        if not (math.isfinite(float(c_uncert)) and math.isfinite(float(sigma_daily)) and int(horizon_h) >= 1):
            return False, self.min_hurdle, "INVALID_ENTRY_GATE_INPUTS"
        # Fee ratios must come from the actual expected fill notional (a limit-up-sized
        # notional understates the 5 RMB minimum commission drag on a 3,000 RMB book).
        ref_px = to_decimal(fill_px) if fill_px is not None and to_decimal(fill_px) > Decimal("0") else to_decimal(lim_up)
        notional = q2(ref_px * Decimal(qty))
        if notional <= Decimal("0"):
            return False, self.min_hurdle, "INVALID_ENTRY_GATE_INPUTS"
        buy_cost = float(calc_fee(notional, "BUY", include_transfer_fee=self.include_transfer_fee, trade_date=trade_date) / notional)
        sell_cost = float(calc_fee(notional, "SELL", include_transfer_fee=self.include_transfer_fee, trade_date=trade_date) / notional)
        passed, hurdle = evaluate_track_b_entry_gate(
            lcb_gross_h=float(lcb_gross_h), buy_cost=buy_cost, sell_cost=sell_cost,
            c_uncert=c_uncert, horizon_h=horizon_h, sigma_daily=sigma_daily, min_hurdle=self.min_hurdle,
        )
        return passed, hurdle, ("" if passed else f"ENTRY_HURDLE_NOT_MET:{float(lcb_gross_h):.4f}<={hurdle:.4f}")  # CHANGED

    def _candidate_buy_qty(
        self, sym: str, q: Optional[QuoteBar], trade_date: str, cash_balance: Decimal
    ) -> Tuple[int, Optional[Decimal], Optional[str]]:
        if q is None or not q.in_universe or q.is_suspended:  # CHANGED
            return 0, None, None
        lim_up = self.resolve_limit_up(sym, trade_date, q)  # CHANGED
        if lim_up is None:
            return 0, None, None
        if lim_up > self.max_price_rmb:
            return 0, None, f"TRACK_B_PRICE_CAP_EXCEEDED:{sym}:{lim_up}>{self.max_price_rmb}"
        qty = self.max_affordable_lots_at_limit(cash_balance, lim_up, trade_date=trade_date)
        if qty < 100:
            return 0, None, f"TRACK_B_LOT_AFFORDABILITY_FAILED:{sym}:{lim_up}"
        return qty, lim_up, None

    def _try_build_for_symbol(
        self,
        sym: str,
        portfolio: PortfolioState,
        quotes: Mapping[str, QuoteBar],
        trade_date: str,
        next_order_id: int,
        lcb_gross_h: Optional[float],
        c_uncert: float,
        horizon_h: int,
        sigma_daily: float,
        *,
        skip_entry_hurdle: bool = False,
    ) -> Tuple[Optional[OrderRequest], Optional[str]]:
        qty, lim_up, cap_err = self._candidate_buy_qty(sym, quotes.get(sym), trade_date, portfolio.cash_balance)
        if qty < 100 or lim_up is None:
            return None, cap_err
        if not skip_entry_hurdle:
            q = quotes.get(sym)
            fill_px = _sizing_reference(q) if q is not None else None
            ok, _, reason = self.evaluate_entry_hurdle(  # CHANGED
                lim_up, qty, lcb_gross_h, c_uncert, horizon_h, sigma_daily,
                fill_px=fill_px, trade_date=trade_date,
            )
            if not ok:
                return None, reason
        return OrderRequest(next_order_id, portfolio.bot_id, trade_date, sym, "BUY", "CLOSING_AUCTION", qty), ""

    def build_buy_order(
        self,
        portfolio: PortfolioState,
        target_weights: Mapping[str, float],
        quotes: Mapping[str, QuoteBar],
        trade_date: str,
        next_order_id: int,
        *,
        is_alpha_incumbent: Optional[bool] = None,
        track_a_verified: bool = True,
        is_passive_null: bool = False,
        lcb_gross_h: Optional[float] = None,
        c_uncert: float = 0.005,
        horizon_h: int = 5,
        sigma_daily: float = 0.02,
    ) -> Tuple[Optional[OrderRequest], int, str]:
        """Select at most 1 affordable slot; stays 100% cash unless verified alpha incumbent & finite LCB(gross_H)."""
        if not self._is_alpha_allowed(is_alpha_incumbent, track_a_verified, is_passive_null):
            return None, next_order_id, "TRACK_B_100PCT_CASH_NO_ALPHA_INCUMBENT"
        if any(p.total_qty > 0 for p in portfolio.positions.values()):
            return None, next_order_id, "MAX_SLOT_1_OCCUPIED"

        ranked = self._rank_targets(target_weights)
        infeas_reasons: List[str] = []
        for sym, _ in ranked:
            ord_req, err = self._try_build_for_symbol(
                sym, portfolio, quotes, trade_date, next_order_id,
                lcb_gross_h, c_uncert, horizon_h, sigma_daily,
                # The passive_null benchmark is a hurdle-free benchmark, not an alpha entry.
                skip_entry_hurdle=bool(is_passive_null),
            )
            if ord_req is not None:
                return ord_req, next_order_id + 1, ""
            if err is not None:
                if err.startswith(("TRACK_B_PRICE_CAP_EXCEEDED:", "TRACK_B_LOT_AFFORDABILITY_FAILED:")):
                    infeas_reasons.append(err)
                    continue
                return None, next_order_id, err
        if infeas_reasons:
            return None, next_order_id, f"NO_AFFORDABLE_ELIGIBLE_CANDIDATE:{';'.join(infeas_reasons[:3])}"
        return None, next_order_id, "NO_AFFORDABLE_ELIGIBLE_CANDIDATE"


@dataclass
class BacktestResult:
    """Outputs from running target weights through pure market-physics try_match/apply_fill."""

    scenario_name: str
    trade_dates: Tuple[str, ...]
    nav_series: np.ndarray
    daily_returns: np.ndarray
    total_fees: Decimal
    total_dividend_tax: Decimal
    decisions: List[MatchDecision] = field(default_factory=list)
    constraint_violations: List[str] = field(default_factory=list)
    track_b_reject_reasons: List[str] = field(default_factory=list)


class BacktestHarness:
    """Executes target weights through tapelock.engine.try_match + apply_fill with exact market physics."""

    def __init__(
        self,
        *,
        initial_cash: Decimal = Decimal("1000000.00"),
        include_transfer_fee: bool = False,
        bot_id: str = "sandbox_sim",
    ) -> None:
        self.initial_cash = to_decimal(initial_cash)
        self.include_transfer_fee = bool(include_transfer_fee)
        self.bot_id = bot_id

    @staticmethod
    def _opt_pos_dec(val: float, fallback: Decimal = Decimal("0.00")) -> Decimal:
        return q2(val) if np.isfinite(val) and val > 0 else fallback

    @staticmethod
    def _pos_or_none(dec: Decimal) -> Optional[Decimal]:
        return dec if dec > Decimal("0") else None

    def _build_single_quote(self, panel: AnonymizedPanel, t: int, j: int, dt: str) -> Tuple[str, QuoteBar, Optional[Decimal]]:
        sym = panel.codes[j]
        c_dec = self._opt_pos_dec(panel.close_prices[t, j])
        susp = bool(panel.is_suspended[t, j]) or c_dec <= Decimal("0")  # CHANGED
        o_dec = self._opt_pos_dec(panel.open_prices[t, j], c_dec)
        h_dec = self._opt_pos_dec(panel.high_prices[t, j], c_dec)
        l_dec = self._opt_pos_dec(panel.low_prices[t, j], c_dec)
        prior_close = self._opt_pos_dec(panel.close_prices[t - 1, j]) if t > 0 else Decimal("0.00")  # CHANGED
        p_dec = self._opt_pos_dec(panel.preclose_prices[t, j], prior_close)  # CHANGED
        ex_dec = self._opt_pos_dec(panel.ex_rights_ref_prices[t, j], p_dec)
        # Execution-day quotes must not peek at same-day eligibility/liquidity (A-P1-2).
        lag = t - 1 if t > 0 else t
        adv_val, amt_val = float(panel.median_amount_20d[lag, j]), float(panel.amounts[t, j])
        day_raw = float(panel.trading_day_index[t, j])

        qb = QuoteBar(
            symbol=sym, trade_date=dt, open=o_dec, price=c_dec, prev_close=p_dec,
            high=self._pos_or_none(h_dec), low=self._pos_or_none(l_dec),
            close=self._pos_or_none(c_dec), ex_rights_ref_price=self._pos_or_none(ex_dec),
            amount=self._opt_pos_dec(amt_val) if amt_val > 0 else None,
            adv_20d=self._opt_pos_dec(adv_val) if adv_val > 0 else None,
            is_suspended=susp, is_st=bool(panel.is_st[t, j]), is_closing_auction=True,
            trading_day_index=int(day_raw) if day_raw > 0 else None, in_universe=bool(panel.buy_eligible[lag, j]),
        )
        valid_close = c_dec if (not susp and c_dec > Decimal("0")) else None
        return sym, qb, valid_close

    def _build_quotes_for_day(self, panel: AnonymizedPanel, t: int, dt: str) -> Tuple[Dict[str, QuoteBar], Dict[str, Decimal]]:
        quotes: Dict[str, QuoteBar] = {}
        closes: Dict[str, Decimal] = {}
        for j in range(len(panel.codes)):
            sym, qb, valid_close = self._build_single_quote(panel, t, j, dt)
            quotes[sym] = qb
            if valid_close is not None:
                closes[sym] = valid_close
        return quotes, closes

    def _execute_orders(
        self,
        orders: Sequence[OrderRequest],
        quotes: Mapping[str, QuoteBar],
        portfolio: PortfolioState,
        dt: str,
        participation_cap: float,
        slippage_rate: float,
        decisions: List[MatchDecision],
        *, single_slot: bool = False,  # CHANGED
    ) -> PortfolioState:
        current = portfolio
        for ord_req in orders:
            if single_slot and ord_req.side == "BUY" and any(p.total_qty > 0 for p in current.positions.values()):  # CHANGED
                decisions.append(MatchDecision(
                    ord_req.order_id, ord_req.bot_id, ord_req.symbol, ord_req.side, "REJECTED",
                    reject_reason="MAX_SLOT_1_OCCUPIED", slippage_rate=to_decimal(slippage_rate),
                ))
                continue
            dec = try_match(
                ord_req, quotes[ord_req.symbol], current,
                participation_cap=participation_cap, slippage_rate=slippage_rate,
                include_transfer_fee=self.include_transfer_fee,
            )
            decisions.append(dec)
            if dec.status == "FILLED":
                current = apply_fill(current, dec, dt)
        return current

    @staticmethod
    def _shift_target_weights(target_weights: np.ndarray, execution_lag: int) -> np.ndarray:
        if int(execution_lag) < 1:
            raise ValueError(f"execution_lag must be >= 1 to prevent same-bar close lookahead, got {execution_lag}")
        shifted = np.zeros_like(target_weights, dtype=np.float64)
        lag = int(execution_lag)
        if target_weights.shape[0] > lag:
            shifted[lag:] = target_weights[:-lag]
        return shifted

    def _project_portfolio_after_sells(  # CHANGED
        self, portfolio: PortfolioState, sells: Sequence[OrderRequest],
        quotes: Mapping[str, QuoteBar], slippage_rate: float,
    ) -> PortfolioState:
        cash = portfolio.cash_balance
        positions = portfolio.positions.copy()
        sell_factor = Decimal("1") - to_decimal(slippage_rate)
        for order in sells:
            price = q2(_sizing_reference(quotes[order.symbol]) * sell_factor)
            pos = positions[order.symbol]
            if price > Decimal("0"):
                notional = q2(price * Decimal(order.qty))
                fee = calc_fee(notional, "SELL", include_transfer_fee=self.include_transfer_fee, trade_date=order.trade_date)
                # Reserve for intraday drift between the sizing reference and the auction print,
                # and deduct the FIFO dividend tax that the sell fill will withhold.
                drift_reserve = q2(notional * to_decimal(SELL_PROCEEDS_DRIFT_RESERVE_RATE))
                div_tax = _estimate_sell_dividend_tax(pos, order.qty, order.trade_date)
                cash += q2(notional - fee - drift_reserve - div_tax)
            if pos.total_qty == order.qty:
                del positions[order.symbol]
            else:
                positions[order.symbol] = replace(
                    pos, total_qty=pos.total_qty - order.qty, sellable_qty=pos.sellable_qty - order.qty,
                )
        return replace(portfolio, cash_balance=cash, positions=positions)

    def _build_sizing_quote(  # CHANGED
        self, panel: AnonymizedPanel, t: int, j: int, dt: str, stale_close: Decimal,
    ) -> QuoteBar:
        prev_close = self._opt_pos_dec(panel.preclose_prices[t, j], stale_close)
        ref = self._opt_pos_dec(panel.ex_rights_ref_prices[t, j], prev_close)
        listed_days = panel.trading_day_index[t - 1, j]
        return QuoteBar(
            symbol=panel.codes[j], trade_date=dt, open=ref, price=ref, prev_close=prev_close,
            ex_rights_ref_price=self._pos_or_none(ref),
            adv_20d=self._pos_or_none(self._opt_pos_dec(panel.median_amount_20d[t - 1, j])),
            is_suspended=bool(panel.is_suspended[t - 1, j]), is_st=bool(panel.is_st[t - 1, j]),
            in_universe=bool(panel.buy_eligible[t - 1, j]),
            trading_day_index=int(listed_days) + 1 if np.isfinite(listed_days) and listed_days > 0 else None,
        )

    def _build_sizing_inputs(  # CHANGED
        self, panel: AnonymizedPanel, t: int, dt: str,
        portfolio: PortfolioState, last_known_closes: Dict[str, Decimal],
    ) -> Tuple[Dict[str, QuoteBar], Decimal]:
        if t == 0:
            return {}, portfolio.cash_balance
        sizing_quotes = {
            sym: self._build_sizing_quote(panel, t, j, dt, last_known_closes.get(sym, Decimal("0")))
            for j, sym in enumerate(panel.codes)
        }
        refs = {sym: ref for sym, quote in sizing_quotes.items() if (ref := _sizing_reference(quote)) > Decimal("0")}
        nav = settle_eod_nav(portfolio, dt, refs, stale_close_prices=last_known_closes, allow_missing=True)
        equity = nav.total_equity if nav.total_equity is not None else portfolio.cash_balance
        return sizing_quotes, equity

    def _step_day(
        self,
        panel: AnonymizedPanel, t: int, dt: str,  # CHANGED
        w_map: Mapping[str, float],
        portfolio: PortfolioState, last_known_closes: Dict[str, Decimal],  # CHANGED
        allocator_a: TrackAAllocator, allocator_b: TrackBAllocator,  # CHANGED
        next_oid: int,
        participation_cap: float, slippage_rate: float,  # CHANGED
        track_mode: str, is_alpha_incumbent: Optional[bool],  # CHANGED
        track_a_verified: bool, is_passive_null: bool,  # CHANGED
        lcb_gross_h: Optional[float],
        c_uncert: float, horizon_h: int, sigma_daily: float,  # CHANGED
        decisions: List[MatchDecision],
        violations: List[str],
        track_b_rejects: Optional[List[str]] = None,
    ) -> Tuple[PortfolioState, int, Optional[Decimal]]:
        portfolio = unlock_t1_positions(portfolio, dt)
        sizing_quotes, cur_eq = self._build_sizing_inputs(panel, t, dt, portfolio, last_known_closes)  # CHANGED
        single_slot = track_mode.upper() == "B"  # CHANGED
        if single_slot:  # CHANGED
            sells, next_oid = allocator_b.build_sell_orders(
                portfolio, w_map, sizing_quotes, dt, next_oid,  # CHANGED
                is_alpha_incumbent=is_alpha_incumbent, track_a_verified=track_a_verified, is_passive_null=is_passive_null,
            )
        else:
            sells, next_oid = allocator_a.build_sell_orders(portfolio, w_map, sizing_quotes, dt, cur_eq, next_oid)  # CHANGED
        sizing_portfolio = self._project_portfolio_after_sells(portfolio, sells, sizing_quotes, slippage_rate)  # CHANGED
        if single_slot:  # CHANGED
            b_ord, next_oid, b_reason = allocator_b.build_buy_order(
                sizing_portfolio, w_map, sizing_quotes, dt, next_oid,  # CHANGED
                is_alpha_incumbent=is_alpha_incumbent, track_a_verified=track_a_verified,
                is_passive_null=is_passive_null, lcb_gross_h=lcb_gross_h,
                c_uncert=c_uncert, horizon_h=horizon_h, sigma_daily=sigma_daily,
            )
            if b_ord is None and track_b_rejects is not None and b_reason:
                if any(
                    tok in b_reason
                    for tok in ("TRACK_B_PRICE_CAP_EXCEEDED:", "TRACK_B_LOT_AFFORDABILITY_FAILED:", "ENTRY_HURDLE_NOT_MET:")
                ):
                    track_b_rejects.append(f"{dt}:{b_reason}")
            buys = [b_ord] if b_ord is not None else []
        else:
            buys, next_oid = allocator_a.build_buy_orders(
                sizing_portfolio, w_map, sizing_quotes, dt, cur_eq, next_oid, slippage_rate=slippage_rate  # CHANGED
            )
        quotes, closes = self._build_quotes_for_day(panel, t, dt)  # CHANGED
        portfolio = self._execute_orders(sells, quotes, portfolio, dt, participation_cap, slippage_rate, decisions)  # CHANGED
        portfolio = self._execute_orders(
            buys, quotes, portfolio, dt, participation_cap, slippage_rate, decisions, single_slot=single_slot,  # CHANGED
        )
        if portfolio.cash_balance < Decimal("0"):
            violations.append(f"Negative cash balance on {dt}: {portfolio.cash_balance}")
        last_known_closes.update(closes)  # CHANGED
        eod = settle_eod_nav(portfolio, dt, closes, stale_close_prices=last_known_closes, allow_missing=True)
        return portfolio, next_oid, eod.total_equity

    @staticmethod
    def _apply_day_corp_actions(
        portfolio: PortfolioState,
        corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]],
        dt: str,
    ) -> PortfolioState:
        actions = (corp_actions_by_date or {}).get(dt) or ()
        for sym, act in actions:
            portfolio = apply_corporate_action_to_portfolio(portfolio, sym, act, dt)
        return portfolio

    @staticmethod
    def _weights_map(codes: Sequence[str], row: np.ndarray) -> Dict[str, float]:
        return {codes[j]: float(row[j]) for j in range(len(codes)) if row[j] > 0.0}

    def _resolve_auto_lcb(
        self, panel: AnonymizedPanel, exec_weights: np.ndarray, *, track_mode: str,
        auto: bool, explicit_lcb: Optional[float], horizon_h: int,
    ) -> Optional[np.ndarray]:
        """Compute the causal Track B LCB series only when no explicit value was supplied."""
        if not auto or explicit_lcb is not None:
            return None
        if str(track_mode).upper() != "B":
            return None
        return self.causal_lcb_gross_h_series(panel, exec_weights, horizon_h=horizon_h)

    @classmethod
    def lcb_gross_h_from_signal_weights(
        cls, panel: AnonymizedPanel, signal_weights: np.ndarray, *,
        horizon_h: int = 5, window: int = 60, z: float = 1.645, min_obs: int = 20,
    ) -> np.ndarray:
        """Causal LCB(gross_H) series from run_policy signal-indexed weights (execution_lag=1).

        run_policy already shifts rows so `signal_weights[t]` is the weight traded on session t;
        shifting once more puts them on the established-holding timeline the series expects.
        """
        exec_weights = cls._shift_target_weights(signal_weights, 1)
        return cls.causal_lcb_gross_h_series(
            panel, exec_weights, horizon_h=horizon_h, window=window, z=z, min_obs=min_obs,
        )

    @staticmethod
    def causal_lcb_gross_h_series(
        panel: AnonymizedPanel,
        exec_weights: np.ndarray,
        *,
        horizon_h: int = 5,
        window: int = 60,
        z: float = 1.645,
        min_obs: int = 20,
    ) -> np.ndarray:
        """Per-session causal LCB(gross_H) from trailing realised book returns (data <= t-1).

        Row t uses only sessions [0, t-1], so it is a legitimate decision-time estimate and can
        feed the Track B entry hurdle without lookahead.
        """
        t_len = len(panel.trade_dates)
        close = np.nan_to_num(np.asarray(panel.close_prices, dtype=np.float64), nan=0.0)
        prev = np.nan_to_num(np.asarray(panel.preclose_prices, dtype=np.float64), nan=0.0)
        valid = (close > 0.0) & (prev > 0.0)
        rets = np.where(valid, close / np.where(prev > 0.0, prev, 1.0) - 1.0, 0.0)
        weights = np.nan_to_num(np.asarray(exec_weights, dtype=np.float64), nan=0.0)
        # exec_weights[t] is established at day-t's closing auction, so the book that earns
        # day-t's return is yesterday's holding: exec_weights[t-1] * rets[t] (never same-day).
        daily_book = np.zeros(t_len, dtype=np.float64)
        if t_len > 1:
            daily_book[1:] = (weights[:-1] * rets[1:]).sum(axis=1)
        out = np.zeros(t_len, dtype=np.float64)  # 0.0 = fail-closed for the hurdle gate
        for t in range(t_len):
            hist = daily_book[max(0, t - int(window)):t]
            if hist.size < max(2, int(min_obs)):
                continue
            mu, sd = float(np.mean(hist)), float(np.std(hist, ddof=1))
            se = sd / math.sqrt(float(hist.size))
            out[t] = max(0.0, float(horizon_h) * (mu - float(z) * se))
        return out

    def run(
        self,
        panel: AnonymizedPanel,
        target_weights: np.ndarray,
        *,
        participation_cap: float = 0.01,
        slippage_rate: float = 0.0015,
        scenario_name: str = "default",
        corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]] = None,
        track_mode: str = "A",
        is_alpha_incumbent: Optional[bool] = None,
        track_a_verified: bool = True,
        is_passive_null: bool = False,
        lcb_gross_h: Optional[float] = None,
        auto_lcb_gross_h: bool = False,
        c_uncert: float = 0.005,
        horizon_h: int = 5,
        sigma_daily: float = 0.02,
        execution_lag: int = 1,
    ) -> BacktestResult:
        t_len, n_len, _ = panel.shape
        if target_weights.shape != (t_len, n_len):
            raise ValueError(f"target_weights shape {target_weights.shape} != {(t_len, n_len)}")

        exec_weights = self._shift_target_weights(target_weights, execution_lag)
        portfolio = PortfolioState(self.bot_id, self.initial_cash, self.initial_cash)
        alloc_a = TrackAAllocator(participation_cap=participation_cap, include_transfer_fee=self.include_transfer_fee)
        alloc_b = TrackBAllocator(include_transfer_fee=self.include_transfer_fee)
        navs, rets = np.zeros(t_len, dtype=np.float64), np.zeros(t_len, dtype=np.float64)
        last_closes: Dict[str, Decimal] = {}
        decisions: List[MatchDecision] = []
        violations: List[str] = []
        track_b_rejects: List[str] = []
        next_oid, prev_eq = 1, float(self.initial_cash)
        auto_lcb = self._resolve_auto_lcb(
            panel, exec_weights, track_mode=track_mode, auto=auto_lcb_gross_h,
            explicit_lcb=lcb_gross_h, horizon_h=horizon_h,
        )

        for t, dt in enumerate(panel.trade_dates):
            portfolio = self._apply_day_corp_actions(portfolio, corp_actions_by_date, dt)
            w_map = self._weights_map(panel.codes, exec_weights[t])
            day_lcb = float(auto_lcb[t]) if auto_lcb is not None else lcb_gross_h
            portfolio, next_oid, eod_eq = self._step_day(
                panel, t, dt, w_map, portfolio, last_closes, alloc_a, alloc_b,
                next_oid, participation_cap, slippage_rate, track_mode, is_alpha_incumbent,
                track_a_verified, is_passive_null, day_lcb, c_uncert, horizon_h, sigma_daily,
                decisions, violations, track_b_rejects=track_b_rejects,
            )
            eq_val = float(eod_eq) if eod_eq is not None else prev_eq
            navs[t], rets[t] = eq_val, (eq_val / prev_eq - 1.0) if prev_eq > 0.0 else 0.0
            prev_eq = eq_val

        return BacktestResult(
            scenario_name=scenario_name, trade_dates=panel.trade_dates, nav_series=navs,
            daily_returns=rets, total_fees=portfolio.total_fees,
            total_dividend_tax=portfolio.total_dividend_tax, decisions=decisions,
            constraint_violations=violations, track_b_reject_reasons=track_b_rejects,
        )

    def run_stress_grid(
        self,
        panel: AnonymizedPanel,
        target_weights: np.ndarray,
        *,
        scenarios: Sequence[Tuple[str, float, float]] = DEFAULT_STRESS_SCENARIOS,
        corp_actions_by_date: Optional[Mapping[str, Sequence[Tuple[str, CorporateAction]]]] = None,
        track_mode: str = "A",
        is_alpha_incumbent: Optional[bool] = None,
        track_a_verified: bool = True,
        is_passive_null: bool = False,
        lcb_gross_h: Optional[float] = None,
        auto_lcb_gross_h: bool = False,
        c_uncert: float = 0.005,
        horizon_h: int = 5,
        sigma_daily: float = 0.02,
        execution_lag: int = 1,
    ) -> Dict[str, BacktestResult]:
        """Run identical target weights across all participation-cap & slippage stress scenarios."""
        return {
            name: self.run(
                panel, target_weights, participation_cap=cap, slippage_rate=slip,
                scenario_name=name, corp_actions_by_date=corp_actions_by_date,
                track_mode=track_mode, is_alpha_incumbent=is_alpha_incumbent,
                track_a_verified=track_a_verified, is_passive_null=is_passive_null,
                lcb_gross_h=lcb_gross_h, auto_lcb_gross_h=auto_lcb_gross_h,
                c_uncert=c_uncert, horizon_h=horizon_h,
                sigma_daily=sigma_daily, execution_lag=execution_lag,
            )
            for name, cap, slip in scenarios
        }


def check_prefix_causality(
    runner: AnonymizedPanelRunner,
    source_code: str,
    panel: AnonymizedPanel,
    *,
    feature_mode: str = "combined",
    seed: int = 42,
    atol: float = 1e-9,
) -> Tuple[bool, List[str]]:
    """Verify policy weights on a prefix [0..k-1] are invariant to future rows [k..T-1]."""
    t_len = len(panel.trade_dates)
    if t_len < 4:
        return True, []
    prefix_len = max(3, t_len // 2)
    w_full, _ = runner.run_policy(source_code, panel, feature_mode=feature_mode, seed=seed)
    w_pref, _ = runner.run_policy(source_code, slice_panel(panel, 0, prefix_len), feature_mode=feature_mode, seed=seed)
    if not np.allclose(w_pref[:-1], w_full[: prefix_len - 1], atol=atol, rtol=1e-7):
        max_diff = float(np.max(np.abs(w_pref[:-1] - w_full[: prefix_len - 1])))
        return False, [f"PREFIX_CAUSALITY_VIOLATION:max_diff={max_diff:.3e}"]
    return True, []


def check_asset_permutation_invariance(
    runner: AnonymizedPanelRunner,
    source_code: str,
    panel: AnonymizedPanel,
    *,
    feature_mode: str = "combined",
    seeds: Sequence[int] = (101, 202),
    atol: float = 1e-9,
) -> Tuple[bool, List[str]]:
    """Verify policy weights are invariant to random cross-sectional asset ordering."""
    if len(panel.trade_dates) == 0 or len(panel.codes) <= 1 or len(seeds) < 2:
        return True, []
    ref_w, _ = runner.run_policy(source_code, panel, feature_mode=feature_mode, seed=int(seeds[0]))
    for s in seeds[1:]:
        w_perm, _ = runner.run_policy(source_code, panel, feature_mode=feature_mode, seed=int(s))
        if not np.allclose(w_perm, ref_w, atol=atol, rtol=1e-7):
            max_diff = float(np.max(np.abs(w_perm - ref_w)))
            return False, [f"ASSET_PERMUTATION_VIOLATION:seed={s},max_diff={max_diff:.3e}"]
    return True, []


def run_regime_stress_replays(
    runner: AnonymizedPanelRunner,
    panel: AnonymizedPanel,
    source_code: str,
    *,
    feature_mode: str = "combined",
    track_mode: str = "A",
    arena_capital: Optional[Decimal] = None,
    scenarios: Sequence[Tuple[str, float, float]] = DEFAULT_STRESS_SCENARIOS[:1],
    regime_windows: Sequence[Tuple[str, str, str]] = DEFAULT_REGIME_WINDOWS,
    min_window_days: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Run development-only multi-regime stress replays on matching date windows inside eval panel."""
    dates = panel.trade_dates
    if not dates:
        return {}
    cap = default_capital_for_track(track_mode, arena_capital)
    bt = BacktestHarness(initial_cash=cap)
    out: Dict[str, Dict[str, Any]] = {}
    for name, start_dt, end_dt in regime_windows:
        idxs = [i for i, dt in enumerate(dates) if start_dt <= dt <= end_dt]
        if len(idxs) < int(min_window_days):
            continue
        sub = slice_panel(panel, idxs[0], idxs[-1] + 1)
        w, _ = runner.run_policy(source_code, sub, feature_mode=feature_mode, seed=seed)
        grid = bt.run_stress_grid(sub, w, scenarios=scenarios, track_mode=track_mode)
        first_k = sorted(grid.keys())[0]
        res = grid[first_k]
        cum_ret = float(res.nav_series[-1] / float(cap) - 1.0) if len(res.nav_series) else 0.0
        out[name] = {
            "start_date": sub.trade_dates[0],
            "end_date": sub.trade_dates[-1],
            "days": len(sub.trade_dates),
            "cum_return": cum_ret,
            "mean_daily_return": float(np.mean(res.daily_returns)) if len(res.daily_returns) else 0.0,
            "total_fees": float(res.total_fees),
            "constraint_violations": list(res.constraint_violations),
        }
    return out
