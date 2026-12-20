"""Load PIT corporate actions from the DuckDB/Parquet lake for settlement and backtests."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from tapelock.corp_actions import CorporateAction
from tapelock.rules import normalize_date_str, normalize_main_board_symbol

_CORP_COLUMNS = (
    "code", "ex_date", "exchange",
    "cash_div_per_share", "bonus_shares_per_share", "transfer_shares_per_share",
)


def _lake_source(con: Any, lake_path: Path, name: str, tables: set[str]) -> Optional[str]:
    def _q(p: Path) -> str:
        return p.resolve().as_posix().replace("'", "''")

    if name in tables:
        return name
    part_dir = lake_path / name
    if part_dir.exists() and list(part_dir.glob("year=*/*.parquet")):
        return f"read_parquet('{_q(part_dir / 'year=*' / '*.parquet')}', hive_partitioning=true)"
    flat = lake_path / f"{name}.parquet"
    if flat.exists():
        return f"read_parquet('{_q(flat)}')"
    return None


def _resolve_exchange(raw_ex: Any, symbol: str) -> str:
    ex = str(raw_ex or "").strip().lower()
    if ex in ("sh", "sz"):
        return ex
    return symbol.split(".", 1)[0]


def _to_decimal(raw: Any) -> Decimal:
    try:
        val = float(raw if raw is not None else 0.0)
    except (TypeError, ValueError):
        return Decimal("0.00")
    return Decimal(str(val)) if val > 0.0 else Decimal("0.00")


def _row_to_action(row: Sequence[Any]) -> Optional[Tuple[str, str, CorporateAction]]:
    """Map a fact_corp_actions row into (ex_date, canonical symbol, CorporateAction)."""
    try:
        symbol = normalize_main_board_symbol(str(row[0]))
    except ValueError:
        return None
    ex_date = str(row[1] or "").strip()
    if not ex_date:
        return None
    try:
        ex_date = normalize_date_str(ex_date)
    except ValueError:
        return None
    cash, bonus, transfer = (_to_decimal(row[i]) for i in (3, 4, 5))
    if cash <= 0 and bonus <= 0 and transfer <= 0:
        return None
    exchange = _resolve_exchange(row[2], symbol)
    try:
        action = CorporateAction(
            ex_date=ex_date, exchange=exchange, cash_div_per_share=cash,
            bonus_shares_per_share=bonus, transfer_shares_per_share=transfer, code=symbol,
        )
    except ValueError:
        return None
    return ex_date, symbol, action


def corp_actions_frame_to_by_date(
    rows: Sequence[Sequence[Any]],
) -> Dict[str, List[Tuple[str, CorporateAction]]]:
    """Group raw corp-action rows into {ex_date: [(symbol, CorporateAction), ...]}."""
    by_date: Dict[str, Dict[str, CorporateAction]] = {}
    for row in rows:
        parsed = _row_to_action(row)
        if parsed is None:
            continue
        ex_date, symbol, action = parsed
        by_date.setdefault(ex_date, {})[symbol] = action
    return {dt: sorted(sym_map.items()) for dt, sym_map in sorted(by_date.items())}


def _corp_action_where(
    dates: Optional[Sequence[str]], start_date: Optional[str], end_date: Optional[str],
) -> Tuple[str, List[Any]]:
    """Build the ex_date filter clause and parameters for the corp-action query."""
    clauses: List[str] = []
    params: List[Any] = []
    if dates:
        marks = ",".join("?" for _ in dates)
        clauses.append(f"LEFT(CAST(ex_date AS VARCHAR), 10) IN ({marks})")
        params.extend(normalize_date_str(d) for d in dates)
    if start_date:
        clauses.append("LEFT(CAST(ex_date AS VARCHAR), 10) >= ?")
        params.append(normalize_date_str(start_date))
    if end_date:
        clauses.append("LEFT(CAST(ex_date AS VARCHAR), 10) <= ?")
        params.append(normalize_date_str(end_date))
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), params


def _fetch_corp_rows(
    con: Any, src: str, cols: set[str],
    dates: Optional[Sequence[str]], start_date: Optional[str], end_date: Optional[str],
) -> List[Tuple[Any, ...]]:
    sel = ", ".join(c if c in cols else "CAST(NULL AS DOUBLE)" for c in _CORP_COLUMNS)
    where, params = _corp_action_where(dates, start_date, end_date)
    return con.execute(f"SELECT {sel} FROM {src}{where}", params).fetchall()


def load_corp_actions_by_date(
    lake_dir: Optional[Path],
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    dates: Optional[Sequence[str]] = None,
) -> Dict[str, List[Tuple[str, CorporateAction]]]:
    """Load fact_corp_actions from the lake and group by exact ex_date.

    Returns an empty mapping when the lake is unavailable or has no corp-action table,
    so callers can always treat missing data as "no corporate action today".
    """
    if lake_dir is None:
        return {}
    lake_path = Path(lake_dir)
    if not lake_path.exists():
        return {}
    try:
        import duckdb
    except Exception:  # pragma: no cover - duckdb is a hard dependency in production
        return {}

    duck_path = lake_path / "ashare_lake.duckdb"
    con = duckdb.connect(str(duck_path), read_only=True) if duck_path.exists() else duckdb.connect(":memory:")
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        src = _lake_source(con, lake_path, "fact_corp_actions", tables)
        if src is None:
            return {}
        cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
        rows = _fetch_corp_rows(con, src, cols, dates, start_date, end_date)
    except Exception:
        return {}
    finally:
        con.close()
    return corp_actions_frame_to_by_date(rows)


def corp_actions_for_date(
    lake_dir: Optional[Path], trade_date: str
) -> List[Tuple[str, CorporateAction]]:
    """Return [(symbol, CorporateAction), ...] for one exact ex-date."""
    dt = normalize_date_str(trade_date)
    return list(load_corp_actions_by_date(lake_dir, start_date=dt, end_date=dt).get(dt, []))


def apply_corp_actions_map_by_date(
    by_date: Mapping[str, Sequence[Tuple[str, CorporateAction]]],
    trade_dates: Sequence[str],
) -> Dict[str, List[Tuple[str, CorporateAction]]]:
    """Restrict a corp-action map to the (normalized) panel trading dates."""
    wanted = {normalize_date_str(d) for d in trade_dates}
    return {dt: list(items) for dt, items in by_date.items() if dt in wanted}
