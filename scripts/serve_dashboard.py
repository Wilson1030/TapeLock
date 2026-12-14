"""Lightweight stdlib read-only HTTP server for the TapeLock Apple-HIG Dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from tapelock.dashboard import (
    DashboardConfig,
    make_dashboard_handler as make_handler,
    serve_dashboard,
    validate_loopback_host,
)
from tapelock.lake import DEFAULT_LAKE_DIR

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8780
DEFAULT_SHADOW_DB = Path(r"D:\Orca\tapelock\data\shadow.db")
DEFAULT_LEDGER_DB = Path(r"D:\Orca\tapelock\data\trial_ledger.db")

__all__ = [
    "DashboardConfig",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_SHADOW_DB",
    "DEFAULT_LEDGER_DB",
    "make_handler",
    "serve_dashboard",
    "validate_loopback_host",
    "parse_args",
    "main",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the read-only TapeLock Liquid Glass dashboard.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--shadow-db", type=Path, default=DEFAULT_SHADOW_DB)
    parser.add_argument("--ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    parser.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    parser.add_argument("--intel-db", type=Path, default=None)
    parser.add_argument("--preview-json", type=Path, default=None)
    parser.add_argument("--card-json", type=Path, default=None)
    parser.add_argument("--trade-date", type=str, default=None)
    args = parser.parse_args(argv)
    try:
        args.host = validate_loopback_host(args.host)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        serve_dashboard(
            host=args.host,
            port=args.port,
            shadow_db=args.shadow_db,
            ledger_db=args.ledger_db,
            lake_dir=args.lake_dir,
            intel_db=args.intel_db,
            preview_json=args.preview_json,
            card_json=args.card_json,
            trade_date=args.trade_date,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
