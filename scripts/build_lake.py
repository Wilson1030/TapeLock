"""CLI entrypoint for building and updating the 1990-2026 TapeLock PIT lake."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

if __package__ in (None, ""):  # CHANGED
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tapelock.lake import BUILD_PHASES, DEFAULT_CNINFO_WORKERS, DEFAULT_LAKE_DIR, LakeManager  # CHANGED


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or update the TapeLock 1990-2026 free PIT historical lake."
    )
    mode_group = parser.add_mutually_exclusive_group()  # CHANGED
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Fast multi-era sample build (sh.600601, sz.000001, sh.600030, sz.000003, sh.600001).",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Full 1990-2026 Main Board backfill across all active & delisted instruments.",
    )
    mode_group.add_argument(
        "--daily",
        action="store_true",
        help="Incremental EOD append with row-count and Tencent spot-check validation.",
    )

    parser.add_argument(
        "--lake-dir",
        type=Path,
        default=DEFAULT_LAKE_DIR,
        help=f"Target lake directory (default: {DEFAULT_LAKE_DIR}).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional end date override (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore completed checkpoints and re-download all stages.",
    )
    parser.add_argument(
        "--cninfo-pages",
        type=int,
        default=None,
        help="Max CNINFO pages per symbol (default: 5 in --smoke, unlimited in --full).",
    )
    parser.add_argument(
        "--skip-cninfo",
        action="store_true",
        help="Skip CNINFO announcement stage.",
    )
    parser.add_argument("--phase", choices=BUILD_PHASES, default="full")  # CHANGED
    parser.add_argument("--cninfo-workers", type=int, default=DEFAULT_CNINFO_WORKERS, help="CNINFO HTTP workers (1 to 8).")  # CHANGED
    parser.add_argument("--baostock-workers", type=int, choices=range(1, 9), default=1, help="BaoStock core worker processes (default: 1).")  # CHANGED
    parser.add_argument("--only-daily", action="store_true", help="Build daily bars only, using any staged corporate actions.")  # CHANGED
    args = parser.parse_args(argv)  # CHANGED
    if args.daily and (args.only_daily or args.baostock_workers != 1):  # CHANGED
        parser.error("--only-daily and --baostock-workers apply to historical builds")  # CHANGED
    return args  # CHANGED


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    manager = LakeManager(lake_dir=args.lake_dir)

    if args.daily:  # CHANGED
        stats = manager.daily_update(end_date=args.end_date, cninfo_workers=args.cninfo_workers)
    else:
        stats = manager.build(
            mode="smoke" if args.smoke else "full",
            end_date=args.end_date,
            force=args.force,
            max_cninfo_pages=args.cninfo_pages,
            skip_cninfo=args.skip_cninfo,
            phase=args.phase,
            cninfo_workers=args.cninfo_workers,
            baostock_workers=args.baostock_workers,  # CHANGED
            only_daily=args.only_daily,  # CHANGED
        )

    print(json.dumps(stats.__dict__, indent=2, ensure_ascii=False))
    return int(args.daily and bool(stats.failed_tasks))  # CHANGED


if __name__ == "__main__":
    sys.exit(main())
