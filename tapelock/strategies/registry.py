"""SQLite-backed persistent strategy registry, evaluations, and arm bindings."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from tapelock.strategies.protocol import StrategySpec

BJT = timezone(timedelta(hours=8))
logger = logging.getLogger(__name__)

_REGISTRY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS strategy_registry (
    strategy_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    source_code TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    params_json TEXT NOT NULL,
    tracks_json TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'CANDIDATE',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategy_evaluations (
    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    passed INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    report_path TEXT,
    evaluated_at TEXT NOT NULL,
    FOREIGN KEY (strategy_id) REFERENCES strategy_registry(strategy_id)
);

CREATE TABLE IF NOT EXISTS strategy_arm_bindings (
    track TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    source_sha256 TEXT NOT NULL DEFAULT '',
    frozen_source_code TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    bound_at TEXT NOT NULL,
    PRIMARY KEY (track, arm_id),
    FOREIGN KEY (strategy_id) REFERENCES strategy_registry(strategy_id)
);
"""


def _now_iso_bjt() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def _row_to_strategy_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "strategy_id": str(row["strategy_id"]),
        "name": str(row["name"]),
        "description": str(row["description"]),
        "source_code": str(row["source_code"]),
        "source_sha256": str(row["source_sha256"]),
        "params": json.loads(str(row["params_json"])),
        "tracks": tuple(json.loads(str(row["tracks_json"]))),
        "source": str(row["source"]),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


class StrategyRegistry:
    """SQLite WAL registry for candidate strategies, validation verdicts, and arm bindings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(_REGISTRY_SCHEMA_SQL)
                cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(strategy_arm_bindings)").fetchall()}
                if "source_sha256" not in cols:
                    conn.execute("ALTER TABLE strategy_arm_bindings ADD COLUMN source_sha256 TEXT NOT NULL DEFAULT ''")
                if "frozen_source_code" not in cols:
                    conn.execute("ALTER TABLE strategy_arm_bindings ADD COLUMN frozen_source_code TEXT NOT NULL DEFAULT ''")
                self._backfill_verified_legacy_bindings(conn)

    @staticmethod
    def _latest_passed_l3_sha(conn: sqlite3.Connection, strategy_id: str) -> str:
        row = conn.execute(
            """
            SELECT metrics_json FROM strategy_evaluations
            WHERE strategy_id = ? AND stage IN ('judge_l3', 'L3_JUDGE') AND passed = 1
            ORDER BY eval_id DESC LIMIT 1
            """,
            (strategy_id,),
        ).fetchone()
        if row is None:
            return ""
        try:
            metrics = json.loads(str(row["metrics_json"] or "{}"))
        except Exception:
            return ""
        return str(metrics.get("source_sha256") or "") if isinstance(metrics, dict) else ""

    @staticmethod
    def _verified_unpinned_sha(reg_src: str, reg_sha: str, pinned_sha: str, l3_sha: str) -> Optional[str]:
        if pinned_sha and l3_sha and pinned_sha != l3_sha:
            return None
        expected_sha = pinned_sha or l3_sha
        actual_sha = hashlib.sha256(reg_src.encode("utf-8")).hexdigest() if reg_src else ""
        if expected_sha and reg_sha == expected_sha and actual_sha == expected_sha:
            return expected_sha
        return None

    @classmethod
    def _backfill_verified_legacy_bindings(cls, conn: sqlite3.Connection) -> None:
        unpinned = conn.execute(
            """
            SELECT b.track, b.arm_id, b.strategy_id, b.source_sha256 AS pinned_sha256,
                   r.source_code, r.source_sha256 AS reg_sha256
            FROM strategy_arm_bindings AS b
            JOIN strategy_registry AS r ON r.strategy_id = b.strategy_id
            WHERE b.source_sha256 = '' OR b.frozen_source_code = ''
            """
        ).fetchall()
        for row in unpinned:
            sid = str(row["strategy_id"])
            reg_src = str(row["source_code"] or "")
            verified_sha = cls._verified_unpinned_sha(
                reg_src, str(row["reg_sha256"] or ""), str(row["pinned_sha256"] or ""), cls._latest_passed_l3_sha(conn, sid)
            )
            if verified_sha:
                conn.execute(
                    "UPDATE strategy_arm_bindings SET source_sha256 = ?, frozen_source_code = ? WHERE track = ? AND arm_id = ?",
                    (verified_sha, reg_src, str(row["track"]), str(row["arm_id"])),
                )

    def register_candidate(self, spec: StrategySpec, *, source: str = "seed") -> dict:
        """Idempotently register or update a candidate strategy specification."""
        now = _now_iso_bjt()
        sha = hashlib.sha256(spec.source_code.encode("utf-8")).hexdigest()
        params_json = json.dumps(spec.params, sort_keys=True, ensure_ascii=False)
        tracks_json = json.dumps(list(spec.tracks), ensure_ascii=False)

        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO strategy_registry (
                        strategy_id, name, description, source_code, source_sha256,
                        params_json, tracks_json, source, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'CANDIDATE', ?, ?)
                    ON CONFLICT(strategy_id) DO UPDATE SET
                        name = excluded.name,
                        description = excluded.description,
                        source_code = excluded.source_code,
                        source_sha256 = excluded.source_sha256,
                        params_json = excluded.params_json,
                        tracks_json = excluded.tracks_json,
                        source = excluded.source,
                        status = CASE
                            WHEN strategy_registry.source_sha256 <> excluded.source_sha256 THEN 'CANDIDATE'
                            ELSE strategy_registry.status END,
                        updated_at = excluded.updated_at
                    """,
                    (
                        spec.strategy_id,
                        spec.name,
                        spec.description,
                        spec.source_code,
                        sha,
                        params_json,
                        tracks_json,
                        str(source),
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM strategy_registry WHERE strategy_id = ?",
                    (spec.strategy_id,),
                ).fetchone()
        return _row_to_strategy_dict(row)

    @staticmethod
    def _assert_l3_passed_sha_tx(conn: Any, strategy_id: str, pinned_sha: str) -> None:
        """Refuse to pin an arm whose current source sha never passed the L3 judge.

        Synthetic/manual bindings with no recorded L3 sha stay allowed; once any L3 pass has
        recorded a source sha, the pinned source must match it.
        """
        rows = conn.execute(
            "SELECT metrics_json FROM strategy_evaluations "
            "WHERE strategy_id = ? AND stage IN ('judge_l3', 'L3_JUDGE') AND passed = 1 "
            "ORDER BY eval_id DESC LIMIT 20",
            (strategy_id,),
        ).fetchall()
        passed_shas = set()
        for row in rows:
            try:
                metrics = json.loads(str(row["metrics_json"] or "{}"))
            except Exception:
                metrics = {}
            sha = str((metrics or {}).get("source_sha256") or "").strip()
            if sha:
                passed_shas.add(sha)
        if passed_shas and pinned_sha not in passed_shas:
            raise ValueError(
                f"Refusing to pin {strategy_id!r}: source_sha256 {pinned_sha[:12]!r} does not match "
                f"any L3-passed evaluation {sorted(s[:12] for s in passed_shas)}"
            )

    def record_verdict(
        self,
        strategy_id: str,
        stage: str,
        passed: bool,
        metrics: dict,
        report_path: Optional[str] = None,
    ) -> dict:
        """Record an evaluation stage verdict and update strategy status."""
        now = _now_iso_bjt()
        metrics_json = json.dumps(metrics or {}, sort_keys=True, ensure_ascii=False)
        passed_int = 1 if passed else 0

        with closing(self._connect()) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT status FROM strategy_registry WHERE strategy_id = ?",
                    (strategy_id,),
                ).fetchone()
                if existing is None:
                    raise KeyError(f"Strategy not registered: {strategy_id!r}")

                cur = conn.execute(
                    """
                    INSERT INTO strategy_evaluations (
                        strategy_id, stage, passed, metrics_json, report_path, evaluated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (strategy_id, str(stage), passed_int, metrics_json, report_path, now),
                )
                cur_status = str(existing["status"])
                new_status = cur_status
                if not passed:
                    new_status = "REJECTED" if cur_status not in ("ACTIVE", "PASSED") else cur_status
                elif cur_status in ("CANDIDATE", "REJECTED"):
                    new_status = "PASSED"

                conn.execute(
                    "UPDATE strategy_registry SET status = ?, updated_at = ? WHERE strategy_id = ?",
                    (new_status, now, strategy_id),
                )
                eval_id = int(cur.lastrowid)

        return {
            "eval_id": eval_id,
            "strategy_id": strategy_id,
            "stage": str(stage),
            "passed": bool(passed),
            "metrics": dict(metrics or {}),
            "report_path": report_path,
            "evaluated_at": now,
        }

    def set_active_arm_strategy(
        self,
        track: str,
        arm_id: str,
        strategy_id: str,
        *,
        reason: str = "",
    ) -> dict:
        """Bind a registered strategy to an active (track, arm_id) slot."""
        tr = str(track).strip().upper()
        if tr not in ("A", "B"):
            raise ValueError(f"Unsupported track {track!r}; expected 'A' or 'B'")
        now = _now_iso_bjt()

        with closing(self._connect()) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT strategy_id, source_sha256, source_code FROM strategy_registry WHERE strategy_id = ?",
                    (strategy_id,),
                ).fetchone()
                if existing is None:
                    raise KeyError(f"Strategy not registered: {strategy_id!r}")

                pinned_sha = str(existing["source_sha256"] or "")
                frozen_src = str(existing["source_code"] or "")
                self._assert_l3_passed_sha_tx(conn, strategy_id, pinned_sha)
                conn.execute(
                    """
                    INSERT INTO strategy_arm_bindings (
                        track, arm_id, strategy_id, source_sha256, frozen_source_code, reason, bound_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(track, arm_id) DO UPDATE SET
                        strategy_id = excluded.strategy_id,
                        source_sha256 = excluded.source_sha256,
                        frozen_source_code = excluded.frozen_source_code,
                        reason = excluded.reason,
                        bound_at = excluded.bound_at
                    """,
                    (tr, str(arm_id), strategy_id, pinned_sha, frozen_src, str(reason), now),
                )
                conn.execute(
                    "UPDATE strategy_registry SET status = 'ACTIVE', updated_at = ? WHERE strategy_id = ?",
                    (now, strategy_id),
                )

        return {
            "track": tr,
            "arm_id": str(arm_id),
            "strategy_id": strategy_id,
            "source_sha256": pinned_sha,
            "reason": str(reason),
            "bound_at": now,
        }

    @classmethod
    def _resolve_binding_source(cls, conn: sqlite3.Connection, row: sqlite3.Row, tr: str, arm_id: str) -> Optional[tuple[str, str]]:
        sid = str(row["strategy_id"])
        frozen_src, pinned_sha = str(row["frozen_source_code"] or ""), str(row["pinned_sha256"] or "")
        if frozen_src and pinned_sha:
            if hashlib.sha256(frozen_src.encode("utf-8")).hexdigest() != pinned_sha:
                logger.warning("Refusing tampered pinned binding (%s, %s, %s)", tr, arm_id, sid)
                return None
            return frozen_src, pinned_sha
        reg_src = str(row["source_code"] or "")
        verified_sha = cls._verified_unpinned_sha(
            reg_src, str(row["source_sha256"] or ""), pinned_sha, cls._latest_passed_l3_sha(conn, sid)
        )
        if not verified_sha:
            logger.warning("Refusing unpinned legacy binding mismatch (%s, %s, %s)", tr, arm_id, sid)
            return None
        return reg_src, verified_sha

    def get_active_arm_strategy(self, track: str, arm_id: str) -> Optional[dict]:
        """Return the active strategy binding and frozen metadata for (track, arm_id), or None."""
        tr = str(track).strip().upper()
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT b.track, b.arm_id, b.strategy_id, b.reason, b.bound_at,
                       b.source_sha256 AS pinned_sha256, b.frozen_source_code,
                       r.name, r.description, r.source_code, r.source_sha256,
                       r.params_json, r.tracks_json, r.source, r.status
                FROM strategy_arm_bindings AS b
                JOIN strategy_registry AS r ON r.strategy_id = b.strategy_id
                WHERE b.track = ? AND b.arm_id = ?
                """,
                (tr, str(arm_id)),
            ).fetchone()
            resolved = self._resolve_binding_source(conn, row, tr, str(arm_id)) if row is not None else None
        if row is None or resolved is None:
            return None
        eff_src, eff_sha = resolved
        return {
            "track": str(row["track"]),
            "arm_id": str(row["arm_id"]),
            "strategy_id": str(row["strategy_id"]),
            "reason": str(row["reason"]),
            "bound_at": str(row["bound_at"]),
            "name": str(row["name"]),
            "description": str(row["description"]),
            "source_code": eff_src,
            "source_sha256": eff_sha,
            "pinned_source_sha256": eff_sha,
            "params": json.loads(str(row["params_json"])),
            "tracks": tuple(json.loads(str(row["tracks_json"]))),
            "source": str(row["source"]),
            "status": str(row["status"]),
        }

    def list_strategies(self, status: Optional[str] = None) -> List[dict]:
        """List registered strategies, optionally filtered by status."""
        with closing(self._connect()) as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM strategy_registry WHERE status = ? ORDER BY created_at ASC, strategy_id ASC",
                    (str(status).strip().upper(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM strategy_registry ORDER BY created_at ASC, strategy_id ASC"
                ).fetchall()
        return [_row_to_strategy_dict(r) for r in rows]
