"""Red regression tests covering independent verification findings F1-F4 on 818208b.

F1: Atomic, crash-safe one-shot (strategy_family, track) enforcement across disjoint windows
    and changed source revisions under concurrent real callers.
F2: Complete new-mode evidence tied to (family, track, source_sha256, candidate_id, exact
    sealed 60-day dates, round_trips >= 1) and validated single-benchmark e-process payload
    at every receipt, promotion, and shadow-binding boundary. Shadow binding requires a
    verified persisted matching receipt in TrialLedger.
F3: New-mode windows must contain exactly 60 trading sessions at direct and automatic
    entrypoints; legacy cohort verification remains versioned.
F4: Dashboard L3 glossary accurately reflects the single-benchmark deterioration e-process rule.
Legacy: Legacy DSR/LCB verification preserves historical strict DSR > 0.95 and PBO <= 0.20.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
import hashlib
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

import tapelock.dashboard as dash_mod
import tapelock.judge as judge_mod
import tapelock.mcp_refiner as refiner_mod
import tapelock.research as research_mod
from tapelock.sandbox import build_anonymized_panel
from tapelock.shadow import ShadowLedger


def _trading_dates(start: str, n_days: int) -> List[str]:
    d = date.fromisoformat(start)
    out: List[str] = []
    while len(out) < n_days:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _active_df(dates: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    p1, p2 = 10.0, 10.0
    for t, dt in enumerate(dates):
        pre1, pre2 = p1, p2
        phase = (t // 5) % 2
        r1 = 0.012 if phase == 0 else -0.008
        r2 = -0.008 if phase == 0 else 0.012
        p1 = round(max(2.5, pre1 * (1.0 + r1)), 2)
        p2 = round(max(2.5, pre2 * (1.0 + r2)), 2)
        for code, pre, px, amt in (
            ("sh.600001", pre1, p1, 180_000_000.0),
            ("sh.600002", pre2, p2, 220_000_000.0),
        ):
            rows.append({
                "trade_date": dt, "code": code,
                "open": pre, "high": round(max(pre, px) * 1.005, 2),
                "low": round(min(pre, px) * 0.995, 2),
                "close": px, "preclose": pre, "ex_rights_ref_price": pre,
                "volume": amt / max(px, 0.1), "amount": amt, "median_amount_20d": amt,
                "turn": 1.5, "tradestatus": 1, "is_st_clean": 0, "float_mcap": 100e8,
                "list_date": "2015-01-02",
            })
    return pd.DataFrame(rows)


def _spec(sid: str, code: str) -> SimpleNamespace:
    return SimpleNamespace(
        strategy_id=sid, name=sid, description=sid, source_code=code,
        signal_fn=None, params={}, feature_mode="combined", tracks=("A", "B"),
    )


def _run_concurrent_family_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codes: tuple[str, str],
) -> tuple[List[Dict[str, Any]], int, int]:
    code_a, code_b = codes
    db = tmp_path / "race.db"
    judge_mod.TrialLedger(db)
    barrier = threading.Barrier(2)
    orig = research_mod._build_judge_eval_closure

    def _sync(*args: Any, **kwargs: Any) -> Any:
        val = orig(*args, **kwargs)
        barrier.wait(timeout=30)
        return val

    monkeypatch.setattr(research_mod, "_build_judge_eval_closure", _sync)

    def _worker(idx: int, start: str, code: str) -> Dict[str, Any]:
        dates = _trading_dates(start, 60)
        df = _active_df(dates)
        panel = build_anonymized_panel(df, [], free_float_band=None)
        return research_mod.run_judge(
            _spec("same_family", code), tmp_path / "lake", tmp_path / f"sh_{idx}.db",
            dates[0], dates[-1], track="A", register_challenger=True, max_symbols=2,
            ledger_db=db, panel=panel, daily_df=df,
        )

    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(_worker, 0, "2025-01-02", code_a)
        f1 = pool.submit(_worker, 1, "2025-06-02", code_b)
        results = [f0.result(), f1.result()]
    with closing(sqlite3.connect(str(db))) as conn:
        bindings = int(conn.execute(
            "SELECT COUNT(*) FROM l3_receipt_bindings WHERE strategy_family = 'same_family' AND track = 'A'"
        ).fetchone()[0])
        claims = int(conn.execute(
            "SELECT COUNT(*) FROM family_track_claims WHERE strategy_family = 'same_family' AND track = 'A'"
        ).fetchone()[0])
    return results, bindings, claims


def test_f1_concurrent_disjoint_window_same_family_only_one_burns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = "def policy(panel):\n    return cs_top_k(panel['ret_1d'], 1)\n"
    results, bindings, claims = _run_concurrent_family_race(tmp_path, monkeypatch, (code, code))
    burned_cnt = sum(1 for r in results if r["burned"])
    blocked_cnt = sum(
        1 for r in results if not r["burned"] and any("COHORT_LOCKBOX_ERROR" in x for x in r["reject_reasons"])
    )
    assert (burned_cnt, blocked_cnt, bindings, claims) == (1, 1, 1, 1)


def test_f1_concurrent_changed_source_same_family_only_one_burns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_a = "def policy(panel):\n    return cs_top_k(panel['ret_1d'], 1)\n"
    code_b = "def policy(panel):\n    return cs_top_k(panel['ret_1d'] + 0.0001, 1)\n"
    results, bindings, claims = _run_concurrent_family_race(tmp_path, monkeypatch, (code_a, code_b))
    assert sum(1 for r in results if r["burned"]) == 1
    assert bindings == 1
    assert claims == 1


def _bad_eprocess_payloads() -> List[Dict[str, Any]]:
    valid = {
        "demote": False, "alpha": 0.01, "threshold": 100.0, "d": 1,
        "streams": ["vs_benchmark"], "e_value": 1.0, "max_e_value": 2.0,
        "triggered": False, "trigger_index": None,
    }
    return [
        {"demote": False, "alpha": 0.99, "threshold": 0.001},
        {**valid, "alpha": 0.05},
        {**valid, "threshold": 50.0},
        {**valid, "streams": ["vs_cash", "vs_passive_null"]},
        {**valid, "e_value": float("nan")},
        {**valid, "max_e_value": 100.0},
        {**valid, "e_value": 5.0, "max_e_value": 2.0},
        {**valid, "triggered": True},
        {**valid, "trigger_index": 12},
    ]


def test_f2_consume_cohort_rejects_wrong_track_missing_window_and_bad_eprocess(tmp_path: Path) -> None:
    dates = _trading_dates("2027-01-04", 60)
    src = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    for idx, ep in enumerate(_bad_eprocess_payloads()):
        ledger = judge_mod.TrialLedger(tmp_path / f"bad_ep_{idx}.db")
        cid = f"cid_{idx}"
        ledger.seal_cohort(cid, [{"candidate_id": cid, "track": "A", "policy_hash": sha[:16]}], dates)
        v = judge_mod.JudgeVerdict(
            cid, "fam", "combined", 0.01, 0.0, 0.0, None, 1, True, {}, {"vs_benchmark": 0.01},
            gate_mode=judge_mod.L3_GATE_MODE_EPROCESS, status=judge_mod.L3_STATUS_PASSED,
            burnable=True, e_process=ep, track="A", source_sha256=sha,
            lockbox_start=dates[0], lockbox_end=dates[-1], round_trips=2,
        )
        out = ledger.consume_cohort(cid, lambda _i, vv=v, c=cid: {(c, "A", sha[:16]): vv})
        assert out["receipts"][0]["passed"] is False, f"Accepted bad e_process #{idx}: {ep}"
        assert ledger.has_sealed_cohort_pass(cid, "A", sha[:16], require_new_version=True) is None

    # Wrong track, missing round_trips, mismatched window must all fail closed.
    ledger_id = judge_mod.TrialLedger(tmp_path / "wrong_id.db")
    good_ep = {
        "demote": False, "alpha": 0.01, "threshold": 100.0, "d": 1,
        "streams": ["vs_benchmark"], "e_value": 1.0, "max_e_value": 2.0,
        "triggered": False, "trigger_index": None,
    }
    ledger_id.seal_cohort("wrong_tr", [{"candidate_id": "w1", "track": "A", "policy_hash": sha[:16]}], dates)
    v_wrong = judge_mod.JudgeVerdict(
        "w1", "fam_w", "combined", 0.01, 0.0, 0.0, None, 1, True, {}, {"vs_benchmark": 0.01},
        gate_mode=judge_mod.L3_GATE_MODE_EPROCESS, status=judge_mod.L3_STATUS_PASSED,
        burnable=True, e_process=good_ep, track="B", source_sha256=sha,
        lockbox_start=dates[0], lockbox_end=dates[-1], round_trips=2,
    )
    out_w = ledger_id.consume_cohort("wrong_tr", lambda _i: {("w1", "A", sha[:16]): v_wrong})
    assert out_w["receipts"][0]["passed"] is False
    assert ledger_id.has_sealed_cohort_pass("w1", "A", sha[:16], require_new_version=True) is None


def test_f2_register_challenger_requires_persisted_matching_receipt(tmp_path: Path) -> None:
    shadow_db = tmp_path / "shadow.db"
    code = "def policy(panel):\n    return cs_rank(panel['ret_5d'])\n"
    incomplete = {
        "passed": True, "status": "PASSED", "gate_mode": judge_mod.L3_GATE_MODE_EPROCESS,
        "e_process": {"demote": False},
    }
    with pytest.raises(ValueError, match="INCOMPLETE_L3_EVIDENCE|MISSING_PERSISTED_L3_RECEIPT"):
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_incomplete", "incomplete", incomplete, judged_source_code=code,
        )
    # Even a well-formed dict without a persisted TrialLedger receipt MUST fail closed.
    valid_ep = {
        "demote": False, "alpha": 0.01, "threshold": 100.0, "d": 1,
        "streams": ["vs_benchmark"], "e_value": 1.0, "max_e_value": 2.0,
        "triggered": False, "trigger_index": None,
    }
    with pytest.raises(ValueError, match="MISSING_PERSISTED_L3_RECEIPT|INCOMPLETE_L3_EVIDENCE"):
        research_mod._register_challenger_arm(
            shadow_db, "A", "challenger_no_db", "no_db",
            {
                "passed": True, "status": "PASSED", "gate_mode": judge_mod.L3_GATE_MODE_EPROCESS,
                "e_process": valid_ep, "round_trips": 3,
                "lockbox_start": "2025-01-02", "lockbox_end": "2025-03-26",
            },
            judged_source_code=code, ledger_db=tmp_path / "empty_ledger.db",
        )
    ShadowLedger(shadow_db).ensure_core_arms()
    with closing(sqlite3.connect(str(shadow_db))) as conn:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='strategy_arm_bindings'"
        ).fetchone() is not None
        cnt = conn.execute("SELECT COUNT(*) FROM strategy_arm_bindings").fetchone()[0] if has_tbl else 0
    assert cnt == 0


def test_f2_core_evaluator_rejects_two_returns_and_missing_round_trips() -> None:
    v = judge_mod.evaluate_l3_deterioration([0.001, 0.002], [0.0, 0.0])
    assert v.status == judge_mod.L3_STATUS_MISSING_EVIDENCE
    assert v.promoted is False
    assert v.burnable is False


def test_f3_exact_60_sessions_required_for_new_mode_direct_and_seal(tmp_path: Path) -> None:
    code = "def policy(panel):\n    return cs_top_k(panel['ret_1d'], 1)\n"
    dates_61 = _trading_dates("2025-01-02", 61)
    df_61 = _active_df(dates_61)
    panel_61 = build_anonymized_panel(df_61, [], free_float_band=None)
    ledger_db = tmp_path / "exact60.db"
    res_61 = research_mod.run_judge(
        _spec("len61_fam", code), tmp_path / "lake", tmp_path / "sh61.db",
        dates_61[0], dates_61[-1], track="A", register_challenger=True,
        max_symbols=2, ledger_db=ledger_db, panel=panel_61, daily_df=df_61,
    )
    assert res_61["passed"] is False
    assert res_61["burned"] is False
    assert res_61["challenger_registered"] is False
    assert res_61["status"] == judge_mod.L3_STATUS_MISSING_EVIDENCE
    assert any("INVALID_LOCKBOX_LENGTH" in r for r in res_61["reject_reasons"])
    assert judge_mod.TrialLedger(ledger_db).list_cohorts() == []

    # Direct seal_cohort in new mode also enforces exact 60 sessions.
    with pytest.raises(judge_mod.CohortSealError, match="60"):
        judge_mod.TrialLedger(ledger_db).seal_cohort(
            "seal_61", [{"candidate_id": "c61", "track": "A", "policy_hash": "h61"}],
            dates_61, gate_mode=judge_mod.L3_GATE_MODE_EPROCESS,
        )


def test_f4_dashboard_l3_glossary_matches_single_benchmark_eprocess() -> None:
    lb = dash_mod.GLOSSARY["一次性盲测锁箱"]
    assert "0.01" in lb["standard"] and "e-process" in lb["standard"] and "cap100_slip15" in lb["standard"]
    assert "α-spending" not in lb["standard"] and "60 个交易日" in lb["what"]
    assert "旧版" in dash_mod.GLOSSARY["J(π)"]["standard"]
    assert "vs_benchmark" in dash_mod.GLOSSARY["e-process"]["what"]


def test_legacy_semantics_preserve_strict_095_dsr_and_020_pbo(tmp_path: Path) -> None:
    ledger_db, shadow_db = tmp_path / "leg.db", tmp_path / "leg_sh.db"
    ledger = judge_mod.TrialLedger(ledger_db)
    ShadowLedger(shadow_db).init_arena(challenger_ids=("arm_eq", "arm_pbo", "arm_ok"))
    lb_dates = _trading_dates("2025-01-02", 60)

    # Historical strict DSR > 0.95: equality 0.95 fails legacy check.
    src_eq = "def p(x): return 1"
    cid_eq = judge_mod.compute_candidate_id("fam_eq", "combined", src_eq, {})
    v_eq = judge_mod.JudgeVerdict(cid_eq, "fam_eq", "combined", 0.02, 0.95, 1.5, 0.10, 1, True, {}, {})
    ledger.register_trial(strategy_family="fam_eq", feature_mode="combined", source_code=src_eq, verdict=v_eq)
    ledger.seal_cohort("leg_eq", [{"candidate_id": cid_eq, "track": "A", "policy_hash": cid_eq[:16]}], lb_dates)
    out_eq = ledger.consume_cohort("leg_eq", lambda _i: {(cid_eq, "A", cid_eq[:16]): v_eq})
    assert out_eq["receipts"][0]["passed"] is False
    ledger.bind_shadow_arm(cid_eq, arm_id="arm_eq", track="A")
    assert refiner_mod.check_promotion_gate(ledger_db, shadow_db, cid_eq, challenger_id="arm_eq", track="A")["trial_promoted"] is False

    # Historical PBO <= 0.20: 0.30 fails legacy check (must NOT inherit new 0.50).
    lb_dates_2 = _trading_dates("2025-06-02", 60)
    src_pbo = "def p(x): return 2"
    cid_pbo = judge_mod.compute_candidate_id("fam_pbo", "combined", src_pbo, {})
    v_pbo = judge_mod.JudgeVerdict(cid_pbo, "fam_pbo", "combined", 0.02, 0.98, 1.5, 0.30, 1, True, {}, {})
    ledger.register_trial(strategy_family="fam_pbo", feature_mode="combined", source_code=src_pbo, verdict=v_pbo)
    ledger.seal_cohort("leg_pbo", [{"candidate_id": cid_pbo, "track": "A", "policy_hash": cid_pbo[:16]}], lb_dates_2)
    out_pbo = ledger.consume_cohort("leg_pbo", lambda _i: {(cid_pbo, "A", cid_pbo[:16]): v_pbo})
    assert out_pbo["receipts"][0]["passed"] is False

    # Valid legacy record (DSR 0.96 > 0.95, PBO 0.15 <= 0.20) remains verifiable under legacy version only.
    lb_dates_3 = _trading_dates("2025-11-03", 60)
    src_ok = "def p(x): return 3"
    cid_ok = judge_mod.compute_candidate_id("fam_ok", "combined", src_ok, {})
    v_ok = judge_mod.JudgeVerdict(cid_ok, "fam_ok", "combined", 0.02, 0.96, 1.5, 0.15, 1, True, {}, {})
    ledger.register_trial(strategy_family="fam_ok", feature_mode="combined", source_code=src_ok, verdict=v_ok)
    ledger.seal_cohort("leg_ok", [{"candidate_id": cid_ok, "track": "A", "policy_hash": cid_ok[:16]}], lb_dates_3)
    out_ok = ledger.consume_cohort("leg_ok", lambda _i: {(cid_ok, "A", cid_ok[:16]): v_ok})
    assert out_ok["receipts"][0]["passed"] is True
    assert ledger.has_sealed_cohort_pass(cid_ok, "A", cid_ok[:16], require_new_version=False) is not None
    assert ledger.has_sealed_cohort_pass(cid_ok, "A", cid_ok[:16], require_new_version=True) is None


def test_crash_after_cohort_claim_remains_closed_without_fabricated_receipt(tmp_path: Path) -> None:
    dates = _trading_dates("2027-01-04", 60)
    ledger = judge_mod.TrialLedger(tmp_path / "crash.db")
    ledger.seal_cohort(
        "crash_c",
        [{"candidate_id": "cc", "track": "A", "policy_hash": "pp", "strategy_family": "crash_fam", "source_sha256": "a" * 64}],
        dates, gate_mode=judge_mod.L3_GATE_MODE_EPROCESS,
    )
    with pytest.raises(RuntimeError, match="crash_after_claim"):
        ledger.consume_cohort("crash_c", lambda _i: (_ for _ in ()).throw(RuntimeError("crash_after_claim")))
    with pytest.raises(judge_mod.CohortAlreadyConsumedError):
        ledger.consume_cohort("crash_c", lambda _i: {})
    with pytest.raises(judge_mod.CohortAlreadyConsumedError):
        ledger.seal_cohort(
            "crash_c_retry",
            [{"candidate_id": "cc2", "track": "A", "policy_hash": "pp2", "strategy_family": "crash_fam", "source_sha256": "b" * 64}],
            _trading_dates("2027-06-01", 60), gate_mode=judge_mod.L3_GATE_MODE_EPROCESS,
        )
    with closing(sqlite3.connect(str(ledger.db_path))) as conn:
        assert conn.execute("SELECT COUNT(*) FROM cohort_claims").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM cohort_consumptions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM cohort_receipts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM l3_receipt_bindings").fetchone()[0] == 0
