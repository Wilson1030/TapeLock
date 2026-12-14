"""Tests for TapeLock Dashboard Glossary Tooltips, Metrics Modal, Bot Attribution & OOS Days."""

from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import re

import numpy as np

from tapelock.dashboard import GLOSSARY, GLOSSARY_SECTIONS, build_dashboard_html, load_dashboard_state
from tapelock.judge import TrialLedger
from tapelock.shadow import ShadowLedger
from tapelock.strategies.protocol import StrategySpec
from tapelock.strategies.registry import StrategyRegistry

BJT = timezone(timedelta(hours=8))


def _make_spec(sid: str, name: str = "") -> StrategySpec:
    return StrategySpec(
        strategy_id=sid,
        name=name or sid,
        description=f"desc_{sid}",
        source_code="def score(panel):\n    return cs_rank(panel['ret_5d'])\n",
        signal_fn=lambda _p: np.zeros((1, 1)),
        params={"lookback": 5},
        tracks=("A", "B"),
    )


def _extract_client_state(html_doc: str) -> dict:
    m = re.search(
        r'<script id="tapelock-state-json" type="application/json" data-encoding="gzip-base64">([^<]+)</script>',
        html_doc,
    )
    assert m is not None, "tapelock-state-json script tag missing"
    return json.loads(gzip.decompress(base64.b64decode(m.group(1))).decode("utf-8"))


def _seed_migrated_bots(shadow_db: Path) -> None:
    with closing(ShadowLedger(shadow_db)._connect(immediate=True)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS migrated_bots "
            "(track TEXT NOT NULL, arm_id TEXT NOT NULL, model_name TEXT NOT NULL, PRIMARY KEY (track, arm_id))"
        )
        conn.execute("INSERT OR REPLACE INTO migrated_bots VALUES ('A', 'A3', 'GLM 5.3 Flash')")
        conn.execute("INSERT OR REPLACE INTO migrated_bots VALUES ('A', 'A1', 'Mimo V2.6 Pro')")


def _assert_entry_valid(key: str) -> None:
    assert key in GLOSSARY, f"Missing glossary key: {key}"
    entry = GLOSSARY[key]
    assert set(entry.keys()) == {"what", "purpose", "standard"}
    assert all(isinstance(entry[f], str) and entry[f].strip() for f in ("what", "purpose", "standard"))


def test_glossary_structure_and_required_keys() -> None:
    required = (
        "DSR", "PBO", "J(π)", "AST / 因果 / 置换", "Purged Walk-Forward CV",
        "一次性盲测锁箱", "每周配额", "e-process", "passive_null",
        "incumbent / challenger", "夏普比率", "最大回撤", "Track A / Track B",
        "T+1", "滑点/容量压力测试",
    )
    for key in required:
        _assert_entry_valid(key)
    assert [t for _, t, _ in GLOSSARY_SECTIONS] == ["L1/L2 沙盒门禁", "L3 盲测锁箱与风控", "实盘收益与交易物理"]
    covered = {k for _, _, keys in GLOSSARY_SECTIONS for k in keys}
    assert set(GLOSSARY.keys()).issubset(covered)
    assert "0.20" in GLOSSARY["PBO"]["standard"]
    assert "0.25" not in GLOSSARY["PBO"]["standard"]


def _assert_glossary_html_tokens(html_out: str) -> None:
    expected = (
        'id="glossary-popover"', 'id="glossary-modal-backdrop"', "data-glossary-modal-open",
        "指标说明", "L1/L2 沙盒门禁", "L3 盲测锁箱与风控", "实盘收益与交易物理",
        'data-glossary-key="DSR"', 'data-glossary-key="PBO"', 'data-glossary-key="J(π)"',
        'data-glossary-key="AST / 因果 / 置换"', 'data-glossary-key="Purged Walk-Forward CV"',
        'data-glossary-key="一次性盲测锁箱"', 'data-glossary-key="每周配额"',
        'data-glossary-key="e-process"', 'data-glossary-key="passive_null"',
        'data-glossary-key="incumbent / challenger"', 'data-glossary-key="最大回撤"',
        'data-glossary-key="Track A / Track B"', 'data-glossary-key="T+1"',
        'data-glossary-key="滑点/容量压力测试"',
        "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;",
    )
    for token in expected:
        assert token in html_out
    assert '<script>alert("xss")</script>' not in html_out
    assert "尚未采集" not in html_out
    assert html_out.index("Track A") < html_out.index("Track B")


def test_dashboard_html_glossary_triggers_modal_and_xss_safety(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger",))
    TrialLedger(ledger_db)
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(_make_spec("xss_s", '<script>alert("xss")</script>'), source="seed")
    reg.record_verdict(
        "xss_s", "sandbox_l2", True,
        {"ast_ok": True, "causality_ok": True, "permutation_ok": True, "oos_cum_return": 0.18, "oos_days": 240, "dsr": 0.96, "pbo": 0.12},
    )
    html_out = build_dashboard_html(load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d")))
    _assert_glossary_html_tokens(html_out)
    client = _extract_client_state(html_out)
    assert set(client["glossary"].keys()) == set(GLOSSARY.keys())
    assert [s["title"] for s in client["glossary_sections"]] == ["L1/L2 沙盒门禁", "L3 盲测锁箱与风控", "实盘收益与交易物理"]
    styles = client["styles"]
    assert "max-height: calc(100vh - 24px)" in styles
    assert "overflow-y: auto" in styles
    assert "box-sizing: border-box" in styles
    assert "maxTop" in html_out and "maxHeight" in html_out


def _seed_attribution_fixture(shadow_db: Path) -> None:
    reg = StrategyRegistry(shadow_db)
    for sid, nm, src in (
        ("seed_strat", "Seed Alpha", "seed"),
        ("bot_a3_strat", "Bot A3 Alpha", "A:A3"),
        ("bot_s1_strat", "Review S1 Alpha", "S1"),
        ("bound_a1_strat", "Bound A1 Alpha", "custom"),
    ):
        reg.register_candidate(_make_spec(sid, nm), source=src)
    reg.record_verdict("seed_strat", "sandbox_l2", True, {"ast_ok": True, "causality_ok": True, "permutation_ok": True, "oos_cum_return": 1.386, "oos_days": 480, "dsr": 0.98, "pbo": 0.08})
    reg.record_verdict("bot_a3_strat", "sandbox_l2", True, {"ast_ok": True, "causality_ok": True, "permutation_ok": True, "oos_days": None, "cv_metrics": {"cum_return": 0.42, "oos_days": 360}, "dsr": 0.97, "pbo": 0.11})
    reg.record_verdict("bot_s1_strat", "sandbox_l2", True, {"ast_ok": True, "causality_ok": True, "permutation_ok": True, "oos_cum_return": 0.25, "dsr": 0.96, "pbo": 0.14})
    reg.set_active_arm_strategy("A", "challenger", "seed_strat", reason="seed_test")
    reg.set_active_arm_strategy("A", "A1", "bound_a1_strat", reason="bot_bound")


def _assert_attribution_html(html_out: str) -> None:
    for tok in ("归属 Bot", "系统种子策略", "A3 · GLM 5.3 Flash", "S1 · 复盘师", "A1 · Mimo V2.6 Pro", "Track A · 挑战者·大资金", "Track A · A1 · Mimo V2.6 Pro", "480 交易日", "360 交易日"):
        assert tok in html_out
    for bad in ("A:A3", "A:A1", "None 交易日"):
        assert bad not in html_out


def test_funnel_bot_attribution_and_oos_days_display(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger",))
    TrialLedger(ledger_db)
    _seed_migrated_bots(shadow_db)
    _seed_attribution_fixture(shadow_db)

    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d"))
    by_id = {c["strategy_id"]: c for c in state.strategy_funnel["candidates"]}
    assert by_id["seed_strat"]["owner_label"] == "系统种子策略"
    assert by_id["seed_strat"]["l2"]["oos_days"] == 480
    assert by_id["bot_a3_strat"]["owner_label"] == "A3 · GLM 5.3 Flash"
    assert by_id["bot_a3_strat"]["l2"]["oos_days"] == 360
    assert by_id["bot_s1_strat"]["owner_label"] == "S1 · 复盘师"
    assert by_id["bot_s1_strat"]["l2"]["oos_days"] is None
    assert by_id["bound_a1_strat"]["owner_label"] == "A1 · Mimo V2.6 Pro"
    _assert_attribution_html(build_dashboard_html(state))


def test_shadow_arena_vacant_slots_render_l3_promotion_placeholder(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger", "challenger-01"))
    TrialLedger(ledger_db)
    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d"))
    html_out = build_dashboard_html(state)
    for tok in (
        "当前生效绑定",
        "现任冠军（空缺 · 待 L3 晋升）",
        "挑战者（空缺 · 待 L3 晋升）",
        "挑战者01（空缺 · 待 L3 晋升）",
    ):
        assert tok in html_out
    assert "尚未采集" not in html_out
    bot_labels = _extract_client_state(html_out)["bot_labels"]
    assert bot_labels["A:incumbent"] == "现任冠军（空缺 · 待 L3 晋升）"
    assert bot_labels["A:challenger"] == "挑战者（空缺 · 待 L3 晋升）"
    assert bot_labels["A:challenger-01"] == "挑战者01（空缺 · 待 L3 晋升）"


def test_shadow_arena_bound_slots_render_strategy_and_canonical_owner(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger-01",))
    TrialLedger(ledger_db)
    _seed_migrated_bots(shadow_db)
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(_make_spec("momentum_20d", "momentum_20d"), source="seed")
    reg.register_candidate(_make_spec("fund_event_a3", "fundamental_event_composite"), source="A:A3")
    reg.set_active_arm_strategy("A", "incumbent", "momentum_20d", reason="promoted_incumbent")
    reg.set_active_arm_strategy("A", "challenger-01", "fund_event_a3", reason="promoted_challenger")

    state = load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d"))
    html_out = build_dashboard_html(state)
    for tok in (
        "现任冠军 · momentum_20d（系统种子策略）",
        "挑战者01 · fundamental_event_composite（A3 · GLM 5.3 Flash）",
    ):
        assert tok in html_out
    for bad in ("A:A3", "A:A1", "尚未采集"):
        assert bad not in html_out
    bot_labels = _extract_client_state(html_out)["bot_labels"]
    assert bot_labels["A:incumbent"] == "现任冠军 · momentum_20d（系统种子策略）"
    assert bot_labels["A:challenger-01"] == "挑战者01 · fundamental_event_composite（A3 · GLM 5.3 Flash）"


def test_shadow_arena_slot_labels_escape_untrusted_xss(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger",))
    TrialLedger(ledger_db)
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(_make_spec("xss_slot_strat", '<script>alert("slot")</script>'), source='<img src=x onerror=alert(1)>')
    reg.set_active_arm_strategy("A", "incumbent", "xss_slot_strat", reason="xss_test")

    html_out = build_dashboard_html(load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d")))
    assert '<script>alert("slot")</script>' not in html_out
    assert "<img src=x onerror=alert(1)>" not in html_out
    assert "&lt;script&gt;alert(&quot;slot&quot;)&lt;/script&gt;" in html_out
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_out


def test_leading_challenger_kpi_ignores_migrated_bots_and_prefers_bound_challenger(tmp_path: Path) -> None:
    shadow_db, ledger_db = tmp_path / "shadow.db", tmp_path / "ledger.db"
    ShadowLedger(shadow_db).init_arena(challenger_ids=("challenger", *(f"A{i}" for i in range(1, 8))))
    TrialLedger(ledger_db)
    with closing(ShadowLedger(shadow_db)._connect(immediate=True)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS migrated_bots "
            "(track TEXT NOT NULL, arm_id TEXT NOT NULL, model_name TEXT NOT NULL, PRIMARY KEY (track, arm_id))"
        )
        for i in range(1, 8):
            conn.execute("INSERT OR REPLACE INTO migrated_bots VALUES ('A', ?, 'Mimo V2.6 Pro')", (f"A{i}",))
    reg = StrategyRegistry(shadow_db)
    reg.register_candidate(_make_spec("bound_s1", "Bound Alpha"), source="S1")
    reg.set_active_arm_strategy("A", "challenger", "bound_s1", reason="s1_bound")

    html_out = build_dashboard_html(load_dashboard_state(shadow_db=shadow_db, ledger_db=ledger_db, trade_date=datetime.now(BJT).strftime("%Y-%m-%d")))
    m = re.search(r"领跑挑战者.*?</div>", html_out, flags=re.S)
    assert m is not None, "领跑挑战者 KPI card missing"
    card_html = m.group(0)
    assert "挑战者 · Bound Alpha（S1 · 复盘师）" in card_html
    assert "A1 · Mimo V2.6 Pro" not in card_html


