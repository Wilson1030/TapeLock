"""P2 L1 Event Feature Factory tests (closed taxonomy, PIT guards, determinism)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tapelock.events import (
    EVENT_TYPES_ORDER,
    EventType,
    build_event_feature_panel,
    classify_cninfo_title,
    extract_event_features,
    parse_cninfo_row,
    parse_corp_action_row,
    resolve_pit_effective_trade_date,
)


TRADING_DATES = [
    "2026-04-29",
    "2026-04-30",
    "2026-05-06",
    "2026-05-07",
    "2026-05-08",
    "2026-05-11",
]


@pytest.mark.parametrize(
    ("title", "expected_type", "expected_sign"),
    [
        ("2026年半年度业绩预告：净利润同比增长50%-80%", EventType.EARNINGS_REVISION, 1),
        ("2026年第一季度业绩预亏公告：预计亏损20%", EventType.EARNINGS_REVISION, -1),
        ("关于以集中竞价交易方式回购公司股份2亿元的方案", EventType.BUYBACK, 1),
        ("2026年限制性股票股权激励计划（草案）", EventType.EQUITY_INCENTIVE, 1),
        ("关于终止实施2025年股权激励计划并回购注销限制性股票的公告", EventType.EQUITY_INCENTIVE, -1),
        ("关于控股股东增持公司股份达到1.5%的公告", EventType.STAKE_CHANGE, 1),
        ("关于持股5%以上股东拟减持不超过3%股份的预披露公告", EventType.STAKE_CHANGE, -1),
        ("2025年度权益分派实施公告：每10股派3.50元转增4股", EventType.DIVIDEND_CALENDAR, 1),
        ("关于中标重大合同5.8亿元项目的公告", EventType.MAJOR_CONTRACT, 1),
        ("关于公司股票交易异常波动暨风险提示公告", EventType.RISK_WARNING, -1),
        ("关于撤销退市风险警示暨股票复牌的公告", EventType.RISK_WARNING, 1),
        ("关于首次公开发行前已发行限售股上市流通（解禁2.4%）的提示性公告", EventType.UNLOCK_CALENDAR, -1),
    ],
)
def test_all_eight_event_types_classification_and_direction(title, expected_type, expected_sign):
    got = classify_cninfo_title(title)
    assert got is not None
    ev_type, direction, magnitude = got
    assert ev_type == expected_type
    assert (-1.0 <= direction <= 1.0)
    assert direction * expected_sign > 0
    assert magnitude > 0.0


def test_closed_taxonomy_has_exact_eight_types():
    assert len(EventType) == 8
    assert {e.value for e in EventType} == {
        "EARNINGS_REVISION",
        "BUYBACK",
        "EQUITY_INCENTIVE",
        "STAKE_CHANGE",
        "DIVIDEND_CALENDAR",
        "MAJOR_CONTRACT",
        "RISK_WARNING",
        "UNLOCK_CALENDAR",
    }


def test_date_only_historical_rows_defer_strictly_to_t_plus_1():
    # Even if input row has leaky effective_trade_date == ann_date, PIT guard forces T+1
    row = {
        "announcement_id": "CN001",
        "code": "sh.600030",
        "ann_date": "2026-04-30",
        "ann_ts": "2026-04-30T00:00:00+08:00",
        "ts_precision": "DATE_ONLY",
        "effective_trade_date": "2026-04-30",
        "first_seen_ts": None,
        "title": "关于拟回购股份1.5亿元的公告",
    }
    feat = parse_cninfo_row(row, TRADING_DATES)
    assert feat is not None
    # Skips Labor Day holiday 2026-05-01..2026-05-05 strictly to 2026-05-06
    assert feat.effective_trade_date == "2026-05-06"
    assert feat.effective_trade_date > feat.ann_date


def test_post_1440_first_seen_ts_defers_to_t_plus_1():
    # Observed at 14:40:00 BJT -> eligible for T (2026-05-06)
    eff_on_time = resolve_pit_effective_trade_date(
        ann_date="2026-05-06",
        ann_ts="2026-05-06T14:35:00+08:00",
        ts_precision="SUB_DAY",
        first_seen_ts="2026-05-06T14:40:00+08:00",
        trading_dates=TRADING_DATES,
    )
    assert eff_on_time == "2026-05-06"

    # Observed at 14:40:01 BJT (> 14:40:00 cutoff) -> MUST defer to T+1 (2026-05-07)
    eff_late = resolve_pit_effective_trade_date(
        ann_date="2026-05-06",
        ann_ts="2026-05-06T08:30:00+08:00",
        ts_precision="SUB_DAY",
        first_seen_ts="2026-05-06T14:40:01+08:00",
        trading_dates=TRADING_DATES,
    )
    assert eff_late == "2026-05-07"

    # UTC timestamp 06:45:00Z == 14:45:00+08:00 -> MUST defer to T+1 (2026-05-07)
    row_utc = {
        "announcement_id": "CN002",
        "code": "sz.000001",
        "ann_date": "2026-05-06",
        "ann_ts": "2026-05-06T12:00:00+08:00",
        "ts_precision": "SUB_DAY",
        "effective_trade_date": "2026-05-06",
        "first_seen_ts": "2026-05-06T06:45:00Z",
        "title": "关于中标重大合同3亿元的公告",
    }
    feat = parse_cninfo_row(row_utc, TRADING_DATES)
    assert feat is not None
    assert feat.effective_trade_date == "2026-05-07"
    assert feat.source_id == "CN002"


def test_subsecond_after_1440_defers_to_t_plus_1():
    eff_exact = resolve_pit_effective_trade_date(
        ann_date="2026-05-06",
        ann_ts="2026-05-06T09:00:00+08:00",
        ts_precision="SUB_DAY",
        first_seen_ts="2026-05-06T14:40:00.000+08:00",
        trading_dates=TRADING_DATES,
    )
    assert eff_exact == "2026-05-06"

    for subsec_ts in ("2026-05-06T14:40:00.001+08:00", "2026-05-06T14:40:00.500+08:00"):
        eff = resolve_pit_effective_trade_date(
            ann_date="2026-05-06",
            ann_ts="2026-05-06T09:00:00+08:00",
            ts_precision="SUB_DAY",
            first_seen_ts=subsec_ts,
            trading_dates=TRADING_DATES,
        )
        assert eff == "2026-05-07"


def test_corp_action_and_deterministic_reproducibility():
    cninfo_df = pd.DataFrame(
        [
            {
                "announcement_id": "A2",
                "code": "sz.000001",
                "ann_date": "2026-05-06",
                "ann_ts": "2026-05-06T19:00:00+08:00",
                "ts_precision": "SUB_DAY",
                "first_seen_ts": "2026-05-06T19:00:05+08:00",
                "title": "业绩预告：净利润预增60%",
            },
            {
                "announcement_id": "A1",
                "code": "sh.600030",
                "ann_date": "2026-04-30",
                "ann_ts": "2026-04-30T00:00:00+08:00",
                "ts_precision": "DATE_ONLY",
                "first_seen_ts": None,
                "title": "关于收到证监会立案调查风险提示公告",
            },
        ]
    )
    corp_df = pd.DataFrame(
        [
            {
                "code": "sh.600030",
                "ex_date": "2026-05-08",
                "plan_announce_date": "2026-04-29",
                "cash_div_per_share": 0.45,
                "bonus_shares_per_share": 0.0,
                "transfer_shares_per_share": 0.0,
            }
        ]
    )

    f1 = extract_event_features(cninfo_df, corp_df, TRADING_DATES)
    f2 = extract_event_features(cninfo_df.iloc[::-1], corp_df, TRADING_DATES)
    assert f1 == f2
    assert len(f1) == 3

    ca_feat = parse_corp_action_row(corp_df.iloc[0], TRADING_DATES)
    assert ca_feat is not None
    assert ca_feat.event_type == EventType.DIVIDEND_CALENDAR
    assert ca_feat.effective_trade_date == "2026-04-30"

    codes = ["sh.600030", "sz.000001"]
    panel = build_event_feature_panel(f1, TRADING_DATES, codes)
    assert panel.shape == (len(TRADING_DATES), len(codes), len(EVENT_TYPES_ORDER))
    # sh.600030 RISK_WARNING on 2026-05-06 is -1.0
    rw_idx = EVENT_TYPES_ORDER.index(EventType.RISK_WARNING)
    d_0506 = TRADING_DATES.index("2026-05-06")
    assert panel[d_0506, 0, rw_idx] == -1.0
    # Zero leakage onto earlier date 2026-04-30
    d_0430 = TRADING_DATES.index("2026-04-30")
    assert np.all(panel[d_0430, 0, rw_idx] == 0.0)
