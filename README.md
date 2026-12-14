<div align="center">

# TapeLock

**Zero-Trust China A-Share Main Board Market-Physics Engine, 1990–2026 PIT Lake, L1–L5 Self-Evolving Quant & MCP Arena**

[![Python](https://img.shields.io/badge/Python-3.10%2B-111214?style=flat-square)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/Lake-DuckDB%20%2B%20Parquet-111214?style=flat-square)](https://duckdb.org/)
[![Market](https://img.shields.io/badge/Universe-A--Share%20Main%20Board-111214?style=flat-square)](#l0--market-physics--19902026-pit-data-lake)
[![Live Dashboard](https://img.shields.io/badge/Dashboard-GitHub%20Pages-111214?style=flat-square)](https://wilson1030.github.io/TapeLock/)

[Live Dashboard](https://wilson1030.github.io/TapeLock/) · [System Architecture](#system-architecture-l0l5) · [L0–L5 Deep Dive](#layer-by-layer-specification) · [Daily Schedule](#automated-daily--weekend-schedule) · [CLI Quickstart](#cli-quickstart)

</div>

---

**TapeLock** is a local, zero-trust quantitative research, validation, and shadow-execution engine for China A-share Main Board equities (`sh.60xxxx` / `sz.00xxxx`) plus `0%`-yield Cash, built exclusively on free public retail data (BaoStock + CNINFO + Tencent quotes).

Rather than hard-coding arbitrary drawdown caps, sector limits, or hand-tuned heuristics, TapeLock enforces **only genuine exchange physics** (`Decimal` accounting, T+1 FIFO unlocking, 100-share lots with full odd-lot sells, bitemporal price limits including the `2026-07-06` ST `±10%` transition, symmetric limit-up/down locks, ex-rights reference pricing, and holding-period individual dividend tax booked at sell fill) and gates every candidate strategy through a five-layer anti-overfitting funnel (`L1` → `L5`).

> **中文简介**：TapeLock 是一套基于免费公开数据与纯 A 股主板市场物理规则的自进化量化回测、盲测锁箱与双轨影子盘系统。系统涵盖 1990–2026 年本地 DuckDB/Parquet 无未来函数（PIT）历史湖、L1 股票池与事件特征工厂、L2 AST 匿名张量进化沙盒、L3 一次性盲测锁箱与双对照 `J(π)` 仲裁、L4 双轨（10 万 Track A / 3,000 元 Track B）影子竞技场与只读看板，以及 L5 原生 MCP 交易/复盘服务。

---

## System Architecture (L0–L5)

```mermaid
flowchart TB
    subgraph L0["L0 · Market Physics & 1990–2026 PIT Data Lake"]
        direction LR
        LAKE["DuckDB + Parquet PIT Lake<br/>fact_daily_bfq (14.9M rows)<br/>dim_instrument (3,490 stocks)<br/>fact_corp_actions · fact_financials_pit · fact_cninfo_events"]
        PHYS["Stateless Matcher & Exchange Rules<br/>engine.py · rules.py · corp_actions.py<br/>Decimal ROUND_HALF_UP · T+1 FIFO · ±10% / ST · Dividend Tax"]
    end

    subgraph L1["L1 · PIT Universe, Regime & Event Feature Factory"]
        direction LR
        UNI["universe.py<br/>Main Board Filter (>=60d, >=2 RMB, >=80M 20d Med Amt)<br/>Lagged Main-Board Regime (dd_120d, panic, liq_stress)"]
        EVT["events.py<br/>CNINFO Event Features (ev_*)<br/>Date-only -> T+1 Deferral · Live -> first_seen_ts"]
    end

    subgraph L2["L2 · AST-Sanitized Anonymous-Tensor Sandbox"]
        direction LR
        STRAT["strategies/<br/>Seed Library · passive_null Rebalancer<br/>SQLite StrategyRegistry (Pinned source_sha256)"]
        SBX["sandbox.py & research.py<br/>AST Whitelist · Prefix Causality · Asset Permutation<br/>Purged WFCV · 4x Stress Matrix · DSR >= 0.95 · PBO <= 0.20"]
    end

    subgraph L3["L3 · One-Shot Blind Lockbox & Auto-Demotion"]
        direction LR
        LOCK["judge.py & TrialLedger (Append-Only)<br/>Adaptive Weekly Cap (2/6 Bootstrap · 1/3 Steady)<br/>60-Session Cohort Lockbox · Dual-Control J(pi) > 0"]
        EPROC["3-Stream e-Process Monitor<br/>Anytime-Valid Degradation Guardrail<br/>Auto-Demote -> DEMOTED_SELL_ONLY"]
    end

    subgraph L4["L4 · Dual-Track Shadow Arena & Read-Only Dashboard"]
        direction LR
        SHAD["shadow.py · action_card.py · scheduler.py<br/>Track A (100k RMB) · Track B (3,000 RMB, <=29.50, 2.05% hurdle)<br/>08:45 Preview · 14:40 Action Card · 15:30 EOD Settle"]
        UI["dashboard.py · publish.py · intel.py<br/>Read-Only SQLite · Strategy Funnel · 15-Term Glossary<br/>WSCN / CCTV Intel · Isolated gh-pages Publish"]
    end

    subgraph L5["L5 · Autonomous AI Traders & Strategy Refiner (MCP)"]
        direction LR
        BOTS["bot_runner.py<br/>10 AI Traders (A1–A7, B1–B3) + Refiner (S1)<br/>Idempotent bot_window_runs · Headless Orca Dispatch"]
        MCP["mcp_trader.py · mcp_refiner.py<br/>Portfolio / Quotes / Orders / Playbooks<br/>Postmortem / L1–L3 Audit / Promotion Gate"]
    end

    L0 --> L1 --> L2 --> L3 --> L4
    L5 <--> L4
    L5 -.-> L3
```

---

## Strategy Lifecycle & Zero-Manual-Gate Funnel

Once a candidate strategy is registered, progression from `L1/L2` through `L3` into the `L4` Shadow Arena is **fully automated** (no manual approval clicks), bounded strictly by deterministic statistical gates and weekly trial quotas:

```mermaid
stateDiagram-v2
    [*] --> L1_L2_PENDING: Register Candidate (seed / bot / research)
    L1_L2_PENDING --> L2_REJECTED: Fails AST / Causality / Permutation / DSR<0.95 / PBO>0.20
    L1_L2_PENDING --> L2_PASSED: Passes All L1/L2 Gates
    L2_PASSED --> QUEUED_WEEKLY_CAP: ISO-Week Cap Reached (2/6 Bootstrap or 1/3 Steady)
    QUEUED_WEEKLY_CAP --> L3_BLIND_LOCKBOX: Next Available ISO Week
    L2_PASSED --> L3_BLIND_LOCKBOX: Reserve Weekly Slot (Max 3 / Cohort, >=60 Sessions)
    L3_BLIND_LOCKBOX --> L3_REJECTED: J(pi) <= 0 vs passive_null or incumbent (Single-Burn Logged)
    L3_BLIND_LOCKBOX --> SHADOW_CHALLENGER: J(pi) > 0 -> Bind Pinned source_sha256 & Trade 14:40
    SHADOW_CHALLENGER --> ACTIVE_INCUMBENT: Passes Execution Gate (Track B: 5d+1 / Track A: 10d+2) & Beats Incumbent
    ACTIVE_INCUMBENT --> DEMOTED_SELL_ONLY: 3-Stream e-Process Triggered (alpha = 0.01)
    DEMOTED_SELL_ONLY --> [*]: Liquidate Existing Lots Only (No New Buys)
```

---

## Layer-by-Layer Specification

### L0 — Market Physics & 1990–2026 PIT Data Lake

**Modules:** `tapelock/engine.py`, `tapelock/rules.py`, `tapelock/corp_actions.py`, `tapelock/replay.py`, `tapelock/lake.py`

Historical replay (`replay.py`), sandbox backtesting (`sandbox.py`), and live shadow settlement (`shadow.py`) all execute through the exact same pure stateless matcher `try_match(order, bar_or_tick, portfolio_state, limit_regime)` and sole state mutator `apply_fill(...)`.

#### Exchange Physics Rules
| Rule | Implementation Detail |
|---|---|
| **Universe** | Shanghai & Shenzhen Main Board only (`sh.60xxxx` / `sz.00xxxx`) + `0%`-yield Cash. No ChiNext, STAR, BSE, ETFs, or convertible bonds in v1. |
| **Precision** | Exact `Decimal` (`ROUND_HALF_UP`) accounting throughout cash, positions, fees, and NAV. |
| **T+1 & Lot Sizing** | FIFO lot tracking; session-start unlock `sellable = total_qty - bought_today`; buys in 100-share lots; full odd-lot sell supported; **same-day sell-before-buy** execution ordering. |
| **Bitemporal Price Limits** | `1990-12-19 .. 1996-12-15`: no limit · `1996-12-16+`: `±10%` · `1998-04-22 .. 2026-07-05`: ST/`*ST` `±5%` · `>= 2026-07-06`: ST/`*ST` **`±10%`** · Post-2023 registration IPO first 5 trading days, delisting-arrangement day-1, and relisting day-1: no limit. |
| **Limit Locks & Closing Auction** | Symmetric limit-up buy lock (`low >= limit_up` or `close >= limit_up`) and limit-down sell lock (`high <= limit_down` or `close <= limit_down`); `14:57–15:00` closing auction matching. |
| **Corporate Actions & Dividend Tax** | Ex-rights reference pricing on unadjusted (`bfq`) bars; exchange-specific bonus-share unlock (`sz` on ex-date `R`, `sh` on `R+1`); China individual dividend tax (`20%` `<= 1m`, `10%` `<= 1y`, `0%` `> 1y`) booked strictly at **SELL fill** against FIFO lot holding days. |
| **Transaction Costs** | Commission `0.025%` (`min 5.00 RMB` per order), sell-only stamp duty `0.05%`, transfer fee `0.001%`, plus configurable slippage and ADV participation cap (`<= 1.0%` of 20d median turnover). |

#### PIT Historical Lake Schema (`data/lake/ashare_lake.duckdb` + Parquet)
| Table / Partition | Source | Verified Scale | PIT / Integrity Guarantee |
|---|---|---|---|
| `fact_daily_bfq/year=YYYY` | BaoStock | `14,899,392` rows (`1990-12-19`–present) | Unadjusted `bfq` OHLCV, `turn`, `tradestatus`, cleaned `is_st_clean` (`< 1998-04-22` forced `0`), `ex_rights_ref_price`. Tencent `qt.gtimg.cn` spot-check before atomic commit. |
| `dim_instrument.parquet` | BaoStock | `3,490` Main Board symbols | Active + delisted `sh.60`/`sz.00` with exchange prefix binding (`sh.000001` index never leaks into `sz.00xxxx`); refreshed daily. |
| `dim_calendar.parquet` | BaoStock | `13,142` calendar days | Full SSE/SZSE trading calendar queried by `calendar_date`. |
| `fact_corp_actions.parquet` | BaoStock | `50,283` records | Dividends, splits, and adjustment factors for exact ex-date rebasing. |
| `fact_financials_pit.parquet` | BaoStock | `64,669` records (`2007`–present) | Indexed strictly by `pubDate` with `totalShare` & `liqaShare` for PIT free-float cap; incremental quarter checkpointing. |
| `fact_cninfo_events/year=YYYY` | CNINFO | `392,868` announcements | Date-only historical rows deferred to `T+1`; forward rows stamped with `first_seen_ts`; HTTP 403 3-strike circuit breaker degrades non-fatally so BaoStock daily commits never block. |

---

### L1 — PIT Universe, Lagged Regime & Event Feature Factory

**Modules:** `tapelock/universe.py`, `tapelock/events.py`

1. **Buy-Universe Hard Filters** (blocks **new buys only**; existing holdings that turn ST, suspended, or delisting automatically route through a `sell-only` exit path):
   - Main Board (`sh.60xxxx` / `sz.00xxxx`) only;
   - Listed for at least **`60` trading days** (`DEFAULT_MIN_LISTED_TRADING_DAYS = 60`);
   - Raw close **`>= 2.00 RMB`** (`DEFAULT_MIN_RAW_CLOSE = 2.00`);
   - 20-day median daily turnover **`>= 80,000,000 RMB`** (`DEFAULT_MIN_MEDIAN_AMOUNT_20D = 80_000_000`);
   - Not suspended and not ST/`*ST` on `trade_date`.
2. **Anonymous Feature Panel** (strategies never see raw ticker symbols or calendar dates):
   - **10 numeric & lagged Main-Board macro features**: `ret_1d`, `ret_5d`, `ret_20d`, `vol_20d`, `ma_ratio_20d`, `amount_ratio_20d`, `turn`, `mb_lagged_dd_120d`, `mb_lagged_panic` (respecting the `2026-07-06` ST `-9.5%` vs `-4.5%` limit-down threshold), `mb_lagged_liq_stress`.
   - **Event features (`ev_*`)**: Structured CNINFO disclosure signals strictly aligned to `effective_trade_date`.

---

### L2 — AST-Sanitized Anonymous-Tensor Evolution Sandbox

**Modules:** `tapelock/sandbox.py`, `tapelock/strategies/{protocol,seeds,passive_null,registry}.py`, `tapelock/research.py`

Every candidate strategy must pass **four consecutive verification gates** before it is eligible for L3:

1. **Static AST Security & Leakage Audit (`audit_policy_ast`)**:
   - Rejects any string literal matching stock codes (`sh/sz/bj` or `60/00/30/68xxxx`), years (`1990..2035`), or dates (`YYYY-MM-DD`); only safe feature-key identifiers (`^[a-z][a-z0-9_]{0,31}$`) are permitted.
   - Forbids all `import` statements, decorators, `*args`/`**kwargs`, underscore/dunder names, and I/O/time/reflection builtins (`os`, `sys`, `time`, `datetime`, `pandas`, `duckdb`, `sqlite3`, `requests`, `eval`, `exec`, `open`, `print`).
   - Permits only pure tensor math (`np.*` whitelist) and time-series / cross-sectional factor DSL (`ts_mean`, `ts_std`, `ts_sum`, `ts_max`, `ts_min`, `ts_delta`, `ts_delay`, `ts_rank`, `cs_rank`, `cs_zscore`, `cs_demean`, `cs_top_k`, `softmax`).
2. **Dynamic Anti-Cheating Checks**:
   - **Prefix Causality (`check_prefix_causality`)**: Perturbs all features after day `t` and verifies signals on `<= t` remain bit-identical (zero look-ahead).
   - **Asset-Permutation Invariance (`check_asset_permutation_invariance`)**: Permutes asset columns randomly and verifies output weights permute identically (zero index memorization).
3. **4-Scenario Stress Matrix & Historical Regime Replays**:
   - Evaluated across `cap100_slip15` (`1.0%` ADV / `15 bps`), `cap050_slip15` (`0.5%` / `15 bps`), `cap100_slip40` (`1.0%` / `40 bps`), and `cap050_slip40` (`0.5%` / `40 bps`).
   - Stress-tested on four historical A-share regimes: `2015_crash`, `2018_bear`, `2021_rotation`, `2024_microcap_shock`.
4. **Anti-Overfitting Statistical Gates**:
   - **Purged / Embargoed Walk-Forward CV** preventing train/test boundary leakage;
   - **Deflated Sharpe Ratio (`DSR >= 0.95`)** penalizing cumulative trial count;
   - **Probability of Backtest Overfitting (`PBO <= 0.20`)** via CSCV.

#### Built-In Seed Library & Registry (`tapelock/strategies/`)
- **4 AST-clean seed strategies**: `momentum_20d`, `mean_reversion_5d`, `volume_price_trend`, `fundamental_event_composite`.
- **`passive_null` benchmark rebalancer**: Deterministic equal-weight liquid Main Board basket (Track A) and single-slot `<= 29.50 RMB` benchmark (Track B) executed automatically at `15:30`.
- **`StrategyRegistry` (SQLite WAL)**: Persists candidates, per-stage verdicts keyed by `(strategy_id, source_sha256)`, and immutable pinned bindings (`source_sha256` + frozen `source_code`) so modified code can never bypass L3 under an existing binding.

---

### L3 — One-Shot Blind Cohort Lockbox & Auto-Demotion Guardrail

**Modules:** `tapelock/judge.py`, `tapelock/research.py`

| Mechanism | Specification |
|---|---|
| **Dual-Control Objective `J(π)`** | Synchronized circular moving-block bootstrap simultaneous one-sided `(1 - α)` lower confidence bound (`α = 0.05`) on paired daily net log-growth uplift against **both** `passive_null` and the active `incumbent` (or `0%` Cash) across all stress scenarios. Requires `J(π) > 0`. |
| **One-Shot 60-Session Blind Lockbox** | Minimum `DEFAULT_LOCKBOX_DAYS = 60` sessions (shorter history returns non-consuming `INSUFFICIENT_LOCKBOX_HISTORY`). Append-only SQLite `TrialLedger` enforces `BEFORE UPDATE` and `BEFORE DELETE` abort triggers on `lockbox_burns`, `cohort_seals`, and `cohort_consumptions`. |
| **Adaptive ISO-Week Trial Caps** | **Bootstrap** (no active incumbent on either track): `2` per bot / `6` global per ISO week. **Steady-State** (any active incumbent): `1` per bot / `3` global per ISO week. Maximum `MAX_COHORT_CANDIDATES = 3` per sealed cohort. Overflow queues cleanly without burning lockbox. |
| **3-Stream e-Process Auto-Demotion** | Continuously monitors live/shadow absolute return, excess return vs `passive_null`, and risk/execution integrity (`α = 0.01`). Crossing the e-process threshold automatically transitions the arm to `DEMOTED_SELL_ONLY`. |

---

### L4 — Dual-Track Shadow Arena, Automated Execution & Read-Only Dashboard

**Modules:** `tapelock/shadow.py`, `tapelock/action_card.py`, `tapelock/scheduler.py`, `tapelock/intel.py`, `tapelock/dashboard.py`, `tapelock/publish.py`

| Track | Capital | Execution Constraints | Role |
|---|---|---|---|
| **Track A** | `100,000 RMB` | Multi-position Main Board portfolio, real fees & T+1 | Main exploration track (`A1`–`A7` + quant `incumbent`/`challenger`/`passive_null`) |
| **Track B** | `3,000 RMB` | Single-slot (`MAX_SLOT_1_OCCUPIED`), price `<= 29.50 RMB`, `2.05%` minimum cost hurdle | Micro-capital live-feasibility check under `5 RMB` min-commission & 100-share lot friction |

- **Automated `14:40` Execution & `15:30` Settlement**: `make_default_plan_provider` reads active pinned Track A/B bindings + trailing PIT features + live Tencent `qt.gtimg.cn` quotes to produce real `14:40` execution cards (falling back cleanly to `HOLD` if no strategy is bound). `make_default_orders_provider` generates `passive_null` and bound challenger orders for `15:30` settlement.
- **Read-Only Dashboard (`dashboard.py` & `publish.py`)**:
  - Connects via `mode=ro` SQLite URI, loopback-only local HTTP server (`127.0.0.1:8780`), XSS-safe HTML/JSON/Markdown rendering, gzip-base64 payload compaction.
  - Displays Track A before Track B, Strategy Evolution Funnel (`L1/L2` → `L3` → `Shadow`), vacant vs bound incumbent/challenger slot attribution, OOS trading day counts, 15-term 3-part inline glossary popovers (`是什么 / 用来判断什么 / 好坏标准`) + categorized「指标说明」modal, live WallstreetCN flashes, CCTV News Broadcast briefings, holding-stock announcements, and K-line modals.
  - Publishes static `index.html` + `version.json` to an isolated `gh-pages` branch checkout outside the source worktree.

---

### L5 — Autonomous AI Traders & Strategy Refiner (MCP)

**Modules:** `tapelock/bot_runner.py`, `tapelock/mcp_trader.py`, `tapelock/mcp_refiner.py`, `scripts/cutover_from_ashare_sim.ps1`

- **Bot Roster**: 10 autonomous trading bots (`A1`–`A7` on Track A, `B1`–`B3` on Track B) plus `S1` (Chief Empirical Experience Refiner), sharing the exact same `shadow.db` ledger and `try_match` physics as quantitative code strategies.
- **Idempotent Headless Dispatch (`bot_runner.py`)**: Records `(trade_date, window_name, bot_id)` in `bot_window_runs` to prevent double execution across restarts, isolates per-bot failures, exits non-zero on dispatch errors, and dispatches headlessly via `orca bot chats` / `orca agent send` when running under Windows Task Scheduler without `ORCA_TERMINAL_HANDLE`.
- **Native MCP Servers**:
  - `tapelock mcp-trader`: `get_my_portfolio`, `get_live_quotes`, `submit_order` (including `LIMIT`, `MARKET`, `OPEN_RANGE`, `RANGE`, `PRICE_BELOW`, `PRICE_ABOVE`, `CLOSING_AUCTION` with immediate Track B & odd-lot validation), `cancel_order`, `get_intel_briefings`, `update_strategy_playbook`.
  - `tapelock mcp-refiner`: `get_daily_battle_report_data`, `save_review_report`, `check_promotion_gate` (verifying sealed cohort lockbox receipts), and `TrialLedger` audit tools.

---

## Automated Daily & Weekend Schedule

All Windows scheduled tasks launch silently via `wscript.exe` + `scripts/launch_hidden.vbs` (zero console window popups) and respect the China A-share statutory holiday calendar (`dim_calendar.calendar_date`):

| Beijing Time | Task | Action |
|---|---|---|
| `08:20` (Mon–Fri) | `TapeLock_Bots_Morning_0820` | Wake 10 AI trading bots for pre-market analysis & order placement |
| `08:40`–`15:55` (15m) + `09:31` | `TapeLock_Intraday_Tick` | `08:45` preview → `09:31` open window → live quote persistence & WSCN/announcement refresh → `14:40` action card → `15:30` EOD settle + `passive_null` rebalance → single mutex-locked `gh-pages` publish |
| `10:30` / `13:30` (Mon–Fri) | `TapeLock_Bots_Intraday_*` | Mid-morning & afternoon AI bot review windows |
| `15:15` (Mon–Fri) | `TapeLock_Bots_Postclose_1515` | Post-close bot review & `S1` playbook synthesis |
| `18:05` (`20:05` retry) | `TapeLock_Daily_Lake_Ingest` | BaoStock daily BFQ, `dim_instrument` refresh, corp actions, incremental quarterly financials + CNINFO (403 circuit-breaker protected) |
| `18:30` (`20:45` retry) | `TapeLock_EOD_Promotion` | Verify same-date lake commit → run `run_auto_funnel` (`L1/L2` → `L3` blind lockbox) → challenger promotion & e-process demotion check → publish |
| `19:45` / `20:45` (Daily) | `TapeLock_Evening_Intel` | Macro flashes & market breadth collection |
| `21:30`–`23:30` (20m retry) | `TapeLock_CCTV_Evening` | CCTV News Broadcast scraping with remote `gh-pages` verification |
| `11:30` / `18:30` (Sat–Sun) | `TapeLock_Intraday_Tick` | Weekend midday & review reconciliation + dashboard publish |

---

## Installation

Requires Python `>= 3.10`.

```bash
git clone https://github.com/Wilson1030/TapeLock.git
cd TapeLock
pip install -e ".[dev]"
```

---

## CLI Quickstart

```bash
# 1. Build or incrementally update the 1990–2026 PIT lake
tapelock lake --smoke
tapelock lake --full
tapelock lake --daily

# 2. Run L1/L2 walk-forward backtest, L3 blind lockbox judge, or batch evolution
tapelock backtest --strategy momentum_20d --start 2024-01-01 --end 2026-06-30
tapelock judge --strategy momentum_20d --lockbox-start 2026-07-01 --lockbox-end 2026-12-11 --track A
tapelock evolve --start 2024-01-01 --end 2026-06-30 --lockbox-start 2026-07-01 --lockbox-end 2026-12-11

# 3. 60-day Shadow Arena: 08:45 preview, 14:40 action card, and 15:30 EOD settlement
tapelock shadow --preview-0845 --trade-date 2026-12-14
tapelock shadow --card-1440 --trade-date 2026-12-14 --symbols sh.600030,sz.000001
tapelock shadow --settle --trade-date 2026-12-14 --symbols sh.600030,sz.000001

# 4. Build standalone dashboard HTML, serve locally (127.0.0.1:8780), or publish to gh-pages
tapelock dashboard --build --output data/dashboard.html
tapelock dashboard --serve
tapelock publish --html data/dashboard.html --branch gh-pages --dry-run

# 5. Unified scheduler & L5 AI bot windows
tapelock schedule --step premarket_0845 --trade-date 2026-12-14 --dry-run
tapelock schedule --loop --interval 30
tapelock bots --window status --trade-date 2026-12-14

# 6. Start stdio MCP servers for AI traders and strategy refiner
tapelock mcp-trader --shadow-db data/shadow.db --bot-id A1
tapelock mcp-refiner --ledger-db data/trial_ledger.db --shadow-db data/shadow.db
```

---

## Repository Layout

```text
TapeLock/
├── tapelock/
│   ├── engine.py          # L0 pure stateless matcher (try_match / apply_fill)
│   ├── rules.py           # L0 bitemporal exchange price limits, fees, lot rules
│   ├── corp_actions.py    # L0 ex-rights rebasing & holding-period dividend tax
│   ├── replay.py          # L0 tick-covered historical replay parity check
│   ├── lake.py            # L0 1990–2026 DuckDB + Parquet PIT lake & BaoStock/CNINFO sync
│   ├── universe.py        # L1 PIT buy-universe filter & lagged Main-Board regime series
│   ├── events.py          # L1 CNINFO event feature panel with T+1 / first_seen_ts guards
│   ├── strategies/        # L2 strategy protocol, 4 AST-clean seeds, passive_null, SQLite registry
│   ├── sandbox.py         # L2 AST whitelist, causality/permutation checks, WFCV, stress matrix
│   ├── judge.py           # L3 one-shot 60d blind lockbox, J(pi) bootstrap, weekly caps, e-process
│   ├── research.py        # L2/L3 end-to-end backtest, judge, evolve, auto-funnel & live providers
│   ├── shadow.py          # L4 dual-track ShadowLedger (Track A / Track B) & EOD settlement
│   ├── action_card.py     # L4 08:45 preview & 14:40 manual/auto execution card builder
│   ├── scheduler.py       # L4 unified intraday/EOD/weekend scheduler & auto-funnel wiring
│   ├── intel.py           # L4 WallstreetCN, CCTV News Broadcast & market breadth ingestion
│   ├── dashboard.py       # L4 read-only HTML5 dashboard, strategy funnel & 15-term glossary
│   ├── publish.py         # L4 isolated gh-pages static publisher
│   ├── bot_runner.py      # L5 headless 10-bot + S1 refiner window runner
│   ├── mcp_trader.py      # L5 trader MCP server
│   ├── mcp_refiner.py     # L5 refiner MCP server
│   ├── migrate.py         # Legacy ledger idempotent migration
│   └── cli.py             # Unified tapelock CLI entrypoint
├── scripts/
│   ├── install_windows_scheduler.ps1  # Registers silent Windows Task Scheduler jobs
│   ├── run_daily_tick.ps1             # Mutex-protected scheduler & gh-pages publisher wrapper
│   ├── launch_hidden.vbs              # Zero-window WScript launcher
│   └── cutover_from_ashare_sim.ps1    # Fail-closed cutover & rollback script
└── tests/                 # 339+ offline unit & integration tests across L0–L5
```

---

## Verification

```bash
pytest -q -k "not test_smoke_lake_cold_build_and_checkpoint_resume_and_duckdb"
```
