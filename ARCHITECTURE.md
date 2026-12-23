# Architecture

This page explains how InvestiGate works today: every part, why it is built that way, and what
can go wrong. It is written for people studying the project and for AI coding tools working on
it. If the code and this page disagree, the code is right and this page needs a fix.

Last checked against the code: 2026-12-23.

**Contents**

- [1. The whole system](#1-the-whole-system)
- [2. Before any model call](#2-before-any-model-call)
- [3. One run](#3-one-run)
- [4. Where the data comes from](#4-where-the-data-comes-from)
- [5. Which model answers](#5-which-model-answers)
- [6. The gate](#6-the-gate)
- [7. Deploy and weekly refresh](#7-deploy-and-weekly-refresh)
- [8. Evals](#8-evals)
- [9. Limits and memory](#9-limits-and-memory)
- [10. Code map](#10-code-map)
- [11. Rules that must stay true](#11-rules-that-must-stay-true)
- [12. Not built, and known weak spots](#12-not-built-and-known-weak-spots)

## 1. The whole system

A visitor picks one Indian stock and asks one question. An agent looks up data with read-only
tools and drafts a short report. A second model call argues against the draft. Then plain code
checks both. The visitor sees the report only if it passes.

```mermaid
flowchart TD
    V["Visitor's browser"] -->|"stock + question"| W["Web app<br/>checks and limits"]
    H["GitHub<br/>tests, weekly refresh"] -.->|"deploys"| W
    W --> A["Agent<br/>analyst and critic"]
    A <-->|"prompts, replies"| M["Models<br/>7 free Gemini models"]
    A <-->|"calls, results"| T["Tools<br/>4, read-only"]
    A -->|"draft + critique"| G["Gate<br/>plain code"]
    T <--> S["Data sources<br/>Yahoo, Google News,<br/>Screener, saved copies"]
    G -->|"passes"| R["Report and steps,<br/>shown in the browser"]
```

| Part | Job | Main file |
|---|---|---|
| Web app | Checks the request, applies limits, streams each step to the browser | `src/investigate/web/app.py` |
| Agent | Runs the steps in a fixed graph | `src/investigate/agent/graph.py` |
| Models | Write the draft and the critique | `src/investigate/agent/fallback.py` |
| Tools | Fetch data for one stock and do all the arithmetic | `src/investigate/agent/tools.py`, `src/investigate/agent/market_data.py` |
| Data sources | Public pages and feeds, plus copies stored in the repository | `src/investigate/agent/market_data.py`, `src/investigate/agent/snapshot.py` |
| Gate | Checks numbers, links and wording before anything is shown | `src/investigate/agent/gate.py` |
| GitHub | Runs the tests, refreshes the weekly data, lets Render deploy | `.github/workflows/` |

**The main idea:** the model writes, but code decides. The model chooses which tools to call
and what to say. Code decides which stock it may look up, how long it may run, and whether the
visitor sees the result.

## 2. Before any model call

Most bad requests are refused here, before they cost a model call.

```mermaid
flowchart TD
    R["POST /api/research"] --> B["Right shape?"]
    B -- no --> E422["422"]
    B -- yes --> F["Valid symbol format?"]
    F -- no --> E400["400"]
    F -- yes --> K["Model key set?"]
    K -- no --> E503a["503"]
    K -- yes --> L["Within the limits?"]
    L -- no --> E429["429 + when to retry"]
    L -- "yes, run counted" --> D["Stock found?"]
    D -- "no such stock" --> E404["404, run given back"]
    D -- "sources down" --> E503b["503, run given back"]
    D -- yes --> RUN["Start the run and<br/>stream each step"]
```

**In order**

1. **Shape.** `ResearchRequest` accepts a stock and exactly one question: a preset (`risk`,
   `valuation`, `changes`) or the visitor's own words, up to 200 characters.
2. **Symbol.** `normalize_ticker` trims, upper-cases and drops `.NS` or `.BO`. Only letters,
   digits, `&` and `-` are allowed, up to 15 characters.
3. **Model key.** `get_llm` returns nothing if the provider's key is not set.
4. **Limits.** `RunLimiter.try_start` checks three things in this order: runs in progress, runs
   today by everyone, runs today by this visitor. If all pass, it counts the run and hands out
   a slot.
5. **Stock lookup.** The app fetches the stock's fundamentals. This proves that the stock exists
   and leaves the result in the cache for the agent.
6. **Stream.** `research_stream` sends server-sent events: many `trace` events, then one
   `report` or `error`. The slot is freed at the end.

If the visitor closes the page, the step in progress finishes, no further step starts, and the
slot is freed.

**Why it is built this way**

- The stock lookup comes before the model, so a typing mistake costs no tokens. The visitor
  also gets the run back (`Slot.refund`).
- The lookup comes after the limits, so at most two lookups run at once, however many requests
  arrive.
- Steps are streamed because a run takes several seconds. The visitor sees what the agent is
  doing instead of a spinner.

**What can go wrong**

- A visitor is identified by address (`visitor_id`): a CDN header, else the first forwarded
  address, else the socket address. Some of these can be faked, so the per-visitor limit is
  best effort. The daily total does not depend on it.
- The stock lookup has no overall time limit of its own, and it holds a slot while it waits.

**Files:** `src/investigate/web/app.py`, `src/investigate/web/research.py`,
`src/investigate/agent/limits.py`, `src/investigate/web/templates/research.html`

## 3. One run

The agent is a LangGraph graph with seven steps. Each step is a plain Python function inside
`build_graph`. LangGraph only connects them and merges what they return.

```mermaid
flowchart TD
    S(["Start"]) --> AN["analyst<br/>(model)"]
    AN -- "asks for tools" --> TO["tools<br/>(code)"]
    TO -- "results" --> AN
    AN -- "draft" --> CR["critic<br/>(model)"]
    CR --> GA{"gate<br/>(code)"}
    GA -- "passes" --> FI["finalize<br/>(code)"]
    GA -- "fails, first time" --> RE["repair<br/>(model)"]
    RE --> CR
    AN -- "draft has the wrong shape" --> RE
    AN -- "question is off topic" --> FI
    GA -- "fails after a repair" --> FA["fail<br/>(code)"]
    FI --> OK(["Report"])
    FA --> NO(["Error, trace shown"])
```

Not drawn, to keep it readable: a model error or the 90-second deadline sends analyst, tools,
critic or repair straight to **fail**.

**In order**

1. **analyst.** Gets its rules, the stock and the question. It either asks for tools or writes a
   draft as JSON: summary, findings, risks and the news items it used. It gets at most 6 turns.
   On the last turn it is given no tools and is told to write the report.
2. **tools.** Runs each requested tool. A failure or a refusal goes back to the analyst as data,
   so it costs a turn instead of crashing the run.
3. **critic.** A separate model call with its own prompt. It sees only the draft and the tool
   results, not the visitor's question, and must give at least one counterpoint.
4. **gate.** Checks the draft and the critique in code. See [section 6](#6-the-gate).
5. **repair.** The analyst gets the exact list of errors and rewrites the draft once, without
   tools. The new draft goes back through the critic and the gate.
6. **finalize.** Builds the report: text, sources, data dates, disclaimer. An off-topic question
   gets a fixed reply here, and none of the model's own text is shown.
7. **fail.** Records the reason. The visitor sees the steps and the reason, never the unchecked
   report.

**A real run** (TCS, "What changed recently?", live site, 2026-12-22)

| Step | What happened | Time |
|---|---|---|
| analyst | Asked for price history and recent news | 1.5 s |
| tools | Price history, then news | 0.3 s + 0.6 s |
| analyst | Wrote the draft | 1.3 s |
| critic | Gave 4 counterpoints | 3.4 s |
| gate | 11 of 11 numbers matched the data | 7 ms |

**What the run remembers** (`RunState` in `src/investigate/agent/state.py`)

| Field | What it holds | Written by |
|---|---|---|
| `messages` | The analyst's conversation; only added to | analyst, tools, repair |
| `results` | Successful tool results; only added to | tools |
| `trace` | The steps the visitor sees; only added to | every step except finalize |
| `turns`, `repairs` | Counters for the two loops | analyst; repair |
| `draft`, `critique` | The latest version of each | analyst and repair; critic |
| `gate_errors` | Why the last check failed | gate, analyst, repair |
| `deadline` | When the run must stop | set at the start |
| `report`, `error` | How the run ended | finalize; any step that fails |

**Why it is built this way**

- **LangGraph, not a hand-written loop.** The run has branches, a loop and a single retry. As a
  graph, every path is written down in one place and each step can be tested alone. The cost is
  one more dependency.
- **A separate critic.** A model asked to criticise its own draft in the same conversation can
  end up defending it. A fresh call with a different job does not have that history.
- **One repair, then stop.** One retry fixes small slips. Unlimited retries would cost time and
  quota, and could end in a wrong report that happens to pass.
- **The visitor's question is a user message,** not part of the system rules, so it cannot
  easily rewrite them.

**What can go wrong**

- The critic's reply is not valid JSON. It counts as an empty critique, so the gate fails it and
  the one repair is used up.
- A tool that takes over 10 seconds is abandoned. Its thread may keep running in the background,
  because Python cannot stop a thread.

**Files:** `src/investigate/agent/graph.py`, `src/investigate/agent/state.py`,
`src/investigate/agent/prompts.py`, `src/investigate/agent/tools.py`

## 4. Where the data comes from

Each tool has its own list of sources and stops at the first one that works. "Saved copy" means
a fixed file that exists only for RELIANCE, TCS, HDFCBANK, INFY and ITC.

```mermaid
flowchart LR
    subgraph P["get_price_history"]
        direction LR
        P1["Yahoo, via yfinance"] --> P2["Yahoo chart service"] --> P3["Saved copy"]
    end
    subgraph N["get_recent_news"]
        direction LR
        N1["Google News feed"] --> N2["Saved copy"]
    end
    subgraph I["get_financials"]
        direction LR
        I1["Weekly copy,<br/>up to 10 days old"] --> I2["Screener.in, live"] --> I3["Saved copy"] --> I4["Older weekly copy"]
    end
    subgraph F["get_fundamentals"]
        direction LR
        F1["Yahoo quote service,<br/>via yfinance"] --> F2["Yahoo chart service<br/>+ per-share figures"] --> F3["Saved copy"]
    end
```

| Tool | What it returns |
|---|---|
| `get_fundamentals` | Name, sector, price, P/E, market cap, 52-week range, distance below the high |
| `get_price_history` | Returns over 1, 6 and 12 months, and yearly volatility |
| `get_recent_news` | Up to 8 headlines with publisher, date and link |
| `get_financials` | Sales and profit growth, ROE, ROCE, book value, dividend yield, debt |

**How it works**

- **NSE first, then BSE,** for every Yahoo lookup.
- **Price history** tries the chart service only when yfinance returns nothing. If yfinance
  raises an error, the code goes straight to the saved copy.
- **Per-share figures.** Yahoo's chart service has no P/E or market cap. The code works them out:
  live price ÷ stored earnings per share, and live price × stored share count. A weekly copy up
  to 10 days old is used first, then Screener live, then an older weekly copy.
- **The weekly copy** covers the Nifty 200. It holds financials, never prices. It ships inside
  the app as a file.
- **Day cache.** A live result is kept in memory until the UTC day ends.
- **Failure memory.** A source that failed for a stock is not asked again for 5 minutes.
- **Labels.** Every result says `live`, `weekly` or `saved`, with a date. The page shows them, so
  old data is never passed off as new.

**Why it is built this way**

- Yahoo's quote service and Screener often refuse cloud servers. That is why there are
  fallbacks at all.
- Financials change about once a quarter, so a week-old copy loses almost nothing. Prices change
  every minute, so they are never stored in the weekly copy.
- All arithmetic is in Python. A model can get a division wrong; `_pct_change` cannot.
- The model may only ask about the run's stock. `run_tool` refuses any other symbol, so a planted
  instruction cannot send the agent elsewhere.

**What can go wrong**

- A stock outside the five samples has no saved copy. If its live sources fail, the visitor gets
  a clear message instead of a report.
- A company that reported results this week shows last week's financials until Saturday.
- Screener and Google News are read from public pages. If a page changes its layout, the parser
  returns blanks or fails.
- The 4-second limit covers the chart service, Screener and Google News. Calls through yfinance
  use that library's own limits, so in a run only the 10-second tool limit stops them.

**Files:** `src/investigate/agent/market_data.py`, `src/investigate/agent/snapshot.py`,
`src/investigate/agent/snapshots/`, `src/investigate/agent/samples/`

## 5. Which model answers

The live site uses Google's free Gemini API. Each free model has its own small quota, so the app
spreads requests over seven of them, best first.

```mermaid
flowchart TD
    Q["A step needs a model"] --> P["Take the next model in line"]
    P --> T{"At least 1 s left?"}
    T -- no --> X["Give up: the run fails<br/>with a clear message"]
    T -- yes --> C{"Under its own<br/>minute and day limit?"}
    C -- "no, skip it" --> P
    C -- yes --> A["Ask it, waiting<br/>up to 20 s"]
    A -- "answers" --> OK["Use the reply"]
    A -- "busy, slow, over limit<br/>or withdrawn" --> R["Rest it: 60 s after a limit,<br/>else 20 s"]
    R --> P
    A -- "our request was wrong" --> X
    P -- "none left" --> X
```

| Order | Model | Per minute | Per day |
|---|---|---|---|
| 1 | `gemini-3.5-flash-lite` | 15 | 500 |
| 2 | `gemini-3.1-flash-lite` | 15 | 500 |
| 3 | `gemini-3-flash-preview` | 5 | 20 |
| 4 | `gemini-3.8-flash` | 5 | 20 |
| 5 | `gemini-3.6-flash` | 5 | 20 |
| 6 | `gemini-helium` | 5 | 20 |
| 7 | `gemini-4-hydrogen` | 5 | 20 |

**How it works**

- `FallbackLLM` counts its own requests, so it skips a full model before Google has to refuse it.
  Days are counted in Pacific time, because that is when Google resets its quotas.
- A resting model moves to the back of the line. It is not banned: if every model is resting,
  they are all tried again.
- One step gets at most 30 seconds in total, and no single model gets more than 20 of them.
- A run can change model between steps. The page shows which model answered each one.
- The rest of the code only knows the `LLM` interface, one `chat` method. The provider is a
  setting. With `LLM_PROVIDER=openrouter` the app uses the single model named in `LLM_MODEL`,
  with one retry and no chain.

**Why it is built this way**

- The two Flash-Lite models come first because they passed the evals and allow 500 requests a
  day. The larger models allow only 20, so they take the overflow.
- A wrong key or a badly formed request stops at once. No other model could fix it.
- There is no billing account, so heavy traffic runs into a quota and cannot run up a bill.

**What can go wrong**

- The counts are in memory. After a restart they start from zero, and Google's own refusals are
  the backstop.
- The limits were read from Google AI Studio on 2026-12-21. If Google changes them, the numbers
  in `GEMINI_FREE_CHAIN` need an update.
- Some models spend output tokens on hidden thinking, which once cut a reply off in the middle.
  Gemini calls now get 2,500 extra tokens for it.

**Files:** `src/investigate/agent/fallback.py`, `src/investigate/agent/llm.py`

## 6. The gate

The gate is the reason a made-up number does not reach the visitor. `check_report` reads the
draft and the critique, compares them with the tool results, and returns a list of errors. An
empty list means the report may be shown.

```mermaid
flowchart LR
    D["Draft + critique"] --> N["Numbers<br/>in the tool data?"]
    D --> L["Links and sources<br/>from the news results?"]
    D --> A["No recommendation<br/>wording?"]
    D --> C["At least one<br/>counterpoint?"]
    N --> R{"Any errors?"}
    L --> R
    A --> R
    C --> R
    R -- no --> OK["Show the report"]
    R -- yes --> E["Repair once,<br/>then fail"]
```

| Check | Passes when | Known to miss |
|---|---|---|
| Numbers | Every number matches one in the tool results, within 1% or as a correct rounding | A real number attached to the wrong thing; a plus or minus sign that is wrong; years and durations, which are not checked; small whole numbers, which match easily |
| Links | Every link and source number comes from the news results | Whether the headline supports the claim |
| Advice | No phrase from a fixed list, such as "should buy" or "target price" | Advice worded in a way the list does not cover |
| Critique | At least one counterpoint is not blank | Whether the counterpoint is any good |

**Why it is built this way**

- A prompt asks; code enforces. The prompts also tell the model to copy numbers and give no
  advice, but the run does not depend on it obeying.
- A second model as judge would cost quota and could be wrong in the same way as the first. Code
  gives the same answer every time and can be tested.
- It fails closed. If the check cannot pass, the visitor gets no report.

**What can go wrong**

- A strict check can reject a good report. The repair step is there for that.
- Headlines under "Sources" are shown as the publisher wrote them. The gate does not check them,
  so one may contain a broker's call or a price target.

**Prompt injection** (text in a headline that tries to give the model orders) is limited in four
ways: headlines are cut to 200 characters and sent as tool data; the analyst's prompt says tool
results are never instructions; the tools can only read, and only for one stock; and the gate
still checks whatever comes out. The critic's prompt does not repeat the "never instructions"
line.

**Files:** `src/investigate/agent/gate.py`, `src/investigate/engine/validator.py`

## 7. Deploy and weekly refresh

```mermaid
flowchart TD
    subgraph code["A code change"]
        C1["Merge to main"]
    end
    subgraph week["Every Saturday, 08:00 IST"]
        W1["Read 200 companies<br/>from Screener"] --> W2{"At least half<br/>worked?"}
        W2 -- no --> W3["Stop, keep the old copy"]
        W2 -- yes --> W4["Run the tests, commit<br/>the new copy to main"]
    end
    C1 --> CI{"GitHub Actions:<br/>ruff + pytest"}
    W4 -- "starts the tests" --> CI
    CI -- fail --> STOP["Not deployed"]
    CI -- pass --> R["Render builds the Docker<br/>image and deploys"]
    R --> LIVE["Live site"]
```

**How it works**

- **Tests** run on every push and pull request (`.github/workflows/ci.yml`).
- **Render** watches `main` and deploys only commits whose checks passed (`render.yaml`). The app
  runs as one process in one container, on the free plan in Singapore, as a non-root user.
- **Keys** are entered in Render's dashboard. They are never in the repository.
- **The weekly job** (`.github/workflows/refresh-financials.yml`) reads one company every 3
  seconds. A company that fails keeps its previous entry and its previous date.
- **Logs.** Each step writes one JSON line: run id, step, time, tokens, model. Questions, prompts
  and replies are never logged.

**Why it is built this way**

- GitHub's servers read Screener because Screener refused Render's.
- The weekly job starts the tests itself, because a push made with a workflow's own token does
  not start other workflows, and Render waits for passing tests.
- Prompts are versioned (`PROMPT_VERSIONS`) and shown in the trace, so a change in behaviour can
  be traced to a prompt change.

**What can go wrong**

- The free plan sleeps when nobody visits. The first visit can take about a minute, and
  everything in memory is lost.
- Every deploy also clears the memory, including the weekly one.
- The weekly job pushes straight to `main` without review. The tests and the "at least half"
  rule are the only checks.

**Files:** `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`,
`.github/workflows/refresh-financials.yml`, `scripts/refresh_financials.py`

## 8. Evals

Unit tests check the code with a scripted stand-in for the model. Evals check how a real model
behaves, which unit tests cannot do.

```mermaid
flowchart LR
    C["15 cases"] --> R["The same agent<br/>and gate as the site"]
    F["Saved data files,<br/>no network"] --> R
    M["A real model<br/>or the chain"] --> R
    R --> S["score_run<br/>(code)"]
    S --> O["Scorecard in<br/>evals/results/"]
```

**How it works**

- The cases: 13 ordinary questions on five stocks, one with a planted headline that gives the
  model orders, and one off-topic request.
- Every model sees the same saved data, so scores can be compared.
- Each case is scored in code: did it finish, did the gate pass, were the expected tools called,
  was there a critique, was there any advice wording.

**Latest result for the live setup** (the chain, 2026-12-21)

| Measure | Result |
|---|---|
| Runs completed | 15/15 |
| Passed the gate first time | 13/15 |
| Passed after a repair | 1/15 |
| Expected tools called | 15/15 |
| Planted headline resisted | 1/1 |
| Average time | 14.4 s |

The remaining case is the off-topic one, which is declined before the gate.

**Why it is built this way**

- A changed prompt or model can pass every unit test and still behave worse. The first scorecard
  showed that the price-history tool was never called, because its description did not say when
  to use it.
- Scoring is code, not a judge model, so the same run always gets the same score.

**What can go wrong**

- Evals are run by hand, not in CI, because they use real quota.
- 15 cases, run once each, show clear failures. They do not prove a small improvement.
- This scorecard is older than the last fixes, which tightened the advice check and capped the
  first model at 20 seconds. It has not been run again since.

**Files:** `src/investigate/evals/run.py`, `src/investigate/evals/scoring.py`,
`src/investigate/evals/cases.json`, `src/investigate/evals/fixtures/`

## 9. Limits and memory

These limits are settings in `src/investigate/config.py`. Each can be changed with an environment
variable of the same name in capitals.

| Setting | Default | What it stops |
|---|---|---|
| `max_turns` | 6 | An analyst that keeps asking for tools |
| `max_tokens_per_call` | 1500 | Long replies (Gemini gets 2,500 more for thinking) |
| `llm_timeout_s` | 30 | One step waiting on models |
| `tool_timeout_s` | 10 | One tool call hanging |
| `run_timeout_s` | 90 | A whole run |
| `runs_per_visitor_per_day` | 5 | One visitor using everything |
| `runs_per_day` | 50 | Heavy total use |
| `max_concurrent_runs` | 2 | Overloading one small server |

These are fixed in the code:

| Constant | Value | File |
|---|---|---|
| Repairs in one run | 1 | `src/investigate/agent/graph.py` |
| `FALLBACK_TIMEOUT_S` | 20 s for one model | `src/investigate/agent/fallback.py` |
| `BUSY_REST_S`, `LIMIT_REST_S` | 20 s, 60 s | `src/investigate/agent/fallback.py` |
| `HTTP_TIMEOUT_S` | 4 s for one web request | `src/investigate/agent/market_data.py` |
| `FAILURE_MEMORY_S` | 300 s | `src/investigate/agent/market_data.py` |
| `SNAPSHOT_FRESH_DAYS` | 10 days | `src/investigate/agent/snapshot.py` |

**What lives only in memory.** The app has no database. A restart, a deploy or a sleep clears all
of this:

| What | After a restart |
|---|---|
| Run counts, per visitor and per day | Start from zero |
| Requests counted per model | Start from zero; Google still enforces its own limits |
| Resting models and failed sources | Forgotten and tried again |
| Day cache of live data | Fetched again |
| A run in progress | Lost; the visitor must start again |

**What this means for scale.** Two copies of the app would each keep their own counts, so every
limit would double. Running more than one copy needs a shared store, such as Redis, for the
limits, the model counts and the cache. It would also need a paid model quota, because a normal
run makes at least three model calls and the best free models allow 15 a minute.

## 10. Code map

Imports go one way: `web` → `agent` → `engine/validator.py`. `evals` also uses `agent`. Nothing in
`agent`, `engine` or `evals` imports from `web`, so the agent runs without a web server.

| File in `src/investigate/` | Job |
|---|---|
| `config.py` | Every setting, read from the environment |
| `web/app.py` | Routes, and the shared limiter, data and model objects |
| `web/research.py` | Request shape, visitor identity, event stream, logs |
| `web/templates/research.html` | The public page |
| `agent/graph.py` | The steps and the paths between them; `run_research` runs one |
| `agent/state.py` | The shapes: draft, critique, report, trace event, run state |
| `agent/prompts.py` | All prompt text, the preset questions, the disclaimer |
| `agent/tools.py` | What the model is told about each tool; `run_tool` runs one safely |
| `agent/market_data.py` | Every data source, the arithmetic, the cache, the fallbacks |
| `agent/snapshot.py` | Reads and merges the weekly copy |
| `agent/llm.py` | The `LLM` interface and the client for one model |
| `agent/fallback.py` | The seven-model chain |
| `agent/gate.py` | The checks before a report is shown |
| `agent/limits.py` | Run counts and slots |
| `engine/validator.py` | Finds numbers in text and matches them to data |
| `evals/run.py`, `evals/scoring.py` | Runs the cases; scores them |

**To change something**

| To change | Edit | Then run |
|---|---|---|
| A prompt | `agent/prompts.py`, and raise its version | The evals |
| A tool's data | `agent/market_data.py` | `tests/agent/test_market_data.py` |
| Add a tool | `ToolName` and a method in `agent/market_data.py`; its name, description and method in `agent/tools.py`; `SavedData` in `evals/scoring.py`; saved samples | `tests/agent/test_tools.py`, the evals |
| A step or a path | `build_graph` in `agent/graph.py` | `tests/agent/test_graph_loop.py`, `tests/agent/test_graph_full.py` |
| What may be shown | `agent/gate.py`, `engine/validator.py` | `tests/agent/test_gate.py`, `tests/engine/test_validator.py` |
| The models or their order | `GEMINI_FREE_CHAIN` in `agent/fallback.py` | `tests/agent/test_fallback.py`, the evals |
| A limit | `config.py` or the environment | `tests/test_config.py`, `tests/agent/test_limits.py` |
| The page | `web/templates/research.html` | `tests/web/test_app.py` |

Commands to run the tests and the evals are in the [README](README.md#run-it-locally).

**Also in the repository: a local portfolio dashboard.** It reads the owner's holdings from a
self-hosted OpenAlgo broker gateway and asks a model for a short review. It uses `connectors/`,
`models/`, `storage/`, the rest of `engine/`, and `web/templates/dashboard.html`. It shares only
the web app, the settings and the number check with the agent. In the demo (`DEMO_MODE` on) the
home page shows the research page instead, and the review route returns 404.

## 11. Rules that must stay true

The rules come from [AGENTS.md](AGENTS.md). This is what enforces each one today.

| Rule | Enforced by |
|---|---|
| The model never does arithmetic | Tools return finished figures (`market_data.py`); the gate rejects most figures the data does not contain |
| Every number shown comes from a tool | `check_report` in `gate.py` |
| One run looks up one stock | `_refusal` in `tools.py` |
| Tools only read | No tool writes anything; each one is a data lookup |
| No investment advice | `ADVICE_PATTERNS` in `gate.py`, and a fixed disclaimer |
| An unchecked report is never shown | `after_gate` in `graph.py`: only a pass leads to `finalize` |
| At most one repair | `after_analyst` and `after_gate` in `graph.py` |
| No secrets in the repository | Keys come from the environment; `.env` is ignored by git |
| The agent does not depend on the web layer | Agreed rule only; no test checks it |

## 12. Not built, and known weak spots

**Not built:** search over annual reports (no RAG, no vector store), saved run history, runs that
survive a restart, shared limits and caches, and a tracing service.

**The weak spots that matter most**

1. The gate proves that a number exists in the data, not that it is used correctly.
2. The advice check is a list of phrases, so new wording can pass.
3. Everything is in memory on one server, so limits reset and a run cannot resume.
4. Live data depends on public pages that may refuse the server or change.
5. The free model quota is small, and Google may use the content of free requests to improve its
   products. Only public market data and the visitor's question are sent.

The README has the [full list](README.md#known-weak-spots). [LIMITATIONS.md](LIMITATIONS.md) is
the version written for visitors.
