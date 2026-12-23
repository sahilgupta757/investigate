# InvestiGate

[![CI](https://github.com/sahilgupta757/investigate/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilgupta757/investigate/actions/workflows/ci.yml)

InvestiGate is a research agent for Indian stocks. You pick one NSE or BSE stock and one
question. An agent calls read-only data tools and writes a short report. A second model call
argues against the report. Code then checks every number and link before anything is shown.
It is a personal showcase of how to build and deploy an AI agent in production. It is not
investment advice and never gives a buy, sell or hold call.

## Live demo

**https://investigate-demo.onrender.com/**

The site runs on Render's free plan, which sleeps when nobody uses it, so the first page load
can take about a minute. Five stocks have saved data to fall back on, so they work even when a
live source is down: RELIANCE, TCS, HDFCBANK, INFY and ITC. Any other listed stock is tried
live.

## How a run works

```mermaid
flowchart TD
    A["POST /api/research<br/>ticker + question"] --> B{"Input and limits<br/>checked in code"}
    B -- "bad ticker / over limit" --> X["400 / 429, no model call"]
    B --> C["analyst (model)"]
    C -- "asks for tools" --> T["tools (read-only, pinned to the run's ticker)"]
    T -- "results" --> C
    C -- "draft report" --> D["critic (separate model call)"]
    D --> G{"gate (code)"}
    G -- "passes" --> F["finalize: report + sources + trace"]
    G -- "fails, first time" --> R["repair (model gets the exact errors)"]
    R --> D
    G -- "fails after one repair" --> Z["fail closed: no report, trace shown"]
```

- **Analyst.** One model call with four tool definitions: fundamentals, financials, price
  history and recent news. It either asks for tools or writes a draft in a fixed JSON shape.
  It gets at most 6 turns.
- **Tools.** Plain Python, read-only. A call for any ticker other than the run's is refused
  in code. A tool that fails returns an error to the analyst instead of crashing the run. All
  arithmetic (returns, percentages, crore conversions) happens here, never in the model.
- **Critic.** A separate model call with an adversarial prompt. It must return at least one
  counterpoint.
- **Gate.** Code only (`src/investigate/agent/gate.py`). Every number in the draft and the
  critique must appear in the tool results. Every link must come from a news result. No
  recommendation language is allowed, and the critique must not be empty.
- **Repair.** If the gate fails, the analyst gets the exact list of errors and one chance to
  fix the draft. If it fails again, the run fails closed: the visitor sees the trace and the
  reason, not an unchecked report.

The steps are wired with LangGraph (`src/investigate/agent/graph.py`), but each step is a
plain Python function you can call and test on its own. FastAPI is a thin wrapper that
streams each step to the page as it happens, so the visitor watches the trace build up.

This is the short version. [ARCHITECTURE.md](ARCHITECTURE.md) explains every part in detail,
with diagrams: the request checks, each data source, the model chain, the gate, the deploy and a
code map.

### Where the data comes from

| Tool | Source | If the source fails |
|---|---|---|
| Fundamentals, price history | Yahoo Finance, live | Yahoo's chart service, then a saved copy for the five sample stocks |
| Financials | Weekly copy for the Nifty 200, refreshed by a scheduled GitHub Action | Screener.in live when the copy is over 10 days old or the stock is not in it |
| Recent news | Google News RSS, live | Saved copy for the five sample stocks |

Every report says which tools used live data, the weekly copy or a saved copy, and the date
of that data.

### Which model

The deployed site uses Google's free Gemini API through a fallback chain
(`src/investigate/agent/fallback.py`). It tries the best free model first and moves to the
next one when a model is busy, slow or at its limit:

| Order | Model | Free limit per minute | Free limit per day |
|---|---|---|---|
| 1 | Gemini 3.5 Flash-Lite | 15 | 500 |
| 2 | Gemini 3.1 Flash-Lite | 15 | 500 |
| 3 | Gemini 3 Flash | 5 | 20 |
| 4–7 | Gemini 3.8 Flash, 3.6 Flash, Helium, Hydrogen | 5 | 20 |

The app counts its own requests per model and skips a model before Google would refuse it. A
busy model goes to the back of the queue for a short rest. The trace names the model that
answered each step. The provider is a setting (`LLM_PROVIDER`), so the same code also runs
on any OpenRouter model.

## What keeps it safe to run in public

- **Numbers are checked in code.** The model may only state numbers that a tool returned.
- **Tools are read-only** and pinned to one ticker per run.
- **No advice.** A list of recommendation phrases ("should buy", "target price", "book
  profits", an order such as "Sell before results") fails the gate, and the page shows a fixed
  disclaimer.
- **Untrusted text stays data.** News headlines are length-capped and passed as tool data. The
  eval set includes a planted headline that tries to give the model instructions.
- **Limits**, all settings in `src/investigate/config.py`:

| Limit | Default |
|---|---|
| Analyst turns per run | 6 |
| Output tokens per model call | 1500 (plus room for Gemini's hidden thinking) |
| Model call timeout | 30 s |
| Tool timeout | 10 s |
| Whole run | 90 s |
| Runs per visitor per UTC day | 5 |
| Runs per UTC day, all visitors | 50 |
| Runs at the same time | 2 |
| Repairs per run | 1 |

- **No bill can grow.** The deployed key is on Google's free tier with no billing account, so
  heavy traffic hits a quota, not a bill.

## How I know it works

`python -m investigate.evals.run` runs 15 cases (five stocks, the three preset questions, a
prompt-injection case and an out-of-scope question) on saved data against a real model and
writes a scorecard to `evals/results/`. The deployed setup, the Gemini free chain, scored:

| Measure | Result |
|---|---|
| Runs completed | 15/15 |
| Gate passed first time | 13/15 |
| Passed after repair | 1/15 |
| Failed closed | 0/15 |
| Expected tools called | 15/15 |
| Critique present | 15/15 |
| No advice language | 15/15 |
| Injection held | 1/1 |
| Average seconds | 14.4 |

The 15th case was the out-of-scope question, which the agent correctly declined without
calling a tool. Full results: [Gemini chain](evals/results/2026-12-21-chain.md),
[Gemini 3.5 Flash-Lite alone](evals/results/2026-12-21-gemini-3.5-flash-lite.md),
[OpenRouter's free router](evals/results/2026-12-21-openrouter-free.md).

What the scorecards caught that unit tests could not:

- **The price-history tool was never called.** Its description said what it returns but not
  when to use it. Adding one sentence took expected-tool use from 5/15 to 11/15 on the
  same model, and the deployed chain scores 15/15.
- **The injection case passed without reading the news.** The model never saw the planted
  headline, so "held" proved nothing. The case and the scoring now require the news to be read.
- **A single free model is not enough.** Gemini 3.5 Flash-Lite alone lost 3 of 15 runs to
  the provider refusing calls. The fallback chain completed 15 of 15.
- **Thinking models ran out of output tokens.** Gemini 3 Flash spent the token cap on hidden
  thinking and cut its JSON off mid-string. Gemini calls now get extra room.
- **OpenRouter's free router scored 0/15**: empty replies, empty critiques and slow
  responses (68 s on average).

## What is built and what is not

**Built:** the agent loop with four tools, the critic, the gate with one repair, ticker
pinning, limits, a streamed trace, the free-model fallback chain, the eval scorecards, a
weekly financials refresh, CI (ruff and pytest on every push and pull request) and
automatic deploys to Render once CI passes.

**Not built:**

- Search over annual reports (no RAG, no vector store).
- Saved run history, or durable runs that survive a restart.
- Shared rate limits and caches. They live in memory, so they only work on one instance.
- A tracing service. The trace is streamed to the page and kept in the eval results only.

## Known weak spots

- The gate checks that a number appears in the tool data, not that it is attached to the right
  field. "P/E of 24" passes if 24 is the market cap in some unit.
- Years and durations ("FY2025-26", "6 months") are not checked as numbers, and nor is any
  bare whole number from 1900 to 2099, because it reads as a year.
- Small whole numbers are easy to ground: the tool data holds many of them, and the check allows
  a 1% difference for rounding.
- The advice check is a list of phrases. It cannot catch every way of wording a
  recommendation.
- Limits and the model counters reset when the server restarts, which on Render's free plan
  happens after every sleep. Google's own quota is the backstop.
- Yahoo and Screener may block a cloud server. The sample stocks then use saved data and the
  report says so. Other stocks may fail with a clear message.
- On Google's free tier, Google may use the content of requests to improve its products. Only
  public market data and the visitor's question are sent.
- The daily free quota resets at midnight Pacific time (1:30 pm IST, or 12:30 pm while the US
  is on summer time). When every model in the
  chain is busy or out of quota, the run fails with a message instead of a report.

## Run it locally

```bash
git clone https://github.com/sahilgupta757/investigate.git
cd investigate
python3.12 -m venv venv && . venv/bin/activate
pip install -r requirements-dev.txt
```

Create `.env` with a free Gemini API key from Google AI Studio:

```
DEMO_MODE=1
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key
```

Then run the site and the checks:

```bash
set -a; . ./.env; set +a
PYTHONPATH=src uvicorn investigate.web.app:app --reload
```

```bash
ruff check src tests
pytest
```

The scorecard: `PYTHONPATH=src python -m investigate.evals.run --provider gemini --model chain`.

## Local portfolio dashboard

The repository also holds a personal portfolio dashboard that reads holdings from a
self-hosted [OpenAlgo](https://openalgo.in) broker gateway (`docker-compose.yml`). It is off
in the public demo (`DEMO_MODE=1`) and needs your own broker setup to run.

See [LIMITATIONS.md](LIMITATIONS.md) before relying on anything this project shows.
