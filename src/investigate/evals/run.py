"""Run every eval case once against a real model and write a scorecard.

OPENROUTER_API_KEY=... python -m investigate.evals.run --model google/gemini-3.1-flash-lite
GEMINI_API_KEY=... python -m investigate.evals.run --provider gemini --model gemini-3.5-flash-lite
GEMINI_API_KEY=... python -m investigate.evals.run --provider gemini --model chain  (the free chain)

Data comes from saved fixture files, never the network, so every model sees the same input.
Writes evals/results/<date>-<model>.json (scores plus every run's events) and .md (the table).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from investigate.agent.fallback import gemini_free_chain
from investigate.agent.graph import run_research
from investigate.agent.llm import LLM, PROVIDER_URLS, ChatLLM
from investigate.agent.market_data import utc_today
from investigate.agent.state import RunBudget
from investigate.config import get_settings
from investigate.evals.scoring import (
    CaseScore,
    SavedData,
    fixture_path,
    load_cases,
    refused_note,
    render_scorecard,
    score_run,
)


def run_case(case: dict, llm: LLM) -> tuple[CaseScore, list[dict]]:
    """Run one case; return its score and the events it produced."""
    data = SavedData(fixture_path(case["fixture"]))
    started = time.monotonic()
    try:
        events = list(
            run_research(case["ticker"], case["question"], llm=llm, data=data, budget=RunBudget())
        )
    except Exception as exc:  # a crash is a result too: record it and go on
        events = [{"type": "error", "message": f"{type(exc).__name__}: {exc}", "gate_errors": []}]
    return score_run(case, events, time.monotonic() - started), events


def main() -> int:
    """Run all cases, write the JSON and Markdown results, print the table."""
    parser = argparse.ArgumentParser(description="Run the eval cases against one model.")
    parser.add_argument("--provider", default="openrouter", choices=sorted(PROVIDER_URLS))
    parser.add_argument("--model", required=True, help="model id at that provider")
    parser.add_argument("--out", default="evals/results", help="output directory")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between cases")
    args = parser.parse_args()

    key_name = f"{args.provider.upper()}_API_KEY"
    key = os.environ.get(key_name)
    if not key:
        print(f"{key_name} is not set.", file=sys.stderr)
        return 2
    max_tokens = get_settings().max_tokens_per_call
    if args.provider == "gemini" and args.model == "chain":
        llm: LLM = gemini_free_chain(key, max_tokens)
    else:
        llm = ChatLLM(key, args.model, max_tokens, args.provider)

    cases = load_cases()
    scores: list[CaseScore] = []
    runs: list[dict] = []
    for n, case in enumerate(cases, start=1):
        score, events = run_case(case, llm)
        scores.append(score)
        runs.append({"id": case["id"], "events": events})
        print(f"{n}/{len(cases)} {case['id']}: {score.gate}, {score.seconds:.1f}s", flush=True)
        if args.pause and n < len(cases):
            time.sleep(args.pause)

    today = utc_today()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{today.isoformat()}-{args.model.replace('/', '-').replace(':', '-')}"
    payload = {
        "model": args.model,
        "date": today.isoformat(),
        "scores": [s.model_dump() for s in scores],
        "runs": runs,
    }
    (out / f"{stem}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    table = render_scorecard(scores, args.model, today)
    note = refused_note(runs)
    if note:
        table = note + "\n\n" + table
    (out / f"{stem}.md").write_text(table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
