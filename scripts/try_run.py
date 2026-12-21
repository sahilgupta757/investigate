"""Run the research agent once against the real model and print each event.

OPENROUTER_API_KEY=... python scripts/try_run.py TCS "Quick risk review" [model]
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investigate.agent.graph import run_research  # noqa: E402
from investigate.agent.llm import OpenRouterLLM  # noqa: E402
from investigate.agent.market_data import MarketData  # noqa: E402
from investigate.agent.state import RunBudget  # noqa: E402
from investigate.config import get_settings  # noqa: E402


def main() -> None:
    """Run one stock and question; print the trace and the final item."""
    ticker, question = sys.argv[1], sys.argv[2]
    settings = get_settings()
    model = sys.argv[3] if len(sys.argv) > 3 else settings.llm_model
    llm = OpenRouterLLM(os.environ["OPENROUTER_API_KEY"], model, settings.max_tokens_per_call)
    for item in run_research(ticker, question, llm=llm, data=MarketData(), budget=RunBudget()):
        if item["type"] == "trace":
            e = item["event"]
            print(f"{e['step']:9} {e['kind']:5} {e['duration_ms']:6}ms {e['summary']}")
        else:
            print(json.dumps(item, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
