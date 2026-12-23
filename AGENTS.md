# InvestiGate: project rules

These rules apply to anyone changing this repository, human or automated.

## What the project is

InvestiGate is a research agent demo for Indian stocks. A visitor picks one stock and a
question; an agent calls read-only data tools, writes a short report, a second model call
argues against it, and code checks every number and link before anything is shown.
The repository also holds a local portfolio dashboard that reads holdings from a self-hosted
broker gateway. That dashboard is off in the public demo.

## Where to start

Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing anything. It covers every part, the
reasons behind it, and which file to edit for which change. When a commit changes the run's
steps, the data sources, the models, the limits or the deploy, update that page in the same
commit.

## Rules for the code

- **The agent and engine are plain Python.** Code under `src/investigate/agent/`,
  `src/investigate/engine/` and `src/investigate/evals/` imports nothing from
  `investigate.web`. FastAPI is a thin wrapper.
- **The model never does arithmetic.** Every derived value (returns, percentages, crore
  conversions) is computed in Python and returned by a tool.
- **Checks are code, not prompt instructions.** Number grounding, allowed links, advice
  language and the presence of a critique are enforced by `agent/gate.py` and
  `engine/validator.py`.
- **Tools are read-only** and a tool call for a different stock than the run's is refused
  in code.
- **No investment advice** in any output: no buy, sell or hold calls, ratings or price
  targets.
- **No secrets in the repository.** Keys come from the environment.
- Python 3.12+, type hints everywhere, a docstring on every public function.
- `ruff check src tests` and `pytest` pass before every commit.
- Learning project: prefer code that is easy to explain over clever shortcuts.

## Running checks

```bash
pip install -r requirements-dev.txt
ruff check src tests
pytest
```
