"""The report gate: checks in code that run before any report is shown.

Known limit: a number is accepted if it exists anywhere in the tool data; the gate does not
check that it is attributed to the right field.
"""

import re

from investigate.agent.market_data import ToolResult
from investigate.agent.state import Critique, Draft, GateError
from investigate.engine.validator import claim_numbers, collect_valid_numbers, ungrounded_numbers

_URL_RE = re.compile(r"https?://[^\s)\]\"'>,]+", re.IGNORECASE)

_ACTIONS = r"(?:buy|sell|hold|accumulate|avoid|exit)"
_SHOULD = r"\b(?:should|must|ought\s+to)\s+(?:consider\s+)?"
# Advice is a call to act on the stock. "should hold" and "must avoid" also describe a company
# ("TCS should hold its margins"), so for those two the object must be the stock itself.
ADVICE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btarget\s+price",
        r"\bprice\s+target",
        r"\b(?:we|i)\s+(?:would\s+)?(?:recommend|suggest|advise)",
        r"\bit\s+is\s+(?:recommended|advisable)\b",
        rf"{_SHOULD}(?:buy|sell|accumulat|exit)\w*",
        rf"{_SHOULD}(?:hold|avoid)\w*\s+(?:(?:the|this|these|its)\s+)?"
        r"(?:stock|shares?|it|position|counter)\b",
        rf"{_SHOULD}(?:hold|avoid)\w*\s*(?:[.!]|$)",
        r"(?:^|[.!?]\s+)(?:buy|sell|accumulate|exit|avoid)\b(?![-?])",  # an order, not a question
        r"\bbook\s+profits?\b",
        r"\b(?:good|right|ideal)\s+time\s+to\s+(?:buy|sell|enter|exit|accumulate)\b",
        rf"\b{_ACTIONS}\s+(?:rating|call|recommendation)s?\b",
        r"\b(?:is|as|remains)\s+an?\s+(?:strong\s+)?(?:buy|sell|hold)\b",
        r"\brating\s*:\s*(?:buy|sell|hold)\b",
        r"\b(?:strong|outright)\s+(?:buy|sell)\b",
    )
]


def has_advice(text: str) -> bool:
    """True when the text contains recommendation language."""
    return any(p.search(text) for p in ADVICE_PATTERNS)


def _texts(draft: Draft, critique: Critique) -> list[str]:
    return (
        [draft.summary]
        + [f.text for f in draft.findings]
        + list(draft.risks)
        + list(critique.counterpoints)
    )


def _news_items(results: list[ToolResult]) -> list[dict]:
    return [
        item for r in results if r.tool == "get_recent_news" for item in r.data.get("items", [])
    ]


def check_report(draft: Draft, critique: Critique, results: list[ToolResult]) -> list[GateError]:
    """All the reasons this draft and critique may not be shown. Empty means it passes."""
    errors: list[GateError] = []
    texts = _texts(draft, critique)

    valid = collect_valid_numbers([r.data for r in results])
    for text in texts:
        for token in ungrounded_numbers(text, valid):
            errors.append(
                GateError(kind="number", detail=f"{token} does not appear in the tool results")
            )

    news = _news_items(results)
    known_urls = {item.get("url") for item in news}
    known_indexes = {item.get("index") for item in news}
    for text in texts:
        for url in _URL_RE.findall(text):
            if url.rstrip(".") not in known_urls:
                errors.append(GateError(kind="link", detail=f"{url} is not from a tool result"))
    for ref in draft.source_refs:
        if ref not in known_indexes:
            errors.append(GateError(kind="link", detail=f"source {ref} is not a news item"))

    for text in texts:
        if has_advice(text):
            errors.append(
                GateError(kind="advice", detail=f"recommendation language: '{text[:80]}'")
            )

    if not any(c.strip() for c in critique.counterpoints):
        errors.append(GateError(kind="critic", detail="the critique has no counterpoint"))
    return errors


def count_checked_numbers(draft: Draft, critique: Critique) -> int:
    """How many claim numbers the gate checked in this report."""
    return sum(len(claim_numbers(t)) for t in _texts(draft, critique))
