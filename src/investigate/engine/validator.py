import json
import math
import re
from typing import Any

from investigate.engine.enrichment import FactsPayload

# Relative tolerance for unrounded matches (e.g. 1499999999 vs 1500000000).
REL_TOLERANCE = 1e-2

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# Spans that contain digits but are not claims. Masked (replaced by spaces) before extraction.
_NOT_CLAIMS = [
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),  # ISO date 2026-12-21
    re.compile(r"(?<![\d])(?:FY)?\d{4}-\d{2}(?!\d)"),  # fiscal year 2025-26, FY2025-26
    re.compile(
        r"(?<![\d.,])\d+(?:\.\d+)?[- ]?(?:week|day|month|year|quarter)s?\b", re.IGNORECASE
    ),  # unit phrases 52-week, 6 months
    re.compile(rf"(?<![\d.,])\d{{1,2}}\s+{_MONTH}\b"),  # 21 Dec
    re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?![\d.,]\d|\d)"),  # Dec 21
    re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d.,]\d|\d)"),  # a year 1900-2099
]

# A number: Indian or Western digit grouping, optional decimals and exponent. Digits glued to a
# preceding letter (FY25, Q3, H1) never start a claim, except after a currency (Rs1,500, INR450,
# USD12), which is how Indian press writes amounts. A trailing letter (1.5B) does not matter.
_NUMBER_RE = re.compile(
    r"(?:(?:(?<=\bRs)|(?<=\bRS)|(?<=\bINR)|(?<=\bUSD))(?=\d)|(?<![A-Za-z0-9]))(?<!\d[.,])"
    r"(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
)


class HallucinationError(Exception):
    """A number in model output that is not present in the facts."""


def claim_numbers(text: str) -> list[str]:
    """Number tokens in text that count as factual claims, in order, commas removed."""
    for pattern in _NOT_CLAIMS:
        text = pattern.sub(lambda m: " " * len(m.group()), text)
    return [m.group().replace(",", "") for m in _NUMBER_RE.finditer(text)]


def collect_valid_numbers(obj: Any) -> set[float]:
    """Every numeric value in a nested structure, plus every claim number inside its strings."""
    numbers: set[float] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            numbers |= collect_valid_numbers(v)
    elif isinstance(obj, list | tuple):
        for item in obj:
            numbers |= collect_valid_numbers(item)
    elif isinstance(obj, str):
        numbers |= {float(t) for t in claim_numbers(obj)}
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        numbers.add(float(obj))
    return numbers


def _claim_texts(obj: Any) -> list[str]:
    """Collect the model's claims: string and numeric values, never keys."""
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _claim_texts(v)]
    if isinstance(obj, list):
        return [t for item in obj for t in _claim_texts(item)]
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, int | float) and not isinstance(obj, bool):
        return [json.dumps(obj)]
    return []


def _decimal_places(token: str) -> int:
    mantissa = re.split(r"[eE]", token)[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _matches(token: str, valid: float) -> bool:
    """True if the token is the payload value, or a rounding of it.

    "17.3" and "17" both match a payload value of 17.34 (spec 5.6); "18" does not.
    """
    val, valid = abs(float(token)), abs(valid)
    if math.isclose(val, valid, rel_tol=REL_TOLERANCE):
        return True
    if "e" in token.lower():
        return False
    half_step = 0.5 * 10 ** -_decimal_places(token)
    return abs(val - valid) <= half_step + 1e-9


def ungrounded_numbers(text: str, valid: set[float]) -> list[str]:
    """Claim tokens in text with no match (value or correct rounding, sign ignored) in valid."""
    return [t for t in claim_numbers(text) if not any(_matches(t, v) for v in valid)]


def validate_grounding(review_json: str, facts: FactsPayload) -> None:
    """Raise HallucinationError if any number in the review is not in the facts payload."""
    try:
        texts = _claim_texts(json.loads(review_json))
    except json.JSONDecodeError:
        # Unparseable output fails schema validation later; still scan it all.
        texts = [review_json]

    valid_numbers = collect_valid_numbers(facts.model_dump())
    for text in texts:
        bad = ungrounded_numbers(text, valid_numbers)
        if bad:
            raise HallucinationError(
                f"Hallucination caught: The number {float(bad[0])} "
                "is not present in the facts payload."
            )
