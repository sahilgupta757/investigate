import json
import math
import re

from investigate.engine.enrichment import FactsPayload

# Relative tolerance for unrounded matches (e.g. 1499999999 vs 1500000000).
REL_TOLERANCE = 1e-2

_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class HallucinationError(Exception):
    pass


def extract_valid_numbers(obj) -> set:
    """Recursively collect every numeric value in a payload structure."""
    numbers = set()
    if isinstance(obj, dict):
        for v in obj.values():
            numbers.update(extract_valid_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            numbers.update(extract_valid_numbers(item))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        numbers.add(float(obj))
    return numbers


def _claim_texts(obj) -> list[str]:
    """Collect the model's claims: string and numeric values, never keys."""
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _claim_texts(v)]
    if isinstance(obj, list):
        return [t for item in obj for t in _claim_texts(item)]
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [json.dumps(obj)]
    return []


def _decimal_places(token: str) -> int:
    mantissa = re.split(r"[eE]", token)[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _matches(token: str, valid: float) -> bool:
    """True if the token is the payload value, or a rounding of it.

    "17.3" and "17" both match a payload value of 17.34 (spec 5.6); "18" does not.
    """
    val = float(token)
    if math.isclose(val, valid, rel_tol=REL_TOLERANCE):
        return True
    if "e" in token.lower():
        return False
    half_step = 0.5 * 10 ** -_decimal_places(token)
    return abs(val - valid) <= half_step + 1e-9


def validate_grounding(review_json: str, facts: FactsPayload) -> None:
    """Raise HallucinationError if any number in the review is not in the facts payload."""
    try:
        texts = _claim_texts(json.loads(review_json))
    except json.JSONDecodeError:
        # Unparseable output fails schema validation later; still scan it all.
        texts = [review_json]

    valid_numbers = extract_valid_numbers(facts.model_dump())

    for text in texts:
        for token in _NUMBER_RE.findall(text):
            if not any(_matches(token, valid) for valid in valid_numbers):
                raise HallucinationError(
                    f"Hallucination caught: The number {float(token)} "
                    "is not present in the facts payload."
                )
