import pytest

from investigate.engine.enrichment import EnrichedHolding, FactsPayload
from investigate.engine.validator import (
    HallucinationError,
    claim_numbers,
    collect_valid_numbers,
    ungrounded_numbers,
    validate_grounding,
)


def test_validate_grounding_success():
    facts = FactsPayload(
        total_value=100.5,
        holdings_data={
            "A": EnrichedHolding(
                sector="Tech",
                market_cap=50.0,
                pe_ratio=15.2,
                current_price=10.0,
                allocation_percentage=100.0,
                fifty_two_week_high=20.0,
                fifty_two_week_low=5.0,
            )
        },
    )
    review = '{"summary": "Total is 100.5 and PE is 15.2"}'
    validate_grounding(review, facts)  # Should not raise


def test_validate_grounding_hallucination():
    facts = FactsPayload(total_value=100.0, holdings_data={})
    review = '{"summary": "Total is 100.0 but I invented 42.5"}'
    with pytest.raises(HallucinationError):
        validate_grounding(review, facts)


def test_validate_grounding_tolerance():
    # Provide 17.34 in facts, output 17.3 in review. Should pass due to tolerance.
    facts = FactsPayload(total_value=100.0, holdings_data={"A": EnrichedHolding(pe_ratio=17.34)})
    review = '{"summary": "PE is 17.3"}'
    validate_grounding(review, facts)  # Should not raise


def test_validate_grounding_accepts_integer_rounding():
    # Spec 5.6: payload 17.34 must accept "17" in prose.
    facts = FactsPayload(total_value=100.0, holdings_data={"A": EnrichedHolding(pe_ratio=17.34)})
    validate_grounding('{"summary": "PE is roughly 17"}', facts)


def test_validate_grounding_rejects_wrong_rounding():
    # 17.34 rounds to 17, never to 18.
    facts = FactsPayload(total_value=100.0, holdings_data={"A": EnrichedHolding(pe_ratio=17.34)})
    with pytest.raises(HallucinationError):
        validate_grounding('{"summary": "PE is roughly 18"}', facts)


def test_validate_grounding_ignores_digits_in_field_names():
    # Only values are model claims; keys are schema, not facts.
    facts = FactsPayload(total_value=100.0, holdings_data={})
    validate_grounding('{"risk_2": "Total is 100"}', facts)


def test_validate_grounding_checks_numeric_json_values():
    facts = FactsPayload(total_value=100.0, holdings_data={})
    with pytest.raises(HallucinationError):
        validate_grounding('{"score": 42}', facts)


V = {17.34, 1671268.56, 52.0, -3.2, 12.0}


@pytest.mark.parametrize(
    "text",
    [
        "PE is 17.3 in FY25 and Q3 was fine",
        "near its 52-week high over a 6-month span",
        "market cap of ₹16,71,268.56 crore",
        "worth 1,671,268.56 crore",
        "fell 3.2% this month",
        "as of 21 Dec 2026 and on 2026-12-21",
        "in FY2025-26 and 2024-25",
        "on December 21 and 3 March",
    ],
)
def test_accepted(text):
    assert ungrounded_numbers(text, V) == []


def test_letter_after_is_still_a_claim():
    assert ungrounded_numbers("revenue of 1.5B", V) == ["1.5"]


def test_wrong_rounding_rejected():
    assert ungrounded_numbers("PE is 18", V) == ["18"]


def test_currency_prefix_is_a_claim():
    assert ungrounded_numbers("trades at Rs.1200", V) == ["1200"]


def test_year_does_not_eat_a_decimal_price():
    assert claim_numbers("price of 2025.5 today") == ["2025.5"]


def test_numbers_inside_tool_text_count():
    assert collect_valid_numbers({"t": "profit up 12% to ₹16,371 crore", "n": 5}) == {
        12.0,
        16371.0,
        5.0,
    }


@pytest.mark.parametrize(
    "text,want",
    [
        ("price is Rs9999", ["9999"]),
        ("INR4500 per share", ["4500"]),
        ("Rs1,500 crore", ["1500"]),
        ("USD12 billion", ["12"]),
        ("FY25 and Q3 and H1", []),
    ],
)
def test_currency_glued_to_a_number_is_still_a_claim(text, want):
    assert claim_numbers(text) == want
