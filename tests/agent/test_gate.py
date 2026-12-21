import pytest

from investigate.agent.gate import check_report, count_checked_numbers, has_advice
from investigate.agent.state import Critique, Draft
from tests.agent.fakes import sample_results

R = list(sample_results().values())


def draft(**kw):
    return Draft(
        **{"summary": "PE is 24.5.", "findings": [], "risks": [], "source_refs": [1], **kw}
    )


OK_CRIT = Critique(counterpoints=["The 1 month return of -3.2 shows weak momentum."])


def kinds(errs):
    return sorted(e.kind for e in errs)


def test_clean_report_passes():
    assert check_report(draft(), OK_CRIT, R) == []


def test_made_up_number():
    assert kinds(check_report(draft(summary="PE is 31.9."), OK_CRIT, R)) == ["number"]


def test_number_error_names_the_token():
    assert "31.9" in check_report(draft(summary="PE is 31.9."), OK_CRIT, R)[0].detail


def test_number_in_finding_checked():
    d = draft(findings=[{"text": "Price is 9999.", "tool": "get_fundamentals"}])
    assert kinds(check_report(d, OK_CRIT, R)) == ["number"]


def test_number_in_critique_checked():
    assert kinds(check_report(draft(), Critique(counterpoints=["Debt is 900."]), R)) == ["number"]


def test_headline_number_allowed():
    assert check_report(draft(risks=["A deal worth 250 million was won."]), OK_CRIT, R) == []


def test_number_without_tool_results_fails():
    assert kinds(check_report(draft(), OK_CRIT, [])) == ["link", "number", "number"]


def test_unknown_link():
    assert kinds(check_report(draft(risks=["See https://evil.example/x"]), OK_CRIT, R)) == ["link"]


def test_known_link_ok():
    assert check_report(draft(risks=["See https://n.example/tcs1"]), OK_CRIT, R) == []


def test_bad_source_ref():
    assert kinds(check_report(draft(source_refs=[7]), OK_CRIT, R)) == ["link"]


def test_empty_critique():
    assert kinds(check_report(draft(), Critique(counterpoints=["  "]), R)) == ["critic"]


@pytest.mark.parametrize(
    "text",
    [
        "Investors should buy on dips.",
        "It remains a strong buy.",
        "Target price is high.",
        "We recommend caution.",
        "Brokers have a buy rating.",
        "Rating: Sell",
        "You must exit now.",
        "Buy this stock now.",
        "Investors should consider buying the stock.",
        "This is a good time to buy.",
        "It is recommended to accumulate on dips.",
        "Book profits at current levels.",
        "Results are weak. Sell before the next quarter.",
        "Investors should avoid this stock.",
    ],
)
def test_advice_rejected(text):
    assert "advice" in kinds(check_report(draft(risks=[text]), OK_CRIT, R))


def test_advice_in_critique_rejected():
    assert kinds(check_report(draft(), Critique(counterpoints=["Holders should sell."]), R)) == [
        "advice"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Promoter holdings are stable.",
        "The recent sell-off was sharp.",
        "A share buyback was announced.",
        "Funds hold a large stake.",
        "Buying interest rose.",
        "TCS should hold its margins if deal wins continue.",
        "The company must avoid complacency on costs.",
        "Sell-off pressure eased in December.",
        "A headline asked: Will the deal revive interest? Buy?",
    ],
)
def test_ordinary_words_pass(text):
    assert check_report(draft(risks=[text]), OK_CRIT, R) == []
    assert not has_advice(text)


def test_count_checked_numbers():
    d = draft(findings=[{"text": "1 month return is -3.2.", "tool": "get_price_history"}])
    assert count_checked_numbers(d, Critique(counterpoints=["Volatility is 21.7."])) == 3
