from datetime import date

from investigate.agent.graph import run_research
from investigate.agent.prompts import DISCLAIMER
from investigate.agent.state import RunBudget
from tests.agent.fakes import FakeData, ScriptedLLM, json_reply, sample_results, tool_reply

GOOD = {
    "summary": "PE is 24.5.",
    "findings": [{"text": "1 month return is -3.2.", "tool": "get_price_history"}],
    "risks": [],
    "source_refs": [1],
}
BAD = {**GOOD, "summary": "PE is 31.9."}
CRIT = {"counterpoints": ["Volatility is 21.7."]}


def ALL():
    return tool_reply("get_fundamentals", "get_price_history", "get_recent_news")


def events(replies, question="Quick risk review"):
    llm = ScriptedLLM(replies)
    it = run_research("TCS", question, llm=llm, data=FakeData(sample_results()), budget=RunBudget())
    return list(it), llm


def test_happy_path():
    ev, llm = events([ALL(), json_reply(GOOD), json_reply(CRIT)])
    assert ev[-1]["type"] == "report"
    rep = ev[-1]["report"]
    assert rep["counterpoints"] == ["Volatility is 21.7."]
    assert rep["sources"][0]["url"] == "https://n.example/tcs1"
    assert rep["disclaimer"] == DISCLAIMER
    assert rep["data_as_of"] == "2026-12-21"
    assert rep["data_sources"][0] == {
        "tool": "get_fundamentals",
        "source": "live",
        "as_of": "2026-12-21",
        "weekly_figures_as_of": None,
    }
    assert [d["tool"] for d in rep["data_sources"]] == [
        "get_fundamentals",
        "get_price_history",
        "get_recent_news",
    ]
    assert rep["numbers_checked"] >= 3
    assert rep["ticker"] == "TCS" and rep["question"] == "Quick risk review"
    steps = [e["event"]["step"] for e in ev[:-1]]
    assert steps == ["analyst", "tools", "tools", "tools", "analyst", "critic", "gate"]
    assert ev[-2]["event"]["summary"].endswith("numbers ok")
    assert len(llm.calls) == 3
    assert llm.calls[2]["json_mode"] is True and llm.calls[2]["tools"] is None


def test_repair_then_pass():
    ev, llm = events([ALL(), json_reply(BAD), json_reply(CRIT), json_reply(GOOD), json_reply(CRIT)])
    assert ev[-1]["type"] == "report" and len(llm.calls) == 5
    assert "31.9" in llm.calls[3]["messages"][-1]["content"]
    assert llm.calls[3]["tools"] is None
    assert "repair" in [e["event"]["step"] for e in ev[:-1]]


def test_fails_closed_after_one_repair():
    ev, llm = events([ALL(), json_reply(BAD), json_reply(CRIT), json_reply(BAD), json_reply(CRIT)])
    assert ev[-1]["type"] == "error"
    assert ev[-1]["gate_errors"][0]["kind"] == "number"
    assert not any(e["type"] == "report" for e in ev)
    assert len(llm.calls) == 5


def test_missing_critique_fails_the_gate():
    ev, _ = events(
        [
            ALL(),
            json_reply(GOOD),
            json_reply({"counterpoints": []}),
            json_reply(GOOD),
            json_reply({"counterpoints": []}),
        ]
    )
    assert ev[-1]["gate_errors"][0]["kind"] == "critic"


def test_out_of_scope_uses_no_tools_and_no_critic():
    ev, llm = events([json_reply({"summary": "", "out_of_scope": True})], question="Write a poem")
    rep = ev[-1]["report"]
    assert rep["out_of_scope"] is True and "TCS" in rep["summary"]
    assert len(llm.calls) == 1


def test_closing_early_stops_llm_calls():
    llm = ScriptedLLM([ALL(), json_reply(GOOD), json_reply(CRIT)])
    it = run_research("TCS", "q", llm=llm, data=FakeData(sample_results()), budget=RunBudget())
    next(it)
    it.close()
    assert len(llm.calls) == 1


def test_saved_data_is_labelled():
    results = sample_results()
    results["get_recent_news"] = results["get_recent_news"].model_copy(update={"source": "saved"})
    llm = ScriptedLLM([ALL(), json_reply(GOOD), json_reply(CRIT)])
    ev = list(run_research("TCS", "q", llm=llm, data=FakeData(results), budget=RunBudget()))
    news = ev[-1]["report"]["data_sources"][2]
    assert news["tool"] == "get_recent_news" and news["source"] == "saved"


def test_weekly_figures_are_labelled_apart_from_live_prices():
    results = sample_results()
    fundamentals = results["get_fundamentals"]
    results["get_fundamentals"] = fundamentals.model_copy(
        update={"data": {**fundamentals.data, "per_share_as_of": "2026-12-19"}}
    )
    results["get_financials"] = results["get_financials"].model_copy(
        update={"source": "weekly", "as_of": date(2026, 12, 19)}
    )
    calls = tool_reply("get_fundamentals", "get_price_history", "get_recent_news", "get_financials")
    llm = ScriptedLLM([calls, json_reply(GOOD), json_reply(CRIT)])
    ev = list(run_research("TCS", "q", llm=llm, data=FakeData(results), budget=RunBudget()))
    sources = {d["tool"]: d for d in ev[-1]["report"]["data_sources"]}
    assert sources["get_fundamentals"]["source"] == "live"
    assert sources["get_fundamentals"]["weekly_figures_as_of"] == "2026-12-19"
    assert sources["get_financials"]["source"] == "weekly"
    assert sources["get_financials"]["as_of"] == "2026-12-19"
