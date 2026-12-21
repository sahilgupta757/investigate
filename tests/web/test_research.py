import json

import pytest

from investigate.agent.limits import LimitExceeded
from investigate.agent.state import RunBudget
from investigate.web.app import research_stream, visitor_id
from tests.agent.fakes import FakeData, ScriptedLLM, sample_results
from tests.web.conftest import full_run

BODY = {"ticker": "tcs", "question_id": "risk"}


def sse(resp):
    out = []
    for block in resp.text.strip().split("\n\n"):
        event_line, data_line = block.split("\n")[:2]
        out.append((event_line[len("event: ") :], json.loads(data_line[len("data: ") :])))
    return out


def test_stream_happy_path(research_client):
    r = research_client.post("/api/research", json=BODY)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    ev = sse(r)
    assert ev[0][0] == "trace" and ev[0][1]["step"] == "analyst"
    assert ev[-1][0] == "report"
    assert ev[-1][1]["ticker"] == "TCS" and ev[-1][1]["question"] == "Quick risk review"


def test_own_question_is_used(research_client, scripted_llm):
    r = research_client.post("/api/research", json={"ticker": "TCS", "question_text": " Debt? "})
    assert sse(r)[-1][1]["question"] == "Debt?"
    assert "Question: Debt?" in scripted_llm.calls[0]["messages"][1]["content"]


def test_slot_released_after_stream(research_client, limiter):
    research_client.post("/api/research", json=BODY)
    limiter.try_start("someone-else").release()


def test_sixth_run_is_429(research_client):
    for _ in range(5):
        assert research_client.post("/api/research", json=BODY).status_code == 200
    r = research_client.post("/api/research", json=BODY)
    assert r.status_code == 429
    assert r.json()["detail"]["reason"] == "visitor"
    assert int(r.headers["retry-after"]) > 0


def test_visitors_are_told_apart_by_forwarded_address(research_client):
    for _ in range(5):
        research_client.post("/api/research", json=BODY, headers={"x-forwarded-for": "1.1.1.1"})
    r = research_client.post("/api/research", json=BODY, headers={"x-forwarded-for": "2.2.2.2"})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "body,status",
    [
        ({"ticker": "DROP TABLE", "question_id": "risk"}, 400),
        ({"ticker": "TCS", "question_text": "x" * 201}, 422),
        ({"ticker": "TCS", "question_text": "   "}, 422),
        ({"ticker": "TCS"}, 422),
        ({"ticker": "TCS", "question_id": "risk", "question_text": "also this"}, 422),
        ({"ticker": "TCS", "question_id": "tips"}, 422),
        ({"ticker": "NOTREAL", "question_id": "risk"}, 404),
        ({"ticker": "WIPRO", "question_id": "risk"}, 503),
    ],
)
def test_rejections(research_client, body, status):
    assert research_client.post("/api/research", json=body).status_code == status


def test_unknown_ticker_costs_no_run_and_no_llm_call(research_client, scripted_llm):
    for _ in range(6):
        research_client.post("/api/research", json={"ticker": "NOTREAL", "question_id": "risk"})
    assert scripted_llm.calls == []
    assert research_client.post("/api/research", json=BODY).status_code == 200


def test_no_key_is_503(client_without_llm):
    r = client_without_llm.post("/api/research", json=BODY)
    assert r.status_code == 503 and "model key" in r.json()["detail"]


def test_disconnect_stops_the_run(limiter):
    llm = ScriptedLLM(full_run())
    slot = limiter.try_start("v")
    gen = research_stream(
        "TCS", "Quick risk review", llm, FakeData(sample_results()), RunBudget(), slot
    )
    next(gen)
    gen.close()
    assert len(llm.calls) == 1
    limiter.try_start("x").release()


def test_logs_have_ids_but_no_text(research_client, capsys):
    research_client.post("/api/research", json=BODY)
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    summary = [entry for entry in lines if entry.get("outcome")]
    assert summary and summary[-1]["outcome"] == "report" and summary[-1]["run_id"]
    assert all("run_id" in entry for entry in lines)
    assert "PE is 24.5" not in json.dumps(lines)


class _Req:
    def __init__(self, headers, host="9.9.9.9"):
        self.headers = headers
        self.client = type("C", (), {"host": host})()


def test_visitor_id_prefers_cdn_header():
    assert (
        visitor_id(_Req({"true-client-ip": "5.5.5.5", "x-forwarded-for": "6.6.6.6"})) == "5.5.5.5"
    )
    assert visitor_id(_Req({"x-forwarded-for": "6.6.6.6, 10.0.0.1"})) == "6.6.6.6"
    assert visitor_id(_Req({})) == "9.9.9.9"


def test_limit_error_shape():
    e = LimitExceeded("busy", 30)
    assert (e.reason, e.retry_after_s) == ("busy", 30)
