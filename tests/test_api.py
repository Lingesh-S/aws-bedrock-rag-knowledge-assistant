import json

import pytest
from botocore.exceptions import NoCredentialsError
from fastapi.testclient import TestClient

from rag_assistant.api import app as api
from rag_assistant.api import client
from rag_assistant.config import Settings
from rag_assistant.generation.answerer import Answer, Citation, Searched, Sentence

CITATION = Citation(1, "guide.pdf", "Guide", 4, None, "the quoted words")
ANSWER = Answer("q", True, "It is so. [1]", [CITATION], 0, 1000, 100)


class FakeAnswerer:
    documents = [{"source": "guide.pdf", "title": "Guide", "chunks": 3}]

    def __init__(self, error=None):
        self.error = error

    def ask(self, question):
        if self.error:
            raise self.error
        return ANSWER

    def stream(self, question):
        yield Searched(5)
        if self.error:
            raise self.error
        yield Sentence("It is so. [1]", CITATION)
        yield ANSWER


@pytest.fixture
def web(monkeypatch):
    def start(error=None, settings=None):
        monkeypatch.setattr(api, "open_answerer", lambda s: FakeAnswerer(error))
        return TestClient(api.create_app(settings or Settings()))

    return start


def events(response):
    return list(client.read_events(response.iter_lines()))


def test_ask_returns_the_answer_with_its_citations(web):
    body = web().post("/ask", json={"question": "Is it so?"}).json()
    assert body["answered"] is True
    assert body["citations"][0]["page"] == 4


def test_stream_sends_each_step_in_order(web):
    response = web().post("/ask/stream", json={"question": "Is it so?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    names, data = zip(*events(response), strict=True)
    assert names == ("searched", "sentence", "answer")
    assert data[1]["citation"]["quote"] == "the quoted words"


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_empty_or_very_long_question_is_rejected(web, question):
    assert web().post("/ask", json={"question": question}).status_code == 422


def test_error_is_short_and_hides_internal_details(web):
    secret = ConnectionError("internal-host:1234 refused")
    response = web(secret).post("/ask", json={"question": "q"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]
    assert "internal-host" not in response.text


def test_error_during_a_stream_is_sent_as_an_event(web):
    response = web(NoCredentialsError()).post("/ask/stream", json={"question": "q"})
    name, data = events(response)[-1]
    assert name == "error"
    assert "AWS" in data["detail"]


def test_unexpected_error_during_a_stream_is_also_sent(web):
    response = web(RuntimeError("secret detail")).post("/ask/stream", json={"question": "q"})
    name, data = events(response)[-1]
    assert name == "error"
    assert "secret" not in json.dumps(data)


def test_api_starts_with_an_empty_index_and_recovers_after_ingesting(web, monkeypatch):
    test_client = web()

    def empty(settings):
        raise ValueError("the index is empty, run rag-ingest first")

    working = api.open_answerer
    monkeypatch.setattr(api, "open_answerer", empty)
    assert "rag-ingest" in test_client.get("/health").json()["detail"]
    assert test_client.post("/ask", json={"question": "q"}).status_code == 503
    monkeypatch.setattr(api, "open_answerer", working)
    assert test_client.get("/health").json()["ready"] is True
    assert test_client.post("/ask", json={"question": "q"}).status_code == 200


def test_health_names_the_models(web):
    body = web().get("/health").json()
    assert body["provider"] == "local"
    assert body["chat_model"] == "qwen3.5:4b"


def test_documents_are_listed(web):
    assert web().get("/documents").json() == FakeAnswerer.documents


def test_reader_handles_comments_and_multi_line_data():
    lines = [
        ": keepalive",
        "",
        "event: a",
        'data: {"x":',
        "data: 1}",
        "",
        "event: b",
        "data: 2",
        "",
    ]
    assert list(client.read_events(lines)) == [("a", {"x": 1}), ("b", 2)]


def test_client_explains_when_the_api_is_not_running():
    with pytest.raises(client.ApiError, match="rag-api"):
        client.health("http://127.0.0.1:9")
