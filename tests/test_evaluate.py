import json

import pytest
from evaluation import evaluate
from evaluation.judge import Judge, Verdict

from rag_assistant.generation.answerer import Answer, Citation, Searched, Sentence


class FakeAnswerer:
    def stream(self, question):
        if question == "breaks":
            raise ConnectionError("down")
        yield Searched(5)
        citation = Citation(1, "a.pdf", "A", 1, None, "the quote")
        yield Sentence("It is so. [1]", citation)
        yield Answer(question, True, "It is so. [1]", [citation], 1, 100, 10)


def test_answers_are_recorded_with_the_quote_behind_each_sentence():
    record = evaluate.ask(FakeAnswerer(), {"kind": "question", "question": "ok"})
    assert record["answered"] and record["dropped"] == 1
    assert record["sentences"] == [
        {"text": "It is so.", "quote": "the quote", "source": "a.pdf", "page": 1}
    ]


def test_one_failed_question_does_not_stop_the_run():
    record = evaluate.ask(FakeAnswerer(), {"kind": "question", "question": "breaks"})
    assert record["error"] and not record["answered"]


def test_paid_models_need_an_explicit_flag(monkeypatch, capsys):
    monkeypatch.setenv("RAG_PROVIDER", "bedrock")
    monkeypatch.setattr(evaluate, "open_answerer", lambda s: pytest.fail("must not start"))
    assert evaluate.main(["answers"]) == 2
    assert "--allow-paid" in capsys.readouterr().err


def test_the_judge_must_differ_from_the_answer_model(monkeypatch, tmp_path, capsys):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"model": "m", "records": []}))
    monkeypatch.setattr(evaluate, "ANSWERS", path)
    assert evaluate.main(["judge", "--model", "m"]) == 2
    assert "same model" in capsys.readouterr().err


class FakeChat:
    def __init__(self, verdict):
        self.verdict = verdict
        self.messages = None

    def with_structured_output(self, schema, method):
        assert schema is Verdict
        return self

    def invoke(self, messages):
        self.messages = messages
        return self.verdict


def test_judge_sees_the_quote_and_the_statement():
    chat = FakeChat(Verdict(reason="r", supported=False))
    assert Judge(chat).check("the quote", "the statement").supported is False
    assert "the quote" in chat.messages[1][1] and "the statement" in chat.messages[1][1]


def test_labelled_pairs_are_balanced():
    labels = json.loads(evaluate.JUDGE_LABELS.read_text("utf-8"))
    assert sum(item["supported"] for item in labels) * 2 == len(labels)
