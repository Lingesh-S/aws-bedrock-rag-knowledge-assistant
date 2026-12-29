from dataclasses import asdict
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rag_assistant.api import client
from rag_assistant.generation.answerer import DONT_KNOW, Answer, Citation

APP = Path(__file__).parent.parent / "ui" / "app.py"
QUOTE = "from $907 million in 2021 to $7.2 billion ![x](http://evil.test/a.png)"
CITATION = asdict(Citation(1, "guide.pdf", "Guide", 4, None, QUOTE))
SENTENCE = "Losses were $7.2 billion. [1]"


def reply(*sentences, text=None):
    answer = asdict(Answer("q", bool(sentences), text or " ".join(sentences)))
    answer["citations"] = [CITATION] if sentences else []
    yield "searched", {"passages": 5}
    for sentence in sentences:
        yield "sentence", {"text": sentence, "citation": CITATION}
    yield "answer", answer


@pytest.fixture
def app(monkeypatch):
    def start(answer):
        health = {"ready": True, "provider": "local", "chat_model": "m", "detail": None}
        monkeypatch.setattr(client, "health", lambda url: health)
        monkeypatch.setattr(
            client, "documents", lambda url: [{"source": "guide.pdf", "title": "G", "chunks": 3}]
        )
        monkeypatch.setattr(client, "ask_stream", lambda url, question: answer(question))
        return AppTest.from_file(str(APP), default_timeout=20).run()

    return start


def shown(page):
    assert not page.exception
    return "\n".join(m.value for m in page.markdown)


def test_answer_is_shown_with_its_source_and_quote(app):
    page = app(lambda q: reply(SENTENCE))
    page.chat_input[0].set_value("How much?").run()
    text = shown(page)
    assert "How much?" in text
    assert "guide" in text and "page 4" in text
    assert "907 million" in text


def test_document_text_cannot_add_images_or_formulas(app):
    page = app(lambda q: reply(SENTENCE))
    page.chat_input[0].set_value("How much?").run()
    text = shown(page)
    assert "![x](" not in text
    assert "$7" not in text.replace(r"\$7", "")


def test_history_stays_after_a_second_question(app):
    page = app(lambda q: reply(f"Answer to {q} [1]"))
    page.chat_input[0].set_value("first").run()
    page.chat_input[0].set_value("second").run()
    text = shown(page)
    assert "Answer to first" in text and "Answer to second" in text


def test_i_dont_know_has_no_sources(app):
    page = app(lambda q: reply(text=DONT_KNOW))
    page.chat_input[0].set_value("World Cup?").run()
    assert "know" in shown(page)
    assert "page 4" not in shown(page)


def test_error_is_shown_on_the_page(app):
    def fail(question):
        yield "searched", {"passages": 5}
        raise client.ApiError("the model is not running")

    page = app(fail)
    page.chat_input[0].set_value("q").run()
    assert not page.exception
    assert "not running" in page.error[0].value


def test_example_question_can_be_clicked(app):
    page = app(lambda q: reply(f"Answer to {q} [1]"))
    example = page.pills[0].options[0]
    page.pills[0].set_value(example).run()
    assert "Answer to" in shown(page)


def test_page_explains_when_the_api_is_down(monkeypatch):
    def down(url):
        raise client.ApiError("cannot reach the API, start it with rag-api")

    monkeypatch.setattr(client, "health", down)
    page = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not page.exception
    assert "rag-api" in page.error[0].value.replace("\\", "")


def test_chat_can_be_cleared_right_after_the_first_answer(app):
    page = app(lambda q: reply(SENTENCE))
    page.chat_input[0].set_value("How much?").run()
    assert not page.button[0].disabled
    page.button[0].click().run()
    assert "How much?" not in shown(page)
