import pytest

from rag_assistant.ingestion import cli


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch, embeddings):
    monkeypatch.setattr(cli, "get_embeddings", lambda settings: embeddings)


def test_prints_a_summary(docs_dir, capsys):
    (docs_dir / "a.txt").write_text("hello")
    assert cli.main([str(docs_dir)]) == 0
    assert "1 added" in capsys.readouterr().out


def test_failed_file_is_named_and_sets_the_exit_code(docs_dir, capsys):
    (docs_dir / "a.txt").write_text("hello")
    (docs_dir / "bad.pdf").write_bytes(b"nope")
    assert cli.main([str(docs_dir)]) == 1
    assert "bad.pdf" in capsys.readouterr().err


def test_missing_folder_is_a_clear_error(tmp_path, capsys):
    assert cli.main([str(tmp_path / "nope")]) == 2
    assert "nope" in capsys.readouterr().err


def test_search_prints_the_file_and_page(monkeypatch, docs_dir, store, capsys):
    from rag_assistant.ingestion.index import sync
    from rag_assistant.retrieval import cli as search_cli
    from rag_assistant.retrieval.retriever import Retriever

    (docs_dir / "a.md").write_text("# Limits\nThe limit is ten thousand.")
    sync(docs_dir, store, chunk_size=300, chunk_overlap=30)
    monkeypatch.setattr(search_cli, "open_retriever", lambda settings: Retriever(store, None))
    assert search_cli.main(["what is the limit", "--mode", "hybrid"]) == 0
    out = capsys.readouterr().out
    assert "a.md" in out
    assert "ten thousand" in out


def test_search_on_an_empty_index_is_a_clear_error(monkeypatch, capsys):
    from rag_assistant.retrieval import cli as search_cli

    assert search_cli.main(["anything"]) == 2
    assert "rag-ingest" in capsys.readouterr().err


def ask_with(monkeypatch, answer=None, error=None):
    from types import SimpleNamespace

    from rag_assistant.generation import cli as ask_cli

    def ask(question):
        if error:
            raise error
        return answer

    monkeypatch.setattr(ask_cli, "open_answerer", lambda settings: SimpleNamespace(ask=ask))
    return ask_cli.main(["a question"])


def test_ask_prints_the_answer_and_its_sources(monkeypatch, capsys):
    from rag_assistant.generation.answerer import Answer, Citation

    citation = Citation(1, "guide.pdf", "Guide", 4, None, "the quoted words")
    answer = Answer("a question", True, "It is so. [1]", [citation], 0, 1000, 100)
    assert ask_with(monkeypatch, answer) == 0
    out = capsys.readouterr().out
    assert "It is so. [1]" in out
    assert "[1] guide.pdf, page 4" in out
    assert "the quoted words" in out


def test_ask_explains_when_the_model_is_unreachable(monkeypatch, capsys):
    assert ask_with(monkeypatch, error=ConnectionError("refused")) == 2
    assert "Ollama" in capsys.readouterr().err


def test_ask_explains_missing_aws_credentials(monkeypatch, capsys):
    from botocore.exceptions import NoCredentialsError

    monkeypatch.setenv("RAG_PROVIDER", "bedrock")
    assert ask_with(monkeypatch, error=NoCredentialsError()) == 2
    assert "AWS" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["rag_assistant.ingestion.cli", "rag_assistant.retrieval.cli"])
def test_other_commands_also_explain_missing_aws_credentials(
    monkeypatch, docs_dir, capsys, command
):
    from importlib import import_module

    from botocore.exceptions import NoCredentialsError

    def fail(*args, **kwargs):
        raise NoCredentialsError()

    module = import_module(command)
    monkeypatch.setenv("RAG_PROVIDER", "bedrock")
    monkeypatch.setattr(module, "sync" if "ingestion" in command else "open_retriever", fail)
    assert module.main([str(docs_dir)]) == 2
    assert "AWS" in capsys.readouterr().err
