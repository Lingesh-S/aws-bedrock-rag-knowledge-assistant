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
