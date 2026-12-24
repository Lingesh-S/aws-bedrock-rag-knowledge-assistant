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
