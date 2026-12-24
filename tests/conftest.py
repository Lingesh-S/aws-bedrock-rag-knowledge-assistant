import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_assistant.config import Settings
from rag_assistant.ingestion.index import open_store


class CountingEmbeddings(DeterministicFakeEmbedding):
    """Free, repeatable vectors that also record how many texts were embedded."""

    size: int = 16
    texts_embedded: int = 0

    def embed_documents(self, texts):
        self.texts_embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    """Keep a developer's own .env and RAG_* variables out of the tests."""
    import os

    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def settings(tmp_path):
    return Settings(chroma_dir=tmp_path / "chroma", chunk_size=300, chunk_overlap=30)


@pytest.fixture
def embeddings():
    return CountingEmbeddings()


@pytest.fixture
def store(settings, embeddings):
    return open_store(settings, embeddings)


@pytest.fixture
def docs_dir(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder
