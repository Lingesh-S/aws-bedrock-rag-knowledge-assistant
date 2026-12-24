import pytest
from langchain_aws import BedrockEmbeddings
from pydantic import ValidationError

from rag_assistant.config import Settings
from rag_assistant.providers import LocalEmbeddings, get_embeddings


def test_local_models_are_the_default():
    assert isinstance(get_embeddings(Settings()), LocalEmbeddings)


def test_bedrock_is_used_only_when_asked(monkeypatch):
    monkeypatch.setenv("RAG_PROVIDER", "bedrock")
    embeddings = get_embeddings(Settings())
    assert isinstance(embeddings, BedrockEmbeddings)
    assert embeddings.model_id == "amazon.titan-embed-text-v2:0"
    assert embeddings.region_name == "ap-south-1"


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_each_embedding_model_gets_its_own_collection():
    local, bedrock = Settings(provider="local"), Settings(provider="bedrock")
    assert local.collection_name != bedrock.collection_name
