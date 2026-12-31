"""Settings, read from RAG_* environment variables or a .env file."""

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # "bedrock" makes paid AWS calls, so it is never the default.
    provider: Literal["local", "bedrock"] = "local"

    # Only the profile name is configured here. Keys come from the standard AWS credential chain.
    aws_region: str = "ap-south-1"
    aws_profile: str | None = None

    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # The "in." profile keeps requests inside India.
    bedrock_chat_model: str = "in.anthropic.claude-haiku-5-5"
    bedrock_effort: Literal["low", "medium", "high"] = "low"
    local_chat_model: str = "qwen3.5:4b"

    # Reranking always runs locally: Bedrock's rerank models are not offered in Mumbai.
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    candidates: int = Field(default=20, gt=0, description="Chunks passed to the reranker")

    top_k: int = Field(default=5, gt=0, description="Chunks shown to the chat model")
    # Below this reranker score a chunk is clearly unrelated and the chat model is not called.
    min_score: float = -8.0

    chunk_size: int = Field(default=1200, gt=0, description="Largest chunk, in characters")
    chunk_overlap: int = Field(default=150, ge=0)

    chroma_dir: Path = Path(".chroma")
    models_dir: Path = Path(".models")

    # The API has no sign-in. Keep it on this computer unless something in front protects it.
    api_host: str = "127.0.0.1"
    api_port: int = 8100

    @model_validator(mode="after")
    def overlap_fits_in_chunk(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def embedding_model(self) -> str:
        if self.provider == "bedrock":
            return self.bedrock_embedding_model
        return self.local_embedding_model

    @property
    def chat_model(self) -> str:
        return self.bedrock_chat_model if self.provider == "bedrock" else self.local_chat_model

    @property
    def collection_name(self) -> str:
        """One collection per embedding model: their vectors cannot be compared."""
        return "docs-" + re.sub(r"[^a-z0-9]+", "-", self.embedding_model.lower()).strip("-")
