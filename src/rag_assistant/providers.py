"""Creates the models, either on this computer or on AWS Bedrock."""

import os
from pathlib import Path

from botocore.config import Config
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from rag_assistant.config import Settings


class LocalEmbeddings(Embeddings):
    """Runs a small ONNX model on the CPU. It is downloaded once, on first use."""

    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    @property
    def model(self):
        if self._model is None:
            # Windows without Developer Mode copies files instead, which works but warns.
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.model_name, cache_dir=str(self.cache_dir))
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=16)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


class LocalReranker:
    """A cross-encoder: reads question and chunk together, so it is slower but more precise."""

    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(self.model_name, cache_dir=str(self.cache_dir))
        return [float(score) for score in self._model.rerank(query, texts, batch_size=8)]


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.provider == "bedrock":
        return BedrockEmbeddings(
            model_id=settings.bedrock_embedding_model,
            region_name=settings.aws_region,
            credentials_profile_name=settings.aws_profile,
        )
    return LocalEmbeddings(settings.local_embedding_model, settings.models_dir)


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.provider == "bedrock":
        return ChatBedrockConverse(
            model=settings.bedrock_chat_model,
            region_name=settings.aws_region,
            credentials_profile_name=settings.aws_profile,
            max_tokens=4000,  # includes the model's thinking
            # No temperature: this model rejects it. Effort controls how much it thinks.
            reasoning_effort=settings.bedrock_effort,
            # The first call with a new JSON schema can take about 90 seconds.
            config=Config(read_timeout=180, retries={"mode": "standard", "max_attempts": 3}),
        )
    return ChatOllama(
        model=settings.local_chat_model,
        temperature=0,
        reasoning=False,
        num_ctx=8192,
        num_predict=1500,
    )
