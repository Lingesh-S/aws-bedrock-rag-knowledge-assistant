"""HTTP API. It has no sign-in, so it should only be reachable from this computer."""

import logging
from collections.abc import Iterator
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, StringConstraints

from rag_assistant.config import Settings
from rag_assistant.errors import EXPECTED_ERRORS, explain
from rag_assistant.generation.answerer import Answer, Answerer, open_answerer

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class Health(BaseModel):
    ready: bool
    provider: str
    chat_model: str
    detail: str | None = None


class DocumentInfo(BaseModel):
    source: str
    title: str
    chunks: int


class AnswererHolder:
    """Opens the index on first use, and tries again later if it was not ready."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._answerer: Answerer | None = None
        self._lock = Lock()

    def get(self) -> Answerer:
        with self._lock:
            if self._answerer is None:
                self._answerer = open_answerer(self._settings)
            return self._answerer


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="RAG knowledge assistant")
    holder = AnswererHolder(settings)

    def message(error: Exception) -> str:
        """Details go to the log. The caller gets a short text."""
        log.error("request failed", exc_info=error)
        if isinstance(error, EXPECTED_ERRORS):
            return explain(error, settings, details=False)
        return "something went wrong, see the API log"

    @app.exception_handler(Exception)
    def unexpected(request, error):  # keeps the default 500, without a traceback in the reply
        return JSONResponse({"detail": message(error)}, status_code=500)

    @app.get("/health")
    def health() -> Health:
        detail = None
        try:
            holder.get()
        except EXPECTED_ERRORS as error:
            detail = message(error)
        return Health(
            ready=detail is None,
            provider=settings.provider,
            chat_model=settings.chat_model,
            detail=detail,
        )

    @app.get("/documents")
    def documents() -> list[DocumentInfo]:
        try:
            return holder.get().documents
        except EXPECTED_ERRORS as error:
            raise HTTPException(503, message(error)) from error

    @app.post("/ask")
    def ask(body: Question) -> Answer:
        try:
            return holder.get().ask(body.question)
        except EXPECTED_ERRORS as error:
            raise HTTPException(503, message(error)) from error

    @app.post("/ask/stream", response_class=EventSourceResponse)
    def ask_stream(body: Question) -> Iterator[ServerSentEvent]:
        """Events: searched, sentence (one per checked sentence), then answer or error."""
        try:
            for event in holder.get().stream(body.question):
                yield ServerSentEvent(data=event, event=type(event).__name__.lower())
        except Exception as error:  # the reply has started, so an HTTP status is too late
            yield ServerSentEvent(data={"detail": message(error)}, event="error")

    return app
