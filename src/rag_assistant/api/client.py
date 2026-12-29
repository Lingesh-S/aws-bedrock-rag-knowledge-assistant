"""Small client for the API, used by the Streamlit page."""

import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

# Answers can take minutes when a model is loading. The API sends keep-alives while it works.
TIMEOUT = httpx.Timeout(10, read=200)


class ApiError(RuntimeError):
    """A message that can be shown to the user."""


def health(url: str) -> dict:
    return _get(f"{url}/health")


def documents(url: str) -> list[dict]:
    return _get(f"{url}/documents")


def ask_stream(url: str, question: str) -> Iterator[tuple[str, Any]]:
    """Yield (event name, data) pairs. An error event is raised as ApiError."""
    with (
        _readable_errors(),
        httpx.stream(
            "POST", f"{url}/ask/stream", json={"question": question}, timeout=TIMEOUT
        ) as response,
    ):
        response.raise_for_status()
        for name, data in read_events(response.iter_lines()):
            if name == "error":
                raise ApiError(data["detail"])
            yield name, data


def read_events(lines: Iterable[str]) -> Iterator[tuple[str, Any]]:
    """Parse server-sent events whose data is JSON."""
    name, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
        elif not line:
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "message", []


def _get(url: str) -> Any:
    with _readable_errors():
        return httpx.get(url, timeout=TIMEOUT).raise_for_status().json()


@contextmanager
def _readable_errors():
    try:
        yield
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 422:
            raise ApiError("the question must have 1 to 1,000 characters") from error
        raise ApiError(f"the API returned an error ({error.response.status_code})") from error
    except httpx.HTTPError as error:
        raise ApiError(f"cannot reach the API, start it with rag-api ({error})") from error
