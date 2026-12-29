"""Turns expected failures into messages a person can act on."""

import httpx
import ollama
from botocore.exceptions import BotoCoreError, ClientError

from rag_assistant.config import Settings


class GenerationError(RuntimeError):
    """The model replied, but not with a usable answer."""


AWS_ERRORS = (BotoCoreError, ClientError)
LOCAL_MODEL_ERRORS = (ConnectionError, httpx.HTTPError, ollama.ResponseError)
EXPECTED_ERRORS = (ValueError, GenerationError, *AWS_ERRORS, *LOCAL_MODEL_ERRORS)


def explain(error: Exception, settings: Settings, details: bool = True) -> str:
    """Leave out details when the reader may be someone else: they can name hosts or accounts."""
    cause = f" {error}" if details else ""
    if isinstance(error, AWS_ERRORS):
        return f"AWS call failed. Check your AWS profile, region and model access.{cause}"
    if isinstance(error, LOCAL_MODEL_ERRORS):
        return (
            "cannot use the local models. Check that Ollama is running and that "
            f'"ollama pull {settings.local_chat_model}" has been run.{cause}'
        )
    return str(error)
