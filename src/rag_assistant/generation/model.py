"""Calls a chat model and returns a checked ModelAnswer, claim by claim."""

from collections.abc import Iterator
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.utils.json import parse_partial_json
from pydantic import ValidationError

from rag_assistant.errors import GenerationError
from rag_assistant.generation.schema import Claim, ModelAnswer

ATTEMPTS = 2


@dataclass(frozen=True)
class Generation:
    answer: ModelAnswer
    input_tokens: int
    output_tokens: int


class StructuredModel:
    def __init__(self, chat: BaseChatModel):
        # json_schema limits what the model can write to the schema, on both Bedrock and Ollama.
        # LangChain's own parser waits for the whole reply, so take the model that comes before it.
        self._chat = chat.with_structured_output(ModelAnswer, method="json_schema").first

    def stream(self, system: str, prompt: str) -> Iterator[Claim | Generation]:
        """Yield each claim as soon as it is complete, then the whole generation."""
        input_tokens = output_tokens = 0
        for _ in range(ATTEMPTS):
            text = ""
            sent = 0
            for chunk in self._chat.stream([("system", system), ("human", prompt)]):
                text += chunk.text
                usage = chunk.usage_metadata or {}
                input_tokens += usage.get("input_tokens", 0)
                output_tokens += usage.get("output_tokens", 0)
                for claim in _finished_claims(text)[sent:]:
                    sent += 1
                    yield claim
            try:
                answer = ModelAnswer.model_validate_json(text)
            except ValidationError:
                if sent:
                    break  # claims are already on screen, so starting over would repeat them
                continue
            if answer.answerable:
                yield from answer.claims[sent:]
            yield Generation(answer, input_tokens, output_tokens)
            return
        raise GenerationError("the model did not return a valid answer, try again")


def _finished_claims(text: str) -> list[Claim]:
    """Claims followed by another one. The last claim may still be growing, so it is left out."""
    try:
        partial = parse_partial_json(text)
    except ValueError:
        return []
    if not isinstance(partial, dict) or partial.get("answerable") is not True:
        return []
    try:
        return [Claim.model_validate(c) for c in (partial.get("claims") or [])[:-1]]
    except ValidationError:
        return []
