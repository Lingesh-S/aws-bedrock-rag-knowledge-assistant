"""Calls a chat model and returns a checked ModelAnswer."""

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from rag_assistant.errors import GenerationError
from rag_assistant.generation.schema import ModelAnswer

ATTEMPTS = 2


@dataclass(frozen=True)
class Generation:
    answer: ModelAnswer
    input_tokens: int
    output_tokens: int


class StructuredModel:
    def __init__(self, chat: BaseChatModel):
        # json_schema limits what the model can write to the schema, on both Bedrock and Ollama.
        self._chat = chat.with_structured_output(
            ModelAnswer, method="json_schema", include_raw=True
        )

    def generate(self, system: str, prompt: str) -> Generation:
        input_tokens = output_tokens = 0
        for _ in range(ATTEMPTS):
            reply = self._chat.invoke([("system", system), ("human", prompt)])
            usage = reply["raw"].usage_metadata or {}
            input_tokens += usage.get("input_tokens", 0)
            output_tokens += usage.get("output_tokens", 0)
            if reply["parsed"] is not None:
                return Generation(reply["parsed"], input_tokens, output_tokens)
        raise GenerationError("the model did not return a valid answer, try again")
