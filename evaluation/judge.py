"""Asks a second model whether a sentence really follows from its quote."""

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

SYSTEM = """\
You check whether a statement is supported by a quote.

- supported is true only if the quote alone shows that the whole statement is true.
  Different wording and simple arithmetic are fine.
- supported is false if any part is missing from the quote, contradicts it, or claims more than it
  says, such as "all" for "some", "will" for "may", or a different number, date, place or direction.
- Do not use your own knowledge. A true statement that the quote does not show is not supported.
"""


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The reason comes first, so the model compares the two before it decides.
    reason: str = Field(description="One short sentence comparing the statement with the quote")
    supported: bool


class Judge:
    def __init__(self, chat: BaseChatModel):
        self._chat = chat.with_structured_output(Verdict, method="json_schema")

    def check(self, quote: str, statement: str) -> Verdict:
        prompt = f"<quote>\n{quote}\n</quote>\n\n<statement>\n{statement}\n</statement>"
        return self._chat.invoke([("system", SYSTEM), ("human", prompt)])
