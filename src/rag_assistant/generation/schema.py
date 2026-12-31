"""The JSON the model must return.

The quote comes before the statement on purpose: the model writes fields in order, so it has
to find its evidence before it words the answer.
"""

from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: int = Field(description="Number of the source that supports the statement")
    quote: str = Field(description="Words copied exactly from that source, 5 to 40 words")
    statement: str = Field(description="One sentence of the answer, supported by the quote")


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool = Field(description="True only if the sources contain the answer")
    claims: list[Claim] = Field(description="The answer, or an empty list if not answerable")
