"""The public API contract for the SHL assignment.

The evaluator accepts only the three fields on each recommendation.  Keep the
response model intentionally small: UI-only metadata belongs in the frontend,
not in the public scoring contract.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class TestType(str, Enum):
    K = "K"
    P = "P"
    A = "A"
    S = "S"
    L = "L"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Role
    content: str = Field(min_length=1, max_length=4_000)


class ChatRequest(BaseModel):
    """A stateless transcript; the most recent user message drives the reply."""

    model_config = ConfigDict(extra="forbid")

    messages: list[Message] = Field(default_factory=list, max_length=8)


class Recommendation(BaseModel):
    """Exactly the recommendation shape specified in the assignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=2, max_length=300)
    url: str = Field(min_length=1, max_length=2_000)
    test_type: TestType

    @field_validator("url")
    @classmethod
    def require_catalog_url(cls, value: str) -> str:
        if not value.startswith("https://www.shl.com/"):
            raise ValueError("recommendation URLs must be SHL catalog URLs")
        return value


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str = Field(min_length=1, max_length=6_000)
    recommendations: list[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False
