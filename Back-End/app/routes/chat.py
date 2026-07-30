"""Assignment-compliant HTTP routes.

The agent itself is synchronous and deterministic; keeping this layer thin
makes the public contract easy to audit and prevents network calls in a chat
request.
"""

from fastapi import APIRouter

from app.models.schemas import ChatRequest, ChatResponse
from app.services.assignment_agent import catalog_size, respond


router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Readiness endpoint required by the assignment."""
    # Force the small local catalog to load before reporting readiness while
    # preserving the exact one-field health response required by the evaluator.
    catalog_size()
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    return respond(request.messages)
