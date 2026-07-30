"""FastAPI entry point for the SHL assessment recommender."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.chat import router as chat_router
from app.services.assignment_agent import catalog_size


app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    version="1.0.0",
    description="A stateless, catalog-grounded recommender for SHL Individual Test Solutions.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://shl-assessment-copilot.angadimohammadsadiq.workers.dev",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/")
async def root() -> dict[str, object]:
    return {
        "message": "SHL Assessment Recommendation API running successfully",
        "status": "healthy",
        "catalog_size": catalog_size(),
    }


# Assignment routes.  Do not move these behind an API prefix: the evaluator
# calls /health and /chat directly.
app.include_router(chat_router)

# Backwards-compatible aliases for the already-deployed Cloudflare frontend.
app.include_router(chat_router, prefix="/api", include_in_schema=False)
