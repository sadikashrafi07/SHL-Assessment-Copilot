# SHL Conversational Assessment Recommender

Assignment-ready FastAPI service for selecting SHL Individual Test Solutions.

## Public contract

- `GET /health` returns exactly `{"status": "ok"}`.
- `POST /chat` accepts the full stateless `messages` history and returns exactly
  `reply`, `recommendations`, and `end_of_conversation`.
- Each recommendation has exactly `name`, `url`, and `test_type`; URLs are
  validated against the checked-in SHL catalog before they are returned.
- `/api/health` and `/api/chat` remain available as aliases for the existing
  Cloudflare frontend.

## Design

The service loads the checked-in 377-record catalog once and performs
deterministic lexical ranking with signals for skills, assessment type,
seniority, duration, remote/adaptive preferences, communication needs, and
mid-conversation refinements. It never makes an LLM or network call in a chat
request, so recommendations stay catalog-grounded and requests complete well
inside the 30-second evaluation limit.

## Run locally

```bash
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
pytest -q
```

Point the frontend at `http://127.0.0.1:8000`; no `/api` suffix is necessary.
The legacy suffix also works.
