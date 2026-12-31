# AGENTS.md — RKitect AI Engineering Guide

## Project Purpose

**RKitect AI** is an Agentic Architectural Design Review System that evaluates residential apartment floor plans against client briefs, design requirements, and architectural constraints. It surfaces design risks, grounds findings in traceable evidence or explicit assumptions, detects contradictions and uncertainty, and enforces human architect approval before major recommendations are accepted.

## Architecture Boundaries

Maintain strict separation across layers:

1. `app/api/` — HTTP routing, request parsing, status codes, and response serialization only. No business logic or direct SQL queries.
2. `app/services/` — Business logic, persistence orchestration, and human approval state transitions.
3. `app/models/` — SQLAlchemy ORM models (`db.py`), domain enums (`enums.py`), and Pydantic v2 schemas (`schemas.py`).
4. `app/agents/` — Specialist reasoning agents (circulation, daylight, privacy, clearances, adjacency, brief structuring). Each specialist has a single focused responsibility.
5. `app/graph/` — LangGraph workflow definitions, routing logic, and shared state.
6. `app/tools/` — Deterministic file parsing (PyMuPDF, OpenCV), geometry analysis (Shapely), and evidence extraction.
7. `tests/` — Automated unit and integration tests using isolated SQLite databases.

Never place application logic in `app/main.py`. Never collapse multiple specialists into a single giant prompt.

## Coding Conventions

- Python 3.11+ with full type hints on functions, methods, and return types.
- Pydantic v2 for all external request/response contracts and internal structured outputs.
- SQLAlchemy 2.0 typed `Mapped` columns for SQLite persistence.
- Explicit exception handling with domain-specific errors mapped cleanly to HTTP responses.
- Keep functions small, modular, and easy to explain.

## Security & Grounding Safeguards

- Load all secrets and configuration from environment variables (`app/config.py`). Never hardcode or commit API keys.
- Never expose API keys, system prompts, or private chain-of-thought in API responses or logs.
- Never invent room dimensions, north direction, or room labels not supplied in the input.
- Never claim verified daylight conditions without sufficient orientation and window data.
- Never automatically accept major redesign recommendations; they must remain `pending` until explicitly accepted or rejected via `POST /v1/reviews/{run_id}/decisions`.
- Every `Finding` must include at least one `EvidenceItem` or named assumption.
- Every extracted brief item must carry an epistemic classification (`VERIFIED`, `ASSUMED`, or `UNKNOWN`), provenance `source`, and `confidence`. Never promote an assumption or ungrounded model claim to `VERIFIED`.
- Preserve existing SQLite review data on Gemini API failures, timeouts, rate limits, or malformed responses, and log safe `AgentEvent` / `ErrorDetail` entries without secrets or system prompts.

## Test & Verification Commands

Run automated tests:
```powershell
.\.venv\Scripts\pytest.exe -v
```

Start the local FastAPI server:
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify health endpoint:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Verify OpenAPI docs:
Open `http://127.0.0.1:8000/docs` in a browser or fetch `http://127.0.0.1:8000/openapi.json`.
