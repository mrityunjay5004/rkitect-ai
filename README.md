# RKitect AI

Agentic Architectural Design Review System for residential apartment floor plans.

## Implemented Milestones

- **Milestone 1 (Foundation)**: Layered FastAPI architecture, SQLAlchemy 2.0 persistence (`review_runs`, `agent_events`, `approval_decisions`), strict Pydantic v2 schemas, `GET /health`, foundational `/v1/reviews` endpoints, and automated tests.
- **Milestone 2 (Brief Extraction Agent)**: Gemini-powered `BriefExtractor` (`app/agents/brief_extractor.py`) using the official `google-genai` SDK with structured JSON output, epistemic classification (`VERIFIED` / `ASSUMED` / `UNKNOWN`), unsupported-claim blocking/downgrading, deterministic uncertainty and contradiction detection, prioritised clarification questions, and graceful fallback.
- **Milestone 3 (Plan Ingestion, Geometry Engine, Specialists & LangGraph)**: Deterministic plan parsing (`PyMuPDF`, `OpenCV`, `JSON`), `Shapely` geometry engine (`app/tools/geometry.py`), five specialist agents (`circulation`, `daylight`, `privacy`, `clearance`, `adjacency`), `ConflictResolver`, stateful `LangGraph` workflow (`app/graph/workflow.py`) with concurrent specialist execution and human approval queue.
- **Milestone 4 (Production Deployment & Submission Readiness)**: Production audit fixes (PostgreSQL + SQLite WAL/FK support, `pool_pre_ping`, bounded file uploads, duplicate decision `409 Conflict`, structured JSON logging, hydrated `execution_events`), `Dockerfile`, `docker-compose.yml`, `render.yaml`, API examples, Postman collection, and 5-minute demo script.

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the Mermaid workflow diagram and layer responsibilities.

## Local Setup

### Prerequisites
- Python 3.11+ (verified on Python 3.12.2)

### 1. Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`). Never commit `.env`.

### 4. Run the test suite
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 5. Start the API server
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Health check: `GET http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## Deployment (Docker & Render)

### Local Docker
```bash
docker compose up --build
```
SQLite data is persisted via the `./data:/data` volume mount.

### Render (`render.yaml`)
`render.yaml` provisions:
1. A Docker-based web service (`rkitect-ai-api`) with `healthCheckPath: /health`.
2. A managed PostgreSQL database (`rkitect-db`) wired to `DATABASE_URL` so review state persists across deploys and restarts (avoiding Render's ephemeral local filesystem limitation on free web instances).
3. `GEMINI_API_KEY` configured as a secret (`sync: false`) in the Render dashboard.

## API Documentation & Demo
- Copy-paste `curl` and PowerShell examples: [docs/api_examples.md](docs/api_examples.md)
- Postman collection: [docs/postman_collection.json](docs/postman_collection.json)
- 5-minute walkthrough script: [docs/demo_script.md](docs/demo_script.md)
- Challenge evaluation results: [docs/evaluation.md](docs/evaluation.md)

## External Services & Cost Considerations
- **Google Gemini API (`google-genai`)**: Used for structured brief extraction (`gemini-3.5-flash-lite` by default, low-temperature single call per review). All other stages (plan parsing, Shapely geometry, specialist analysis, conflict resolution) run deterministically without LLM calls.
- **Render Hosting**: Free web service + free PostgreSQL tier (note: Render free web services spin down after inactivity; for guaranteed 72-hour zero-cold-start availability, use an always-on instance or periodic `/health` ping).

## Known Limitations
- Raster image (PNG/JPG) and PDF uploads preprocess contours and extract text without inventing room polygons or metric scale; deterministic Shapely clearance/overlap checks require structured `ApartmentGeometry` or JSON geometry input.
- Docker is not installed in the local build environment, so container image build was verified structurally rather than executed locally.
- Public HTTPS deployment requires pushing the repository to GitHub/GitLab and connecting it to Render with `GEMINI_API_KEY`.
