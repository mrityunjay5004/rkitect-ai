# RKitect AI

**An Evidence-Grounded, Human-in-the-Loop Agentic System for Residential Architectural Design Review**

[![Python 3.12](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestrated-1C3C3C)](https://www.langchain.com/langgraph)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-google--genai-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Pytest-56%20passed-2EA44F)](tests/)

RKitect AI evaluates residential apartment briefs and floor plans (`JSON`, `PDF`, `PNG`, `JPG/JPEG`) to surface spatial design risks, detect missing or contradictory requirements, coordinate five specialist architectural checks, and hold escalated design conflicts in a pending human approval queue until a lead architect signs off.

The system is built around a strict engineering principle: **never invent room dimensions, orientations, or verified daylight/clearance claims when inputs are missing or unscaled, and never auto-accept major layout trade-offs.**

---

## Live Deployment

| Resource | URL |
|---|---|
| **Live API Base** | https://rkitect-ai-api.onrender.com |
| **Swagger UI (OpenAPI Docs)** | https://rkitect-ai-api.onrender.com/docs |
| **Health Check** | https://rkitect-ai-api.onrender.com/health |
| **GitHub Repository** | https://github.com/mrityunjay5004/rkitect-ai |

> **Availability Note**: Hosted on Render's free tier; idle instances may take ~30–50 seconds to wake on the first request.

---

## Problem Statement & Solution

Single-prompt LLM chatbots fail at architectural design review in predictable ways:
- They silently invent room dimensions, north arrows, and window sill heights.
- They present low-confidence visual guesses as verified architectural facts.
- They miss contradictions inside client briefs (e.g., requesting an eight-seat dining table alongside an open-feeling living room in a compact ~92 sq m apartment).
- They collapse all reasoning into one opaque prompt with no persistence, audit trail, or human sign-off gate.

**RKitect AI** solves this with a layered FastAPI + LangGraph architecture that separates **Gemini-powered brief/annotation extraction** from **deterministic Shapely geometry**, **rule-based specialist agents**, **explicit epistemic classification**, and **persistent human-approval state** in SQLite/PostgreSQL.

---

## Key Capabilities

- **Structured Brief Extraction**: Extracts project type, area, spaces, lifestyle, furniture, privacy, circulation, daylight, and storage requirements with source provenance and confidence scores, with deterministic fallback when Gemini is unavailable.
- **Uncertainty & Contradiction Detection**: Surfaces missing inputs (north direction, drawing scale, window sills, neighbouring buildings), ambiguous room labels (`Bedroom 2 / Study`), spatial trade-offs, and prioritised clarification questions.
- **Multi-Format Plan Ingestion**: Supports structured `ApartmentGeometry` JSON, `PyMuPDF` PDF inspection, and `OpenCV` + optional `Gemini Vision` raster (`PNG`/`JPG`) inspection.
- **Deterministic Geometry Engine**: Computes room areas, furniture overlaps, door-swing intersections, and perimeter clearances with `Shapely`—strictly separating pixel-space (`units="px"`) raster geometry from metric (`units="m"`) CAD geometry.
- **Five Specialist Agents**: Runs `Circulation`, `Daylight`, `Privacy`, `Clearance`, and `Adjacency` checks concurrently with per-agent exception isolation.
- **Conflict Resolution & Human Approval Queue**: Surfaces inter-agent disagreements (`ConflictResolver`) and places major findings and escalated conflicts into `approval_items` as `pending` until explicitly accepted or rejected (`409 Conflict` on duplicate decisions).
- **Full Persistence & Observability**: Persists `review_runs`, `agent_events` (with measured `latency_ms`), `approval_decisions`, and `plan_ingestion_summary` across restarts.

---

## System Architecture

```mermaid
flowchart TD
    IN["Client Brief + Constraints + Optional Plan (JSON / PDF / PNG / JPG)"] --> API["FastAPI Router (/v1/reviews, /v1/reviews/upload)"]
    API --> WF["LangGraph StateGraph"]

    subgraph WF["LangGraph Stateful Workflow"]
        PL["1. Planner Node (Selects stages & specialists from inputs)"] --> BE["2. Brief Extraction (Gemini + Grounding + Fallback)"]
        BE -->|"Plan file or geometry supplied"| PV["3. Plan Validation (PyMuPDF / OpenCV / Vision / JSON)"]
        BE -->|"Brief-only run"| SA
        PV -->|"Valid candidate/metric geometry"| GP["4. Geometry Processing (Shapely Engine)"]
        PV -->|"Unreadable or 0 rooms (degraded)"| SA
        GP --> SA["5. Specialist Analysis (ThreadPoolExecutor)"]
        SA --> CR["6. Conflict Resolution (ConflictResolver)"]
        CR --> SY["7. Synthesis (Severity-sorted next actions)"]
        SY --> AQ["8. Human Approval Queue (Pending sign-off)"]
    end

    AQ --> DB["SQLAlchemy Persistence (SQLite locally / PostgreSQL on Render)"]
```

For layer boundaries and data-flow details, see [docs/architecture.md](docs/architecture.md).

---

## Detailed LangGraph Workflow

Implemented in [`app/graph/workflow.py`](app/graph/workflow.py) using `ReviewGraphState` ([`app/graph/state.py`](app/graph/state.py)):

1. **`planner`**: Inspects `brief`, `constraints`, `plan_file_bytes`, and `apartment_geometry`/`structured_plan_data`. Skips `plan_validation` and `geometry_processing` when no plan is provided, and skips irrelevant specialists (logging `specialist_skipped` events with explicit reasons).
2. **`brief_extraction`**: Runs `BriefExtractor` (Gemini structured JSON output + `validate_and_ground_brief`), falling back deterministically on API/timeout/malformed errors while preserving the run record.
3. **`plan_validation`**: Validates file size (`<= 15 MB`), extensions, and magic bytes; parses `JSON`, `PDF`, or `PNG`/`JPG`; emits `plan_validated`, `plan_degraded`, or `plan_unreadable` events.
4. **`geometry_processing`**: Runs `analyze_geometry` (`Shapely`) on valid polygons. Skips metric shared-wall tolerance (`0.05`) when `units == "px"`.
5. **`specialist_analysis`**: Executes selected specialists concurrently via `ThreadPoolExecutor`. Any specialist exception or timeout is caught per agent (`status="failed"`, measured `latency_ms`, safe `ErrorDetail`) without aborting sibling specialists.
6. **`conflict_resolution`**: Runs `ConflictResolver.resolve` over actionable findings (excluding missing-data notices) to expose genuine spatial trade-offs without forcing fake consensus.
7. **`synthesis`**: Computes `overall_risk_level` and orders top `next_actions` by severity and confidence.
8. **`approval_queue`**: Enqueues findings with `requires_approval=True` or `HIGH`/`CRITICAL` severity, plus any escalated `AgentDisagreement` (`conflict_001`, ...), all initialized as `decision_status="pending"`. Sets final run status to `awaiting_approval` (or `completed` if no items require approval).

---

## Specialist Agents

All five specialists are deterministic, rule- and geometry-driven Python modules in [`app/agents/`](app/agents/) (LLM calls are used for brief extraction and optional raster annotation inspection, not inside the five specialist rules):

| Agent | Module | Responsibilities | Grounding & Degradation Behaviour |
|---|---|---|---|
| **Circulation** | [`circulation_agent.py`](app/agents/circulation_agent.py) | Evaluates disconnected rooms, door-swing intersections, narrow perimeter clearances (`< 0.85m`), and storage-vs-corridor tension. | Skips metric `< 0.85m` thresholds on pixel-space (`units="px"`) geometry; downgrades unverified raster openings to `MEDIUM` / `conf=0.40`. |
| **Daylight** | [`daylight_agent.py`](app/agents/daylight_agent.py) | Checks prerequisites (true north, window sill heights, neighbouring-building data) and flags windowless rooms. | Treats `UNKNOWN` and `VISUALLY_INFERRED` north orientation as unverified; never invents solar gain or lux values. |
| **Privacy** | [`privacy_agent.py`](app/agents/privacy_agent.py) | Detects direct doors between public (`living`, `dining`, `kitchen`) and private (`bedroom`, `primary`, `bath`, `study`) rooms, plus WFH/guest dual-use conflicts. | On verified `USER_PROVIDED` JSON doors, emits `HIGH` (`requires_approval=True`); on raster inputs, emits a single `INFO` (`conf=0.35`, `verified=False`) confirmation notice instead of direct-exposure claims. |
| **Clearance** | [`clearance_agent.py`](app/agents/clearance_agent.py) | Detects `Shapely` furniture-to-furniture overlaps and tight perimeter pull-out clearances (`< 0.75m`). | Never invents furniture footprints; returns `degraded` when footprints are absent and skips metric `< 0.75m` checks on `units="px"`. |
| **Adjacency** | [`adjacency_agent.py`](app/agents/adjacency_agent.py) | Evaluates kitchen-to-social adjacency, kitchen partial-screening goals, and primary-bedroom/kitchen shared walls. | On raster inputs, emits a single `INFO` (`conf=0.35`, `verified=False`) observation rather than turning unverified edges into confirmed isolation or exposure claims. |

Every `Finding` includes `finding_id`, `category`, `title`, `description`, `severity`, `confidence`, `evidence` (or named `assumptions`), `recommendation`, `requires_approval`, and `decision_status`.

---

## Raster Ingestion & Gemini Vision Pipeline

Implemented in [`app/tools/plan_parser.py`](app/tools/plan_parser.py):

1. **OpenCV Preprocessing**: Decodes `PNG`/`JPG` bytes, counts contours, and extracts well-bounded interior regions (`_extract_enclosed_regions` with morphological wall closing and `_deduplicate_regions` overlap/containment filtering).
2. **Optional Gemini Vision Annotation Extraction (`GeminiRasterInspector`)**: Extracts visibly printed room labels, normalized `bbox_1000` regions, candidate north arrow, candidate scale bar text, and candidate door/opening connections.
3. **Strict Connection & Coordinate Gating**:
   - **No blind positional fallback**: If a Vision room lacks a valid `bbox_1000`, it is retained in `extracted_text` only—never paired with an arbitrary OpenCV polygon.
   - **Unique deterministic IDs**: `_slugify_room_id` deduplicates repeated labels (`Bedroom`, `Bedroom` → `bedroom`, `bedroom_2`).
   - **No fabricated coordinates**: Raster windows and openings set `position=None` (never `(0, 0)` or room centroids).
   - **Connection promotion gate**: A Vision connection is promoted to `doors_and_openings` / `adjacencies` (`VISUALLY_INFERRED`) only if both room IDs resolve uniquely, `is_ambiguous=False`, `evidence_description` is non-empty, `opening_bbox_1000` is valid, `door_arc_visible=True` for doors, and `_opening_consistent_with_rooms` confirms in pixel space (`margin = max(12 px, 3% of max dimension)`) that the opening intersects both room polygons. Self-reported Gemini confidence cannot bypass missing visible evidence.
   - **Rejected connections**: Retained solely in `plan_ingestion_summary.warnings` (e.g., `Bathroom 1 <-> Dining Area`), never in `doors_and_openings` or `adjacencies`.

> **Important**: All raster-derived room polygons, scale annotations (`1:100`), north arrows, openings, and adjacencies use **pixel coordinates (`units="px"`)** and remain **`VISUALLY_INFERRED` (`verified=False`, `scale_verified=False`)**. Metric clearances and verified solar orientation require confirmed scale / structured geometry.

---

## Evidence Grounding & Epistemic Safety Model

| Classification | Meaning | Where Applied |
|---|---|---|
| `VERIFIED` | Explicitly stated in client brief/constraints or backed by verified `USER_PROVIDED` / `DERIVED` CAD geometry. | Pydantic validators reject `VERIFIED` claims with speculative sources or confidence `< 0.5`. |
| `ASSUMED` | Inferred or downgraded claim backed by an explicit assumption. | `validate_and_ground_brief` downgrades ungrounded model claims (e.g., fabricated orientation/dimensions) to `ASSUMED` (`conf <= 0.35`). |
| `UNKNOWN` | Missing or unverified architectural input. | Missing north direction, unverified scale, missing window sills, missing neighbouring buildings, `Bedroom 2 / Study` primary role. |
| `VISUALLY_INFERRED` | Extracted from raster image (`PNG`/`JPG`) or unscaled PDF render in pixel space. | `MeasurementSource.VISUALLY_INFERRED` cannot be marked `verified=True`; specialist findings are capped (`INFO`/`MEDIUM`, `conf <= 0.45`, `requires_approval=False`). |

---

## Human Approval & Conflict Resolution

- `ConflictResolver` ([`app/agents/conflict_resolver.py`](app/agents/conflict_resolver.py)) filters out missing-information notices so brief-only runs do not create false conflicts, and escalates genuine inter-agent trade-offs (e.g., social-zone capacity/screening vs. clear circulation) into `agent_disagreements`.
- `approval_queue_node` places every `requires_approval=True` / `HIGH` / `CRITICAL` finding and every escalated `AgentDisagreement` (`conflict_001`, ...) into `approval_items` with `decision_status="pending"`.
- Architects submit `accepted` or `rejected` decisions via `POST /v1/reviews/{run_id}/decisions`. Once decided, duplicate submissions return `409 Conflict` (`DuplicateDecisionError`) to protect audit integrity.

---

## API Endpoint Reference

| Method | Endpoint | Purpose | Success / Key Status Codes |
|---|---|---|---|
| `GET` | `/health` | Service and live database connectivity check | `200 OK` / `503 Service Unavailable` |
| `POST` | `/v1/reviews` | Create review run from JSON (`brief`, `constraints`, optional `apartment_geometry`, `run_full_review`) | `201 Created` / `422` |
| `POST` | `/v1/reviews/upload` | Create review run with multipart form (`brief`, `constraints_json`, optional `plan_file` `<= 15 MB`) | `201 Created` / `413` / `422` |
| `POST` | `/v1/reviews/{run_id}/brief` | Run or re-run Gemini brief extraction on an existing run | `200 OK` / `404` |
| `POST` | `/v1/reviews/{run_id}/run` | Execute the full LangGraph workflow on an existing run | `200 OK` / `404` |
| `GET` | `/v1/reviews/{run_id}` | Retrieve persisted run state, findings, conflicts, `execution_events`, `plan_ingestion_summary`, and `approval_items` | `200 OK` / `404` |
| `POST` | `/v1/reviews/{run_id}/decisions` | Accept or reject a pending approval item (`finding_id`, `decision`, optional `reviewer_note`) | `200 OK` / `404` / `409` / `422` |

- Swagger UI: `/docs` · OpenAPI Schema: `/openapi.json`
- Full request/response examples and Postman collection: [docs/api_examples.md](docs/api_examples.md), [docs/postman_collection.json](docs/postman_collection.json).

---

## API Usage Example

### Upload a Floor Plan Image (`POST /v1/reviews/upload`)

```bash
curl -X POST "https://rkitect-ai-api.onrender.com/v1/reviews/upload" \
  -F "brief=Design a compact two-bedroom apartment for a couple who work from home and occasionally host parents. The living room should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should feel private. Maximise storage without making circulation feel narrow." \
  -F 'constraints_json=["Apartment area: approximately 92 sq m.","The north direction is not supplied.","The plan labels one room as Bedroom 2 / Study.","The client requests both an eight-seat dining table and an open-feeling living room.","The drawing scale may be missing or unreliable.","No information is supplied about window sill heights or neighbouring buildings."]' \
  -F "plan_file=@sample_data/compact_two_bed_apartment.json"
```

### Submit a Human Approval Decision (`POST /v1/reviews/{run_id}/decisions`)

```bash
curl -X POST "https://rkitect-ai-api.onrender.com/v1/reviews/<run_id>/decisions" \
  -H "Content-Type: application/json" \
  -d '{
    "finding_id": "conflict_001",
    "decision": "accepted",
    "reviewer_note": "Use an extendable dining table and recessed hallway joinery."
  }'
```

---

## Example Persisted Review Lifecycle

Verified on the live Render deployment (`rev_abcd554e2018`, `POST /v1/reviews/upload` → `201 Created`, followed by `GET /v1/reviews/rev_abcd554e2018` → `200 OK`):

- **Extracted**: `8` candidate rooms (`units="px"`, `scale_verified=False`), `3` spatially consistent candidate openings (`VISUALLY_INFERRED`), while the ungrounded `Bathroom 1 <-> Dining Area` connection was rejected into `plan_ingestion_summary.warnings`.
- **Execution**: `12` persisted `execution_events`, `0` errors.
- **Findings (`8`)**:
  - Raster privacy (`priv_raster_candidates`) and adjacency (`adj_raster_unverified`) emitted as `severity="info"`, `confidence=0.35`, `verified=False`, `requires_approval=False`.
  - Daylight (`daylight_unverifiable`), clearance (`clear_no_footprints`), circulation (`circ_disconnected`, `circ_storage_tension`), and brief-based privacy (`priv_wfh_guest_conflict`) surfaced with explicit provenance and assumptions.
- **Conflict & Approval**: `1` escalated `AgentDisagreement` created `approval_items: [{"finding_id": "conflict_001", "severity": "high", "decision_status": "pending"}]`, setting run `status` to `"awaiting_approval"`.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **API & Serving** | FastAPI, Uvicorn |
| **Agent Orchestration** | LangGraph (`StateGraph`) |
| **LLM & Vision** | Google Gemini (`google-genai`, default `gemini-3.5-flash-lite`) |
| **Validation & Contracts** | Pydantic v2, `pydantic-settings` |
| **Plan & Geometry Processing** | Shapely, OpenCV (`opencv-python-headless`), PyMuPDF (`pymupdf`) |
| **Persistence** | SQLAlchemy 2.0, SQLite (local WAL + FK), PostgreSQL (`psycopg[binary]` on Render) |
| **Testing** | Pytest, HTTPX |
| **Deployment** | Docker, Docker Compose, Render (`render.yaml`) |

---

## Local Setup & Configuration

### Prerequisites
- Python 3.11+ (verified on Python 3.12.2)
- Google Gemini API key

### Setup Steps
```powershell
git clone https://github.com/mrityunjay5004/rkitect-ai.git
cd rkitect-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your local credentials in `.env` (never commit `.env`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
DATABASE_URL=sqlite:///./rkitect_ai.db
```

Run tests and start the server:
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## Docker & Render Deployment

### Local Docker
```bash
docker compose up --build
```
`docker-compose.yml` mounts `./data:/data` for persistent SQLite storage and exposes port `8000` with a `/health` check.

### Render (`render.yaml`)
`render.yaml` provisions:
- **`rkitect-ai-api`**: Docker web service with `healthCheckPath: /health`.
- **`rkitect-db`**: Managed PostgreSQL database bound to `DATABASE_URL` (normalized to `postgresql+psycopg://` in `app/models/db.py`, avoiding Render's ephemeral local filesystem).
- **`GEMINI_API_KEY`**: Configured as a secret (`sync: false`) in the Render dashboard.
- **Additive Schema Migration**: `init_db()` safely inspects and adds `plan_ingestion_summary_json` on startup, handling concurrent multi-worker starts idempotently.

---

## Testing & Evaluation

Executed `.\.venv\Scripts\pytest.exe -v`:
- **56 passed in 4.17s** (`0` failed, `0` skipped; external Gemini API calls mocked in automated tests).
- Coverage includes:
  - Health, SQLite persistence across restarts, and PostgreSQL URL normalization.
  - Brief extraction, epistemic downgrading (`VERIFIED`/`ASSUMED`/`UNKNOWN`), deduplication, and Gemini failure/malformed-JSON recovery.
  - `JSON`/`PDF`/`PNG`/`JPG` ingestion, `Shapely` overlap/clearance/door-swing checks, spatial consistency gating, three-room junction safety, and `USER_PROVIDED` JSON parity.
  - Approval lifecycle (`pending` → `accepted`/`rejected`, `409 Conflict` duplicates, `422`/`404`, `plan_ingestion_summary` persistence, and concurrent `init_db` migration safety).

---

## Project Structure

```text
rkitect-ai/
├── app/
│   ├── agents/          # BriefExtractor, 5 specialists, ConflictResolver
│   ├── api/             # FastAPI routers (/health, /v1/reviews)
│   ├── graph/           # LangGraph StateGraph & ReviewGraphState
│   ├── models/          # SQLAlchemy ORM (db.py), enums, Pydantic v2 schemas
│   ├── services/        # Review lifecycle, persistence, approval state transitions
│   ├── tools/           # plan_parser.py, geometry.py, validators.py, evidence.py
│   ├── config.py        # Environment-based settings
│   ├── logging_config.py
│   └── main.py
├── docs/
│   ├── api_examples.md
│   ├── architecture.md
│   ├── demo_script.md
│   ├── development_log.md
│   ├── evaluation.md
│   └── postman_collection.json
├── sample_data/
│   └── compact_two_bed_apartment.json
├── tests/
├── AGENTS.md
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## Known Limitations & Future Improvements

- **No Frontend UI**: Backend API + Swagger UI only (`GET /docs`).
- **Raster Geometry Is Pixel-Space & Unverified**: Raster uploads do not produce verified metric dimensions, furniture footprints, or verified solar orientation; reliable metric clearance checks require structured `ApartmentGeometry` JSON or confirmed scale calibration.
- **Deterministic Specialists**: The five specialist agents use deterministic `Shapely` and architectural rules rather than separate LLM calls; future iterations can add scale-bar calibration and optional LLM-assisted spatial commentary behind the same grounding validators.
- **Render Free-Tier Spin-Down**: Free web services spin down after inactivity and free PostgreSQL tiers have expiration limits.

---

## Documentation & Demo Resources

- [Architecture & Workflow](docs/architecture.md)
- [Challenge Evaluation](docs/evaluation.md)
- [Five-Minute Demo Script](docs/demo_script.md)
- [API Examples (cURL & PowerShell)](docs/api_examples.md)
- [Postman Collection](docs/postman_collection.json)
- [Engineering & Coding-Agent Log](docs/development_log.md)
- [Engineering Rules & Conventions](AGENTS.md)

---

## AI-Assisted Development Practices

Built incrementally across four milestones using repository-scoped engineering rules ([`AGENTS.md`](AGENTS.md)) and an auditable decision log ([`docs/development_log.md`](docs/development_log.md)), recording human-directed prompts, caught coding-agent defects (e.g., `response_schema` `exclusiveMinimum` rejection, blind OpenCV index fallback, and `init_db` concurrent migration race), and component attribution.

---

Built by **Mrityunjay Tiwari**  
[GitHub](https://github.com/mrityunjay5004) · [Repository](https://github.com/mrityunjay5004/rkitect-ai) · [LinkedIn](https://www.linkedin.com/in/mrityunjaytiwari5004/)
