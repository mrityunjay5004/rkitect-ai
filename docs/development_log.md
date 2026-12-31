# Development Log

This log records actual implementation decisions, prompts, corrections, and rejected approaches made during development.

## Milestone 1: Backend Foundation

### Decisions
1. **Python 3.12 Virtual Environment**: Selected the system's Python 3.12.2 installation over Python 3.10.11 to satisfy the Python 3.11+ requirement.
2. **Strict Schema Grounding (`app/models/schemas.py`)**: Added a Pydantic `model_validator` on `Finding` requiring every finding to contain at least one `EvidenceItem` or one explicitly named entry in `assumptions`. This enforces traceability at the data-contract level rather than relying solely on prompt instructions.
3. **Persistence Schema (`app/models/db.py`)**: Modeled three tables (`review_runs`, `agent_events`, `approval_decisions`) in SQLite using SQLAlchemy 2.0 so review state, execution traces, and human approval audit records survive server restarts.
4. **Foundational Review Endpoints (`app/api/reviews.py`)**: Implemented `POST /v1/reviews`, `GET /v1/reviews/{run_id}`, and `POST /v1/reviews/{run_id}/decisions` backed by `app/services/review_service.py` in `PENDING` mode (no Gemini/LangGraph calls yet) so HTTP validation, persistence, and error handling are testable immediately.

### Corrections & Adjustments
- **Sandbox Network Restriction**: Initial `pip install -r requirements.txt` failed inside the network-isolated sandbox (`getaddrinfo failed`). Re-ran dependency installation outside the sandbox while keeping test execution and local server checks inside the sandbox.
- **`pytest` Module Resolution**: Added `pyproject.toml` (`pythonpath = ["."]`) so `.\.venv\Scripts\pytest.exe -v` resolves `app` reliably on Windows.

## Milestone 2: Brief Extraction Agent

### Decisions
1. **Gemini Wire Schema vs. Strict Validation Schema (`app/agents/brief_extractor.py`)**: Separated `_GeminiWireOutput` (passed to `response_schema`) from `_GeminiExtractionOutput` and `StructuredBrief` (validated with Pydantic v2). Live testing showed `google-genai`'s schema transformer rejects JSON Schema `exclusiveMinimum` produced by `gt=0`. Keeping `_GeminiWireOutput` clean for Gemini while validating strict numeric/length bounds in `_parse_gemini_response` resolved both API compatibility and strict schema validation.
2. **Deterministic Grounding & Safeguard Layer (`validate_and_ground_brief`)**: Added deterministic verification after LLM extraction so unsupported `VERIFIED` claims (e.g., fabricated area values, orientation when north is missing, sill heights, neighbouring buildings, or ungrounded room dimensions) are automatically blocked or downgraded to `ASSUMED`/`UNKNOWN`.
3. **Separate Contradiction & Uncertainty Analyzers**: Implemented standalone `detect_uncertainties`, `detect_contradictions`, and `generate_clarification_questions` functions so spatial trade-offs (eight-seat dining table vs. open living, max storage vs. non-narrow circulation, kitchen exposure, dual-use Bedroom 2 / Study) and all 7 uncertainty checks work deterministically both alongside Gemini and during graceful fallback.
4. **Graceful Degradation (`app/services/review_service.py`)**: `create_review_run` persists the `ReviewRun` before calling `extract_brief_for_review`. If Gemini is unconfigured, times out, hits rate limits, or returns malformed output, the persisted run is preserved, a safe `ErrorDetail` (no API keys or prompts) and `AgentEvent` are logged, and deterministic fallback extraction populates uncertainties, contradictions, and clarification questions.

### Corrections & Adjustments
- **Malformed Negative Area Detection**: During Milestone 2 testing, `{"area_sqm": {"value": -50}}` initially slipped past validation because `_GeminiAreaPayload.value` lacked `gt=0` and `UNKNOWN` status nulled the value before `SourcedAreaMeasurement` ran. Enforced strict bounds on `_GeminiAreaPayload` (`gt=0`), `_GeminiCountPayload` (`ge=0`), and confidence fields (`0.0..1.0`) directly in `_parse_gemini_response`.
- **Active Gemini Model Default**: Live verification against the Google Gen AI API returned `404 NOT_FOUND` for `gemini-2.5-flash` on this key with guidance to use `gemini-3.5-flash-lite`. Updated the default `GEMINI_MODEL` in `app/config.py` and `.env.example` to `gemini-3.5-flash-lite` and verified live extraction (`used_gemini=True`).
- **Windows Sandbox `socketpair()` Behaviour**: Observed that FastAPI `TestClient` (via `anyio` event loop `_make_self_pipe`) hangs on `socket.socketpair()` inside the Windows sandbox; automated `TestClient` suites and Uvicorn server checks run cleanly outside the sandbox.

### Known Limitations
- Floor-plan PDF/image parsing (PyMuPDF/OpenCV) and Shapely geometry verification are deferred to Milestone 3+.
- Specialist review agents (circulation, daylight, privacy, clearances, adjacency) and LangGraph orchestration are not implemented yet; `ReviewStatus` remains `pending` after brief extraction.
- Contradiction detection combines Gemini output with deterministic rules for common residential spatial trade-offs; novel brief contradictions outside those patterns rely on the Gemini model response.

## Milestone 3: Plan Ingestion, Geometry Engine, Specialist Agents & LangGraph

### Decisions
1. **Sourced Geometry Contracts (`app/models/schemas.py`, `app/models/enums.py`)**: Added `ApartmentGeometry`, `RoomGeometry`, `OpeningGeometry`, `WindowGeometry`, `FurnitureFootprint`, `RoomAdjacencyEdge`, and `ScaleInfo` with `MeasurementSource` (`USER_PROVIDED`, `DERIVED`, `VISUALLY_INFERRED`, `UNKNOWN`). Validators prevent `VISUALLY_INFERRED` or `UNKNOWN` values from being marked `verified=True`.
2. **Deterministic Tools (`app/tools/`)**: Separated file validation (`validators.py`), PDF/image/JSON parsing (`plan_parser.py` using `pymupdf` and `cv2`), `Shapely` spatial analysis (`geometry.py`), and evidence/downgrade helpers (`evidence.py`). Raster images and PDFs never invent metric scale; unscaled Shapely calculations are explicitly marked unverified.
3. **Concurrent Specialist Execution & Fault Isolation (`app/graph/workflow.py`)**: Built a LangGraph `StateGraph` (`planner -> brief_extraction -> conditional plan_validation -> conditional geometry_processing -> specialist_analysis -> conflict_resolution -> synthesis -> approval_queue`). Specialist agents execute concurrently via `ThreadPoolExecutor` with per-agent exception isolation so a single specialist failure does not abort the review run.
4. **Backward-Compatible API Integration (`app/api/reviews.py`, `app/services/review_service.py`)**: Preserved `POST /v1/reviews` brief-only behavior when no geometry/full-review flag is supplied, while triggering the full LangGraph workflow when `apartment_geometry`, `structured_plan_data`, `run_full_review=True`, `POST /v1/reviews/upload`, or `POST /v1/reviews/{run_id}/run` is used.

### Verification Evidence
- All 29 automated tests (`tests/test_health.py`, `tests/test_database.py`, `tests/test_validation.py`, `tests/test_brief_extractor.py`, `tests/test_milestone3_workflow.py`) passed in `1.13s` after final edits.

## Milestone 4: Production Deployment & Submission Readiness

### Production Issues Fixed
1. **Database Connection & Cloud PostgreSQL Support (`app/models/db.py`, `requirements.txt`)**: Added `pool_pre_ping=True`, `postgres://`/`postgresql://` -> `postgresql+psycopg://` normalization, `psycopg[binary]`, automatic parent directory creation for file-backed SQLite paths, and SQLite `PRAGMA foreign_keys=ON` / `PRAGMA journal_mode=WAL`.
2. **Lifecycle & Safe Error Handling (`app/main.py`)**: Added `engine.dispose()` on shutdown, `CORSMiddleware`, structured JSON logging (`app/logging_config.py`), and a global unhandled exception handler returning safe JSON without stack traces.
3. **Upload Size Guard (`app/api/reviews.py`)**: Bounded `plan_file.read(MAX_PLAN_FILE_BYTES + 1)` to prevent memory exhaustion and return HTTP `413` on oversized uploads.
4. **Approval Immutability & Observability (`app/services/review_service.py`, `app/models/schemas.py`)**: Added `DuplicateDecisionError` (`409 Conflict`) preventing overwriting accepted/rejected decisions, and hydrated `execution_events` and `agent_execution_statuses` on `GET /v1/reviews/{run_id}`.

### Deployment & Documentation
- Added `Dockerfile`, `.dockerignore`, `docker-compose.yml`, and `render.yaml` (using managed Render PostgreSQL instead of ephemeral SQLite storage).
- Added `docs/api_examples.md`, `docs/postman_collection.json`, `docs/demo_script.md`, and recorded live evaluation results in `docs/evaluation.md`.

## Coding-Agent Practice & Attribution Evidence

### Key Human-Directed Prompts & Decisions
1. **Incremental Milestone Gating**: Directed the coding agent to build and verify Milestone 1 (FastAPI + SQLite + Pydantic contracts) before adding Gemini, then Milestone 2 (Brief Extractor), Milestone 3 (Tools + Specialists + LangGraph), and Milestone 4 (Docker + Render + Audit) instead of generating a monolithic app in one pass.
2. **Hard Epistemic & Approval Safeguards**: Enforced `VERIFIED`/`ASSUMED`/`UNKNOWN` provenance, `MeasurementSource` (`USER_PROVIDED`/`DERIVED`/`VISUALLY_INFERRED`/`UNKNOWN`), and mandatory `pending` human approval state via Pydantic validators and service-layer `DuplicateDecisionError` (`409`).
3. **Environment & Secret Hygiene**: Instructed the agent to store `GEMINI_API_KEY` only in local `.env` (gitignored), use `.env.example` placeholders, and keep automated tests 100% offline/mocked.

### Rejected Suggestions & Corrections of Agent Defects
1. **Malformed Negative Area Bypass (Detected by Pytest, Milestone 2)**: The agent's initial `_GeminiAreaPayload` omitted `gt=0`, allowing `{"area_sqm": {"value": -50}}` to pass validation when `status` defaulted to `UNKNOWN`. Corrected by adding `gt=0` / `ge=0` / `min_length=1` bounds directly on `_GeminiAreaPayload`, `_GeminiCountPayload`, and `_GeminiItemPayload`.
2. **Gemini `response_schema` `exclusiveMinimum` Crash (Detected by Live API Test, Milestone 2)**: Passing Pydantic `gt=0` constraints directly to `google-genai`'s `response_schema` raised `ValidationError: exclusiveMinimum Extra inputs are not permitted`. Corrected by splitting `_GeminiWireOutput` (clean JSON schema for Gemini) from `_GeminiExtractionOutput` (strict post-parse validation).
3. **Deprecated `gemini-2.5-flash` Default & Hardcoded Planner Selection (Detected by Live API & Phase 1 Audit)**: Updated default `GEMINI_MODEL` to `gemini-3.5-flash-lite` after live `404 NOT_FOUND`, and replaced the hardcoded 5-agent list in `planner_node` (`app/graph/workflow.py`) with input-driven selection and `"skipped"` status tracking, plus severity-sorted `next_actions` in `synthesis_node`.
4. **Dead Code in `app/tools/geometry.py` (Detected by Code Audit)**: Removed unreachable `MeasurementSource.ASSUMED if False` branch in `analyze_geometry`.

### Component Attribution
- **Human-Directed Architecture & Evaluation**: System boundaries (`AGENTS.md`), milestone specifications, challenge brief constraints, `.env` credential management, and Git/Render deployment ownership.
- **Coding-Agent-Proposed & Verified Code**: FastAPI routers (`app/api/`), service orchestration (`app/services/`), SQLAlchemy/Pydantic models (`app/models/`), `BriefExtractor` and 5 specialist agents + `ConflictResolver` (`app/agents/`), LangGraph workflow (`app/graph/`), PyMuPDF/OpenCV/Shapely tools (`app/tools/`), synthetic fixture (`sample_data/compact_two_bed_apartment.json`), and 39 automated tests (`tests/`).
- **Third-Party Components**: `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`, `sqlalchemy`, `psycopg[binary]`, `langgraph`, `google-genai`, `shapely`, `opencv-python-headless`, `pymupdf`, `pytest`, `httpx`.

## Post-Deployment Audit Fixes

### Issues Identified & Resolved
1. **Conflict Escalation → Approval Queue Disconnect (`app/agents/conflict_resolver.py`, `app/graph/workflow.py`)**:
   - `ConflictResolver.resolve` previously included missing-data notices (`circ_001`, `clear_no_footprints`, `adj_no_rooms`, `priv_unverified`, `daylight_unverifiable`), causing false escalations when geometry was absent, while `approval_queue_node` ignored `agent_disagreements`, leaving `approval_items` empty when escalated conflicts had `MEDIUM` / `requires_approval=False` findings.
   - Fixed by filtering non-actionable missing-data notices in `ConflictResolver` and having `approval_queue_node` emit pending `ApprovalItem` entries (`conflict_001`, etc.) for all escalated `AgentDisagreement`s.
2. **Epistemic `UNKNOWN` vs. `ASSUMED` Normalization (`app/agents/brief_extractor.py`)**:
   - Fixed `validate_and_ground_brief` so explicit user-supplied approximate `area_sqm` (e.g., `92 sq m` in constraints) is classified as `VERIFIED` (`is_approximate=True`) rather than `ASSUMED`, and fixed `detect_uncertainties` so missing/not-supplied items are normalized to `UNKNOWN` even if Gemini tags them `ASSUMED`.
3. **Failed Specialist Latency Measurement (`app/graph/workflow.py`)**:
   - Updated `specialist_analysis_node._run_one` to measure actual elapsed `latency_ms` even when a specialist raises an exception.
4. **Regression Tests (`tests/test_production_readiness.py`)**:
   - Added 3 regression tests (`test_escalated_conflict_creates_pending_approval_item_and_persists_decision`, `test_unverifiable_brief_only_run_does_not_create_false_conflicts_or_approvals`, `test_unknown_vs_assumed_epistemic_normalization`); all 39 tests pass.

## Raster Floor-Plan Ingestion Audit & Fix (Run `rev_382a5279b04f`)

### Root Cause
`_parse_image_plan` in `app/tools/plan_parser.py` only ran Canny edge counting and returned an empty `ApartmentGeometry(rooms=[])`, causing `plan_validation_node` to report `rooms=0` and skip `geometry_processing_node`.

### Implemented Fix
1. **OpenCV Enclosed-Region Detection (`app/tools/plan_parser.py`)**: Added `_extract_enclosed_regions` using morphological wall closing and connected-component enclosure filtering (`solidity >= 0.45`, bounded away from image edges) in pixel space (`units="px"`, `MeasurementSource.VISUALLY_INFERRED`, `verified=False`).
2. **Schema-Validated Gemini Vision Inspection (`GeminiRasterInspector`)**: Added optional multimodal extraction for visible room labels, normalized bounding boxes, candidate north arrow, candidate scale bar, and visible door/opening connections—never promoting raster-inferred scale, north orientation, or dimensions to `VERIFIED`.
3. **Explicit Degraded Status & Pixel-Space Specialist Guards (`app/graph/workflow.py`, `app/agents/`)**: When no rooms can be extracted from a raster image, `plan_validation` logs `plan_degraded` (`rooms=0`) and skips geometry processing; when pixel-space candidate rooms exist, `CirculationAgent` and `ClearanceAgent` avoid applying metric `0.85m`/`0.75m` thresholds to pixel units, and `DaylightAgent` treats `VISUALLY_INFERRED` north orientation as unverified.
