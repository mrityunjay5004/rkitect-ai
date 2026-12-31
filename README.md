# RKitect AI

### Evidence-Grounded, Human-in-the-Loop Agentic Architectural Design Review

<p align="center">
  **Python 3.12 · FastAPI · LangGraph · Gemini · Shapely · Pydantic v2**
</p>

<p align="center">
  An agentic system that analyzes residential architectural briefs and floor plans, identifies spatial risks, coordinates specialist agents, and escalates critical design decisions for human approval.
</p>

<p align="center">
  [Live API](https://rkitect-ai-api.onrender.com) ·
  [Swagger Docs](https://rkitect-ai-api.onrender.com/docs) ·
  [GitHub](https://github.com/mrityunjay5004/rkitect-ai)
</p>

---

## Overview

RKitect AI transforms unstructured residential design requirements and floor plans into structured, evidence-grounded architectural reviews.

Built with **FastAPI and LangGraph**, it combines Gemini-powered requirement extraction, Shapely-based geometry analysis, five specialist agents, conflict resolution, and persistent human approval workflows.

**Core principle:** Never invent dimensions, orientations, or verified architectural claims when evidence is missing. Never automatically approve major design trade-offs.

## Key Features

- **Intelligent Brief Extraction:** Gemini-powered extraction of requirements, constraints, ambiguities, and contradictions with deterministic fallback.
- **Multi-Format Floor Plans:** Supports JSON, PDF, PNG, JPG, and JPEG.
- **Vision-Assisted Parsing:** OpenCV preprocessing and optional Gemini Vision for room labels, regions, and candidate openings.
- **Five Specialist Agents:** Circulation, Daylight, Privacy, Clearance, and Adjacency.
- **Geometry Analysis:** Shapely-based spatial checks, overlap detection, and clearance analysis.
- **Conflict Resolution:** Identifies competing design priorities and inter-agent disagreements.
- **Human Approval:** Critical findings remain pending until an architect accepts or rejects them.
- **Persistent Execution:** Stores review runs, findings, approval decisions, ingestion warnings, and agent events.

## Architecture

```mermaid
flowchart TD
    A[Client Brief + Floor Plan] --> B[FastAPI]
    B --> C[LangGraph Planner]
    C --> D[Gemini Brief Extraction]
    C --> E[Plan Parsing + Geometry]
    D --> F[Five Specialist Agents]
    E --> F
    F --> G[Conflict Resolver]
    G --> H[Evidence-Based Synthesis]
    H --> I[Human Approval Queue]
    I --> J[Architect Decision]
    J --> K[(Persistent Database)]
```

## Specialist Agents

| Agent | Responsibility |
|---|---|
| Circulation | Room connectivity, door swings, and circulation constraints |
| Daylight | Orientation, windows, and daylight prerequisites |
| Privacy | Public/private exposure and WFH privacy |
| Clearance | Furniture overlap and clearance checks |
| Adjacency | Spatial relationships and room placement |

Agents execute concurrently with individual failure isolation. Findings include severity, confidence, evidence, recommendations, and approval requirements.

## Evidence Grounding

Every architectural claim is classified using an explicit evidence model:

| Status | Meaning |
|---|---|
| `VERIFIED` | Supported by explicit client input or verified geometry |
| `ASSUMED` | Inferred with an explicit assumption |
| `UNKNOWN` | Missing or unverified information |
| `VISUALLY_INFERRED` | Extracted from an image or unscaled visual representation |

Raster geometry remains pixel-based and unverified. The system does not treat detected scale annotations, north arrows, or visual room connections as confirmed measurements.

## Human-in-the-Loop Workflow

Important findings and escalated design conflicts enter a persistent approval queue.

Architects can accept or reject decisions through the API. Duplicate decisions return `409 Conflict`, preserving approval integrity.

Review state, specialist findings, execution events, and approval decisions remain retrievable through a persistent `run_id`.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| POST | `/v1/reviews` | Create review |
| POST | `/v1/reviews/upload` | Upload brief and floor plan |
| POST | `/v1/reviews/{run_id}/run` | Execute workflow |
| GET | `/v1/reviews/{run_id}` | Retrieve persisted review |
| POST | `/v1/reviews/{run_id}/decisions` | Submit architect decision |

Explore all endpoints at [Swagger UI](https://rkitect-ai-api.onrender.com/docs).

## Tech Stack

**Backend:** Python, FastAPI, Uvicorn

**Agentic AI:** LangGraph, Google Gemini

**Geometry & Vision:** Shapely, OpenCV, PyMuPDF

**Validation:** Pydantic v2

**Database:** SQLAlchemy, SQLite, PostgreSQL

**Deployment:** Docker, Docker Compose, Render

**Testing:** Pytest, HTTPX

## Local Setup

```bash
git clone https://github.com/mrityunjay5004/rkitect-ai.git
cd rkitect-ai

python -m venv .venv
pip install -r requirements.txt
```

Create `.env` using `.env.example`:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
DATABASE_URL=sqlite:///./rkitect_ai.db
```

Start the server:

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## Testing

**56 tests passed · 0 failed · 0 skipped**

Coverage includes brief extraction, grounding validation, geometry processing, multi-format ingestion, specialist failure handling, approval workflows, persistence, and migration safety.

## Limitations

- Raster-derived geometry is pixel-based, not metric-verified.
- Reliable clearance analysis requires confirmed geometry and furniture footprints.
- Verified daylight analysis requires confirmed orientation and environmental inputs.
- Specialist agents use deterministic architectural rules rather than independent LLM reasoning.
- No dedicated frontend; interaction is through the REST API and Swagger UI.

## Project Documentation

- [Architecture](docs/architecture.md)
- [Evaluation](docs/evaluation.md)
- [Demo Script](docs/demo_script.md)
- [API Examples](docs/api_examples.md)
- [Development Log](docs/development_log.md)
- [Postman Collection](docs/postman_collection.json)

---

**Built by Mrityunjay Tiwari**  
[GitHub](https://github.com/mrityunjay5004) · [LinkedIn](https://www.linkedin.com/in/mrityunjay5004)

<p align="center">
  <strong>Evidence before assumptions. Human approval before critical decisions.</strong>
</p>
