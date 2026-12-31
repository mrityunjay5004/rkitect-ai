# RKitect AI

**An Agentic AI System for Residential Architectural Design Review**

RKitect AI is a multi-agent architectural review system that analyses residential apartment briefs and floor-plan inputs to identify design risks, evaluate spatial constraints, surface uncertainty, and coordinate specialist findings before human approval.

Built with FastAPI, LangGraph, Gemini, Shapely, and SQLAlchemy, the system combines LLM-powered brief understanding with deterministic geometric analysis and specialist agents.

The core principle is simple: **ground every finding in available evidence, explicitly represent uncertainty, and keep critical design decisions under human control.**

---

## Key Capabilities

- **Intelligent Brief Extraction**: Converts unstructured client requirements into structured architectural briefs using Gemini.
- **Uncertainty & Contradiction Detection**: Identifies missing information, conflicting requirements, and questions requiring clarification.
- **Multi-Agent Design Review**: Coordinates five specialist agents to assess circulation, daylight, privacy, furniture clearance, and room adjacency.
- **Geometry-Based Analysis**: Uses Shapely for deterministic spatial checks when structured geometry is available.
- **Conflict Resolution**: Consolidates specialist findings and identifies disagreements between design considerations.
- **Human-in-the-Loop Approval**: Maintains an approval queue for findings and decisions instead of automatically accepting major design changes.
- **Persistent Execution State**: Stores review runs, agent events, and approval decisions.
- **Failure Handling**: Includes bounded uploads, structured errors, duplicate-decision protection, and graceful handling of unavailable services.

---

## System Architecture

The application follows a layered architecture with a stateful LangGraph workflow.

```mermaid
flowchart TD
    A[Client Brief & Floor Plan] --> B[FastAPI]
    B --> C[Brief Extraction Agent]
    C --> D[Structured Brief & Uncertainty Analysis]
    D --> E[Review Planner]
    E --> F[Plan Ingestion & Geometry Engine]
    F --> G[LangGraph Workflow]
    G --> H1[Circulation Agent]
    G --> H2[Daylight Agent]
    G --> H3[Privacy Agent]
    G --> H4[Clearance Agent]
    G --> H5[Adjacency Agent]
    H1 --> I[Conflict Resolver]
    H2 --> I
    H3 --> I
    H4 --> I
    H5 --> I
    I --> J[Review Synthesis]
    J --> K[Human Approval Queue]
    K --> L[Persisted Decisions & Execution Events]
```

For the detailed architecture, component responsibilities, and workflow design, see [Architecture Documentation](docs/architecture.md).

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **API** | FastAPI, Uvicorn |
| **Agent Orchestration** | LangGraph |
| **LLM Integration** | Google Gemini, `google-genai` |
| **Data Validation** | Pydantic v2 |
| **Geometry Processing** | Shapely |
| **Plan Ingestion** | PyMuPDF, OpenCV, JSON |
| **Database** | SQLAlchemy 2.0, SQLite, PostgreSQL |
| **Testing** | Pytest |
| **Deployment** | Docker, Docker Compose, Render |

---

## Agent Architecture

The review workflow coordinates five specialist agents:

| Specialist | Responsibility |
|---|---|
| **Circulation** | Evaluates movement paths and circulation constraints. |
| **Daylight** | Reviews daylight-related information where supporting evidence is available. |
| **Privacy** | Identifies potential privacy and exposure concerns. |
| **Clearance** | Evaluates furniture and spatial clearances using available geometry. |
| **Adjacency** | Reviews relationships and proximity between spaces. |

Specialists operate on the evidence and constraints supplied to them. Findings include severity, confidence, evidence, and assumptions where applicable.

The `ConflictResolver` consolidates specialist outputs and helps prioritise competing design considerations.

---

## Engineering & Reliability

RKitect AI is designed around controlled, traceable execution:

- **Epistemic classification**: Distinguishes `VERIFIED`, `ASSUMED`, and `UNKNOWN` information.
- **Evidence grounding**: Prevents unsupported assumptions from being presented as verified facts.
- **Conditional planning**: Skips specialist analysis when required inputs are unavailable and records the reason.
- **Execution observability**: Persists agent events and workflow transitions for review.
- **Human approval**: Keeps design decisions `pending` until an explicit decision is submitted.
- **Duplicate protection**: Returns `409 Conflict` for duplicate approval decisions.
- **Upload protection**: Enforces a 15 MB file-upload limit (`413 Content Too Large`).
- **Database reliability**: Supports SQLite and PostgreSQL, with production-oriented connection handling.
- **Graceful failure handling**: Handles invalid inputs, unreadable plans, and external-service failures.

---

## Implementation Milestones

### Milestone 1 — Foundation
- Layered FastAPI application architecture.
- SQLAlchemy persistence for `review_runs`, `agent_events`, and `approval_decisions`.
- Strict Pydantic v2 request and response schemas.
- Health endpoint and foundational review APIs.
- Automated test foundation.

### Milestone 2 — Brief Extraction Agent
- Gemini-powered structured brief extraction using the official `google-genai` SDK.
- Structured JSON output and epistemic classification.
- Uncertainty and contradiction detection.
- Prioritised clarification questions.
- Unsupported-claim blocking or confidence downgrading.
- Graceful fallback handling.

### Milestone 3 — Plan Ingestion & Multi-Agent Review
- PDF, image, and JSON plan ingestion.
- OpenCV and PyMuPDF preprocessing.
- Shapely-based deterministic geometry engine.
- Five specialist review agents.
- Conflict resolution and synthesis.
- Stateful LangGraph workflow with concurrent specialist execution.
- Human approval queue.

### Milestone 4 — Production & Submission Readiness
- SQLite WAL and foreign-key support.
- PostgreSQL compatibility and connection handling.
- Structured JSON logging and execution-event persistence.
- Bounded file uploads and duplicate-decision protection.
- Dockerfile, Docker Compose, and Render configuration.
- API examples, Postman collection, and demo documentation.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Application and database health check |
| `POST` | `/v1/reviews` | Create an architectural review |
| `POST` | `/v1/reviews/upload` | Create a review with an uploaded plan file |
| `POST` | `/v1/reviews/{run_id}/brief` | Run or re-run brief extraction |
| `POST` | `/v1/reviews/{run_id}/run` | Execute the full LangGraph workflow |
| `GET` | `/v1/reviews/{run_id}` | Retrieve review state, findings, and events |
| `POST` | `/v1/reviews/{run_id}/decisions` | Submit a human approval decision |

- Interactive API documentation: `/docs`
- OpenAPI specification: `/openapi.json`
- See [API Examples](docs/api_examples.md) for copy-paste cURL and PowerShell requests.

---

## Local Setup

### Prerequisites
- Python 3.11 or newer
- `pip`
- Google Gemini API key

### 1. Clone the repository
```bash
git clone https://github.com/mrityunjay5004/rkitect-ai.git
cd rkitect-ai
```

### 2. Create a virtual environment

Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Windows PowerShell:
```powershell
Copy-Item .env.example .env
```

Linux/macOS:
```bash
cp .env.example .env
```

Configure your Gemini API key inside `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
Keep `.env` private. Never commit API keys or other secrets.

### 5. Run the test suite
```bash
pytest -v
```

### 6. Start the API server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Access the application:
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI: `http://127.0.0.1:8000/openapi.json`

---

## Docker Deployment

Build and start the application:
```bash
docker compose up --build
```
The Docker Compose configuration uses a persistent data volume (`./data:/data`) for SQLite storage.

---

## Render Deployment

The repository includes a `render.yaml` blueprint configuration for:
- A Docker-based web service named `rkitect-ai-api`.
- A managed PostgreSQL database named `rkitect-db`.
- Database connection configuration through `DATABASE_URL`.
- A health check using `/health`.
- Secure Gemini API key configuration through the Render dashboard.

Set `GEMINI_API_KEY` as a secret environment variable in Render before using Gemini-powered functionality.

> **Availability note**: Render free web services may spin down after inactivity. Use an always-on service configuration when uninterrupted availability is required for a live evaluation.

---

## Testing & Evaluation

The local verification suite reported:
- **36 automated tests passed** (0 failed, 0 skipped).
- Live Gemini brief extraction successfully exercised (`gemini-3.5-flash-lite`).
- API lifecycle, persistence across server restarts, approval decisions, and failure handling tested.
- Duplicate approval requests correctly return `409 Conflict`.
- Unreadable image input handled without treating it as valid geometry.

See [Evaluation Results](docs/evaluation.md) for the documented scenarios and outcomes.

---

## Known Limitations

Transparency is important when reviewing architectural systems:
- Raster image and PDF ingestion currently performs preprocessing and text/contour extraction. It does not claim to generate verified room polygons or metric scale from arbitrary floor plans.
- Reliable Shapely clearance and overlap checks require structured `ApartmentGeometry` or JSON geometry input.
- Specialist agents currently use deterministic rule-based analysis rather than independent LLM reasoning.
- Docker image building was not executed in the local environment because Docker CLI was unavailable.
- Live PostgreSQL and public HTTPS deployment require deployment-environment verification.

These limitations are intentionally surfaced rather than hidden behind unsupported architectural claims.

---

## Documentation

- [Architecture & Workflow](docs/architecture.md)
- [API Examples](docs/api_examples.md)
- [Postman Collection](docs/postman_collection.json)
- [Five-Minute Demo Script](docs/demo_script.md)
- [Challenge Evaluation](docs/evaluation.md)

---

## Project Structure

```text
rkitect-ai/
├── app/
│   ├── agents/
│   ├── graph/
│   ├── tools/
│   ├── api/
│   ├── models/
│   ├── services/
│   └── main.py
├── docs/
│   ├── architecture.md
│   ├── api_examples.md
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

## Development Approach

This project was developed using an AI-assisted engineering workflow with explicit human oversight.

The development process includes:
- Documented implementation milestones and engineering decisions.
- Coding-agent prompts, corrections, and rejected suggestions.
- Human review of generated code and architectural decisions.
- Automated tests for core functionality and failure scenarios.

See [AGENTS.md](AGENTS.md) and [Development Log](docs/development_log.md) for development practices and implementation history.

---

Built by **Mrityunjay Tiwari**  
[GitHub](https://github.com/mrityunjay5004) · [GitHub Repository](https://github.com/mrityunjay5004/rkitect-ai) · [LinkedIn](https://www.linkedin.com/in/mrityunjaytiwari5004/)
