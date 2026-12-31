# RKitect AI — API Reference & Examples

Interactive Swagger UI is served at `GET /docs` and the OpenAPI JSON schema at `GET /openapi.json`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service and database connectivity status (`200 ok` / `503 degraded`) |
| `POST` | `/v1/reviews` | Create review run from JSON (`brief`, `constraints`, optional `apartment_geometry`, `run_full_review`) |
| `POST` | `/v1/reviews/upload` | Create review run with multipart form (`brief`, `constraints_json`, optional `plan_file`) |
| `POST` | `/v1/reviews/{run_id}/brief` | Run or re-run Gemini brief extraction on an existing review |
| `POST` | `/v1/reviews/{run_id}/run` | Execute the full LangGraph specialist workflow on an existing review |
| `GET` | `/v1/reviews/{run_id}` | Retrieve persisted review status, findings, conflicts, events, and approvals |
| `POST` | `/v1/reviews/{run_id}/decisions` | Accept or reject a pending recommendation (`200` / `404` / `409` / `422`) |

## Processing Statuses (`ReviewStatus`)
- `pending` — Review created / brief extracted; full specialist workflow not yet run.
- `processing` — LangGraph workflow currently executing.
- `awaiting_approval` — Specialist review complete; high-impact recommendations await human sign-off.
- `completed` — Review complete with no pending approval items.
- `failed` — Unrecoverable workflow failure.

## File Upload Requirements (`POST /v1/reviews/upload`)
- Allowed extensions: `.png`, `.jpg`, `.jpeg`, `.pdf`, `.json`
- Maximum file size: **15 MB** (oversized uploads return `413 Request Entity Too Large`)
- Magic-byte / header verification enforced for PNG, JPEG, and PDF.

## Error Responses
- `404 Not Found`: Unknown `run_id` or `finding_id`.
- `409 Conflict`: Duplicate approval decision on a finding already `accepted` or `rejected`.
- `413 Request Entity Too Large`: Uploaded file exceeds 15 MB.
- `422 Unprocessable Entity`: Invalid request schema (e.g., brief < 10 non-whitespace chars, invalid decision value, invalid `constraints_json`).
- `503 Service Unavailable`: Database connectivity check failed on `GET /health`.

## Copy-Paste Examples (curl)

Set base URL (local or deployed HTTPS URL):
```bash
BASE_URL="http://127.0.0.1:8000"
```

### 1. Health Check
```bash
curl -s "$BASE_URL/health"
```

### 2. Create Full Review with Challenge Brief + Sample Geometry
```bash
curl -X POST "$BASE_URL/v1/reviews" \
  -H "Content-Type: application/json" \
  -d '{
    "brief": "Design a compact two-bedroom apartment for a couple who work from home and occasionally host parents. The living room should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should feel private. Maximise storage without making circulation feel narrow.",
    "constraints": [
      "Apartment area: approximately 92 sq m.",
      "The north direction is not supplied.",
      "The plan labels one room as Bedroom 2 / Study.",
      "The client requests both an eight-seat dining table and an open-feeling living room.",
      "The drawing scale may be missing or unreliable.",
      "No information is supplied about window sill heights or neighbouring buildings."
    ],
    "run_full_review": true
  }'
```

### 3. Upload a Plan File (JSON / PDF / PNG / JPG)
```bash
curl -X POST "$BASE_URL/v1/reviews/upload" \
  -F 'brief=Design a compact two-bedroom apartment for a couple who work from home and occasionally host parents.' \
  -F 'constraints_json=["Apartment area: approximately 92 sq m.","The north direction is not supplied."]' \
  -F 'plan_file=@sample_data/compact_two_bed_apartment.json'
```

### 4. Retrieve Review Run & Execution Events
```bash
curl -s "$BASE_URL/v1/reviews/<run_id>"
```

### 5. Submit Human Approval Decision
```bash
curl -X POST "$BASE_URL/v1/reviews/<run_id>/decisions" \
  -H "Content-Type: application/json" \
  -d '{
    "finding_id": "priv_direct_door_primary",
    "decision": "accepted",
    "reviewer_note": "Add privacy vestibule before construction issue."
  }'
```

## Copy-Paste Examples (PowerShell)

```powershell
$BaseUrl = "http://127.0.0.1:8000"

# 1. Health
Invoke-RestMethod -Uri "$BaseUrl/health"

# 2. Submit review with sample geometry fixture
$geo = Get-Content sample_data/compact_two_bed_apartment.json -Raw | ConvertFrom-Json
$payload = @{
    brief = "Design a compact two-bedroom apartment for a couple who work from home and occasionally host parents. The living room should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should feel private. Maximise storage without making circulation feel narrow."
    constraints = @(
        "Apartment area: approximately 92 sq m.",
        "The north direction is not supplied.",
        "The plan labels one room as Bedroom 2 / Study.",
        "The client requests both an eight-seat dining table and an open-feeling living room.",
        "The drawing scale may be missing or unreliable.",
        "No information is supplied about window sill heights or neighbouring buildings."
    )
    apartment_geometry = $geo
    run_full_review = $true
} | ConvertTo-Json -Depth 10

$review = Invoke-RestMethod -Uri "$BaseUrl/v1/reviews" -Method Post -ContentType "application/json" -Body $payload
$review.run_id
$review.approval_items

# 3. Accept first pending approval item
$decisionBody = @{
    finding_id = $review.approval_items[0].finding_id
    decision = "accepted"
    reviewer_note = "Approved by lead architect."
} | ConvertTo-Json
Invoke-RestMethod -Uri "$BaseUrl/v1/reviews/$($review.run_id)/decisions" -Method Post -ContentType "application/json" -Body $decisionBody
```
