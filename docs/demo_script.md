# RKitect AI — Five-Minute Demonstration Script

## 1. Problem Introduction (0:00 – 0:30)
- Explain why single-prompt chatbots fail at architectural design review: they invent room dimensions, assume north orientation, hide uncertainty, and auto-accept risky layout changes.
- Introduce **RKitect AI**: a FastAPI + LangGraph + Shapely + Gemini system that grounds every finding, surfaces contradictions, and enforces human architect approval.

## 2. Submit the Challenge Brief & Sample Plan (0:30 – 1:15)
- Show `GET /health` returning `{"status": "ok", "database": "connected"}`.
- Submit the ~92 sq m two-bedroom challenge brief alongside `sample_data/compact_two_bed_apartment.json` via `POST /v1/reviews` (or `POST /v1/reviews/upload`).

## 3. Brief Extraction & Uncertainties (1:15 – 2:00)
- Highlight `structured_brief`:
  - `area_sqm`: `92.0` (`is_approximate: true`, sourced from constraints).
  - `missing_information`: missing north direction, unreliable scale, missing window sill heights, missing neighbouring buildings, unspecified furniture dimensions.
  - `ambiguities`: `Bedroom 2 / Study` dual-purpose label.
  - `contradictions` & prioritised `clarification_questions` (eight-seat dining vs. open living, storage vs. circulation).

## 4. Specialist Agents & Grounded Findings (2:00 – 2:50)
- Show `specialist_findings` and `execution_events`:
  - **Circulation & Clearance**: Shapely detects tight clearances around the 8-seat dining table, but caps confidence because `scale.verified=false`.
  - **Daylight**: Refuses to claim verified daylight quality due to missing north/sill/neighbour data; flags windowless rooms (`dining_area`, `corridor`, `bathroom`).
  - **Privacy**: Flags direct door exposure between `living_room` and `primary_bedroom`.
  - **Adjacency**: Flags kitchen visual exposure and primary-bedroom/kitchen shared wall.

## 5. Conflict Resolution (2:50 – 3:25)
- Show `agent_disagreements`: Circulation/Clearance vs. Adjacency on social-zone capacity & kitchen screening; Privacy vs. Adjacency on open living vs. bedroom buffering — escalated without forcing fake consensus.

## 6. Pending Human Approval & Decision Persistence (3:25 – 4:10)
- Show `status: "awaiting_approval"` and `approval_items` all starting in `"pending"`.
- Call `POST /v1/reviews/{run_id}/decisions` to accept or reject a recommendation.
- Call `GET /v1/reviews/{run_id}` to show persisted `accepted`/`rejected` state (and show `409 Conflict` if a duplicate decision is attempted).

## 7. Unreadable Plan Failure Demonstration (4:10 – 4:40)
- Upload a corrupt PNG/PDF to `POST /v1/reviews/upload`.
- Show structured `ErrorDetail` (`unreadable_image`), zero fabricated geometry, and API remaining healthy.

## 8. API Documentation (4:40 – 5:00)
- Open `/docs` (Swagger UI) and point to `docs/api_examples.md` and `docs/postman_collection.json`.
