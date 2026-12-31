# RKitect AI — Challenge Evaluation

## Evaluation Scenario

**Client Brief**:
> Design a compact two-bedroom apartment for a couple who work from home and occasionally host parents. The living room should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should feel private. Maximise storage without making circulation feel narrow.

**Known Constraints**:
- Apartment area: approximately 92 sq m.
- North direction is not supplied.
- One room is labelled `Bedroom 2 / Study`.
- Client requests both an eight-seat dining table and an open-feeling living room.
- Drawing scale may be missing or unreliable.
- No information is supplied about window sill heights or neighbouring buildings.

**Test Fixture**: `sample_data/compact_two_bed_apartment.json` (original synthetic ~92 sq m fixture created for deterministic testing; not extracted from a real architectural drawing).

## Observed Live Run Result (`POST /v1/reviews`)

- **Run ID**: `rev_4a007707091c`
- **Status**: `awaiting_approval`
- **Specialist Findings**: `10` (`circ_narrow_clearance`, `circ_storage_tension`, `daylight_unverifiable`, `daylight_windowless_rooms`, `priv_direct_door_primary`, `priv_direct_door_bed2`, `priv_direct_door_bath`, `priv_wfh_guest_conflict`, `clear_tight_pullout`, `adj_kitchen_exposure`)
- **Inter-Agent Disagreements**: `2`
- **Pending Approval Items**: `7` (verified `circ_narrow_clearance` transitioned from `pending` → `accepted` via `POST /v1/reviews/rev_4a007707091c/decisions`)
- **Execution Events Logged**: `10`
- **Synthesis**: `Completed review with 10 specialist finding(s), 2 inter-agent disagreement(s), and overall risk 'high'.`

## What Runs Safely vs. What Is Downgraded or Blocked

| Analysis / Claim | Status | Behaviour |
|---|---|---|
| Brief structuring & 92 sq m area | **Verified (Approximate)** | Sourced from brief/constraints with `is_approximate=True`. |
| Spatial trade-offs (8-seat dining vs. open living; storage vs. circulation) | **Verified Risk** | Surfaced in `contradictions` and `clarification_questions` without inventing dimensions. |
| `Bedroom 2 / Study` dual-use conflict | **Flagged Ambiguity** | Marked `is_ambiguous=True`; high-priority clarification question generated. |
| Room adjacency & direct door exposure (`living_room` ↔ `primary_bedroom`) | **Verified Topology** | Derived from supplied room polygons and `doors_and_openings`. |
| Metric corridor widths & dining clearances | **Downgraded** | Scale is unverified (`scale.verified=False`); confidence capped (`<= 0.40`) with explicit assumption. |
| Daylight / solar orientation / overshadowing | **Blocked / Unverifiable** | `DaylightAgent` blocks verified daylight claims due to missing north direction, sill heights, and neighbouring-building data. |
| Major layout recommendations | **Held for Approval** | Placed in `approval_items` with `decision_status="pending"` until `POST /v1/reviews/{run_id}/decisions`. |
