"""Unit and integration tests for Milestone 2 Brief Extraction Agent."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.brief_extractor import (
    SYSTEM_PROMPT,
    BriefExtractionError,
    BriefExtractor,
    GeminiBriefClient,
    detect_contradictions,
)
from app.api.reviews import get_brief_extractor
from app.config import Settings
from app.main import create_app
from app.models.db import AgentEvent, get_db
from app.models.enums import EpistemicStatus, QuestionPriority, Severity
from app.models.schemas import ExtractedItem, SourcedAreaMeasurement

CHALLENGE_BRIEF = (
    "Design a compact two-bedroom apartment for a couple who work from home and "
    "occasionally host parents. The living room should feel open, the kitchen should be "
    "visually connected but not fully exposed, and the primary bedroom should feel private. "
    "Maximise storage without making circulation feel narrow."
)

CHALLENGE_CONSTRAINTS = [
    "Apartment area: approximately 92 sq m.",
    "The north direction is not supplied.",
    "The plan labels one room as Bedroom 2 / Study.",
    "The client requests both an eight-seat dining table and an open-feeling living room.",
    "The drawing scale may be missing or unreliable.",
    "No information is supplied about window sill heights or neighbouring buildings.",
]


class _FakeModelsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def generate_content(self, **kwargs: Any) -> Any:
        return self._handler(**kwargs)


class _FakeGenAIClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeModelsAPI(handler)


def _challenge_gemini_json() -> str:
    payload = {
        "project_type": "Compact two-bedroom residential apartment",
        "project_type_source": "Client brief",
        "project_type_status": "VERIFIED",
        "project_type_confidence": 0.96,
        "area_sqm": {
            "value": 92,
            "unit": "sq m",
            "is_approximate": True,
            "status": "VERIFIED",
            "source": "Known constraints",
            "confidence": 0.95,
        },
        "bedrooms": {
            "value": 2,
            "status": "VERIFIED",
            "source": "Client brief",
            "confidence": 0.98,
        },
        "bathrooms": {
            "value": None,
            "status": "UNKNOWN",
            "source": "Not supplied in brief or constraints",
            "confidence": 0.0,
        },
        "spaces": [
            {
                "name": "Living room",
                "intended_uses": ["Relaxation", "Open living"],
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
                "is_ambiguous": False,
            },
            {
                "name": "Kitchen",
                "intended_uses": ["Cooking", "Visually connected prep"],
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
                "is_ambiguous": False,
            },
            {
                "name": "Primary bedroom",
                "intended_uses": ["Sleeping", "Private retreat"],
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
                "is_ambiguous": False,
            },
            {
                "name": "Bedroom 2 / Study",
                "intended_uses": ["Work from home", "Guest bedroom for parents"],
                "status": "VERIFIED",
                "source": "Known constraints",
                "confidence": 0.9,
                "is_ambiguous": True,
                "notes": "Dual-purpose room label without defined primary allocation.",
            },
        ],
        "occupants_and_lifestyle": [
            {
                "text": "Couple who work from home",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.96,
            },
            {
                "text": "Occasionally host parents overnight",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            },
        ],
        "furniture_requirements": [
            {
                "text": "Eight-seat dining table",
                "status": "VERIFIED",
                "source": "Known constraints",
                "confidence": 0.95,
            }
        ],
        "privacy_requirements": [
            {
                "text": "Primary bedroom should feel private",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            }
        ],
        "circulation_requirements": [
            {
                "text": "Circulation must not feel narrow",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            }
        ],
        "daylight_requirements": [
            {
                "text": "Daylight conditions cannot be verified because north direction, window sill heights, and neighbouring buildings are missing",
                "status": "UNKNOWN",
                "source": "Known constraints",
                "confidence": 0.92,
            }
        ],
        "storage_requirements": [
            {
                "text": "Maximise storage",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            }
        ],
        "requirements": [
            {
                "text": "Open-feeling living room",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            },
            {
                "text": "Kitchen visually connected but not fully exposed",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.95,
            },
        ],
        "preferences": [
            {
                "text": "Open spatial feel in living area without narrow hallways",
                "status": "VERIFIED",
                "source": "Client brief",
                "confidence": 0.9,
            }
        ],
        "constraints": [
            {
                "text": "Approximately 92 sq m total floor area",
                "status": "VERIFIED",
                "source": "Known constraints",
                "confidence": 0.95,
            }
        ],
        "missing_information": [],
        "ambiguities": [],
        "contradictions": [],
        "clarification_questions": [],
    }
    return json.dumps(payload)


def _make_extractor_with_handler(handler: Any, max_retries: int = 1) -> BriefExtractor:
    settings = Settings(
        gemini_api_key="test-secret-key-do-not-leak",
        gemini_model="gemini-2.5-flash",
        gemini_max_retries=max_retries,
        _env_file=None,
    )
    fake_client = _FakeGenAIClient(handler)
    gemini_client = GeminiBriefClient(
        settings=settings,
        client=fake_client,
        sleep_fn=lambda _: None,
    )
    return BriefExtractor(gemini_client=gemini_client)


def test_successful_brief_extraction_and_sqlite_persistence(db_session: Session) -> None:
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=_challenge_gemini_json())
    )
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = lambda: extractor

    with TestClient(app) as api_client:
        create_resp = api_client.post(
            "/v1/reviews",
            json={"brief": CHALLENGE_BRIEF, "constraints": CHALLENGE_CONSTRAINTS},
        )
        assert create_resp.status_code == 201
        data = create_resp.json()
        run_id = data["run_id"]

        assert data["status"] == "pending"
        assert data["errors"] == []

        sb = data["structured_brief"]
        assert sb["extraction_mode"] == "gemini"
        assert sb["project_type"] == "Compact two-bedroom residential apartment"
        assert sb["area_sqm"]["value"] == 92
        assert sb["area_sqm"]["is_approximate"] is True
        assert sb["area_sqm"]["status"] == "VERIFIED"
        assert sb["area_sqm"]["source"] == "Known constraints"
        assert sb["bedrooms"]["value"] == 2
        assert sb["bathrooms"]["status"] == "UNKNOWN"
        assert len(sb["spaces"]) == 4
        assert len(sb["occupants_and_lifestyle"]) == 2
        assert len(sb["furniture_requirements"]) == 1
        assert len(sb["privacy_requirements"]) == 1
        assert len(sb["circulation_requirements"]) == 1
        assert len(sb["storage_requirements"]) == 1

        # Verify persisted retrieval across GET endpoint
        get_resp = api_client.get(f"/v1/reviews/{run_id}")
        assert get_resp.status_code == 200
        persisted = get_resp.json()
        assert persisted["structured_brief"]["area_sqm"]["value"] == 92
        assert len(persisted["uncertainties"]) >= 5
        assert len(persisted["contradictions"]) >= 3
        assert len(persisted["clarification_questions"]) >= 4

    events = db_session.scalars(
        select(AgentEvent).where(AgentEvent.run_id == run_id)
    ).all()
    assert len(events) == 1
    assert events[0].agent_name == "brief_extractor"
    assert events[0].event_type == "extraction_completed"
    app.dependency_overrides.clear()


def test_missing_north_direction_detected_as_unknown() -> None:
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=_challenge_gemini_json())
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    north_items = [
        u for u in result.structured_brief.missing_information if "north" in u.topic.lower()
    ]
    assert len(north_items) == 1
    assert north_items[0].status == EpistemicStatus.UNKNOWN
    assert any(
        "north" in q.question.lower() for q in result.structured_brief.clarification_questions
    )


def test_bedroom_2_study_ambiguity_detected() -> None:
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=_challenge_gemini_json())
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    sb = result.structured_brief

    ambiguous_spaces = [s for s in sb.spaces if "bedroom 2" in s.name.lower()]
    assert len(ambiguous_spaces) == 1
    assert ambiguous_spaces[0].is_ambiguous is True
    assert any("bedroom 2 / study" in a.term.lower() for a in sb.ambiguities)
    assert any(
        "bedroom 2" in q.question.lower() and q.priority == QuestionPriority.HIGH
        for q in sb.clarification_questions
    )


def test_eight_seat_dining_vs_open_living_contradiction() -> None:
    contradictions = detect_contradictions(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    dining_conflicts = [
        c for c in contradictions if "eight-seat" in c.title.lower() and "living" in c.title.lower()
    ]
    assert len(dining_conflicts) == 1
    conflict = dining_conflicts[0]
    assert conflict.severity == Severity.HIGH
    assert "footprint" in conflict.why_competing.lower() or "clearance" in conflict.why_competing.lower()
    assert len(conflict.additional_info_needed) >= 2
    assert any("extendable" in info.lower() for info in conflict.additional_info_needed)


def test_missing_drawing_scale_detected() -> None:
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=_challenge_gemini_json())
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    scale_items = [
        u for u in result.structured_brief.missing_information if "scale" in u.topic.lower()
    ]
    assert len(scale_items) == 1
    assert scale_items[0].status == EpistemicStatus.UNKNOWN
    assert any(
        "scale" in q.question.lower() and q.priority == QuestionPriority.HIGH
        for q in result.structured_brief.clarification_questions
    )


@pytest.mark.parametrize(
    "bad_text",
    [
        "This is not valid JSON at all",
        '{"area_sqm": {"value": -50}}',
        "",
    ],
)
def test_malformed_gemini_response_degrades_gracefully(
    bad_text: str, db_session: Session
) -> None:
    extractor = _make_extractor_with_handler(lambda **_: SimpleNamespace(text=bad_text))
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = lambda: extractor

    with TestClient(app) as api_client:
        resp = api_client.post(
            "/v1/reviews",
            json={"brief": CHALLENGE_BRIEF, "constraints": CHALLENGE_CONSTRAINTS},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "pending"
        assert len(body["errors"]) == 1
        assert body["errors"][0]["code"] == "gemini_malformed_response"
        assert body["structured_brief"]["extraction_mode"] == "deterministic_fallback"
        assert body["structured_brief"]["area_sqm"]["value"] == 92
        assert body["structured_brief"]["area_sqm"]["is_approximate"] is True
        assert len(body["contradictions"]) >= 3

    app.dependency_overrides.clear()


def test_gemini_api_failures_and_timeouts_preserve_data_and_hide_secrets(
    db_session: Session,
) -> None:
    call_count = {"n": 0}

    def raise_timeout(**_: Any) -> Any:
        call_count["n"] += 1
        raise TimeoutError("timed out with test-secret-key-do-not-leak")

    timeout_extractor = _make_extractor_with_handler(raise_timeout, max_retries=2)
    with pytest.raises(BriefExtractionError) as exc_info:
        timeout_extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    assert exc_info.value.code == "gemini_timeout"
    assert call_count["n"] == 3
    assert "test-secret-key-do-not-leak" not in exc_info.value.safe_message
    assert SYSTEM_PROMPT not in exc_info.value.safe_message

    def raise_rate_limit(**_: Any) -> Any:
        raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}}, None)

    rate_extractor = _make_extractor_with_handler(raise_rate_limit, max_retries=1)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = lambda: rate_extractor

    with TestClient(app) as api_client:
        resp = api_client.post(
            "/v1/reviews",
            json={"brief": CHALLENGE_BRIEF, "constraints": CHALLENGE_CONSTRAINTS},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["errors"][0]["code"] == "gemini_rate_limited"
        assert "test-secret-key-do-not-leak" not in json.dumps(body)
        assert "Architectural brief analysis specialist" not in json.dumps(body)
        # Existing review record persisted and retrievable
        get_resp = api_client.get(f"/v1/reviews/{body['run_id']}")
        assert get_resp.status_code == 200

    app.dependency_overrides.clear()


def test_unsupported_claims_blocked_or_downgraded() -> None:
    # 1. Schema directly rejects speculative VERIFIED claims
    with pytest.raises(ValidationError, match="speculative"):
        ExtractedItem(
            text="South-facing living room",
            status=EpistemicStatus.VERIFIED,
            source="Assumed from typical layout",
            confidence=0.9,
        )

    with pytest.raises(ValidationError, match="confidence below 0.5"):
        SourcedAreaMeasurement(
            value=95,
            status=EpistemicStatus.VERIFIED,
            source="Client brief",
            confidence=0.3,
        )

    # 2. Grounding validator blocks/downgrades fabricated VERIFIED claims from model output
    fabricated = json.loads(_challenge_gemini_json())
    fabricated["area_sqm"]["value"] = 140
    fabricated["daylight_requirements"] = [
        {
            "text": "Living room is south-facing with 900 mm window sill height",
            "status": "VERIFIED",
            "source": "Client brief",
            "confidence": 0.92,
        }
    ]
    fabricated["circulation_requirements"] = [
        {
            "text": "Main corridor is 1.4 m wide",
            "status": "VERIFIED",
            "source": "Client brief",
            "confidence": 0.9,
        }
    ]

    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=json.dumps(fabricated))
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    sb = result.structured_brief

    # Fabricated 140 sqm area must be blocked
    assert sb.area_sqm is not None
    assert sb.area_sqm.status == EpistemicStatus.UNKNOWN
    assert sb.area_sqm.value is None

    # Fabricated orientation/sill and corridor dimensions must be downgraded from VERIFIED
    assert sb.daylight_requirements[0].status == EpistemicStatus.ASSUMED
    assert sb.daylight_requirements[0].confidence <= 0.35
    assert sb.circulation_requirements[0].status == EpistemicStatus.ASSUMED
    assert sb.circulation_requirements[0].confidence <= 0.35
    assert len(result.warnings) >= 3


def test_challenge_evaluation_scenario_all_conditions_represented() -> None:
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=_challenge_gemini_json())
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    sb = result.structured_brief

    # 92 sq m approximate
    assert sb.area_sqm is not None
    assert sb.area_sqm.value == 92
    assert sb.area_sqm.is_approximate is True
    assert sb.area_sqm.status == EpistemicStatus.VERIFIED

    # All required uncertainties represented as UNKNOWN
    uncertainty_topics = " | ".join(u.topic.lower() for u in sb.missing_information)
    assert "north direction" in uncertainty_topics
    assert "drawing scale" in uncertainty_topics
    assert "bedroom 2 / study" in uncertainty_topics
    assert "window" in uncertainty_topics
    assert "neighbouring-building" in uncertainty_topics
    assert "furniture dimensions" in uncertainty_topics

    # Trade-offs & contradictions represented
    contradiction_titles = " | ".join(c.title.lower() for c in sb.contradictions)
    assert "eight-seat dining" in contradiction_titles
    assert "storage" in contradiction_titles
    assert "kitchen" in contradiction_titles
    assert "bedroom 2" in contradiction_titles

    # High-priority clarification questions generated
    assert len(sb.clarification_questions) >= 5
    assert sb.clarification_questions[0].priority == QuestionPriority.HIGH
