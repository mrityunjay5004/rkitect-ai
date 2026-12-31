"""Tests for Pydantic schema safeguards and API input validation."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.models.enums import FindingCategory, Severity
from app.models.schemas import EvidenceItem, Finding


def test_reject_blank_or_too_short_brief(client: TestClient) -> None:
    response = client.post(
        "/v1/reviews",
        json={"brief": "   short   ", "constraints": []},
    )
    assert response.status_code == 422


def test_reject_missing_brief_field(client: TestClient) -> None:
    response = client.post("/v1/reviews", json={"constraints": ["92 sq m"]})
    assert response.status_code == 422


def test_get_unknown_review_returns_404(client: TestClient) -> None:
    response = client.get("/v1/reviews/rev_does_not_exist")
    assert response.status_code == 404


def test_finding_requires_evidence_or_assumption() -> None:
    with pytest.raises(ValidationError, match="evidence item or named assumption"):
        Finding(
            finding_id="f_001",
            category=FindingCategory.DAYLIGHT,
            title="Unverified daylight claim",
            description="Living room daylight cannot be verified.",
            severity=Severity.MEDIUM,
            confidence=0.3,
            evidence=[],
            assumptions=[],
            recommendation="Request north direction and window schedule.",
        )


def test_finding_accepts_explicit_assumption() -> None:
    finding = Finding(
        finding_id="f_002",
        category=FindingCategory.DAYLIGHT,
        title="Orientation missing",
        description="North direction was not supplied.",
        severity=Severity.MEDIUM,
        confidence=0.4,
        evidence=[EvidenceItem(source="constraints", detail="North direction not supplied", verified=True)],
        assumptions=["No solar orientation assumed."],
        recommendation="Confirm true north before finalizing glazing.",
    )
    assert finding.finding_id == "f_002"
