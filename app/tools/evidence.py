"""Helpers for building traceable EvidenceItems and enforcing grounding safeguards."""

from app.models.enums import Severity
from app.models.schemas import EvidenceItem, Finding


def make_evidence(source: str, detail: str, verified: bool = False) -> EvidenceItem:
    """Create a normalized EvidenceItem."""
    return EvidenceItem(source=source.strip(), detail=detail.strip(), verified=verified)


def downgrade_unverified_finding(finding: Finding, reason: str) -> Finding:
    """Downgrade confidence and mark a finding as assumption-backed when verification fails."""
    updated_assumptions = list(finding.assumptions)
    note = f"Downgraded unverified claim: {reason}"
    if note not in updated_assumptions:
        updated_assumptions.append(note)

    downgraded_severity = (
        Severity.MEDIUM if finding.severity in (Severity.CRITICAL, Severity.HIGH) else finding.severity
    )
    return finding.model_copy(
        update={
            "confidence": min(finding.confidence, 0.4),
            "severity": downgraded_severity,
            "assumptions": updated_assumptions,
            "evidence": [
                e.model_copy(update={"verified": False}) for e in finding.evidence
            ],
        }
    )
