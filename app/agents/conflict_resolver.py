"""Conflict resolver identifying specialist disagreements without forcing fake consensus."""

from app.models.enums import Severity
from app.models.schemas import AgentDisagreement, Finding


class ConflictResolver:
    """Compares specialist findings to surface genuine design trade-offs vs. missing data."""

    def resolve(self, findings: list[Finding]) -> tuple[list[AgentDisagreement], list[str]]:
        """Identify inter-agent disagreements and return escalation notes."""
        disagreements: list[AgentDisagreement] = []
        escalations: list[str] = []

        by_cat: dict[str, list[Finding]] = {}
        for f in findings:
            by_cat.setdefault(f.category.value, []).append(f)

        circ = by_cat.get("circulation", [])
        clear = by_cat.get("clearance", [])
        adj = by_cat.get("adjacency", [])
        priv = by_cat.get("privacy", [])

        # 1. Circulation / Clearance vs. Adjacency (social capacity / dining & kitchen screening)
        if (circ or clear) and adj:
            circ_clear_titles = [f.title for f in (circ + clear) if f.severity in (Severity.HIGH, Severity.CRITICAL, Severity.MEDIUM)]
            adj_titles = [f.title for f in adj]
            if circ_clear_titles and adj_titles:
                disagreements.append(
                    AgentDisagreement(
                        topic="Social zone capacity & screening vs. clear circulation",
                        agents_involved=["circulation_agent", "clearance_agent", "adjacency_agent"],
                        positions={
                            "circulation_agent": (
                                circ[0].description if circ else "Prioritises unobstructed >=0.9m pathways."
                            ),
                            "clearance_agent": (
                                clear[0].description if clear else "Flags tight furniture pull-out clearances."
                            ),
                            "adjacency_agent": adj[0].description,
                        },
                        resolution_strategy=(
                            "Escalated for human architect decision: do not auto-accept layout changes. "
                            "Resolve via extendable dining furniture or recessed partial kitchen screening "
                            "once drawing scale is verified."
                        ),
                    )
                )
                escalations.append(
                    "Unresolved spatial trade-off between furniture/screening footprint and clear circulation."
                )

        # 2. Privacy vs. Adjacency (open-feeling living vs. acoustic/visual bedroom separation)
        if priv and adj:
            high_priv = [f for f in priv if f.severity in (Severity.HIGH, Severity.CRITICAL)]
            if high_priv:
                disagreements.append(
                    AgentDisagreement(
                        topic="Open living connectivity vs. private bedroom/study buffering",
                        agents_involved=["privacy_agent", "adjacency_agent"],
                        positions={
                            "privacy_agent": high_priv[0].description,
                            "adjacency_agent": adj[0].description,
                        },
                        resolution_strategy=(
                            "Escalated for human architect review: introduce a privacy vestibule or "
                            "re-orient bedroom entry rather than sacrificing open living sightlines."
                        ),
                    )
                )
                escalations.append(
                    "Bedroom/study privacy exposure conflicts with direct open-plan layout."
                )

        return disagreements, escalations
