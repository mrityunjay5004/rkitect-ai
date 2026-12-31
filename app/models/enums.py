"""Domain enums for severity, processing status, epistemic status, and approval decisions."""

from enum import Enum


class Severity(str, Enum):
    """Risk severity levels for architectural findings."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class ReviewStatus(str, Enum):
    """Lifecycle status of an architectural review run."""

    PENDING = "pending"
    PROCESSING = "processing"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class DecisionStatus(str, Enum):
    """Human architect approval decision states."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class FindingCategory(str, Enum):
    """Specialist domain categories for findings."""

    CIRCULATION = "circulation"
    DAYLIGHT = "daylight"
    PRIVACY = "privacy"
    CLEARANCE = "clearance"
    ADJACENCY = "adjacency"
    BRIEF_AMBIGUITY = "brief_ambiguity"
    CONTRADICTION = "contradiction"
    GENERAL = "general"


class EpistemicStatus(str, Enum):
    """Verification classification for extracted architectural facts."""

    VERIFIED = "VERIFIED"
    ASSUMED = "ASSUMED"
    UNKNOWN = "UNKNOWN"


class QuestionPriority(str, Enum):
    """Priority level for clarification questions."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MeasurementSource(str, Enum):
    """Provenance classification for geometric measurements."""

    USER_PROVIDED = "USER_PROVIDED"
    DERIVED = "DERIVED"
    VISUALLY_INFERRED = "VISUALLY_INFERRED"
    UNKNOWN = "UNKNOWN"
