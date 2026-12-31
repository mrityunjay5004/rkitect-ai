"""Gemini-powered Brief Extraction Agent with grounding, uncertainty, and contradiction detection."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.models.enums import EpistemicStatus, QuestionPriority, Severity
from app.models.schemas import (
    AmbiguityItem,
    BriefContradiction,
    ClarificationQuestion,
    ExtractedItem,
    ExtractedSpace,
    SourcedAreaMeasurement,
    SourcedCount,
    StructuredBrief,
    StructuredPlanData,
    UncertaintyItem,
)

SYSTEM_PROMPT = """You are an architectural brief analysis specialist for RKitect AI.
Extract structured requirements from a residential apartment client brief and constraints.

Strict grounding rules:
1. Never invent room dimensions, north direction, window sill heights, neighbouring buildings, or room labels not present in the input.
2. Classify every extracted field as VERIFIED (explicitly stated in the input), ASSUMED (inferred, never mark as VERIFIED), or UNKNOWN (missing or unverified).
3. If apartment area is stated as approximate (e.g. "approximately 92 sq m"), set is_approximate=true.
4. Preserve the exact source ("Client brief", "Known constraints", or "Structured plan data") and a confidence score between 0.0 and 1.0.
5. Identify missing information, ambiguous room labels (e.g. "Bedroom 2 / Study"), spatial trade-offs/contradictions without inventing dimensions, and prioritised clarification questions.
"""


class BriefExtractionError(Exception):
    """Domain error raised when Gemini brief extraction fails safely."""

    def __init__(self, code: str, safe_message: str) -> None:
        super().__init__(safe_message)
        self.code = code
        self.safe_message = safe_message


class _GeminiWireAreaPayload(BaseModel):
    value: float | None = None
    unit: str = "sq m"
    is_approximate: bool = False
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = "Client brief"
    confidence: float = 0.0


class _GeminiWireCountPayload(BaseModel):
    value: int | None = None
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = "Client brief"
    confidence: float = 0.0


class _GeminiWireItemPayload(BaseModel):
    text: str
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = "Client brief"
    confidence: float = 0.8


class _GeminiWireSpacePayload(BaseModel):
    name: str
    intended_uses: list[str] = Field(default_factory=list)
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = "Client brief"
    confidence: float = 0.8
    is_ambiguous: bool = False
    notes: str | None = None


class _GeminiWireOutput(BaseModel):
    """Gemini-compatible response_schema (avoids exclusiveMinimum/minLength schema extras)."""

    project_type: str = "Unspecified residential project"
    project_type_source: str = "Client brief"
    project_type_status: EpistemicStatus = EpistemicStatus.UNKNOWN
    project_type_confidence: float = 0.5
    area_sqm: _GeminiWireAreaPayload | None = None
    bedrooms: _GeminiWireCountPayload | None = None
    bathrooms: _GeminiWireCountPayload | None = None
    spaces: list[_GeminiWireSpacePayload] = Field(default_factory=list)
    occupants_and_lifestyle: list[_GeminiWireItemPayload] = Field(default_factory=list)
    furniture_requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    privacy_requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    circulation_requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    daylight_requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    storage_requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    requirements: list[_GeminiWireItemPayload] = Field(default_factory=list)
    preferences: list[_GeminiWireItemPayload] = Field(default_factory=list)
    constraints: list[_GeminiWireItemPayload] = Field(default_factory=list)
    missing_information: list["_GeminiUncertaintyPayload"] = Field(default_factory=list)
    ambiguities: list["_GeminiAmbiguityPayload"] = Field(default_factory=list)
    contradictions: list["_GeminiContradictionPayload"] = Field(default_factory=list)
    clarification_questions: list["_GeminiQuestionPayload"] = Field(default_factory=list)


class _GeminiAreaPayload(BaseModel):
    value: float | None = Field(default=None, gt=0)
    unit: str = "sq m"
    is_approximate: bool = False
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = Field(default="Client brief", min_length=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class _GeminiCountPayload(BaseModel):
    value: int | None = Field(default=None, ge=0)
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = Field(default="Client brief", min_length=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class _GeminiItemPayload(BaseModel):
    text: str = Field(..., min_length=1)
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = Field(default="Client brief", min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class _GeminiSpacePayload(BaseModel):
    name: str = Field(..., min_length=1)
    intended_uses: list[str] = Field(default_factory=list)
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = Field(default="Client brief", min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    is_ambiguous: bool = False
    notes: str | None = None


class _GeminiUncertaintyPayload(BaseModel):
    topic: str
    category: str
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    description: str
    impact: str
    source: str = "Missing from input"
    confidence: float = 0.9


class _GeminiAmbiguityPayload(BaseModel):
    term: str
    description: str
    source: str = "Client brief"
    confidence: float = 0.85


class _GeminiContradictionPayload(BaseModel):
    title: str
    description: str
    conflicting_requirements: list[str] = Field(default_factory=list)
    why_competing: str
    additional_info_needed: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    severity: Severity = Severity.MEDIUM
    confidence: float = 0.8


class _GeminiQuestionPayload(BaseModel):
    priority: QuestionPriority = QuestionPriority.HIGH
    question: str
    rationale: str
    related_to: str
    blocks_high_confidence_analysis: bool = True


class _GeminiExtractionOutput(BaseModel):
    """Structured JSON schema requested from Gemini."""

    project_type: str = "Unspecified residential project"
    project_type_source: str = "Client brief"
    project_type_status: EpistemicStatus = EpistemicStatus.UNKNOWN
    project_type_confidence: float = 0.5
    area_sqm: _GeminiAreaPayload | None = None
    bedrooms: _GeminiCountPayload | None = None
    bathrooms: _GeminiCountPayload | None = None
    spaces: list[_GeminiSpacePayload] = Field(default_factory=list)
    occupants_and_lifestyle: list[_GeminiItemPayload] = Field(default_factory=list)
    furniture_requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    privacy_requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    circulation_requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    daylight_requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    storage_requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    requirements: list[_GeminiItemPayload] = Field(default_factory=list)
    preferences: list[_GeminiItemPayload] = Field(default_factory=list)
    constraints: list[_GeminiItemPayload] = Field(default_factory=list)
    missing_information: list[_GeminiUncertaintyPayload] = Field(default_factory=list)
    ambiguities: list[_GeminiAmbiguityPayload] = Field(default_factory=list)
    contradictions: list[_GeminiContradictionPayload] = Field(default_factory=list)
    clarification_questions: list[_GeminiQuestionPayload] = Field(default_factory=list)


@dataclass
class BriefExtractionResult:
    """Result returned by BriefExtractor including telemetry and grounding warnings."""

    structured_brief: StructuredBrief
    latency_ms: int
    used_gemini: bool
    warnings: list[str] = field(default_factory=list)


class GeminiBriefClient:
    """Thin, testable wrapper around the official Google Gen AI Python SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client
        self._sleep = sleep_fn

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = (self._settings.gemini_api_key or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise BriefExtractionError(
                code="gemini_unconfigured",
                safe_message="Gemini API key is not configured in environment settings.",
            )

        timeout_ms = self._settings.gemini_timeout_seconds * 1000
        return genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=timeout_ms),
        )

    def extract_raw(
        self,
        brief: str,
        constraints: list[str],
        structured_plan_data: StructuredPlanData | None = None,
    ) -> _GeminiExtractionOutput:
        """Call Gemini structured output API with retries and safe error mapping."""
        client = self._get_client()
        user_prompt = _build_user_prompt(brief, constraints, structured_plan_data)
        config = genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=_GeminiWireOutput,
        )

        attempts = self._settings.gemini_max_retries + 1
        last_error: BriefExtractionError | None = None

        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=self._settings.gemini_model,
                    contents=user_prompt,
                    config=config,
                )
                return _parse_gemini_response(response)
            except BriefExtractionError as exc:
                # Malformed responses are not retried unless transient
                raise exc
            except (TimeoutError, httpx.TimeoutException):
                last_error = BriefExtractionError(
                    code="gemini_timeout",
                    safe_message="Brief extraction model request timed out.",
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code == 429:
                    last_error = BriefExtractionError(
                        code="gemini_rate_limited",
                        safe_message="Brief extraction model rate limit exceeded.",
                    )
                elif isinstance(code, int) and code >= 500:
                    last_error = BriefExtractionError(
                        code="gemini_api_error",
                        safe_message=f"Brief extraction model service error (HTTP {code}).",
                    )
                else:
                    raise BriefExtractionError(
                        code="gemini_api_error",
                        safe_message="Brief extraction model rejected the request.",
                    ) from exc
            except Exception as exc:
                raise BriefExtractionError(
                    code="gemini_api_error",
                    safe_message="Unexpected error communicating with brief extraction model.",
                ) from exc

            if attempt < attempts - 1:
                self._sleep(min(0.5 * (attempt + 1), 2.0))

        assert last_error is not None
        raise last_error


def _parse_gemini_response(response: Any) -> _GeminiExtractionOutput:
    """Parse and strictly validate Gemini's JSON response payload."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, _GeminiExtractionOutput):
        return parsed

    raw_text = getattr(response, "text", None)
    if not raw_text or not isinstance(raw_text, str):
        raise BriefExtractionError(
            code="gemini_malformed_response",
            safe_message="Model returned an empty or unreadable response.",
        )

    cleaned_text = _strip_markdown_fences(raw_text)
    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise BriefExtractionError(
            code="gemini_malformed_response",
            safe_message="Model returned invalid JSON during brief extraction.",
        ) from exc

    try:
        return _GeminiExtractionOutput.model_validate(data)
    except ValidationError as exc:
        raise BriefExtractionError(
            code="gemini_malformed_response",
            safe_message="Model response failed structured brief schema validation.",
        ) from exc


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _build_user_prompt(
    brief: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
) -> str:
    constraints_block = "\n".join(f"- {c}" for c in constraints) if constraints else "- None supplied"
    plan_block = (
        structured_plan_data.model_dump_json(indent=2)
        if structured_plan_data is not None
        else "None supplied"
    )
    return (
        "Extract the structured architectural brief from the inputs below.\n\n"
        f"CLIENT BRIEF:\n{brief}\n\n"
        f"KNOWN CONSTRAINTS:\n{constraints_block}\n\n"
        f"STRUCTURED PLAN DATA:\n{plan_block}\n"
    )


def _combined_input_text(
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
) -> str:
    parts = [brief_text, *constraints]
    if structured_plan_data is not None:
        parts.extend(structured_plan_data.notes)
        for room in structured_plan_data.rooms:
            if room.label:
                parts.append(room.label)
        if structured_plan_data.north_direction:
            parts.append(structured_plan_data.north_direction)
    return "\n".join(parts)


def _coerce_to_extracted_item(payload: _GeminiItemPayload) -> ExtractedItem:
    """Convert raw LLM item safely, downgrading speculative VERIFIED items."""
    status = payload.status
    confidence = max(0.0, min(1.0, payload.confidence))
    source = payload.source.strip() or "Client brief"

    if status == EpistemicStatus.VERIFIED:
        lowered = source.lower()
        if any(
            kw in lowered
            for kw in ("assumed", "assumption", "inferred", "guess", "speculated", "not provided")
        ) or confidence < 0.5:
            status = EpistemicStatus.ASSUMED
            confidence = min(confidence, 0.45)

    return ExtractedItem(
        text=payload.text.strip(),
        status=status,
        source=source,
        confidence=confidence,
    )


def _coerce_to_extracted_space(payload: _GeminiSpacePayload) -> ExtractedSpace:
    status = payload.status
    confidence = max(0.0, min(1.0, payload.confidence))
    source = payload.source.strip() or "Client brief"
    if status == EpistemicStatus.VERIFIED and confidence < 0.5:
        status = EpistemicStatus.ASSUMED

    is_ambiguous = payload.is_ambiguous or ("/" in payload.name)
    return ExtractedSpace(
        name=payload.name.strip(),
        intended_uses=[u.strip() for u in payload.intended_uses if u.strip()],
        status=status,
        source=source,
        confidence=confidence,
        is_ambiguous=is_ambiguous,
        notes=payload.notes,
    )


def validate_and_ground_brief(
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
    structured_brief: StructuredBrief,
) -> tuple[StructuredBrief, list[str]]:
    """Enforce architectural grounding safeguards and downgrade unsupported claims."""
    warnings: list[str] = []
    combined_lower = _combined_input_text(brief_text, constraints, structured_plan_data).lower()

    # 1. Validate area_sqm against supplied input
    if structured_brief.area_sqm is not None:
        area = structured_brief.area_sqm
        if area.value is not None:
            int_val = int(area.value) if area.value.is_integer() else area.value
            value_str = str(int_val)
            plan_matches = (
                structured_plan_data is not None
                and structured_plan_data.total_area_sqm == area.value
            )
            if value_str not in combined_lower and not plan_matches:
                warnings.append(
                    f"Blocked unsupported area claim ({area.value} {area.unit}): not present in input."
                )
                structured_brief.area_sqm = SourcedAreaMeasurement(
                    value=None,
                    unit=area.unit,
                    is_approximate=False,
                    status=EpistemicStatus.UNKNOWN,
                    source="Unsupported claim blocked (not supplied in input)",
                    confidence=0.0,
                )
            else:
                has_approx_cue = any(
                    cue in combined_lower
                    for cue in ("approximately", "approx", "~", "around", "about ")
                )
                if has_approx_cue:
                    area.is_approximate = True
                if area.status == EpistemicStatus.ASSUMED and (
                    value_str in combined_lower
                    or (structured_plan_data is not None and structured_plan_data.scale_verified)
                ):
                    area.status = EpistemicStatus.VERIFIED
                    area.confidence = max(area.confidence, 0.9)

    # 2. Validate bedroom / bathroom counts against input
    if structured_brief.bedrooms is not None and structured_brief.bedrooms.value is not None:
        val = structured_brief.bedrooms.value
        word_map = {1: "one-bedroom", 2: "two-bedroom", 3: "three-bedroom", 4: "four-bedroom"}
        has_support = (
            f"{val} bedroom" in combined_lower
            or f"{val}-bedroom" in combined_lower
            or word_map.get(val, "") in combined_lower
            or "bedroom" in combined_lower
        )
        if not has_support and structured_brief.bedrooms.status == EpistemicStatus.VERIFIED:
            warnings.append("Downgraded unsupported bedroom count claim from VERIFIED to UNKNOWN.")
            structured_brief.bedrooms = SourcedCount(
                value=None,
                status=EpistemicStatus.UNKNOWN,
                source="Unsupported claim blocked (not supplied in input)",
                confidence=0.0,
            )

    if structured_brief.bathrooms is not None and structured_brief.bathrooms.value is not None:
        has_bath = "bathroom" in combined_lower or "bath" in combined_lower or "wc" in combined_lower
        if not has_bath and structured_brief.bathrooms.status == EpistemicStatus.VERIFIED:
            warnings.append(
                "Downgraded unsupported bathroom count claim from VERIFIED to UNKNOWN."
            )
            structured_brief.bathrooms = SourcedCount(
                value=None,
                status=EpistemicStatus.UNKNOWN,
                source="Unsupported claim blocked (not supplied in input)",
                confidence=0.0,
            )

    # 3. Block/downgrade unsupported spatial, orientation, sill, neighbour, or dimension claims
    north_missing = _is_north_missing(combined_lower, structured_plan_data)
    scale_missing = _is_scale_missing(combined_lower, structured_plan_data)
    window_sill_missing = _is_window_info_missing(combined_lower)
    neighbour_missing = _is_neighbour_info_missing(combined_lower)

    item_lists: list[list[ExtractedItem]] = [
        structured_brief.occupants_and_lifestyle,
        structured_brief.furniture_requirements,
        structured_brief.privacy_requirements,
        structured_brief.circulation_requirements,
        structured_brief.daylight_requirements,
        structured_brief.storage_requirements,
        structured_brief.requirements,
        structured_brief.preferences,
        structured_brief.constraints,
    ]

    for items in item_lists:
        for idx, item in enumerate(items):
            if item.status != EpistemicStatus.VERIFIED:
                continue
            text_lower = item.text.lower()
            unsupported_reason: str | None = None

            if north_missing and _claims_positive_orientation(text_lower):
                unsupported_reason = "north direction is not supplied"
            elif scale_missing and _claims_verified_scale(text_lower):
                unsupported_reason = "drawing scale is missing or unreliable"
            elif window_sill_missing and _claims_window_sill_data(text_lower):
                unsupported_reason = "window sill heights or window dimensions are not supplied"
            elif neighbour_missing and _claims_neighbour_data(text_lower):
                unsupported_reason = "neighbouring-building data is not supplied"
            elif _has_ungrounded_dimension(text_lower, combined_lower):
                unsupported_reason = "exact dimension does not appear in supplied inputs"

            if unsupported_reason is not None:
                warnings.append(
                    f"Downgraded unsupported VERIFIED claim '{item.text}': {unsupported_reason}."
                )
                items[idx] = ExtractedItem(
                    text=item.text,
                    status=EpistemicStatus.ASSUMED,
                    source=f"Downgraded unverified model claim ({unsupported_reason})",
                    confidence=min(item.confidence, 0.35),
                )

    return structured_brief, warnings


def _claims_positive_orientation(text_lower: str) -> bool:
    if any(neg in text_lower for neg in ("not supplied", "missing", "unknown", "no north")):
        return False
    return bool(
        re.search(
            r"\b(north[- ]facing|south[- ]facing|east[- ]facing|west[- ]facing|faces north|faces south|solar orientation confirmed)\b",
            text_lower,
        )
    )


def _claims_verified_scale(text_lower: str) -> bool:
    if any(neg in text_lower for neg in ("missing", "unreliable", "unknown", "unverified")):
        return False
    return bool(re.search(r"\b(scale\s*(is|=|:)?\s*1:\d+|verified scale|true to scale)\b", text_lower))


def _claims_window_sill_data(text_lower: str) -> bool:
    if any(neg in text_lower for neg in ("no information", "unknown", "missing", "not supplied")):
        return False
    return bool(re.search(r"\bsill\s*height\b.*\d|\bwindow\s*(area|width|height)\b.*\d", text_lower))


def _claims_neighbour_data(text_lower: str) -> bool:
    if any(neg in text_lower for neg in ("no information", "unknown", "missing", "not supplied")):
        return False
    return bool(re.search(r"\bneighbour(ing)?\s+building\b.*\d|\bovershadowing\s+(none|verified)\b", text_lower))


def _has_ungrounded_dimension(text_lower: str, combined_input_lower: str) -> bool:
    matches = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:m|mm|cm|ft|sq\s*m|sqm)\b", text_lower)
    for num in matches:
        if num not in combined_input_lower:
            return True
    return False


def _is_north_missing(
    combined_lower: str, structured_plan_data: StructuredPlanData | None
) -> bool:
    if "north direction is not supplied" in combined_lower or "north direction not supplied" in combined_lower:
        return True
    if structured_plan_data is not None and structured_plan_data.north_direction:
        return False
    return not bool(re.search(r"\bnorth\s*(arrow|direction|is|:)\s*(up|top|left|right|down|\d+)", combined_lower))


def _is_scale_missing(
    combined_lower: str, structured_plan_data: StructuredPlanData | None
) -> bool:
    if any(
        phrase in combined_lower
        for phrase in ("scale may be missing", "scale is missing", "unreliable scale", "missing or unreliable")
    ):
        return True
    if structured_plan_data is not None and structured_plan_data.scale_verified:
        return False
    return not bool(re.search(r"\bscale\s*1:\d+\b", combined_lower))


def _is_window_info_missing(combined_lower: str) -> bool:
    if "window sill" in combined_lower and any(
        neg in combined_lower for neg in ("no information", "unknown", "missing", "not supplied")
    ):
        return True
    return not bool(re.search(r"\bsill\s*height\s*(is|=|:)?\s*\d", combined_lower))


def _is_neighbour_info_missing(combined_lower: str) -> bool:
    if any(term in combined_lower for term in ("neighbouring building", "neighboring building")) and any(
        neg in combined_lower for neg in ("no information", "unknown", "missing", "not supplied")
    ):
        return True
    return not bool(re.search(r"\bneighbou?ring\s+building\s*(height|setback|distance)\s*\d", combined_lower))


def detect_uncertainties(
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None = None,
    structured_brief: StructuredBrief | None = None,
) -> tuple[list[UncertaintyItem], list[AmbiguityItem]]:
    """Detect missing, assumed, and ambiguous architectural inputs explicitly."""
    combined_lower = _combined_input_text(brief_text, constraints, structured_plan_data).lower()
    uncertainties: list[UncertaintyItem] = []
    ambiguities: list[AmbiguityItem] = []
    seen_topics: set[str] = set()
    seen_terms: set[str] = set()

    def add_uncertainty(
        topic: str,
        category: str,
        status: EpistemicStatus,
        description: str,
        impact: str,
        source: str,
    ) -> None:
        key = topic.lower()
        if key in seen_topics:
            return
        seen_topics.add(key)
        lowered_desc = f"{topic} {description} {source}".lower()
        is_missing_cue = any(
            cue in lowered_desc
            for cue in ("missing", "not supplied", "unknown", "unspecified", "unavailable")
        )
        safe_status = (
            EpistemicStatus.ASSUMED
            if (status == EpistemicStatus.ASSUMED and not is_missing_cue)
            else EpistemicStatus.UNKNOWN
        )
        uncertainties.append(
            UncertaintyItem(
                uncertainty_id=f"unc_{len(uncertainties) + 1:03d}",
                topic=topic,
                category=category,
                status=safe_status,
                description=description,
                impact=impact,
                source=source,
                confidence=0.95,
            )
        )

    def add_ambiguity(term: str, description: str, source: str) -> None:
        key = term.lower()
        if key in seen_terms:
            return
        seen_terms.add(key)
        ambiguities.append(
            AmbiguityItem(
                ambiguity_id=f"amb_{len(ambiguities) + 1:03d}",
                term=term,
                description=description,
                status=EpistemicStatus.UNKNOWN,
                source=source,
                confidence=0.9,
            )
        )

    # 1. Missing north direction
    if _is_north_missing(combined_lower, structured_plan_data):
        add_uncertainty(
            topic="Missing north direction",
            category="daylight_orientation",
            status=EpistemicStatus.UNKNOWN,
            description="True north / solar orientation is not supplied in the brief, constraints, or plan data.",
            impact="Daylight quality, solar heat gain, and glare conditions cannot be verified.",
            source="Known constraints / Plan metadata",
        )

    # 2. Missing or unreliable drawing scale
    if _is_scale_missing(combined_lower, structured_plan_data):
        add_uncertainty(
            topic="Missing or unreliable drawing scale",
            category="geometry_scale",
            status=EpistemicStatus.UNKNOWN,
            description="Drawing scale is missing, unverified, or flagged as potentially unreliable.",
            impact="Clearances, corridor widths, and furniture fit cannot be verified deterministically.",
            source="Known constraints / Plan metadata",
        )

    # 3. Ambiguous room labels
    slash_label_matches = re.findall(
        r"\b([A-Za-z][A-Za-z0-9 ]{1,24}\s*/\s*[A-Za-z][A-Za-z0-9 ]{1,24})\b",
        _combined_input_text(brief_text, constraints, structured_plan_data),
    )
    for label in slash_label_matches:
        cleaned = re.sub(r"\s*/\s*", " / ", label.strip())
        add_ambiguity(
            term=cleaned,
            description=f"Room label '{cleaned}' combines two functions without defining primary use, acoustic separation, or occupancy schedule.",
            source="Known constraints / Plan label",
        )
        add_uncertainty(
            topic=f"Ambiguous room label: {cleaned}",
            category="program_ambiguity",
            status=EpistemicStatus.UNKNOWN,
            description=f"'{cleaned}' leaves primary spatial allocation (daily workspace vs. guest sleeping) unresolved.",
            impact="Affects furniture layout, acoustic privacy, and circulation requirements.",
            source="Known constraints / Plan label",
        )

    if structured_brief is not None:
        for space in structured_brief.spaces:
            if space.is_ambiguous or "/" in space.name:
                space.is_ambiguous = True
                add_ambiguity(
                    term=space.name,
                    description=f"Space '{space.name}' has a dual or ambiguous functional label.",
                    source=space.source,
                )

    # 4. Missing window information
    if _is_window_info_missing(combined_lower):
        add_uncertainty(
            topic="Missing window information",
            category="daylight_ventilation",
            status=EpistemicStatus.UNKNOWN,
            description="Window locations, sizes, operability, and sill heights are not supplied.",
            impact="Natural daylight penetration, cross-ventilation, and furniture placement beneath sills cannot be verified.",
            source="Known constraints",
        )

    # 5. Missing neighbouring-building information
    if _is_neighbour_info_missing(combined_lower):
        add_uncertainty(
            topic="Missing neighbouring-building information",
            category="site_context",
            status=EpistemicStatus.UNKNOWN,
            description="Heights, setbacks, and proximity of neighbouring buildings are not supplied.",
            impact="Overshadowing, daylight obstruction, and overlooking privacy risks cannot be verified.",
            source="Known constraints",
        )

    # 6. Unspecified furniture dimensions
    furniture_cues = [
        ("eight-seat dining table", "eight-seat dining table"),
        ("8-seat dining table", "eight-seat dining table"),
        ("dining table", "dining table"),
        ("work from home", "home-office workstation"),
        ("study", "study furniture"),
    ]
    matched_furniture = [label for cue, label in furniture_cues if cue in combined_lower]
    if matched_furniture and not re.search(r"\b\d+(?:\.\d+)?\s*(?:x|by)\s*\d+(?:\.\d+)?\b", combined_lower):
        unique_items = ", ".join(dict.fromkeys(matched_furniture))
        add_uncertainty(
            topic="Unspecified furniture dimensions",
            category="furniture_clearance",
            status=EpistemicStatus.UNKNOWN,
            description=f"Required furniture items ({unique_items}) do not include exact dimensions or foldability requirements.",
            impact="Clearances and circulation pinch points around dining and work areas cannot be verified without exact dimensions.",
            source="Client brief / Known constraints",
        )

    # Merge any additional LLM-provided uncertainties/ambiguities without duplicating canonical topics
    if structured_brief is not None:
        canonical_covered: list[tuple[str, tuple[str, ...]]] = [
            ("missing north direction", ("north direction", "true north", "north arrow", "solar orientation")),
            ("missing or unreliable drawing scale", ("drawing scale", "plan scale", "unreliable scale")),
            ("missing window information", ("window location", "window size", "window sill", "sill height")),
            ("missing neighbouring-building information", ("neighbouring building", "neighboring building", "building setbacks", "overshadowing")),
            ("unspecified furniture dimensions", ("furniture dimensions", "table dimensions")),
        ]
        for item in structured_brief.missing_information:
            item_lower = f"{item.topic} {item.description}".lower()
            if any(
                canon in seen_topics and any(kw in item_lower for kw in kws)
                for canon, kws in canonical_covered
            ):
                continue
            add_uncertainty(
                topic=item.topic,
                category=item.category,
                status=item.status,
                description=item.description,
                impact=item.impact,
                source=item.source,
            )
        for amb in structured_brief.ambiguities:
            add_ambiguity(term=amb.term, description=amb.description, source=amb.source)

    return uncertainties, ambiguities


def detect_contradictions(
    brief_text: str,
    constraints: list[str],
    structured_brief: StructuredBrief | None = None,
) -> list[BriefContradiction]:
    """Detect spatial contradictions and competing design requirements without inventing dimensions."""
    combined_lower = _combined_input_text(brief_text, constraints, None).lower()
    contradictions: list[BriefContradiction] = []
    seen_titles: set[str] = set()

    def add_contradiction(
        title: str,
        description: str,
        conflicting_requirements: list[str],
        why_competing: str,
        additional_info_needed: list[str],
        sources: list[str],
        severity: Severity,
        confidence: float = 0.85,
    ) -> None:
        key = title.lower()
        if key in seen_titles:
            return
        seen_titles.add(key)
        contradictions.append(
            BriefContradiction(
                contradiction_id=f"con_{len(contradictions) + 1:03d}",
                title=title,
                description=description,
                conflicting_requirements=conflicting_requirements,
                why_competing=why_competing,
                additional_info_needed=additional_info_needed,
                sources=sources,
                severity=severity,
                confidence=confidence,
            )
        )

    # 1. Eight-seat dining table vs. open-feeling living room (compact apartment)
    has_eight_seat = any(
        phrase in combined_lower for phrase in ("eight-seat", "8-seat", "eight seat", "8 seat")
    )
    has_open_living = "open" in combined_lower and "living" in combined_lower
    if has_eight_seat and has_open_living:
        add_contradiction(
            title="Eight-seat dining table vs. open-feeling living room",
            description=(
                "Requesting both an eight-seat dining table and an open-feeling living room creates a "
                "high-risk spatial trade-off within a compact two-bedroom apartment footprint."
            ),
            conflicting_requirements=[
                "Eight-seat dining table",
                "Open-feeling living room",
                "Compact apartment footprint",
            ],
            why_competing=(
                "An eight-seat dining table requires a substantial footprint and chair pull-out/circulation "
                "clearance around its perimeter, which can visually and physically crowd the adjacent living "
                "zone unless dining space is extendable or dedicated floor area is confirmed."
            ),
            additional_info_needed=[
                "Whether the eight-seat capacity is daily or occasional (allowing an extendable table)",
                "Exact living/dining zone dimensions from a verified scaled plan",
                "Target table dimensions and seating layout preference",
            ],
            sources=["Client brief", "Known constraints"],
            severity=Severity.HIGH,
            confidence=0.9,
        )

    # 2. Maximise storage vs. circulation not feeling narrow
    has_max_storage = ("maximis" in combined_lower or "maximiz" in combined_lower) and "storage" in combined_lower
    has_wide_circ = "circulation" in combined_lower and any(
        term in combined_lower for term in ("narrow", "wide", "open")
    )
    if has_max_storage and has_wide_circ:
        add_contradiction(
            title="Maximum storage vs. non-narrow circulation",
            description=(
                "Maximising built-in storage while keeping circulation paths feeling spacious competes directly "
                "for wall depth and clear hallway width."
            ),
            conflicting_requirements=[
                "Maximise storage",
                "Prevent circulation from feeling narrow",
            ],
            why_competing=(
                "Full-depth joinery and storage walls consume floor area along corridors and transition zones, "
                "narrowing clear passage widths and sightlines if corridor geometry is tight."
            ),
            additional_info_needed=[
                "Verified corridor and hall widths from a scaled plan",
                "Priority storage volume or items to accommodate",
                "Tolerance for recessed vs. full-height hallway cabinetry",
            ],
            sources=["Client brief"],
            severity=Severity.MEDIUM,
            confidence=0.88,
        )

    # 3. Kitchen visually connected yet not fully exposed
    if "kitchen" in combined_lower and "visually connected" in combined_lower and "not fully exposed" in combined_lower:
        add_contradiction(
            title="Kitchen visual connection vs. partial enclosure",
            description=(
                "Keeping the kitchen visually connected to living spaces while preventing full exposure requires "
                "careful partial screening without blocking light or tightening circulation."
            ),
            conflicting_requirements=[
                "Kitchen visually connected",
                "Kitchen not fully exposed",
            ],
            why_competing=(
                "Partitions, nib walls, or glazed screens needed to conceal prep zones can interrupt the open "
                "living room feel and reduce daylight sharing if poorly positioned."
            ),
            additional_info_needed=[
                "Degree of concealment desired (e.g. sink/hob screening vs. full acoustic enclosure)",
                "Window locations and sightlines from entry and living areas",
            ],
            sources=["Client brief"],
            severity=Severity.MEDIUM,
            confidence=0.85,
        )

    # 4. Dual-use Bedroom 2 / Study (WFH couple + hosting parents)
    has_wfh = "work from home" in combined_lower or "study" in combined_lower
    has_parents = "host parents" in combined_lower or "guest" in combined_lower
    if has_wfh and has_parents:
        add_contradiction(
            title="Work-from-home study vs. hosting parents in Bedroom 2",
            description=(
                "Using one secondary room for both daily remote work (potentially for two people) and "
                "overnight hosting of parents creates functional and acoustic scheduling conflicts."
            ),
            conflicting_requirements=[
                "Couple works from home",
                "Occasionally host parents",
                "Bedroom 2 / Study dual label",
            ],
            why_competing=(
                "A permanent guest bed competes for desk/ergonomic space during work hours, while hosting "
                "parents temporarily displaces workspace privacy unless convertible furniture or a second "
                "workstation is planned."
            ),
            additional_info_needed=[
                "Whether both partners work from home simultaneously and need separate acoustic zones",
                "Frequency and typical duration of parents' visits",
                "Preference for convertible guest bed (e.g. wall bed/sofa bed) vs. dedicated bed",
            ],
            sources=["Client brief", "Known constraints"],
            severity=Severity.MEDIUM,
            confidence=0.88,
        )

    # Merge any extra LLM-detected contradictions
    if structured_brief is not None:
        for item in structured_brief.contradictions:
            add_contradiction(
                title=item.title,
                description=item.description,
                conflicting_requirements=item.conflicting_requirements,
                why_competing=item.why_competing,
                additional_info_needed=item.additional_info_needed,
                sources=item.sources or ["Client brief"],
                severity=item.severity,
                confidence=item.confidence,
            )

    return contradictions


def generate_clarification_questions(
    uncertainties: list[UncertaintyItem],
    ambiguities: list[AmbiguityItem],
    contradictions: list[BriefContradiction],
    llm_questions: list[ClarificationQuestion] | None = None,
) -> list[ClarificationQuestion]:
    """Generate and rank clarification questions that materially affect design review."""
    questions: list[ClarificationQuestion] = []
    seen_topics: set[str] = set()

    def add_question(
        key: str,
        priority: QuestionPriority,
        question: str,
        rationale: str,
        related_to: str,
        blocks: bool = True,
    ) -> None:
        norm = key.lower()
        if norm in seen_topics:
            return
        seen_topics.add(norm)
        questions.append(
            ClarificationQuestion(
                question_id=f"q_{len(questions) + 1:03d}",
                priority=priority,
                priority_rank=len(questions) + 1,
                question=question,
                rationale=rationale,
                related_to=related_to,
                blocks_high_confidence_analysis=blocks,
            )
        )

    amb_terms = " ".join(a.term.lower() for a in ambiguities)
    unc_topics = " ".join(u.topic.lower() for u in uncertainties)
    con_titles = " ".join(c.title.lower() for c in contradictions)

    if "bedroom 2" in amb_terms or "study" in amb_terms or "bedroom 2" in con_titles:
        add_question(
            key="bedroom_2_primary_use",
            priority=QuestionPriority.HIGH,
            question=(
                "Is Bedroom 2 / Study intended primarily as a daily home office (for one or both partners) "
                "or as a dedicated guest bedroom, and how often do parents stay overnight?"
            ),
            rationale="Determines bed vs. workstation priority, acoustic privacy, and storage layout.",
            related_to="Ambiguous room label: Bedroom 2 / Study",
            blocks=True,
        )

    if "eight-seat" in con_titles or "dining" in con_titles:
        add_question(
            key="eight_seat_dining_mandatory",
            priority=QuestionPriority.HIGH,
            question=(
                "Is a fixed eight-seat dining table mandatory daily, or can an extendable table serve "
                "occasional hosting—and what table dimensions are expected?"
            ),
            rationale="Resolves the spatial trade-off between eight-seat dining capacity and an open-feeling living room.",
            related_to="Eight-seat dining table vs. open-feeling living room",
            blocks=True,
        )

    if "scale" in unc_topics:
        add_question(
            key="drawing_scale_dimensions",
            priority=QuestionPriority.HIGH,
            question="Are accurate, verified floor-plan dimensions and a confirmed drawing scale available?",
            rationale="Without a verified scale, circulation widths, furniture clearances, and room areas cannot be checked.",
            related_to="Missing or unreliable drawing scale",
            blocks=True,
        )

    if "north" in unc_topics:
        add_question(
            key="north_direction",
            priority=QuestionPriority.HIGH,
            question="Can the true north direction (orientation arrow) of the floor plan be confirmed?",
            rationale="Required before making any verified assessment of daylight quality, solar gain, or orientation.",
            related_to="Missing north direction",
            blocks=True,
        )

    if "window" in unc_topics or "neighbour" in unc_topics:
        add_question(
            key="windows_and_neighbours",
            priority=QuestionPriority.MEDIUM,
            question=(
                "Are window locations, dimensions, sill heights, and neighbouring-building heights/setbacks available?"
            ),
            rationale="Needed to evaluate daylight access, ventilation, overlooking privacy, and furniture placement under windows.",
            related_to="Missing window and neighbouring-building information",
            blocks=True,
        )

    if "storage" in con_titles:
        add_question(
            key="storage_vs_circulation_priority",
            priority=QuestionPriority.MEDIUM,
            question=(
                "Which storage needs are essential, and should hallway width/openness take priority over "
                "corridor built-in joinery if space is tight?"
            ),
            rationale="Balances storage volume against non-narrow circulation requirements.",
            related_to="Maximum storage vs. non-narrow circulation",
            blocks=False,
        )

    if llm_questions:
        canonical_q_keywords: list[tuple[str, tuple[str, ...]]] = [
            ("north_direction", ("north direction", "true north", "north arrow", "solar orientation")),
            ("drawing_scale_dimensions", ("drawing scale", "plan scale", "confirmed scale", "verified floor-plan dimensions")),
            ("bedroom_2_primary_use", ("bedroom 2", "bedroom/study", "bedroom / study", "study primary")),
            ("eight_seat_dining_mandatory", ("eight-seat", "8-seat", "eight seat", "8 seat")),
            ("windows_and_neighbours", ("window location", "sill height", "sill-height", "neighbouring building", "neighboring building")),
            ("storage_vs_circulation_priority", ("hallway width", "corridor storage", "hallway storage", "storage vs", "built-in joinery")),
        ]
        for q in llm_questions:
            if len(questions) >= 12:
                break
            q_lower = f"{q.related_to} {q.question}".lower()
            if any(
                key in seen_topics and any(kw in q_lower for kw in kws)
                for key, kws in canonical_q_keywords
            ):
                continue
            add_question(
                key=q.related_to + ":" + q.question[:40],
                priority=q.priority,
                question=q.question,
                rationale=q.rationale,
                related_to=q.related_to,
                blocks=q.blocks_high_confidence_analysis,
            )

    priority_order = {QuestionPriority.HIGH: 0, QuestionPriority.MEDIUM: 1, QuestionPriority.LOW: 2}
    questions.sort(key=lambda item: priority_order[item.priority])
    for idx, item in enumerate(questions, start=1):
        item.priority_rank = idx
        item.question_id = f"q_{idx:03d}"

    return questions


class BriefExtractor:
    """Orchestrates Gemini brief extraction, grounding validation, and deterministic safeguards."""

    def __init__(self, gemini_client: GeminiBriefClient | None = None) -> None:
        self._gemini = gemini_client or GeminiBriefClient()

    def extract(
        self,
        brief: str,
        constraints: list[str],
        structured_plan_data: StructuredPlanData | None = None,
    ) -> BriefExtractionResult:
        """Extract and validate a structured brief via Gemini."""
        start = time.perf_counter()
        raw = self._gemini.extract_raw(brief, constraints, structured_plan_data)
        latency_ms = max(1, int((time.perf_counter() - start) * 1000))

        structured = _assemble_structured_brief(raw, brief, constraints, structured_plan_data)
        structured, warnings = validate_and_ground_brief(
            brief, constraints, structured_plan_data, structured
        )

        uncertainties, ambiguities = detect_uncertainties(
            brief, constraints, structured_plan_data, structured
        )
        structured.missing_information = uncertainties
        structured.ambiguities = ambiguities
        structured.contradictions = detect_contradictions(brief, constraints, structured)
        structured.clarification_questions = generate_clarification_questions(
            uncertainties=uncertainties,
            ambiguities=ambiguities,
            contradictions=structured.contradictions,
            llm_questions=structured.clarification_questions,
        )
        structured.spaces_requested = [s.name for s in structured.spaces]
        structured.success_criteria = [r.text for r in structured.requirements]

        return BriefExtractionResult(
            structured_brief=structured,
            latency_ms=latency_ms,
            used_gemini=True,
            warnings=warnings,
        )

    def build_fallback_brief(
        self,
        brief: str,
        constraints: list[str],
        structured_plan_data: StructuredPlanData | None = None,
    ) -> StructuredBrief:
        """Deterministic fallback extraction when Gemini is unavailable or fails."""
        combined_lower = _combined_input_text(brief, constraints, structured_plan_data).lower()

        area_measurement = _extract_area_deterministically(brief, constraints, structured_plan_data)
        bedrooms_count = _extract_bedrooms_deterministically(brief, constraints)
        spaces = _extract_spaces_deterministically(brief, constraints, structured_plan_data)
        constraint_items = [
            ExtractedItem(
                text=c,
                status=EpistemicStatus.VERIFIED,
                source="Known constraints",
                confidence=0.95,
            )
            for c in constraints
        ]

        project_type = "Residential apartment" if "apartment" in combined_lower else "Unspecified residential project"
        project_status = EpistemicStatus.VERIFIED if "apartment" in combined_lower else EpistemicStatus.UNKNOWN

        storage_reqs: list[ExtractedItem] = []
        if "storage" in combined_lower:
            storage_reqs.append(
                ExtractedItem(
                    text="Maximise storage without making circulation feel narrow",
                    status=EpistemicStatus.VERIFIED,
                    source="Client brief",
                    confidence=0.9,
                )
            )

        structured = StructuredBrief(
            project_type=project_type,
            project_type_source="Client brief",
            project_type_status=project_status,
            project_type_confidence=0.9 if project_status == EpistemicStatus.VERIFIED else 0.0,
            area_sqm=area_measurement,
            bedrooms=bedrooms_count,
            spaces=spaces,
            storage_requirements=storage_reqs,
            constraints=constraint_items,
            extraction_mode="deterministic_fallback",
        )

        uncertainties, ambiguities = detect_uncertainties(
            brief, constraints, structured_plan_data, structured
        )
        contradictions = detect_contradictions(brief, constraints, structured)
        questions = generate_clarification_questions(uncertainties, ambiguities, contradictions)

        structured.missing_information = uncertainties
        structured.ambiguities = ambiguities
        structured.contradictions = contradictions
        structured.clarification_questions = questions
        structured.spaces_requested = [s.name for s in spaces]
        return structured


def _assemble_structured_brief(
    raw: _GeminiExtractionOutput,
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
) -> StructuredBrief:
    area_sqm: SourcedAreaMeasurement | None = None
    if raw.area_sqm is not None:
        a_status = raw.area_sqm.status
        a_conf = max(0.0, min(1.0, raw.area_sqm.confidence))
        a_val = raw.area_sqm.value
        if a_status == EpistemicStatus.UNKNOWN:
            a_val = None
        area_sqm = SourcedAreaMeasurement(
            value=a_val,
            unit=raw.area_sqm.unit or "sq m",
            is_approximate=raw.area_sqm.is_approximate,
            status=a_status,
            source=raw.area_sqm.source or "Client brief",
            confidence=a_conf,
        )
    else:
        area_sqm = _extract_area_deterministically(brief_text, constraints, structured_plan_data)

    bedrooms: SourcedCount | None = None
    if raw.bedrooms is not None:
        b_status = raw.bedrooms.status
        b_val = None if b_status == EpistemicStatus.UNKNOWN else raw.bedrooms.value
        bedrooms = SourcedCount(
            value=b_val,
            status=b_status,
            source=raw.bedrooms.source or "Client brief",
            confidence=max(0.0, min(1.0, raw.bedrooms.confidence)),
        )

    bathrooms: SourcedCount | None = None
    if raw.bathrooms is not None:
        ba_status = raw.bathrooms.status
        ba_val = None if ba_status == EpistemicStatus.UNKNOWN else raw.bathrooms.value
        bathrooms = SourcedCount(
            value=ba_val,
            status=ba_status,
            source=raw.bathrooms.source or "Client brief",
            confidence=max(0.0, min(1.0, raw.bathrooms.confidence)),
        )

    llm_uncertainties = [
        UncertaintyItem(
            uncertainty_id=f"llm_unc_{idx + 1:03d}",
            topic=u.topic,
            category=u.category,
            status=(
                EpistemicStatus.ASSUMED
                if u.status == EpistemicStatus.ASSUMED
                else EpistemicStatus.UNKNOWN
            ),
            description=u.description,
            impact=u.impact,
            source=u.source or "Brief analysis",
            confidence=max(0.0, min(1.0, u.confidence)),
        )
        for idx, u in enumerate(raw.missing_information)
    ]

    llm_ambiguities = [
        AmbiguityItem(
            ambiguity_id=f"llm_amb_{idx + 1:03d}",
            term=a.term,
            description=a.description,
            status=EpistemicStatus.UNKNOWN,
            source=a.source or "Client brief",
            confidence=max(0.0, min(1.0, a.confidence)),
        )
        for idx, a in enumerate(raw.ambiguities)
    ]

    llm_contradictions = [
        BriefContradiction(
            contradiction_id=f"llm_con_{idx + 1:03d}",
            title=c.title,
            description=c.description,
            conflicting_requirements=c.conflicting_requirements,
            why_competing=c.why_competing,
            additional_info_needed=c.additional_info_needed,
            sources=c.sources or ["Client brief"],
            severity=c.severity,
            confidence=max(0.0, min(1.0, c.confidence)),
        )
        for idx, c in enumerate(raw.contradictions)
    ]

    llm_questions = [
        ClarificationQuestion(
            question_id=f"llm_q_{idx + 1:03d}",
            priority=q.priority,
            priority_rank=idx + 1,
            question=q.question,
            rationale=q.rationale,
            related_to=q.related_to,
            blocks_high_confidence_analysis=q.blocks_high_confidence_analysis,
        )
        for idx, q in enumerate(raw.clarification_questions)
    ]

    return StructuredBrief(
        project_type=raw.project_type,
        project_type_source=raw.project_type_source,
        project_type_status=raw.project_type_status,
        project_type_confidence=max(0.0, min(1.0, raw.project_type_confidence)),
        area_sqm=area_sqm,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        spaces=[_coerce_to_extracted_space(s) for s in raw.spaces],
        occupants_and_lifestyle=[_coerce_to_extracted_item(i) for i in raw.occupants_and_lifestyle],
        furniture_requirements=[_coerce_to_extracted_item(i) for i in raw.furniture_requirements],
        privacy_requirements=[_coerce_to_extracted_item(i) for i in raw.privacy_requirements],
        circulation_requirements=[_coerce_to_extracted_item(i) for i in raw.circulation_requirements],
        daylight_requirements=[_coerce_to_extracted_item(i) for i in raw.daylight_requirements],
        storage_requirements=[_coerce_to_extracted_item(i) for i in raw.storage_requirements],
        requirements=[_coerce_to_extracted_item(i) for i in raw.requirements],
        preferences=[_coerce_to_extracted_item(i) for i in raw.preferences],
        constraints=[_coerce_to_extracted_item(i) for i in raw.constraints],
        missing_information=llm_uncertainties,
        ambiguities=llm_ambiguities,
        contradictions=llm_contradictions,
        clarification_questions=llm_questions,
        extraction_mode="gemini",
    )


def _extract_area_deterministically(
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
) -> SourcedAreaMeasurement | None:
    for source_label, text_chunk in [
        ("Client brief", brief_text),
        ("Known constraints", "\n".join(constraints)),
    ]:
        match = re.search(
            r"(approximately|approx\.?|around|about|~)?\s*(\d+(?:\.\d+)?)\s*(?:sq\.?\s*m|sqm|m2)\b",
            text_chunk,
            re.IGNORECASE,
        )
        if match:
            is_approx = bool(match.group(1))
            return SourcedAreaMeasurement(
                value=float(match.group(2)),
                unit="sq m",
                is_approximate=is_approx,
                status=EpistemicStatus.VERIFIED,
                source=source_label,
                confidence=0.95,
            )

    if structured_plan_data and structured_plan_data.total_area_sqm is not None:
        return SourcedAreaMeasurement(
            value=structured_plan_data.total_area_sqm,
            unit="sq m",
            is_approximate=not structured_plan_data.scale_verified,
            status=(
                EpistemicStatus.VERIFIED
                if structured_plan_data.scale_verified
                else EpistemicStatus.ASSUMED
            ),
            source="Structured plan data",
            confidence=0.9 if structured_plan_data.scale_verified else 0.5,
        )
    return None


def _extract_bedrooms_deterministically(brief_text: str, constraints: list[str]) -> SourcedCount | None:
    combined = f"{brief_text}\n" + "\n".join(constraints)
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4}
    match = re.search(r"\b(one|two|three|four|\d+)[-\s]+bedroom\b", combined, re.IGNORECASE)
    if match:
        token = match.group(1).lower()
        val = word_map.get(token) if token in word_map else int(token)
        return SourcedCount(
            value=val,
            status=EpistemicStatus.VERIFIED,
            source="Client brief",
            confidence=0.95,
        )
    return None


def _extract_spaces_deterministically(
    brief_text: str,
    constraints: list[str],
    structured_plan_data: StructuredPlanData | None,
) -> list[ExtractedSpace]:
    combined = f"{brief_text}\n" + "\n".join(constraints)
    combined_lower = combined.lower()
    spaces: list[ExtractedSpace] = []
    seen: set[str] = set()

    def add_space(name: str, source: str, is_ambiguous: bool = False) -> None:
        key = name.lower()
        if key in seen:
            return
        seen.add(key)
        spaces.append(
            ExtractedSpace(
                name=name,
                status=EpistemicStatus.VERIFIED,
                source=source,
                confidence=0.9,
                is_ambiguous=is_ambiguous,
            )
        )

    for match in re.findall(r"\b(Bedroom\s*\d+\s*/\s*[A-Za-z]+)\b", combined, re.IGNORECASE):
        normalized = re.sub(r"\s*/\s*", " / ", match.strip())
        add_space(normalized, "Known constraints", is_ambiguous=True)

    for label, phrase in [
        ("Primary bedroom", "primary bedroom"),
        ("Living room", "living room"),
        ("Kitchen", "kitchen"),
        ("Dining area", "dining"),
        ("Study", "study"),
    ]:
        if phrase in combined_lower:
            add_space(label, "Client brief", is_ambiguous=False)

    if structured_plan_data:
        for room in structured_plan_data.rooms:
            if room.label:
                add_space(room.label, "Structured plan data", is_ambiguous="/" in room.label)

    return spaces
