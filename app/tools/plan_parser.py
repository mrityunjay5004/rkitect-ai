"""Deterministic plan ingestion using PyMuPDF (PDF), OpenCV (images), and JSON geometry."""

from __future__ import annotations

import json
from typing import Any

import cv2
import pymupdf as fitz
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.models.enums import MeasurementSource
from app.models.schemas import ApartmentGeometry, ErrorDetail, ScaleInfo
from app.tools.validators import (
    PlanValidationError,
    validate_apartment_geometry,
    validate_plan_file_bytes,
)


class PlanParseResult(BaseModel):
    """Structured outcome of plan file parsing and preprocessing."""

    file_name: str
    file_type: str
    is_readable: bool = False
    page_count: int | None = None
    image_dimensions: tuple[int, int] | None = None
    extracted_text: str = ""
    detected_contours_count: int | None = None
    scale_verified: bool = False
    geometry: ApartmentGeometry | None = None
    warnings: list[str] = Field(default_factory=list)
    error: ErrorDetail | None = None


def parse_plan_file(file_name: str, content: bytes) -> PlanParseResult:
    """Parse an uploaded PNG, JPG/JPEG, PDF, or JSON plan safely without inventing scale."""
    try:
        ext = validate_plan_file_bytes(file_name, content)
    except PlanValidationError as exc:
        return PlanParseResult(
            file_name=file_name or "unknown",
            file_type="unknown",
            is_readable=False,
            error=ErrorDetail(code=exc.code, message=exc.message, stage="plan_validation"),
        )

    if ext == ".json":
        return _parse_json_geometry(file_name, content)
    if ext == ".pdf":
        return _parse_pdf_plan(file_name, content)
    return _parse_image_plan(file_name, ext.lstrip("."), content)


def _parse_json_geometry(file_name: str, content: bytes) -> PlanParseResult:
    try:
        raw: Any = json.loads(content.decode("utf-8"))
        geometry = ApartmentGeometry.model_validate(raw)
        warnings = validate_apartment_geometry(geometry)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return PlanParseResult(
            file_name=file_name,
            file_type="json",
            is_readable=False,
            error=ErrorDetail(
                code="invalid_json_plan",
                message=f"Plan JSON could not be decoded: {exc}",
                stage="plan_validation",
            ),
        )
    except (ValidationError, PlanValidationError) as exc:
        msg = exc.message if isinstance(exc, PlanValidationError) else "Plan JSON failed geometry schema validation."
        code = exc.code if isinstance(exc, PlanValidationError) else "invalid_geometry_schema"
        return PlanParseResult(
            file_name=file_name,
            file_type="json",
            is_readable=False,
            error=ErrorDetail(code=code, message=msg, stage="plan_validation"),
        )

    return PlanParseResult(
        file_name=file_name,
        file_type="json",
        is_readable=True,
        scale_verified=geometry.scale.verified,
        geometry=geometry,
        warnings=warnings,
    )


def _parse_pdf_plan(file_name: str, content: bytes) -> PlanParseResult:
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:
        return PlanParseResult(
            file_name=file_name,
            file_type="pdf",
            is_readable=False,
            error=ErrorDetail(
                code="unreadable_pdf",
                message="PDF plan file is corrupted or unreadable.",
                stage="plan_validation",
            ),
        )

    try:
        page_count = doc.page_count
        if page_count == 0:
            return PlanParseResult(
                file_name=file_name,
                file_type="pdf",
                is_readable=False,
                page_count=0,
                error=ErrorDetail(
                    code="empty_pdf",
                    message="PDF plan contains zero pages.",
                    stage="plan_validation",
                ),
            )

        texts: list[str] = []
        for idx in range(min(page_count, 5)):
            texts.append(doc.load_page(idx).get_text("text").strip())
        extracted_text = "\n".join(t for t in texts if t)

        # Render first page to PNG bytes for OpenCV contour inspection (never inventing scale)
        pix = doc.load_page(0).get_pixmap(dpi=150)
        img_result = _analyze_image_bytes(pix.tobytes("png"))
    finally:
        doc.close()

    warnings = [
        "PDF raster/text inspected; exact metric dimensions cannot be inferred without a verified scale."
    ]
    if not extracted_text:
        warnings.append("PDF contains no embedded text labels; room labels cannot be verified from text.")

    return PlanParseResult(
        file_name=file_name,
        file_type="pdf",
        is_readable=True,
        page_count=page_count,
        image_dimensions=img_result.get("dimensions"),
        extracted_text=extracted_text[:4000],
        detected_contours_count=img_result.get("contours"),
        scale_verified=False,
        geometry=ApartmentGeometry(
            scale=ScaleInfo(
                verified=False,
                source_type=MeasurementSource.VISUALLY_INFERRED,
                source=f"PDF render ({file_name})",
                confidence=0.2,
            ),
            notes=warnings,
        ),
        warnings=warnings,
    )


def _parse_image_plan(file_name: str, file_type: str, content: bytes) -> PlanParseResult:
    img_result = _analyze_image_bytes(content)
    if img_result.get("error"):
        return PlanParseResult(
            file_name=file_name,
            file_type=file_type,
            is_readable=False,
            error=ErrorDetail(
                code="unreadable_image",
                message="Image plan could not be decoded by OpenCV.",
                stage="plan_validation",
            ),
        )

    warnings = [
        "Raster image preprocessed; exact metric dimensions and room labels cannot be verified without a confirmed scale."
    ]
    return PlanParseResult(
        file_name=file_name,
        file_type=file_type,
        is_readable=True,
        image_dimensions=img_result["dimensions"],
        detected_contours_count=img_result["contours"],
        scale_verified=False,
        geometry=ApartmentGeometry(
            scale=ScaleInfo(
                verified=False,
                source_type=MeasurementSource.VISUALLY_INFERRED,
                source=f"Image upload ({file_name})",
                confidence=0.2,
            ),
            notes=warnings,
        ),
        warnings=warnings,
    )


def _analyze_image_bytes(content: bytes) -> dict[str, Any]:
    """Decode image with OpenCV and compute basic structural contour count."""
    arr = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return {"error": True}

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return {"error": False, "dimensions": (int(width), int(height)), "contours": len(contours)}
