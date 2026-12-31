"""Review lifecycle endpoints."""

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.agents.brief_extractor import BriefExtractor
from app.models.db import get_db
from app.models.schemas import DecisionRequest, DecisionResponse, ReviewRequest, ReviewResponse
from app.services.review_service import (
    DuplicateDecisionError,
    FindingNotFoundError,
    ReviewNotFoundError,
    create_review_run,
    extract_brief_for_review,
    get_review_run,
    record_approval_decision,
    run_full_review_workflow,
)
from app.tools.validators import MAX_PLAN_FILE_BYTES

router = APIRouter(prefix="/v1/reviews", tags=["reviews"])


def get_brief_extractor() -> BriefExtractor:
    """FastAPI dependency returning the BriefExtractor instance."""
    return BriefExtractor()


@router.post(
    "",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new architectural design review run",
)
async def create_review(
    payload: ReviewRequest,
    db: Session = Depends(get_db),
    extractor: BriefExtractor = Depends(get_brief_extractor),
) -> ReviewResponse:
    """Validate input, persist review run, and run brief extraction or full workflow."""
    return create_review_run(db, payload, extractor=extractor)


@router.post(
    "/upload",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a review run with an uploaded PNG/JPG/PDF/JSON floor plan",
)
async def create_review_with_upload(
    brief: str = Form(..., min_length=10),
    constraints_json: str = Form("[]"),
    plan_file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    extractor: BriefExtractor = Depends(get_brief_extractor),
) -> ReviewResponse:
    """Accept multipart brief + optional plan file and run the full review workflow."""
    try:
        constraints = json.loads(constraints_json)
        if not isinstance(constraints, list):
            raise ValueError("constraints_json must be a JSON array.")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid constraints_json: {exc}",
        ) from exc

    file_bytes: bytes | None = None
    file_name: str | None = None
    if plan_file is not None:
        file_bytes = await plan_file.read(MAX_PLAN_FILE_BYTES + 1)
        if len(file_bytes) > MAX_PLAN_FILE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Plan file exceeds maximum allowed size of {MAX_PLAN_FILE_BYTES // (1024 * 1024)} MB.",
            )
        file_name = plan_file.filename
    payload = ReviewRequest(
        brief=brief,
        constraints=[str(c) for c in constraints],
        plan_file_name=file_name,
        run_full_review=True,
    )
    return create_review_run(db, payload, extractor=extractor, plan_file_bytes=file_bytes)


@router.post(
    "/{run_id}/brief",
    response_model=ReviewResponse,
    summary="Run or re-run brief extraction for an existing review run",
)
async def run_brief_extraction(
    run_id: str,
    db: Session = Depends(get_db),
    extractor: BriefExtractor = Depends(get_brief_extractor),
) -> ReviewResponse:
    """Execute the Gemini brief extraction stage for an existing review run."""
    try:
        return extract_brief_for_review(db, run_id, extractor=extractor)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{run_id}/run",
    response_model=ReviewResponse,
    summary="Execute the full LangGraph multi-agent review workflow for a run",
)
async def execute_full_review(
    run_id: str,
    db: Session = Depends(get_db),
    extractor: BriefExtractor = Depends(get_brief_extractor),
) -> ReviewResponse:
    """Run the stateful LangGraph specialist workflow on an existing review run."""
    try:
        return run_full_review_workflow(db, run_id, extractor=extractor)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{run_id}",
    response_model=ReviewResponse,
    summary="Retrieve a persisted review run",
)
async def get_review(
    run_id: str,
    db: Session = Depends(get_db),
) -> ReviewResponse:
    """Fetch review status, structured brief, findings, and approval state by run_id."""
    try:
        return get_review_run(db, run_id)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{run_id}/decisions",
    response_model=DecisionResponse,
    summary="Accept or reject a recommendation requiring human approval",
)
async def submit_decision(
    run_id: str,
    payload: DecisionRequest,
    db: Session = Depends(get_db),
) -> DecisionResponse:
    """Record an architect's approval decision for a specific finding."""
    try:
        return record_approval_decision(db, run_id, payload)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FindingNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DuplicateDecisionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
