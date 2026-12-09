"""Assessment job queueing, status polling, and retry routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.security import get_current_user, require_roles
from backend.app.models.db import get_db
from backend.app.models.entities import AssessmentJob, Event, ImageryAsset, User
from backend.app.schemas.schemas import AssessmentCreateRequest, AssessmentJobOut
from backend.app.services.audit import record_audit_log
from backend.app.services.storage import get_storage_path
from backend.app.workers.tasks import dispatch_assessment_job
from geospatial.preprocessing import validate_raster_pair

router = APIRouter(tags=["assessments"])


def _job_to_out(job: AssessmentJob) -> AssessmentJobOut:
    return AssessmentJobOut(
        job_id=job.id,
        event_id=job.event_id,
        pre_image_id=job.pre_image_id,
        post_image_id=job.post_image_id,
        status=job.status,
        progress_percent=job.progress_percent,
        tiles_total=job.tiles_total,
        tiles_completed=job.tiles_completed,
        model_version=job.model_version,
        retry_count=job.retry_count,
        alignment_info=job.alignment_info_json,
        warnings=job.warnings_json or [],
        error=job.error,
        started_at=job.started_at,
        completed_at=job.completed_at,
        created_at=job.created_at,
    )


@router.post("/api/v1/events/{event_id}/assessments", response_model=AssessmentJobOut, status_code=202)
def create_assessment(
    event_id: str,
    req: AssessmentCreateRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")

    pre_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.id == req.pre_image_id, ImageryAsset.event_id == event_id)
        .first()
    )
    post_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.id == req.post_image_id, ImageryAsset.event_id == event_id)
        .first()
    )
    if not pre_asset or not post_asset:
        raise HTTPException(status_code=404, detail="Pre or post imagery asset not found for event.")

    try:
        validation = validate_raster_pair(
            get_storage_path(pre_asset.object_key),
            get_storage_path(post_asset.object_key),
            pre_date=pre_asset.acquisition_time,
            post_date=post_asset.acquisition_time,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = AssessmentJob(
        event_id=event_id,
        pre_image_id=pre_asset.id,
        post_image_id=post_asset.id,
        status="QUEUED",
        progress_percent=0,
        tiles_total=0,
        tiles_completed=0,
        model_version=req.model_version,
        warnings_json=validation["warnings"],
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    record_audit_log(
        db,
        action="assessment_queued",
        entity_type="assessment_job",
        entity_id=job.id,
        user_id=user.id if user else None,
        metadata={"event_id": event_id, "model_version": req.model_version},
    )

    dispatch_assessment_job(job.id)
    return _job_to_out(job)


@router.get("/api/v1/events/{event_id}/assessments", response_model=list[AssessmentJobOut])
def list_event_assessments(
    event_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    jobs = (
        db.query(AssessmentJob)
        .filter(AssessmentJob.event_id == event_id)
        .order_by(AssessmentJob.created_at.desc())
        .all()
    )
    return [_job_to_out(j) for j in jobs]


@router.get("/api/v1/jobs/{job_id}", response_model=AssessmentJobOut)
def get_job_status(
    job_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    job = db.query(AssessmentJob).filter(AssessmentJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_to_out(job)


@router.post("/api/v1/jobs/{job_id}/retry", response_model=AssessmentJobOut, status_code=202)
def retry_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    job = db.query(AssessmentJob).filter(AssessmentJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    job.status = "QUEUED"
    job.progress_percent = 0
    job.error = None
    job.retry_count += 1
    db.commit()
    db.refresh(job)

    record_audit_log(
        db,
        action="assessment_retried",
        entity_type="assessment_job",
        entity_id=job.id,
        user_id=user.id if user else None,
        metadata={"retry_count": job.retry_count},
    )

    dispatch_assessment_job(job.id)
    return _job_to_out(job)
