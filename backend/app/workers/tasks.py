"""Celery task definitions and unified job dispatcher (local thread pool vs Celery/Redis)."""

from __future__ import annotations

from celery import Celery

from backend.app.core.config import get_settings
from backend.app.services.pipeline import execute_assessment_job
from backend.app.workers.local_runner import enqueue_local_job

settings = get_settings()

celery_app = Celery(
    "geospatial_disaster_assessment",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
)


@celery_app.task(name="assessment.run_job", bind=True, max_retries=2)
def run_assessment_celery_task(self, job_id: str) -> dict[str, str]:
    execute_assessment_job(job_id)
    return {"job_id": job_id, "status": "done"}


def dispatch_assessment_job(job_id: str) -> None:
    """Enqueue an assessment job via Celery+Redis or local background thread pool."""
    if get_settings().WORKER_MODE.lower() == "celery":
        run_assessment_celery_task.delay(job_id)
    else:
        enqueue_local_job(job_id)
