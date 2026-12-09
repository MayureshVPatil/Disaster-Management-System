"""In-process async worker queue for zero-setup local Windows execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from backend.app.services.pipeline import execute_assessment_job

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bda-worker")


def enqueue_local_job(job_id: str) -> None:
    """Submit assessment job to the background thread pool without blocking the API."""
    _executor.submit(execute_assessment_job, job_id)
