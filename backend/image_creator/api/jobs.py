"""Job status endpoints (generation and training share the job model)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..errors import APIError, not_found
from ..orm import GeneratedImage, Job
from ..schemas import ClearedOut, ErrorResponse, JobOut, JobStatus, Page
from ..services.jobs import TERMINAL, job_out, request_cancel
from ..storage import image_path
from .deps import AuthDep, PageDep, SessionDep

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[AuthDep])


@router.get("", response_model=Page[JobOut], summary="List jobs (newest first)")
def list_jobs(
    session: SessionDep,
    page: PageDep,
    kind: Literal["generate", "train"] | None = None,
    status: JobStatus | None = None,
) -> Page[JobOut]:
    q = select(Job)
    if kind:
        q = q.where(Job.kind == kind)
    if status:
        q = q.where(Job.status == status)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(Job.created_at.desc()).limit(page.limit).offset(page.offset)).all()
    return Page(items=[job_out(j) for j in rows], total=total, limit=page.limit, offset=page.offset)


@router.get("/{job_id}", response_model=JobOut, responses={404: {"model": ErrorResponse}},
            summary="Get job status, progress and result")
def get_job(job_id: str, session: SessionDep) -> JobOut:
    job = session.get(Job, job_id)
    if job is None:
        raise not_found("Job")
    return job_out(job)


@router.post("/{job_id}/cancel", response_model=JobOut, status_code=202,
             responses={404: {"model": ErrorResponse}},
             summary="Request cancellation. Queued jobs cancel immediately; running jobs stop at the next step.")
def cancel_job(job_id: str, session: SessionDep) -> JobOut:
    job = session.get(Job, job_id)
    if job is None:
        raise not_found("Job")
    return job_out(request_cancel(session, job))


def _delete_generation(session: Session, job: Job) -> list[Path]:
    """Delete a generation job and its image rows. Returns the files to remove once the deletion commits."""
    images = session.scalars(select(GeneratedImage).where(GeneratedImage.job_id == job.id)).all()
    for img in images:
        session.delete(img)
    session.delete(job)
    return [image_path(img.file_name) for img in images]


def _remove_files(paths: list[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


@router.delete("/{job_id}", status_code=204, responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
               summary="Delete a finished image generation from the history, with its images and files")
def delete_job(job_id: str, session: SessionDep) -> Response:
    job = session.get(Job, job_id)
    if job is None:
        raise not_found("Job")
    if job.kind != "generate":
        raise APIError(409, "job_is_training", "Training jobs belong to a training run. Delete the run instead.")
    if job.status not in TERMINAL:
        raise APIError(409, "job_active", "This generation is still running. Cancel it first.")
    files = _delete_generation(session, job)
    session.commit()
    _remove_files(files)
    return Response(status_code=204)


@router.delete("", response_model=ClearedOut, summary="Clear the image generation history",
               description="Deletes every finished generation job with its images and files. Queued and running "
               "jobs are kept. Training jobs are never touched.")
def clear_history(session: SessionDep, kind: Literal["generate"]) -> ClearedOut:
    jobs = session.scalars(select(Job).where(Job.kind == kind, Job.status.in_(TERMINAL))).all()
    files = [path for job in jobs for path in _delete_generation(session, job)]
    session.commit()
    _remove_files(files)
    return ClearedOut(deleted_jobs=len(jobs), deleted_images=len(files))
