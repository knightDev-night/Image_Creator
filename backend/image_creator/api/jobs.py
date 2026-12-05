"""Job status endpoints (generation and training share the job model)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from sqlalchemy import func, select

from ..errors import not_found
from ..orm import Job
from ..schemas import ErrorResponse, JobOut, JobStatus, Page
from ..services.jobs import job_out, request_cancel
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
