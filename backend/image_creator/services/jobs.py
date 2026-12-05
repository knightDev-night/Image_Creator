"""Job state transitions, shared by the API and the worker. The DB row is the queue."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..config import get_settings
from ..orm import Job, WorkerHeartbeat
from ..schemas import JobOut, WorkerStatus

TERMINAL = {"completed", "failed", "cancelled"}


def as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def job_out(job: Job) -> JobOut:
    out = JobOut.model_validate(job)
    params = job.params or {}
    out.notes = list(params.get("policy_notes", []))
    label = params.get("prompt") or (params.get("config") or {}).get("adapter_name")
    out.label = str(label)[:200] if label else None
    out.created_at = as_utc(out.created_at)  # type: ignore[assignment]
    out.started_at = as_utc(out.started_at)
    out.finished_at = as_utc(out.finished_at)
    return out


def create_job(session: Session, kind: str, params: dict[str, Any], simulated: bool) -> Job:
    job = Job(kind=kind, status="queued", params=params, simulated=simulated, message="Queued")
    session.add(job)
    session.flush()
    return job


def request_cancel(session: Session, job: Job) -> Job:
    if job.status in TERMINAL:
        return job
    if job.status == "queued":
        # Atomic: only cancel if the worker has not claimed it in the meantime.
        res = session.execute(
            update(Job)
            .where(Job.id == job.id, Job.status == "queued")
            .values(status="cancelled", cancel_requested=True, message="Cancelled before start",
                    finished_at=datetime.now(UTC))
        )
        if res.rowcount:  # type: ignore[attr-defined]
            session.commit()
            session.refresh(job)
            return job
    job.cancel_requested = True
    job.message = "Cancellation requested"
    session.commit()
    session.refresh(job)
    return job


def claim_next_job(session: Session, worker_id: str) -> Job | None:
    """Atomically move the oldest queued job to running. Safe with multiple workers."""
    for _ in range(5):
        job_id = session.scalar(
            select(Job.id).where(Job.status == "queued").order_by(Job.created_at).limit(1)
        )
        if job_id is None:
            return None
        res = session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == "queued")
            .values(status="running", worker_id=worker_id, started_at=datetime.now(UTC),
                    message="Starting", progress=0.0)
        )
        session.commit()
        if res.rowcount:  # type: ignore[attr-defined]
            return session.get(Job, job_id)
    return None


def live_worker(session: Session) -> WorkerHeartbeat | None:
    cutoff = datetime.now(UTC) - timedelta(seconds=get_settings().worker_heartbeat_timeout_seconds)
    hb = session.scalar(select(WorkerHeartbeat).order_by(WorkerHeartbeat.last_seen_at.desc()).limit(1))
    if hb is None or (as_utc(hb.last_seen_at) or cutoff) < cutoff:
        return None
    return hb


def worker_status(session: Session) -> WorkerStatus:
    hb = live_worker(session)
    if hb is None:
        last = session.scalar(select(func.max(WorkerHeartbeat.last_seen_at)))
        return WorkerStatus(online=False, last_seen_at=as_utc(last))
    return WorkerStatus(
        online=True, worker_id=hb.worker_id, runtime=hb.runtime, device=hb.device,
        current_job_id=hb.current_job_id, last_seen_at=as_utc(hb.last_seen_at),
    )


def queue_counts(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(Job.status, func.count()).where(Job.status.in_(["queued", "running"])).group_by(Job.status)
    ).all()
    counts = {"queued": 0, "running": 0}
    counts.update({status: n for status, n in rows})
    return counts
