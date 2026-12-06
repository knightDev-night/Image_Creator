"""Image generation endpoints."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Response
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from ..errors import APIError, not_found
from ..orm import Adapter, GeneratedImage
from ..policy import check_prompt, load_policy
from ..registry import MODELS, readiness
from ..schemas import ErrorResponse, ImageCreate, ImageOut, JobOut, Page
from ..services.jobs import as_utc, create_job, job_out
from ..storage import image_path
from .deps import AuthDep, PageDep, SessionDep
from .system import runtime_context

router = APIRouter(prefix="/images", tags=["images"], dependencies=[AuthDep])
API = "/api/v1"


def image_out(img: GeneratedImage) -> ImageOut:
    out = ImageOut.model_validate({**img.__dict__, "file_url": f"{API}/images/{img.id}/file"})
    out.created_at = as_utc(out.created_at)  # type: ignore[assignment]
    return out


@router.post(
    "",
    response_model=JobOut,
    status_code=202,
    summary="Queue an image generation job",
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def create_images(body: ImageCreate, session: SessionDep) -> JobOut:
    # Only the positive prompt is policy-checked: negative prompts legitimately name things to avoid.
    policy = check_prompt(body.prompt)
    if not policy.allowed:
        raise APIError(422, policy.code or "policy_violation", policy.reason or "Prompt not allowed.")

    spec = MODELS.get(body.model_id)
    if spec is None:
        raise APIError(422, "unknown_model", f"Unknown model '{body.model_id}'. See GET /api/v1/models.")
    hw, runtime = runtime_context(session)
    ok, code, msg = readiness(body.model_id, "inference", hw, runtime)
    if not ok:
        status = 503 if code in ("model_missing", "ml_deps_missing", "runtime_demo") else 422
        raise APIError(status, code or "model_not_ready", msg or "Model not ready.")

    adapter_rel = None
    if body.adapter_id:
        adapter = session.get(Adapter, body.adapter_id)
        if adapter is None:
            raise APIError(422, "unknown_adapter", "Adapter not found.")
        if not adapter.is_active:
            raise APIError(409, "adapter_inactive", "Activate the adapter before using it for generation.")
        if adapter.base_model_id != body.model_id:
            raise APIError(422, "adapter_incompatible",
                           f"Adapter was trained for '{adapter.base_model_id}', not '{body.model_id}'.")
        if adapter.simulated and spec.family != "demo":
            raise APIError(422, "adapter_simulated", "Simulated (demo) adapters contain no weights.")
        adapter_rel = adapter.rel_path

    seed = body.seed if body.seed is not None else secrets.randbelow(2**32 - body.num_images)
    params = body.model_dump()
    if body.visible_label is None:
        params["visible_label"] = load_policy().images.visible_label_default
    params.update(seed=seed, seed_was_random=body.seed is None, adapter_rel_path=adapter_rel,
                  prop_label=policy.stamp_text is not None, stamp_text=policy.stamp_text, policy_notes=policy.notes)
    if spec.family == "demo":
        params["policy_notes"] = [*policy.notes, "Demo model: results are simulated, not real inference."]
    job = create_job(session, "generate", params, simulated=spec.family == "demo")
    session.commit()
    return job_out(job)


@router.get("", response_model=Page[ImageOut], summary="List generated images (newest first)")
def list_images(session: SessionDep, page: PageDep, job_id: str | None = None) -> Page[ImageOut]:
    q = select(GeneratedImage)
    if job_id:
        q = q.where(GeneratedImage.job_id == job_id)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(GeneratedImage.created_at.desc()).limit(page.limit).offset(page.offset)).all()
    return Page(items=[image_out(r) for r in rows], total=total, limit=page.limit, offset=page.offset)


@router.get("/{image_id}", response_model=ImageOut, summary="Get image metadata")
def get_image(image_id: str, session: SessionDep) -> ImageOut:
    img = session.get(GeneratedImage, image_id)
    if img is None:
        raise not_found("Image")
    return image_out(img)


@router.get("/{image_id}/file", summary="Download the PNG", response_class=FileResponse,
            responses={200: {"content": {"image/png": {}}}})
def get_image_file(image_id: str, session: SessionDep, download: bool = False) -> FileResponse:
    img = session.get(GeneratedImage, image_id)
    if img is None:
        raise not_found("Image")
    path = image_path(img.file_name)
    if not path.is_file():
        raise APIError(410, "file_missing", "Image file is missing on disk.")
    return FileResponse(
        path, media_type="image/png",
        filename=f"{img.id}.png" if download else None,
        headers={"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff"},
    )


@router.delete("/{image_id}", status_code=204, summary="Delete an image and its file")
def delete_image(image_id: str, session: SessionDep) -> Response:
    img = session.get(GeneratedImage, image_id)
    if img is None:
        raise not_found("Image")
    path = image_path(img.file_name)
    session.delete(img)
    session.commit()
    path.unlink(missing_ok=True)
    return Response(status_code=204)
