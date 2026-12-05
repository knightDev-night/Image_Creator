"""LoRA adapters produced by training runs."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Response
from sqlalchemy import func, select

from ..errors import APIError, not_found
from ..orm import Adapter
from ..schemas import AdapterOut, ErrorResponse, Page
from ..storage import adapter_path
from .deps import AuthDep, PageDep, SessionDep

router = APIRouter(prefix="/adapters", tags=["adapters"], dependencies=[AuthDep])


def _get(session: SessionDep, adapter_id: str) -> Adapter:
    a = session.get(Adapter, adapter_id)
    if a is None:
        raise not_found("Adapter")
    return a


@router.get("", response_model=Page[AdapterOut], summary="List adapters")
def list_adapters(
    session: SessionDep, page: PageDep, base_model_id: str | None = None, active: bool | None = None
) -> Page[AdapterOut]:
    q = select(Adapter)
    if base_model_id:
        q = q.where(Adapter.base_model_id == base_model_id)
    if active is not None:
        q = q.where(Adapter.is_active == active)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(Adapter.created_at.desc()).limit(page.limit).offset(page.offset)).all()
    return Page(items=[AdapterOut.model_validate(a) for a in rows], total=total, limit=page.limit, offset=page.offset)


@router.get("/{adapter_id}", response_model=AdapterOut, responses={404: {"model": ErrorResponse}})
def get_adapter(adapter_id: str, session: SessionDep) -> AdapterOut:
    return AdapterOut.model_validate(_get(session, adapter_id))


@router.post("/{adapter_id}/activate", response_model=AdapterOut, responses={410: {"model": ErrorResponse}},
             summary="Make an adapter available for generation")
def activate(adapter_id: str, session: SessionDep) -> AdapterOut:
    a = _get(session, adapter_id)
    path = adapter_path(a.rel_path)
    marker = "SIMULATED_ADAPTER.json" if a.simulated else "pytorch_lora_weights.safetensors"
    if not (path / marker).is_file():
        raise APIError(410, "adapter_files_missing", "Adapter files are missing on disk.")
    a.is_active = True
    session.commit()
    return AdapterOut.model_validate(a)


@router.post("/{adapter_id}/deactivate", response_model=AdapterOut, summary="Hide an adapter from generation")
def deactivate(adapter_id: str, session: SessionDep) -> AdapterOut:
    a = _get(session, adapter_id)
    a.is_active = False
    session.commit()
    return AdapterOut.model_validate(a)


@router.delete("/{adapter_id}", status_code=204, responses={409: {"model": ErrorResponse}},
               summary="Delete an inactive adapter and its files")
def delete_adapter(adapter_id: str, session: SessionDep) -> Response:
    a = _get(session, adapter_id)
    if a.is_active:
        raise APIError(409, "adapter_active", "Deactivate the adapter before deleting it.")
    path = adapter_path(a.rel_path)
    session.delete(a)
    session.commit()
    if path.is_dir():
        shutil.rmtree(path)
    return Response(status_code=204)
