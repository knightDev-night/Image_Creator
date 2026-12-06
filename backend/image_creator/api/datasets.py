"""Training datasets ("training projects"): images + captions."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from ..config import get_settings
from ..errors import APIError, not_found
from ..orm import Adapter, Dataset, DatasetImage, Job, TrainingRun
from ..policy import check_dataset_attestation
from ..schemas import (
    CaptionUpdate,
    DatasetCreate,
    DatasetImageOut,
    DatasetOut,
    DatasetValidation,
    ErrorResponse,
    ImportSummary,
    Page,
    RejectedUpload,
    UploadResult,
)
from ..services.datasets import (
    ALLOWED_EXT,
    CAPTION_EXT,
    MB,
    MEMBER_ERRORS,
    ZIP_EXT,
    CaptionMatch,
    DuplicateImage,
    UploadRejected,
    dataset_image_out,
    dataset_out,
    delete_dataset_files,
    display_name,
    existing_hashes,
    plan_zip_import,
    read_member,
    validate_and_store_image,
    validate_dataset,
)
from ..services.jobs import TERMINAL
from ..storage import (
    adapter_path,
    checkpoint_path,
    dataset_image_path,
    disk_free_gb,
    run_log_path,
    sanitize_filename,
)
from .deps import AuthDep, PageDep, SessionDep

router = APIRouter(prefix="/datasets", tags=["datasets"], dependencies=[AuthDep])


def _get(session: SessionDep, dataset_id: str) -> Dataset:
    ds = session.get(Dataset, dataset_id)
    if ds is None:
        raise not_found("Dataset")
    return ds


async def _read_capped(f: UploadFile, cap: int) -> bytes | None:
    chunks, size = [], 0
    while chunk := await f.read(1024 * 1024):
        size += len(chunk)
        if size > cap:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("", response_model=DatasetOut, status_code=201, responses={422: {"model": ErrorResponse}},
             summary="Create a training dataset (requires rights/consent attestation)")
def create_dataset(body: DatasetCreate, session: SessionDep) -> DatasetOut:
    res = check_dataset_attestation(body.rights_confirmed, body.contains_real_person, body.consent_confirmed)
    if not res.allowed:
        raise APIError(422, res.code or "attestation_required", res.reason or "Attestation required.")
    ds = Dataset(**body.model_dump())
    session.add(ds)
    session.commit()
    return dataset_out(ds)


@router.get("", response_model=Page[DatasetOut], summary="List datasets")
def list_datasets(session: SessionDep, page: PageDep) -> Page[DatasetOut]:
    total = session.scalar(select(func.count(Dataset.id))) or 0
    rows = session.scalars(
        select(Dataset).order_by(Dataset.created_at.desc()).limit(page.limit).offset(page.offset)
    ).all()
    return Page(items=[dataset_out(d) for d in rows], total=total, limit=page.limit, offset=page.offset)


@router.get("/{dataset_id}", response_model=DatasetOut, summary="Get a dataset summary")
def get_dataset(dataset_id: str, session: SessionDep) -> DatasetOut:
    return dataset_out(_get(session, dataset_id))


@router.delete("/{dataset_id}", status_code=204, responses={409: {"model": ErrorResponse}},
               summary="Delete a training project: its images, training runs, checkpoints, logs and adapters",
               description="Images already generated with its adapters are kept. Refused (409 `training_running`) "
               "while one of its training runs is queued or running: cancel it first.")
def delete_dataset(dataset_id: str, session: SessionDep) -> Response:
    ds = _get(session, dataset_id)
    runs = session.scalars(select(TrainingRun).where(TrainingRun.dataset_id == ds.id)).all()
    if any(run.job.status not in TERMINAL for run in runs):
        raise APIError(409, "training_running", "A training run of this project is still running. Cancel it first.")
    run_ids = [run.id for run in runs]
    adapters = session.scalars(select(Adapter).where(Adapter.run_id.in_(run_ids))).all() if run_ids else []
    folders = [checkpoint_path(run.id) for run in runs] + [adapter_path(a.rel_path) for a in adapters]
    logs = [run_log_path(run.id) for run in runs]
    for a in adapters:
        session.delete(a)
    for run in runs:
        job = session.get(Job, run.job_id)
        session.delete(run)  # its checkpoints go with it
        if job is not None:
            session.delete(job)
    session.delete(ds)
    session.commit()
    # Files go only after the database change is committed.
    delete_dataset_files(ds)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
    for log in logs:
        log.unlink(missing_ok=True)
    return Response(status_code=204)


@router.post(
    "/{dataset_id}/images",
    response_model=UploadResult,
    status_code=201,
    summary="Upload images (PNG/JPEG/WEBP), captions, or ZIP archives of them",
    description=(
        "Multipart upload. Send one or more `files`. Captions can be supplied as `.txt` files with the same "
        "base name as the image (e.g. `cat01.png` + `cat01.txt`) and/or as a `captions` form field holding a "
        "JSON object mapping image file name to caption.\n\n"
        "A `.zip` file is imported as a whole dataset. Its images are paired with descriptions from a "
        "`metadata.jsonl` (one `{\"file_name\": \"images/a.jpg\", \"text\": \"...\"}` per line), a `.txt` next to "
        "the image, a `.txt` of the same name in a parallel `captions/` folder, or the only `.txt` of that name. "
        "Nothing is extracted to disk.\n\n"
        "Images are decoded, size-checked and re-encoded (metadata stripped). Images already in the dataset are "
        "skipped as duplicates. Invalid files are reported in `rejected`; valid files are still stored. "
        "`summary` counts what happened."
    ),
)
async def upload_images(
    dataset_id: str,
    session: SessionDep,
    files: Annotated[list[UploadFile], File(description="Image, caption and ZIP files")],
    captions: Annotated[str | None, Form(description='JSON: {"image.png": "caption"}')] = None,
) -> UploadResult:
    ds = _get(session, dataset_id)
    s = get_settings()
    cap = s.max_upload_mb * MB
    caption_map: dict[str, str] = {}
    if captions:
        try:
            parsed = json.loads(captions)
            if not isinstance(parsed, dict):
                raise ValueError
            caption_map = {str(k): str(v)[:1000] for k, v in parsed.items()}
        except ValueError as e:
            raise APIError(422, "invalid_captions", "captions must be a JSON object of file name -> caption.") from e

    seen = existing_hashes(ds)
    accepted: list[DatasetImageOut] = []
    rejected: list[RejectedUpload] = []
    missing: list[str] = []
    ambiguous: list[str] = []
    duplicates: list[str] = []
    matched = 0

    def store(name: str, data: bytes, match: CaptionMatch, archive: str = "") -> None:
        nonlocal matched
        try:
            img = validate_and_store_image(session, ds, name, data, match.caption, seen=seen)
        except DuplicateImage:
            duplicates.append(display_name(name))
            return
        except UploadRejected as e:
            rejected.append(RejectedUpload(file_name=f"{archive}{display_name(name)}", reason=str(e)))
            return
        session.flush()
        accepted.append(dataset_image_out(img))
        if img.caption:
            matched += 1
        else:
            (ambiguous if match.status == "ambiguous" else missing).append(img.original_name)

    images: list[tuple[str, bytes]] = []
    archives: list[UploadFile] = []
    for f in files:
        name = Path(f.filename or "upload").name
        ext = Path(name).suffix.lower()
        if ext in ZIP_EXT:
            archives.append(f)
            continue
        data = await _read_capped(f, cap)
        if data is None:
            rejected.append(RejectedUpload(file_name=sanitize_filename(name), reason=f"Exceeds {s.max_upload_mb} MB."))
        elif ext in CAPTION_EXT:
            caption_map.setdefault(Path(name).stem, data.decode("utf-8", errors="replace").strip()[:1000])
        elif ext in ALLOWED_EXT:
            images.append((name, data))
        else:
            rejected.append(RejectedUpload(file_name=sanitize_filename(name), reason="Unsupported file type."))
    for name, data in images:
        caption = caption_map.get(name) or caption_map.get(Path(name).stem) or ""
        store(name, data, CaptionMatch(caption, "matched" if caption else "missing"))

    for f in archives:
        label = sanitize_filename(f.filename or "upload.zip")
        size = f.size if f.size is not None else 0
        if size > s.max_zip_mb * MB:
            rejected.append(RejectedUpload(file_name=label, reason=f"Archive exceeds {s.max_zip_mb} MB."))
            continue
        # The upload is already spooled to a temporary file by the server; the archive is read from it in
        # place, and that file is removed when the request ends.
        try:
            with zipfile.ZipFile(f.file) as zf:
                plan = plan_zip_import(zf, label)
                rejected.extend(plan.rejected)
                free = disk_free_gb()
                if free - plan.image_bytes / 1024**3 < s.min_free_disk_gb:
                    rejected.append(RejectedUpload(file_name=label, reason=(
                        f"Not enough free disk space: needs ~{plan.image_bytes / MB:.0f} MB plus a "
                        f"{s.min_free_disk_gb} GB reserve; {free:.1f} GB free.")))
                    continue
                for rel, info in plan.images:
                    try:
                        data = read_member(zf, info, cap)
                    except MEMBER_ERRORS:
                        rejected.append(RejectedUpload(file_name=f"{label}/{display_name(rel)}",
                                                       reason="Damaged in the archive; could not be read."))
                        continue
                    if data is None:
                        rejected.append(RejectedUpload(file_name=f"{label}/{display_name(rel)}",
                                                       reason=f"Exceeds {s.max_upload_mb} MB."))
                        continue
                    store(rel, data, plan.captions[rel], archive=f"{label}/")
        except UploadRejected as e:
            rejected.append(RejectedUpload(file_name=label, reason=str(e)))
        except zipfile.BadZipFile:
            rejected.append(RejectedUpload(file_name=label, reason="Not a valid ZIP archive."))
    session.commit()
    summary = ImportSummary(images_imported=len(accepted), captions_matched=matched, missing_captions=missing,
                            ambiguous_captions=ambiguous, duplicates=duplicates, invalid=len(rejected))
    return UploadResult(accepted=accepted, rejected=rejected, summary=summary)


@router.get("/{dataset_id}/images", response_model=Page[DatasetImageOut], summary="List dataset images")
def list_dataset_images(dataset_id: str, session: SessionDep, page: PageDep) -> Page[DatasetImageOut]:
    _get(session, dataset_id)
    q = select(DatasetImage).where(DatasetImage.dataset_id == dataset_id)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(DatasetImage.created_at).limit(page.limit).offset(page.offset)).all()
    return Page(items=[dataset_image_out(r) for r in rows], total=total, limit=page.limit, offset=page.offset)


def _get_image(session: SessionDep, dataset_id: str, image_id: str) -> DatasetImage:
    img = session.get(DatasetImage, image_id)
    if img is None or img.dataset_id != dataset_id:
        raise not_found("Dataset image")
    return img


@router.get("/{dataset_id}/images/{image_id}/file", response_class=FileResponse, summary="Download a dataset image")
def dataset_image_file(dataset_id: str, image_id: str, session: SessionDep) -> FileResponse:
    img = _get_image(session, dataset_id, image_id)
    path = dataset_image_path(dataset_id, img.file_name)
    if not path.is_file():
        raise APIError(410, "file_missing", "Image file is missing on disk.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff"})


@router.patch("/{dataset_id}/images/{image_id}", response_model=DatasetImageOut, summary="Update a caption")
def update_caption(dataset_id: str, image_id: str, body: CaptionUpdate, session: SessionDep) -> DatasetImageOut:
    img = _get_image(session, dataset_id, image_id)
    img.caption = body.caption.strip()
    session.commit()
    return dataset_image_out(img)


@router.delete("/{dataset_id}/images/{image_id}", status_code=204, summary="Remove an image from a dataset")
def delete_dataset_image(dataset_id: str, image_id: str, session: SessionDep) -> Response:
    img = _get_image(session, dataset_id, image_id)
    path = dataset_image_path(dataset_id, img.file_name)
    session.delete(img)
    session.commit()
    path.unlink(missing_ok=True)
    return Response(status_code=204)


@router.get("/{dataset_id}/validation", response_model=DatasetValidation, summary="Validate a dataset for training")
def validate(
    dataset_id: str, session: SessionDep, resolution: Annotated[int, Query(ge=256, le=1024)] = 512
) -> DatasetValidation:
    return validate_dataset(_get(session, dataset_id), resolution)
