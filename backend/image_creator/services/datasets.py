"""Dataset upload validation and summaries."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from ..config import get_settings
from ..orm import Dataset, DatasetImage
from ..policy import load_policy
from ..schemas import DatasetImageOut, DatasetOut, DatasetValidation, ValidationIssue
from ..storage import dataset_dir, dataset_image_path, sanitize_filename

ALLOWED_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp"}
CAPTION_EXT = {".txt", ".caption"}
API = "/api/v1"


class UploadRejected(ValueError):
    pass


def dataset_out(ds: Dataset) -> DatasetOut:
    images = ds.images
    return DatasetOut(
        id=ds.id, name=ds.name, description=ds.description, trigger_word=ds.trigger_word,
        rights_confirmed=ds.rights_confirmed, contains_real_person=ds.contains_real_person,
        consent_confirmed=ds.consent_confirmed, image_count=len(images),
        captioned_count=sum(1 for i in images if i.caption.strip()),
        total_bytes=sum(i.size_bytes for i in images), created_at=ds.created_at,
    )


def dataset_image_out(img: DatasetImage) -> DatasetImageOut:
    return DatasetImageOut(
        id=img.id, dataset_id=img.dataset_id, original_name=img.original_name, caption=img.caption,
        width=img.width, height=img.height, size_bytes=img.size_bytes, created_at=img.created_at,
        file_url=f"{API}/datasets/{img.dataset_id}/images/{img.id}/file",
    )


def validate_and_store_image(
    session: Session, ds: Dataset, original_name: str, data: bytes, caption: str
) -> DatasetImage:
    s = get_settings()
    if Path(original_name).suffix.lower() not in ALLOWED_EXT:
        raise UploadRejected("Unsupported file type. Use PNG, JPEG or WEBP.")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise UploadRejected(f"File exceeds {s.max_upload_mb} MB.")
    if len(ds.images) >= s.max_dataset_images:
        raise UploadRejected(f"Dataset already has the maximum of {s.max_dataset_images} images.")
    # Validate by decoding the content, not by trusting the extension or MIME type.
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format or ""
            if fmt not in ALLOWED_FORMATS:
                raise UploadRejected(f"Unsupported image format {fmt or 'unknown'}.")
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if min(w, h) < s.min_image_side:
                raise UploadRejected(f"Image is {w}x{h}; the shortest side must be at least {s.min_image_side}px.")
            if max(w, h) > s.max_image_side:
                raise UploadRejected(f"Image is {w}x{h}; the longest side must be at most {s.max_image_side}px.")
            # Re-encode to strip EXIF/GPS metadata and any trailing payloads.
            out = io.BytesIO()
            ext = ALLOWED_FORMATS[fmt]
            if fmt == "JPEG":
                im.convert("RGB").save(out, format="JPEG", quality=95)
            elif fmt == "WEBP":
                im.save(out, format="WEBP", quality=95)
            else:
                im.save(out, format="PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise UploadRejected("File is not a valid image.") from e

    file_name = f"{uuid.uuid4().hex[:16]}{ext}"
    target = dataset_image_path(ds.id, file_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(out.getvalue())
    img = DatasetImage(
        dataset_id=ds.id, file_name=file_name, original_name=sanitize_filename(original_name, 255),
        caption=caption.strip()[:1000], width=w, height=h, size_bytes=len(out.getvalue()),
    )
    session.add(img)
    ds.images.append(img)
    return img


def validate_dataset(ds: Dataset, resolution: int = 512) -> DatasetValidation:
    s = get_settings()
    issues: list[ValidationIssue] = []
    n = len(ds.images)
    if n < s.min_dataset_images:
        issues.append(ValidationIssue(level="error", code="too_few_images",
                                      message=f"At least {s.min_dataset_images} images are required (have {n})."))
    training_rules = load_policy().training
    if training_rules.require_rights_confirmation and not ds.rights_confirmed:
        issues.append(ValidationIssue(level="error", code="rights_not_confirmed",
                                      message="Image rights/permission has not been confirmed."))
    if training_rules.require_consent_for_real_person and ds.contains_real_person and not ds.consent_confirmed:
        issues.append(ValidationIssue(level="error", code="consent_required",
                                      message="Consent of the depicted person has not been confirmed."))
    for img in ds.images:
        path = dataset_image_path(ds.id, img.file_name)
        if not path.is_file():
            issues.append(ValidationIssue(level="error", code="file_missing", image_id=img.id,
                                          message=f"{img.original_name}: file missing on disk."))
        if not img.caption.strip():
            issues.append(ValidationIssue(level="warning", code="missing_caption", image_id=img.id,
                                          message=f"{img.original_name}: no caption (trigger word only will be used)."))
        if min(img.width, img.height) < resolution:
            issues.append(ValidationIssue(level="warning", code="low_resolution", image_id=img.id,
                                          message=f"{img.original_name}: {img.width}x{img.height} is below the "
                                                  f"{resolution}px training resolution and will be upscaled."))
    if n > 0 and not ds.trigger_word:
        issues.append(ValidationIssue(level="warning", code="no_trigger_word",
                                      message="No trigger word set; the adapter will be harder to invoke."))
    return DatasetValidation(
        ok=not any(i.level == "error" for i in issues), image_count=n,
        captioned_count=sum(1 for i in ds.images if i.caption.strip()), issues=issues,
    )


def delete_dataset_files(ds: Dataset) -> None:
    d = dataset_dir(ds.id)
    if d.exists():
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
        d.rmdir()
