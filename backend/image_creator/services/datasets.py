"""Dataset upload validation and summaries."""

from __future__ import annotations

import hashlib
import io
import json
import re
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from ..config import get_settings
from ..orm import Dataset, DatasetImage
from ..policy import load_policy
from ..schemas import DatasetImageOut, DatasetOut, DatasetValidation, RejectedUpload, ValidationIssue
from ..storage import dataset_dir, dataset_image_path, sanitize_filename

ALLOWED_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp"}
CAPTION_EXT = {".txt", ".caption"}
ZIP_EXT = {".zip"}
API = "/api/v1"


class UploadRejected(ValueError):
    pass


class DuplicateImage(UploadRejected):
    pass


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def existing_hashes(ds: Dataset) -> set[str]:
    """Hashes of the stored (re-encoded) files, so a re-upload of the same image is recognised."""
    out: set[str] = set()
    for img in ds.images:
        path = dataset_image_path(ds.id, img.file_name)
        if path.is_file():
            out.add(content_hash(path.read_bytes()))
    return out


def display_name(path: str) -> str:
    """A safe display name that keeps an archive's folders: 'images/cat 01.jpg' -> 'images/cat_01.jpg'."""
    parts = [sanitize_filename(p, 255) for p in path.replace("\\", "/").split("/") if p]
    return "/".join(parts)[:255] or "file"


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
    session: Session, ds: Dataset, original_name: str, data: bytes, caption: str, seen: set[str] | None = None
) -> DatasetImage:
    """Decode, check and re-encode an image, then store it. With `seen` (content hashes), the same image
    uploaded twice, or already in the dataset, raises DuplicateImage instead of being stored again."""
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

    if seen is not None:
        digest = content_hash(out.getvalue())
        if digest in seen:
            raise DuplicateImage("Same image as one already in this dataset.")
        seen.add(digest)
    file_name = f"{uuid.uuid4().hex[:16]}{ext}"
    target = dataset_image_path(ds.id, file_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(out.getvalue())
    img = DatasetImage(
        dataset_id=ds.id, file_name=file_name, original_name=display_name(original_name),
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



# ----------------------------------------------------------------------------- ZIP import
# Members are read straight from the archive into memory, one at a time, and go through the same checks as a
# normal upload. Nothing is extracted to disk, so archive paths can never write outside the dataset folder.

METADATA_FILE = "metadata.jsonl"
_META_PATH_KEYS = ("file_name", "file", "filename", "image", "path")
_META_TEXT_KEYS = ("text", "caption", "description", "prompt")
_IMAGE_DIRS = {"images", "image", "imgs", "img"}
_CAPTION_DIRS = {"captions", "caption", "texts", "text", "labels", "txt"}
_DRIVE = re.compile(r"^[A-Za-z]:")
MB = 1024 * 1024


def safe_member_path(name: str) -> str | None:
    """Normalised relative path of an archive member, or None when it is absolute or climbs out with '..'."""
    name = name.replace("\\", "/")
    if name.startswith("/") or _DRIVE.match(name):
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def _is_junk(path: str) -> bool:
    parts = path.split("/")
    return any(p == "__MACOSX" for p in parts) or parts[-1] in (".DS_Store", "Thumbs.db", "desktop.ini") \
        or parts[-1].startswith("._")


@dataclass
class CaptionMatch:
    caption: str
    status: Literal["matched", "missing", "ambiguous"]


def _parallel_dirs(image_dir: PurePosixPath, text_dir: PurePosixPath) -> bool:
    """images/... next to captions/...: same folders except an images-like folder swapped for a captions-like one."""
    a, b = image_dir.parts, text_dir.parts
    if len(a) != len(b) or a == b:
        return False
    return all(x == y or (x.lower() in _IMAGE_DIRS and y.lower() in _CAPTION_DIRS) for x, y in zip(a, b, strict=True))


def match_captions(images: list[str], texts: dict[str, str], metadata: dict[str, str]) -> dict[str, CaptionMatch]:
    """Pair each image path with its description: metadata.jsonl first, then a .txt with the same path and
    name, then one in a parallel captions folder, then the only .txt anywhere with the same name."""
    by_base = {str(PurePosixPath(t).with_suffix("")).lower(): t for t in texts}
    by_stem: dict[str, list[str]] = {}
    for t in texts:
        by_stem.setdefault(PurePosixPath(t).stem.lower(), []).append(t)
    out: dict[str, CaptionMatch] = {}
    for img in images:
        p = PurePosixPath(img)
        if img in metadata:
            out[img] = CaptionMatch(metadata[img], "matched")
            continue
        same = by_base.get(str(p.with_suffix("")).lower())
        candidates = by_stem.get(p.stem.lower(), [])
        parallel = [t for t in candidates if _parallel_dirs(p.parent, PurePosixPath(t).parent)]
        if same is not None:
            out[img] = CaptionMatch(texts[same], "matched")
        elif len(parallel) == 1:
            out[img] = CaptionMatch(texts[parallel[0]], "matched")
        elif len(candidates) == 1:
            out[img] = CaptionMatch(texts[candidates[0]], "matched")
        else:
            out[img] = CaptionMatch("", "ambiguous" if candidates else "missing")
    return out


def parse_metadata(text: str, base_dir: str) -> tuple[dict[str, str], list[str]]:
    """metadata.jsonl: one JSON object per line with an image path (file_name, file, image or path), relative
    to the metadata file's folder, and a description (text, caption, description or prompt)."""
    found: dict[str, str] = {}
    errors: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            errors.append(f"line {n}: not valid JSON")
            continue
        path = next((rec[k] for k in _META_PATH_KEYS if isinstance(rec, dict) and isinstance(rec.get(k), str)), None)
        desc = next((rec[k] for k in _META_TEXT_KEYS if isinstance(rec, dict) and isinstance(rec.get(k), str)), None)
        if path is None or desc is None:
            errors.append(f"line {n}: needs an image path (file_name) and a description (text)")
            continue
        targets = {safe_member_path(f"{base_dir}/{path}" if base_dir else path), safe_member_path(path)} - {None}
        if not targets:
            errors.append(f"line {n}: unsafe image path")
            continue
        for t in targets:
            found[t] = desc.strip()[:1000]  # type: ignore[index]
    return found, errors


def read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes | None:
    """The member's bytes, or None when it is bigger than `cap`. Reads at most cap+1 bytes even when the
    archive's size header lies, so a compression bomb cannot exhaust memory."""
    if info.file_size > cap:
        return None
    with zf.open(info) as fh:
        data = fh.read(cap + 1)
    return None if len(data) > cap else data


# Reading a damaged member raises one of these.
MEMBER_ERRORS = (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, ValueError, RuntimeError)


@dataclass
class ZipPlan:
    images: list[tuple[str, zipfile.ZipInfo]] = field(default_factory=list)  # sorted by path
    captions: dict[str, CaptionMatch] = field(default_factory=dict)
    rejected: list[RejectedUpload] = field(default_factory=list)

    @property
    def image_bytes(self) -> int:
        return sum(info.file_size for _, info in self.images)


def plan_zip_import(zf: zipfile.ZipFile, archive: str) -> ZipPlan:
    """Index an archive: find images, caption files and metadata, check limits, and match descriptions.
    Raises UploadRejected when the archive as a whole is refused."""
    s = get_settings()
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > s.max_zip_files:
        raise UploadRejected(f"The archive holds {len(infos)} files; the limit is {s.max_zip_files}.")
    declared = sum(i.file_size for i in infos)
    if declared > s.max_zip_extract_mb * MB:
        raise UploadRejected(f"The archive unpacks to {declared / MB:.0f} MB; the limit is {s.max_zip_extract_mb} MB.")

    plan = ZipPlan()
    texts: dict[str, str] = {}
    metadata: dict[str, str] = {}
    images: dict[str, zipfile.ZipInfo] = {}

    def reject(name: str, reason: str) -> None:
        plan.rejected.append(RejectedUpload(file_name=f"{archive}/{display_name(name)}"[:300], reason=reason))

    for info in infos:
        rel = safe_member_path(info.filename)
        if rel is None:
            reject(info.filename, "Unsafe path in the archive (absolute or with '..'); skipped.")
            continue
        if _is_junk(rel):
            continue
        if info.flag_bits & 0x1:
            reject(rel, "Encrypted file; not supported.")
            continue
        name = PurePosixPath(rel).name.lower()
        ext = PurePosixPath(rel).suffix.lower()
        try:
            if ext in ALLOWED_EXT:
                images[rel] = info
            elif ext in CAPTION_EXT:
                data = read_member(zf, info, 64 * 1024)
                if data is None:
                    reject(rel, "Caption file larger than 64 KB.")
                else:
                    texts[rel] = data.decode("utf-8-sig", errors="replace").strip()[:1000]
            elif name == METADATA_FILE:
                data = read_member(zf, info, 50 * MB)
                if data is None:
                    reject(rel, "metadata.jsonl larger than 50 MB.")
                    continue
                folder = str(PurePosixPath(rel).parent)
                found, errors = parse_metadata(data.decode("utf-8-sig", errors="replace"),
                                               "" if folder == "." else folder)
                metadata.update(found)
                for e in errors[:20]:
                    reject(rel, e)
                if len(errors) > 20:
                    reject(rel, f"... and {len(errors) - 20} more lines with problems.")
            else:
                reject(rel, "Unsupported file type." if ext != ".zip" else "ZIP files inside a ZIP are not supported.")
        except MEMBER_ERRORS:
            reject(rel, "Damaged in the archive; could not be read.")

    plan.images = sorted(images.items())
    plan.captions = match_captions([p for p, _ in plan.images], texts, metadata)
    return plan
