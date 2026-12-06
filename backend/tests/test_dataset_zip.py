"""ZIP dataset import: caption matching, archive safety and the import summary."""

import io
import json
import zipfile

import pytest
from PIL import Image

from image_creator.services.datasets import match_captions, parse_metadata, safe_member_path


def _png(color=(200, 80, 40), size=(320, 320)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _jpg(color=(20, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), color).save(buf, format="JPEG")
    return buf.getvalue()


def _zip(members: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(zipfile.ZipInfo(name), data)  # ZipInfo keeps the name exactly, even "../x"
    return buf.getvalue()


@pytest.fixture
def dataset(client, auth):
    ds = client.post("/api/v1/datasets", headers=auth, json={"name": "Zip import", "rights_confirmed": True}).json()
    yield ds
    client.delete(f"/api/v1/datasets/{ds['id']}", headers=auth)


def _upload(client, auth, ds, files: list[tuple[str, bytes]]):
    r = client.post(f"/api/v1/datasets/{ds['id']}/images", headers=auth,
                    files=[("files", (name, data, "application/octet-stream")) for name, data in files])
    assert r.status_code == 201, r.text
    return r.json()


def _captions(client, auth, ds) -> dict[str, str]:
    items = client.get(f"/api/v1/datasets/{ds['id']}/images?limit=100", headers=auth).json()["items"]
    return {i["original_name"]: i["caption"] for i in items}


# --------------------------------------------------------------------------- matching rules (no archive)

def test_match_captions_rules():
    texts = {"a.txt": "same folder", "captions/b.txt": "parallel folder", "notes/c.txt": "only one named c",
             "x/d.txt": "first d", "y/d.txt": "second d", "E.TXT": "case-insensitive"}
    out = match_captions(["a.jpg", "images/b.png", "images/c.webp", "images/d.jpg", "e.png", "f.png"], texts,
                         metadata={})
    assert (out["a.jpg"].caption, out["a.jpg"].status) == ("same folder", "matched")
    assert out["images/b.png"].caption == "parallel folder"
    assert out["images/c.webp"].caption == "only one named c"
    assert (out["images/d.jpg"].caption, out["images/d.jpg"].status) == ("", "ambiguous")
    assert out["e.png"].caption == "case-insensitive"
    assert (out["f.png"].caption, out["f.png"].status) == ("", "missing")


def test_parallel_folder_resolves_what_would_be_ambiguous():
    texts = {"set/captions/d.txt": "the right one", "other/d.txt": "unrelated"}
    assert match_captions(["set/images/d.jpg"], texts, {})["set/images/d.jpg"].caption == "the right one"


def test_metadata_wins_and_resolves_paths_from_its_folder():
    found, errors = parse_metadata(
        '{"file_name": "images/a.jpg", "text": "from metadata"}\n'
        "not json\n"
        '{"image": "b.png", "caption": " spaced "}\n'
        '{"file_name": "c.png"}\n'
        '{"file_name": "../../escape.png", "text": "x"}\n', base_dir="train")
    assert found["train/images/a.jpg"] == "from metadata" and found["train/b.png"] == "spaced"
    assert [e.split(":")[0] for e in errors] == ["line 2", "line 4", "line 5"]
    out = match_captions(["train/images/a.jpg"], {"train/images/a.txt": "txt loses"}, found)
    assert out["train/images/a.jpg"].caption == "from metadata"


@pytest.mark.parametrize("name,expected", [
    ("images/a.png", "images/a.png"), ("./a/./b.png", "a/b.png"), ("a\\b.png", "a/b.png"),
    ("../evil.png", None), ("a/../../evil.png", None), ("/etc/evil.png", None), ("C:/evil.png", None),
])
def test_safe_member_path(name, expected):
    assert safe_member_path(name) == expected


# --------------------------------------------------------------------------- the three archive layouts

def test_zip_with_captions_next_to_images(client, auth, dataset):
    z = _zip({"image_001.jpg": _jpg(), "image_001.txt": "a blue square", "image_002.png": _png(),
              "image_002.txt": "an orange square", "__MACOSX/._image_001.jpg": b"junk", ".DS_Store": b"junk"})
    res = _upload(client, auth, dataset, [("dataset.zip", z)])
    assert res["summary"] == {"images_imported": 2, "captions_matched": 2, "missing_captions": [],
                              "ambiguous_captions": [], "duplicates": [], "invalid": 0}
    assert _captions(client, auth, dataset) == {"image_001.jpg": "a blue square", "image_002.png": "an orange square"}


def test_zip_with_images_and_captions_folders(client, auth, dataset):
    z = _zip({"my_set/images/image_001.jpg": _jpg(), "my_set/images/image_002.png": _png(),
              "my_set/images/image_003.png": _png((10, 200, 10)),
              "my_set/captions/image_001.txt": "first", "my_set/captions/image_002.txt": "second"})
    res = _upload(client, auth, dataset, [("dataset.zip", z)])
    assert res["summary"]["images_imported"] == 3 and res["summary"]["captions_matched"] == 2
    assert res["summary"]["missing_captions"] == ["my_set/images/image_003.png"]
    caps = _captions(client, auth, dataset)
    assert caps["my_set/images/image_001.jpg"] == "first" and caps["my_set/images/image_003.png"] == ""


def test_zip_with_metadata_jsonl(client, auth, dataset):
    meta = "\n".join(json.dumps(r) for r in [{"file_name": "images/a.jpg", "text": "a described photo"},
                                             {"file_name": "images/b.png", "text": "another one"}])
    z = _zip({"images/a.jpg": _jpg(), "images/b.png": _png(), "metadata.jsonl": meta})
    res = _upload(client, auth, dataset, [("dataset.zip", z)])
    assert res["summary"]["captions_matched"] == 2
    assert _captions(client, auth, dataset) == {"images/a.jpg": "a described photo", "images/b.png": "another one"}


# --------------------------------------------------------------------------- problems are reported, not fatal

def test_duplicates_bad_files_and_unsafe_paths_are_reported(client, auth, dataset):
    first = _upload(client, auth, dataset, [("kept.png", _png((1, 2, 3))), ("kept.txt", b"original caption")])
    assert first["summary"]["captions_matched"] == 1
    z = _zip({
        "again.png": _png((1, 2, 3)), "again.txt": "new caption must not replace the old one",  # already there
        "twice_a.png": _png((9, 9, 9)), "twice_b.png": _png((9, 9, 9)),  # the same image twice in the archive
        "broken.jpg": b"not really a jpeg",
        "small.png": _png(size=(64, 64)),
        "notes.pdf": b"%PDF",
        "inner.zip": _zip({"x.png": _png()}),
        "../escape.png": _png((5, 5, 5)),
        "d1/same.png": _png((50, 60, 70)), "d2/same.txt": "one", "d3/same.txt": "two",  # ambiguous
    })
    res = _upload(client, auth, dataset, [("mixed.zip", z)])
    summary = res["summary"]
    assert summary["duplicates"] == ["again.png", "twice_b.png"]
    assert summary["ambiguous_captions"] == ["d1/same.png"]
    assert summary["images_imported"] == 2  # twice_a.png and d1/same.png
    reasons = {r["file_name"]: r["reason"] for r in res["rejected"]}
    assert summary["invalid"] == len(reasons) == 5
    assert "not a valid image" in reasons["mixed.zip/broken.jpg"]
    assert "shortest side" in reasons["mixed.zip/small.png"]
    assert reasons["mixed.zip/notes.pdf"] == "Unsupported file type."
    assert "inside a ZIP" in reasons["mixed.zip/inner.zip"]
    assert "Unsafe path" in next(v for k, v in reasons.items() if "escape" in k)
    assert _captions(client, auth, dataset)["kept.png"] == "original caption"


def test_archive_level_limits(client, auth, dataset, monkeypatch):
    from image_creator.api import datasets as api_datasets
    from image_creator.config import get_settings

    res = _upload(client, auth, dataset, [("fake.zip", b"this is not a zip")])
    assert res["rejected"] == [{"file_name": "fake.zip", "reason": "Not a valid ZIP archive."}]

    s = get_settings()
    monkeypatch.setattr(s, "max_zip_files", 2)
    res = _upload(client, auth, dataset, [("many.zip", _zip({f"{i}.png": _png((i, i, i)) for i in range(3)}))])
    assert "limit is 2" in res["rejected"][0]["reason"] and res["summary"]["images_imported"] == 0
    monkeypatch.setattr(s, "max_zip_files", 10000)

    monkeypatch.setattr(s, "max_zip_extract_mb", 0)  # anything unpacks to more than 0 MB
    res = _upload(client, auth, dataset, [("big.zip", _zip({"a.png": _png()}))])
    assert "unpacks to" in res["rejected"][0]["reason"]
    monkeypatch.setattr(s, "max_zip_extract_mb", 4096)

    monkeypatch.setattr(api_datasets, "disk_free_gb", lambda: 0.0)
    res = _upload(client, auth, dataset, [("ok.zip", _zip({"a.png": _png()}))])
    assert "Not enough free disk space" in res["rejected"][0]["reason"] and res["summary"]["images_imported"] == 0


def test_plain_uploads_still_work_and_report_a_summary(client, auth, dataset):
    res = _upload(client, auth, dataset, [("cat.png", _png()), ("cat.txt", b"a cat"), ("dog.png", _png((0, 0, 9)))])
    assert res["summary"]["images_imported"] == 2 and res["summary"]["captions_matched"] == 1
    assert res["summary"]["missing_captions"] == ["dog.png"]
