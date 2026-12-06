"""Build the downloadable release zip: the app, the built web page and the one-click launcher.

    cd frontend && npm ci && npm run build && cd ..
    python scripts/make_release.py --version v0.2.0        # -> release/Image_Creator-v0.2.0-windows.zip

Only files tracked by git are packed (so .env, data/, .venv/ and caches can never leak into a release), plus
frontend/dist. Tests, CI config and frontend sources are left out. Model weights are not included: the
launcher downloads them on first start, after showing the hardware check and the license.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDE_PREFIXES = (
    "Start Image Creator.bat",
    "scripts/start.ps1",
    "README.md",
    ".env.example",
    "policy.json",
    "docs/",
    "examples/",
    "backend/pyproject.toml",
    "backend/alembic.ini",
    "backend/image_creator/",
)
REQUIRED = ("Start Image Creator.bat", "scripts/start.ps1", "policy.json", "backend/pyproject.toml", "frontend/dist/index.html")
# Windows tools expect CRLF in these; git may have checked them out with LF on Linux runners.
CRLF_SUFFIXES = (".bat", ".cmd", ".ps1")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def release_files() -> list[str]:
    files = [f for f in tracked_files() if f.startswith(INCLUDE_PREFIXES) and "__pycache__" not in f]
    dist = ROOT / "frontend" / "dist"
    files += sorted(p.relative_to(ROOT).as_posix() for p in dist.rglob("*") if p.is_file())
    missing = [r for r in REQUIRED if r not in files]
    if missing:
        hint = " (run: cd frontend && npm ci && npm run build)" if "frontend/dist/index.html" in missing else ""
        raise SystemExit(f"Missing from the release: {', '.join(missing)}{hint}")
    return files


def build(version: str, out_dir: Path) -> Path:
    if not version.startswith("v") or any(c in version for c in "/\\ "):
        raise SystemExit("Version must look like v1.2.3")
    folder = f"Image_Creator-{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{folder}-windows.zip"
    files = release_files()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            data = (ROOT / rel).read_bytes()
            if rel.endswith(CRLF_SUFFIXES):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            zf.writestr(f"{folder}/{rel}", data)
        zf.writestr(f"{folder}/VERSION", version + "\n")
    print(f"{target}  ({len(files)} files, {target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="Release tag, e.g. v0.2.0")
    parser.add_argument("--out", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    build(args.version, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
