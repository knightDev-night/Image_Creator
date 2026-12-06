"""Command-line admin tool.

  image-creator init-db          # create or migrate the database
  image-creator keys create --name my-script
  image-creator keys list
  image-creator keys revoke <key_id|prefix>
  image-creator keys local       # print the launcher's browser key (created on first use)
  image-creator hardware
  image-creator models list
  image-creator models download sd15 [--yes]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from sqlalchemy import select

from .config import get_settings
from .db import current_revision, get_sessionmaker, init_db
from .hardware import detect_hardware
from .orm import ApiKey
from .registry import MODELS, is_installed, model_dir, readiness
from .security import create_api_key, revoke_api_key, verify_api_key
from .storage import disk_free_gb

LAUNCHER_KEY_NAME = "launcher (this computer)"


def local_key_file() -> Path:
    return get_settings().data_dir / ".launcher_key"


def ensure_local_key() -> str:
    """Return the launcher's own key, creating (or replacing a revoked) one if needed.

    The plaintext is kept in data/.launcher_key so the one-click launcher can sign the browser in on every
    start. That file is as sensitive as the database next to it: anyone who can read data/ can use the app.
    """
    path = local_key_file()
    with get_sessionmaker()() as s:
        if path.is_file():
            existing = path.read_text(encoding="utf-8").strip()
            if verify_api_key(s, existing) is not None:
                return existing
        _, plaintext = create_api_key(s, LAUNCHER_KEY_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(plaintext, encoding="utf-8")
    os.replace(tmp, path)
    return plaintext


def _keys(args: argparse.Namespace) -> int:
    init_db()
    if args.keys_cmd == "local":
        print(ensure_local_key())
        return 0
    with get_sessionmaker()() as s:
        if args.keys_cmd == "create":
            key, plaintext = create_api_key(s, args.name)
            print(f"Created API key {key.id} ({key.name}).")
            print("Copy it now; it is stored only as a hash and cannot be shown again:\n")
            print(f"  {plaintext}\n")
            print("Use it as:  Authorization: Bearer <key>   (e.g. set IMAGE_CREATOR_API_KEY in your tool's env)")
        elif args.keys_cmd == "list":
            rows = s.scalars(select(ApiKey).order_by(ApiKey.created_at)).all()
            if not rows:
                print("No API keys. Create one with: image-creator keys create --name <name>")
            for k in rows:
                state = f"revoked {k.revoked_at:%Y-%m-%d}" if k.revoked_at else "active"
                used = f"{k.last_used_at:%Y-%m-%d %H:%M}" if k.last_used_at else "never"
                print(f"{k.id}  {k.prefix}…  {k.name:<24} {state:<20} last used: {used}")
        elif args.keys_cmd == "revoke":
            k = revoke_api_key(s, args.key)
            if k is None:
                print("No such key.", file=sys.stderr)
                return 1
            print(f"Revoked {k.id} ({k.name}).")
    return 0


def _models(args: argparse.Namespace) -> int:
    hw = detect_hardware(use_torch=True)
    if args.models_cmd == "list":
        for spec in MODELS.values():
            ok, _, msg = readiness(spec.id, "inference", hw)
            print(f"{spec.id:<6} {spec.name:<45} installed={is_installed(spec.id)!s:<5} "
                  f"ready={ok!s:<5} download≈{spec.download_gb} GB  infer≥{spec.min_vram_inference_gb} GB VRAM  "
                  f"train≥{spec.min_vram_training_gb} GB VRAM")
            if msg:
                print(f"       {msg}")
        return 0

    spec = MODELS.get(args.model_id)
    if spec is None or spec.hf_repo is None:
        print(f"Unknown or non-downloadable model: {args.model_id}", file=sys.stderr)
        return 2
    target = model_dir(spec.id)
    if is_installed(spec.id):
        from .model_install import install

        install(spec)  # no network: only the local finishing steps, in case this version added some
        print(f"{spec.name} is already installed in {target}. Nothing to download.")
        return 0
    free = disk_free_gb()
    vram = hw.best_vram_gb
    print(f"Model:      {spec.name}  ({spec.hf_repo}, variant={spec.hf_variant})")
    if spec.license:
        print(f"License:    {spec.license}  (see docs/MODELS.md)")
    if spec.vae_repo:
        print(f"VAE:        {spec.vae_repo[0]}")
    print(f"Download:   ~{spec.download_gb} GB  ->  {target}")
    print(f"Disk free:  {free:.1f} GB")
    print(f"GPU VRAM:   {vram:g} GB (inference needs ~{spec.min_vram_inference_gb} GB, "
          f"training ~{spec.min_vram_training_gb} GB)")
    print(f"Notes:      {spec.notes}")
    if free < spec.download_gb + get_settings().min_free_disk_gb:
        print("Not enough free disk space.", file=sys.stderr)
        return 3
    if vram and vram < spec.min_vram_inference_gb:
        print("WARNING: this GPU is below the inference memory estimate.")
    if not args.yes:
        answer = input("Proceed with download? Review the model license on Hugging Face first. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("huggingface_hub is not installed. Run: pip install -e \".[ml]\"", file=sys.stderr)
        return 4
    from .model_install import install

    install(spec)
    print(f"Done. Installed={is_installed(spec.id)}. Set IMAGE_CREATOR_RUNTIME=diffusers and restart the worker.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="image-creator", description="Image_Creator admin CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Create or upgrade the database schema (migrations) and data directories")
    sub.add_parser("hardware", help="Show detected GPU / ML dependencies")

    keys = sub.add_parser("keys", help="Manage Image_Creator API keys")
    ksub = keys.add_subparsers(dest="keys_cmd", required=True)
    kc = ksub.add_parser("create")
    kc.add_argument("--name", required=True)
    ksub.add_parser("list")
    ksub.add_parser("local", help="Print the key the launcher uses to sign the browser in (created on first use)")
    kr = ksub.add_parser("revoke")
    kr.add_argument("key", help="Key id (key_...) or displayed prefix")

    models = sub.add_parser("models", help="Model registry")
    msub = models.add_subparsers(dest="models_cmd", required=True)
    msub.add_parser("list")
    md = msub.add_parser("download")
    md.add_argument("model_id", choices=[m for m, s in MODELS.items() if s.hf_repo])
    md.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")

    args = parser.parse_args(argv)
    if args.cmd == "init-db":
        init_db()
        s = get_settings()
        print(f"Database ready: {s.db_url} (schema revision {current_revision()})")
        print(f"Data directory: {s.data_dir}")
        return 0
    if args.cmd == "hardware":
        print(json.dumps(detect_hardware(use_torch=True).to_dict(), indent=2))
        return 0
    if args.cmd == "keys":
        return _keys(args)
    if args.cmd == "models":
        return _models(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
