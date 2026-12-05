"""Minimal external client for the Image_Creator REST API (standard library only).

Credentials come from environment variables, never from the code:
  IMAGE_CREATOR_URL      default http://127.0.0.1:8000
  IMAGE_CREATOR_API_KEY  an Image_Creator key (ic_...), NOT an OpenAI/Anthropic key

Usage:
  python examples/generate.py "a watercolor lighthouse at dawn" --seed 42 --out ./out
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("IMAGE_CREATOR_URL", "http://127.0.0.1:8000").rstrip("/") + "/api/v1"
KEY = os.environ.get("IMAGE_CREATOR_API_KEY", "")
if not BASE.startswith(("http://", "https://")):
    raise SystemExit("IMAGE_CREATOR_URL must start with http:// or https://")


def call(method: str, path: str, body: dict | None = None) -> tuple[int, bytes, str]:
    req = urllib.request.Request(BASE + path, method=method)  # noqa: S310 - scheme checked above
    req.add_header("Authorization", f"Bearer {KEY}")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=30) as r:  # noqa: S310 - scheme checked above
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model", default="demo")
    ap.add_argument("--seed", type=int)
    ap.add_argument("-n", "--num", type=int, default=1)
    ap.add_argument("--size", default="512x512")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    if not KEY:
        print("Set IMAGE_CREATOR_API_KEY first (image-creator keys create --name my-script).", file=sys.stderr)
        return 2
    w, h = (int(x) for x in args.size.lower().split("x"))

    status, raw, _ = call("POST", "/images", {
        "prompt": args.prompt, "model_id": args.model, "seed": args.seed, "num_images": args.num,
        "width": w, "height": h,
    })
    job = json.loads(raw)
    if status != 202:
        print(f"Error {status}: {job['error']['code']}: {job['error']['message']}", file=sys.stderr)
        return 1
    for note in job.get("notes", []):
        print(f"note: {note}")

    while job["status"] in ("queued", "running"):
        time.sleep(1)
        job = json.loads(call("GET", f"/jobs/{job['id']}")[1])
        print(f"\r{job['status']:<9} {job['progress'] * 100:5.1f}%  {job.get('message') or ''}"[:100], end="")
    print()
    if job["status"] != "completed":
        print(f"Job {job['status']}: {job.get('error_code')}: {job.get('error')}", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for image_id in job["result"]["image_ids"]:
        _, png, _ = call("GET", f"/images/{image_id}/file")
        (out / f"{image_id}.png").write_bytes(png)
        print(f"saved {out / f'{image_id}.png'}")
    if job["simulated"]:
        print("NOTE: the worker is in demo mode; these images are simulated, not real model output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
