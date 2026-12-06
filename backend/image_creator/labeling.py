"""Synthetic-image labeling: visible stamps and embedded PNG metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _badge(img: Image.Image, text: str, corner: str, fill: tuple[int, int, int, int]) -> None:
    w, h = img.size
    size = max(12, min(w, h) // 30)
    font = _font(size)
    draw = ImageDraw.Draw(img, "RGBA")
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tw, th = right - left, bottom - top
    pad = size // 2
    margin = size // 2
    x = margin if "left" in corner else w - tw - 2 * pad - margin
    y = margin if "top" in corner else h - th - 2 * pad - margin
    draw.rounded_rectangle((x, y, x + tw + 2 * pad, y + th + 2 * pad), radius=pad, fill=fill)
    draw.text((x + pad - left, y + pad - top), text, font=font, fill=(255, 255, 255, 255))


def _diagonal_band(img: Image.Image, text: str) -> None:
    """Large diagonal stamp used for fictional document props (hard to crop out)."""
    w, h = img.size
    overlay = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    size = max(18, min(w, h) // 9)
    font = _font(size)
    draw = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    cx, cy = w, h
    pad = size // 3
    draw.rectangle((cx - tw // 2 - pad, cy - th // 2 - pad, cx + tw // 2 + pad, cy + th // 2 + pad),
                   fill=(200, 20, 20, 150))
    draw.text((cx - tw // 2 - x0, cy - th // 2 - y0), text, font=font, fill=(255, 255, 255, 230))
    overlay = overlay.rotate(30, resample=Image.Resampling.BICUBIC)
    overlay = overlay.crop((w // 2, h // 2, w // 2 + w, h // 2 + h))
    img.alpha_composite(overlay)


def apply_labels(img: Image.Image, *, simulated: bool, visible_label: bool, stamp_text: str | None) -> Image.Image:
    out = img.convert("RGBA")
    if simulated:
        # Always on, not optional: demo output must never pass as real inference.
        _badge(out, "SIMULATED - DEMO MODE", "top-left", (180, 90, 0, 220))
    if visible_label:
        _badge(out, "AI-GENERATED", "bottom-right", (20, 20, 20, 190))
    if stamp_text:  # from a "stamp" rule in the policy file
        _diagonal_band(out, stamp_text)
        _badge(out, stamp_text, "bottom-left", (200, 20, 20, 220))
    return out.convert("RGB")


def save_png_with_metadata(img: Image.Image, path: Path, meta: dict[str, Any], *, write_metadata: bool) -> None:
    """Save as PNG. With write_metadata (policy file: images.metadata_label) the file carries the
    synthetic / ai_generated labels and the generation details; without it, it is a plain PNG."""
    info = PngInfo()
    if write_metadata:
        info.add_text("Software", "Image_Creator")
        info.add_text("synthetic", "true")
        info.add_text("ai_generated", "true")
        info.add_text("image_creator", json.dumps(meta, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    img.save(tmp, format="PNG", pnginfo=info)
    tmp.replace(path)
