"""Write the OpenAPI spec to docs/openapi.json without starting a server.

Usage: python scripts/export_openapi.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

# Use a throwaway data dir so exporting never touches real data.
os.environ.setdefault("IMAGE_CREATOR_DATA_DIR", tempfile.mkdtemp(prefix="ic_openapi_"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_creator.main import create_app  # noqa: E402

out = Path(__file__).resolve().parents[2] / "docs" / "openapi.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(create_app().openapi(), indent=2), encoding="utf-8")
print(f"Wrote {out}")
