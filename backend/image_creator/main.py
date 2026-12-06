"""FastAPI application factory. Run: uvicorn image_creator.main:app"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import adapters, datasets, images, jobs, system, training
from .config import PROJECT_ROOT, get_settings
from .db import init_db
from .errors import APIError, install_error_handlers
from .logging_setup import configure_logging

log = logging.getLogger("image_creator.api")

DESCRIPTION = """
Local-first image generation and LoRA training.

**Authentication.** Every endpoint except `/health` and `/policy` requires an Image_Creator API key:
`Authorization: Bearer <IMAGE_CREATOR_API_KEY>`. Create keys with `image-creator keys create --name my-tool`.
These keys are unrelated to OpenAI or Anthropic API keys.

**Jobs.** Generation and training never block the request. `POST /images` and `POST /training-runs` return a
job (HTTP 202); poll `GET /jobs/{job_id}` until `status` is `completed`, `failed` or `cancelled`.

**Simulated output.** When the worker runs in demo mode, `simulated` is `true` on jobs, images and adapters,
and images carry a visible "SIMULATED" stamp. Simulated results are not real model inference.

**Errors** use `{"error": {"code", "message", "details"}}`.
"""

TAGS = [
    {"name": "system", "description": "Health, model registry, content policy"},
    {"name": "images", "description": "Image generation"},
    {"name": "jobs", "description": "Asynchronous job status and cancellation"},
    {"name": "datasets", "description": "Training datasets (training projects)"},
    {"name": "training", "description": "LoRA training runs"},
    {"name": "adapters", "description": "Trained LoRA adapters"},
]


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()

    app = FastAPI(
        title="Image_Creator API",
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=TAGS,
        openapi_url="/api/v1/openapi.json",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )
    install_error_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )

    # Whole-request cap for uploads (per-file caps are enforced again while reading).
    max_body = max(settings.max_upload_mb * 50, settings.max_zip_mb + 10) * 1024 * 1024

    @app.middleware("http")
    async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_body:
            return JSONResponse(
                {"error": {"code": "payload_too_large", "message": "Request body too large.", "details": None}},
                status_code=413,
            )
        start = time.perf_counter()
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        # Log method/path/status only: no query strings, bodies, prompts or headers.
        log.info("request", extra={"method": request.method, "path": request.url.path,
                                   "status": response.status_code,
                                   "ms": round((time.perf_counter() - start) * 1000, 1)})
        return response

    v1 = APIRouter(prefix="/api/v1")
    for r in (system, images, jobs, datasets, training, adapters):
        v1.include_router(r.router)
    app.include_router(v1)

    # Serve the built frontend (frontend/dist) if present, so one process can host everything.
    dist = PROJECT_ROOT / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise APIError(404, "not_found", "Unknown API route.")
            candidate = (dist / full_path).resolve()
            if full_path and dist.resolve() in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
