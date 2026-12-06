"""The worker process: claims jobs from the database queue and runs them on the local GPU/CPU.

It runs separately from the HTTP server so long inference/training never blocks requests, and a crash
in model code cannot take the API down. Run: ``python -m image_creator.worker``.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select, update

from ..config import get_settings
from ..db import init_db, session_scope
from ..hardware import detect_hardware
from ..labeling import apply_labels, save_png_with_metadata
from ..logging_setup import configure_logging
from ..orm import Adapter, Checkpoint, Dataset, GeneratedImage, Job, TrainingRun, WorkerHeartbeat, new_id
from ..policy import load_policy
from ..providers import get_generator, get_trainer
from ..providers.base import (
    GenerationRequest,
    ImageGenerator,
    JobCancelled,
    ProviderError,
    TrainingCallbacks,
    TrainingImage,
    TrainingRequest,
)
from ..registry import MODELS
from ..services.jobs import claim_next_job
from ..storage import (
    adapter_path,
    dataset_image_path,
    dir_size_bytes,
    image_path,
    run_log_path,
    safe_join,
)

log = logging.getLogger("image_creator.worker")


class ProgressReporter:
    """Writes progress to the DB (throttled) and turns a cancel request into JobCancelled."""

    def __init__(self, job_id: str, min_interval: float = 0.5) -> None:
        self.job_id = job_id
        self.min_interval = min_interval
        self._last = 0.0

    def __call__(self, fraction: float, message: str) -> None:
        now = time.monotonic()
        if now - self._last < self.min_interval and fraction < 1.0:
            return
        self._last = now
        with session_scope() as s:
            s.execute(update(Job).where(Job.id == self.job_id)
                      .values(progress=max(0.0, min(1.0, fraction)), message=message[:500]))
            cancel = s.scalar(select(Job.cancel_requested).where(Job.id == self.job_id))
        if cancel:
            raise JobCancelled()


class Worker:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.worker_id = f"{socket.gethostname()}-{os.getpid()}"
        self.runtime = self.settings.runtime
        self.hardware = detect_hardware(use_torch=self.runtime == "diffusers")
        self.device = self._device_label()
        self.current_job_id: str | None = None
        self._stop = threading.Event()
        self._generators: dict[str, ImageGenerator] = {}

    def _device_label(self) -> str:
        if self.runtime == "demo":
            return "cpu (demo)"
        if self.hardware.cuda_available and self.hardware.gpus:
            g = self.hardware.gpus[0]
            return f"cuda: {g.name} ({g.total_vram_gb:g} GB)"
        return "cpu"

    # ------------------------------------------------------------------ lifecycle
    def run(self) -> None:
        init_db()
        self._recover_orphans()
        self._beat()
        hb = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb.start()
        log.info("worker started", extra={"worker_id": self.worker_id, "runtime": self.runtime,
                                          "device": self.device})
        while not self._stop.is_set():
            try:
                with session_scope() as s:
                    job = claim_next_job(s, self.worker_id)
                    job_id, kind = (job.id, job.kind) if job else (None, None)
                if job_id is None:
                    self._stop.wait(self.settings.worker_poll_seconds)
                    continue
                self._run_job(job_id, kind or "")
            except Exception:  # noqa: BLE001 - the loop must survive anything
                log.exception("worker loop error")
                self._stop.wait(2)
        log.info("worker stopped", extra={"worker_id": self.worker_id})

    def stop(self, *_: Any) -> None:
        self._stop.set()

    def _heartbeat_loop(self) -> None:
        n = 0
        while not self._stop.wait(3):
            n += 1
            try:
                self._beat()
                if n % 10 == 0:
                    self._recover_orphans()
            except Exception:  # noqa: BLE001
                log.exception("heartbeat failed")

    def _beat(self) -> None:
        with session_scope() as s:
            hb = s.get(WorkerHeartbeat, self.worker_id)
            if hb is None:
                hb = WorkerHeartbeat(worker_id=self.worker_id, runtime=self.runtime, device=self.device,
                                     info={"hardware": self.hardware.to_dict()})
                s.add(hb)
            hb.last_seen_at = datetime.now(UTC)
            hb.current_job_id = self.current_job_id

    def _recover_orphans(self) -> None:
        """Jobs left 'running' by a worker whose heartbeat went stale are marked failed (not silently retried)."""
        cutoff = datetime.now(UTC) - timedelta(seconds=self.settings.worker_heartbeat_timeout_seconds)
        with session_scope() as s:
            rows = s.scalars(select(Job).where(Job.status == "running")).all()
            n = 0
            for j in rows:
                if j.worker_id == self.worker_id:
                    continue
                hb = s.get(WorkerHeartbeat, j.worker_id) if j.worker_id else None
                if hb is None or hb.last_seen_at < cutoff:
                    j.status = "failed"
                    j.error_code = "worker_interrupted"
                    j.error = "The worker stopped while this job was running. Submit it again."
                    j.message = "Failed"
                    j.finished_at = datetime.now(UTC)
                    n += 1
            if n:
                log.warning("marked interrupted jobs as failed", extra={"count": n})

    # ------------------------------------------------------------------ dispatch
    def _run_job(self, job_id: str, kind: str) -> None:
        self.current_job_id = job_id
        self._beat()
        log.info("job started", extra={"job_id": job_id, "kind": kind})
        status, code, error, result = "completed", None, None, None
        try:
            if kind == "generate":
                result = self._generate(job_id)
            elif kind == "train":
                result = self._train(job_id)
            else:
                raise ProviderError("unknown_job_kind", f"Unknown job kind '{kind}'.")
        except JobCancelled:
            status = "cancelled"
        except ProviderError as e:
            status, code, error = "failed", e.code, e.message
        except Exception as e:  # noqa: BLE001
            log.exception("job crashed", extra={"job_id": job_id})
            status, code, error = "failed", "internal_error", f"{type(e).__name__}: worker error (see worker log)."
        finally:
            self.current_job_id = None
        with session_scope() as s:
            job = s.get(Job, job_id)
            if job is not None:
                job.status = status
                job.error_code, job.error = code, error
                job.finished_at = datetime.now(UTC)
                if status == "completed":
                    job.progress, job.message = 1.0, "Completed"
                    job.result = result
                elif status == "cancelled":
                    job.message = "Cancelled"
                    job.result = result
                else:
                    job.message = "Failed"
        log.info("job finished", extra={"job_id": job_id, "status": status, "error_code": code})

    # ------------------------------------------------------------------ generation
    def _generator(self, family: str) -> ImageGenerator:
        if family not in self._generators:
            self._generators[family] = get_generator(family, self.settings.device)
        return self._generators[family]

    def _generate(self, job_id: str) -> dict[str, Any]:
        with session_scope() as s:
            job = s.get(Job, job_id)
            assert job is not None
            p = dict(job.params)
        spec = MODELS.get(p["model_id"])
        if spec is None:
            raise ProviderError("unknown_model", "Model no longer registered.")
        if spec.family != "demo" and self.runtime == "demo":
            raise ProviderError("runtime_demo", "Worker is in demo mode; real models are unavailable.")
        adapter_dir = adapter_path(p["adapter_rel_path"]) if p.get("adapter_rel_path") else None
        req = GenerationRequest(
            model_id=spec.id, prompt=p["prompt"], negative_prompt=p.get("negative_prompt"),
            width=p["width"], height=p["height"], num_images=p["num_images"], seed=p["seed"], steps=p["steps"],
            guidance_scale=p["guidance_scale"], sampler=p["sampler"], adapter_path=adapter_dir,
            adapter_scale=p.get("adapter_scale", 0.8),
        )
        gen = self._generator(spec.family)
        progress = ProgressReporter(job_id)
        progress(0.0, "Loading model" if not gen.simulated else "Rendering (simulated)")
        outputs = gen.generate(req, progress)

        ids: list[str] = []
        with session_scope() as s:
            for out in outputs:
                img_id = new_id("img")
                file_name = f"{img_id}.png"
                labeled = apply_labels(out.image, simulated=gen.simulated, visible_label=p["visible_label"],
                                       stamp_text=p.get("stamp_text"))
                save_png_with_metadata(labeled, image_path(file_name), {
                    "image_id": img_id, "job_id": job_id, "model_id": spec.id, "seed": out.seed,
                    "steps": req.steps, "guidance_scale": req.guidance_scale, "sampler": req.sampler,
                    "width": req.width, "height": req.height, "adapter_id": p.get("adapter_id"),
                    "simulated": gen.simulated, "synthetic": True, "fictional_prop": p.get("prop_label", False),
                }, write_metadata=load_policy().images.metadata_label)
                s.add(GeneratedImage(
                    id=img_id, job_id=job_id, file_name=file_name, prompt=req.prompt,
                    negative_prompt=req.negative_prompt, model_id=spec.id, adapter_id=p.get("adapter_id"),
                    adapter_scale=req.adapter_scale if p.get("adapter_id") else None, seed=out.seed,
                    width=req.width, height=req.height, steps=req.steps, guidance_scale=req.guidance_scale,
                    sampler=req.sampler, simulated=gen.simulated, visible_label=p["visible_label"],
                    prop_label=p.get("prop_label", False),
                ))
                ids.append(img_id)
        return {"image_ids": ids, "seed": p["seed"]}

    # ------------------------------------------------------------------ training
    def _train(self, job_id: str) -> dict[str, Any]:
        with session_scope() as s:
            run = s.scalar(select(TrainingRun).where(TrainingRun.job_id == job_id))
            if run is None:
                raise ProviderError("run_missing", "Training run record not found.")
            ds = s.get(Dataset, run.dataset_id)
            if ds is None:
                raise ProviderError("dataset_missing", "Dataset not found.")
            run_id, base_model_id, cfg, adapter_name = run.id, run.base_model_id, dict(run.config), run.adapter_name
            trigger = (ds.trigger_word or "").strip()
            images = [
                TrainingImage(
                    path=dataset_image_path(ds.id, i.file_name),
                    caption=", ".join(x for x in (trigger, i.caption.strip()) if x) or "a photo",
                )
                for i in ds.images
            ]
        spec = MODELS[base_model_id]
        if spec.family != "demo" and self.runtime == "demo":
            raise ProviderError("runtime_demo", "Worker is in demo mode; real training is unavailable.")
        missing = [im for im in images if not im.path.is_file()]
        if missing:
            raise ProviderError("dataset_files_missing", f"{len(missing)} dataset image(s) are missing on disk.")

        s_ = self.settings
        ckpt_dir = safe_join(s_.checkpoints_dir, run_id)
        out_dir = safe_join(s_.adapters_dir, run_id)
        base_dir = s_.base_models_dir.resolve()
        for d in (ckpt_dir, out_dir):
            # Output must never overlap the base-model directory.
            if base_dir == d or base_dir in d.parents or d in base_dir.parents:
                raise ProviderError("unsafe_output_path", "Output path overlaps base model storage.")
            if d.exists() and any(d.iterdir()):
                raise ProviderError("output_exists", "Output directory already exists and is not empty.")
            d.mkdir(parents=True, exist_ok=True)

        log_path = run_log_path(run_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_lock = threading.Lock()

        def write_log(line: str) -> None:
            stamp = datetime.now(UTC).strftime("%H:%M:%S")
            with log_lock, log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {line}\n")

        def on_checkpoint(step: int, path: Path, loss: float | None) -> None:
            with session_scope() as s:
                s.add(Checkpoint(run_id=run_id, step=step, rel_path=path.relative_to(s_.checkpoints_dir).as_posix(),
                                 size_bytes=dir_size_bytes(path), loss=loss))

        # Free inference VRAM before training.
        for g in self._generators.values():
            g.unload()

        req = TrainingRequest(
            base_model_id=base_model_id, images=images, resolution=cfg["resolution"], rank=cfg["rank"],
            alpha=cfg["alpha"], learning_rate=cfg["learning_rate"], max_train_steps=cfg["max_train_steps"],
            batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            checkpoint_every=cfg["checkpoint_every"], seed=cfg["seed"], mixed_precision=cfg["mixed_precision"],
            gradient_checkpointing=cfg["gradient_checkpointing"], checkpoints_dir=ckpt_dir, adapter_out_dir=out_dir,
        )
        trainer = get_trainer(spec.family, s_.device)
        write_log(f"Run {run_id}: base model '{spec.name}' (read-only), {len(images)} images, device {self.device}.")
        write_log(f"Checkpoints -> {ckpt_dir.relative_to(s_.data_dir).as_posix()} ; "
                  f"adapter -> {out_dir.relative_to(s_.data_dir).as_posix()}")
        progress = ProgressReporter(job_id, min_interval=1.0)
        try:
            result = trainer.train(req, TrainingCallbacks(progress=progress, log=write_log, checkpoint=on_checkpoint))
        except JobCancelled:
            write_log("Cancelled by user. Checkpoints written so far were kept; no final adapter was created.")
            raise
        except ProviderError as e:
            write_log(f"ERROR [{e.code}] {e.message}")
            raise
        except Exception as e:
            write_log(f"ERROR {type(e).__name__}: {e}")
            raise

        with session_scope() as s:
            adapter = Adapter(
                name=adapter_name, base_model_id=base_model_id,
                rel_path=result.adapter_dir.relative_to(s_.adapters_dir).as_posix(), run_id=run_id,
                trigger_word=trigger or None, rank=cfg["rank"], size_bytes=dir_size_bytes(result.adapter_dir),
                simulated=trainer.simulated, is_active=False,
            )
            s.add(adapter)
            s.flush()
            run = s.get(TrainingRun, run_id)
            assert run is not None
            run.adapter_id = adapter.id
            adapter_id = adapter.id
        write_log(f"Done. Adapter {adapter_id} saved ({'SIMULATED' if trainer.simulated else 'real weights'}). "
                  "Activate it on the Training page to use it for generation.")
        return {"run_id": run_id, "adapter_id": adapter_id, "final_loss": result.final_loss, "steps": result.steps}


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    worker = Worker()
    signal.signal(signal.SIGINT, worker.stop)
    signal.signal(signal.SIGTERM, worker.stop)
    worker.run()
