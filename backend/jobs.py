"""Job queue: one Kaggle GPU run at a time, reported back to the browser.

The queue exists for two reasons:
  * Kaggle gives each notebook one run at a time, so overlapping pushes would
    fail, and
  * GPU quota is the scarce resource the user wants to protect.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import kaggle_runner as runner
from config import Settings
from kernel_builder import write_kernel_dir

# Stage -> human label shown by the frontend progress timeline.
STAGE_LABELS = {
    "queued": "Waiting for the GPU slot",
    "preparing": "Packaging the request",
    "pushing": "Uploading to Kaggle",
    "kaggle_queued": "Kaggle is queueing the run",
    "gpu_running": "GPU inference running",
    "collecting": "Downloading results",
    "done": "Finished",
    "error": "Failed",
}

VALID_MODES = {"both", "histo", "smartom"}
MAX_KEPT_JOBS = 200


class JobError(RuntimeError):
    """Failure that should be shown to the user as-is."""


@dataclass
class Job:
    mode: str
    image_bytes: bytes
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"  # queued | running | done | error
    stage: str = "queued"
    message: str = ""
    error: str = ""
    result: dict[str, Any] | None = None
    kernel_version: int | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def set_stage(self, stage: str, message: str = "") -> None:
        self.stage = stage
        self.message = message
        self.updated_at = time.time()

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at or time.time()
        return round(end - self.created_at, 1)

    def public(self, settings: Settings, queue_position: int | None = None) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "stage_label": STAGE_LABELS.get(self.stage, self.stage),
            "message": self.message,
            "mode": self.mode,
            "elapsed_seconds": self.elapsed_seconds,
            "queue_position": queue_position,
            "kernel_version": self.kernel_version,
            "kaggle_url": settings.kernel_url,
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.jobs: dict[str, Job] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=settings.max_pending_jobs)
        self._worker: asyncio.Task | None = None

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        Path(self.settings.jobs_dir).mkdir(parents=True, exist_ok=True)
        self._worker = asyncio.create_task(self._run_forever(), name="kaggle-job-worker")

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except (asyncio.CancelledError, Exception):
                pass
            self._worker = None

    # -- API --------------------------------------------------------------
    def submit(self, image_bytes: bytes, mode: str) -> tuple[Job, int]:
        if mode not in VALID_MODES:
            raise JobError(f"Unsupported mode '{mode}'. Use one of: {', '.join(sorted(VALID_MODES))}.")
        job = Job(mode=mode, image_bytes=image_bytes)
        try:
            self.queue.put_nowait(job.id)
        except asyncio.QueueFull:
            raise JobError(
                "The GPU queue is full right now. Please wait for the running "
                "analyses to finish and try again."
            )
        self.jobs[job.id] = job
        self._prune()
        return job, self.queue.qsize()

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def queue_overview(self) -> dict:
        running = sum(1 for job in self.jobs.values() if job.status == "running")
        queued = sum(1 for job in self.jobs.values() if job.status == "queued")
        return {"running": running, "queued": queued, "capacity": self.settings.max_pending_jobs}

    def _prune(self) -> None:
        if len(self.jobs) <= MAX_KEPT_JOBS:
            return
        finished = sorted(
            (job for job in self.jobs.values() if job.status in {"done", "error"}),
            key=lambda job: job.created_at,
        )
        for job in finished[: len(self.jobs) - MAX_KEPT_JOBS]:
            self.jobs.pop(job.id, None)

    # -- worker -----------------------------------------------------------
    async def _run_forever(self) -> None:
        while True:
            job_id = await self.queue.get()
            job = self.jobs.get(job_id)
            try:
                if job is not None:
                    await self._execute(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never let the worker die
                if job is not None:
                    self._fail(job, f"Unexpected gateway error: {exc}")
            finally:
                self.queue.task_done()

    async def _execute(self, job: Job) -> None:
        settings = self.settings
        job.status = "running"
        job.started_at = time.time()
        job.set_stage("preparing", "Preparing the image and kernel metadata")

        job_dir = Path(settings.jobs_dir) / job.id
        try:
            kernel_dir = await asyncio.to_thread(
                write_kernel_dir, job_dir / "kernel", job.image_bytes, settings, job.mode
            )
        except ValueError as exc:
            self._fail(job, str(exc))
            return

        try:
            job.set_stage("pushing", "Uploading the request to your Kaggle account")
            await asyncio.to_thread(runner.wait_until_idle, settings.kernel_ref, 180)
            push_info = await asyncio.to_thread(
                runner.push_kernel, kernel_dir, settings.accelerator, 0
            )
            job.kernel_version = push_info.get("version")
            job.updated_at = time.time()

            await self._wait_for_kernel(job)
            if job.status == "error":
                return

            job.set_stage("collecting", "Downloading the prediction")
            result = await asyncio.to_thread(
                runner.collect_result, settings.kernel_ref, job_dir / "output"
            )
        except runner.KaggleError as exc:
            self._fail(job, str(exc))
            return
        except Exception as exc:
            self._fail(job, f"Gateway error while talking to Kaggle: {exc}")
            return

        if not result.get("ok"):
            detail = result.get("error") or "The Kaggle run returned no prediction."
            trace = result.get("traceback")
            self._fail(job, f"{detail}\n\n{trace}" if trace else str(detail))
            return

        job.result = result
        job.status = "done"
        job.finished_at = time.time()
        job.set_stage("done", "Prediction ready")

    async def _wait_for_kernel(self, job: Job) -> None:
        settings = self.settings
        deadline = time.time() + settings.job_timeout_seconds
        while time.time() < deadline:
            status, failure_message = await asyncio.to_thread(
                runner.kernel_status, settings.kernel_ref
            )
            if status == "complete":
                return
            if status == "error":
                self._fail(job, f"Kaggle reported the run failed. {failure_message}".strip())
                return
            if status == "running":
                job.set_stage("gpu_running", "A GPU is running the model - this takes 1-4 minutes")
            else:
                job.set_stage(
                    "kaggle_queued",
                    "Queued on Kaggle. GPU sessions often take a couple of minutes to start",
                )
            job.updated_at = time.time()
            await asyncio.sleep(settings.poll_seconds)

        self._fail(
            job,
            "Timed out waiting for Kaggle. The run may still finish - open "
            f"{settings.kernel_url} to check.",
        )

    def _fail(self, job: Job, message: str) -> None:
        job.status = "error"
        job.error = message
        job.finished_at = time.time()
        job.set_stage("error", "The analysis could not be completed")
