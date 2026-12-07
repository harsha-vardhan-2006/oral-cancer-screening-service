"""FastAPI gateway: Firebase frontend -> Render -> Kaggle GPU.

Endpoints
    GET  /health          liveness + readiness (also used by Render)
    GET  /api/config      models, thresholds and limits for the UI
    POST /api/predict     upload an image, receive a job id
    GET  /api/jobs/{id}   poll a job until it is done
"""

from __future__ import annotations

import io
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from config import settings
from jobs import Job, JobError, JobManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("oral-cancer-gateway")

manager = JobManager(settings)
RATE_LOG: dict[str, deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await manager.start()
    logger.info("Gateway ready. Kaggle kernel: %s (ready=%s)", settings.kernel_ref, settings.ready)
    if settings.missing_config:
        logger.warning("Missing configuration: %s", ", ".join(settings.missing_config))
    yield
    await manager.stop()


app = FastAPI(title="Oral Cancer Inference Gateway", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional shared secret. Set API_KEY on Render to switch it on."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(ip: str) -> None:
    window_start = time.time() - 3600
    hits = RATE_LOG[ip]
    while hits and hits[0] < window_start:
        hits.popleft()
    if len(hits) >= settings.rate_limit_per_hour:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit reached ({settings.rate_limit_per_hour} analyses per hour). "
                "This protects the shared GPU quota - please try again later."
            ),
        )
    hits.append(time.time())


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "ready": settings.ready,
        "missing_config": settings.missing_config,
        "kernel": settings.kernel_ref,
        "kernel_url": settings.kernel_url,
        "queue": manager.queue_overview(),
    }


@app.get("/api/config")
def api_config() -> dict:
    return {
        "ready": settings.ready,
        "missing_config": settings.missing_config,
        "models": [
            {"key": "histo", "label": "Histopathology", "threshold": settings.histo_threshold},
            {"key": "smartom", "label": "Clinical photo (SMART-OM)", "threshold": settings.smartom_threshold},
        ],
        "modes": ["both", "histo", "smartom"],
        "max_upload_bytes": settings.max_upload_bytes,
        "estimated_seconds": [60, 240],
        "queue": manager.queue_overview(),
        "kernel_url": settings.kernel_url,
    }


@app.post("/api/predict", dependencies=[Depends(require_api_key)])
def predict(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("both"),
) -> dict:
    if not settings.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "The gateway is not configured yet. Missing: "
                + ", ".join(settings.missing_config)
            ),
        )

    ip = client_ip(request)
    check_rate_limit(ip)

    payload = file.file.read(settings.max_upload_bytes + 1)
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than {settings.max_upload_bytes // 1_000_000} MB.",
        )
    if not payload:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=415, detail="That file is not a readable image.")

    try:
        job, position = manager.submit(payload, mode)
    except JobError as exc:
        raise HTTPException(status_code=429, detail=str(exc))

    logger.info("Job %s queued (mode=%s, %d bytes, ip=%s)", job.id, mode, len(payload), ip)
    return {
        "job_id": job.id,
        "status": job.status,
        "stage": job.stage,
        "queue_position": position,
        "poll_after_seconds": 3,
        "estimated_seconds": [60, 240],
    }


@app.get("/api/jobs/{job_id}", response_model=None)
def get_job(job_id: str) -> dict:
    job: Job | None = manager.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown job id. The gateway may have restarted (free tier sleeps after inactivity).",
        )
    return job.public(settings)


@app.get("/")
def root() -> dict:
    return {
        "service": "oral-cancer-inference-gateway",
        "health": "/health",
        "docs": "/docs",
    }
