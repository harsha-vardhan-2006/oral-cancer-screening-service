"""Environment configuration for the oral-cancer inference gateway.

Everything the Render service needs is read from environment variables so no
secrets are ever committed. See backend/.env.example and the root README.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "").lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- Kaggle identity -------------------------------------------------
    kaggle_username: str
    kaggle_kernel_slug: str
    weights_dataset: str

    # --- Checkpoints inside the weights dataset --------------------------
    histo_weights_file: str
    smartom_weights_file: str

    # --- Decision thresholds (from your validation threshold search) -----
    histo_threshold: float
    smartom_threshold: float
    # The training notebook's SMART-OM pipeline ends with an unsharp mask.
    # Checkpoints trained without that step must have this switched off.
    smartom_unsharp: bool

    # --- Model definition (must match the training notebook) ------------
    img_size: int
    hidden_dim: int
    dropout: float

    # --- Job runner ------------------------------------------------------
    poll_seconds: int
    job_timeout_seconds: int
    accelerator: str
    jobs_dir: str
    max_pending_jobs: int
    rate_limit_per_hour: int

    # --- HTTP surface ----------------------------------------------------
    api_key: str
    allowed_origins: str
    max_upload_bytes: int
    max_notebook_payload_bytes: int

    @property
    def kernel_ref(self) -> str:
        """`owner/kernel-slug` used by every Kaggle API call."""
        return f"{self.kaggle_username}/{self.kaggle_kernel_slug}"

    @property
    def kernel_title(self) -> str:
        """Kaggle links a kernel's title to its slug, so derive it."""
        words = self.kaggle_kernel_slug.replace("-", " ").replace("_", " ").split()
        return " ".join(word.capitalize() for word in words) or "Oral Cancer Inference"

    @property
    def kernel_url(self) -> str:
        return f"https://www.kaggle.com/code/{self.kernel_ref}"

    @property
    def origins(self) -> list[str]:
        raw = [item.strip() for item in self.allowed_origins.split(",") if item.strip()]
        return raw or ["*"]

    @property
    def missing_config(self) -> list[str]:
        """Env vars that must be set before a prediction can be attempted."""
        missing: list[str] = []
        if not self.kaggle_username:
            missing.append("KAGGLE_USERNAME")
        if not (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")):
            missing.append("KAGGLE_KEY (or KAGGLE_API_TOKEN)")
        if not self.weights_dataset:
            missing.append("KAGGLE_WEIGHTS_DATASET")
        return missing

    @property
    def ready(self) -> bool:
        return not self.missing_config


def load_settings() -> Settings:
    default_jobs_dir = os.path.join(tempfile.gettempdir(), "oral-cancer-jobs")
    return Settings(
        kaggle_username=_env("KAGGLE_USERNAME"),
        kaggle_kernel_slug=_env("KAGGLE_KERNEL_SLUG", "oral-cancer-densenet201-inference"),
        weights_dataset=_env("KAGGLE_WEIGHTS_DATASET"),
        histo_weights_file=_env("HISTO_WEIGHTS_FILE", "best_histo_densenet201_no_aug.pth"),
        smartom_weights_file=_env("SMARTOM_WEIGHTS_FILE", "best_smartom_densenet201_no_aug.pth"),
        histo_threshold=_env_float("HISTO_THRESHOLD", 0.5),
        smartom_threshold=_env_float("SMARTOM_THRESHOLD", 0.5),
        smartom_unsharp=_env_bool("SMARTOM_UNSHARP", True),
        img_size=_env_int("IMG_SIZE", 384),
        hidden_dim=_env_int("ADAPTER_HIDDEN_DIM", 512),
        dropout=_env_float("DROPOUT_RATE", 0.30),
        poll_seconds=max(5, _env_int("POLL_SECONDS", 10)),
        job_timeout_seconds=max(120, _env_int("JOB_TIMEOUT_SECONDS", 900)),
        accelerator=_env("KAGGLE_ACCELERATOR"),
        jobs_dir=_env("JOBS_DIR", default_jobs_dir),
        max_pending_jobs=max(1, _env_int("MAX_PENDING_JOBS", 3)),
        rate_limit_per_hour=max(1, _env_int("RATE_LIMIT_PER_HOUR", 12)),
        api_key=_env("API_KEY"),
        allowed_origins=_env("ALLOWED_ORIGINS", "*"),
        max_upload_bytes=max(1_000_000, _env_int("MAX_UPLOAD_BYTES", 8_000_000)),
        # A Kaggle notebook cell is base64 text; keep it well under 1.5 MB.
        max_notebook_payload_bytes=_env_int("MAX_NOTEBOOK_PAYLOAD_BYTES", 1_200_000),
    )


settings = load_settings()
