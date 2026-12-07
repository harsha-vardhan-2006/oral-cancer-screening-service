"""Minimal `.env` loader so the helper scripts work without extra packages."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ENV = Path(__file__).resolve().parent.parent / "backend" / ".env"


def load_env(path: Path = BACKEND_ENV) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def kaggle_client():
    load_env()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def username(api) -> str:
    value = os.environ.get("KAGGLE_USERNAME")
    if value:
        return value
    try:
        return api.get_config_value("username") or ""
    except Exception:
        return ""
