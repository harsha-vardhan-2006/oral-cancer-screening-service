"""Builds the throwaway Kaggle notebook that runs one prediction on the GPU.

Why a notebook per request: Kaggle only exposes GPUs to kernels/notebooks. By
pushing a kernel version per upload and embedding the image as base64 in a
cell, we avoid a dataset upload per request (which would take minutes) and the
GPU is only ever started when someone actually submits an image.
"""

from __future__ import annotations

import base64
import json
import shutil
import uuid
from pathlib import Path

from config import Settings

PAYLOAD_DIR = Path(__file__).resolve().parent / "kernel_payload"
INFERENCE_CELL = PAYLOAD_DIR / "inference_cell.py"
NOTEBOOK_NAME = "oral-cancer-inference.ipynb"
EMBED_CHUNK = 3000


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def _markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source,
    }


def build_config(settings: Settings, mode: str) -> dict:
    return {
        "mode": mode,
        "img_size": settings.img_size,
        "hidden_dim": settings.hidden_dim,
        "dropout": settings.dropout,
        "weights_dataset": settings.weights_dataset,
        "result_path": "/kaggle/working/result.json",
        "models": {
            "histo": {
                "weights_file": settings.histo_weights_file,
                "threshold": settings.histo_threshold,
                "clahe": False,
                "display_name": "Histopathology (DenseNet201)",
                "dataset": "Histopathology",
                "positive_label": "OSCC (cancer)",
                "negative_label": "Normal (non-cancer)",
            },
            "smartom": {
                "weights_file": settings.smartom_weights_file,
                "threshold": settings.smartom_threshold,
                "clahe": True,
                "unsharp": settings.smartom_unsharp,
                "display_name": "Clinical photo (SMART-OM)",
                "dataset": "SMART-OM",
                "positive_label": "cancer_or_risk",
                "negative_label": "non_cancer",
            },
        },
    }


def build_notebook(image_base64: str, settings: Settings, mode: str) -> dict:
    """Return a notebook dict that decodes the image and runs the model(s)."""
    cfg_json = json.dumps(build_config(settings, mode), indent=2)
    # Long base64 in one JSON string is fine, but wrapping keeps cells readable.
    image_source = "\n".join(
        ['IMAGE_B64 = (']
        + [f'    "{image_base64[i:i + EMBED_CHUNK]}"' for i in range(0, len(image_base64), EMBED_CHUNK)]
        + [')']
    )

    return {
        "cells": [
            _markdown_cell(
                "# Oral cancer inference (generated)\n\n"
                "Created by the Render gateway for a single upload. "
                "Notebook version is disposable - it is overwritten per request."
            ),
            _code_cell("import json\n\nCFG = json.loads(r'''" + cfg_json + "''')\nprint(json.dumps(CFG, indent=2))"),
            _code_cell(image_source + "\nprint('embedded image chars:', len(IMAGE_B64))"),
            _code_cell(INFERENCE_CELL.read_text(encoding="utf-8")),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_kernel_metadata(settings: Settings) -> dict:
    metadata = {
        "id": settings.kernel_ref,
        "title": settings.kernel_title,
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        # Kernel sources must be private; only the owning account can run it.
        "is_private": "true",
        "enable_gpu": "true",
        # No internet needed: checkpoints come from the attached dataset and
        # the model is built with weights=None.
        "enable_internet": "false",
        "machine_shape": settings.accelerator or "",
        "dataset_sources": [settings.weights_dataset] if settings.weights_dataset else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    return metadata


def write_kernel_dir(target_dir: str | Path, image_bytes: bytes, settings: Settings, mode: str) -> Path:
    """Materialise `kernel-metadata.json` + notebook for `kaggle kernels push`."""
    image_base64 = base64.b64encode(image_bytes).decode("ascii")
    if len(image_base64) > settings.max_notebook_payload_bytes:
        raise ValueError(
            "Image is too large to embed in a Kaggle notebook "
            f"({len(image_base64)} > {settings.max_notebook_payload_bytes} base64 chars). "
            "Try a smaller image."
        )

    directory = Path(target_dir)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

    notebook = build_notebook(image_base64, settings, mode)
    (directory / NOTEBOOK_NAME).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (directory / "kernel-metadata.json").write_text(
        json.dumps(build_kernel_metadata(settings), indent=2), encoding="utf-8"
    )
    return directory
