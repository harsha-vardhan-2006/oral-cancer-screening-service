"""Thin, defensive wrapper around the `kaggle` Python client.

`kaggle` is installed with the service; calling it in a worker thread keeps the
FastAPI event loop responsive. Every failure is converted into a readable
message so the browser can show something actionable.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

_API = None


class KaggleError(RuntimeError):
    """A Kaggle-side problem we can describe to the user."""


def get_api():
    global _API
    if _API is None:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        try:
            api.authenticate()
        except Exception as exc:  # missing/invalid credentials
            raise KaggleError(
                "Kaggle authentication failed. Set KAGGLE_USERNAME and KAGGLE_KEY "
                "(kaggle.json values) or KAGGLE_API_TOKEN on the Render service. "
                f"Details: {exc}"
            ) from exc
        _API = api
    return _API


def _status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(getattr(exc, "response", None), attr, None)
        if isinstance(value, int):
            return value
    match = re.search(r"\b(401|403|404|409|500)\b", str(exc))
    return int(match.group(1)) if match else None


def normalise_status(raw: Any) -> str:
    """Map `KernelWorkerStatus.RUNNING` / `complete` / enum values to a word."""
    if raw is None:
        return "unknown"
    if hasattr(raw, "name"):
        raw = raw.name
    text = str(raw).split(".")[-1].strip().lower()
    if "complete" in text:
        return "complete"
    if "error" in text or "fail" in text:
        return "error"
    if "cancel" in text:
        return "error"
    if "running" in text:
        return "running"
    if "queued" in text:
        return "queued"
    return text or "unknown"


def _kernel_does_not_exist(exc: Exception) -> bool:
    """Kaggle answers 404 *or* a permission ValueError for an unknown slug.

    `kernels_status` on a kernel that has never been pushed raises
    `ValueError: Cannot access kernel '...' (Permission 'kernels.get' was
    denied)`. That is exactly the state before the very first prediction, so it
    must be treated as "not created yet" rather than as an auth failure.
    """
    if _status_code(exc) == 404:
        return True
    text = str(exc).lower()
    return "cannot access kernel" in text or "permission 'kernels.get' was denied" in text


def kernel_status(kernel_ref: str) -> tuple[str, str]:
    """Return (status, failure_message). A missing kernel counts as idle."""
    api = get_api()
    try:
        response = api.kernels_status(kernel_ref)
    except Exception as exc:
        if _kernel_does_not_exist(exc):
            return "missing", ""
        raise KaggleError(f"Could not read Kaggle kernel status: {exc}") from exc

    raw = getattr(response, "status", response)
    message = getattr(response, "failure_message", None) or getattr(response, "failureMessage", None) or ""
    return normalise_status(raw), str(message)


def wait_until_idle(kernel_ref: str, timeout_seconds: int = 180) -> None:
    """A kernel version can only be replaced once the previous run ends."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        status, _ = kernel_status(kernel_ref)
        if status not in {"queued", "running"}:
            return
        time.sleep(10)
    raise KaggleError(
        "The Kaggle GPU slot is still busy with the previous run. "
        "Please retry in a couple of minutes."
    )


def push_kernel(kernel_dir: str | Path, accelerator: str = "", timeout_seconds: int = 0) -> dict:
    api = get_api()
    try:
        response = api.kernels_push(
            str(kernel_dir),
            timeout=str(timeout_seconds) if timeout_seconds else None,
            acc=accelerator or None,
        )
    except Exception as exc:
        raise KaggleError(_explain_push_error(exc)) from exc

    version = getattr(response, "version_number", None)
    if version is None:
        version = getattr(response, "versionNumber", None)
    try:
        version = int(version) if version is not None else None
    except (TypeError, ValueError):
        version = None
    return {"version": version}


def _explain_push_error(exc: Exception) -> str:
    text = str(exc)
    code = _status_code(exc)
    if code == 403:
        return (
            "Kaggle refused the push (403). Your account needs phone/identity "
            "verification before it can run GPU kernels - check kaggle.com/settings. "
            f"Details: {text}"
        )
    if code == 409 or "already" in text.lower() and "running" in text.lower():
        return f"The previous Kaggle run is still active. Retry shortly. Details: {text}"
    if code == 400 and "dataset" in text.lower():
        return (
            "Kaggle rejected the kernel metadata - usually the attached weights "
            f"dataset is missing or not visible to this account. Details: {text}"
        )
    return f"Kaggle rejected the kernel push: {text}"


def collect_result(kernel_ref: str, output_dir: str | Path) -> dict:
    """Download the kernel output and return the parsed result.json."""
    api = get_api()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_output(kernel_ref, path=str(directory), force=True, quiet=True)
    except Exception as exc:
        raise KaggleError(f"Could not download the Kaggle output: {exc}") from exc

    result_file = directory / "result.json"
    if result_file.is_file():
        try:
            return json.loads(result_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise KaggleError(f"Kaggle produced an unreadable result.json: {exc}") from exc

    return {"ok": False, "error": _log_excerpt(directory)}


def _log_excerpt(directory: Path, limit: int = 1600) -> str:
    """Pull the tail of the notebook log so failures are debuggable."""
    for log_file in sorted(directory.glob("*.log")):
        text = log_file.read_text(encoding="utf-8", errors="replace").strip()
        try:
            entries = json.loads(text)
        except json.JSONDecodeError:
            return text[-limit:]
        if isinstance(entries, list):
            chunks = []
            for entry in entries:
                if isinstance(entry, dict):
                    badge = entry.get("stream_name") or entry.get("type") or "log"
                    chunks.append(f"[{badge}] {entry.get('data', '')}")
                else:
                    chunks.append(str(entry))
            return "\n".join(chunks)[-limit:]
    return "The Kaggle run finished without producing result.json and no log was returned."
