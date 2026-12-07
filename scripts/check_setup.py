"""Check the Kaggle side of the setup before deploying to Render.

    python scripts/check_setup.py

Reads backend/.env (copy backend/.env.example to backend/.env first).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))

from _env import kaggle_client, load_env, username  # noqa: E402

OK = "[ OK ]"
BAD = "[FAIL]"
WARN = "[warn]"


def main() -> int:
    load_env()
    problems = 0

    for key in ("KAGGLE_USERNAME", "KAGGLE_WEIGHTS_DATASET"):
        value = os.environ.get(key)
        if value:
            print(f"{OK} {key} is set")
        else:
            print(f"{BAD} {key} is missing")
            problems += 1

    # Either the legacy username/key pair or a KGAT_ access token authenticates.
    credential = "KAGGLE_KEY" if os.environ.get("KAGGLE_KEY") else ""
    if not credential and os.environ.get("KAGGLE_API_TOKEN"):
        credential = "KAGGLE_API_TOKEN"
    if credential:
        print(f"{OK} {credential} is set")
    else:
        print(f"{BAD} neither KAGGLE_KEY nor KAGGLE_API_TOKEN is set")
        problems += 1

    if problems:
        print("\nCopy backend/.env.example to backend/.env and fill it in first.")
        return 1

    try:
        api = kaggle_client()
        print(f"{OK} authenticated as {username(api)}")
    except Exception as exc:
        print(f"{BAD} authentication failed: {exc}")
        return 1

    dataset = os.environ["KAGGLE_WEIGHTS_DATASET"]
    try:
        status = api.dataset_status(dataset)
        print(f"{OK} weights dataset {dataset} (status: {status})")
    except Exception as exc:
        print(f"{BAD} cannot read dataset {dataset}: {exc}")
        problems += 1

    from config import settings  # noqa: E402

    try:
        status, message = __import__("kaggle_runner").kernel_status(settings.kernel_ref)
        if status == "missing":
            print(
                f"{WARN} kernel {settings.kernel_ref} does not exist yet - "
                "the first prediction will create it."
            )
        else:
            print(f"{OK} kernel {settings.kernel_ref} (status: {status}) {message}".strip())
    except Exception as exc:
        print(f"{BAD} cannot read kernel status: {exc}")
        problems += 1

    print(f"\nKernel to run: {settings.kernel_ref}")
    print(f"Accelerator:   {settings.accelerator or 'Kaggle default GPU'}")
    print(f"Thresholds:    histo={settings.histo_threshold} smartom={settings.smartom_threshold}")

    if problems:
        print(f"\n{problems} problem(s) found.")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
