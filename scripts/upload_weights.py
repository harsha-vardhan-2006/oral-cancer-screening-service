"""Upload the DenseNet201 checkpoints to Kaggle as a private dataset.

The inference kernel has no internet access, so the two `.pth` files have to be
attached to it as a dataset. Run this once (and again after retraining):

    python scripts/upload_weights.py --weights-dir "C:/path/to/kaggle/working"

It reads credentials from backend/.env or from the KAGGLE_USERNAME /
KAGGLE_KEY environment variables.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _env import kaggle_client, username  # noqa: E402

DEFAULT_FILES = ["best_histo_densenet201_no_aug.pth", "best_smartom_densenet201_no_aug.pth"]


def dataset_exists(api, ref: str) -> bool:
    try:
        api.dataset_status(ref)
        return True
    except Exception:
        return False


def wait_until_ready(api, ref: str, timeout_seconds: int = 900) -> str:
    deadline = time.time() + timeout_seconds
    status = "unknown"
    while time.time() < deadline:
        try:
            status = str(api.dataset_status(ref))
        except Exception as exc:
            print(f"  status check failed: {exc}")
        print(f"  dataset status: {status}")
        if status.lower() in {"ok", "ready", "complete"}:
            return status
        if status.lower() in {"error", "failed", "invalid"}:
            raise SystemExit(f"Kaggle reports the dataset is broken: {status}")
        time.sleep(15)
    raise SystemExit(f"Timed out waiting for the dataset. Last status: {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", required=True, help="Folder containing the .pth checkpoints")
    parser.add_argument("--dataset-slug", default="oral-cancer-densenet201-weights")
    parser.add_argument("--staging", default=".kaggle-weights", help="Local staging folder (safe to delete)")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES, help="Checkpoint file names to upload")
    parser.add_argument("--public", action="store_true", help="Publish the dataset publicly (private by default)")
    args = parser.parse_args()

    source = Path(args.weights_dir).expanduser().resolve()
    missing = [name for name in args.files if not (source / name).is_file()]
    if missing:
        raise SystemExit(
            "These checkpoints were not found in "
            f"{source}:\n  " + "\n  ".join(missing) + "\n"
            "Download them from the Kaggle notebook output panel first."
        )

    staging = Path(args.staging).resolve()
    staging.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        shutil.copy2(source / name, staging / name)
        print(f"staged {name} ({(staging / name).stat().st_size / 1e6:.1f} MB)")

    api = kaggle_client()
    owner = username(api).strip()
    if not owner:
        raise SystemExit("Could not determine your Kaggle username. Set KAGGLE_USERNAME.")

    ref = f"{owner}/{args.dataset_slug}"
    metadata = {
        "title": "Oral Cancer DenseNet201 Weights",
        "id": ref,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (staging / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    exists = dataset_exists(api, ref)
    print(f"{'Updating' if exists else 'Creating'} dataset {ref} ...")
    try:
        if exists:
            api.dataset_create_version(str(staging), "checkpoint refresh", quiet=False)
        else:
            api.dataset_create_new(str(staging), public=args.public, quiet=False)
    except Exception as exc:
        raise SystemExit(f"Upload failed: {exc}")

    wait_until_ready(api, ref)
    print("\nDone. Add this to your Render environment variables:")
    print(f"  KAGGLE_WEIGHTS_DATASET={ref}")
    print("  HISTO_WEIGHTS_FILE=" + args.files[0])
    if len(args.files) > 1:
        print("  SMARTOM_WEIGHTS_FILE=" + args.files[1])


if __name__ == "__main__":
    main()
