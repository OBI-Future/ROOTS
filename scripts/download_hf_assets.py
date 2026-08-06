#!/usr/bin/env python3
"""Download a pinned ROOTS asset release from Hugging Face.

The lock file must use immutable 40-character commit revisions.  Authentication
is intentionally delegated to the Hugging Face CLI or ``HF_TOKEN``; accepting a
token on the command line would expose it in shell history and process listings.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
ALLOWED_DESTINATIONS = {
    "superclass": Path("weights/superclass"),
    "visual": Path("weights/inference/visual"),
    "vl": Path("weights/inference/vl"),
    "data": Path("data"),
}
REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
COMMIT_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")


def _load_lock(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("assets"), dict):
        raise ValueError("Unsupported or malformed asset lock file")
    return payload


def _validate_entry(name: str, entry: dict) -> tuple[str, str, str, Path]:
    if name not in ALLOWED_DESTINATIONS or not isinstance(entry, dict):
        raise ValueError(f"Unknown asset entry: {name}")
    repo_id = str(entry.get("repo_id", ""))
    repo_type = str(entry.get("repo_type", ""))
    revision = str(entry.get("revision", ""))
    destination = Path(str(entry.get("destination", "")))
    if not REPO_ID_PATTERN.fullmatch(repo_id):
        raise ValueError(f"Invalid or unresolved repo_id for {name}: {repo_id!r}")
    if repo_type not in {"model", "dataset"}:
        raise ValueError(f"Invalid repo_type for {name}: {repo_type!r}")
    if not COMMIT_PATTERN.fullmatch(revision):
        raise ValueError(f"Asset {name} must be pinned to a 40-character commit SHA")
    if destination != ALLOWED_DESTINATIONS[name]:
        raise ValueError(
            f"Asset {name} destination must be {ALLOWED_DESTINATIONS[name]}, got {destination}"
        )
    return repo_id, repo_type, revision, destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock",
        default=str(PROJECT_DIR / "configs" / "assets.lock.json"),
        help="Reviewed asset lock file (copy and resolve assets.lock.example.json).",
    )
    parser.add_argument(
        "--root",
        default=str(PROJECT_DIR),
        help="Local ROOTS project root receiving data/ and weights/.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Resolve only from the existing Hugging Face cache.",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:  # pragma: no cover - depends on optional extra
        raise SystemExit("Install download support with: pip install -e '.[hf]'") from error

    lock_path = Path(args.lock).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    payload = _load_lock(lock_path)
    for name in ("superclass", "visual", "vl", "data"):
        if name not in payload["assets"]:
            raise ValueError(f"Asset lock is missing required entry: {name}")
        repo_id, repo_type, revision, relative_destination = _validate_entry(
            name, payload["assets"][name]
        )
        destination = (root / relative_destination).resolve()
        if root not in destination.parents and destination != root:
            raise ValueError(f"Asset destination escapes ROOTS home: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}: {repo_id}@{revision} -> {destination}")
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=destination,
            local_files_only=args.local_files_only,
        )


if __name__ == "__main__":
    main()
