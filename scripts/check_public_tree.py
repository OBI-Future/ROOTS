#!/usr/bin/env python3
"""Fail when the GitHub source tree contains private or generated artifacts."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MAX_SOURCE_FILE_BYTES = 5 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".ckpt",
    ".npy",
    ".npz",
    ".onnx",
    ".pth",
    ".pt",
    ".pyc",
    ".safetensors",
    ".tar",
    ".zip",
}
SKIP_PARTS = {".git", ".pytest_cache", ".ruff_cache", "build", "dist", "__pycache__"}
RELEASE_MARKER = "TODO" + "(RELEASE)"
LOCAL_PATH_PATTERNS = (
    re.compile(r"/mnt/[A-Za-z0-9_.-]+/"),
    re.compile(r"/root/(?:autodl|home|workspace|projects)/"),
)
SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{24,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
REQUIRED_PATHS = (
    "README.md",
    "LICENSE",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "RELEASE_CHECKLIST.md",
    "THIRD_PARTY.md",
    "pyproject.toml",
    "configs/inference.yaml",
    "data/README.md",
    "weights/README.md",
)


def _iter_files(root: Path):
    for path in root.rglob("*"):
        if any(
            part in SKIP_PARTS or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if path.is_file() or path.is_symlink():
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_DIR))
    parser.add_argument(
        "--release",
        action="store_true",
        help="Also require final license and removal of release placeholders.",
    )
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    errors: list[str] = []

    for relative in REQUIRED_PATHS:
        if not (root / relative).is_file():
            errors.append(f"missing required file: {relative}")

    for path in _iter_files(root):
        relative = path.relative_to(root)
        if path.is_symlink():
            errors.append(f"symlink is forbidden in the public source tree: {relative}")
            continue
        size = path.stat().st_size
        if size > MAX_SOURCE_FILE_BYTES:
            errors.append(f"source file exceeds 5 MiB: {relative} ({size} bytes)")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden artifact type: {relative}")
        if size > 2 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"unexpected non-text file: {relative}")
            continue
        for pattern in LOCAL_PATH_PATTERNS:
            if pattern.search(text):
                errors.append(f"local absolute path found in: {relative}")
                break
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                errors.append(f"credential-like value found in: {relative}")
                break
        if args.release and RELEASE_MARKER in text:
            errors.append(f"unresolved release placeholder: {relative}")

    if args.release and not (root / "LICENSE").is_file():
        errors.append("final LICENSE is missing")

    if errors:
        for error in sorted(set(errors)):
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"status=ok files={sum(1 for _ in _iter_files(root))} release_mode={args.release}")


if __name__ == "__main__":
    main()
