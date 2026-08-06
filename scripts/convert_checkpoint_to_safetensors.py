#!/usr/bin/env python3
"""Convert a trusted PyTorch state-dict checkpoint to safetensors.

This utility is for release preparation.  ``torch.load`` is invoked with
``weights_only=True`` and therefore fails closed on unsupported pickle payloads.
The source still needs an independent provenance and license review.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_dict(payload: object) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint must contain a mapping")
    candidate = payload
    for key in ("model_state_dict", "state_dict", "model"):
        nested = candidate.get(key)
        if isinstance(nested, dict):
            candidate = nested
            break
    if not candidate or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in candidate.items()
    ):
        raise TypeError("Selected checkpoint mapping is not a pure tensor state dict")
    normalized: dict[str, torch.Tensor] = {}
    source_keys: dict[str, str] = {}
    for key, value in candidate.items():
        normalized_key = key[7:] if key.startswith("module.") else key
        if normalized_key in normalized:
            raise ValueError(
                "Checkpoint keys collide after removing the 'module.' prefix: "
                f"{source_keys[normalized_key]!r} and {key!r} -> {normalized_key!r}"
            )
        normalized[normalized_key] = value.detach().cpu().contiguous()
        source_keys[normalized_key] = key
    return normalized


def _stringify_scalar(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if value is None:
        return "null"
    return None


def _checkpoint_metadata(payload: object) -> dict[str, str]:
    if not isinstance(payload, dict) or "roots_metadata" not in payload:
        return {}
    roots_metadata = payload["roots_metadata"]
    if not isinstance(roots_metadata, dict):
        raise TypeError("Checkpoint roots_metadata must be a mapping")

    metadata: dict[str, str] = {}
    for key, value in roots_metadata.items():
        rendered = _stringify_scalar(value)
        if isinstance(key, str) and rendered is not None:
            metadata[f"roots_metadata.{key}"] = rendered
    return metadata


def _parse_metadata(values: list[str]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Metadata must use key=value syntax: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("Metadata key cannot be empty")
        if key in metadata:
            raise ValueError(f"Duplicate metadata key: {key!r}")
        metadata[key] = value
    return metadata


def _verify_tensors(expected: dict[str, torch.Tensor], restored: dict[str, torch.Tensor]) -> None:
    if expected.keys() != restored.keys():
        missing = sorted(expected.keys() - restored.keys())
        unexpected = sorted(restored.keys() - expected.keys())
        raise RuntimeError(
            f"Converted safetensors keys differ: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    for key, tensor in expected.items():
        converted = restored[key]
        if converted.shape != tensor.shape:
            raise RuntimeError(f"Converted tensor shape differs for {key!r}")
        if converted.dtype != tensor.dtype:
            raise RuntimeError(f"Converted tensor dtype differs for {key!r}")
        if converted.layout != tensor.layout:
            raise RuntimeError(f"Converted tensor layout differs for {key!r}")
        if not torch.equal(converted, tensor):
            raise RuntimeError(f"Converted tensor values differ for {key!r}")


def _verify_metadata(path: Path, expected: dict[str, str]) -> None:
    with safe_open(path, framework="pt", device="cpu") as handle:
        restored = handle.metadata() or {}
    if restored != expected:
        raise RuntimeError(
            f"Converted safetensors metadata differs: expected={expected}, restored={restored}"
        )


def _convert_checkpoint(
    source: Path,
    output: Path,
    *,
    force: bool,
    extra_metadata: dict[str, str],
) -> tuple[int, str, str]:
    if output.exists() and not force:
        raise FileExistsError(f"Refusing to replace existing output: {output}")

    source_sha256 = _sha256(source)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    state = _state_dict(payload)
    metadata = {
        "format": "pt",
        "source_filename": source.name,
        "source_sha256": source_sha256,
        **_checkpoint_metadata(payload),
    }
    duplicate_metadata = sorted(metadata.keys() & extra_metadata.keys())
    if duplicate_metadata:
        raise ValueError(f"Extra metadata cannot replace generated keys: {duplicate_metadata}")
    metadata.update(extra_metadata)

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        save_file(state, temporary, metadata=metadata)
        restored = load_file(temporary, device="cpu")
        _verify_tensors(state, restored)
        _verify_metadata(temporary, metadata)
        output_sha256 = _sha256(temporary)
        if output.exists() and not force:
            raise FileExistsError(f"Refusing to replace existing output: {output}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(state), source_sha256, output_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Trusted .pth/.pt checkpoint")
    parser.add_argument("--output", required=True, help="Destination .safetensors file")
    parser.add_argument("--force", action="store_true", help="Replace an existing output")
    parser.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional safetensors metadata; repeat for multiple values",
    )
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if source.suffix not in {".pth", ".pt", ".ckpt"} or not source.is_file():
        raise ValueError(f"Expected an existing PyTorch checkpoint: {source}")
    if output.suffix != ".safetensors":
        raise ValueError("Output filename must end in .safetensors")
    tensor_count, source_sha256, output_sha256 = _convert_checkpoint(
        source,
        output,
        force=args.force,
        extra_metadata=_parse_metadata(args.metadata),
    )
    print(f"tensors={tensor_count}")
    print(f"source_sha256={source_sha256}")
    print(f"output_sha256={output_sha256}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
