#!/usr/bin/env python3
"""Convert a trusted PyTorch state-dict checkpoint to safetensors.

This utility is for release preparation.  ``torch.load`` is invoked with
``weights_only=True`` and therefore fails closed on unsupported pickle payloads.
The source still needs an independent provenance and license review.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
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
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in candidate.items()
    ):
        raise TypeError("Selected checkpoint mapping is not a pure tensor state dict")
    return {
        (key[7:] if key.startswith("module.") else key): value.detach().cpu().contiguous()
        for key, value in candidate.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Trusted .pth/.pt checkpoint")
    parser.add_argument("--output", required=True, help="Destination .safetensors file")
    parser.add_argument("--force", action="store_true", help="Replace an existing output")
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if source.suffix not in {".pth", ".pt", ".ckpt"} or not source.is_file():
        raise ValueError(f"Expected an existing PyTorch checkpoint: {source}")
    if output.suffix != ".safetensors":
        raise ValueError("Output filename must end in .safetensors")
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to replace existing output: {output}")

    payload = torch.load(source, map_location="cpu", weights_only=True)
    state = _state_dict(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        state,
        output,
        metadata={
            "format": "pt",
            "source_filename": source.name,
            "source_sha256": _sha256(source),
        },
    )

    # Reopen the new file and compare every tensor before reporting success.
    restored = load_file(output, device="cpu")
    if restored.keys() != state.keys() or any(
        not torch.equal(restored[key], tensor) for key, tensor in state.items()
    ):
        raise RuntimeError("Converted safetensors file failed tensor equality verification")
    print(f"tensors={len(state)}")
    print(f"source_sha256={_sha256(source)}")
    print(f"output_sha256={_sha256(output)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
