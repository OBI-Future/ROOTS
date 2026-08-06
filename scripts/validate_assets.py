#!/usr/bin/env python3
"""Validate the local ROOTS asset contract without loading the VL model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from roots.config import load_config  # noqa: E402
from roots.corpus_retriever import ROOTSCorpusRetriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_DIR / "configs" / "inference.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    corpus = ROOTSCorpusRetriever(
        config.assets.corpus_dir,
        expected_classes=config.visual.num_classes,
        visual_checkpoint=config.assets.visual_checkpoint,
    )
    if not config.assets.visual_checkpoint.is_file():
        raise FileNotFoundError(config.assets.visual_checkpoint)
    if config.assets.visual_checkpoint.suffix == ".safetensors":
        visual_state = load_file(config.assets.visual_checkpoint, device="cpu")
    else:
        visual_payload = torch.load(
            config.assets.visual_checkpoint, map_location="cpu", weights_only=True
        )
        visual_state = visual_payload.get("model_state_dict", visual_payload)
    visual_head = visual_state.get("classifier.1.weight")
    if visual_head is None or int(visual_head.shape[0]) != config.visual.num_classes:
        raise RuntimeError("ROOTS-visual-粗分类器 output dimension is incompatible")
    required_vl_files = {
        "added_tokens.json",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
    }
    missing = sorted(
        name for name in required_vl_files if not (config.assets.vl_checkpoint / name).is_file()
    )
    if missing:
        raise FileNotFoundError(f"Missing ROOTS-VL分类器 assets: {missing}")
    custom_code = sorted(path.name for path in config.assets.vl_checkpoint.glob("*.py"))
    if custom_code:
        raise RuntimeError(
            "VL asset directory contains executable Python files even though "
            f"trust_remote_code is disabled: {custom_code}"
        )
    print(f"corpus_classes={len(corpus.class_names)}")
    print(f"corpus_entries={corpus.corpus_entry_count}")
    print(f"corpus_coverage_mode={corpus.coverage_mode}")
    print(f"labels_sha256={corpus.labels_sha256}")
    print(f"visual_tensors={len(visual_state)}")
    print(f"visual_weight={config.assets.visual_checkpoint.name}")
    print(f"vl_weight_dir={config.assets.vl_checkpoint.name}")
    print("status=ok")


if __name__ == "__main__":
    main()
