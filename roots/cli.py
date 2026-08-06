"""Command-line entry point for one-image ROOTS inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import default_config_path
from .pipeline import ROOTSPipeline


def parse_args() -> argparse.Namespace:
    """Parse the input image, configuration, device, and output destination."""

    parser = argparse.ArgumentParser(description="Run ROOTS on one image.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--config",
        default=str(default_config_path()),
        help="YAML config path (defaults to ROOTS_CONFIG or the packaged template).",
    )
    parser.add_argument("--device", default=None, help="Override device, for example cuda:0.")
    parser.add_argument("--output", default=None, help="Optional result JSON path.")
    parser.add_argument(
        "--visual-only",
        action="store_true",
        help="Stop after ROOTS-visual-粗分类器 and corpus retrieval.",
    )
    return parser.parse_args()


def main() -> None:
    """Run one local image and emit JSON to stdout and an optional file."""

    args = parse_args()
    pipeline = ROOTSPipeline.from_config(
        args.config,
        device=args.device,
        load_vl=not args.visual_only,
    )
    result = pipeline.predict(args.image).to_dict()
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
