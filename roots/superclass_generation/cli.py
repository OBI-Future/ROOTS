"""Command-line interface for ROOTS superclass and corpus generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .clustering import generate_superclasses
from .corpus import (
    build_runtime_corpus,
    install_runtime_corpus,
    validate_runtime_corpus,
)
from .dataset import scan_dataset
from .features import extract_class_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "generated"
DEFAULT_FEATURE_WEIGHT = (
    PROJECT_ROOT / "weights" / "superclass" / "model.safetensors"
)
DEFAULT_RUNTIME_CORPUS = PROJECT_ROOT / "data" / "runtime" / "corpus"


def _add_mapping_and_corpus(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mapping", required=True, help="Superclass mapping JSON.")
    parser.add_argument("--corpus", required=True, help="ROOTS corpus directory.")


def parse_args() -> argparse.Namespace:
    """Parse superclass-generation and corpus-management CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Generate ROOTS superclasses and runtime corpus files."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="Run dataset validation, superclass generation, and corpus generation."
    )
    generate.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Dataset root containing train/val/test class directories.",
    )
    generate.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT),
        help="Destination for features, mappings, statistics, and generated corpus.",
    )
    generate.add_argument(
        "--source-split",
        default="train",
        help="Split used to compute class centroids; normally train.",
    )
    generate.add_argument("--feature-method", choices=("deep", "hog"), default="deep")
    generate.add_argument("--feature-weight", default=str(DEFAULT_FEATURE_WEIGHT))
    generate.add_argument("--device", default="cuda:0")
    generate.add_argument("--image-size", type=int, default=None)
    generate.add_argument("--batch-size", type=int, default=8)
    generate.add_argument("--min-class-samples", type=int, default=1)
    generate.add_argument("--target-superclasses", type=int, default=80)
    generate.add_argument("--min-superclass-samples", type=int, default=100)
    generate.add_argument(
        "--linkage", choices=("ward", "average", "complete", "single"), default="ward"
    )
    generate.add_argument("--metric", choices=("euclidean", "cosine"), default="euclidean")
    generate.add_argument(
        "--descriptions",
        default=None,
        help="Optional UTF-8 JSON object mapping each class name to a description.",
    )
    generate.add_argument("--install-runtime-corpus", action="store_true")
    generate.add_argument("--runtime-corpus", default=str(DEFAULT_RUNTIME_CORPUS))
    generate.add_argument("--force-install", action="store_true")

    corpus = subparsers.add_parser(
        "build-corpus", help="Build ROOTS corpus files from an existing mapping."
    )
    _add_mapping_and_corpus(corpus)
    corpus.add_argument("--descriptions", default=None)

    validate = subparsers.add_parser(
        "validate-corpus", help="Validate corpus coverage against a mapping."
    )
    _add_mapping_and_corpus(validate)

    install = subparsers.add_parser(
        "install-corpus", help="Copy generated corpus into the ROOTS runtime asset directory."
    )
    _add_mapping_and_corpus(install)
    install.add_argument("--target", default=str(DEFAULT_RUNTIME_CORPUS))
    install.add_argument("--force-install", action="store_true")
    return parser.parse_args()


def _run_generate(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).expanduser().resolve()
    superclass_dir = output_root / "superclasses"
    corpus_dir = output_root / "corpus"
    inventory = scan_dataset(
        args.dataset,
        split=args.source_split,
        min_samples_per_class=args.min_class_samples,
    )
    image_size = args.image_size
    if image_size is None:
        image_size = 518 if args.feature_method == "deep" else 224

    feature_archive = superclass_dir / "class_features.npz"
    feature_metadata = superclass_dir / "feature_metadata.json"
    feature_summary = extract_class_features(
        inventory=inventory,
        output_archive=feature_archive,
        metadata_path=feature_metadata,
        method=args.feature_method,
        image_size=image_size,
        batch_size=args.batch_size,
        device=args.device,
        weights_path=args.feature_weight if args.feature_method == "deep" else None,
    )
    mapping_path = superclass_dir / "superclass_mapping.json"
    mapping = generate_superclasses(
        feature_archive=feature_archive,
        mapping_output=mapping_path,
        summary_output=superclass_dir / "superclass_summary.csv",
        target_superclasses=args.target_superclasses,
        min_samples_per_superclass=args.min_superclass_samples,
        linkage_method=args.linkage,
        metric=args.metric,
    )
    corpus = build_runtime_corpus(
        mapping_path=mapping_path,
        output_dir=corpus_dir,
        descriptions_path=args.descriptions,
    )
    installed = None
    if args.install_runtime_corpus:
        installed = install_runtime_corpus(
            source_dir=corpus_dir,
            target_dir=args.runtime_corpus,
            mapping_path=mapping_path,
            force=args.force_install,
        )
    return {
        "dataset_classes": len(inventory.classes),
        "dataset_images": inventory.total_images,
        "features": feature_summary,
        "mapping": str(mapping_path),
        "superclass_count": mapping["statistics"]["total_superclasses"],
        "corpus": corpus,
        "corpus_dir": str(corpus_dir),
        "installed": installed,
    }


def main() -> None:
    """Dispatch the selected command and print its JSON result."""

    args = parse_args()
    if args.command == "generate":
        result = _run_generate(args)
    elif args.command == "build-corpus":
        result = build_runtime_corpus(args.mapping, args.corpus, args.descriptions)
    elif args.command == "validate-corpus":
        result = validate_runtime_corpus(args.corpus, args.mapping)
    elif args.command == "install-corpus":
        result = install_runtime_corpus(
            args.corpus, args.target, args.mapping, force=args.force_install
        )
    else:  # pragma: no cover
        raise RuntimeError(f"Unknown command: {args.command}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
