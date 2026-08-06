from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw

from roots import cli
from roots.config import load_config
from roots.corpus_retriever import ROOTSCorpusRetriever
from roots.pipeline import ROOTSPipeline
from roots.superclass_generation.clustering import generate_superclasses
from roots.superclass_generation.corpus import (
    build_runtime_corpus,
    validate_runtime_corpus,
)
from roots.superclass_generation.dataset import scan_dataset
from roots.superclass_generation.features import extract_class_features
from roots.vl_classifier import ROOTSVLClassifier

PROJECT_DIR = Path(__file__).resolve().parents[1]
PRIVATE_CORPUS_AVAILABLE = any(
    (PROJECT_DIR / "assets" / "corpus").glob("roots_corpus_group_*.txt")
)


class LocalCLITests(unittest.TestCase):
    def test_visual_only_writes_local_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "nested" / "prediction.json"
            args = argparse.Namespace(
                image="sample.png",
                config="configs/inference.yaml",
                device="cpu",
                output=str(output_path),
                visual_only=True,
            )
            result = MagicMock()
            result.to_dict.return_value = {
                "image": "file://sample.png",
                "prediction": None,
                "visual_top5": [],
            }
            pipeline = MagicMock()
            pipeline.predict.return_value = result

            with (
                patch.object(cli, "parse_args", return_value=args),
                patch.object(
                    cli.ROOTSPipeline,
                    "from_config",
                    return_value=pipeline,
                ) as from_config,
                patch("builtins.print"),
            ):
                cli.main()

            from_config.assert_called_once_with(args.config, device="cpu", load_vl=False)
            pipeline.predict.assert_called_once_with("sample.png")
            self.assertEqual(json.loads(output_path.read_text()), result.to_dict.return_value)


class LocalPipelineTests(unittest.TestCase):
    def test_missing_local_image_is_rejected(self) -> None:
        pipeline = object.__new__(ROOTSPipeline)
        with self.assertRaisesRegex(FileNotFoundError, "Input image not found"):
            pipeline.predict("missing-image.png")

    def test_local_path_is_reduced_to_a_basename_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "sample.png"
            Image.new("RGB", (8, 8), color="white").save(image_path)
            pipeline = object.__new__(ROOTSPipeline)
            prediction = MagicMock()
            pipeline.predict_image = MagicMock(return_value=prediction)

            result = pipeline.predict(image_path)

            self.assertIs(result, prediction)
            passed_image = pipeline.predict_image.call_args.args[0]
            self.assertEqual(passed_image.mode, "RGB")
            self.assertEqual(
                pipeline.predict_image.call_args.kwargs["image_reference"],
                "file://sample.png",
            )


class ConfigTests(unittest.TestCase):
    def test_project_paths_are_resolved(self) -> None:
        config = load_config(PROJECT_DIR / "configs" / "inference.yaml")
        self.assertEqual(config.visual.num_classes, 1771)
        self.assertEqual(config.visual.top_k, 5)
        self.assertTrue(config.assets.corpus_dir.is_absolute())


class CorpusTests(unittest.TestCase):
    @unittest.skipUnless(PRIVATE_CORPUS_AVAILABLE, "private corpus is not installed")
    def test_complete_unique_mapping(self) -> None:
        corpus = ROOTSCorpusRetriever(PROJECT_DIR / "assets" / "corpus")
        self.assertEqual(len(corpus.class_names), 1771)
        self.assertEqual(corpus.class_names, tuple(sorted(corpus.class_names)))

    @unittest.skipUnless(PRIVATE_CORPUS_AVAILABLE, "private corpus is not installed")
    def test_prompt_matches_training_format(self) -> None:
        corpus = ROOTSCorpusRetriever(PROJECT_DIR / "assets" / "corpus")
        names = corpus.class_names[:5]
        prompt = corpus.build_prompt(names)
        self.assertTrue(prompt.startswith("参考以下描述，结合图片识别甲骨文字：\n"))
        for name in names:
            self.assertIn(f"{name}:", prompt)

    def test_duplicate_class_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            (root / "roots_corpus_group_001.txt").write_text(
                "甲:描述二\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Duplicate corpus class"):
                ROOTSCorpusRetriever(root, expected_classes=1)

    def test_explicit_label_order_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n乙:描述二\n", encoding="utf-8"
            )
            class_names = ["乙", "甲"]
            digest = hashlib.sha256(("\n".join(class_names) + "\n").encode()).hexdigest()
            (root / "labels.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "class_names": class_names,
                        "ordering_sha256": digest,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            corpus = ROOTSCorpusRetriever(root, expected_classes=2)
            self.assertEqual(corpus.class_names, ("乙", "甲"))
            self.assertEqual(corpus.labels_sha256, digest)

    def test_invalid_label_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述\n", encoding="utf-8"
            )
            (root / "labels.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "class_names": ["甲"],
                        "ordering_sha256": "0" * 64,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "ordering hash mismatch"):
                ROOTSCorpusRetriever(root, expected_classes=1)


class SuperclassGenerationTests(unittest.TestCase):
    def test_source_split_cannot_escape_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "one directory name"):
                scan_dataset(directory, split="../outside", require_reference_splits=False)

    def test_hog_generation_and_runtime_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            for split in ("train", "val", "test"):
                (dataset / split).mkdir(parents=True)

            for class_index, class_name in enumerate(("甲", "乙", "丙", "丁")):
                class_dir = dataset / "train" / class_name
                class_dir.mkdir()
                for sample_index in range(2):
                    image = Image.new("L", (24, 24), color=255)
                    draw = ImageDraw.Draw(image)
                    offset = 2 + class_index * 3
                    draw.line(
                        (offset, 1, 23 - sample_index, 22 - offset // 2),
                        fill=0,
                        width=2,
                    )
                    image.save(class_dir / f"sample_{sample_index}.png")

            inventory = scan_dataset(dataset)
            superclass_dir = root / "output" / "superclasses"
            archive = superclass_dir / "class_features.npz"
            metadata = extract_class_features(
                inventory,
                archive,
                superclass_dir / "feature_metadata.json",
                method="hog",
                image_size=24,
                device="cpu",
            )
            mapping_path = superclass_dir / "superclass_mapping.json"
            mapping = generate_superclasses(
                archive,
                mapping_path,
                superclass_dir / "superclass_summary.csv",
                target_superclasses=2,
                min_samples_per_superclass=1,
            )
            corpus_dir = root / "output" / "roots_corpus"
            manifest = build_runtime_corpus(mapping_path, corpus_dir)
            validation = validate_runtime_corpus(corpus_dir, mapping_path)

            self.assertEqual(metadata["class_count"], 4)
            self.assertEqual(mapping["statistics"]["total_fine_classes"], 4)
            self.assertEqual(manifest["class_count"], 4)
            self.assertEqual(manifest["unique_class_count"], 4)
            self.assertEqual(len(manifest["aggregate_sha256"]), 64)
            self.assertEqual(
                len(manifest["files"]),
                mapping["statistics"]["total_superclasses"],
            )
            self.assertEqual(validation["status"], "ok")
            labels = json.loads((corpus_dir / "labels.json").read_text(encoding="utf-8"))
            self.assertEqual(labels["schema_version"], 1)
            self.assertEqual(labels["class_count"], 4)
            self.assertEqual(
                len(list(corpus_dir.glob("roots_corpus_group_*.txt"))),
                mapping["statistics"]["total_superclasses"],
            )


class ResponseParsingTests(unittest.TestCase):
    def test_exact_response(self) -> None:
        self.assertEqual(ROOTSVLClassifier.parse_class_name("甲", {"甲", "乙"}), "甲")

    def test_verbose_response(self) -> None:
        self.assertEqual(
            ROOTSVLClassifier.parse_class_name("识别结果为：乙。", {"甲", "乙"}),
            "乙",
        )

    def test_unknown_response(self) -> None:
        self.assertIsNone(ROOTSVLClassifier.parse_class_name("未知", {"甲", "乙"}))


if __name__ == "__main__":
    unittest.main()
