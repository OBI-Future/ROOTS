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
    def test_pipeline_binds_corpus_to_visual_checkpoint(self) -> None:
        config = MagicMock()
        config.assets.corpus_dir = Path("corpus")
        config.assets.visual_checkpoint = Path("visual.safetensors")
        config.visual.num_classes = 1771
        config.device = "cpu"
        corpus = MagicMock()
        corpus.class_names = ("甲",)

        with (
            patch("roots.pipeline.ROOTSCorpusRetriever", return_value=corpus) as retriever,
            patch("roots.pipeline.ROOTSVisualCoarseClassifier"),
        ):
            ROOTSPipeline(config, load_vl=False)

        retriever.assert_called_once_with(
            config.assets.corpus_dir,
            expected_classes=1771,
            visual_checkpoint=config.assets.visual_checkpoint,
        )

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
    @staticmethod
    def _write_labels(root: Path, class_names: list[str]) -> str:
        digest = hashlib.sha256(
            ("\n".join(class_names) + "\n").encode("utf-8")
        ).hexdigest()
        (root / "labels.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "class_count": len(class_names),
                    "class_names": class_names,
                    "ordering_sha256": digest,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return digest

    @staticmethod
    def _write_subset_manifest(
        root: Path,
        checkpoint: Path,
        corpus_entries: list[str],
        **overrides: object,
    ) -> dict[str, object]:
        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        coverage_sha256 = hashlib.sha256(
            ("\n".join(sorted(corpus_entries)) + "\n").encode("utf-8")
        ).hexdigest()
        manifest: dict[str, object] = {
            "schema_version": 1,
            "coverage_mode": "subset",
            "corpus_entry_count": len(corpus_entries),
            "visual_checkpoint_sha256": checkpoint_sha256,
            "sample_scope": {
                "split": "test",
                "sample_count": 100,
                "samples_manifest_sha256": "1" * 64,
            },
            "coverage_labels_sha256": coverage_sha256,
        }
        manifest.update(overrides)
        (root / "corpus_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
        return manifest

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

    def test_declared_subset_preserves_full_label_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n丙:描述三\n", encoding="utf-8"
            )
            self._write_labels(root, ["乙", "甲", "丙"])
            self._write_subset_manifest(root, checkpoint, ["甲", "丙"])

            corpus = ROOTSCorpusRetriever(
                root,
                expected_classes=3,
                visual_checkpoint=checkpoint,
            )

            self.assertEqual(corpus.coverage_mode, "subset")
            self.assertEqual(corpus.corpus_entry_count, 2)
            self.assertEqual(corpus.class_names, ("乙", "甲", "丙"))
            self.assertEqual(corpus.get("甲").description, "描述一")
            self.assertIn("丙:描述三", corpus.build_prompt(["甲", "丙"]))

    def test_partial_corpus_without_explicit_subset_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])

            with self.assertRaisesRegex(
                ValueError, "allowed only when corpus_manifest.json"
            ):
                ROOTSCorpusRetriever(root, expected_classes=2)

    def test_subset_manifest_requires_all_binding_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])
            complete = self._write_subset_manifest(root, checkpoint, ["甲"])

            for missing_field in (
                "corpus_entry_count",
                "visual_checkpoint_sha256",
                "sample_scope",
            ):
                with self.subTest(missing_field=missing_field):
                    manifest = dict(complete)
                    manifest.pop(missing_field)
                    (root / "corpus_manifest.json").write_text(
                        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
                    )
                    with self.assertRaises(ValueError):
                        ROOTSCorpusRetriever(
                            root,
                            expected_classes=2,
                            visual_checkpoint=checkpoint,
                        )

    def test_subset_manifest_is_bound_to_actual_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"actual visual checkpoint")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])
            self._write_subset_manifest(
                root,
                checkpoint,
                ["甲"],
                visual_checkpoint_sha256="0" * 64,
            )

            with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
                ROOTSCorpusRetriever(
                    root,
                    expected_classes=2,
                    visual_checkpoint=checkpoint,
                )

    def test_subset_manifest_validates_sample_scope_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])
            complete = self._write_subset_manifest(root, checkpoint, ["甲"])

            invalid_scopes = (
                {"sample_count": 100, "samples_manifest_sha256": "1" * 64},
                {"split": "test", "samples_manifest_sha256": "1" * 64},
                {"split": "test", "sample_count": 100},
            )
            for sample_scope in invalid_scopes:
                with self.subTest(sample_scope=sample_scope):
                    manifest = dict(complete)
                    manifest["sample_scope"] = sample_scope
                    (root / "corpus_manifest.json").write_text(
                        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
                    )
                    with self.assertRaises(ValueError):
                        ROOTSCorpusRetriever(
                            root,
                            expected_classes=2,
                            visual_checkpoint=checkpoint,
                        )

    def test_subset_rejects_unknown_corpus_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n丁:未知标签\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙", "丙"])
            self._write_subset_manifest(root, checkpoint, ["甲", "丁"])

            with self.assertRaisesRegex(ValueError, "absent from labels.json"):
                ROOTSCorpusRetriever(
                    root,
                    expected_classes=3,
                    visual_checkpoint=checkpoint,
                )

    def test_subset_rejects_wrong_entry_and_coverage_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])
            manifest = self._write_subset_manifest(
                root,
                checkpoint,
                ["甲"],
                corpus_entry_count=2,
            )

            with self.assertRaisesRegex(ValueError, "entry count mismatch"):
                ROOTSCorpusRetriever(
                    root,
                    expected_classes=2,
                    visual_checkpoint=checkpoint,
                )

            manifest["corpus_entry_count"] = 1
            manifest["coverage_labels_sha256"] = "0" * 64
            (root / "corpus_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "coverage label hash mismatch"):
                ROOTSCorpusRetriever(
                    root,
                    expected_classes=2,
                    visual_checkpoint=checkpoint,
                )

    def test_missing_actual_top_k_class_fails_get_and_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "visual.safetensors"
            checkpoint.write_bytes(b"visual checkpoint fixture")
            (root / "roots_corpus_group_000.txt").write_text(
                "甲:描述一\n", encoding="utf-8"
            )
            self._write_labels(root, ["甲", "乙"])
            self._write_subset_manifest(root, checkpoint, ["甲"])
            corpus = ROOTSCorpusRetriever(
                root,
                expected_classes=2,
                visual_checkpoint=checkpoint,
            )

            with self.assertRaisesRegex(KeyError, "required visual Top-K class"):
                corpus.get("乙")
            with self.assertRaisesRegex(KeyError, "required visual Top-K classes"):
                corpus.build_prompt(["甲", "乙"])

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
            self.assertEqual(manifest["coverage_mode"], "full")
            self.assertEqual(manifest["corpus_entry_count"], 4)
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
