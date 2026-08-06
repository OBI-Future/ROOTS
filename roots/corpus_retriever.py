"""Exact class-to-corpus retrieval for the ROOTS visual Top-5."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .schemas import CorpusEntry


class ROOTSCorpusRetriever:
    """Load a versioned label order and the matching runtime descriptions.

    Class order is a model interface, not an implementation detail: index *i*
    in the visual checkpoint must always refer to index *i* in ``labels.json``.
    Sorting corpus keys at runtime can silently change that contract, so public
    releases require an explicit label file next to the corpus groups.
    """

    FILE_PATTERN = "roots_corpus_group_*.txt"
    LABELS_FILENAME = "labels.json"
    MANIFEST_FILENAME = "corpus_manifest.json"
    SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

    def __init__(
        self,
        corpus_dir: str | Path,
        expected_classes: int = 1771,
        visual_checkpoint: str | Path | None = None,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.expected_classes = expected_classes
        self._entries = self._load_entries()
        self.class_names = self._load_class_names()
        self.labels_sha256 = self._labels_digest(self.class_names)
        if len(self.class_names) != expected_classes:
            raise RuntimeError(
                f"Corpus has {len(self.class_names)} unique classes; "
                f"expected {expected_classes}"
            )
        self.manifest = self._load_manifest()
        self.coverage_mode = self._validate_coverage(visual_checkpoint)
        self.corpus_entry_count = len(self._entries)

    def _load_entries(self) -> dict[str, CorpusEntry]:
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {self.corpus_dir}")

        files = sorted(self.corpus_dir.glob(self.FILE_PATTERN))
        if not files:
            raise RuntimeError(
                f"No corpus files matching {self.FILE_PATTERN} in {self.corpus_dir}"
            )

        entries: dict[str, CorpusEntry] = {}
        for path in files:
            for line_number, raw_line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = raw_line.strip()
                if not line:
                    continue
                separator = ":" if ":" in line else "：" if "：" in line else None
                if separator is None:
                    raise ValueError(f"Malformed corpus row: {path}:{line_number}")
                class_name, description = line.split(separator, 1)
                class_name = class_name.strip()
                description = description.strip()
                if not class_name or not description:
                    raise ValueError(f"Empty corpus field: {path}:{line_number}")
                if class_name in entries:
                    previous = entries[class_name].source
                    raise ValueError(
                        f"Duplicate corpus class {class_name!r}: {previous}, {path.name}"
                    )
                entries[class_name] = CorpusEntry(
                    class_name=class_name,
                    description=description,
                    source=path.name,
                )
        return entries

    @staticmethod
    def _labels_digest(class_names: tuple[str, ...]) -> str:
        canonical = ("\n".join(class_names) + "\n").encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_class_names(self) -> tuple[str, ...]:
        labels_path = self.corpus_dir / self.LABELS_FILENAME
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"Versioned label order not found: {labels_path}. "
                "Generate or download labels.json with the matching checkpoint."
            )
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError(f"Unsupported labels schema: {labels_path}")
        raw_names = payload.get("class_names")
        if not isinstance(raw_names, list) or not all(
            isinstance(item, str) and item for item in raw_names
        ):
            raise ValueError(f"labels.json must contain a non-empty string list: {labels_path}")
        names = tuple(raw_names)
        if len(names) != len(set(names)):
            raise ValueError(f"labels.json contains duplicate class names: {labels_path}")
        declared_hash = payload.get("ordering_sha256")
        actual_hash = self._labels_digest(names)
        if declared_hash is not None and declared_hash != actual_hash:
            raise ValueError(
                "labels.json ordering hash mismatch: "
                f"declared={declared_hash}, actual={actual_hash}"
            )
        return names

    def _load_manifest(self) -> dict[str, Any] | None:
        manifest_path = self.corpus_dir / self.MANIFEST_FILENAME
        if not manifest_path.is_file():
            return None
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError(f"Unsupported corpus manifest schema: {manifest_path}")
        return payload

    @classmethod
    def _require_sha256(cls, value: Any, field: str) -> str:
        if not isinstance(value, str) or cls.SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"{field} must be a lowercase 64-character SHA-256")
        return value

    def _validate_subset_manifest(
        self,
        manifest: dict[str, Any],
        visual_checkpoint: str | Path | None,
    ) -> None:
        declared_count = manifest.get("corpus_entry_count")
        if (
            not isinstance(declared_count, int)
            or isinstance(declared_count, bool)
            or declared_count <= 0
        ):
            raise ValueError(
                "Subset corpus manifest must declare a positive integer "
                "corpus_entry_count"
            )
        if declared_count != len(self._entries):
            raise ValueError(
                "Subset corpus entry count mismatch: "
                f"declared={declared_count}, actual={len(self._entries)}"
            )

        declared_checkpoint_sha256 = self._require_sha256(
            manifest.get("visual_checkpoint_sha256"),
            "visual_checkpoint_sha256",
        )
        if visual_checkpoint is None:
            raise ValueError(
                "Subset corpus validation requires the actual visual checkpoint path"
            )
        checkpoint_path = Path(visual_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Visual checkpoint for subset corpus not found: {checkpoint_path}"
            )
        actual_checkpoint_sha256 = self._file_sha256(checkpoint_path)
        if declared_checkpoint_sha256 != actual_checkpoint_sha256:
            raise ValueError(
                "Subset corpus visual checkpoint hash mismatch: "
                f"declared={declared_checkpoint_sha256}, "
                f"actual={actual_checkpoint_sha256}"
            )

        sample_scope = manifest.get("sample_scope")
        if not isinstance(sample_scope, dict):
            raise ValueError("Subset corpus manifest must declare sample_scope")
        split = sample_scope.get("split")
        sample_count = sample_scope.get("sample_count")
        if not isinstance(split, str) or not split.strip():
            raise ValueError("sample_scope.split must be a non-empty string")
        if (
            not isinstance(sample_count, int)
            or isinstance(sample_count, bool)
            or sample_count <= 0
        ):
            raise ValueError("sample_scope.sample_count must be a positive integer")
        self._require_sha256(
            sample_scope.get("samples_manifest_sha256"),
            "sample_scope.samples_manifest_sha256",
        )

        declared_coverage_sha256 = manifest.get("coverage_labels_sha256")
        if declared_coverage_sha256 is not None:
            declared_coverage_sha256 = self._require_sha256(
                declared_coverage_sha256,
                "coverage_labels_sha256",
            )
            actual_coverage_sha256 = self._labels_digest(
                tuple(sorted(self._entries))
            )
            if declared_coverage_sha256 != actual_coverage_sha256:
                raise ValueError(
                    "Subset corpus coverage label hash mismatch: "
                    f"declared={declared_coverage_sha256}, "
                    f"actual={actual_coverage_sha256}"
                )

    def _validate_coverage(self, visual_checkpoint: str | Path | None) -> str:
        entries = set(self._entries)
        labels = set(self.class_names)
        unknown_entries = sorted(entries - labels)
        if unknown_entries:
            raise ValueError(
                "Corpus contains classes absent from labels.json: "
                f"unknown={unknown_entries[:10]}"
            )

        manifest_mode = None if self.manifest is None else self.manifest.get("coverage_mode")
        if manifest_mode not in (None, "full", "subset"):
            raise ValueError(
                "corpus_manifest.json coverage_mode must be 'full' or 'subset'"
            )
        if manifest_mode == "subset":
            assert self.manifest is not None
            self._validate_subset_manifest(self.manifest, visual_checkpoint)
            return "subset"

        missing_entries = sorted(labels - entries)
        if missing_entries:
            raise ValueError(
                "Partial corpus coverage is allowed only when corpus_manifest.json "
                "explicitly declares coverage_mode='subset' and its binding fields; "
                f"missing={missing_entries[:10]}"
            )
        return "full"

    def get(self, class_name: str) -> CorpusEntry:
        """Return the corpus entry for one class name."""

        try:
            return self._entries[class_name]
        except KeyError as error:
            raise KeyError(
                f"No corpus entry for required visual Top-K class {class_name!r}; "
                "the configured corpus cannot serve this prediction"
            ) from error

    def build_prompt(self, class_names: list[str] | tuple[str, ...]) -> str:
        """Build the vision-language prompt for the ordered candidate classes."""

        missing = [class_name for class_name in class_names if class_name not in self._entries]
        if missing:
            raise KeyError(
                "Corpus is missing required visual Top-K classes: "
                f"{list(dict.fromkeys(missing))}"
            )
        lines = ["参考以下描述，结合图片识别甲骨文字："]
        for class_name in class_names:
            entry = self.get(class_name)
            lines.append(f"{entry.class_name}:{entry.description}")
        return "\n".join(lines)
