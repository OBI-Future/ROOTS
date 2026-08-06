"""Exact class-to-corpus retrieval for the ROOTS visual Top-5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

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

    def __init__(self, corpus_dir: str | Path, expected_classes: int = 1771) -> None:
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
        entries = set(self._entries)
        labels = set(names)
        if labels != entries:
            raise ValueError(
                "labels.json and corpus entries differ: "
                f"missing={sorted(entries - labels)[:10]}, "
                f"extra={sorted(labels - entries)[:10]}"
            )
        declared_hash = payload.get("ordering_sha256")
        actual_hash = self._labels_digest(names)
        if declared_hash is not None and declared_hash != actual_hash:
            raise ValueError(
                "labels.json ordering hash mismatch: "
                f"declared={declared_hash}, actual={actual_hash}"
            )
        return names

    def get(self, class_name: str) -> CorpusEntry:
        """Return the corpus entry for one class name."""

        try:
            return self._entries[class_name]
        except KeyError as error:
            raise KeyError(f"No corpus entry for visual class {class_name!r}") from error

    def build_prompt(self, class_names: list[str] | tuple[str, ...]) -> str:
        """Build the vision-language prompt for the ordered candidate classes."""

        lines = ["参考以下描述，结合图片识别甲骨文字："]
        for class_name in class_names:
            entry = self.get(class_name)
            lines.append(f"{entry.class_name}:{entry.description}")
        return "\n".join(lines)
