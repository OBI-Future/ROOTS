"""Generate and install mapping-derived corpus files consumed by ROOTS."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from ..corpus_retriever import ROOTSCorpusRetriever

CORPUS_PATTERN = "roots_corpus_group_*.txt"
LABELS_FILENAME = "labels.json"


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one release artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mapping(path: str | Path) -> dict:
    """Load a mapping JSON document and validate its class assignments."""

    mapping_path = Path(path).expanduser().resolve()
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Superclass mapping not found: {mapping_path}")
    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    required = {"mapping", "superclass_info", "statistics"}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"Superclass mapping is missing fields: {missing}")
    if not data["mapping"] or not data["superclass_info"]:
        raise ValueError("Superclass mapping is empty")
    declared_members = {
        str(class_name)
        for info in data["superclass_info"].values()
        for class_name in info.get("member_classes", [])
    }
    mapped_classes = set(data["mapping"])
    if declared_members != mapped_classes:
        raise ValueError(
            "Superclass membership does not match mapping keys: "
            f"missing={sorted(mapped_classes - declared_members)[:10]}, "
            f"extra={sorted(declared_members - mapped_classes)[:10]}"
        )
    invalid_names = sorted(
        name
        for name in mapped_classes
        if any(separator in name for separator in (":", "：", "\n", "\r"))
    )
    if invalid_names:
        raise ValueError(f"Mapping contains invalid class names: {invalid_names[:10]}")
    mismatched = []
    for class_name, record in data["mapping"].items():
        superclass_id = str(record.get("superclass_id"))
        info = data["superclass_info"].get(superclass_id)
        if info is None or class_name not in info.get("member_classes", []):
            mismatched.append(class_name)
    if mismatched:
        raise ValueError(
            f"Mapping contains inconsistent superclass assignments: {mismatched[:10]}"
        )
    return data


def _load_descriptions(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    description_path = Path(path).expanduser().resolve()
    data = json.loads(description_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Description JSON must be an object of class-name to text")
    return {
        str(class_name): " ".join(str(description).split())
        for class_name, description in data.items()
        if " ".join(str(description).split())
    }


def _mapping_description(class_name: str, superclass_id: int, info: dict) -> str:
    members = [name for name in info["member_classes"] if name != class_name]
    preview = "、".join(f"「{name}」" for name in members[:12]) or "无"
    suffix = "等" if len(members) > 12 else ""
    return (
        f"候选字符为「{class_name}」，属于视觉超类 {superclass_id:03d}。"
        f"该组包含 {info['class_count']} 个字符、{info['total_samples']} 个样本；"
        f"同组其他字符包括 {preview}{suffix}。"
    )


def build_runtime_corpus(
    mapping_path: str | Path,
    output_dir: str | Path,
    descriptions_path: str | Path | None = None,
) -> dict:
    """Build deterministically ordered runtime corpus and metadata files.

    Superclass files are ordered by numeric ID and their entries by class name.
    The function writes one roots_corpus_group_*.txt file per superclass, plus
    labels.json and corpus_manifest.json, then returns the manifest.
    """

    mapping_source = Path(mapping_path).expanduser().resolve()
    mapping_data = load_mapping(mapping_source)
    descriptions = _load_descriptions(descriptions_path)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Delete only files owned by this generator; never recurse through output.
    # 只删除本生成器的精确文件模式，绝不递归删除输出目录。
    for stale in output.glob(CORPUS_PATTERN):
        stale.unlink()

    used_custom = 0
    for superclass_id_text, info in sorted(
        mapping_data["superclass_info"].items(), key=lambda item: int(item[0])
    ):
        superclass_id = int(superclass_id_text)
        lines = []
        for class_name in sorted(info["member_classes"]):
            description = descriptions.get(class_name)
            if description:
                used_custom += 1
            else:
                description = _mapping_description(class_name, superclass_id, info)
            lines.append(f"{class_name}:{description}")
        (output / f"roots_corpus_group_{superclass_id:03d}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # The visual class index is a versioned model interface.  Persist a stable
    # ordering rather than deriving it from filesystem traversal at runtime.
    # 视觉类别索引是版本化模型接口，必须显式保存稳定顺序。
    class_names = sorted(str(name) for name in mapping_data["mapping"])
    canonical_labels = ("\n".join(class_names) + "\n").encode("utf-8")
    labels = {
        "schema_version": 1,
        "class_count": len(class_names),
        "class_names": class_names,
        "ordering_sha256": hashlib.sha256(canonical_labels).hexdigest(),
    }
    (output / LABELS_FILENAME).write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    corpus_files = sorted(output.glob(CORPUS_PATTERN), key=lambda path: path.name)
    file_records = []
    for path in corpus_files:
        record_count = sum(
            bool(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
        )
        file_records.append(
            {
                "relative_path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
                "record_count": record_count,
            }
        )
    aggregate_input = "".join(
        f"{record['sha256']}  {record['relative_path']}\n" for record in file_records
    ).encode("utf-8")
    aggregate_sha256 = hashlib.sha256(aggregate_input).hexdigest()
    mapping_sha256 = _sha256_file(mapping_source)
    manifest = {
        "schema_version": 1,
        "corpus_version": f"sha256-{aggregate_sha256[:16]}",
        # A basename is sufficient provenance without leaking the build host.
        # 仅记录文件名，避免泄露构建主机绝对路径。
        "source_mapping": mapping_source.name,
        "source_mapping_sha256": mapping_sha256,
        "source_ids": [f"mapping-sha256:{mapping_sha256}"],
        "coverage_mode": "full",
        "corpus_entry_count": len(class_names),
        "superclass_count": len(mapping_data["superclass_info"]),
        "class_count": len(mapping_data["mapping"]),
        "unique_class_count": len(class_names),
        "custom_description_count": used_custom,
        "mapping_description_count": len(mapping_data["mapping"]) - used_custom,
        "corpus_pattern": CORPUS_PATTERN,
        "labels_file": LABELS_FILENAME,
        "ordered_labels_sha256": labels["ordering_sha256"],
        "aggregate_sha256": aggregate_sha256,
        "aggregate_algorithm": (
            "sha256(UTF-8 concatenation of '<file_sha256>  <relative_path>\\n' "
            "for files sorted by relative_path)"
        ),
        "files": file_records,
    }
    (output / "corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    validate_runtime_corpus(output, mapping_source)
    return manifest


def validate_runtime_corpus(
    corpus_dir: str | Path,
    mapping_path: str | Path,
) -> dict:
    """Validate corpus coverage, filenames, and superclass placement."""

    mapping_data = load_mapping(mapping_path)
    expected = set(mapping_data["mapping"])
    retriever = ROOTSCorpusRetriever(corpus_dir, expected_classes=len(expected))
    actual = set(retriever.class_names)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(
            f"Corpus classes do not match mapping: missing={missing[:10]}, extra={extra[:10]}"
        )
    expected_files = {
        f"roots_corpus_group_{int(superclass_id):03d}.txt"
        for superclass_id in mapping_data["superclass_info"]
    }
    actual_files = {path.name for path in Path(corpus_dir).glob(CORPUS_PATTERN)}
    if actual_files != expected_files:
        raise ValueError(
            "Corpus files do not match superclass IDs: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"extra={sorted(actual_files - expected_files)}"
        )
    misplaced = []
    for class_name, record in mapping_data["mapping"].items():
        expected_source = (
            f"roots_corpus_group_{int(record['superclass_id']):03d}.txt"
        )
        actual_source = retriever.get(class_name).source
        if actual_source != expected_source:
            misplaced.append(
                f"{class_name}({actual_source}->{expected_source})"
            )
    if misplaced:
        raise ValueError(f"Corpus classes are assigned to wrong files: {misplaced[:10]}")
    return {
        "class_count": len(actual),
        "superclass_file_count": len(actual_files),
        "status": "ok",
    }


def install_runtime_corpus(
    source_dir: str | Path,
    target_dir: str | Path,
    mapping_path: str | Path,
    force: bool = False,
) -> dict:
    """Validate and copy generated corpus artifacts into a runtime directory.

    Existing generator-owned group files are replaced only when force is true.
    The returned dictionary is the validation summary for the target.
    """

    source = Path(source_dir).expanduser().resolve()
    target = Path(target_dir).expanduser().resolve()
    validate_runtime_corpus(source, mapping_path)
    target.mkdir(parents=True, exist_ok=True)
    existing = list(target.glob(CORPUS_PATTERN))
    if existing and not force:
        raise FileExistsError(
            f"Runtime corpus already contains {len(existing)} files; "
            "use --force-install to replace them"
        )
    if force:
        # As above, removal is constrained to generator-owned corpus filenames.
        # 强制安装也只替换生成器所有的语料文件。
        for path in existing:
            path.unlink()
    for path in source.glob(CORPUS_PATTERN):
        shutil.copy2(path, target / path.name)
    for metadata_name in (LABELS_FILENAME, "corpus_manifest.json"):
        metadata = source / metadata_name
        if metadata.is_file():
            shutil.copy2(metadata, target / metadata.name)
    return validate_runtime_corpus(target, mapping_path)
