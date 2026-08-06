"""Dataset discovery and validation for superclass generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class DatasetClass:
    """One class name and its deterministically sorted image paths."""

    name: str
    image_paths: tuple[Path, ...]


@dataclass(frozen=True)
class DatasetInventory:
    """A validated dataset split whose classes are stored in path-sorted order."""

    dataset_root: Path
    source_split: Path
    classes: tuple[DatasetClass, ...]

    @property
    def total_images(self) -> int:
        """Return the number of discovered images across all classes."""

        return sum(len(item.image_paths) for item in self.classes)


def _images_under(class_dir: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    )


def scan_dataset(
    dataset_root: str | Path,
    split: str = "train",
    min_samples_per_class: int = 1,
    require_reference_splits: bool = True,
) -> DatasetInventory:
    """Validate a split-based dataset and return a deterministic inventory.

    Immediate class directories and recursively discovered image paths are
    path-sorted; this order defines downstream feature rows. When requested,
    the dataset must also contain the reference train, val, and test directories.
    """

    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    if min_samples_per_class <= 0:
        raise ValueError("min_samples_per_class must be positive")

    split_path = Path(split)
    if (
        not split
        or split_path.is_absolute()
        or len(split_path.parts) != 1
        or split_path.name in {".", ".."}
    ):
        raise ValueError("split must be one directory name below dataset_root")

    if require_reference_splits:
        missing = [name for name in ("train", "val", "test") if not (root / name).is_dir()]
        if missing:
            raise ValueError(
                f"Dataset must contain train/val/test directories; missing: {missing}"
            )

    source_split = (root / split_path).resolve()
    # Resolve first so a split symlink cannot escape dataset_root.
    # 先解析真实路径，防止 split 或符号链接越出数据集根目录。
    try:
        source_split.relative_to(root)
    except ValueError as error:
        raise ValueError("Dataset split resolves outside dataset_root") from error
    if not source_split.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {source_split}")

    class_dirs = sorted(path for path in source_split.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class directories found in: {source_split}")

    classes = []
    insufficient = []
    for class_dir in class_dirs:
        if any(separator in class_dir.name for separator in (":", "：", "\n", "\r")):
            raise ValueError(
                f"Class directory name contains a reserved corpus separator: {class_dir.name!r}"
            )
        image_paths = _images_under(class_dir)
        if len(image_paths) < min_samples_per_class:
            insufficient.append((class_dir.name, len(image_paths)))
            continue
        classes.append(DatasetClass(class_dir.name, image_paths))

    if insufficient:
        preview = ", ".join(f"{name}({count})" for name, count in insufficient[:10])
        raise ValueError(
            f"{len(insufficient)} classes have fewer than {min_samples_per_class} images: {preview}"
        )
    if len(classes) < 2:
        raise ValueError("At least two non-empty classes are required")

    return DatasetInventory(root, source_split, tuple(classes))
