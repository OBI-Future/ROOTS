"""Hierarchical superclass generation and mapping export."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .features import load_feature_archive


def _cluster_centroid(features: np.ndarray, labels: np.ndarray, cluster_id: int) -> np.ndarray:
    return features[labels == cluster_id].mean(axis=0)


def _merge_small_superclasses(
    features: np.ndarray,
    sample_counts: np.ndarray,
    labels: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, list[dict]]:
    if min_samples <= 0:
        return labels, []
    labels = labels.copy()
    merge_log = []

    while True:
        unique = sorted(int(item) for item in np.unique(labels))
        totals = {
            cluster_id: int(sample_counts[labels == cluster_id].sum())
            for cluster_id in unique
        }
        small = [cluster_id for cluster_id in unique if totals[cluster_id] < min_samples]
        if not small or len(unique) == 1:
            break

        source = min(small, key=lambda cluster_id: (totals[cluster_id], cluster_id))
        source_center = _cluster_centroid(features, labels, source)
        preferred = [
            cluster_id
            for cluster_id in unique
            if cluster_id != source and totals[cluster_id] >= min_samples
        ]
        candidates = preferred or [cluster_id for cluster_id in unique if cluster_id != source]
        distances = [
            (
                float(np.linalg.norm(source_center - _cluster_centroid(features, labels, target))),
                target,
            )
            for target in candidates
        ]
        distance, target = min(distances)
        labels[labels == source] = target
        merge_log.append(
            {
                "from_superclass": source,
                "to_superclass": target,
                "from_samples": totals[source],
                "distance": distance,
            }
        )
    return labels, merge_log


def _statistics(superclass_info: dict[str, dict], fine_class_count: int) -> dict:
    samples = [int(item["total_samples"]) for item in superclass_info.values()]
    classes = [int(item["class_count"]) for item in superclass_info.values()]

    def describe(values: list[int]) -> dict:
        """Return stable descriptive statistics for one count distribution."""

        array = np.asarray(values, dtype=np.float64)
        return {
            "min": int(array.min()),
            "max": int(array.max()),
            "mean": float(array.mean()),
            "std": float(array.std()),
            "median": float(np.median(array)),
        }

    return {
        "total_fine_classes": fine_class_count,
        "total_superclasses": len(superclass_info),
        "total_samples": int(sum(samples)),
        "samples_per_superclass": describe(samples),
        "classes_per_superclass": describe(classes),
    }


def generate_superclasses(
    feature_archive: str | Path,
    mapping_output: str | Path,
    summary_output: str | Path,
    target_superclasses: int = 80,
    min_samples_per_superclass: int = 100,
    linkage_method: str = "ward",
    metric: str = "euclidean",
) -> dict:
    """Cluster class centroids and export JSON mapping and CSV summary files.

    The input archive contains row-aligned class names, centroid features, and
    sample counts. Final cluster IDs are remapped in sorted order to dense,
    zero-based IDs, and member names and CSV rows are emitted in stable order.
    The returned dictionary is the document written to mapping_output.
    """

    class_names, features, sample_counts = load_feature_archive(feature_archive)
    if not 1 < target_superclasses <= len(class_names):
        raise ValueError(
            f"target_superclasses must be between 2 and {len(class_names)}"
        )
    if linkage_method == "ward" and metric != "euclidean":
        raise ValueError("Ward linkage requires Euclidean distance")
    if linkage_method not in {"ward", "average", "complete", "single"}:
        raise ValueError(f"Unsupported linkage method: {linkage_method}")
    if metric not in {"euclidean", "cosine"}:
        raise ValueError(f"Unsupported distance metric: {metric}")

    distances = pdist(features, metric=metric)
    tree = linkage(distances, method=linkage_method)
    labels = fcluster(tree, target_superclasses, criterion="maxclust").astype(np.int64)
    initial_count = int(len(np.unique(labels)))
    labels, merge_log = _merge_small_superclasses(
        features, sample_counts, labels, min_samples_per_superclass
    )

    remap = {old: new for new, old in enumerate(sorted(int(x) for x in np.unique(labels)))}
    labels = np.asarray([remap[int(label)] for label in labels], dtype=np.int64)
    mapping = {}
    grouped: dict[int, dict] = defaultdict(
        lambda: {"member_classes": [], "total_samples": 0, "class_count": 0}
    )
    for class_name, sample_count, superclass_id in zip(
        class_names, sample_counts.tolist(), labels.tolist(), strict=True
    ):
        mapping[class_name] = {
            "superclass_id": superclass_id,
            "sample_count": int(sample_count),
        }
        grouped[superclass_id]["member_classes"].append(class_name)
        grouped[superclass_id]["total_samples"] += int(sample_count)
        grouped[superclass_id]["class_count"] += 1

    superclass_info = {
        str(superclass_id): {
            "superclass_id": superclass_id,
            "member_classes": sorted(info["member_classes"]),
            "total_samples": info["total_samples"],
            "class_count": info["class_count"],
        }
        for superclass_id, info in sorted(grouped.items())
    }
    result = {
        "schema_version": 1,
        # Keep generated metadata relocatable and avoid leaking local paths.
        # 生成物只记录文件名，不泄露本机绝对路径。
        "feature_archive": Path(feature_archive).name,
        "clustering": {
            "linkage": linkage_method,
            "metric": metric,
            "target_superclasses": target_superclasses,
            "initial_superclasses": initial_count,
            "min_samples_per_superclass": min_samples_per_superclass,
        },
        "mapping": mapping,
        "superclass_info": superclass_info,
        "statistics": _statistics(superclass_info, len(class_names)),
        "merge_log": merge_log,
    }

    mapping_path = Path(mapping_output).expanduser().resolve()
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary_path = Path(summary_output).expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["superclass_id", "class_count", "total_samples", "member_classes"]
        )
        for superclass_id, info in superclass_info.items():
            writer.writerow(
                [
                    superclass_id,
                    info["class_count"],
                    info["total_samples"],
                    " ".join(info["member_classes"]),
                ]
            )
    return result
