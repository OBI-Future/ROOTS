"""Serializable data contracts shared by the ROOTS modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CorpusEntry:
    """One exact label-to-description record loaded from the runtime corpus."""

    class_name: str
    description: str
    source: str


@dataclass(frozen=True)
class VisualCandidate:
    """A ranked visual prediction enriched with its matching corpus entry."""

    rank: int
    class_id: int
    class_name: str
    probability: float
    corpus: CorpusEntry


@dataclass(frozen=True)
class ROOTSPrediction:
    """Offline prediction record including prompt details for reproducibility."""

    image: str
    prediction: str | None
    raw_response: str
    visual_top5: tuple[VisualCandidate, ...]
    prompt: str
    timings_seconds: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return this prediction and its nested records as plain dictionaries."""

        return asdict(self)
