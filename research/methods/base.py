"""Common output contract: decisions and continuous scores stay separate."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PredictionOutput:
    labels: np.ndarray
    scores: np.ndarray
    score_semantics: str
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self, row_count: int) -> "PredictionOutput":
        labels, scores = np.asarray(self.labels), np.asarray(self.scores)
        if labels.shape != (row_count,) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Predicted labels must be aligned binary decisions")
        if scores.shape != (row_count,) or not np.isfinite(scores).all():
            raise ValueError("Scores must be aligned, finite and one dimensional")
        if self.score_semantics not in {"outcome_probability", "decision_probability", "ranking_score"}:
            raise ValueError("Unrecognized score semantics")
        if self.score_semantics != "ranking_score" and ((scores < 0).any() or (scores > 1).any()):
            raise ValueError("Probability scores outside [0, 1] are invalid, not silently clipped")
        return self


def check_seed(value: int, name: str = "seed") -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < 2**31:
        raise ValueError(f"{name} must be an integer in [0, 2**31)")
    return int(value)
