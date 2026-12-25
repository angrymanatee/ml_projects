from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


@dataclass(frozen=True, slots=True)
class FraudMetrics:
    fraction_true: float
    ROC_AUC: float
    average_precision: float
    log_loss: float
    brier_score_loss: float

    def to_dict(self, prefix: str = "") -> dict[str, float]:
        if prefix and not prefix.endswith("_"):
            prefix = f"{prefix}_"
        return {f"{prefix}{key}": value for key, value in asdict(self).items()}


def get_metrics(true_output: np.ndarray, predicted_output: np.ndarray) -> FraudMetrics:
    return FraudMetrics(
        fraction_true=true_output.mean(),
        ROC_AUC=cast(float, roc_auc_score(true_output, predicted_output)),
        average_precision=float(average_precision_score(true_output, predicted_output)),
        log_loss=float(log_loss(true_output, predicted_output)),
        brier_score_loss=float(brier_score_loss(true_output, predicted_output)),
    )
