from typing import Any

from langfuse import Evaluation
from langfuse.experiment import ExperimentItemResult
from sklearn.metrics import accuracy_score, f1_score


class RunMetricsEvaluator:
    def __init__(self, labels: list[str]) -> None:
        self._labels = labels

    def evaluate(self, *, item_results: list[ExperimentItemResult], **kwargs: Any) -> list[Evaluation]:
        y_true = [r.item.expected_output["category"] for r in item_results]
        y_preds = [(r.output or {}).get("category") for r in item_results]

        return [
            Evaluation(name="accuracy", value=float(accuracy_score(y_true, y_preds))),
            Evaluation(name="macro_f1", value=float(f1_score(y_true, y_preds, labels=self._labels, average="macro", zero_division=0))),
        ]
