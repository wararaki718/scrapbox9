from typing import Any

from langfuse import Evaluation
from langfuse.experiment import ExperimentItemResult
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer


class RunMetricsEvaluator:
    def __init__(self, binarizer: MultiLabelBinarizer) -> None:
        self._mlb = binarizer

    def evaluate(self, *, item_results: list[ExperimentItemResult], **kwargs: Any) -> list[Evaluation]:
        Y = self._mlb.transform([r.item.expected_output["labels"] for r in item_results])
        Y_preds = self._mlb.transform([(r.output or {}).get("labels", []) for r in item_results])

        # Y / Y_preds are multi-label indicator matrices, so accuracy is the exact-match (subset) accuracy
        return [
            Evaluation(name="subset_accuracy", value=float(accuracy_score(Y, Y_preds))),
            Evaluation(name="micro_f1", value=float(f1_score(Y, Y_preds, average="micro", zero_division=0))),
            Evaluation(name="macro_f1", value=float(f1_score(Y, Y_preds, average="macro", zero_division=0))),
            Evaluation(name="samples_f1", value=float(f1_score(Y, Y_preds, average="samples", zero_division=0))),
        ]
