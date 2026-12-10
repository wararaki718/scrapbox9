from sklearn.metrics import accuracy_score, f1_score


class Evaluator:
    def __init__(self, labels: list[str]) -> None:
        self._labels = labels

    def evaluate(self, y_true: list[str], y_preds: list[str]) -> dict[str, float]:
        return {
            "accuracy": float(accuracy_score(y_true, y_preds)),
            "macro_f1": float(f1_score(y_true, y_preds, labels=self._labels, average="macro", zero_division=0)),
        }
