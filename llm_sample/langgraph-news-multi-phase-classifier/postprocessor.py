class Postprocessor:
    def __init__(self, fallback_label: str = "unknown") -> None:
        self._fallback_label = fallback_label

    def transform(self, predictions: list[str | None]) -> list[str]:
        y_preds = [label if label is not None else self._fallback_label for label in predictions]

        n_missing = sum(label is None for label in predictions)
        if n_missing > 0:
            print(f"[postprocess] {n_missing} items were not classified; filled with '{self._fallback_label}'")
        return y_preds
