from schema import News, CATEGORY_LABEL_MAP


class Postprocessor:
    def __init__(self, fallback_label: str = "unknown") -> None:
        self._fallback_label = fallback_label

    def transform(
        self,
        news_batches: list[list[News]],
        batch_predictions: list[dict[int, str]],
    ) -> list[str]:
        # follow the input order so that y_preds stays aligned with y_true
        y_preds = []
        n_missing = 0
        for items, predictions in zip(news_batches, batch_predictions):
            for item in items:
                if item.item_id in predictions:
                    label = predictions[item.item_id]
                    y_preds.append(CATEGORY_LABEL_MAP.get(label, self._fallback_label))
                else:
                    y_preds.append(self._fallback_label)
                    n_missing += 1

        if n_missing > 0:
            print(f"[postprocess] {n_missing} items were not classified; filled with '{self._fallback_label}'")
        return y_preds
