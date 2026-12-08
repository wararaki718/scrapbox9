from sklearn.preprocessing import MultiLabelBinarizer

from schema import Tweet


class Postprocessor:
    def __init__(self, categories: list[str]) -> None:
        self._mlb = MultiLabelBinarizer(classes=categories)

    def fit(self, categories: list[str]) -> None:
        self._mlb.fit([categories])

    def transform(
        self,
        batches: list[list[Tweet]],
        batch_predictions: list[dict[int, list[str]]],
    ) -> list[list[int]]:
        predictions: list[list[str]] = []
        for batch, id2labels in zip(batches, batch_predictions, strict=True):
            for tweet in batch:
                # tweets that stayed unclassified after all retries are treated as having no labels
                predictions.append(id2labels.get(tweet.tweet_id, []))
        results: list[list[int]] = self._mlb.transform(predictions).tolist()
        return results
