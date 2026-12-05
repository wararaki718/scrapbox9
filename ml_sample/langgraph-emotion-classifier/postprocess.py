from sklearn.preprocessing import MultiLabelBinarizer

from schema import BatchClassificationResult, Tweet


class Postprocessor:
    def __init__(self, categories: list[str]) -> None:
        self._mlb = MultiLabelBinarizer(classes=categories)

    def fit(self, categories: list[str]) -> None:
        self._mlb.fit([categories])

    def transform(
        self,
        batches: list[list[Tweet]],
        outputs: list[BatchClassificationResult],
    ) -> list[list[int]]:
        predictions: list[list[str]] = []
        for batch, output in zip(batches, outputs, strict=True):
            id2labels = {result.id: result.labels for result in output.results}
            for tweet in batch:
                labels = id2labels.get(tweet.tweet_id, [])
                predictions.append(list(dict.fromkeys(labels)))
        results: list[list[int]] = self._mlb.transform(predictions).tolist()
        return results
