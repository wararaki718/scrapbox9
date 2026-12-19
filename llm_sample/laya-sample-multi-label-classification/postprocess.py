class Postprocessor:
    def __init__(self, positive_label: str = "該当") -> None:
        self._positive_label = positive_label

    def transform(
        self,
        results: dict,
        labels: dict[str, str],
    ) -> tuple[list[str], dict[str, float]]:
        predictions: list[str] = []
        probabilities: dict[str, float] = {}
        for label in labels.keys():
            answer = results["answers"][label]
            probability = answer["probabilities"][self._positive_label]
            probabilities[label] = probability

            if self._positive_label == answer["choice"]:
                predictions.append(label)

        return predictions, probabilities
