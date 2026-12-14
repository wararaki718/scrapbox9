from schema import BatchClassificationResult

class Postprocessor:
    def transform(self, results: list[BatchClassificationResult]) -> list[str]:
        y_preds = []
        for result in results:
            for r in result.results:
                y_preds.append(r.category)
        return y_preds
