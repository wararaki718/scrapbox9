from schema import BatchClassificationResult

def postprocess(results: list[BatchClassificationResult]) -> list[str]:
    y_preds = []
    for result in results:
        for r in result.results:
            y_preds.append(r.category)
    return y_preds
