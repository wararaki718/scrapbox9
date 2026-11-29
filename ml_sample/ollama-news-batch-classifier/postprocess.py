from schema import BatchClassificationResult

def postprocess(result: BatchClassificationResult) -> list[str]:
    return [r.category for r in result.results]
