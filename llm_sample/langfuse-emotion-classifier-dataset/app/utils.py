from langfuse.experiment import ExperimentResult

DATASET_NAME = "emotion-classification-semeval2018"

EMOTION_COLUMNS = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "love", "optimism", "pessimism", "sadness", "surprise", "trust",
]


def summarize(result: ExperimentResult) -> dict[str, float]:
    # item-level scores are averaged over items, run-level scores are used as they are
    scores: dict[str, list[float]] = {}
    for item_result in result.item_results:
        for evaluation in item_result.evaluations:
            scores.setdefault(evaluation.name, []).append(float(evaluation.value))
    summary = {name: sum(values) / len(values) for name, values in scores.items()}
    summary.update({evaluation.name: float(evaluation.value) for evaluation in result.run_evaluations})
    return summary


def print_comparison(summaries: dict[str, dict[str, float]]) -> None:
    versions = list(summaries)
    metrics = list(dict.fromkeys(name for summary in summaries.values() for name in summary))
    show_diff = len(versions) >= 2

    header = f"{'metric':<16}" + "".join(f"{version:>10}" for version in versions)
    if show_diff:
        header += f"{'diff':>10}"
    print(header)
    print("-" * len(header))
    for metric in metrics:
        values = [summaries[version].get(metric) for version in versions]
        row = f"{metric:<16}" + "".join(f"{v:>10.3f}" if v is not None else f"{'-':>10}" for v in values)
        if show_diff and values[0] is not None and values[-1] is not None:
            # diff = last version - first version (e.g. v2 - v1)
            row += f"{values[-1] - values[0]:>+10.3f}"
        print(row)
