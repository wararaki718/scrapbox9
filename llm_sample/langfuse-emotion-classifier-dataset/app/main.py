import argparse
from datetime import datetime

from dotenv import load_dotenv
from langfuse import get_client
from sklearn.preprocessing import MultiLabelBinarizer

from evaluators import ExactMatchEvaluator, JaccardEvaluator, RunMetricsEvaluator
from prompts import PROMPT_VERSIONS
from task import EmotionClassificationTask
from utils import DATASET_NAME, EMOTION_COLUMNS, print_comparison, summarize
from workflows import EmotionClassificationWorkflow


def main() -> None:
    parser = argparse.ArgumentParser(description="run the offline evaluation for each prompt version")
    parser.add_argument(
        "--prompt-versions",
        nargs="+",
        choices=PROMPT_VERSIONS,
        default=list(PROMPT_VERSIONS),
        help="prompt versions to evaluate (default: all versions, for before/after comparison)",
    )
    args = parser.parse_args()

    load_dotenv()
    langfuse = get_client()

    try:
        dataset = langfuse.get_dataset(DATASET_NAME)
    except Exception as e:
        raise SystemExit(
            f"dataset '{DATASET_NAME}' not found. run `python scripts/main.py` first. ({e})"
        )

    model_name = "qwen3:8b"
    max_attempts = 3

    # define evaluators
    exact_match_evaluator = ExactMatchEvaluator()
    jaccard_evaluator = JaccardEvaluator()
    multi_label_binarizer = MultiLabelBinarizer(classes=EMOTION_COLUMNS)
    multi_label_binarizer.fit([EMOTION_COLUMNS])
    run_metrics_evaluator = RunMetricsEvaluator(multi_label_binarizer)

    # run one experiment per prompt version under the same experiment name, so that the runs can be compared in Langfuse
    timestamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    summaries: dict[str, dict[str, float]] = {}
    for prompt_version in args.prompt_versions:
        workflow = EmotionClassificationWorkflow(
            categories=EMOTION_COLUMNS,
            model_name=model_name,
            max_attempts=max_attempts,
            prompt_version=prompt_version,
        )
        result = dataset.run_experiment(
            name="emotion-classifier",
            run_name=f"{prompt_version}-{model_name}-{timestamp}",
            description=f"offline evaluation of the emotion classifier (prompt {prompt_version})",
            task=EmotionClassificationTask(workflow),
            evaluators=[exact_match_evaluator.evaluate, jaccard_evaluator.evaluate],
            run_evaluators=[run_metrics_evaluator.evaluate],
            max_concurrency=2,
            metadata={
                "model_name": model_name,
                "categories": ", ".join(EMOTION_COLUMNS),
                "max_attempts": str(max_attempts),
                "prompt_version": prompt_version,
            },
        )
        print(result.format())
        summaries[prompt_version] = summarize(result)

    print()
    print_comparison(summaries)

    # send buffered traces before exit
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
