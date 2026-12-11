from datetime import datetime

from dotenv import load_dotenv
from langfuse import get_client
from sklearn.preprocessing import MultiLabelBinarizer

from evaluators import ExactMatchEvaluator, JaccardEvaluator, RunMetricsEvaluator
from task import EmotionClassificationTask
from utils import DATASET_NAME, EMOTION_COLUMNS
from workflows import EmotionClassificationWorkflow


def main() -> None:
    load_dotenv()
    langfuse = get_client()

    try:
        dataset = langfuse.get_dataset(DATASET_NAME)
    except Exception as e:
        raise SystemExit(
            f"dataset '{DATASET_NAME}' not found. run `python register_dataset.py` first. ({e})"
        )

    model_name = "qwen3:8b"
    max_attempts = 3
    workflow = EmotionClassificationWorkflow(
        categories=EMOTION_COLUMNS,
        model_name=model_name,
        max_attempts=max_attempts,
    )

    # define evaluators
    exact_match_evaluator = ExactMatchEvaluator()
    jaccard_evaluator = JaccardEvaluator()
    multi_label_binarizer = MultiLabelBinarizer(classes=EMOTION_COLUMNS)
    multi_label_binarizer.fit([EMOTION_COLUMNS])
    run_metrics_evaluator = RunMetricsEvaluator(multi_label_binarizer)

    # run experiment
    result = dataset.run_experiment(
        name="emotion-classifier",
        run_name=f"{model_name}-{datetime.now():%Y%m%d-%H%M%S}",
        description="offline evaluation of the emotion classifier",
        task=EmotionClassificationTask(workflow),
        evaluators=[exact_match_evaluator.evaluate, jaccard_evaluator.evaluate],
        run_evaluators=[run_metrics_evaluator.evaluate],
        max_concurrency=2,
        metadata={
            "model_name": model_name,
            "categories": ", ".join(EMOTION_COLUMNS),
            "max_attempts": str(max_attempts),
        },
    )
    print(result.format())

    # send buffered traces before exit
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
