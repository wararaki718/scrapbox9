from datetime import datetime

from dotenv import load_dotenv
from langfuse import get_client

from dataset import CATEGORIES, DATASET_NAME
from evaluators import ExactMatchEvaluator, RunMetricsEvaluator
from task import NewsClassificationTask
from workflows import NewsClassificationWorkflow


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
    workflow = NewsClassificationWorkflow(CATEGORIES, model_name=model_name)

    result = dataset.run_experiment(
        name="news-classifier",
        run_name=f"{model_name}-{datetime.now():%Y%m%d-%H%M%S}",
        description="offline evaluation of the news classifier",
        task=NewsClassificationTask(workflow),
        evaluators=[ExactMatchEvaluator().evaluate],
        run_evaluators=[RunMetricsEvaluator(CATEGORIES).evaluate],
        max_concurrency=2,
        metadata={"model_name": model_name, "categories": ", ".join(CATEGORIES)},
    )
    print(result.format())

    # send buffered traces before exit
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
