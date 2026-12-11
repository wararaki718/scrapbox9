from dotenv import load_dotenv
from langfuse import get_client

from dataset import DATASET_NAME, EMOTION_COLUMNS, build_dataset_items
from fetch import fetch_emotion_dataset


def main() -> None:
    load_dotenv()
    langfuse = get_client()

    dataset = fetch_emotion_dataset()
    items = build_dataset_items(dataset["validation"], EMOTION_COLUMNS, language="En", n_samples=30)

    langfuse.create_dataset(
        name=DATASET_NAME,
        description="SemEval 2018 Task 1 E-c (validation, English) multi-label emotion classification",
        metadata={"source": "SemEvalWorkshop/sem_eval_2018_task_1", "categories": EMOTION_COLUMNS},
    )
    # 固定 ID で upsert するため、再実行しても重複しない
    for item in items:
        langfuse.create_dataset_item(dataset_name=DATASET_NAME, **item)

    langfuse.flush()
    print(f"registered {len(items)} items to dataset '{DATASET_NAME}'")
    print("DONE")


if __name__ == "__main__":
    main()
