from dotenv import load_dotenv
from langfuse import get_client

from dataset import CATEGORIES, DATASET_NAME, build_dataset_items
from fetch import fetch_news


def main() -> None:
    load_dotenv()
    langfuse = get_client()

    # 動作確認用に少数のみ登録する（ドリフト検知の基準分布として使う場合は PSI が安定する 200 件程度に増やす）
    items = build_dataset_items(fetch_news(CATEGORIES), n_samples=10)

    langfuse.create_dataset(
        name=DATASET_NAME,
        description="20newsgroups (test subset) news classification",
        metadata={"source": "sklearn.datasets.fetch_20newsgroups", "categories": CATEGORIES},
    )
    # 固定 ID で upsert するため、再実行しても重複しない
    for item in items:
        langfuse.create_dataset_item(dataset_name=DATASET_NAME, **item)

    langfuse.flush()
    print(f"registered {len(items)} items to dataset '{DATASET_NAME}'")
    print("DONE")


if __name__ == "__main__":
    main()
