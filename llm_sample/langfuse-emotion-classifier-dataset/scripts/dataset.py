from datasets import Dataset

DATASET_NAME = "emotion-classification-semeval2018"

EMOTION_COLUMNS = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "love", "optimism", "pessimism", "sadness", "surprise", "trust",
]


def build_dataset_items(
    dataset: Dataset,
    columns: list[str],
    language: str = "En",
    n_samples: int = 30,
) -> list[dict]:
    # the dataset mixes English/Spanish/Arabic tweets, and the language is encoded in the ID (e.g. 2018-En-00001)
    dataset = dataset.filter(lambda row: row["ID"].split("-")[1] == language)
    dataset = dataset.select(range(min(n_samples, len(dataset))))
    return [
        {
            "id": f"emotion-{i}",
            "input": {"text": row["Tweet"]},
            "expected_output": {"labels": [column for column in columns if row[column]]},
            "metadata": {"source_id": row["ID"]},
        }
        for i, row in enumerate(dataset)
    ]
