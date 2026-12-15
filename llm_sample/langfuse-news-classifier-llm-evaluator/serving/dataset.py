from sklearn.utils import Bunch

DATASET_NAME = "news-classification-20newsgroups"

CATEGORIES = [
    "sci.space",          # 宇宙科学
    "rec.autos",          # 自動車
    "comp.graphics",      # コンピュータグラフィックス
    "talk.politics.misc", # 政治
]


def build_dataset_items(data: Bunch, n_samples: int = 20) -> list[dict]:
    # filter out empty texts and limit to n_samples
    valid_samples = [
        (t.strip(), y) for t, y in zip(data.data, data.target) if t.strip()
    ][:n_samples]
    return [
        {
            "id": f"news-{i}",
            "input": {"text": text},
            "expected_output": {"category": data.target_names[y]},
        }
        for i, (text, y) in enumerate(valid_samples)
    ]
