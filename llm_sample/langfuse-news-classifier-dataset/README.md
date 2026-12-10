# Langfuse News Classifier (Dataset)

[langgraph-news-classifier](../langgraph-news-classifier) の評価データを Langfuse の Dataset に登録し、Dataset を対象にオフライン評価（Experiment）を実施するサンプルです。

- `register_dataset.py`: 20newsgroups (test) の先頭 20 件を Dataset `news-classification-20newsgroups` に登録（1 記事 = 1 アイテム、固定 ID `news-{i}` で upsert するため再実行しても重複しない）
- `main.py`: `dataset.run_experiment()` で Dataset の各アイテムを分類し、スコアを記録
  - アイテム単位: `exact_match`（予測カテゴリと正解の一致）
  - Run 単位: `accuracy`、`macro_f1`
  - 各アイテムの trace 配下に LangGraph のグラフ / `classify` ノード / ChatOllama の generation を記録（`CallbackHandler`）

## setup

```shell
pip install ollama tqdm scikit-learn pydantic langchain-ollama langchain-core langgraph langfuse python-dotenv
```

## run

launch langfuse containers (Langfuse v4: Python SDK v5 requires self-hosted Langfuse v4.59.0+)

```shell
docker compose up -d
```

register the dataset

```shell
python register_dataset.py
```

run the offline evaluation (experiment)

```shell
python main.py
```

open http://localhost:3000 (email: `admin@local.dev`, password: `password123`) and check the dataset and experiment runs (`Datasets` → `news-classification-20newsgroups`) in the `ml-sample` project.
