# Langfuse Emotion Classifier (Dataset)

[langfuse-emotion-classifier](../langfuse-emotion-classifier) の評価データを Langfuse の Dataset に登録し、Dataset を対象にオフライン評価（Experiment）を実施するサンプルです。

- `scripts/main.py`: SemEval 2018 Task 1 E-c (validation) の英語ツイート先頭 30 件を Dataset `emotion-classification-semeval2018` に登録（1 ツイート = 1 アイテム、固定 ID `emotion-{i}` で upsert するため再実行しても重複しない）
  - input: `{"text": ...}`、expected_output: `{"labels": [...]}`（マルチラベル）
- `app/main.py`: `dataset.run_experiment()` で Dataset の各アイテムを分類し、スコアを記録
  - アイテム単位: `exact_match`（予測ラベル集合と正解の完全一致）、`jaccard`（予測と正解のラベル集合の Jaccard 係数）
  - Run 単位: `subset_accuracy`、`micro_f1`、`macro_f1`、`samples_f1`
  - 各アイテムの trace 配下に LangGraph のグラフ / `classify`・`validate` ノード（リトライを含む）/ ChatOllama の generation を記録（`CallbackHandler`）

## setup

```shell
pip install ollama scikit-learn pydantic datasets langchain-ollama langchain-core langgraph langfuse python-dotenv
```

## run

launch langfuse containers (Langfuse v4: Python SDK v5 requires self-hosted Langfuse v4.59.0+)

```shell
docker compose up -d
```

register the dataset

```shell
python scripts/main.py
```

run the offline evaluation (experiment)

```shell
python app/main.py
```

open http://localhost:3000 (email: `admin@local.dev`, password: `password123`) and check the dataset and experiment runs (`Datasets` → `emotion-classification-semeval2018`) in the `ml-sample` project.
