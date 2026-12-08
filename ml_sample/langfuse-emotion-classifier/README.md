# Langfuse Emotion Classifier

[langgraph-emotion-classifier](../langgraph-emotion-classifier) に Langfuse によるトレースを追加したサンプルです。

Langfuse で記録する範囲は、LLM の推論とその実行単位（ルート Trace）に絞っています。

- `emotion-classification-pipeline`（ルート Trace）: メタデータと評価スコア（`subset_accuracy`、`micro_f1`、`macro_f1`、`samples_f1`）を付与
- LangGraph のグラフ / `classify`・`validate` ノード（リトライを含む）/ ChatOllama の generation（`CallbackHandler` で自動記録）
- fetch / preprocess / postprocess などの決定論的な処理は Langfuse では記録せず、ユニットテストで担保する

## setup

```shell
pip install ollama tqdm scikit-learn pydantic datasets langchain-ollama langchain-core langgraph langfuse python-dotenv
```

## run

launch langfuse containers (Langfuse v4: Python SDK v5 requires self-hosted Langfuse v4.59.0+)

```shell
docker compose up -d
```

run the classifier

```shell
python main.py
```

open http://localhost:3000 (email: `admin@local.dev`, password: `password123`) and check the traces in the `ml-sample` project.
