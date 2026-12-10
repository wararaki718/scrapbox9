# Langfuse News Classifier

[langgraph-news-classifier](../langgraph-news-classifier) に Langfuse によるトレースを追加したサンプルです。

Langfuse で記録する範囲は、LLM の推論とその実行単位（ルート Trace）に絞っています。

- `news-classification-pipeline`（ルート Trace）: メタデータと評価スコア（`accuracy`、`macro_f1`）を付与
- LangGraph のグラフ / `classify` ノード / ChatOllama の generation（`CallbackHandler` で自動記録）
- fetch / preprocess / postprocess などの決定論的な処理は Langfuse では記録せず、ユニットテストで担保する

## setup

```shell
pip install ollama tqdm scikit-learn pydantic langchain-ollama langchain-core langgraph langfuse python-dotenv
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
