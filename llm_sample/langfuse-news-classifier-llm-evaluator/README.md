# Langfuse News Classifier (LLM Evaluator)

[langgraph-news-classifier](../langgraph-news-classifier) の評価データを Langfuse の Dataset に登録し、Dataset を対象にオフライン評価（Experiment）を実施するサンプルです。コードによる評価に加えて、Langfuse の LLM-as-a-Judge evaluator（Langfuse worker が実行するマネージド evaluator）で予測を評価します。

- `experiment/register_dataset.py`: 20newsgroups (test) の先頭 10 件（動作確認用）を Dataset `news-classification-20newsgroups` に登録（1 記事 = 1 アイテム、固定 ID `news-{i}` で upsert するため再実行しても重複しない）
- `experiment/setup_llm_judge.py`: Langfuse の公開 API で LLM-as-a-Judge を設定（名前で upsert するため再実行しても重複しない）
  - LLM connection `ollama`: ホストの Ollama（OpenAI 互換 API `http://host.docker.internal:11434/v1`、`qwen3:8b`）を OpenAI adapter で登録
  - evaluator `llm_judge_category`: 投稿本文（`input.text`）と予測カテゴリ（`output.category`）から、予測が投稿の主題として適切かを 0/1 で判定（正解ラベルは使わない）
  - evaluation rule `news-classifier-experiment-llm-judge`: 上記 Dataset に対する experiment の各アイテムの root span（`isExperimentItemRootSpan = true`）で evaluator を実行
- `experiment/main.py`: `dataset.run_experiment()` で Dataset の各アイテムを分類し、スコアを記録
  - アイテム単位: `exact_match`（予測カテゴリと正解の一致）、`llm_judge_category`（Langfuse worker が非同期に付与）
  - Run 単位: `accuracy`、`macro_f1`
  - 各アイテムの trace 配下に LangGraph のグラフ / `classify` ノード / ChatOllama の generation を記録（`CallbackHandler`）

## layout

```
experiment/  # オフライン評価（正解あり）: register_dataset.py, setup_llm_judge.py, main.py, evaluators/, llm_judge/
serving/     # 本番推論と監視（正解なし）: main.py, monitor_drift.py, tests/
reference.json  # experiment/main.py が出力し、serving/monitor_drift.py が読む基準分布（生成物）
```

`workflows/`、`prompts/`、`task.py`、`schema.py`、`dataset.py`、`fetch.py`、`postprocess.py`、`monitoring/` は両アプリにコピーして配置している（独立にデプロイ・変更できるようにするため）。分類ロジックを変更する場合は両方を揃えること。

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
python experiment/register_dataset.py
```

set up the LLM-as-a-Judge evaluator (requires the dataset; run before `main.py` because the rule only evaluates newly ingested experiment items)

```shell
ollama pull qwen3:8b
python experiment/setup_llm_judge.py
```

- judge のモデルと Ollama の URL は環境変数 `JUDGE_MODEL_NAME`（既定 `qwen3:8b`）、`JUDGE_OLLAMA_BASE_URL`（既定 `http://host.docker.internal:11434/v1`）で変更できる
- judge は Langfuse worker コンテナから呼ばれる。Langfuse は SSRF 対策で `host.docker.internal` 等の内部ホストへの接続を拒否するため、`docker-compose.yml` で `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST: host.docker.internal` と `extra_hosts` を設定している

run the offline evaluation (experiment)

```shell
python experiment/main.py
```

open http://localhost:3000 (email: `admin@local.dev`, password: `password123`) and check the dataset and experiment runs (`Datasets` → `news-classification-20newsgroups`) in the `ml-sample` project.

`llm_judge_category` は experiment 終了後に Langfuse worker が非同期で付与する。実行状況は `Evaluators` 画面、judge の実行 trace は Tracing 画面で environment `langfuse-llm-as-a-judge` に絞り込んで確認できる。

known issues (LLM-as-a-Judge with `qwen3:8b`, 未解決)

- qwen3 の thinking が有効だと 1 回約 60 秒かかり、worker の同時実行（既定 5）で Ollama の待ちが積み重なって LLM 呼び出しのタイムアウト（既定 2 分）を超え `TimeoutError` になる
- qwen3:8b が回答を `{"object": {...}}` のように包むことがあり、`No object generated: response did not match schema.` で失敗する
- 対策候補（未検証）: judge prompt に `/no_think` を追加して thinking を無効化する、worker に `LANGFUSE_LLM_AS_JUDGE_EXECUTION_WORKER_CONCURRENCY: 1` と `LANGFUSE_FETCH_LLM_COMPLETION_TIMEOUT_MS: 300000` を設定する、構造化出力が安定するモデルに変更する

## monitoring: prediction distribution drift

本番（正解ラベルなし）では精度を直接測れないため、**予測カテゴリの分布** を基準と比べてドリフトを検知します。

- 基準: `experiment/main.py`（Experiment）の予測分布を `reference.json` に保存（Dataset の件数。PSI を安定させるには `register_dataset.py` の `n_samples` を 200 件程度に増やす）
- 本番: `serving/main.py` が 20newsgroups (train) からラベルを捨てて分類し、1 記事 = 1 trace（tag `production`）、1 実行 = 1 session（`prod-YYYYmmdd-HHMMSS`）として記録
- 監視: `serving/monitor_drift.py` が session の予測分布を基準と比べ、`prediction_psi` / `prediction_js` を **session score** として Langfuse に書き戻す
  - 判定目安: PSI < 0.1 `OK`、0.1〜0.2 `WARN`、> 0.2 `ALERT`
  - score metadata に `reference_run`（比較した基準）、`n`（件数）、`n_failed`（予測失敗数）を記録

```shell
# 基準の作成（register_dataset.py → main.py でルートの reference.json が作られる）
python experiment/main.py

# ドリフトなしの本番バッチ
python serving/main.py --n 100
python serving/monitor_drift.py <session_id>

# 対象外カテゴリを混ぜてドリフトを再現
python serving/main.py --n 100 --drift-categories sci.med rec.sport.hockey --drift-ratio 0.5
python serving/monitor_drift.py <session_id>
```

結果は `Sessions` 画面の各 session の scores で確認できます。

運用上の注意:

- 検知できるのは「予測の偏り」のみ。分布を保ったままの誤分類（クラス入れ替わり等）は検知できない
- 件数が少ない（~100 件未満）と PSI がノイズで揺れる。`n` を見て判定の信頼性を確認する
- モデルやプロンプトを変えたら `main.py` を再実行して基準を更新する
- `ALERT` 時は `ref` / `cur` の差から増えたカテゴリを特定し、入力側の変化かモデル劣化かを trace を見て切り分ける

test

```shell
cd serving && pytest tests
```
