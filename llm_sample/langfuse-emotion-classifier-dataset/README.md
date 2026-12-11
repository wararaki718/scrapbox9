# Langfuse Emotion Classifier (Dataset)

[langfuse-emotion-classifier](../langfuse-emotion-classifier) の評価データを Langfuse の Dataset に登録し、Dataset を対象にオフライン評価（Experiment）を実施するサンプルです。

- `scripts/main.py`: SemEval 2018 Task 1 E-c (validation) の英語ツイート先頭 30 件を Dataset `emotion-classification-semeval2018` に登録（1 ツイート = 1 アイテム、固定 ID `emotion-{i}` で upsert するため再実行しても重複しない）
  - input: `{"text": ...}`、expected_output: `{"labels": [...]}`（マルチラベル）
- `app/main.py`: `dataset.run_experiment()` で Dataset の各アイテムを分類し、スコアを記録
  - アイテム単位: `exact_match`（予測ラベル集合と正解の完全一致）、`jaccard`（予測と正解のラベル集合の Jaccard 係数）
  - Run 単位: `subset_accuracy`、`micro_f1`、`macro_f1`、`samples_f1`
  - 各アイテムの trace 配下に LangGraph のグラフ / `classify`・`validate` ノード（リトライを含む）/ ChatOllama の generation を記録（`CallbackHandler`）
  - プロンプトのバージョンごとに同じ Experiment 名（`emotion-classifier`）で Run を作成し（Run 名: `{version}-{model}-{timestamp}`）、最後に before/after の比較表を出力

## prompt versions

`app/prompts` にバージョン別のプロンプトを定義しています。

- `v1`: 改善前のプロンプト（ベースライン）
- `v2`: 誤り分析を踏まえて改善したプロンプト
  - system: 投稿者本人の感情を判定する旨、ラベルの出現率（train）、ラベルの共起（anger+disgust、joy+love+optimism など）、pessimism の判定条件、低頻度ラベル（anticipation / trust / surprise / fear）の抑制、ハッシュタグ・絵文字を手がかりにする指針
  - few-shot: train split から選んだ 7 件（`app/prompts/few_shot.py`、評価に使う validation とは重複しない）
  - user: メンションを `@user` に置換・HTML エスケープを解除し、回答前の確認項目を付与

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

run the offline evaluation (experiment) and compare the prompt versions (before/after)

```shell
python app/main.py
# evaluate specific versions only
python app/main.py --prompt-versions v2
```

the comparison table is printed at the end (`diff` = last version - first version).

```text
metric                  v1        v2      diff
----------------------------------------------
exact_match          0.067     0.300    +0.233
jaccard              0.458     0.642    +0.183
subset_accuracy      0.067     0.300    +0.233
micro_f1             0.596     0.748    +0.153
macro_f1             0.455     0.552    +0.097
samples_f1           0.582     0.740    +0.158
```

open http://localhost:3000 (email: `admin@local.dev`, password: `password123`) and check the dataset and experiment runs (`Datasets` → `emotion-classification-semeval2018`) in the `ml-sample` project. the runs of each prompt version can be compared side by side on the experiment page.
