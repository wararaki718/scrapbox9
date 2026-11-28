# 対話型企業検索条件の抽出

自然言語による企業検索の条件を、ローカル Ollama との対話で構造化するサンプルです。実際の企業検索は行いません。

## 構成

- LangChain / `ChatOllama` は会話履歴と現在の条件をプロンプトに渡し、Ollama の JSON Schema による Structured Output を Pydantic で検証します。
- LangGraph は `understand_query` の意図に応じて、条件更新、追加質問、明示的な承認後の `finalize` に分岐します。
- `messages`、`search_conditions`、`missing_information`、`dialogue_status`、`next_action` はそれぞれ独立した状態です。会話は `thread_id` ごとにインメモリの checkpointer で保持します。
- LLM は変更操作（`set`、`add`、`remove`、`delete`）を抽出します。Python は型・値を検証し、既存条件にマージします。省略された条件は維持し、削除は明示的な `delete` で表します。
- 質問・最終確認・完了の判定は Python が行います。LLM 出力の `assistant_message` と `next_action` は参考情報として受け取りますが、表示や状態遷移には使用しません。

```mermaid
flowchart TD
    WAIT[CLI: 入力待ち] -->|入力| START([LangGraph START])
    WAIT -->|exit / quit / Ctrl-D / Ctrl-C| EXIT([CLI終了])
    START --> U[understand_query]
    U -->|確認中の明示的な承認| F[finalize]
    U -->|確認の拒否・曖昧な入力| Q[request_clarification]
    U -->|modify / answer / new_request| M[update_conditions]
    M --> I[identify_missing_information]
    I --> G[generate_response]
    Q --> END([LangGraph END])
    G --> END
    F --> END
    U -.->|通信・出力検証エラー| ERR[エラー表示]
    M -.->|差分・条件検証エラー| ERR
    ERR --> WAIT
    END --> RESULT{completed?}
    RESULT -->|いいえ| DISPLAY[応答を表示]
    DISPLAY --> WAIT
    RESULT -->|はい| OUTPUT[確定条件を JSON で表示]
    OUTPUT --> EXIT
```

`approve` と `reject` は最終確認中の明示的な入力だけを Python で判定します。
それ以外の入力は LLM が `modify`、`answer`、`new_request`、`unclear` に分類します。
拒否のみの場合は変更内容を質問し、`unclear` と分類された入力は条件を更新せずに確認します。
新しい検索依頼も既存条件を引き継ぎ、明示的な差分のみ反映します。

## 必要な環境と準備

Python 3.11 以上と Ollama が必要です。例としてモデルを取得し、Ollama が起動していなければ別のターミナルで起動します。

```bash
ollama pull qwen3:8b
ollama serve
```

```bash
cd ml_sample/sample-interactive-task
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

モデルと接続先は環境変数で変更できます。

```bash
export OLLAMA_MODEL=qwen3:8b
export OLLAMA_BASE_URL=http://localhost:11434
```

上記は既定値です。モデルには数 GB のストレージと十分なメモリが必要です。日本語の抽出精度はモデルによって大きく変わるため、別のモデルを試す場合は `ollama pull` で取得してから `OLLAMA_MODEL` を変更してください。

## 実行

```bash
python main.py
```

`exit`、`quit`、Ctrl-D、Ctrl-C で終了します。`--thread-id example` で会話 ID を指定できます。checkpointer はメモリ内なので、プロセス終了後には会話を再開できません。

入力例:

```text
You> 製造業の企業を探しています。東京都か神奈川県に本社があり、従業員数が500名以上の企業が対象です。
Assistant> AI関連の製品やサービスを提供している企業も対象にしますか？
You> 画像認識や品質検査などのAIサービスを提供している企業がよいです。
Assistant> 社内でAIを利用する企業も含めますか？それとも顧客向けAI製品・サービスの提供企業に限定しますか？
You> 顧客向けに提供している企業に限定してください。
Assistant> 以下の条件でよろしいでしょうか？
...
You> はい
```

確認に対し「はい」などの明示的な承認を入力すると完了し、以下の形の JSON を表示します。「いいえ」は修正内容を尋ねます。確認中でも条件の変更・削除を入力できます。

```json
{
  "industry": ["manufacturing"],
  "headquarters_location": ["Tokyo", "Kanagawa"],
  "employee_count": {"min": 500, "max": null},
  "ai_related": {
    "required": true,
    "technologies": ["image_recognition"],
    "use_cases": ["quality_inspection"],
    "commercial_offering_required": true
  }
}
```

## テストと評価

Ollama 不要の状態管理・グラフ・CLI テスト:

```bash
python -m pytest -q
```

実モデルによる6シナリオの抽出評価（別途 Ollama が必要）:

```bash
RUN_OLLAMA_EVAL=1 OLLAMA_MODEL=qwen3:8b python -m pytest -v tests/test_ollama_evaluation.py
```

実モデル評価は通常のテストではスキップされます。各ケースは [test_scenarios.json](tests/test_scenarios.json) の入力、既存条件、期待する意図と条件を使い、意図の分類結果と抽出差分をマージした結果を比較します。失敗時には抽出結果を表示します。モデルの非決定性や性能によって評価が失敗することがあります。

## 制約

- 抽出対象は業種、本社所在地、従業員数、AI関連条件です。AI条件の要否と、AIが必須の場合の顧客向け提供・社内利用の範囲を確認します。他の条件は任意です。
- 条件の変更が明示的かどうかは LLM に依存するため保証できません。最終確認の内容を必ず確認してください。値の型と従業員数の範囲は Python 側で検証します。
- 意図分類も LLM に依存します。曖昧な入力を `modify` などと誤分類すると、推測された差分が反映される場合があります。
- 既定モデルでも評価シナリオの一部で誤抽出が発生します。特にAI技術と用途の混同や、曖昧なAI利用範囲の誤確定に注意してください。
- 承認は最終確認中の「はい」「承認」「承認します」「確定」「確定します」「yes」「ok」（末尾の句読点は任意）のみ受け付けます。その他の表現は条件入力として扱います。
- モデル応答や接続に失敗した場合はエラーを表示します。会話はメモリ内に限られ、永続化や複数プロセス間での共有はしません。
