from typing import Any

JUDGE_PROVIDER = "ollama"
JUDGE_EVALUATOR_NAME = "llm_judge_category"
JUDGE_RULE_NAME = "news-classifier-experiment-llm-judge"

JUDGE_SYSTEM_PROMPT = """
あなたはニュース分類の厳格な評価者です。
英語のニュースグループ投稿と、分類器が予測したカテゴリが与えられます。
正解ラベルは与えられません。投稿の内容だけから、予測カテゴリが投稿の主題として適切かを判定してください。

【カテゴリ定義】
- sci.space: 宇宙開発、NASA、衛星、ロケット、天文学、惑星探査に関する話題
- rec.autos: 自動車、エンジン、運転、車種レビュー、交通・車関連の話題
- comp.graphics: CG、画像処理、3Dレンダリング、GPU/ディスプレイ技術、画像フォーマットの話題
- talk.politics.misc: 政府、選挙、法律、政治思想、社会政策など明確に政治議論が主題の話題
""".strip()

JUDGE_USER_PROMPT = """
## 投稿
{{text}}

## 予測カテゴリ
{{predicted_category}}
""".strip()


class LlmJudgeConfigBuilder:
    def __init__(self, model_name: str, ollama_base_url: str) -> None:
        self._model_name = model_name
        self._ollama_base_url = ollama_base_url

    def llm_connection(self) -> dict[str, Any]:
        # Ollama の OpenAI 互換 API を OpenAI adapter で使う（API key は不要だが必須項目のためダミー）
        return {
            "provider": JUDGE_PROVIDER,
            "adapter": "openai",
            "secretKey": "ollama",
            "baseURL": self._ollama_base_url,
            "customModels": [self._model_name],
            "withDefaultModels": False,
        }

    def evaluator(self) -> dict[str, Any]:
        return {
            "name": JUDGE_EVALUATOR_NAME,
            "description": "予測カテゴリが投稿内容に対して適切かを LLM が判定する（正解ラベル不要）",
            "type": "llm_as_judge",
            "prompt": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": JUDGE_USER_PROMPT},
            ],
            "modelConfig": {"provider": JUDGE_PROVIDER, "model": self._model_name},
            # experiment item の root span: input = item.input, output = task の戻り値
            "variableMapping": [
                {"variable": "text", "source": "input", "jsonPath": "$.text"},
                {"variable": "predicted_category", "source": "output", "jsonPath": "$.category"},
            ],
            "outputDefinition": {
                "dataType": "NUMERIC",
                "minValue": 0,
                "maxValue": 1,
                "scoreValueInstructions": "予測カテゴリが投稿の主題として適切なら 1、不適切なら 0",
                "scoreReasoningInstructions": "判定理由を日本語で 1〜2 文で簡潔に説明する",
            },
        }

    def evaluation_rule(self, evaluator_id: str, dataset_id: str) -> dict[str, Any]:
        # Dataset に対する experiment の各 item（root span）だけを評価する
        return {
            "name": JUDGE_RULE_NAME,
            "enabled": True,
            "sampling": 1,
            "filter": [
                {"type": "boolean", "column": "isExperimentItemRootSpan", "operator": "=", "value": True},
                {"type": "stringOptions", "column": "datasetId", "operator": "any of", "value": [dataset_id]},
            ],
            "evaluatorAssignments": [{"evaluatorId": evaluator_id}],
        }
