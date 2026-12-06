from langfuse import get_client, observe

from classify import classify_sentiment
from preprocess import preprocess_text
from schema import SentimentResult

# 4. 全体のパイプライン実行（ルート Trace となり、最後に評価スコアを付与）
@observe(name="sentiment-analysis-pipeline")
def run_pipeline(raw_text: str, expected_label: str) -> SentimentResult:
    langfuse = get_client()

    # update_current_trace の代わりに update_current_span でメタデータを付与する
    langfuse.update_current_span(
        metadata={
            "tags": ["local-test", "qwen3:8b"],
            "pipeline_version": "v1.0",
        },
    )

    # Step 1: 前処理
    cleaned = preprocess_text(raw_text)

    # Step 2: LLM 推論
    result = classify_sentiment(cleaned)

    # Step 3: 決定論的な簡易評価とスコア送信
    is_correct = 1.0 if result.label.lower() == expected_label.lower() else 0.0
    langfuse.score_current_trace(
        name="exact_match",
        value=is_correct,
        comment=f"expected={expected_label}, predicted={result.label}",
    )

    return result
