from langfuse import observe


# 2. 決定論的な前処理ステップ（Span として記録される）
@observe(name="preprocess-text")
def preprocess_text(raw_text: str) -> str:
    return " ".join(raw_text.strip().split())
