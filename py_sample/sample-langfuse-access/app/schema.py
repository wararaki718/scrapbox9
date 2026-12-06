from pydantic import BaseModel, Field


# 1. 構造化出力のスキーマ定義
class SentimentResult(BaseModel):
    label: str = Field(description="positive, negative, or neutral")
    confidence: float = Field(description="0.0 to 1.0")
