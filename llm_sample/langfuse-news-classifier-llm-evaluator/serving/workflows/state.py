from typing import TypedDict

from schema import BatchClassificationResult


class ClassifierState(TypedDict, total=False):
    formatted_news_items: str
    result: BatchClassificationResult
