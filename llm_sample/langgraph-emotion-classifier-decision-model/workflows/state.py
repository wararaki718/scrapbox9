from typing import TypedDict

from schema import BatchClassificationResult, Tweet


class ClassifierState(TypedDict, total=False):
    tweets: list[Tweet]
    pending: list[Tweet]
    output: BatchClassificationResult | None
    predictions: dict[int, list[str]]
    attempt: int
