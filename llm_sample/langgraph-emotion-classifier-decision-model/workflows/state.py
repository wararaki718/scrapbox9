from typing import TypedDict

from schema import Tweet


class ClassifierState(TypedDict, total=False):
    tweets: list[Tweet]
    pending: list[Tweet]
    predictions: dict[int, list[str]]
    attempt: int
