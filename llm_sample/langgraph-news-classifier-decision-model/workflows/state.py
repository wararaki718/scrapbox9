from typing import TypedDict

from schema import News


class ClassifierState(TypedDict, total=False):
    news_items: list[News]
    pending_items: list[News]
    predictions: dict[int, str]
    attempt: int
