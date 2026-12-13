from typing import TypedDict

from schema import News


class HierarchicalState(TypedDict, total=False):
    news: News
    predicted_major: str | None
    predicted_minor: str | None
