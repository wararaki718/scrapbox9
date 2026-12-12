from typing import Literal
from pydantic import BaseModel

CategoryLabel = Literal[
    "space",
    "autos",
    "graphics",
    "politics",
]

CATEGORY_LABEL_MAP: dict[CategoryLabel, str] = {
    "space": "sci.space",
    "autos": "rec.autos",
    "graphics": "comp.graphics",
    "politics": "talk.politics.misc",
}

class BatchItemResult(BaseModel):
    item_id: int
    category: CategoryLabel


class BatchClassificationResult(BaseModel):
    results: list[BatchItemResult]


class News(BaseModel):
    item_id: int
    text: str
