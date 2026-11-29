from typing import Literal
from pydantic import BaseModel

CategoryLabel = Literal[
    "sci.space",
    "rec.autos",
    "comp.graphics",
    "talk.politics.misc",
]

class BatchItemResult(BaseModel):
    item_id: int
    category: CategoryLabel


class BatchClassificationResult(BaseModel):
    results: list[BatchItemResult]


class News(BaseModel):
    item_id: int
    text: str
