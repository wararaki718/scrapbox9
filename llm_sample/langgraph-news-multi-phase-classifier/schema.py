from pydantic import BaseModel, Field


class News(BaseModel):
    item_id: int
    text: str


class CategoryPick(BaseModel):
    selected_index: int = Field(description="提示された候補リストの番号（0始まり）")
