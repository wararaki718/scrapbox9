from pydantic import BaseModel


class TextData(BaseModel):
    text: str
    labels: list[str]


class Question(BaseModel):
    type: str
    instructions: str
    criteria: dict[str, str]


class Payload(BaseModel):
    model: str
    state: dict[str, str]
    questions: dict[str, Question]
