from pydantic import BaseModel


class Question(BaseModel):
    type: str
    instructions: str


class Payload(BaseModel):
    model: str
    state: dict[str, str]
    questions: dict[str, Question]


class Result(BaseModel):
    type: str
    noul: float
