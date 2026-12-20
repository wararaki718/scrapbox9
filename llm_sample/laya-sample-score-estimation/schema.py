from pydantic import BaseModel


class Question(BaseModel):
    type: str
    instructions: str
    criteria: list[str]


class Payload(BaseModel):
    model: str
    state: dict[str, str]
    questions: dict[str, Question]


class Result(BaseModel):
    score: float
    probabilities: dict[str, float]
    confidence: float
    legend: dict[str, str]
