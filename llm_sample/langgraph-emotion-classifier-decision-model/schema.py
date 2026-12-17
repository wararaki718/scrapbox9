from typing import Literal

from pydantic import BaseModel


EmotionLabel = Literal[
    "anger",
    "anticipation",
    "disgust",
    "fear",
    "joy",
    "love",
    "optimism",
    "pessimism",
    "sadness",
    "surprise",
    "trust",
]


class Tweet(BaseModel):
    tweet_id: int
    text: str
