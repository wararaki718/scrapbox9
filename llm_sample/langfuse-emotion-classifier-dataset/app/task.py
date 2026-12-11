from typing import Any

from langfuse.langchain import CallbackHandler

from schema import Tweet
from workflows import EmotionClassificationWorkflow


class EmotionClassificationTask:
    def __init__(self, workflow: EmotionClassificationWorkflow) -> None:
        self._workflow = workflow

    def __call__(self, *, item: Any, **kwargs: Any) -> dict[str, list[str]]:
        tweet = Tweet(tweet_id=0, text=item.input["text"])
        # CallbackHandler により graph / node / generation が実験 trace 配下に記録される
        predictions = self._workflow.run([[tweet]], callbacks=[CallbackHandler()])[0]
        # tweets that stayed unclassified after all retries are treated as having no labels
        return {"labels": predictions.get(tweet.tweet_id, [])}
