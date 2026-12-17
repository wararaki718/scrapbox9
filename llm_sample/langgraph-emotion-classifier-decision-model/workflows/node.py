from .client import LayaClient
from .state import ClassifierState


class LayaClassifyNode:
    def __init__(self, laya_client: LayaClient) -> None:
        self._laya_client = laya_client

    def __call__(self, state: ClassifierState) -> ClassifierState:
        predictions = dict(state.get("predictions", {}))

        # A failed tweet stays unclassified so validate can retry it.
        for tweet in state["pending"]:
            if tweet.tweet_id in predictions:
                continue
            labels = self._laya_client.decide(tweet.text)
            if labels is not None:
                predictions[tweet.tweet_id] = labels

        return {"predictions": predictions, "attempt": state.get("attempt", 0) + 1}


class ValidateNode:
    def __call__(self, state: ClassifierState) -> ClassifierState:
        predictions = state["predictions"]
        pending = [tweet for tweet in state["tweets"] if tweet.tweet_id not in predictions]
        return {"pending": pending}
