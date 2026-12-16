from .client import LayaClient
from .state import ClassifierState


class LayaClassifyNode:
    def __init__(self, laya_client: LayaClient) -> None:
        self._laya_client = laya_client

    def __call__(self, state: ClassifierState) -> ClassifierState:
        predictions = dict(state.get("predictions", {}))

        # A failed item stays unclassified so validate can retry it.
        for item in state["pending_items"]:
            if item.item_id in predictions:
                continue
            label = self._laya_client.decide(item.text)
            if label is not None:
                predictions[item.item_id] = label

        return {"predictions": predictions, "attempt": state.get("attempt", 0) + 1}


class ValidateNode:
    def __call__(self, state: ClassifierState) -> ClassifierState:
        predictions = state["predictions"]
        pending_items = [item for item in state["news_items"] if item.item_id not in predictions]
        return {"pending_items": pending_items}
