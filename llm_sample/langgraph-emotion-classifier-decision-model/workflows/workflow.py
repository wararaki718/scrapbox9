from schema import Tweet
from .client import LayaClient
from .graph import ClassifierGraphBuilder
from .node import LayaClassifyNode, ValidateNode
from .router import RetryRouter


class EmotionClassificationWorkflow:
    def __init__(
        self,
        categories: list[str],
        model_name: str="laya",
        threshold: float=0.5,
        max_attempts: int=3,
        max_concurrency: int=2,
    ) -> None:
        self._max_concurrency = max_concurrency
        self._graph = ClassifierGraphBuilder().build(
            LayaClassifyNode(LayaClient(categories, model_name=model_name, threshold=threshold)),
            ValidateNode(),
            RetryRouter(max_attempts=max_attempts),
        )

    def run(self, batches: list[list[Tweet]]) -> list[dict[int, list[str]]]:
        # one graph run handles one batch, and the batches are run concurrently
        initial_states = [
            {"tweets": batch, "pending": batch, "predictions": {}, "attempt": 0}
            for batch in batches
        ]
        states = self._graph.batch(
            initial_states,
            config={"max_concurrency": self._max_concurrency},
        )
        return [state["predictions"] for state in states]
