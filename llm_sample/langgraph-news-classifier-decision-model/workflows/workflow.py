from .client import LayaClient
from .graph import ClassifierGraphBuilder
from .node import LayaClassifyNode, ValidateNode
from .router import RetryRouter
from schema import News


class NewsClassificationWorkflow:
    def __init__(
        self,
        categories: list[str],
        model_name: str = "laya",
        max_concurrency: int = 2,
        max_attempts: int = 3,
    ) -> None:
        self._max_concurrency = max_concurrency

        # build classification graph
        classify_node = LayaClassifyNode(LayaClient(categories=categories, model_name=model_name))
        validate_node = ValidateNode()
        retry_router = RetryRouter(max_attempts=max_attempts)
        self._graph = ClassifierGraphBuilder().build(classify_node, validate_node, retry_router)

    def run(self, news_batches: list[list[News]]) -> list[dict[int, str]]:
        initial_states = [
            {"news_items": batch, "pending_items": batch, "predictions": {}, "attempt": 0}
            for batch in news_batches
        ]
        states = self._graph.batch(initial_states, config={"max_concurrency": self._max_concurrency})
        return [state["predictions"] for state in states]
