from langchain_core.callbacks import BaseCallbackHandler

from .node import QwenBatchClassifyNode
from .graph import ClassifierGraphBuilder
from schema import BatchClassificationResult


class NewsClassificationWorkflow:
    def __init__(
        self,
        categories: list[str],
        model_name: str = "qwen3:8b",
        max_concurrency: int = 2,
    ) -> None:
        self._max_concurrency = max_concurrency

        # build classification graph
        classify_node = QwenBatchClassifyNode(categories=categories, model_name=model_name)
        self._graph = ClassifierGraphBuilder().build(classify_node)

    def run(
        self,
        batch_inputs: list[dict[str, str]],
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> list[BatchClassificationResult]:
        config = {
            "max_concurrency": self._max_concurrency,
            "callbacks": callbacks or [],
        }
        states = self._graph.batch(batch_inputs, config=config)
        return [state["result"] for state in states]
