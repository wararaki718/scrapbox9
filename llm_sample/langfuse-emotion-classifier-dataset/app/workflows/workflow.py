from langchain_core.callbacks import BaseCallbackHandler

from schema import Tweet
from .graph import ClassifierGraphBuilder
from .node import ClassifyNode, ValidateNode
from .router import RetryRouter


class EmotionClassificationWorkflow:
    def __init__(
        self,
        categories: list[str],
        model_name: str="qwen3:8b",
        max_attempts: int=3,
        max_concurrency: int=2,
        prompt_version: str="v2",
    ) -> None:
        self._max_concurrency = max_concurrency
        self._graph = ClassifierGraphBuilder().build(
            ClassifyNode(categories, model_name=model_name, prompt_version=prompt_version),
            ValidateNode(),
            RetryRouter(max_attempts=max_attempts),
        )

    def run(
        self,
        batches: list[list[Tweet]],
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> list[dict[int, list[str]]]:
        # one graph run handles one batch, and the batches are run concurrently
        initial_states = [
            {"tweets": batch, "pending": batch, "predictions": {}, "attempt": 0}
            for batch in batches
        ]
        states = self._graph.batch(
            initial_states,
            config={
                "max_concurrency": self._max_concurrency,
                "callbacks": callbacks or [],
            },
        )
        return [state["predictions"] for state in states]
