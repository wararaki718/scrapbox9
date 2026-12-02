from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

from prompts import SystemPromptTemplateBuilder
from schema import BatchClassificationResult


class QwenMultiLabelClassifier:
    def __init__(
        self,
        categories: list[str],
        model_name: str="qwen3:8b",
        max_concurrency: int = 2,
    ) -> None:
        self._max_concurrency = max_concurrency

        # model
        llm = ChatOllama(
            model=model_name,
            temperature=0.0,
            num_ctx=4096,
            reasoning=False,
        )
        structured_llm = llm.with_structured_output(BatchClassificationResult)

        # prompt
        builder = SystemPromptTemplateBuilder()
        prompt = builder.build(categories)

        # define the chain
        self._chain: RunnableSequence = prompt | structured_llm

    def predict(self, batch_inputs: list[dict[str, str]]) -> list[BatchClassificationResult]:
        # run the chain in batch mode
        batch_outputs: list[BatchClassificationResult] = self._chain.batch(
            batch_inputs,
            config = {"max_concurrency": self._max_concurrency}
        )
        return batch_outputs
