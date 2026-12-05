from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

from prompts import SystemPromptBuilder, UserPromptBuilder
from schema import BatchClassificationResult, Tweet


class MultiLabelClassifier:
    def __init__(
        self, categories: list[str],
        model_name: str="qwen3:8b",
        max_concurrency: int=2,
    ) -> None:
        self._categories = categories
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
        prompt = SystemPromptBuilder().build(categories)
        self._user_prompt_builder = UserPromptBuilder()

        self._chain: RunnableSequence = prompt | structured_llm

    def classify(self, batches: list[Tweet]) -> list[BatchClassificationResult]:
        inputs = [
            {"user_prompt": self._user_prompt_builder.build(batch)}
            for batch in batches
        ]

        outputs: list[BatchClassificationResult] = self._chain.batch(
            inputs,
            config={"max_concurrency": self._max_concurrency},
        )
        return outputs
