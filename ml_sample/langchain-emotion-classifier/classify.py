from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

from prompts import SystemPromptBuilder, UserPromptBuilder
from schema import BatchClassificationResult


class MultiLabelClassifier:
    def __init__(
        self, categories: list[str],
        model_name: str="qwen3:8b",
        batch_size: int=5,
        max_concurrency: int=2,
    ) -> None:
        self._categories = categories
        self._batch_size = batch_size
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

    def classify(self, texts: list[str]) -> list[list[str]]:
        # several texts are packed into one prompt, and the prompts are run concurrently
        batches = [
            texts[i:i + self._batch_size]
            for i in range(0, len(texts), self._batch_size)
        ]
        inputs = [
            {"user_prompt": self._user_prompt_builder.build(batch)}
            for batch in batches
        ]
        outputs: list[BatchClassificationResult] = self._chain.batch(
            inputs,
            config={"max_concurrency": self._max_concurrency},
        )

        predictions: list[list[str]] = []
        for batch, output in zip(batches, outputs):
            labels_by_id = {result.id: result.labels for result in output.results}
            # texts missing from the LLM output are treated as having no labels
            predictions.extend(
                list(dict.fromkeys(labels_by_id.get(i, [])))
                for i in range(len(batch))
            )
        return predictions
