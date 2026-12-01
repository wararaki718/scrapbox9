from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

from prompts import UserPromptBuilder, SystemPromptTemplateBuilder
from schema import BatchClassificationResult, News


class QwenMultiLabelClassifier:
    def __init__(
        self,
        categories: list[str],
        model_name: str="qwen3:8b",
        max_concurrency: int = 2,
    ) -> None:
        self._max_concurrency = max_concurrency
        self._user_prompt_builder = UserPromptBuilder()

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

    def predict(self, news_items: list[list[News]]) -> list[BatchClassificationResult]:
        # prepare batch inputs
        batch_inputs = self._user_prompt_builder.build(news_items)
        
        # run the chain in batch mode
        batch_outputs: list[BatchClassificationResult] = self._chain.batch(
            batch_inputs,
            config = {"max_concurrency": self._max_concurrency}
        )
        return batch_outputs