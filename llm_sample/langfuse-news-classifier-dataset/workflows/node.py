from langchain_ollama import ChatOllama

from .state import ClassifierState
from prompts import SystemPromptTemplateBuilder
from schema import BatchClassificationResult


class QwenBatchClassifyNode:
    def __init__(
        self,
        categories: list[str],
        model_name: str = "qwen3:8b",
        num_predict: int = 512,
    ) -> None:
        llm = ChatOllama(
            model=model_name,
            temperature=0.0,
            num_ctx=4096,
            num_predict=num_predict,
            reasoning=False,
        )
        structured_llm = llm.with_structured_output(BatchClassificationResult)
        prompt = SystemPromptTemplateBuilder().build(categories)
        self._chain = (prompt | structured_llm).with_retry(stop_after_attempt=2)

    def __call__(self, state: ClassifierState) -> ClassifierState:
        res = self._chain.invoke({"formatted_news_items": state["formatted_news_items"]})
        return {"result": res}