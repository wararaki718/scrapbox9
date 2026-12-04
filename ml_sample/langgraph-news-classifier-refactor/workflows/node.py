from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from .state import ClassifierState
from prompts import SystemPromptTemplateBuilder, UserPromptBuilder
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
        self._user_prompt_builder = UserPromptBuilder()

    def __call__(self, state: ClassifierState) -> ClassifierState:
        pending_items = state["pending_items"]
        pending_ids = {item.item_id for item in pending_items}
        predictions = dict(state.get("predictions", {}))

        # A parse failure is treated as "all pending items are missing" so validate can retry them.
        try:
            res = self._chain.invoke(
                {"formatted_news_items": self._user_prompt_builder.format(pending_items)}
            )
        except (OutputParserException, ValidationError) as e:
            print(f"[classify] failed to parse LLM output: {e}")
            res = None

        if res is not None:
            for r in res.results:
                # ignore hallucinated ids and duplicates
                if r.item_id in pending_ids and r.item_id not in predictions:
                    predictions[r.item_id] = r.category

        return {"predictions": predictions, "attempt": state.get("attempt", 0) + 1}


class ValidateNode:
    def __call__(self, state: ClassifierState) -> ClassifierState:
        predictions = state["predictions"]
        pending_items = [item for item in state["news_items"] if item.item_id not in predictions]
        return {"pending_items": pending_items}
