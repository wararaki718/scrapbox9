from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from prompts import MajorSystemPromptTemplateBuilder, UserPromptBuilder
from schema import CategoryPick
from workflows.state import HierarchicalState


class MajorClassifyNode:
    """Step 1: 大カテゴリを推論するノード"""
    def __init__(self, major_categories: list[str], model_name: str = "qwen3:8b") -> None:
        self._majors = sorted(major_categories)
        llm = ChatOllama(
            model=model_name,
            temperature=0.0,
            num_ctx=2048,
            num_predict=32,
            reasoning=False,
        )
        structured_llm = llm.with_structured_output(CategoryPick)
        prompt = MajorSystemPromptTemplateBuilder().build(self._majors)
        self._chain = prompt | structured_llm
        self._user_prompt_builder = UserPromptBuilder()

    def __call__(self, state: HierarchicalState) -> HierarchicalState:
        news = state["news"]
        try:
            res = self._chain.invoke({"formatted_news": self._user_prompt_builder.format(news)})
        except (OutputParserException, ValidationError) as e:
            print(f"[classify_major] failed to parse LLM output (id={news.item_id}): {e}")
            return {"predicted_major": None}

        if not 0 <= res.selected_index < len(self._majors):
            print(f"[classify_major] out-of-range index (id={news.item_id}): {res.selected_index}")
            return {"predicted_major": None}
        return {"predicted_major": self._majors[res.selected_index]}
