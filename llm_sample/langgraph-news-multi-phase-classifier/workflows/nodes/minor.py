from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from prompts import MinorSystemPromptTemplateBuilder, UserPromptBuilder
from schema import CategoryPick
from workflows.state import HierarchicalState


class MinorClassifyNode:
    """Step 2: 確定した大カテゴリに紐づく小カテゴリのみから推論するノード"""
    def __init__(self, hierarchy: dict[str, list[str]], model_name: str = "qwen3:8b") -> None:
        self._hierarchy = hierarchy
        llm = ChatOllama(
            model=model_name,
            temperature=0.0,
            num_ctx=2048,
            num_predict=32,
            reasoning=False,
        )
        structured_llm = llm.with_structured_output(CategoryPick)
        prompt_builder = MinorSystemPromptTemplateBuilder()
        # 小カテゴリ候補は大カテゴリごとに異なるため、大カテゴリ単位でチェーンを用意する
        self._chains = {
            major: prompt_builder.build(major, minors) | structured_llm
            for major, minors in hierarchy.items()
            if len(minors) > 1
        }
        self._user_prompt_builder = UserPromptBuilder()

    def __call__(self, state: HierarchicalState) -> HierarchicalState:
        news = state["news"]
        major = state.get("predicted_major")
        if major is None:
            return {"predicted_minor": None}

        minors = self._hierarchy[major]

        # 小カテゴリが1つしかない場合（例: 'misc.forsale'）は LLM を呼ばず決定論的に確定
        if len(minors) == 1:
            return {"predicted_minor": minors[0]}

        try:
            res = self._chains[major].invoke({"formatted_news": self._user_prompt_builder.format(news)})
        except (OutputParserException, ValidationError) as e:
            print(f"[classify_minor] failed to parse LLM output (id={news.item_id}): {e}")
            return {"predicted_minor": None}

        if not 0 <= res.selected_index < len(minors):
            print(f"[classify_minor] out-of-range index (id={news.item_id}): {res.selected_index}")
            return {"predicted_minor": None}
        return {"predicted_minor": minors[res.selected_index]}
