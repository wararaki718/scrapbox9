from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from prompts import SystemPromptBuilder, UserPromptBuilder
from schema import BatchClassificationResult
from .state import ClassifierState


class ClassifyNode:
    def __init__(
        self,
        categories: list[str],
        model_name: str="qwen3:8b",
        prompt_version: str="v2",
    ) -> None:
        # chain can be injected to replace the LLM in tests
        llm = ChatOllama(
            model=model_name,
            temperature=0.0,
            num_ctx=4096,
            reasoning=False,
        )
        structured_llm = llm.with_structured_output(BatchClassificationResult)
        prompt = SystemPromptBuilder(prompt_version).build(categories)
        self._chain: Runnable = prompt | structured_llm

        self._user_prompt_builder = UserPromptBuilder(prompt_version)

    def __call__(self, state: ClassifierState) -> ClassifierState:
        # a parse failure is stored as None so that validate keeps all pending tweets for retry
        try:
            output = self._chain.invoke(
                {"user_prompt": self._user_prompt_builder.build(state["pending"])}
            )
        except (OutputParserException, ValidationError) as e:
            print(f"[classify] failed to parse LLM output: {e}")
            output = None
        return {"output": output, "attempt": state["attempt"] + 1}


class ValidateNode:
    def __call__(self, state: ClassifierState) -> ClassifierState:
        pending_ids = {tweet.tweet_id for tweet in state["pending"]}
        predictions = dict(state["predictions"])

        output = state.get("output")
        if output is not None:
            for result in output.results:
                # ignore hallucinated ids and duplicated results
                if result.id in pending_ids and result.id not in predictions:
                    predictions[result.id] = list(dict.fromkeys(result.labels))

        # an empty label list is a valid answer, so "pending" means the id is missing from the output
        pending = [tweet for tweet in state["tweets"] if tweet.tweet_id not in predictions]
        return {"predictions": predictions, "pending": pending}
