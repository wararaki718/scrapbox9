from langchain_core.messages import SystemMessage, trim_messages
from langchain_ollama import ChatOllama

from .state import ChatState


class ChatNode:
    def __init__(self, model_name: str = "qwen3:8b") -> None:
        self._llm = ChatOllama(model=model_name, temperature=0.3, num_ctx=4096)
        self._system_prompt = SystemMessage(content="あなたは簡潔で親切なAIアシスタントです。")

    def __call__(self, state: ChatState) -> dict:
        # コンテキスト肥大化を防ぐため直近メッセージのみ抽出（決定論的ガード）
        trimmed = trim_messages(
            state["messages"],
            max_tokens=3000,
            strategy="last",
            token_counter=len,
            allow_partial=False,
        )
        response = self._llm.invoke([self._system_prompt, *trimmed])
        return {"messages": [response]}
