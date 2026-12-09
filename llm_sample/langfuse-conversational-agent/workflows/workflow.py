from langchain_core.messages import HumanMessage
from langfuse import observe, propagate_attributes
from langfuse.langchain import CallbackHandler

from .graph import SimpleChatGraphBuilder


class SimpleChatWorkflow:
    def __init__(self, model_name: str = "qwen3:8b") -> None:
        self._graph = SimpleChatGraphBuilder().build(model_name=model_name)

    @observe(name="chat-turn")
    def send_message(self, user_input: str, session_id: str, user_id: str = "local-user") -> str:
        langfuse_handler = CallbackHandler()

        # ターンごとのトレースを Langfuse の Session に束ねる
        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            tags=["simple-chat", "qwen3:8b"],
        ):
            final_state = self._graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config={
                    "configurable": {"thread_id": session_id},
                    "callbacks": [langfuse_handler],
                },
            )
        return str(final_state["messages"][-1].content)
