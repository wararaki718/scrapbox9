from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .state import ChatState
from .node import ChatNode


class SimpleChatGraphBuilder:
    def build(self, model_name: str) -> StateGraph:
        graph = StateGraph(ChatState)
        graph.add_node("chat", ChatNode(model_name=model_name))
        graph.add_edge(START, "chat")
        graph.add_edge("chat", END)

        return graph.compile(checkpointer=MemorySaver())
