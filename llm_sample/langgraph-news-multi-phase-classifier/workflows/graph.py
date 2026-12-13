from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .nodes import MajorClassifyNode, MinorClassifyNode
from .state import HierarchicalState


class NewsClassifierGraphBuilder:
    def build(
        self,
        major_node: MajorClassifyNode,
        minor_node: MinorClassifyNode,
    ) -> CompiledStateGraph:
        graph = StateGraph(HierarchicalState)
        graph.add_node("classify_major", major_node)
        graph.add_node("classify_minor", minor_node)

        graph.add_edge(START, "classify_major")
        graph.add_edge("classify_major", "classify_minor")
        graph.add_edge("classify_minor", END)

        return graph.compile()
