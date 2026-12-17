from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .node import LayaClassifyNode, ValidateNode
from .router import RetryRouter
from .state import ClassifierState


class ClassifierGraphBuilder:
    def build(
        self,
        classify_node: LayaClassifyNode,
        validate_node: ValidateNode,
        retry_router: RetryRouter,
    ) -> CompiledStateGraph:
        graph = StateGraph(ClassifierState)
        graph.add_node("classify", classify_node)
        graph.add_node("validate", validate_node)
        graph.add_edge(START, "classify")
        graph.add_edge("classify", "validate")
        graph.add_conditional_edges("validate", retry_router, {"retry": "classify", "done": END})
        return graph.compile()
