from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .node import QwenBatchClassifyNode, ValidateNode
from .router import RetryRouter
from .state import ClassifierState


class ClassifierGraphBuilder:
    def build(
        self,
        classify_node: QwenBatchClassifyNode,
        validate_node: ValidateNode,
        retry_router: RetryRouter,
    ) -> CompiledStateGraph:
        workflow = StateGraph(ClassifierState)
        workflow.add_node("classify", classify_node)
        workflow.add_node("validate", validate_node)
        workflow.add_edge(START, "classify")
        workflow.add_edge("classify", "validate")
        workflow.add_conditional_edges("validate", retry_router, {"retry": "classify", "done": END})
        return workflow.compile()
