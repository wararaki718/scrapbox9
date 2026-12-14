from .node import QwenBatchClassifyNode
from .state import ClassifierState
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph



class ClassifierGraphBuilder:
    def build(self, classify_node: QwenBatchClassifyNode) -> CompiledStateGraph:
        workflow = StateGraph(ClassifierState)
        workflow.add_node("classify", classify_node)
        workflow.add_edge(START, "classify")
        workflow.add_edge("classify", END)
        return workflow.compile()
