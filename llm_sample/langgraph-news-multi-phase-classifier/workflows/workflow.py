from .graph import NewsClassifierGraphBuilder
from .nodes import MajorClassifyNode, MinorClassifyNode
from schema import News


class HierarchicalClassifierWorkflow:
    def __init__(self, hierarchy: dict[str, list[str]], model_name: str = "qwen3:8b") -> None:
        # build classification graph
        major_node = MajorClassifyNode(list(hierarchy.keys()), model_name=model_name)
        minor_node = MinorClassifyNode(hierarchy, model_name=model_name)
        self._graph = NewsClassifierGraphBuilder().build(major_node, minor_node)

    def run(self, news: News) -> tuple[str | None, str | None]:
        state = self._graph.invoke({"news": news})
        return state["predicted_major"], state["predicted_minor"]
