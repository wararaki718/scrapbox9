from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from llm import OllamaExtractor
from main import run_interactive
from schemas import Extraction, SearchConditions


class FakeModel:
    def with_structured_output(self, schema, *, method):
        assert schema is Extraction
        assert method == "json_schema"
        return self

    def invoke(self, messages):
        self.messages = messages
        return Extraction(intent="unclear")


def test_extractor_passes_history_and_current_conditions_separately():
    model = FakeModel()
    extractor = OllamaExtractor(model)
    history = [HumanMessage(content="製造業"), AIMessage(content="AIは必要ですか？"),
               HumanMessage(content="はい")]
    extractor.extract(history, SearchConditions(industry=["manufacturing"]))
    assert isinstance(model.messages[0], SystemMessage)
    assert "manufacturing" in model.messages[0].content
    assert model.messages[-3:] == history


def test_cli_displays_errors_and_allows_exit():
    class BrokenGraph:
        def invoke(self, *args):
            raise ValueError("invalid extraction")

    inputs = iter(["製造業", "exit"])
    output = []
    assert run_interactive(BrokenGraph(), input_fn=lambda _: next(inputs), output=output.append) == 0
    assert any("invalid extraction" in message for message in output)
