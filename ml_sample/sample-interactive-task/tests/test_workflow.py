import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from schemas import ConditionUpdate, Extraction
from workflow import create_workflow


class Extractor:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def extract(self, messages, conditions):
        return next(self.outputs)


def update(field, value, operation="set"):
    return ConditionUpdate(field=field, operation=operation, value=value)


def turn(graph, thread_id, text):
    return graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        {"configurable": {"thread_id": thread_id}},
    )


def test_six_scenarios_and_explicit_confirmation():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[
            update("industry", ["manufacturing"]),
            update("headquarters_location", ["Tokyo", "Kanagawa"]),
            update("employee_count.min", 500),
        ]),
        Extraction(intent="answer", condition_updates=[
            update("ai_related.required", True),
            update("ai_related.technologies", ["image_recognition"], "add"),
            update("ai_related.use_cases", ["quality_inspection"], "add"),
        ]),
        Extraction(intent="answer", condition_updates=[update("ai_related.commercial_offering_required", True)]),
        Extraction(intent="modify", condition_updates=[update("headquarters_location", ["Kanagawa"])]),
        Extraction(intent="modify", condition_updates=[update("all_employee_count", None, "delete")]),
        Extraction(intent="unclear", missing_information=["ai_scope"]),
        Extraction(intent="answer", condition_updates=[update("ai_related.commercial_offering_required", False)]),
    ]))
    result = turn(graph, "one", "製造業、東京か神奈川、500名以上")
    assert result["search_conditions"].employee_count.min == 500
    assert result["search_conditions"].ai_related.required is None
    assert result["next_action"] == "ask_clarification"
    result = turn(graph, "one", "画像認識や品質検査のAIサービス")
    assert result["search_conditions"].ai_related.technologies == ["image_recognition"]
    assert result["search_conditions"].ai_related.use_cases == ["quality_inspection"]
    assert result["missing_information"] == ["ai_scope"]
    result = turn(graph, "one", "顧客向けに限定")
    assert result["dialogue_status"] == "confirming"
    result = turn(graph, "one", "神奈川だけ")
    assert result["search_conditions"].headquarters_location == ["Kanagawa"]
    result = turn(graph, "one", "従業員数は不要")
    assert result["search_conditions"].employee_count is None
    assert result["search_conditions"].industry == ["manufacturing"]
    result = turn(graph, "one", "AIを使っていれば何でも")
    assert result["dialogue_status"] == "clarifying"
    assert result["search_conditions"].ai_related.commercial_offering_required is True
    result = turn(graph, "one", "社内利用も含む")
    assert result["dialogue_status"] == "confirming"
    result = turn(graph, "one", "はい")
    assert result["dialogue_status"] == "completed"
    assert result["next_action"] == "complete"
    assert len(result["messages"]) == 16


def test_confirmation_rejection_does_not_complete_and_threads_are_isolated():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[update("ai_related.required", False)]),
        Extraction(intent="new_request", condition_updates=[update("industry", ["retail"])]),
        Extraction(intent="modify", condition_updates=[update("industry", ["manufacturing"])]),
    ]))
    assert turn(graph, "first", "AI不要")["dialogue_status"] == "confirming"
    rejected = turn(graph, "first", "いいえ")
    assert rejected["dialogue_status"] == "collecting"
    assert "変更" in rejected["messages"][-1].content
    second = turn(graph, "second", "小売業")
    assert second["search_conditions"].ai_related.required is None
    first = turn(graph, "first", "製造業に変更")
    assert first["search_conditions"].industry == ["manufacturing"]
    assert first["dialogue_status"] == "confirming"


def test_approval_is_not_accepted_before_confirmation():
    graph = create_workflow(Extractor([Extraction(intent="unclear")]))
    result = turn(graph, "new", "はい")
    assert result["dialogue_status"] != "completed"
    assert result["missing_information"] == ["ai_related"]


def test_rejection_routes_directly_to_clarification():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[update("ai_related.required", False)]),
    ]))
    turn(graph, "rejection", "AI条件は不要")
    events = list(graph.stream(
        {"messages": [HumanMessage(content="いいえ")]},
        {"configurable": {"thread_id": "rejection"}},
        stream_mode="updates",
    ))
    assert [next(iter(event)) for event in events] == ["understand_query", "request_clarification"]
    state = graph.get_state({"configurable": {"thread_id": "rejection"}}).values
    assert state["dialogue_status"] == "collecting"
    assert state["intent"] == "reject"
    assert state["search_conditions"].ai_related.required is False
    assert "変更" in state["messages"][-1].content


@pytest.mark.parametrize("text", [
    "いいえ、神奈川だけにしてください",
    "はい、ただし神奈川だけにしてください",
])
def test_confirmation_with_changes_updates_only_the_requested_condition(text):
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[
            update("ai_related.required", False),
            update("headquarters_location", ["Tokyo", "Kanagawa"]),
        ]),
        Extraction(intent="modify", condition_updates=[
            update("headquarters_location", ["Kanagawa"]),
        ]),
    ]))
    turn(graph, "change", "東京か神奈川、AI条件は不要")
    result = turn(graph, "change", text)
    assert result["intent"] == "modify"
    assert result["search_conditions"].headquarters_location == ["Kanagawa"]
    assert result["search_conditions"].ai_related.required is False
    assert result["dialogue_status"] == "confirming"


def test_unclear_intent_does_not_apply_speculative_updates():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[update("ai_related.required", False)]),
        Extraction(intent="unclear", condition_updates=[update("industry", ["retail"])]),
    ]))
    turn(graph, "unclear", "AI条件は不要")
    result = turn(graph, "unclear", "どうしようかな")
    assert result["intent"] == "unclear"
    assert result["search_conditions"].industry is None
    assert result["dialogue_status"] == "clarifying"
    assert result["next_action"] == "ask_clarification"


def test_new_request_preserves_existing_conditions():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[update("industry", ["manufacturing"])]),
        Extraction(intent="new_request", condition_updates=[update("headquarters_location", ["Tokyo"])]),
    ]))
    turn(graph, "request", "製造業")
    result = turn(graph, "request", "新しい検索で本社は東京")
    assert result["search_conditions"].industry == ["manufacturing"]
    assert result["search_conditions"].headquarters_location == ["Tokyo"]


def test_missing_intent_is_rejected_by_extraction_schema():
    with pytest.raises(ValidationError):
        Extraction.model_validate({"condition_updates": []})


def test_empty_extraction_does_not_repeat_confirmation():
    graph = create_workflow(Extractor([
        Extraction(intent="new_request", condition_updates=[update("ai_related.required", False)]),
        Extraction(intent="answer"),
    ]))
    turn(graph, "empty", "AI条件は不要")
    result = turn(graph, "empty", "ちょっと待って")
    assert result["intent"] == "unclear"
    assert result["dialogue_status"] == "clarifying"
    assert result["next_action"] == "ask_clarification"
    assert result["search_conditions"].ai_related.required is False
