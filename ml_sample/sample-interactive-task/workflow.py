import json
from typing import Annotated, Literal, Protocol, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from schemas import Extraction, SearchConditions
from state import apply_updates


class Extractor(Protocol):
    def extract(self, messages: list[BaseMessage], conditions: SearchConditions) -> Extraction: ...


class ConversationState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    search_conditions: SearchConditions
    missing_information: list[str]
    dialogue_status: Literal["collecting", "clarifying", "confirming", "completed"]
    next_action: Literal["ask_clarification", "confirm_conditions", "complete"]
    intent: Literal["approve", "reject", "modify", "answer", "new_request", "unclear"]
    extraction: Extraction


def create_workflow(extractor: Extractor):
    def understand_query(state: ConversationState):
        if state.get("dialogue_status") == "completed":
            raise ValueError("This conversation is already completed; start a new thread.")

        message = state["messages"][-1]
        if not isinstance(message, HumanMessage) or not isinstance(message.content, str):
            raise ValueError("A text user message is required.")

        text = message.content.strip().rstrip("。.!！").strip().lower()
        confirming = state.get("dialogue_status") == "confirming"
        if confirming and text in {"はい", "承認", "承認します", "確定", "確定します", "yes", "ok"}:
            return {"intent": "approve", "extraction": Extraction(intent="unclear")}

        if confirming and text in {"いいえ", "違います", "変更", "no"}:
            return {"intent": "reject", "extraction": Extraction(intent="unclear")}

        conditions = state.get("search_conditions", SearchConditions())
        extraction = extractor.extract(state["messages"], conditions)
        intent = extraction.intent
        if not extraction.condition_updates and not extraction.missing_information:
            intent = "unclear"
        return {
            "intent": intent,
            "extraction": extraction,
        }

    def route_understanding(state: ConversationState):
        if state["intent"] == "approve":
            return "finalize"
        if state["intent"] in {"reject", "unclear"}:
            return "request_clarification"
        return "update_conditions"

    def update_conditions(state: ConversationState):
        current = state.get("search_conditions", SearchConditions())
        return {"search_conditions": apply_updates(current, state["extraction"].condition_updates)}

    def get_missing_information(conditions: SearchConditions, extraction: Extraction) -> list[str]:
        missing = list(extraction.missing_information)
        if conditions.ai_related.required is None and "ai_related" not in missing:
            missing.append("ai_related")

        if (
            conditions.ai_related.required is True
            and conditions.ai_related.commercial_offering_required is None
            and "ai_scope" not in missing
        ):
            missing.append("ai_scope")
        return missing

    def identify_missing_information(state: ConversationState):
        missing = get_missing_information(state["search_conditions"], state["extraction"])
        if missing:
            return {"missing_information": missing, "dialogue_status": "clarifying", "next_action": "ask_clarification"}
        return {"missing_information": [], "dialogue_status": "confirming", "next_action": "confirm_conditions"}

    def clarification_message(missing: list[str]) -> str:
        if "ai_related" in missing:
            return "AI関連の製品やサービスを提供している企業も対象にしますか？"
        if "ai_scope" in missing:
            return "社内でAIを利用する企業も含めますか？それとも顧客向けAI製品・サービスの提供企業に限定しますか？"
        return "検索条件をもう少し具体的に教えてください。"

    def request_clarification(state: ConversationState):
        conditions = state.get("search_conditions", SearchConditions())
        missing = get_missing_information(conditions, state["extraction"])
        rejected = state["intent"] == "reject"
        message = "変更したい検索条件を教えてください。" if rejected else clarification_message(missing)
        return {
            "search_conditions": conditions,
            "missing_information": missing,
            "dialogue_status": "collecting" if rejected else "clarifying",
            "next_action": "ask_clarification",
            "messages": [AIMessage(content=message)],
        }

    def generate_response(state: ConversationState):
        if state["missing_information"]:
            message = clarification_message(state["missing_information"])
        else:
            conditions = json.dumps(state["search_conditions"].model_dump(), ensure_ascii=False, indent=2)
            message = f"以下の条件でよろしいでしょうか？\n{conditions}\n承認する場合は「はい」と入力してください。"
        return {"messages": [AIMessage(content=message)]}

    def finalize(state: ConversationState):
        return {
            "dialogue_status": "completed",
            "next_action": "complete",
            "messages": [AIMessage(content="検索条件を確定しました。")],
        }

    graph = StateGraph(ConversationState)
    graph.add_node("understand_query", understand_query)
    graph.add_node("update_conditions", update_conditions)
    graph.add_node("identify_missing_information", identify_missing_information)
    graph.add_node("generate_response", generate_response)
    graph.add_node("request_clarification", request_clarification)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "understand_query")
    graph.add_conditional_edges("understand_query", route_understanding)
    graph.add_edge("update_conditions", "identify_missing_information")
    graph.add_edge("identify_missing_information", "generate_response")
    graph.add_edge("generate_response", END)
    graph.add_edge("request_clarification", END)
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=InMemorySaver())
