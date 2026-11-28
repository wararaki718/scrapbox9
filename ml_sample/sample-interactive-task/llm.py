import json
import os

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from prompts import SYSTEM_PROMPT
from schemas import Extraction, SearchConditions


class OllamaExtractor:
    def __init__(self, model):
        self.chain = model.with_structured_output(Extraction, method="json_schema")
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
        ])

    def extract(self, messages: list[BaseMessage], conditions: SearchConditions) -> Extraction:
        prompt = self.prompt.format_messages(
            conditions=json.dumps(conditions.model_dump(), ensure_ascii=False),
            history=messages,
        )
        result = self.chain.invoke(prompt)
        if not isinstance(result, Extraction):
            raise ValueError("Ollama returned an invalid structured extraction")
        return result


def create_extractor() -> OllamaExtractor:
    model = ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
        client_kwargs={"timeout": 120.0},
    )
    return OllamaExtractor(model)
