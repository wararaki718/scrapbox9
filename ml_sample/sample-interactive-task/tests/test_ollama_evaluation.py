import json
import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from llm import create_extractor
from schemas import SearchConditions
from state import apply_updates


SCENARIOS = json.loads((Path(__file__).parent / "test_scenarios.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA_EVAL") != "1", reason="set RUN_OLLAMA_EVAL=1 to run live Ollama evaluation")
@pytest.mark.parametrize("scenario", SCENARIOS, ids=[item["name"] for item in SCENARIOS])
def test_ollama_extraction(scenario):
    history = []
    if "question" in scenario:
        history.append(AIMessage(content=scenario["question"]))
    history.append(HumanMessage(content=scenario["input"]))
    baseline = SearchConditions.model_validate(scenario["baseline"])
    extraction = create_extractor().extract(history, baseline)
    assert extraction.intent == scenario["expected_intent"], f"Extraction: {extraction.model_dump_json(indent=2)}"
    actual = apply_updates(baseline, extraction.condition_updates)
    expected = SearchConditions.model_validate(scenario["expected"])
    assert actual == expected, f"Extraction: {extraction.model_dump_json(indent=2)}"
    if "missing" in scenario:
        assert scenario["missing"] in extraction.missing_information
