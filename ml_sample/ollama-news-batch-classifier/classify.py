import ollama

from builders import build_user_prompt, build_system_prompt
from schema import BatchClassificationResult, News


def classify(items: list[News], categories: list[str], model_name: str="qwen3:8b") -> BatchClassificationResult:
    prompt = build_user_prompt(items)
    options = {"temperature": 0.0, "num_ctx": 4096}

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": build_system_prompt(categories),
            },
            {"role": "user", "content": prompt},
        ],
        format=BatchClassificationResult.model_json_schema(),
        options=options,
        think=False,
        keep_alive="10m",
    )

    return BatchClassificationResult.model_validate_json(response.message.content)
