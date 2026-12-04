import json


class UserPromptBuilder:
    def build(self, texts: list[str]) -> str:
        items = [{"id": i, "text": text} for i, text in enumerate(texts)]
        return json.dumps(items, ensure_ascii=False, indent=2)
