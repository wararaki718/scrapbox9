import json

from schema import Tweet


class UserPromptBuilder:
    def build(self, texts: list[Tweet]) -> str:
        items = [{"id": text.tweet_id, "text": text.text} for text in texts]
        return json.dumps(items, ensure_ascii=False, indent=2)
