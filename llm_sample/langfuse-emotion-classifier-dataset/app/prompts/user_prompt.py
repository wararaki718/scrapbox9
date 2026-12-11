import html
import json
import re

from schema import Tweet


USER_PROMPT_CHECKLIST = """
回答前の確認:
- anger と disgust はセットになっているか
- pessimism は「先行きへの悲観・諦め」が書かれている場合だけか（批判や不満だけなら付けない）
- 感謝・好意・❤ を trust にしていないか（joy + love + optimism を検討）
- anticipation / trust / surprise / fear は明確な根拠がある場合だけか
""".strip()


class UserPromptBuilder:
    def __init__(self, version: str = "v2") -> None:
        self._version = version

    def _normalize(self, text: str) -> str:
        # mentions carry no emotion, and the dataset contains html-escaped characters (e.g. &amp;)
        text = html.unescape(text)
        return re.sub(r"@\w+", "@user", text)

    def build(self, texts: list[Tweet], with_checklist: bool = True) -> str:
        if self._version == "v1":
            items = [{"id": text.tweet_id, "text": text.text} for text in texts]
            return json.dumps(items, ensure_ascii=False, indent=2)

        items = [{"id": text.tweet_id, "text": self._normalize(text.text)} for text in texts]
        prompt = json.dumps(items, ensure_ascii=False, indent=2)
        return f"{prompt}\n\n{USER_PROMPT_CHECKLIST}" if with_checklist else prompt
