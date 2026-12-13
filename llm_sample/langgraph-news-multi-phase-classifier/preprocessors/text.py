class TextCleaner:
    def __init__(self, max_chars: int = 1200) -> None:
        self._max_chars = max_chars

    def clean(self, text: str) -> str:
        # 余分な空白を除去し、コンテキスト肥大化を防ぐために先頭を切り出す
        cleaned = " ".join(text.strip().split())
        return cleaned[: self._max_chars]
