from schema import News

class UserPromptBuilder:
    def __init__(self) -> None:
        self._formatted = lambda item: f"--- ID: {item.item_id} ---\n{item.text}"

    def build(self, news_items: list[list[News]]) -> list[dict[str, str]]:
        batch_inputs = [
            {
                "formatted_news_items": "\n\n".join(self._formatted(item) for item in items)
            }
            for items in news_items
        ]
        
        return batch_inputs
