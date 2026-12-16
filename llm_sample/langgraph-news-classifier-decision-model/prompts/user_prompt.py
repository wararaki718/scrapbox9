from schema import News

class UserPromptBuilder:
    def format(self, news_items: list[News]) -> str:
        return "\n\n".join(f"--- ID: {item.item_id} ---\n{item.text}" for item in news_items)
