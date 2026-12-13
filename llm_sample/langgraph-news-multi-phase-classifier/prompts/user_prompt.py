from schema import News


class UserPromptBuilder:
    def format(self, news: News) -> str:
        return f"【記事テキスト】\n{news.text}"
