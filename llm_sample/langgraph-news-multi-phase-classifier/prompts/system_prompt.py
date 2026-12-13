from langchain_core.prompts import ChatPromptTemplate

MAJOR_SYSTEM_PROMPT_TEMPLATE = """
あなたは高精度な英語ニュースグループ投稿の分類器です。
提示されるニュース記事に最も適した【大カテゴリ】の番号を1つ選んでください。

【大カテゴリ候補】
{options}
"""

MINOR_SYSTEM_PROMPT_TEMPLATE = """
あなたは高精度な英語ニュースグループ投稿の分類器です。
提示されるニュース記事は大カテゴリ「{major}」に分類されました。
続いて、以下の【小カテゴリ候補】から最も適切な番号を1つ選んでください。

【小カテゴリ候補】
{options}
"""


def _format_options(categories: list[str]) -> str:
    return "\n".join(f"{i}: {cat}" for i, cat in enumerate(categories))


class MajorSystemPromptTemplateBuilder:
    def build(self, major_categories: list[str]) -> ChatPromptTemplate:
        system_prompt = MAJOR_SYSTEM_PROMPT_TEMPLATE.format(options=_format_options(major_categories))

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{formatted_news}"),
        ])
        return prompt_template


class MinorSystemPromptTemplateBuilder:
    def build(self, major: str, minor_categories: list[str]) -> ChatPromptTemplate:
        system_prompt = MINOR_SYSTEM_PROMPT_TEMPLATE.format(
            major=major,
            options=_format_options(minor_categories),
        )

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{formatted_news}"),
        ])
        return prompt_template
