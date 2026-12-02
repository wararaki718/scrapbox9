from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT_TEMPLATE = """
あなたは高精度な英語ニュースグループ投稿の分類器です。
提示される複数のテキスト（ID: 0, 1, ...）それぞれについて、最も適切なカテゴリを1つ選択してください。

【カテゴリ定義と判定基準】
- sci.space: 宇宙開発、NASA、衛星、ロケット、天文学、惑星探査に関する話題
- rec.autos: 自動車、エンジン、運転、車種レビュー、交通・車関連の話題
- comp.graphics: CG、画像処理、3Dレンダリング、GPU/ディスプレイ技術、画像フォーマットの話題
- talk.politics.misc: 政府、選挙、法律、政治思想、社会政策など明確に政治議論が主題の話題のみ（迷った場合のデフォルトにしないこと）

出力カテゴリ候補: {categories}
"""

class SystemPromptTemplateBuilder:
    def build(self, categories: list[str]) -> ChatPromptTemplate:
        # prompt
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(categories=', '.join(categories))

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{formatted_news_items}"),
        ])
        return prompt_template
