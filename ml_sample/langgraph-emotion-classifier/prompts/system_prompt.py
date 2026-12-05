from langchain_core.prompts import ChatPromptTemplate


SYSTEM_PROMPT_TEMPLATE = """
あなたは高精度な感情マルチラベル分類器です。

ユーザーから id 付きの英語ツイートが複数件与えられます。
各ツイートを読み、当てはまる感情を次の{n_categories}種類からすべて選択してください（複数選択可・該当なしは空リスト）。
感情一覧: {categories}

ルール:
- 入力された全てのツイートについて、入力と同じ id を付けて1件ずつ結果を返してください。
- 結果の件数と順序は入力と一致させてください。
- 感情一覧にないラベルは使用しないでください。
- 指定されたJSONスキーマに従ってのみ回答してください。
"""


class SystemPromptBuilder:
    def build(self, categories: list[str]) -> ChatPromptTemplate:
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            n_categories=len(categories),
            categories=", ".join(categories),
        )
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", "{user_prompt}"),
        ])
        return prompt_template
