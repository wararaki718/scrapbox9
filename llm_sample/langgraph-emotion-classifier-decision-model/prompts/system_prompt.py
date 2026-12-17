from langchain_core.prompts import ChatPromptTemplate


# label definitions follow the SemEval 2018 Task 1 (E-c) annotation guideline
LABEL_DEFINITIONS = {
    "anger": "怒り（苛立ち・不満・激怒を含む）",
    "anticipation": "期待（関心・先のことを待ち構える気持ちを含む）",
    "disgust": "嫌悪（無関心・嫌い・強い嫌悪を含む）",
    "fear": "恐れ（懸念・不安・恐怖を含む）",
    "joy": "喜び（穏やかな満足・歓喜を含む）",
    "love": "愛（愛情・好意を含む）",
    "optimism": "楽観（希望・自信を含む）",
    "pessimism": "悲観（皮肉な見方・自信のなさ・先への諦めを含む）",
    "sadness": "悲しみ（物思い・深い悲嘆を含む）",
    "surprise": "驚き（戸惑い・驚嘆を含む）",
    "trust": "信頼（受容・好感・称賛を含む）",
}

SYSTEM_PROMPT_TEMPLATE = """
あなたは高精度な感情マルチラベル分類器です。

ユーザーから id 付きの英語ツイートが複数件与えられます。
各ツイートを読み、当てはまる感情を次の{n_categories}種類からすべて選択してください（複数選択可・該当なしは空リスト）。

感情の定義:
{definitions}

判定の指針:
- 主要な感情だけでなく、文面から読み取れる副次的な感情もすべて選んでください（1件あたり平均2つ程度の感情が付きます）。
  例: 嘆きや諦めには sadness と pessimism が、強い不満には anger と disgust が同時に当てはまることが多いです。
- 絵文字は皮肉で使われることがあります。絵文字よりも文面の内容を優先して判断してください。
- trust は、相手への信頼・称賛・受容がはっきり読み取れる場合にだけ選んでください。

ルール:
- 入力された全てのツイートについて、入力と同じ id を付けて1件ずつ結果を返してください。
- 結果の件数と順序は入力と一致させてください。
- 感情の定義にないラベルは使用しないでください。
- 指定されたJSONスキーマに従ってのみ回答してください。
"""


class SystemPromptBuilder:
    def build(self, categories: list[str]) -> ChatPromptTemplate:
        definitions = "\n".join(
            f"- {category}: {LABEL_DEFINITIONS[category]}" for category in categories
        )
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            n_categories=len(categories),
            definitions=definitions,
        )
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", "{user_prompt}"),
        ])
        return prompt_template
