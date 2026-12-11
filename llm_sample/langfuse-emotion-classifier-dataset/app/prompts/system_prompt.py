import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from schema import Tweet
from .few_shot import FEW_SHOT_EXAMPLES
from .user_prompt import UserPromptBuilder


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

# label frequencies of the English train split, used as a prior for rare labels
LABEL_FREQUENCIES = {
    "anger": 0.37,
    "anticipation": 0.14,
    "disgust": 0.38,
    "fear": 0.18,
    "joy": 0.36,
    "love": 0.10,
    "optimism": 0.29,
    "pessimism": 0.12,
    "sadness": 0.29,
    "surprise": 0.05,
    "trust": 0.05,
}

SYSTEM_PROMPT_TEMPLATE_V1 = """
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

SYSTEM_PROMPT_TEMPLATE_V2 = """
あなたは高精度な感情マルチラベル分類器です。

ユーザーから id 付きの英語ツイートが複数件与えられます。
各ツイートを読み、投稿者本人が感じている感情を次の{n_categories}種類からすべて選択してください（複数選択可・該当なしは空リスト）。
登場人物や読み手の感情ではなく、投稿者の心理状態を判定してください。

感情の定義（括弧内は学習データでの出現率）:
{definitions}

判定の指針:
- 主要な感情だけでなく、文面から読み取れる副次的な感情もすべて選んでください（1件あたり平均2つ程度の感情が付きます）。
- よく一緒に付くラベル:
  - anger と disgust はほぼ常にセットです。片方を選んだら、もう片方も強く検討してください。
  - 好意・感謝・称賛・❤ は joy + love + optimism の組み合わせになりやすいです。
  - 前向きな内容には joy に加えて optimism も付くことが多いです。
  - 嘆きや諦めには sadness と pessimism が同時に付くことが多いです。
- pessimism は「先行きが悪くなる・どうせ無理」という見通しや諦めが書かれている場合だけ選んでください。
  他者への批判・怒り・不満だけなら pessimism ではなく anger + disgust です。
- anticipation・trust・surprise・fear は出現率が低いラベルです。明確な根拠がある場合だけ選び、迷ったら付けないでください。
  - 感謝や好意（例: "My pleasure 😊"）は trust ではなく joy + love + optimism です。
- ハッシュタグ（#terrifying、#crying、#relieved など）や絵文字（😊、❤、😭 など）は投稿者の感情を示す強い手がかりです。
  皮肉であることが文面から明らかな場合だけ割り引いてください。

ルール:
- 入力された全てのツイートについて、入力と同じ id を付けて1件ずつ結果を返してください。
- 結果の件数と順序は入力と一致させてください。
- 感情の定義にないラベルは使用しないでください。
- 指定されたJSONスキーマに従ってのみ回答してください。
"""


class SystemPromptBuilder:
    def __init__(self, version: str = "v2") -> None:
        if version not in ("v1", "v2"):
            raise ValueError(f"unknown prompt version: {version}")
        self._version = version

    def _few_shot_messages(self) -> list[BaseMessage]:
        user_prompt_builder = UserPromptBuilder(self._version)
        messages: list[BaseMessage] = []
        for text, labels in FEW_SHOT_EXAMPLES:
            # plain messages are not templated, so the JSON braces need no escaping
            messages.append(HumanMessage(user_prompt_builder.build([Tweet(tweet_id=0, text=text)], with_checklist=False)))
            messages.append(AIMessage(json.dumps({"results": [{"id": 0, "labels": labels}]}, ensure_ascii=False)))
        return messages

    def build(self, categories: list[str]) -> ChatPromptTemplate:
        if self._version == "v1":
            definitions = "\n".join(
                f"- {category}: {LABEL_DEFINITIONS[category]}" for category in categories
            )
            system_prompt = SYSTEM_PROMPT_TEMPLATE_V1.format(
                n_categories=len(categories),
                definitions=definitions,
            )
            return ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("user", "{user_prompt}"),
            ])

        definitions = "\n".join(
            f"- {category}: {LABEL_DEFINITIONS[category]}（{LABEL_FREQUENCIES[category]:.0%}）"
            for category in categories
        )
        system_prompt = SYSTEM_PROMPT_TEMPLATE_V2.format(
            n_categories=len(categories),
            definitions=definitions,
        )
        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            *self._few_shot_messages(),
            ("user", "{user_prompt}"),
        ])
