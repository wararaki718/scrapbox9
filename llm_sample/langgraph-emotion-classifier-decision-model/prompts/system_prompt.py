# label definitions follow the SemEval 2018 Task 1 (E-c) annotation guideline
LABEL_DEFINITIONS: dict[str, str] = {
    "anger": "anger (also includes annoyance and rage)",
    "anticipation": "anticipation (also includes interest and vigilance)",
    "disgust": "disgust (also includes disinterest, dislike and loathing)",
    "fear": "fear (also includes apprehension, anxiety and terror)",
    "joy": "joy (also includes serenity and ecstasy)",
    "love": "love (also includes affection)",
    "optimism": "optimism (also includes hopefulness and confidence)",
    "pessimism": "pessimism (also includes cynicism and no confidence)",
    "sadness": "sadness (also includes pensiveness and grief)",
    "surprise": "surprise (also includes distraction and amazement)",
    "trust": "trust (also includes acceptance, liking and admiration)",
}

INSTRUCTIONS_TEMPLATE = "Does the author of this English tweet express {definition}?"


class DecisionQuestionBuilder:
    def build(self, categories: list[str]) -> dict:
        # multi-label: one true/false (noul) question per emotion, all answered in a single forward pass
        return {
            category: {
                "type": "noul",
                "instructions": INSTRUCTIONS_TEMPLATE.format(definition=LABEL_DEFINITIONS[category]),
                "criteria": {
                    "true": f"The tweet expresses {category}.",
                    "false": f"The tweet does not express {category}.",
                },
            }
            for category in categories
        }
