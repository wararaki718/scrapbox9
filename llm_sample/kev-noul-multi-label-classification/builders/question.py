from schema import Question


class QuestionBuilder:
    def __init__(self, task_type: str="noul") -> None:
        self._task_type = task_type

    def build(self, criteria: dict[str, str]) -> dict[str, Question]:
        questions = {}
        for key, value in criteria.items():
            questions[key] = Question(
                type=self._task_type,
                instructions=f"Is this inquiry related to {value}?",
                criteria={
                    "true": f"The inquiry is related to {value}.",
                    "false": f"The inquiry is not related to {value}."
                }
            )
        return questions
