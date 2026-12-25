from schema import Question


class QuestionBuilder:
    def __init__(self, task_type: str="score") -> None:
        self._task_type = task_type

    def build(self, criteria: list[str]) -> Question:
        return Question(
            type=self._task_type,
            instructions="How urgent is this customer inquiry?",
            criteria=criteria,
        )
