from schema import Question


class QuestionBuilder:
    def __init__(self, task_type: str="noul") -> None:
        self._task_type = task_type

    def build(self, criteria: dict[str, str]) -> Question:
        return Question(
            type=self._task_type,
            instructions="Is this inquiry related to billing or payment?",
            criteria=criteria,
        )
