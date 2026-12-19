from schema import Question


class QuestionsBuilder:
    def __init__(
        self,
        task_type: str = "choice",
        positive_label: str = "該当",
        negative_label: str = "非該当",
    ) -> None:
        self._task_type = task_type
        self._positive_label = positive_label
        self._negative_label = negative_label

    def build(self, labels: dict[str, str]) -> dict[str, Question]:
        questions = {}
        for label, description in labels.items():
            questions[label] = Question(
                type=self._task_type,
                instructions=(
                    f"Determine whether the following text is related to "
                    f"{label}. Select '{self._positive_label}' if it is related, "
                    f"otherwise select '{self._negative_label}'."
                ),
                criteria={
                    self._positive_label: description,
                    self._negative_label: f"Not related to {description}",
                },
            )
        return questions
