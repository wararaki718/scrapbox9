from schema import Payload, Question


class PayloadBuilder:
    def __init__(self, model_name: str="laya", task_type: str="score") -> None:
        self._model_name = model_name
        self._task_type = task_type

    def build(self, text: str, labels: list[str]) -> Payload:
        instructions = (
            "文章の感情的な極性を評価してください。"
            "文章全体の意味を考慮して評価してください。"
        )

        questions = {
            "sentiment": Question(
                type="score",
                instructions=instructions,
                criteria=labels
            )
        }

        return Payload(
            model=self._model_name,
            state={"text": text},
            questions=questions
        )