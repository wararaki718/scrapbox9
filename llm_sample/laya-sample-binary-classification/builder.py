from schema import Payload, Question


class PayloadBuilder:
    def __init__(self, model_name: str="laya", task_type: str="noul") -> None:
        self._model_name = model_name
        self._task_type = task_type

    def build(self, text: str, labels: dict[str, str]) -> Payload:
        questions = {}
        for label, question_text in labels.items():
            question = Question(type=self._task_type, instructions=question_text)
            questions[label] = question

        payload = Payload(
            model=self._model_name,
            state={"text": text},
            questions=questions,
        )
        return payload
