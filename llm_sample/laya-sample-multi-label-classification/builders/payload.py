from schema import Payload, Question


class PayloadBuilder:
    def __init__(
        self,
        model_name: str = "laya",
    ) -> None:
        self._model_name = model_name

    def build(self, text: str, questions: dict[str, Question]) -> dict[str, dict]:
        payload = Payload(
            model=self._model_name,
            state={"text": text},
            questions=questions,
        )
        return payload
