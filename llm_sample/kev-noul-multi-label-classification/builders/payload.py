from schema import Payload, Question


class PayloadBuilder:
    def __init__(self, model_name: str="kev:0.8b-mlx-bf16") -> None:
        self._model_name = model_name

    def build(self, text: str, questions: dict[str, Question]) -> Payload:
        return Payload(
            model=self._model_name,
            questions=questions,
            state={"text": text},
        )
