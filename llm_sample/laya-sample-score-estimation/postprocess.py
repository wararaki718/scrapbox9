from schema import Result


class Postprocessor:
    def transform(self, response: dict[str, dict]) -> Result:
        answer = response["answers"]["sentiment"]
        return Result(
            score=answer["score"],
            probabilities=answer["probabilities"],
            confidence=answer["confidence"],
            legend=answer["legend"]
        )
