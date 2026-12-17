import httpx

from prompts import DecisionQuestionBuilder


class LayaClient:
    def __init__(
        self,
        categories: list[str],
        model_name: str = "laya",
        threshold: float = 0.5,
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._categories = categories
        self._model_name = model_name
        self._threshold = threshold
        self._questions = DecisionQuestionBuilder().build(categories)
        self._client = client or httpx.Client(base_url=host, timeout=timeout)

    def decide(self, text: str) -> list[str] | None:
        # laya is a decision model: it is served by /v1/systemone, not /api/chat.
        try:
            response = self._client.post(
                "/v1/systemone",
                json={"model": self._model_name, "state": text, "questions": self._questions},
            )
            response.raise_for_status()
            answers = response.json()["answers"]
            probabilities = {category: float(answers[category]["noul"]) for category in self._categories}
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            print(f"[classify] laya request failed: {e}")
            return None
        # an empty list is a valid answer (no emotion above the threshold)
        return [category for category, p in probabilities.items() if p >= self._threshold]
