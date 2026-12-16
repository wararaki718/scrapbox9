import httpx

from prompts import DecisionQuestionBuilder


class LayaClient:
    def __init__(
        self,
        categories: list[str],
        model_name: str = "laya",
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._categories = set(categories)
        self._model_name = model_name
        self._questions = DecisionQuestionBuilder().build(categories)
        self._client = client or httpx.Client(base_url=host, timeout=timeout)

    def decide(self, text: str) -> str | None:
        # laya is a decision model: it is served by /v1/systemone, not /api/chat.
        try:
            response = self._client.post(
                "/v1/systemone",
                json={"model": self._model_name, "state": text, "questions": self._questions},
            )
            response.raise_for_status()
            label = response.json()["answers"]["category"]["choice"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            print(f"[classify] laya request failed: {e}")
            return None
        return label if label in self._categories else None
