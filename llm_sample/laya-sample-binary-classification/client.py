import httpx

from schema import Payload


class LayaClient:
    def __init__(self, host: str, path: str, timeout: float = 60.0,) -> None:
        self._client = httpx.Client(base_url=host, timeout=timeout)
        self._path = path

    def predict(self, payload: Payload) -> dict:
        response = self._client.post(self._path, json=payload.model_dump())
        if response.is_error:
            print("Status:", response.status_code)
            print("Response body:", response.text)
            print("Sent payload:", payload.model_dump())
        response.raise_for_status()
        return response.json()
