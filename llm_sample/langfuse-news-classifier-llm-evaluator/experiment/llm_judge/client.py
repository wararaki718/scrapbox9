import os
from typing import Any

import httpx


class LangfuseAdminClient:
    """LLM connection / evaluator / evaluation rule を名前で upsert する公開 API クライアント"""

    def __init__(self) -> None:
        base_url = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "http://localhost:3000")
        self._client = httpx.Client(
            base_url=f"{base_url.rstrip('/')}/api/public",
            auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
            timeout=120.0,
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        res = self._client.request(method, path, **kwargs)
        if res.is_error:
            raise RuntimeError(f"{method} {path} failed ({res.status_code}): {res.text}")
        return res.json()

    def upsert_llm_connection(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", "/llm-connections", json=payload)

    def upsert_evaluator(self, payload: dict[str, Any]) -> dict[str, Any]:
        existing = self._find_by_name("/v2/evaluators", payload["name"])
        if existing is None:
            return self._request("POST", "/v2/evaluators", json=payload)
        # 定義を更新すると新しい version になり、紐づく rule は自動で最新 version を使う
        return self._request("PATCH", f"/v2/evaluators/{existing['id']}", json=payload)

    def upsert_evaluation_rule(self, payload: dict[str, Any]) -> dict[str, Any]:
        existing = self._find_by_name("/v2/evaluation-rules", payload["name"])
        if existing is None:
            return self._request("POST", "/v2/evaluation-rules", json=payload)
        return self._request("PATCH", f"/v2/evaluation-rules/{existing['id']}", json=payload)

    def _find_by_name(self, path: str, name: str) -> dict[str, Any] | None:
        cursor = None
        while True:
            params = {"limit": 100, **({"cursor": cursor} if cursor else {})}
            page = self._request("GET", path, params=params)
            for item in page["data"]:
                if item["name"] == name:
                    return item
            cursor = page.get("meta", {}).get("cursor")
            if not cursor:
                return None
