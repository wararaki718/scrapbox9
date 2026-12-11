from typing import Any

from langfuse import Evaluation


class ExactMatchEvaluator:
    def evaluate(self, *, output: Any, expected_output: Any, **kwargs: Any) -> Evaluation:
        pred = set((output or {}).get("labels", []))
        true = set((expected_output or {}).get("labels", []))
        return Evaluation(
            name="exact_match",
            value=float(pred == true),
            comment=f"pred={sorted(pred)}, true={sorted(true)}",
        )
