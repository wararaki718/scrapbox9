from typing import Any

from langfuse import Evaluation


class ExactMatchEvaluator:
    def evaluate(self, *, output: Any, expected_output: Any, **kwargs: Any) -> Evaluation:
        pred = (output or {}).get("category")
        true = (expected_output or {}).get("category")
        return Evaluation(name="exact_match", value=float(pred == true), comment=f"pred={pred}, true={true}")
