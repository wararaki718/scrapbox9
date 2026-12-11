from typing import Any

from langfuse import Evaluation


class JaccardEvaluator:
    def evaluate(self, *, output: Any, expected_output: Any, **kwargs: Any) -> Evaluation:
        pred = set((output or {}).get("labels", []))
        true = set((expected_output or {}).get("labels", []))
        union = pred | true
        # both empty means the model correctly predicted "no emotion"
        value = len(pred & true) / len(union) if union else 1.0
        return Evaluation(name="jaccard", value=float(value))
