from sklearn.metrics import accuracy_score, f1_score


class Evaluator:
    def evaluate(self, Y: list[list[int]], Y_preds: list[list[int]]) -> dict[str, float]:
        # Y / Y_preds are multi-label indicator matrices, so accuracy is the exact-match (subset) accuracy
        return {
            "subset_accuracy": float(accuracy_score(Y, Y_preds)),
            "micro_f1": float(f1_score(Y, Y_preds, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(Y, Y_preds, average="macro", zero_division=0)),
            "samples_f1": float(f1_score(Y, Y_preds, average="samples", zero_division=0)),
        }
