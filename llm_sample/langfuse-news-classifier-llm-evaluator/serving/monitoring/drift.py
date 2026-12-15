import math
from collections import Counter

# smoothing to avoid log(0) / division by zero on empty bins
EPS = 1e-4


def to_distribution(preds: list[str | None], labels: list[str]) -> dict[str, float]:
    counts = Counter(p for p in preds if p in labels)
    total = sum(counts.values()) or 1
    return {label: counts[label] / total for label in labels}


def psi(ref: dict[str, float], cur: dict[str, float]) -> float:
    return sum(
        (cur[k] - ref[k]) * math.log((cur[k] + EPS) / (ref[k] + EPS))
        for k in ref
    )


def _kl(p: dict[str, float], q: dict[str, float]) -> float:
    return sum(p[k] * math.log(p[k] / q[k]) for k in p if p[k] > 0)


def js_divergence(ref: dict[str, float], cur: dict[str, float]) -> float:
    m = {k: (ref[k] + cur[k]) / 2 for k in ref}
    return 0.5 * _kl(ref, m) + 0.5 * _kl(cur, m)
