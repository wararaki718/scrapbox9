import pytest

from monitoring.drift import js_divergence, psi, to_distribution

LABELS = ["a", "b", "c"]


def test_to_distribution_ignores_unknown_and_none() -> None:
    dist = to_distribution(["a", "a", "b", None, "x"], LABELS)
    assert dist == {"a": pytest.approx(2 / 3), "b": pytest.approx(1 / 3), "c": 0.0}


def test_to_distribution_empty_preds() -> None:
    assert to_distribution([], LABELS) == {"a": 0.0, "b": 0.0, "c": 0.0}


def test_identical_distributions_have_zero_drift() -> None:
    dist = {"a": 0.5, "b": 0.3, "c": 0.2}
    assert psi(dist, dist) == pytest.approx(0.0)
    assert js_divergence(dist, dist) == pytest.approx(0.0)


def test_shifted_distribution_exceeds_alert_threshold() -> None:
    ref = {"a": 0.4, "b": 0.3, "c": 0.3}
    cur = {"a": 0.8, "b": 0.1, "c": 0.1}
    assert psi(ref, cur) > 0.2
    assert 0.0 < js_divergence(ref, cur) <= 0.6932  # bounded by ln(2)


def test_zero_bin_does_not_diverge() -> None:
    ref = {"a": 0.5, "b": 0.5, "c": 0.0}
    cur = {"a": 0.0, "b": 0.5, "c": 0.5}
    assert psi(ref, cur) < float("inf")
    assert js_divergence(ref, cur) <= 0.6932
