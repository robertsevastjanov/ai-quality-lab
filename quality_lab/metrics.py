"""Quality metrics for a labelling model. Pure functions: no model, no files."""
from __future__ import annotations

from collections import Counter
from statistics import median

ABSTAIN = "manual_review"  # what the classifier returns when it has no valid label


def confusion(expected: list[str], predicted: list[str]) -> dict[str, Counter]:
    """confusion[expected_label][predicted_label] = count"""
    out: dict[str, Counter] = {}
    for e, p in zip(expected, predicted, strict=True):
        out.setdefault(e, Counter())[p] += 1
    return out


def per_label(expected: list[str], predicted: list[str], labels: list[str]) -> dict[str, dict[str, float]]:
    """Precision, recall and F1 for each label. An abstention counts as a miss, never as a hit."""
    result = {}
    for lab in labels:
        tp = sum(e == lab and p == lab for e, p in zip(expected, predicted))
        fp = sum(e != lab and p == lab for e, p in zip(expected, predicted))
        fn = sum(e == lab and p != lab for e, p in zip(expected, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[lab] = {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
                       "support": tp + fn}
    return result


def summary(expected: list[str], predicted: list[str], durations_ms: list[int], labels: list[str]) -> dict:
    n = len(expected)
    correct = sum(e == p for e, p in zip(expected, predicted))
    abstained = sum(p == ABSTAIN for p in predicted)
    ordered = sorted(durations_ms)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))] if ordered else 0
    return {
        "n": n,
        "accuracy": round(correct / n, 3) if n else 0.0,
        "abstain_rate": round(abstained / n, 3) if n else 0.0,
        "per_label": per_label(expected, predicted, labels),
        "confusion": {k: dict(v) for k, v in confusion(expected, predicted).items()},
        "latency_ms": {"p50": round(median(ordered)) if ordered else 0, "p95": p95},
    }


def gate(result: dict, min_accuracy: float, max_abstain_rate: float) -> list[str]:
    """Return the reasons a result fails the quality gate (empty list = pass)."""
    problems = []
    if result["accuracy"] < min_accuracy:
        problems.append(f"accuracy {result['accuracy']:.3f} < {min_accuracy:.3f}")
    if result["abstain_rate"] > max_abstain_rate:
        problems.append(f"abstain rate {result['abstain_rate']:.3f} > {max_abstain_rate:.3f}")
    return problems
