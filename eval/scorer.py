"""Scoring for the critic eval.

Two views, both reported:

1. Headline binary task (matches the spec's framing): "catch unsupported claims
   (recall) without flagging valid ones (precision)."
     positive class = claim is NOT supported by its sources (gold in {contradicted,
     unverifiable}). The critic "flags" a claim when it predicts anything other than
     supported. So:
       TP = unsupported & flagged       FN = unsupported & passed as supported (a leak)
       FP = supported  & flagged        TN = supported  & passed
       precision = TP/(TP+FP)   recall = TP/(TP+FN)

2. Full 3-class confusion (supported / contradicted / unverifiable) + per-class
   precision/recall/F1, because conflating contradicted and unverifiable hides whether
   the critic can tell "this is wrong" from "I can't tell".

The math here is deliberately dependency-free and is pinned by tests on a fixture.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

LABELS = ["supported", "contradicted", "unverifiable"]
UNSUPPORTED = {"contradicted", "unverifiable"}


def _f1(precision: float, recall: float) -> float:
    return 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)


@dataclass
class BinaryScores:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    support_unsupported: int  # number of truly-unsupported claims (positives)
    support_supported: int


def score_binary(pairs: list[tuple[str, str]]) -> BinaryScores:
    """pairs: list of (gold_status, predicted_status)."""
    tp = fp = fn = tn = 0
    for gold, pred in pairs:
        gold_unsup = gold in UNSUPPORTED
        pred_unsup = pred in UNSUPPORTED  # "flagged" = predicted not-supported
        if gold_unsup and pred_unsup:
            tp += 1
        elif (not gold_unsup) and pred_unsup:
            fp += 1
        elif gold_unsup and (not pred_unsup):
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(pairs) if pairs else 0.0
    return BinaryScores(
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=precision, recall=recall, f1=_f1(precision, recall),
        accuracy=accuracy,
        support_unsupported=tp + fn, support_supported=tn + fp,
    )


def confusion_3class(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """matrix[gold][pred] = count."""
    matrix = {g: {p: 0 for p in LABELS} for g in LABELS}
    for gold, pred in pairs:
        if gold in matrix and pred in matrix[gold]:
            matrix[gold][pred] += 1
    return matrix


def per_class(pairs: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label in LABELS:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        out[label] = {
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "support": sum(1 for g, _ in pairs if g == label),
        }
    return out


def accuracy_3class(pairs: list[tuple[str, str]]) -> float:
    if not pairs:
        return 0.0
    return sum(1 for g, p in pairs if g == p) / len(pairs)


def baseline_comparison(pairs: list[tuple[str, str]]) -> dict:
    """Critic vs a no-critic baseline that emits every claim as 'supported'.

    Hallucination reduction = fraction of truly-unsupported claims the critic keeps out
    of the report that the baseline would have let through (== binary recall).
    """
    total_unsupported = sum(1 for g, _ in pairs if g in UNSUPPORTED)
    critic_leaked = sum(1 for g, p in pairs if g in UNSUPPORTED and p not in UNSUPPORTED)
    caught = total_unsupported - critic_leaked
    reduction = caught / total_unsupported if total_unsupported else 0.0
    return {
        "total_unsupported_claims": total_unsupported,
        "no_critic_leaked": total_unsupported,  # baseline passes everything as supported
        "critic_leaked": critic_leaked,
        "critic_caught": caught,
        "hallucination_reduction": reduction,  # share of unsupported claims caught
    }


def full_report(pairs: list[tuple[str, str]]) -> dict:
    binary = score_binary(pairs)
    return {
        "n": len(pairs),
        "binary": asdict(binary),
        "accuracy_3class": accuracy_3class(pairs),
        "per_class": per_class(pairs),
        "confusion_3class": confusion_3class(pairs),
        "baseline_comparison": baseline_comparison(pairs),
    }
