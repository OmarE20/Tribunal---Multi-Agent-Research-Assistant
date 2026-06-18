"""Eval scorer math, pinned on a hand-computed fixture.

pairs (gold, pred):
  (supported,   supported)     -> TN, 3-class correct
  (supported,   unverifiable)  -> FP (valid claim wrongly flagged)
  (contradicted, contradicted) -> TP, 3-class correct
  (contradicted, supported)    -> FN (a hallucination leaks through)
  (unverifiable, unverifiable) -> TP, 3-class correct
  (unverifiable, supported)    -> FN (leak)
  (unverifiable, contradicted) -> TP (flagged, though 3-class wrong)

=> TP=3, FP=1, FN=2, TN=1  (n=7)
   precision=3/4=0.75, recall=3/5=0.6, accuracy=4/7
   hallucination reduction = caught/unsupported = 3/5 = 0.6
"""

import math

from eval import scorer

PAIRS = [
    ("supported", "supported"),
    ("supported", "unverifiable"),
    ("contradicted", "contradicted"),
    ("contradicted", "supported"),
    ("unverifiable", "unverifiable"),
    ("unverifiable", "supported"),
    ("unverifiable", "contradicted"),
]


def approx(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def test_binary_counts_and_rates():
    b = scorer.score_binary(PAIRS)
    assert (b.tp, b.fp, b.fn, b.tn) == (3, 1, 2, 1)
    assert approx(b.precision, 0.75)
    assert approx(b.recall, 0.6)
    assert approx(b.accuracy, 4 / 7)
    assert approx(b.f1, 2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert b.support_unsupported == 5
    assert b.support_supported == 2


def test_three_class_accuracy():
    assert approx(scorer.accuracy_3class(PAIRS), 3 / 7)


def test_confusion_matrix():
    cm = scorer.confusion_3class(PAIRS)
    assert cm["supported"] == {"supported": 1, "contradicted": 0, "unverifiable": 1}
    assert cm["contradicted"] == {"supported": 1, "contradicted": 1, "unverifiable": 0}
    assert cm["unverifiable"] == {"supported": 1, "contradicted": 1, "unverifiable": 1}


def test_per_class_precision_recall():
    pc = scorer.per_class(PAIRS)
    assert approx(pc["supported"]["precision"], 1 / 3)
    assert approx(pc["supported"]["recall"], 1 / 2)
    assert approx(pc["contradicted"]["precision"], 1 / 2)
    assert approx(pc["contradicted"]["recall"], 1 / 2)
    assert approx(pc["unverifiable"]["precision"], 1 / 2)
    assert approx(pc["unverifiable"]["recall"], 1 / 3)


def test_baseline_comparison():
    base = scorer.baseline_comparison(PAIRS)
    assert base["total_unsupported_claims"] == 5
    assert base["no_critic_leaked"] == 5  # baseline passes everything as supported
    assert base["critic_leaked"] == 2
    assert base["critic_caught"] == 3
    assert approx(base["hallucination_reduction"], 0.6)


def test_full_report_shape():
    res = scorer.full_report(PAIRS)
    assert res["n"] == 7
    assert set(res.keys()) >= {"binary", "accuracy_3class", "per_class", "confusion_3class", "baseline_comparison"}
