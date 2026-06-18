"""Layer 1 (grounding) in isolation: scoring, best-passage selection, threshold gate."""

from tribunal.retrieve.index import Passage
from tribunal.verify.critic_config import CriticConfig
from tribunal.verify.grounding import Grounder


def test_related_passage_passes_threshold():
    g = Grounder(CriticConfig(grounding_pass_threshold=0.4))
    res = g.ground(
        "Cats are mammals.",
        [Passage("s1", "Cats are mammals and are warm-blooded animals.", similarity=0.9)],
    )
    assert res.passed is True
    assert res.score >= 0.4
    assert res.best_passage.source_id == "s1"


def test_unrelated_passage_fails_threshold():
    g = Grounder(CriticConfig(grounding_pass_threshold=0.4))
    res = g.ground(
        "Cats are mammals.",
        [Passage("s1", "The stock market fell sharply on Tuesday.", similarity=0.03)],
    )
    assert res.passed is False
    assert res.score < 0.4


def test_best_passage_is_highest_scoring():
    g = Grounder(CriticConfig(grounding_pass_threshold=0.4))
    res = g.ground(
        "The Amazon is the largest river by discharge.",
        [
            Passage("weak", "Rivers are bodies of flowing water.", similarity=0.2),
            Passage("strong", "The Amazon is the largest river by discharge volume.", similarity=0.95),
        ],
    )
    assert res.best_passage.source_id == "strong"
    # scored_passages is sorted best-first
    assert res.scored_passages[0][1].source_id == "strong"


def test_lexical_only_when_no_similarity():
    """With no embedder signal, grounding is pure lexical recall (no penalty)."""
    g = Grounder(CriticConfig(grounding_pass_threshold=0.4, lexical_weight=0.5, semantic_weight=0.5))
    res = g.ground(
        "Water boils at 100 degrees.",
        [Passage("s1", "Water boils at 100 degrees at sea level.", similarity=None)],
    )
    assert res.semantic == 0.0
    assert res.score == res.lexical
    assert res.passed is True  # full lexical recall


def test_empty_passages_is_unverifiable_signal():
    g = Grounder()
    res = g.ground("anything", [])
    assert res.passed is False
    assert res.best_passage is None
    assert res.score == 0.0


def test_threshold_is_configurable():
    passages = [Passage("s1", "partial overlap of some terms here", similarity=0.5)]
    lenient = Grounder(CriticConfig(grounding_pass_threshold=0.1)).ground("some terms", passages)
    strict = Grounder(CriticConfig(grounding_pass_threshold=0.99)).ground("some terms", passages)
    assert lenient.passed is True
    assert strict.passed is False
