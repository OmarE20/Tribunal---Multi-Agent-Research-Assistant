"""Claim -> source provenance must survive synthesis intact.

This is the property the clickable UI depends on: every rendered sentence resolves to a
claim, every claim resolves to its sources, claim text is preserved VERBATIM (the
synthesizer must not paraphrase), and statuses are carried through.
"""

from tribunal.agents.synthesizer import Synthesizer
from tribunal.schema import (
    Claim,
    ClaimStatus,
    Evidence,
    Plan,
    Source,
    SubQuestion,
    VerificationResult,
)


def _fixture():
    sq = SubQuestion.create("What are the metabolic effects?")
    plan = Plan(question="Q", sub_questions=[sq])
    sources = {
        "src1": Source(id="src1", title="Study A", content="...", url="http://a"),
        "src2": Source(id="src2", title="Study B", content="...", url="http://b"),
    }
    claims = [
        Claim(id="c1", text="Effect X is real.", sub_question_id=sq.id, source_ids=["src1"],
              status=ClaimStatus.SUPPORTED,
              evidence=[Evidence(source_id="src1", quote="X is real", kind="supporting")],
              verification=VerificationResult(status=ClaimStatus.SUPPORTED)),
        Claim(id="c2", text="Effect Y is false.", sub_question_id=sq.id, source_ids=["src2"],
              status=ClaimStatus.CONTRADICTED,
              evidence=[Evidence(source_id="src2", quote="Y is false", kind="refuting")]),
        Claim(id="c3", text="Effect Z is unclear.", sub_question_id=sq.id, source_ids=["src1"],
              status=ClaimStatus.UNVERIFIABLE,
              evidence=[Evidence(source_id="src1", quote="maybe", kind="related")]),
    ]
    return plan, claims, sources


def test_every_sentence_resolves_to_claim_and_sources():
    plan, claims, sources = _fixture()
    report = Synthesizer().synthesize("Q", plan, claims, sources)
    rendered = [s for sec in report.sections for s in sec.sentences]
    assert rendered, "expected rendered sentences"
    for sent in rendered:
        assert sent.claim_id in report.claims  # sentence -> claim
        claim = report.claims[sent.claim_id]
        assert sent.text == claim.text  # verbatim, not paraphrased
        assert sent.status == claim.status  # status carried through
        for ev in claim.evidence:
            assert ev.source_id in report.sources  # claim -> source


def test_status_preserved_and_counted():
    plan, claims, sources = _fixture()
    report = Synthesizer().synthesize("Q", plan, claims, sources)
    assert report.metrics.status_counts == {"supported": 1, "contradicted": 1, "unverifiable": 1}


def test_supported_first_ordering():
    plan, claims, sources = _fixture()
    report = Synthesizer().synthesize("Q", plan, claims, sources)
    statuses = [s.status for s in report.sections[0].sentences]
    assert statuses[0] == ClaimStatus.SUPPORTED  # supported rendered first


def test_drop_policy_moves_claims_out_of_render_but_keeps_registry():
    plan, claims, sources = _fixture()
    report = Synthesizer(drop_statuses=(ClaimStatus.UNVERIFIABLE,)).synthesize("Q", plan, claims, sources)
    rendered_ids = {s.claim_id for sec in report.sections for s in sec.sentences}
    assert "c3" not in rendered_ids  # dropped from prose
    assert "c3" in report.dropped_claim_ids
    assert "c3" in report.claims  # still in the registry so the UI can list it


def test_default_keeps_unverifiable_visibly_flagged():
    plan, claims, sources = _fixture()
    report = Synthesizer().synthesize("Q", plan, claims, sources)
    rendered_ids = {s.claim_id for sec in report.sections for s in sec.sentences}
    assert "c3" in rendered_ids  # kept, just flagged
    assert report.dropped_claim_ids == []
