"""The cascade + verdict->status routing.

These pin the spec's load-bearing requirement: thin OR conflicting evidence must route
to UNVERIFIABLE, never SUPPORTED — and the expensive judge must be skipped when layer 1
already abstains.
"""

from tribunal.agents.critic import Critic
from tribunal.retrieve.index import Passage
from tribunal.schema import Claim, ClaimStatus
from tribunal.verify.critic_config import CriticConfig

# A passage that lexically/semantically matches the test claim, so layer 1 passes.
STRONG = [Passage("s1", "Cats are mammals and warm-blooded vertebrates.", similarity=0.95)]
# A passage unrelated to the claim, so layer 1 abstains.
WEAK = [Passage("s1", "Quarterly revenue rose in the northern region.", similarity=0.02)]
CLAIM = "Cats are mammals."


def _critic(make_stub_index, llm, passages, threshold=0.4):
    return Critic(llm, make_stub_index(passages), CriticConfig(grounding_pass_threshold=threshold))


def test_thin_evidence_routes_to_unverifiable_without_judge(make_stub_index, make_mock_llm):
    # If the judge were called it would say "supported" — prove it is NOT called.
    llm = make_mock_llm({"verdict": "supported", "supporting_quote": "x"})
    critic = _critic(make_stub_index, llm, WEAK)
    vr = critic.verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.UNVERIFIABLE
    assert vr.judge_invoked is False
    assert llm.calls == 0  # layer-1 gate saved the expensive call


def test_supported_with_quote_passes(make_stub_index, make_mock_llm):
    llm = make_mock_llm({"verdict": "supported", "supporting_quote": "Cats are mammals"})
    vr = _critic(make_stub_index, llm, STRONG).verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.SUPPORTED
    assert vr.judge_invoked is True


def test_supported_without_quote_is_downgraded(make_stub_index, make_mock_llm):
    """Judge rubber-stamps with no evidence -> we don't trust it (require_quote_for_support)."""
    llm = make_mock_llm({"verdict": "supported", "supporting_quote": None})
    vr = _critic(make_stub_index, llm, STRONG).verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.UNVERIFIABLE


def test_not_addressed_routes_to_unverifiable(make_stub_index, make_mock_llm):
    llm = make_mock_llm({"verdict": "not_addressed"})
    vr = _critic(make_stub_index, llm, STRONG).verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.UNVERIFIABLE


def test_mixed_evidence_routes_to_unverifiable(make_stub_index, make_mock_llm):
    """Conflicting evidence -> abstain, not supported."""
    llm = make_mock_llm({"verdict": "mixed", "supporting_quote": "a", "refuting_quote": "b"})
    vr = _critic(make_stub_index, llm, STRONG).verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.UNVERIFIABLE


def test_contradicted_routes_to_contradicted(make_stub_index, make_mock_llm):
    llm = make_mock_llm({"verdict": "contradicted", "refuting_quote": "Cats are reptiles"})
    vr = _critic(make_stub_index, llm, STRONG).verify_claim(Claim.create(CLAIM))
    assert vr.status == ClaimStatus.CONTRADICTED


def test_verify_all_writes_status_and_evidence(make_stub_index, make_mock_llm):
    llm = make_mock_llm({"verdict": "supported", "supporting_quote": "Cats are mammals"})
    critic = _critic(make_stub_index, llm, STRONG)
    claims = [Claim.create(CLAIM, source_ids=["s1"])]
    critic.verify_all(claims)
    c = claims[0]
    assert c.status == ClaimStatus.SUPPORTED
    assert c.verification is not None
    assert c.evidence and c.evidence[0].source_id == "s1"
    assert c.evidence[0].kind == "supporting"
