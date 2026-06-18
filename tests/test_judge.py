"""Layer 2 (judge) in isolation.

Two angles: (1) the Judge correctly parses whatever a model returns (using MockLLM),
and (2) the offline heuristic judge produces sane verdicts deterministically — this is
the judge the keyless eval actually measures.
"""

from tribunal.llm.offline_provider import OfflineProvider
from tribunal.retrieve.index import Passage
from tribunal.schema import JudgeVerdict
from tribunal.verify.judge import Judge, _parse_verdict


def test_judge_parses_model_json(make_mock_llm):
    llm = make_mock_llm(
        {"verdict": "supported", "rationale": "stated directly",
         "supporting_quote": "the sky is blue", "refuting_quote": None}
    )
    res = Judge(llm).judge("The sky is blue.", [Passage("s1", "the sky is blue", 0.9)])
    assert res.verdict == JudgeVerdict.SUPPORTED
    assert res.supporting_quote == "the sky is blue"
    assert llm.calls == 1


def test_parse_verdict_tolerates_synonyms():
    assert _parse_verdict("SUPPORTED") == JudgeVerdict.SUPPORTED
    assert _parse_verdict("the source refutes it") == JudgeVerdict.CONTRADICTED
    assert _parse_verdict("entailed by the passage") == JudgeVerdict.SUPPORTED
    assert _parse_verdict("garbage") == JudgeVerdict.NOT_ADDRESSED  # safe default = abstain


def test_offline_judge_supported():
    judge = Judge(OfflineProvider())
    res = judge.judge(
        "Pure water boils at 100 degrees Celsius at sea level.",
        [Passage("s1", "Pure water boils at 100 degrees Celsius at sea level.", 0.9)],
    )
    assert res.verdict == JudgeVerdict.SUPPORTED
    assert res.supporting_quote


def test_offline_judge_contradicted_on_negation_flip():
    judge = Judge(OfflineProvider())
    res = judge.judge(
        "The Great Wall is visible from space with the naked eye.",
        [Passage("s1", "The Great Wall is not visible from space with the naked eye.", 0.9)],
    )
    assert res.verdict == JudgeVerdict.CONTRADICTED


def test_offline_judge_not_addressed_when_off_topic():
    judge = Judge(OfflineProvider())
    res = judge.judge(
        "Saturn has more than 140 confirmed moons.",
        [Passage("s1", "Saturn is the sixth planet and has a prominent ring system.", 0.5)],
    )
    assert res.verdict == JudgeVerdict.NOT_ADDRESSED
