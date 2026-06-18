"""ALL critic tuning knobs live here — thresholds, weights, and the judge prompt.

This is the file you iterate on to drive precision/recall (see README "How to tune the
critic"). The two layers read their parameters from a single `CriticConfig` instance so
an experiment is a one-object change; the eval harness can sweep these without touching
agent code.
"""

from __future__ import annotations

from dataclasses import dataclass, field


JUDGE_SYSTEM = """You are a meticulous fact-checking judge in a research pipeline.
You are given a CLAIM and one or more SOURCE PASSAGES that were retrieved for it.
Decide, using ONLY the passages (never outside knowledge), how they relate to the claim.

Return ONE JSON object with these fields:
  "verdict": one of
      "supported"      - at least one passage states or directly entails the whole claim
      "contradicted"   - at least one passage asserts the opposite of the claim
      "not_addressed"  - passages are on-topic but do NOT state or entail the claim
      "mixed"          - passages both support and contradict the claim
  "rationale": one or two sentences justifying the verdict, citing the passage(s)
  "supporting_quote": a VERBATIM span from a passage that supports the claim, or null
  "refuting_quote":   a VERBATIM span from a passage that refutes the claim, or null

Rules:
- Be strict. If the passages only discuss the topic but do not actually assert the
  claim, choose "not_addressed", NOT "supported". Partial or weaker statements are
  "not_addressed".
- "supported" REQUIRES a verbatim supporting_quote drawn from the passages.
- Judge only what the passages say, not whether the claim is true in general.
"""

JUDGE_USER_TEMPLATE = """CLAIM:
{claim}

SOURCE PASSAGES:
{passages}

Respond with the JSON object only."""


@dataclass
class CriticConfig:
    # ---- Layer 1: string/semantic grounding ------------------------------ #
    # A claim whose best passage scores below this is abstained on (UNVERIFIABLE)
    # WITHOUT calling the judge. This threshold is the main recall/precision dial and
    # the main cost dial (it gates the expensive layer). Tune against the eval set.
    grounding_pass_threshold: float = 0.40
    lexical_weight: float = 0.5
    semantic_weight: float = 0.5
    # How many candidate passages to pull from the index per claim.
    grounding_top_k: int = 4

    # ---- Layer 2: LLM-as-judge ------------------------------------------- #
    judge_temperature: float = 0.0
    judge_max_tokens: int = 400
    # If True, a "supported" verdict with no supporting quote is downgraded to
    # unverifiable (guards against the judge rubber-stamping without evidence).
    require_quote_for_support: bool = True
    # Cap passages shown to the judge (cost control).
    judge_max_passages: int = 4

    judge_system: str = JUDGE_SYSTEM
    judge_user_template: str = JUDGE_USER_TEMPLATE

    # ---- bookkeeping ----------------------------------------------------- #
    notes: dict = field(default_factory=dict)


DEFAULT_CRITIC_CONFIG = CriticConfig()
