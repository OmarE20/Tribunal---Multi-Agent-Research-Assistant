"""Core data types for Tribunal.

These models are the contract that carries the **claim -> source** link through every
stage of the pipeline. Nothing downstream is allowed to sever provenance:

    Source            a retrieved document (web result or labeled-set fixture)
    Claim             an atomic statement + the source ids it rests on + its status
    VerificationResult the critic's two-layer verdict for one claim (grounding + judge)
    Plan / SubQuestion the planner's explicit, inspectable decomposition
    WorkerDraft       one worker's synthesized answer to one sub-question
    Report            the final assembled output; `claims` and `sources` are id-keyed
                      registries the UI clicks into, `sections` are the rendered prose.

Every Claim has a stable `id`; the synthesizer preserves that id (and its sources)
so the frontend can resolve any sentence back to the exact evidence.
"""

from __future__ import annotations

import hashlib
import time
from enum import Enum

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class ClaimStatus(str, Enum):
    """Final disposition of a claim. UNCHECKED is the pre-critic state."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"
    UNCHECKED = "unchecked"


class JudgeVerdict(str, Enum):
    """Layer-2 (LLM-as-judge) raw verdict, before mapping to a ClaimStatus."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ADDRESSED = "not_addressed"  # source is on-topic but does not state the claim
    MIXED = "mixed"  # sources both support and refute -> we abstain (unverifiable)


# --------------------------------------------------------------------------- #
# Id helpers — short, stable, content-addressed ids keep provenance debuggable.
# --------------------------------------------------------------------------- #
def make_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
class Source(BaseModel):
    """A retrieved document. `content` is what the grounding pass indexes/searches."""

    id: str
    title: str
    content: str
    url: str | None = None
    snippet: str | None = None
    provider: str | None = None  # which search backend produced it
    score: float | None = None  # search-time relevance, if any

    @classmethod
    def create(cls, title: str, content: str, **kw) -> "Source":
        sid = kw.pop("id", None) or make_id("src", kw.get("url") or title, content[:120])
        return cls(id=sid, title=title, content=content, **kw)


# --------------------------------------------------------------------------- #
# Claims + verification
# --------------------------------------------------------------------------- #
class Evidence(BaseModel):
    """A specific passage from a source, attached to a claim as (counter)evidence."""

    source_id: str
    quote: str
    kind: str = "related"  # supporting | refuting | related
    grounding_score: float | None = None


class VerificationResult(BaseModel):
    """The critic's full, inspectable verdict for one claim.

    Layer 1 (grounding) always runs and is cheap. Layer 2 (judge) only runs if layer 1
    passes — that cascade is the cost/accuracy decision at the heart of the project.
    """

    status: ClaimStatus

    # Layer 1 — string/semantic grounding
    grounding_score: float = 0.0
    grounding_passed: bool = False
    best_source_id: str | None = None
    best_passage: str | None = None
    lexical_score: float = 0.0
    semantic_score: float = 0.0

    # Layer 2 — LLM-as-judge (only when grounding_passed)
    judge_invoked: bool = False
    judge_verdict: JudgeVerdict | None = None
    judge_rationale: str | None = None
    supporting_quote: str | None = None
    refuting_quote: str | None = None

    # Bookkeeping
    cost_usd: float = 0.0
    latency_s: float = 0.0
    notes: str | None = None


class Claim(BaseModel):
    """An atomic statement plus everything needed to verify it and trace it to sources."""

    id: str
    text: str
    sub_question_id: str | None = None
    # Provenance candidates the worker attached (the sources it actually used).
    source_ids: list[str] = Field(default_factory=list)
    # Confirmed evidence chosen by the critic (preserved into the report).
    evidence: list[Evidence] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.UNCHECKED
    verification: VerificationResult | None = None

    @classmethod
    def create(cls, text: str, sub_question_id: str | None = None, **kw) -> "Claim":
        cid = kw.pop("id", None) or make_id("clm", text, sub_question_id or "")
        return cls(id=cid, text=text, sub_question_id=sub_question_id, **kw)


# --------------------------------------------------------------------------- #
# Planning + worker output
# --------------------------------------------------------------------------- #
class SubQuestion(BaseModel):
    id: str
    text: str
    rationale: str | None = None

    @classmethod
    def create(cls, text: str, rationale: str | None = None) -> "SubQuestion":
        return cls(id=make_id("sq", text), text=text, rationale=rationale)


class Plan(BaseModel):
    question: str
    sub_questions: list[SubQuestion]
    notes: str | None = None


class WorkerDraft(BaseModel):
    """One worker's answer to one sub-question: prose plus the atomic claims behind it."""

    sub_question_id: str
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Report (the UI surface)
# --------------------------------------------------------------------------- #
class ReportSentence(BaseModel):
    """A unit of rendered prose. If `claim_id` is set, the UI makes it clickable."""

    text: str
    claim_id: str | None = None
    status: ClaimStatus | None = None


class ReportSection(BaseModel):
    heading: str
    sub_question_id: str | None = None
    sentences: list[ReportSentence] = Field(default_factory=list)


class StateEvent(BaseModel):
    """One transition in the state machine — the inspectable 'explicit state' trace."""

    node: str
    message: str
    at: float = Field(default_factory=time.time)
    data: dict = Field(default_factory=dict)


class RunMetrics(BaseModel):
    total_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    per_node_latency_s: dict[str, float] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)


class Report(BaseModel):
    """Final assembled output.

    `claims` and `sources` are id-keyed registries: the rendered `sentences` reference
    claims by id, claims reference sources by id, so the frontend resolves any sentence
    all the way to the exact supporting passage. `dropped_claim_ids` are claims the
    critic rejected outright (vs. flagged-and-kept) — surfaced so abstention is visible.
    """

    question: str
    sections: list[ReportSection] = Field(default_factory=list)
    plan: Plan | None = None
    claims: dict[str, Claim] = Field(default_factory=dict)
    sources: dict[str, Source] = Field(default_factory=dict)
    dropped_claim_ids: list[str] = Field(default_factory=list)
    trace: list[StateEvent] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    critic_enabled: bool = True
    created_at: float = Field(default_factory=time.time)
