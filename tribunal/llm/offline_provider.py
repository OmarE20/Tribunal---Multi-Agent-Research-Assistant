"""Deterministic, offline LLM provider — no network, no keys, no spend.

This is what lets the entire pipeline, the test suite, and the eval run reproducibly
with nothing configured. It is NOT trying to be smart; it is trying to be *correct in
shape and deterministic in behaviour* so that:

  * the orchestration/provenance plumbing can be exercised end to end, and
  * the critic's two layers have a real (if weak) judge to measure against — the
    offline-judge eval number is an honest lower bound that the LLM judge should beat.

It switches on the `task` hint passed by each agent and reads structured inputs from
`data`, so there is no fragile prompt parsing. Real providers ignore task/data.
"""

from __future__ import annotations

from tribunal.llm.base import LLMProvider, LLMResponse, LLMUsage
from tribunal.textutil import (
    negation_conflict,
    sentence_split,
    token_recall,
    tokenize,
)
import json

# --- offline heuristic judge thresholds (distinct from the grounding threshold) --- #
# These govern ONLY the offline stand-in judge. The real LLM judge ignores them.
OFFLINE_SUPPORT_RECALL = 0.66
OFFLINE_TOPIC_RECALL = 0.34
OFFLINE_CONTRADICT_RECALL = 0.34


class OfflineProvider(LLMProvider):
    name = "offline"
    is_offline = True

    def __init__(self, n_extract: int = 3):
        self.model = "offline"
        self.judge_model = "offline"
        self.n_extract = n_extract

    # -- public API -------------------------------------------------------- #
    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        model: str | None = None,
        task: str | None = None,
        data: dict | None = None,
    ) -> LLMResponse:
        data = data or {}
        if task == "plan":
            payload = self._plan(data)
        elif task == "work":
            payload = self._work(data)
        elif task == "judge":
            payload = self._judge(data)
        elif task == "summary":
            payload = self._summary(data)
        else:
            payload = {"text": ""}

        text = json.dumps(payload)
        # Token counts are rough (offline cost is always $0) so reports aren't all zeros.
        usage = LLMUsage(prompt_tokens=len(prompt) // 4, completion_tokens=len(text) // 4, cost_usd=0.0)
        return LLMResponse(text=text, usage=usage, model="offline")

    # -- task implementations ---------------------------------------------- #
    def _plan(self, data: dict) -> dict:
        q = (data.get("question") or "").strip()
        topic = _to_topic(q)
        subs = [
            {"text": q or f"What is known about {topic}?",
             "rationale": "Directly answer the core research question."},
            {"text": f"What is the strongest evidence and key findings on {topic}?",
             "rationale": "Gather the substantiating evidence."},
            {"text": f"What are the limitations, risks, or counterarguments regarding {topic}?",
             "rationale": "Surface disagreement and gaps so the critic has something to flag."},
        ]
        return {"sub_questions": subs[: max(1, int(data.get("max_subquestions", 3)))]}

    def _work(self, data: dict) -> dict:
        sub_q = data.get("sub_question", "")
        sources = data.get("sources", []) or []

        scored: list[tuple[float, str, str]] = []  # (overlap, sentence, source_id)
        for s in sources:
            sid = s.get("id", "")
            for sent in sentence_split(s.get("content", "")):
                scored.append((token_recall(sub_q, sent), sent, sid))
        scored.sort(key=lambda t: t[0], reverse=True)

        claims, seen = [], set()
        for overlap, sent, sid in scored:
            if overlap <= 0 or sent in seen:
                continue
            seen.add(sent)
            claims.append({"text": sent, "source_ids": [sid]})
            if len(claims) >= self.n_extract:
                break

        # One synthesized "thesis" claim — a paraphrase of the sub-question. Because it
        # is not verbatim in any source, the critic legitimately may route it to
        # unverifiable; that is the abstain path showing up in a live offline run.
        if sources:
            thesis = _to_statement(sub_q)
            claims.insert(0, {"text": thesis, "source_ids": [sources[0].get("id", "")]})

        summary = " ".join(c["text"] for c in claims)
        return {"summary": summary, "claims": claims}

    def _judge(self, data: dict) -> dict:
        claim = data.get("claim", "")
        passages = data.get("passages", []) or []
        if not passages:
            return {"verdict": "not_addressed", "rationale": "No source passage was provided."}

        best = max(passages, key=lambda p: token_recall(claim, p.get("text", "")))
        best_text = best.get("text", "")
        recall = token_recall(claim, best_text)
        # Scope the contradiction check to the best-matching sentence so a stray
        # negation elsewhere in a long passage doesn't trigger a false contradiction.
        best_sentence_text = _best_sentence(claim, best_text)
        conflict = negation_conflict(claim, best_sentence_text)

        # MIXED: best passage supports but another on-topic passage conflicts.
        others_conflict = any(
            negation_conflict(claim, p.get("text", "")) and token_recall(claim, p.get("text", "")) >= OFFLINE_CONTRADICT_RECALL
            for p in passages
            if p is not best
        )

        best_sentence = _best_sentence(claim, best_text)
        if recall >= OFFLINE_SUPPORT_RECALL and not conflict and others_conflict:
            return {"verdict": "mixed", "rationale": "Sources both support and contradict the claim.",
                    "supporting_quote": best_sentence}
        if conflict and recall >= OFFLINE_CONTRADICT_RECALL:
            return {"verdict": "contradicted",
                    "rationale": "Source overlaps the claim's terms but disagrees on polarity.",
                    "refuting_quote": best_sentence}
        if recall >= OFFLINE_SUPPORT_RECALL:
            return {"verdict": "supported",
                    "rationale": "Source covers the claim's content with high lexical overlap.",
                    "supporting_quote": best_sentence}
        if recall >= OFFLINE_TOPIC_RECALL:
            return {"verdict": "not_addressed",
                    "rationale": "Source is on-topic but does not clearly state the claim."}
        return {"verdict": "not_addressed", "rationale": "Source does not address the claim."}

    def _summary(self, data: dict) -> dict:
        q = data.get("question", "")
        claims = data.get("claims", []) or []
        topic = _to_topic(q)
        head = f"This report addresses: {q}".strip()
        if claims:
            head += f" It is built from {len(claims)} verified claim(s) about {topic}."
        return {"summary": head}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_QWORDS = {"what", "why", "how", "is", "are", "does", "do", "did", "which", "when",
           "where", "who", "can", "should", "will", "would"}


def _to_topic(question: str) -> str:
    toks = [t for t in tokenize(question)]
    while toks and toks[0] in _QWORDS:
        toks.pop(0)
    topic = " ".join(toks).strip(" ?.")
    return topic or question.strip(" ?.")


def _to_statement(question: str) -> str:
    q = question.strip()
    low = q.lower()
    topic = _to_topic(q)
    if low.startswith(("what are", "what is")):
        if not topic.lower().startswith(("the ", "a ", "an ")):
            topic = f"the {topic}"
    sent = topic.rstrip(" ?.") + "."
    return sent[:1].upper() + sent[1:] if sent else q


def _best_sentence(claim: str, passage: str) -> str:
    sents = sentence_split(passage) or [passage]
    return max(sents, key=lambda s: token_recall(claim, s))
