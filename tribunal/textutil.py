"""Small, dependency-free text utilities shared by the grounding layer and the
offline heuristic judge. Keeping them in one place means the lexical signal the
critic uses is defined exactly once.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "but", "is",
    "are", "was", "were", "be", "been", "being", "as", "at", "by", "it", "its",
    "this", "that", "these", "those", "with", "from", "into", "than", "then",
    "so", "such", "can", "could", "would", "should", "may", "might", "will",
    "has", "have", "had", "do", "does", "did", "about", "over", "under", "also",
    "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
    "their", "them", "they", "we", "you", "i", "he", "she", "his", "her",
}

# A flip of any of these between claim and source is treated as a contradiction
# signal by the cheap layer. Deliberately small; the LLM judge is the real arbiter.
NEGATIONS = {"not", "no", "never", "none", "cannot", "without", "fails", "failed",
             "false", "incorrect", "unable", "neither", "nor", "isnt", "doesnt",
             "didnt", "wasnt", "werent", "cant", "wont"}

ANTONYMS: dict[str, str] = {}
for _a, _b in [
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("rise", "fall"), ("rises", "falls"), ("rose", "fell"), ("higher", "lower"),
    ("more", "less"), ("greater", "fewer"), ("up", "down"), ("gain", "loss"),
    ("positive", "negative"), ("safe", "dangerous"), ("effective", "ineffective"),
    ("reduces", "raises"), ("reduce", "raise"), ("improves", "worsens"),
    ("accelerates", "slows"), ("supports", "refutes"), ("confirms", "denies"),
    ("benefit", "harm"), ("benefits", "harms"), ("true", "false"),
]:
    ANTONYMS[_a] = _b
    ANTONYMS[_b] = _a


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    """Tokens minus stopwords and single chars — the 'what is this about' set."""
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def token_recall(claim: str, passage: str) -> float:
    """Fraction of the claim's content tokens that appear in the passage.

    Recall (not Jaccard) because a passage is usually much longer than a claim; we
    care whether the passage *covers* the claim's terms, not how much extra it has.
    """
    c = content_tokens(claim)
    if not c:
        return 0.0
    p = set(tokenize(passage))
    return len(c & p) / len(c)


def jaccard(a: str, b: str) -> float:
    ca, cb = content_tokens(a), content_tokens(b)
    if not ca or not cb:
        return 0.0
    return len(ca & cb) / len(ca | cb)


def negation_conflict(claim: str, passage: str) -> bool:
    """True when claim and passage disagree on polarity over shared content.

    Two cheap signals: (1) an antonym of a shared content word appears in the other
    text; (2) the claim and the overlapping region of the passage differ in whether
    they carry a negation cue. Crude on purpose — it only needs to be a *hint*; the
    LLM judge makes the real contradiction call.
    """
    c_tokens = content_tokens(claim)
    p_tokens = set(tokenize(passage))

    # (1) antonym present
    for tok in c_tokens:
        anti = ANTONYMS.get(tok)
        if anti and anti in p_tokens:
            return True

    # (2) negation polarity mismatch over shared content
    shared = c_tokens & p_tokens
    if not shared:
        return False
    claim_neg = bool(set(tokenize(claim)) & NEGATIONS)
    passage_neg = bool(p_tokens & NEGATIONS)
    return claim_neg != passage_neg


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def sentence_split(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENT.split(text)
    return [p.strip() for p in parts if p.strip()]
