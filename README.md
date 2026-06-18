# Tribunal — Multi-Agent Research With Receipts

> A multi-agent research assistant where **every claim in the report is verifiable**. A planner decomposes your question, worker agents retrieve and synthesize evidence, and a **critic fact-checks every claim against its sources** before it's allowed into the output. Click any sentence and see the exact sources that support it — or the flag explaining why it couldn't be verified.

**🎥 Demo video:** _[60–90s Loom of the clickable claim-to-source UI — placeholder, to record]_

Tribunal's entire reason to exist is **verifiability, which it *measures* rather than asserts.** The headline number is not "it works" — it's the critic's precision/recall at catching unsupported claims, reported honestly below as a v1 baseline.

---

## Why this is a deliberate 2–3 week build (not a weekend AutoGPT clone)

Standing up four agents and a state machine is fast; AI assistants are good at it. **What takes real time is making the critic reliable** — catching genuine hallucinations without over-flagging valid claims — and that balance only comes from iterating against an evaluation harness, which is itself substantial work to build. The value of this project is verifiability, and verifiability has to be *proven*. So this repository is the **complete, correct, measurable architecture** plus an **honest initial measurement** and a clearly factored critic you iterate on. That framing is a strength, not an apology.

This pass delivers the architecture and the harness; tuning the critic to strong precision/recall is the multi-week loop the harness exists to support (see [How to tune the critic](#how-to-tune-the-critic)).

---

## Architecture

```mermaid
flowchart TD
    Q([Research question]) --> P[Planner<br/>explicit sub-question plan]
    P -->|sub-questions| W1[Worker]
    P -->|run in parallel| W2[Worker]
    P --> Wn[Worker ...]
    W1 -->|claims + sources| POOL[Claims with attached sources]
    W2 --> POOL
    Wn --> POOL
    W1 -. retrieved sources .-> IDX[(ChromaDB<br/>vector index)]
    W2 -.-> IDX
    Wn -.-> IDX

    POOL --> C

    subgraph C [Critic · two-layer cascade]
        direction TB
        L1{{Layer 1: grounding<br/>lexical + semantic · cheap}}
        L1 -->|below threshold| ABS[/unverifiable — abstain<br/>judge NOT called/]
        L1 -->|passes| L2{{Layer 2: LLM-as-judge<br/>supported / contradicted /<br/>not-addressed / mixed}}
    end
    IDX -. candidate passages .-> L1

    C -->|verified claims, links intact| S[Synthesizer<br/>deterministic · never rephrases]
    S --> R([Report:<br/>every sentence clickable → sources])

    classDef abstain fill:#3a2f12,stroke:#f1b24a,color:#f1b24a;
    class ABS abstain;
```

Four agents, one explicit state machine (`plan → work → criticize → synthesize`):

| Agent | Role |
|---|---|
| **Planner** | Decomposes the question into focused, answerable sub-questions. Produces an explicit, inspectable plan — no opaque "thinking". |
| **Workers** | One per sub-question, run in parallel: search → retrieve → synthesize a draft, **with the sources attached to each claim**. |
| **Critic** | The heart. For every claim, runs the two-layer cascade and assigns **supported / contradicted / unverifiable**. |
| **Synthesizer** | Assembles verified claims into the report, **preserving the claim→source link** so the UI can make every sentence clickable. |

---

## The critic evaluation (this number *is* the project)

`make eval` runs the two-layer critic against [`eval/labeled_set.json`](eval/labeled_set.json) — 20 claims paired with sources and a known support status — and reports precision/recall, a full 3-class breakdown, hallucination reduction vs. a no-critic baseline, and cost/latency. Each claim is judged against its **own** isolated index, so this measures the *critic*, not retrieval luck.

### v1 baseline — offline heuristic judge (no API keys)

These are the **real, reproducible numbers measured in this repo with zero keys** (`make eval` in fully offline mode: deterministic heuristic judge + local hashing embeddings). They are an honest **lower bound** — a v1 baseline I will iterate on, and the floor the LLM judge should beat.

**Headline — catching unsupported claims (binary: supported vs. not):**

| Metric | Value |
|---|---|
| **Precision** | **0.917** |
| **Recall** | **0.846** |
| **F1** | **0.880** |
| 3-class accuracy | 0.700 |
| Confusion | TP = 11, FP = 1, FN = 2, TN = 6 |

**Per-class (one-vs-rest):**

| Status | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| supported | 0.750 | 0.857 | 0.800 | 7 |
| contradicted | 0.667 | **0.333** | 0.444 | 6 |
| unverifiable | 0.667 | 0.857 | 0.750 | 7 |

**Hallucination reduction vs. no-critic baseline:** the baseline (same workers, critic disabled) passes **all 13** unsupported claims into the report. The critic catches **11 of 13 → 84.6%** before they reach the reader.

**Cost / latency:** offline cost is $0; the cascade sends only **60%** of claims to the expensive layer-2 judge (40% are abstained cheaply at layer 1). A full 12-claim report runs in ~0.04s offline / 16 LLM calls.

> **Read the contradicted row honestly:** the cheap heuristic is strong at the binary "is this supported or not" call (P 0.92 / R 0.85) but **weak at distinguishing *contradiction* specifically** (recall 0.33 — it often files a contradiction under "supported" or "unverifiable"). That gap is exactly what the LLM judge is for, and exactly the kind of thing the harness is built to expose and let me tune.

### Getting the LLM-judge headline number

Set `OPENAI_API_KEY` (and optionally `TRIBUNAL_OPENAI_JUDGE_MODEL`) and re-run `make eval`. The harness is provider-agnostic — it will use the real GPT-4o judge and write fresh numbers to `eval/results.json`. **Expand the labeled set generously** (the spec calls this the one place to spend); the scorer and runner scale as-is.

---

## Quickstart

Everything runs **fully offline with no keys** (deterministic offline LLM + fixture search + local embeddings), so you can see the whole pipeline, tests, and eval immediately. Add keys to upgrade each layer.

### With `make`
```bash
make install                                   # venv + deps
make research Q="Does intermittent fasting improve metabolic health?"
make eval                                      # critic precision/recall + baseline
make test                                      # pytest (offline)
make serve                                     # backend on :8000   (separate terminal)
make frontend                                  # Vite UI on :5173    (needs Node 18+)
make docker                                    # docker compose up --build
```

### Without `make` (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m tribunal.cli "Does intermittent fasting improve metabolic health?" --show-trace
.venv\Scripts\python -m eval.run_eval
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn server.main:app --reload --port 8000
# Frontend (needs Node):  cd frontend ; npm install ; npm run dev
```

### Without `make` (Unix)
```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m tribunal.cli "..." --show-trace      # add --no-critic for the baseline
python -m eval.run_eval && pytest -q
uvicorn server.main:app --reload --port 8000
```

Open **http://localhost:5173** — the UI loads a bundled sample report (real critic output over the labeled set, with all three statuses), then run your own question or toggle the critic off to *see* the difference.

### Environment variables (all optional — see [`.env.example`](.env.example))
| Var | Effect |
|---|---|
| `OPENAI_API_KEY` | Real GPT-4o agents + judge + `text-embedding-3-small` embeddings |
| `ANTHROPIC_API_KEY` | Claude Sonnet behind the same interface (`TRIBUNAL_LLM_PROVIDER=anthropic`) |
| `TAVILY_API_KEY` / `BRAVE_SEARCH_API_KEY` | Live web search instead of the offline fixture corpus |
| `TRIBUNAL_LLM_PROVIDER`, `TRIBUNAL_SEARCH_PROVIDER`, `TRIBUNAL_EMBEDDER` | Force a specific provider (`auto` by default based on keys) |

---

## Design decisions

**1. Verification is two distinct, separately-testable layers (cheap → expensive).**
[Layer 1 — grounding](tribunal/verify/grounding.py) combines lexical token-recall and embedding similarity from the Chroma index. If the best passage scores below a threshold, the claim is abstained on **without ever calling the LLM** — this is both an accuracy gate (no evidence → no verdict) and the main cost lever. [Layer 2 — the judge](tribunal/verify/judge.py) only sees claims that cleared layer 1. The eval reports the **judge-invocation rate** so the cascade's saving is visible.

**2. The "unverifiable" path is first-class.** Abstaining correctly is the work, not a failure mode. The pipeline routes thin evidence (layer-1 abstain), on-topic-but-unstated evidence (`not_addressed`), and **conflicting evidence** (`mixed`) all to `unverifiable` — never silently to `supported`. A `require_quote_for_support` guard even downgrades a "supported" verdict that arrives without a verbatim quote. ([test_critic_routing.py](tests/test_critic_routing.py) pins this.)

**3. Explicit state, not vibes — a hand-rolled state machine (no LangGraph).** [`orchestration/graph.py`](tribunal/orchestration/graph.py) runs fixed nodes over one mutable [`ResearchState`](tribunal/orchestration/state.py); every node logs a `StateEvent`, so the full run is replayable and the UI shows the plan, the metrics, and the per-step trace. I chose a custom machine over LangGraph deliberately: v1's flow is linear (single-hop / shallow multi-hop scope), and owning the state object outright makes "inspectable" trivial and avoids a heavy, churning dependency. The interface is small enough to swap in LangGraph later if multi-hop branching demands it.

**4. The synthesizer is deterministic and never rephrases a claim.** Letting an LLM paraphrase at synthesis is the easiest place to *silently sever* the claim→source link (the reworded sentence no longer matches what was verified). So the [synthesizer](tribunal/agents/synthesizer.py) emits each verified claim **verbatim** as one clickable sentence carrying its id and status. Provenance is preserved by construction, and [test_provenance.py](tests/test_provenance.py) enforces it.

**5. Provider-agnostic + offline-first.** Every external dependency (LLM, search, embeddings) sits behind an interface with a real implementation **and** a deterministic offline fallback, so the whole system — including the eval — runs with no network and no spend. That's what makes the baseline number reproducible by anyone who clones the repo.

---

## How to tune the critic

This is the iteration loop the harness exists for. Everything you'd touch is factored into **one file** and the prompts:

- **[`tribunal/verify/critic_config.py`](tribunal/verify/critic_config.py)** — all knobs in one `CriticConfig`: `grounding_pass_threshold` (the precision/recall *and* cost dial), `lexical_weight` / `semantic_weight`, `grounding_top_k`, `require_quote_for_support`, and the **judge system prompt** (the highest-leverage lever).

**The loop:**
1. `make eval` → read precision/recall, the 3-class confusion, and `eval/results.json`.
2. Find the failure mode (e.g. the contradicted-recall gap above). Adjust a threshold, a weight, or the judge prompt.
3. Re-run `make eval`. Keep the change if precision/recall improved without regressing the other.
4. **Grow `eval/labeled_set.json`** — more labeled claims = more trustworthy numbers. This is where to spend.

Because each layer is independently tested ([grounding](tests/test_grounding.py), [judge](tests/test_judge.py)), you can tune one without fear of silently breaking the other.

---

## Project structure
```
tribunal/
  tribunal/
    orchestration/   state machine (graph.py) + inspectable ResearchState (state.py)
    agents/          planner · worker · critic · synthesizer
    retrieve/        search providers (tavily/brave/offline) · Chroma index · embedders
    verify/          grounding.py (L1) · judge.py (L2) · critic_config.py (all tuning)
    llm/             provider interface + openai / anthropic / offline
    schema.py        Claim, Source, Plan, Report, ... (provenance contract)
    config.py        env-driven, key-aware settings
    cli.py           run a question end to end
  server/            FastAPI: /api/research, /api/runs/{id}, /api/sample, state trace
  frontend/          React + Vite: clickable claim→source report, status flags
  eval/              labeled_set.json · scorer.py · run_eval.py · make_sample_report.py
  tests/             grounding · judge · routing-to-unverifiable · provenance · scorer
  Dockerfile · frontend/Dockerfile · docker-compose.yml · Makefile · .env.example
```

---

## Limitations & future work

**Honest about what this critic can and can't do:**

- **The critic can only refute a claim if the refuting evidence was retrieved.** It checks claims against *retrieved* sources; a confident hallucination whose contradicting evidence never made it into the source set will pass grounding and may be judged "supported". Stronger retrieval (more sources, query expansion, contradiction-seeking search) is the highest-value next step.
- **The offline heuristic judge is weak at contradiction** (recall 0.33 above) and only a stand-in; the headline number needs the LLM judge (`OPENAI_API_KEY` + `make eval`).
- **The labeled set is a seed (20 claims).** Numbers from 20 claims are directional, not definitive — expanding it generously is explicitly the next priority.
- **Scope is single-hop / shallow multi-hop by design.** Deep multi-hop questions (where a sub-answer feeds the next sub-question) are out of v1 scope.
- **Grounding's semantic signal is only as good as the embedder.** Offline uses a hashing embedder (lexical-ish); real semantics need `text-embedding-3-small`.
- **Latency/cost scale with claim count** since the judge is per-claim; batching the judge and caching are open optimizations.

### Prioritized next steps
1. Run `make eval` with `OPENAI_API_KEY` → record the LLM-judge headline numbers.
2. Expand `eval/labeled_set.json` to 100+ claims across more domains and adversarial cases.
3. Tune `grounding_pass_threshold` and the judge prompt against the bigger set (close the contradicted-recall gap first).
4. Improve retrieval (more results, dedup, contradiction-seeking queries) to attack the "evidence never retrieved" limitation.
5. Record the Loom demo of the clickable UI.

---

_Built around the one problem most multi-agent demos ignore and that actually matters in production: **hallucination and verifiability.** A research agent that confidently cites things it made up is worse than useless — so Tribunal measures whether its critic actually catches them._
