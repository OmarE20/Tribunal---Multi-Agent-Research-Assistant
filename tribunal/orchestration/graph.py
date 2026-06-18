"""The Tribunal state machine (hand-rolled, no LangGraph).

Flow:  plan -> work (workers in parallel) -> criticize -> synthesize

Each method is a node: it reads/writes the shared `ResearchState`, times itself, logs a
`StateEvent`, and accumulates token usage. The edges are fixed and linear because v1 is
scoped to single-hop / shallow multi-hop questions — there is no hidden control flow, so
the whole run is inspectable and replayable from `state.events`.

`critic_enabled=False` gives the no-critic baseline: the exact same workers, but every
claim is passed straight through as "supported" (what a system with no verification would
emit). The eval uses this to measure hallucination reduction.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from tribunal.agents.critic import Critic
from tribunal.agents.planner import Planner
from tribunal.agents.synthesizer import Synthesizer
from tribunal.agents.worker import Worker
from tribunal.config import Settings, get_settings
from tribunal.llm.factory import get_llm
from tribunal.orchestration.state import ResearchState
from tribunal.retrieve.embeddings import get_embedder
from tribunal.retrieve.index import SourceIndex
from tribunal.retrieve.search import get_search_provider
from tribunal.schema import Claim, ClaimStatus, Evidence, Report, VerificationResult
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG, CriticConfig


class ResearchGraph:
    def __init__(
        self,
        settings: Settings | None = None,
        critic_config: CriticConfig = DEFAULT_CRITIC_CONFIG,
        *,
        max_subquestions: int = 4,
        worker_max_results: int = 5,
        max_parallel_workers: int = 4,
        drop_statuses: tuple[ClaimStatus, ...] = (),
    ):
        self.settings = settings or get_settings()
        self.critic_config = critic_config
        self.worker_max_results = worker_max_results
        self.max_parallel_workers = max_parallel_workers

        self.llm = get_llm(self.settings)
        self.search = get_search_provider(self.settings)
        self.embedder = get_embedder(self.settings)
        self.index = SourceIndex(self.embedder, chroma_dir=self.settings.chroma_dir)

        self.planner = Planner(self.llm, max_subquestions=max_subquestions)
        self.worker = Worker(self.llm, self.search, max_results=worker_max_results)
        self.critic = Critic(self.llm, self.index, critic_config)
        self.synthesizer = Synthesizer(drop_statuses=drop_statuses)

    # ---- public ---------------------------------------------------------- #
    def run(self, question: str, *, critic_enabled: bool = True) -> Report:
        state = ResearchState(question=question, critic_enabled=critic_enabled)
        state.log("init", f"Research run started (critic_enabled={critic_enabled}).",
                  provider=self.llm.name, search=self.search.name)
        t_total = time.perf_counter()
        self._plan(state)
        self._work(state)
        self._criticize(state)
        self._synthesize(state)
        total = time.perf_counter() - t_total
        self._finalize(state, total)
        return state.report

    # ---- nodes ----------------------------------------------------------- #
    def _timed(self, state: ResearchState, node: str, fn) -> None:
        t0 = time.perf_counter()
        fn()
        state.node_latency[node] = round(time.perf_counter() - t0, 4)

    def _plan(self, state: ResearchState) -> None:
        def go():
            plan, usage = self.planner.plan(state.question)
            state.plan = plan
            state.add_usage(usage)
            state.log("plan", f"Decomposed into {len(plan.sub_questions)} sub-question(s).",
                      sub_questions=[sq.text for sq in plan.sub_questions])
        self._timed(state, "plan", go)

    def _work(self, state: ResearchState) -> None:
        def go():
            subqs = state.plan.sub_questions
            with ThreadPoolExecutor(max_workers=min(self.max_parallel_workers, max(1, len(subqs)))) as pool:
                results = list(pool.map(self.worker.run, subqs))
            for draft, sources, usage in results:
                state.drafts.append(draft)
                state.add_usage(usage)
                for s in sources:
                    state.sources[s.id] = s
                state.claims.extend(draft.claims)
            state.log(
                "work",
                f"{len(state.drafts)} worker(s) produced {len(state.claims)} claim(s) "
                f"from {len(state.sources)} source(s).",
                claims_per_subquestion={d.sub_question_id: len(d.claims) for d in state.drafts},
            )
        self._timed(state, "work", go)

    def _criticize(self, state: ResearchState) -> None:
        def go():
            # Index every retrieved source once, after fan-in (no concurrent writes).
            n = self.index.add_sources(list(state.sources.values()))
            if state.critic_enabled:
                self.critic.verify_all(state.claims)
                msg = "Two-layer critic verified all claims."
            else:
                _baseline_passthrough(state.claims)
                msg = "Critic DISABLED (no-critic baseline): all claims passed as supported."
            counts = _status_counts(state.claims)
            judged = sum(1 for c in state.claims if c.verification and c.verification.judge_invoked)
            state.log("criticize", msg, indexed_chunks=n, status_counts=counts, judge_invocations=judged)
        self._timed(state, "criticize", go)

    def _synthesize(self, state: ResearchState) -> None:
        def go():
            state.report = self.synthesizer.synthesize(
                state.question, state.plan, state.claims, state.sources,
                critic_enabled=state.critic_enabled,
            )
            state.log("synthesize",
                      f"Assembled report with {len(state.report.sections)} section(s), "
                      f"{len(state.report.dropped_claim_ids)} dropped.")
        self._timed(state, "synthesize", go)

    def _finalize(self, state: ResearchState, total_latency: float) -> None:
        report = state.report
        report.trace = state.events
        m = report.metrics
        m.total_cost_usd = round(state.usage.cost_usd, 6)
        m.total_latency_s = round(total_latency, 4)
        m.per_node_latency_s = state.node_latency
        m.tokens_in = state.usage.prompt_tokens
        m.tokens_out = state.usage.completion_tokens
        m.llm_calls = (
            1  # planner
            + len(state.drafts)  # workers
            + sum(1 for c in state.claims if c.verification and c.verification.judge_invoked)
        )
        m.status_counts = _status_counts(state.claims)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _baseline_passthrough(claims: list[Claim]) -> None:
    """No-critic baseline: emit every claim as supported, exactly as an unverified
    multi-agent system would. Evidence is the worker's first attached source, unchecked.
    """
    for c in claims:
        c.status = ClaimStatus.SUPPORTED
        c.verification = VerificationResult(
            status=ClaimStatus.SUPPORTED,
            notes="critic disabled (no-critic baseline) — not actually verified",
        )
        if c.source_ids:
            c.evidence = [Evidence(source_id=c.source_ids[0], quote="(unverified)", kind="related")]


def _status_counts(claims: list[Claim]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in claims:
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    return counts
