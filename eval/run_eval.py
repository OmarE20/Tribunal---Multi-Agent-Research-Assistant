"""Run the critic against the labeled set and report REAL numbers.

What it measures:
  * Critic precision/recall on catching unsupported claims (the headline metric), plus
    the full 3-class confusion and per-class scores.
  * Hallucination reduction vs a no-critic baseline (which passes every claim as
    supported) -- i.e. how many unsupported claims the critic keeps out of the report.
  * Cost & latency: per-claim critic cost/latency and the judge-invocation rate (the
    cascade's cost saving), plus an ACTUAL full-report cost/latency from one live run.

Each labeled claim is verified against its OWN fresh ephemeral index so sources never
leak between items -- this isolates critic quality from retrieval. Whatever providers
are configured are used as-is: offline => the heuristic-judge baseline (reproducible,
no keys); OPENAI_API_KEY set => the real LLM-as-judge numbers.

    python -m eval.run_eval                     # uses eval/labeled_set.json
    python -m eval.run_eval --out eval/results.json --question "..."
"""

from __future__ import annotations

import argparse
import json
import os
import time

from eval import scorer
from tribunal.agents.critic import Critic
from tribunal.config import get_settings
from tribunal.llm.factory import get_llm
from tribunal.orchestration.graph import ResearchGraph
from tribunal.retrieve.embeddings import get_embedder
from tribunal.retrieve.index import SourceIndex
from tribunal.schema import Claim, Source
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG

HERE = os.path.dirname(__file__)
DEFAULT_SET = os.path.join(HERE, "labeled_set.json")


def load_labeled_set(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["claims"]


def evaluate_claims(items: list[dict], settings) -> list[dict]:
    llm = get_llm(settings)
    embedder = get_embedder(settings)
    rows: list[dict] = []
    for item in items:
        sources = [Source.create(id=s["id"], title=s["title"], content=s["content"]) for s in item["sources"]]
        index = SourceIndex(embedder, chroma_dir=None)  # fresh, isolated per claim
        index.add_sources(sources)
        critic = Critic(llm, index, DEFAULT_CRITIC_CONFIG)
        claim = Claim.create(text=item["claim"], source_ids=[s.id for s in sources])
        t0 = time.perf_counter()
        vr = critic.verify_claim(claim)
        wall = time.perf_counter() - t0
        rows.append(
            {
                "id": item["id"],
                "gold": item["gold_status"],
                "pred": vr.status.value,
                "correct": item["gold_status"] == vr.status.value,
                "grounding_score": vr.grounding_score,
                "grounding_passed": vr.grounding_passed,
                "judge_invoked": vr.judge_invoked,
                "judge_verdict": vr.judge_verdict.value if vr.judge_verdict else None,
                "cost_usd": vr.cost_usd,
                "latency_s": round(wall, 4),
            }
        )
    return rows


def summarize_cost_latency(rows: list[dict], claims_per_report: int = 12) -> dict:
    n = len(rows) or 1
    total_cost = sum(r["cost_usd"] for r in rows)
    total_lat = sum(r["latency_s"] for r in rows)
    judged = sum(1 for r in rows if r["judge_invoked"])
    return {
        "claims_evaluated": len(rows),
        "avg_cost_per_claim_usd": total_cost / n,
        "avg_latency_per_claim_s": total_lat / n,
        "judge_invocation_rate": judged / n,  # fraction reaching layer 2 (cascade saving)
        "layer1_abstain_rate": 1 - judged / n,
        "est_critic_cost_per_report_usd": (total_cost / n) * claims_per_report,
        "est_critic_latency_per_report_s": (total_lat / n) * claims_per_report,
        "assumed_claims_per_report": claims_per_report,
    }


def live_report_metrics(question: str, settings) -> dict:
    """One real end-to-end run for actual per-report cost/latency (critic on)."""
    graph = ResearchGraph(settings)
    rep = graph.run(question, critic_enabled=True)
    m = rep.metrics
    return {
        "question": question,
        "total_cost_usd": m.total_cost_usd,
        "total_latency_s": m.total_latency_s,
        "per_node_latency_s": m.per_node_latency_s,
        "llm_calls": m.llm_calls,
        "tokens_in": m.tokens_in,
        "tokens_out": m.tokens_out,
        "num_claims": sum(m.status_counts.values()),
        "status_counts": m.status_counts,
    }


def build_results(items: list[dict], settings, question: str) -> dict:
    rows = evaluate_claims(items, settings)
    pairs = [(r["gold"], r["pred"]) for r in rows]
    return {
        "provider": settings.describe(),
        "critic_config": {
            "grounding_pass_threshold": DEFAULT_CRITIC_CONFIG.grounding_pass_threshold,
            "lexical_weight": DEFAULT_CRITIC_CONFIG.lexical_weight,
            "semantic_weight": DEFAULT_CRITIC_CONFIG.semantic_weight,
            "grounding_top_k": DEFAULT_CRITIC_CONFIG.grounding_top_k,
            "require_quote_for_support": DEFAULT_CRITIC_CONFIG.require_quote_for_support,
        },
        "scores": scorer.full_report(pairs),
        "cost_latency": summarize_cost_latency(rows),
        "live_report": live_report_metrics(question, settings),
        "per_claim": rows,
    }


def print_summary(res: dict) -> None:
    b = res["scores"]["binary"]
    base = res["scores"]["baseline_comparison"]
    cl = res["cost_latency"]
    pc = res["scores"]["per_class"]
    print("\n" + "=" * 70)
    print("TRIBUNAL CRITIC EVALUATION")
    print("=" * 70)
    print(f"Provider: {res['provider']}")
    print(f"Claims evaluated: {res['scores']['n']}")
    print("\n-- Headline: catching unsupported claims (binary) --")
    print(f"  precision = {b['precision']:.3f}   recall = {b['recall']:.3f}   f1 = {b['f1']:.3f}")
    print(f"  3-class accuracy = {res['scores']['accuracy_3class']:.3f}")
    print(f"  TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}")
    print("\n-- Per-class (one-vs-rest) --")
    for label, m in pc.items():
        print(f"  {label:13s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (support {int(m['support'])})")
    print("\n-- Confusion (rows=gold, cols=pred) --")
    cm = res["scores"]["confusion_3class"]
    print(f"  {'':13s}" + "".join(f"{l[:11]:>13s}" for l in scorer.LABELS))
    for g in scorer.LABELS:
        print(f"  {g:13s}" + "".join(f"{cm[g][p]:>13d}" for p in scorer.LABELS))
    print("\n-- Hallucination reduction vs no-critic baseline --")
    print(f"  unsupported claims: {base['total_unsupported_claims']}")
    print(f"  no-critic leaked into report: {base['no_critic_leaked']}")
    print(f"  critic leaked: {base['critic_leaked']}   caught: {base['critic_caught']}")
    print(f"  hallucination reduction: {base['hallucination_reduction']:.1%}")
    print("\n-- Cost & latency --")
    print(f"  judge-invocation rate (reach layer 2): {cl['judge_invocation_rate']:.1%}")
    print(f"  layer-1 abstain rate: {cl['layer1_abstain_rate']:.1%}")
    print(f"  avg per-claim: ${cl['avg_cost_per_claim_usd']:.6f}, {cl['avg_latency_per_claim_s']:.4f}s")
    lr = res["live_report"]
    print(f"  live report ({lr['num_claims']} claims): ${lr['total_cost_usd']:.4f}, "
          f"{lr['total_latency_s']:.3f}s, {lr['llm_calls']} LLM calls")
    print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Tribunal critic.")
    parser.add_argument("--labeled-set", default=DEFAULT_SET)
    parser.add_argument("--out", default=os.path.join(HERE, "results.json"))
    parser.add_argument("--question", default="Does intermittent fasting improve metabolic health?")
    args = parser.parse_args(argv)

    settings = get_settings()
    items = load_labeled_set(args.labeled_set)
    res = build_results(items, settings, args.question)
    print_summary(res)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
