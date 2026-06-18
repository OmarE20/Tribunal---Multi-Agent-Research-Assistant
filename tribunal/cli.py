"""Command-line entry point: run a research question end to end and print the report
with its inspectable state. `make research` calls this.

    python -m tribunal.cli "Does intermittent fasting improve metabolic health?"
    python -m tribunal.cli "..." --no-critic --json out.json --show-trace
"""

from __future__ import annotations

import argparse
import json
import sys

from tribunal.config import get_settings
from tribunal.orchestration.graph import ResearchGraph
from tribunal.schema import ClaimStatus, Report

DEFAULT_QUESTION = "Does intermittent fasting improve metabolic health?"

_MARK = {
    ClaimStatus.SUPPORTED: "[SUPPORTED]   ",
    ClaimStatus.CONTRADICTED: "[CONTRADICTED]",
    ClaimStatus.UNVERIFIABLE: "[UNVERIFIABLE]",
    ClaimStatus.UNCHECKED: "[UNCHECKED]   ",
}


def render(report: Report, show_trace: bool = False) -> str:
    out: list[str] = []
    out.append("=" * 78)
    out.append(f"QUESTION: {report.question}")
    out.append(f"critic_enabled={report.critic_enabled}")
    out.append("=" * 78)

    if report.plan:
        out.append("\nPLAN (sub-questions):")
        for i, sq in enumerate(report.plan.sub_questions, 1):
            out.append(f"  {i}. {sq.text}")

    for section in report.sections:
        out.append(f"\n## {section.heading}")
        for sent in section.sentences:
            claim = report.claims.get(sent.claim_id) if sent.claim_id else None
            mark = _MARK.get(sent.status, "")
            out.append(f"  {mark} {sent.text}")
            if claim:
                for ev in claim.evidence:
                    src = report.sources.get(ev.source_id)
                    title = src.title if src else ev.source_id
                    url = f" <{src.url}>" if src and src.url else ""
                    out.append(f"        - {ev.kind}: {title}{url}")
                    if ev.quote and ev.quote != "(unverified)":
                        out.append(f'          "{ev.quote.strip()[:200]}"')

    if report.dropped_claim_ids:
        out.append(f"\nDROPPED ({len(report.dropped_claim_ids)}):")
        for cid in report.dropped_claim_ids:
            c = report.claims.get(cid)
            if c:
                out.append(f"  - {c.text}")

    m = report.metrics
    out.append("\n" + "-" * 78)
    out.append(f"STATUS COUNTS : {m.status_counts}")
    out.append(f"COST (USD)    : ${m.total_cost_usd:.4f}   "
               f"TOKENS in/out: {m.tokens_in}/{m.tokens_out}   LLM calls: {m.llm_calls}")
    out.append(f"LATENCY (s)   : {m.total_latency_s}   per-node: {m.per_node_latency_s}")

    if show_trace:
        out.append("\nSTATE TRACE:")
        for ev in report.trace:
            out.append(f"  [{ev.node}] {ev.message}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tribunal — multi-agent research with verifiable claims.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="research question")
    parser.add_argument("--no-critic", action="store_true", help="disable the critic (no-critic baseline)")
    parser.add_argument("--max-subquestions", type=int, default=4)
    parser.add_argument("--json", dest="json_path", default=None, help="write the full report JSON here ('-' for stdout)")
    parser.add_argument("--show-trace", action="store_true", help="print the state-machine event trace")
    args = parser.parse_args(argv)

    settings = get_settings()
    print("Active configuration:", json.dumps(settings.describe(), indent=2), file=sys.stderr)

    graph = ResearchGraph(settings, max_subquestions=args.max_subquestions)
    report = graph.run(args.question, critic_enabled=not args.no_critic)

    if args.json_path:
        payload = report.model_dump_json(indent=2)
        if args.json_path == "-":
            print(payload)
        else:
            with open(args.json_path, "w", encoding="utf-8") as f:
                f.write(payload)
            print(f"Wrote report JSON to {args.json_path}", file=sys.stderr)
    else:
        print(render(report, show_trace=args.show_trace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
