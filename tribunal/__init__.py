"""Tribunal — multi-agent research with verifiable claims.

Pipeline: Planner -> Workers (parallel) -> Critic (two-layer verify) -> Synthesizer.
Every claim in the final report carries a status and the sources that back it, so the
UI can make every sentence clickable. See `tribunal.orchestration.graph` for the flow.
"""

__version__ = "0.1.0"
