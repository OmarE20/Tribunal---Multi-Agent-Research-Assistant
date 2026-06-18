"""Explicit, inspectable orchestration: a hand-rolled state machine (no LangGraph).

See `graph.ResearchGraph` for the flow plan -> work -> criticize -> synthesize and
`state.ResearchState` for the single mutable state object every node reads and writes.
"""

from tribunal.orchestration.graph import ResearchGraph
from tribunal.orchestration.state import ResearchState

__all__ = ["ResearchGraph", "ResearchState"]
