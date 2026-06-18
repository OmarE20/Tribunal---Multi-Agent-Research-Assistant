"""Two-layer verification: layer 1 grounding (cheap), layer 2 LLM-as-judge (expensive)."""

from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG, CriticConfig
from tribunal.verify.grounding import Grounder, GroundingResult
from tribunal.verify.judge import Judge, JudgeResult

__all__ = [
    "CriticConfig",
    "DEFAULT_CRITIC_CONFIG",
    "Grounder",
    "GroundingResult",
    "Judge",
    "JudgeResult",
]
