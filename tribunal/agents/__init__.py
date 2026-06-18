"""The four agent roles: planner, worker, critic, synthesizer."""

from tribunal.agents.critic import Critic
from tribunal.agents.planner import Planner
from tribunal.agents.synthesizer import Synthesizer
from tribunal.agents.worker import Worker

__all__ = ["Planner", "Worker", "Critic", "Synthesizer"]
