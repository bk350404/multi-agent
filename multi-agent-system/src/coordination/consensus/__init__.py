"""
Consensus algorithms package.
"""

from .voting import VotingConsensus
from .raft import RaftConsensus

__all__ = ["VotingConsensus", "RaftConsensus"]