"""
Coordination package - Multi-agent coordination mechanisms.
"""

from .consensus.voting import VotingConsensus
from .consensus.raft import RaftConsensus
from .negotiation.contract_net import ContractNetProtocol
from .negotiation.auction import AuctionProtocol
from .conflict_resolution import ConflictResolver

__all__ = [
    "VotingConsensus",
    "RaftConsensus", 
    "ContractNetProtocol",
    "AuctionProtocol",
    "ConflictResolver"
]