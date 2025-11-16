"""
Voting-based Consensus Algorithm
Implements various voting mechanisms for multi-agent consensus.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Callable
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class VoteType(Enum):
    """Types of votes."""
    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


class VotingMethod(Enum):
    """Voting methods."""
    SIMPLE_MAJORITY = "simple_majority"
    ABSOLUTE_MAJORITY = "absolute_majority"
    SUPERMAJORITY = "supermajority"
    UNANIMOUS = "unanimous"
    WEIGHTED = "weighted"
    RANKED_CHOICE = "ranked_choice"


class ProposalStatus(Enum):
    """Status of a proposal."""
    DRAFT = "draft"
    ACTIVE = "active"
    PASSED = "passed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


@dataclass
class Vote:
    """Represents a single vote."""
    voter_id: str
    vote_type: VoteType
    weight: float = 1.0
    timestamp: datetime = field(default_factory=datetime.now)
    reasoning: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Proposal:
    """Represents a proposal for voting."""
    proposal_id: str
    title: str
    description: str
    proposer_id: str
    proposal_data: Dict[str, Any]
    voting_method: VotingMethod
    threshold: float  # Required percentage/count for passing
    eligible_voters: Set[str]
    votes: Dict[str, Vote] = field(default_factory=dict)
    status: ProposalStatus = ProposalStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    voting_deadline: Optional[datetime] = None
    execution_callback: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class VotingConsensus:
    """
    Implements voting-based consensus mechanisms for multi-agent systems.
    Supports various voting methods and proposal management.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"voting_consensus.{agent_id}")
        
        # Voting state
        self.proposals: Dict[str, Proposal] = {}
        self.agent_weights: Dict[str, float] = {}
        self.voting_history: List[Dict[str, Any]] = []
        
        # Configuration
        self.default_voting_duration = self.config.get("default_voting_duration", 300)  # 5 minutes
        self.auto_execute = self.config.get("auto_execute", True)
        self.require_quorum = self.config.get("require_quorum", True)
        self.quorum_threshold = self.config.get("quorum_threshold", 0.5)  # 50%
        
        # Event handlers
        self.event_handlers: Dict[str, List[Callable]] = {}
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        self.logger.info(f"Voting consensus initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the voting consensus system."""
        # Start background tasks
        self.background_tasks.add(asyncio.create_task(self._monitor_proposals()))
        
        self.logger.info("Voting consensus system initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the voting consensus system."""
        # Cancel background tasks
        for task in self.background_tasks:
            task.cancel()
        
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info("Voting consensus system shutdown")
    
    def set_agent_weight(self, agent_id: str, weight: float) -> None:
        """Set voting weight for an agent."""
        self.agent_weights[agent_id] = weight
        self.logger.debug(f"Set voting weight for {agent_id}: {weight}")
    
    def add_event_handler(self, event_type: str, handler: Callable) -> None:
        """Add an event handler."""
        if event_type not in self.event_handlers:
            self.event_handlers[event_type] = []
        
        self.event_handlers[event_type].append(handler)
        self.logger.debug(f"Added event handler for {event_type}")
    
    async def create_proposal(
        self,
        title: str,
        description: str,
        proposal_data: Dict[str, Any],
        eligible_voters: List[str],
        voting_method: VotingMethod = VotingMethod.SIMPLE_MAJORITY,
        threshold: Optional[float] = None,
        voting_duration: Optional[int] = None,
        execution_callback: Optional[Callable] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a new proposal for voting."""
        
        proposal_id = str(uuid.uuid4())
        
        # Set default threshold based on voting method
        if threshold is None:
            threshold = self._get_default_threshold(voting_method)
        
        # Set voting deadline
        voting_deadline = None
        if voting_duration:
            voting_deadline = datetime.now() + timedelta(seconds=voting_duration)
        elif self.default_voting_duration:
            voting_deadline = datetime.now() + timedelta(seconds=self.default_voting_duration)
        
        proposal = Proposal(
            proposal_id=proposal_id,
            title=title,
            description=description,
            proposer_id=self.agent_id,
            proposal_data=proposal_data,
            voting_method=voting_method,
            threshold=threshold,
            eligible_voters=set(eligible_voters),
            voting_deadline=voting_deadline,
            execution_callback=execution_callback,
            metadata=metadata or {}
        )
        
        self.proposals[proposal_id] = proposal
        
        # Emit event
        await self._emit_event("proposal_created", {
            "proposal_id": proposal_id,
            "proposal": proposal
        })
        
        self.logger.info(f"Created proposal {proposal_id}: {title}")
        return proposal_id
    
    async def start_voting(self, proposal_id: str) -> bool:
        """Start voting on a proposal."""
        if proposal_id not in self.proposals:
            self.logger.error(f"Proposal {proposal_id} not found")
            return False
        
        proposal = self.proposals[proposal_id]
        
        if proposal.status != ProposalStatus.DRAFT:
            self.logger.error(f"Proposal {proposal_id} is not in draft status")
            return False
        
        proposal.status = ProposalStatus.ACTIVE
        
        # Emit event
        await self._emit_event("voting_started", {
            "proposal_id": proposal_id,
            "proposal": proposal
        })
        
        self.logger.info(f"Started voting on proposal {proposal_id}")
        return True
    
    async def cast_vote(
        self,
        proposal_id: str,
        voter_id: str,
        vote_type: VoteType,
        reasoning: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Cast a vote on a proposal."""
        
        if proposal_id not in self.proposals:
            self.logger.error(f"Proposal {proposal_id} not found")
            return False
        
        proposal = self.proposals[proposal_id]
        
        # Check if voting is active
        if proposal.status != ProposalStatus.ACTIVE:
            self.logger.error(f"Voting is not active for proposal {proposal_id}")
            return False
        
        # Check if voter is eligible
        if voter_id not in proposal.eligible_voters:
            self.logger.error(f"Agent {voter_id} is not eligible to vote on proposal {proposal_id}")
            return False
        
        # Check if voting deadline has passed
        if proposal.voting_deadline and datetime.now() > proposal.voting_deadline:
            self.logger.error(f"Voting deadline has passed for proposal {proposal_id}")
            return False
        
        # Get voter weight
        weight = self.agent_weights.get(voter_id, 1.0)
        
        # Create vote
        vote = Vote(
            voter_id=voter_id,
            vote_type=vote_type,
            weight=weight,
            reasoning=reasoning,
            metadata=metadata or {}
        )
        
        # Store vote (overwrites previous vote from same voter)
        proposal.votes[voter_id] = vote
        
        # Check if proposal should be decided
        await self._check_proposal_decision(proposal_id)
        
        # Emit event
        await self._emit_event("vote_cast", {
            "proposal_id": proposal_id,
            "voter_id": voter_id,
            "vote": vote
        })
        
        self.logger.info(f"Vote cast by {voter_id} on proposal {proposal_id}: {vote_type.value}")
        return True
    
    async def get_proposal(self, proposal_id: str) -> Optional[Proposal]:
        """Get a proposal by ID."""
        return self.proposals.get(proposal_id)
    
    async def get_proposal_results(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        """Get voting results for a proposal."""
        if proposal_id not in self.proposals:
            return None
        
        proposal = self.proposals[proposal_id]
        
        # Calculate vote counts
        vote_counts = {vote_type: 0 for vote_type in VoteType}
        weighted_counts = {vote_type: 0.0 for vote_type in VoteType}
        
        for vote in proposal.votes.values():
            vote_counts[vote.vote_type] += 1
            weighted_counts[vote.vote_type] += vote.weight
        
        # Calculate participation
        total_eligible = len(proposal.eligible_voters)
        total_votes = len(proposal.votes)
        participation_rate = total_votes / total_eligible if total_eligible > 0 else 0
        
        # Determine if quorum is met
        quorum_met = not self.require_quorum or participation_rate >= self.quorum_threshold
        
        # Determine result based on voting method
        result = self._calculate_voting_result(proposal, vote_counts, weighted_counts)
        
        return {
            "proposal_id": proposal_id,
            "status": proposal.status.value,
            "vote_counts": {vt.value: count for vt, count in vote_counts.items()},
            "weighted_counts": {vt.value: count for vt, count in weighted_counts.items()},
            "total_eligible": total_eligible,
            "total_votes": total_votes,
            "participation_rate": participation_rate,
            "quorum_met": quorum_met,
            "result": result,
            "threshold": proposal.threshold,
            "voting_method": proposal.voting_method.value
        }
    
    async def cancel_proposal(self, proposal_id: str) -> bool:
        """Cancel a proposal."""
        if proposal_id not in self.proposals:
            return False
        
        proposal = self.proposals[proposal_id]
        
        if proposal.status not in [ProposalStatus.DRAFT, ProposalStatus.ACTIVE]:
            return False
        
        proposal.status = ProposalStatus.CANCELLED
        
        # Emit event
        await self._emit_event("proposal_cancelled", {
            "proposal_id": proposal_id,
            "proposal": proposal
        })
        
        self.logger.info(f"Cancelled proposal {proposal_id}")
        return True
    
    async def list_proposals(
        self,
        status: Optional[ProposalStatus] = None,
        proposer_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List proposals with optional filtering."""
        
        proposals = []
        
        for proposal in self.proposals.values():
            # Apply filters
            if status and proposal.status != status:
                continue
            
            if proposer_id and proposal.proposer_id != proposer_id:
                continue
            
            proposals.append({
                "proposal_id": proposal.proposal_id,
                "title": proposal.title,
                "description": proposal.description,
                "proposer_id": proposal.proposer_id,
                "status": proposal.status.value,
                "voting_method": proposal.voting_method.value,
                "created_at": proposal.created_at.isoformat(),
                "voting_deadline": proposal.voting_deadline.isoformat() if proposal.voting_deadline else None,
                "vote_count": len(proposal.votes),
                "eligible_voters": len(proposal.eligible_voters)
            })
        
        return sorted(proposals, key=lambda p: p["created_at"], reverse=True)
    
    def _get_default_threshold(self, voting_method: VotingMethod) -> float:
        """Get default threshold for a voting method."""
        thresholds = {
            VotingMethod.SIMPLE_MAJORITY: 0.5,
            VotingMethod.ABSOLUTE_MAJORITY: 0.5,
            VotingMethod.SUPERMAJORITY: 0.67,
            VotingMethod.UNANIMOUS: 1.0,
            VotingMethod.WEIGHTED: 0.5,
            VotingMethod.RANKED_CHOICE: 0.5
        }
        
        return thresholds.get(voting_method, 0.5)
    
    def _calculate_voting_result(
        self,
        proposal: Proposal,
        vote_counts: Dict[VoteType, int],
        weighted_counts: Dict[VoteType, float]
    ) -> Dict[str, Any]:
        """Calculate voting result based on method."""
        
        method = proposal.voting_method
        threshold = proposal.threshold
        
        if method == VotingMethod.SIMPLE_MAJORITY:
            # Simple majority of votes cast
            total_votes = sum(vote_counts.values())
            yes_votes = vote_counts[VoteType.YES]
            
            if total_votes == 0:
                return {"passed": False, "reason": "No votes cast"}
            
            yes_percentage = yes_votes / total_votes
            passed = yes_percentage > threshold
            
            return {
                "passed": passed,
                "yes_percentage": yes_percentage,
                "required_percentage": threshold,
                "reason": f"{'Passed' if passed else 'Failed'} simple majority"
            }
        
        elif method == VotingMethod.ABSOLUTE_MAJORITY:
            # Majority of all eligible voters
            total_eligible = len(proposal.eligible_voters)
            yes_votes = vote_counts[VoteType.YES]
            
            if total_eligible == 0:
                return {"passed": False, "reason": "No eligible voters"}
            
            yes_percentage = yes_votes / total_eligible
            passed = yes_percentage > threshold
            
            return {
                "passed": passed,
                "yes_percentage": yes_percentage,
                "required_percentage": threshold,
                "reason": f"{'Passed' if passed else 'Failed'} absolute majority"
            }
        
        elif method == VotingMethod.SUPERMAJORITY:
            # Supermajority (typically 2/3)
            total_votes = sum(vote_counts.values())
            yes_votes = vote_counts[VoteType.YES]
            
            if total_votes == 0:
                return {"passed": False, "reason": "No votes cast"}
            
            yes_percentage = yes_votes / total_votes
            passed = yes_percentage >= threshold
            
            return {
                "passed": passed,
                "yes_percentage": yes_percentage,
                "required_percentage": threshold,
                "reason": f"{'Passed' if passed else 'Failed'} supermajority"
            }
        
        elif method == VotingMethod.UNANIMOUS:
            # All votes must be yes
            total_votes = sum(vote_counts.values())
            yes_votes = vote_counts[VoteType.YES]
            
            if total_votes == 0:
                return {"passed": False, "reason": "No votes cast"}
            
            passed = yes_votes == total_votes
            
            return {
                "passed": passed,
                "yes_votes": yes_votes,
                "total_votes": total_votes,
                "reason": f"{'Passed' if passed else 'Failed'} unanimous vote"
            }
        
        elif method == VotingMethod.WEIGHTED:
            # Weighted voting
            total_weight = sum(weighted_counts.values())
            yes_weight = weighted_counts[VoteType.YES]
            
            if total_weight == 0:
                return {"passed": False, "reason": "No weighted votes cast"}
            
            yes_percentage = yes_weight / total_weight
            passed = yes_percentage > threshold
            
            return {
                "passed": passed,
                "yes_percentage": yes_percentage,
                "required_percentage": threshold,
                "yes_weight": yes_weight,
                "total_weight": total_weight,
                "reason": f"{'Passed' if passed else 'Failed'} weighted vote"
            }
        
        else:
            return {"passed": False, "reason": f"Unsupported voting method: {method}"}
    
    async def _check_proposal_decision(self, proposal_id: str) -> None:
        """Check if a proposal should be decided."""
        proposal = self.proposals[proposal_id]
        
        if proposal.status != ProposalStatus.ACTIVE:
            return
        
        # Check if all eligible voters have voted
        all_voted = len(proposal.votes) == len(proposal.eligible_voters)
        
        # Check if deadline has passed
        deadline_passed = (
            proposal.voting_deadline and 
            datetime.now() > proposal.voting_deadline
        )
        
        # Check if early decision is possible (e.g., unanimous vote)
        early_decision = self._can_decide_early(proposal)
        
        if all_voted or deadline_passed or early_decision:
            await self._finalize_proposal(proposal_id)
    
    def _can_decide_early(self, proposal: Proposal) -> bool:
        """Check if proposal can be decided early."""
        if proposal.voting_method == VotingMethod.UNANIMOUS:
            # If any vote is not YES, it cannot pass
            for vote in proposal.votes.values():
                if vote.vote_type != VoteType.YES:
                    return True
        
        # Add other early decision logic here
        return False
    
    async def _finalize_proposal(self, proposal_id: str) -> None:
        """Finalize a proposal and determine the result."""
        proposal = self.proposals[proposal_id]
        
        # Get voting results
        results = await self.get_proposal_results(proposal_id)
        
        if not results:
            return
        
        # Check quorum
        if not results["quorum_met"]:
            proposal.status = ProposalStatus.REJECTED
            results["reason"] = "Quorum not met"
        else:
            # Set status based on result
            proposal.status = ProposalStatus.PASSED if results["result"]["passed"] else ProposalStatus.REJECTED
        
        # Add to history
        self.voting_history.append({
            "proposal_id": proposal_id,
            "proposal": proposal,
            "results": results,
            "finalized_at": datetime.now().isoformat()
        })
        
        # Execute callback if proposal passed
        if proposal.status == ProposalStatus.PASSED and proposal.execution_callback:
            if self.auto_execute:
                try:
                    await proposal.execution_callback(proposal, results)
                    self.logger.info(f"Executed callback for passed proposal {proposal_id}")
                except Exception as e:
                    self.logger.error(f"Error executing callback for proposal {proposal_id}: {e}")
        
        # Emit event
        await self._emit_event("proposal_finalized", {
            "proposal_id": proposal_id,
            "proposal": proposal,
            "results": results
        })
        
        self.logger.info(f"Finalized proposal {proposal_id}: {proposal.status.value}")
    
    async def _monitor_proposals(self) -> None:
        """Background task to monitor proposal deadlines."""
        while True:
            try:
                current_time = datetime.now()
                
                for proposal_id, proposal in list(self.proposals.items()):
                    if (proposal.status == ProposalStatus.ACTIVE and 
                        proposal.voting_deadline and 
                        current_time > proposal.voting_deadline):
                        
                        await self._finalize_proposal(proposal_id)
                
                await asyncio.sleep(10)  # Check every 10 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in proposal monitoring: {e}")
    
    async def _emit_event(self, event_type: str, event_data: Dict[str, Any]) -> None:
        """Emit an event to registered handlers."""
        if event_type in self.event_handlers:
            for handler in self.event_handlers[event_type]:
                try:
                    await handler(event_data)
                except Exception as e:
                    self.logger.error(f"Error in event handler for {event_type}: {e}")
    
    def get_voting_stats(self) -> Dict[str, Any]:
        """Get voting statistics."""
        total_proposals = len(self.proposals)
        active_proposals = sum(1 for p in self.proposals.values() if p.status == ProposalStatus.ACTIVE)
        passed_proposals = sum(1 for p in self.proposals.values() if p.status == ProposalStatus.PASSED)
        rejected_proposals = sum(1 for p in self.proposals.values() if p.status == ProposalStatus.REJECTED)
        
        return {
            "total_proposals": total_proposals,
            "active_proposals": active_proposals,
            "passed_proposals": passed_proposals,
            "rejected_proposals": rejected_proposals,
            "pass_rate": passed_proposals / max(total_proposals, 1),
            "voting_history_size": len(self.voting_history),
            "registered_voters": len(self.agent_weights)
        }