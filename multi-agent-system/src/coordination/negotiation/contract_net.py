"""
Contract Net Protocol (CNP)
Implementation of the Contract Net Protocol for task allocation and negotiation.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Callable
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class TaskStatus(Enum):
    """Status of a task in the contract net."""
    ANNOUNCED = "announced"
    BIDDING = "bidding"
    AWARDED = "awarded"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BidStatus(Enum):
    """Status of a bid."""
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


@dataclass
class TaskAnnouncement:
    """Represents a task announcement in the contract net."""
    task_id: str
    title: str
    description: str
    requirements: Dict[str, Any]
    constraints: Dict[str, Any]
    deadline: datetime
    bidding_deadline: datetime
    manager_id: str
    max_contractors: int = 1
    evaluation_criteria: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class Bid:
    """Represents a bid for a task."""
    bid_id: str
    task_id: str
    contractor_id: str
    proposal: Dict[str, Any]
    cost: float
    estimated_duration: int  # in seconds
    quality_score: float = 1.0
    confidence: float = 1.0
    status: BidStatus = BidStatus.SUBMITTED
    submitted_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Contract:
    """Represents an awarded contract."""
    contract_id: str
    task_id: str
    manager_id: str
    contractor_id: str
    terms: Dict[str, Any]
    start_time: datetime
    deadline: datetime
    payment: float
    penalties: Dict[str, Any] = field(default_factory=dict)
    status: str = "active"
    created_at: datetime = field(default_factory=datetime.now)


class ContractNetProtocol:
    """
    Implementation of the Contract Net Protocol for multi-agent task allocation.
    Supports task announcement, bidding, contract award, and execution monitoring.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"contract_net.{agent_id}")
        
        # Protocol state
        self.announced_tasks: Dict[str, TaskAnnouncement] = {}
        self.received_tasks: Dict[str, TaskAnnouncement] = {}
        self.submitted_bids: Dict[str, Bid] = {}
        self.received_bids: Dict[str, List[Bid]] = {}
        self.active_contracts: Dict[str, Contract] = {}
        self.completed_contracts: List[Contract] = []
        
        # Configuration
        self.default_bidding_duration = self.config.get("default_bidding_duration", 300)  # 5 minutes
        self.auto_bid = self.config.get("auto_bid", False)
        self.max_concurrent_contracts = self.config.get("max_concurrent_contracts", 5)
        
        # Callbacks
        self.task_announcement_callback: Optional[Callable] = None
        self.bid_evaluation_callback: Optional[Callable] = None
        self.contract_execution_callback: Optional[Callable] = None
        self.message_sender: Optional[Callable] = None
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        # Statistics
        self.stats = {
            "tasks_announced": 0,
            "tasks_received": 0,
            "bids_submitted": 0,
            "bids_received": 0,
            "contracts_awarded": 0,
            "contracts_completed": 0,
            "contracts_failed": 0,
            "average_bid_response_time": 0.0,
            "success_rate": 0.0
        }
        
        self.logger.info(f"Contract Net Protocol initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the contract net protocol."""
        # Start background monitoring tasks
        self.background_tasks.add(asyncio.create_task(self._monitor_deadlines()))
        self.background_tasks.add(asyncio.create_task(self._monitor_contracts()))
        
        self.logger.info("Contract Net Protocol initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the contract net protocol."""
        # Cancel background tasks
        for task in self.background_tasks:
            task.cancel()
        
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info("Contract Net Protocol shutdown")
    
    def set_message_sender(self, callback: Callable) -> None:
        """Set the callback for sending messages."""
        self.message_sender = callback
    
    def set_task_announcement_callback(self, callback: Callable) -> None:
        """Set callback for handling task announcements."""
        self.task_announcement_callback = callback
    
    def set_bid_evaluation_callback(self, callback: Callable) -> None:
        """Set callback for evaluating bids."""
        self.bid_evaluation_callback = callback
    
    def set_contract_execution_callback(self, callback: Callable) -> None:
        """Set callback for executing contracts."""
        self.contract_execution_callback = callback
    
    async def announce_task(
        self,
        title: str,
        description: str,
        requirements: Dict[str, Any],
        constraints: Optional[Dict[str, Any]] = None,
        deadline: Optional[datetime] = None,
        bidding_duration: Optional[int] = None,
        max_contractors: int = 1,
        evaluation_criteria: Optional[List[str]] = None,
        target_agents: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Announce a task for bidding."""
        
        task_id = str(uuid.uuid4())
        
        # Set defaults
        if deadline is None:
            deadline = datetime.now() + timedelta(hours=24)
        
        bidding_duration = bidding_duration or self.default_bidding_duration
        bidding_deadline = datetime.now() + timedelta(seconds=bidding_duration)
        
        # Create task announcement
        announcement = TaskAnnouncement(
            task_id=task_id,
            title=title,
            description=description,
            requirements=requirements,
            constraints=constraints or {},
            deadline=deadline,
            bidding_deadline=bidding_deadline,
            manager_id=self.agent_id,
            max_contractors=max_contractors,
            evaluation_criteria=evaluation_criteria or ["cost", "quality", "time"],
            metadata=metadata or {}
        )
        
        self.announced_tasks[task_id] = announcement
        self.received_bids[task_id] = []
        
        # Send announcement to target agents or broadcast
        if self.message_sender:
            if target_agents:
                for agent_id in target_agents:
                    await self.message_sender(agent_id, "task_announcement", announcement)
            else:
                await self.message_sender("*", "task_announcement", announcement)
        
        self.stats["tasks_announced"] += 1
        self.logger.info(f"Announced task {task_id}: {title}")
        
        return task_id
    
    async def handle_task_announcement(self, announcement: TaskAnnouncement) -> None:
        """Handle received task announcement."""
        task_id = announcement.task_id
        
        # Store received task
        self.received_tasks[task_id] = announcement
        self.stats["tasks_received"] += 1
        
        self.logger.info(f"Received task announcement {task_id}: {announcement.title}")
        
        # Check if we should auto-bid
        if self.auto_bid and self.task_announcement_callback:
            try:
                should_bid = await self.task_announcement_callback(announcement)
                if should_bid:
                    # Generate automatic bid
                    bid_data = await self._generate_automatic_bid(announcement)
                    if bid_data:
                        await self.submit_bid(
                            task_id=task_id,
                            proposal=bid_data["proposal"],
                            cost=bid_data["cost"],
                            estimated_duration=bid_data["duration"],
                            quality_score=bid_data.get("quality", 1.0),
                            confidence=bid_data.get("confidence", 1.0)
                        )
            except Exception as e:
                self.logger.error(f"Error in auto-bidding for task {task_id}: {e}")
    
    async def submit_bid(
        self,
        task_id: str,
        proposal: Dict[str, Any],
        cost: float,
        estimated_duration: int,
        quality_score: float = 1.0,
        confidence: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """Submit a bid for a task."""
        
        # Check if task exists and bidding is still open
        if task_id not in self.received_tasks:
            self.logger.error(f"Task {task_id} not found")
            return None
        
        announcement = self.received_tasks[task_id]
        
        if datetime.now() > announcement.bidding_deadline:
            self.logger.error(f"Bidding deadline passed for task {task_id}")
            return None
        
        # Check if we already have too many active contracts
        if len(self.active_contracts) >= self.max_concurrent_contracts:
            self.logger.warning(f"Maximum concurrent contracts reached, skipping bid for task {task_id}")
            return None
        
        bid_id = str(uuid.uuid4())
        
        # Create bid
        bid = Bid(
            bid_id=bid_id,
            task_id=task_id,
            contractor_id=self.agent_id,
            proposal=proposal,
            cost=cost,
            estimated_duration=estimated_duration,
            quality_score=quality_score,
            confidence=confidence,
            metadata=metadata or {}
        )
        
        self.submitted_bids[bid_id] = bid
        
        # Send bid to task manager
        if self.message_sender:
            await self.message_sender(announcement.manager_id, "bid_submission", bid)
        
        self.stats["bids_submitted"] += 1
        self.logger.info(f"Submitted bid {bid_id} for task {task_id}")
        
        return bid_id
    
    async def handle_bid_submission(self, bid: Bid) -> None:
        """Handle received bid submission."""
        task_id = bid.task_id
        
        # Check if task exists and bidding is still open
        if task_id not in self.announced_tasks:
            self.logger.error(f"Received bid for unknown task {task_id}")
            return
        
        announcement = self.announced_tasks[task_id]
        
        if datetime.now() > announcement.bidding_deadline:
            self.logger.warning(f"Received late bid for task {task_id}")
            # Reject late bid
            await self._reject_bid(bid, "Late submission")
            return
        
        # Store bid
        if task_id not in self.received_bids:
            self.received_bids[task_id] = []
        
        self.received_bids[task_id].append(bid)
        self.stats["bids_received"] += 1
        
        self.logger.info(f"Received bid {bid.bid_id} for task {task_id} from {bid.contractor_id}")
    
    async def evaluate_bids(self, task_id: str) -> Optional[List[str]]:
        """Evaluate bids for a task and select winners."""
        
        if task_id not in self.announced_tasks:
            self.logger.error(f"Task {task_id} not found")
            return None
        
        announcement = self.announced_tasks[task_id]
        bids = self.received_bids.get(task_id, [])
        
        if not bids:
            self.logger.warning(f"No bids received for task {task_id}")
            return []
        
        # Use custom evaluation callback if available
        if self.bid_evaluation_callback:
            try:
                selected_bids = await self.bid_evaluation_callback(announcement, bids)
                if selected_bids:
                    return await self._award_contracts(task_id, selected_bids)
            except Exception as e:
                self.logger.error(f"Error in bid evaluation callback: {e}")
        
        # Default evaluation based on criteria
        selected_bids = await self._default_bid_evaluation(announcement, bids)
        
        return await self._award_contracts(task_id, selected_bids)
    
    async def _default_bid_evaluation(
        self,
        announcement: TaskAnnouncement,
        bids: List[Bid]
    ) -> List[Bid]:
        """Default bid evaluation algorithm."""
        
        criteria = announcement.evaluation_criteria
        max_contractors = announcement.max_contractors
        
        # Score each bid
        scored_bids = []
        
        for bid in bids:
            score = 0.0
            
            # Cost criterion (lower is better)
            if "cost" in criteria:
                min_cost = min(b.cost for b in bids)
                max_cost = max(b.cost for b in bids)
                if max_cost > min_cost:
                    cost_score = 1.0 - (bid.cost - min_cost) / (max_cost - min_cost)
                else:
                    cost_score = 1.0
                score += cost_score * 0.4  # 40% weight
            
            # Quality criterion (higher is better)
            if "quality" in criteria:
                score += bid.quality_score * 0.3  # 30% weight
            
            # Time criterion (shorter duration is better)
            if "time" in criteria:
                min_duration = min(b.estimated_duration for b in bids)
                max_duration = max(b.estimated_duration for b in bids)
                if max_duration > min_duration:
                    time_score = 1.0 - (bid.estimated_duration - min_duration) / (max_duration - min_duration)
                else:
                    time_score = 1.0
                score += time_score * 0.2  # 20% weight
            
            # Confidence criterion
            if "confidence" in criteria:
                score += bid.confidence * 0.1  # 10% weight
            
            scored_bids.append((bid, score))
        
        # Sort by score (descending) and select top bids
        scored_bids.sort(key=lambda x: x[1], reverse=True)
        selected_bids = [bid for bid, score in scored_bids[:max_contractors]]
        
        return selected_bids
    
    async def _award_contracts(self, task_id: str, selected_bids: List[Bid]) -> List[str]:
        """Award contracts to selected bidders."""
        
        announcement = self.announced_tasks[task_id]
        contract_ids = []
        
        for bid in selected_bids:
            contract_id = str(uuid.uuid4())
            
            # Create contract
            contract = Contract(
                contract_id=contract_id,
                task_id=task_id,
                manager_id=self.agent_id,
                contractor_id=bid.contractor_id,
                terms=bid.proposal,
                start_time=datetime.now(),
                deadline=announcement.deadline,
                payment=bid.cost
            )
            
            self.active_contracts[contract_id] = contract
            
            # Update bid status
            bid.status = BidStatus.ACCEPTED
            
            # Send contract award
            if self.message_sender:
                await self.message_sender(bid.contractor_id, "contract_award", contract)
            
            contract_ids.append(contract_id)
            self.stats["contracts_awarded"] += 1
            
            self.logger.info(f"Awarded contract {contract_id} to {bid.contractor_id} for task {task_id}")
        
        # Reject other bids
        all_bids = self.received_bids.get(task_id, [])
        for bid in all_bids:
            if bid not in selected_bids:
                await self._reject_bid(bid, "Not selected")
        
        return contract_ids
    
    async def handle_contract_award(self, contract: Contract) -> None:
        """Handle contract award notification."""
        
        self.active_contracts[contract.contract_id] = contract
        
        self.logger.info(f"Received contract award {contract.contract_id} for task {contract.task_id}")
        
        # Start contract execution
        if self.contract_execution_callback:
            try:
                asyncio.create_task(self._execute_contract(contract))
            except Exception as e:
                self.logger.error(f"Error starting contract execution: {e}")
                await self._report_contract_failure(contract, str(e))
    
    async def _execute_contract(self, contract: Contract) -> None:
        """Execute a contract."""
        try:
            if self.contract_execution_callback:
                result = await self.contract_execution_callback(contract)
                
                # Report completion
                await self._report_contract_completion(contract, result)
            else:
                self.logger.warning(f"No execution callback for contract {contract.contract_id}")
                
        except Exception as e:
            self.logger.error(f"Contract execution failed for {contract.contract_id}: {e}")
            await self._report_contract_failure(contract, str(e))
    
    async def _report_contract_completion(self, contract: Contract, result: Any) -> None:
        """Report contract completion to manager."""
        
        contract.status = "completed"
        
        # Move to completed contracts
        if contract.contract_id in self.active_contracts:
            del self.active_contracts[contract.contract_id]
        
        self.completed_contracts.append(contract)
        self.stats["contracts_completed"] += 1
        
        # Send completion report
        if self.message_sender:
            await self.message_sender(contract.manager_id, "contract_completion", {
                "contract_id": contract.contract_id,
                "result": result,
                "completed_at": datetime.now().isoformat()
            })
        
        self.logger.info(f"Completed contract {contract.contract_id}")
    
    async def _report_contract_failure(self, contract: Contract, error: str) -> None:
        """Report contract failure to manager."""
        
        contract.status = "failed"
        
        # Move to completed contracts
        if contract.contract_id in self.active_contracts:
            del self.active_contracts[contract.contract_id]
        
        self.completed_contracts.append(contract)
        self.stats["contracts_failed"] += 1
        
        # Send failure report
        if self.message_sender:
            await self.message_sender(contract.manager_id, "contract_failure", {
                "contract_id": contract.contract_id,
                "error": error,
                "failed_at": datetime.now().isoformat()
            })
        
        self.logger.error(f"Contract {contract.contract_id} failed: {error}")
    
    async def _reject_bid(self, bid: Bid, reason: str) -> None:
        """Reject a bid."""
        
        bid.status = BidStatus.REJECTED
        
        # Send rejection notification
        if self.message_sender:
            await self.message_sender(bid.contractor_id, "bid_rejection", {
                "bid_id": bid.bid_id,
                "task_id": bid.task_id,
                "reason": reason,
                "rejected_at": datetime.now().isoformat()
            })
        
        self.logger.debug(f"Rejected bid {bid.bid_id}: {reason}")
    
    async def _generate_automatic_bid(self, announcement: TaskAnnouncement) -> Optional[Dict[str, Any]]:
        """Generate an automatic bid for a task."""
        # This is a placeholder implementation
        # In practice, this would analyze the task requirements and generate appropriate bid parameters
        
        return {
            "proposal": {"approach": "automated", "resources": "standard"},
            "cost": 100.0,
            "duration": 3600,  # 1 hour
            "quality": 0.8,
            "confidence": 0.7
        }
    
    async def _monitor_deadlines(self) -> None:
        """Monitor bidding and task deadlines."""
        while True:
            try:
                current_time = datetime.now()
                
                # Check bidding deadlines
                for task_id, announcement in list(self.announced_tasks.items()):
                    if (current_time > announcement.bidding_deadline and 
                        task_id in self.received_bids):
                        
                        # Evaluate bids if not already done
                        if not any(bid.status == BidStatus.ACCEPTED for bid in self.received_bids[task_id]):
                            await self.evaluate_bids(task_id)
                
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in deadline monitoring: {e}")
    
    async def _monitor_contracts(self) -> None:
        """Monitor active contracts for deadline violations."""
        while True:
            try:
                current_time = datetime.now()
                
                for contract_id, contract in list(self.active_contracts.items()):
                    if current_time > contract.deadline:
                        self.logger.warning(f"Contract {contract_id} exceeded deadline")
                        
                        # Handle deadline violation
                        await self._handle_contract_deadline_violation(contract)
                
                await asyncio.sleep(60)  # Check every minute
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in contract monitoring: {e}")
    
    async def _handle_contract_deadline_violation(self, contract: Contract) -> None:
        """Handle contract deadline violation."""
        # Apply penalties if specified
        if contract.penalties:
            penalty_amount = contract.penalties.get("late_penalty", 0)
            if penalty_amount > 0:
                contract.payment = max(0, contract.payment - penalty_amount)
                self.logger.info(f"Applied late penalty of {penalty_amount} to contract {contract.contract_id}")
        
        # Notify manager
        if self.message_sender:
            await self.message_sender(contract.manager_id, "contract_deadline_violation", {
                "contract_id": contract.contract_id,
                "deadline": contract.deadline.isoformat(),
                "violation_time": datetime.now().isoformat()
            })
    
    def get_protocol_stats(self) -> Dict[str, Any]:
        """Get contract net protocol statistics."""
        total_contracts = len(self.completed_contracts) + len(self.active_contracts)
        
        if total_contracts > 0:
            success_rate = self.stats["contracts_completed"] / total_contracts
        else:
            success_rate = 0.0
        
        return {
            **self.stats,
            "active_contracts": len(self.active_contracts),
            "completed_contracts": len(self.completed_contracts),
            "success_rate": success_rate,
            "announced_tasks": len(self.announced_tasks),
            "received_tasks": len(self.received_tasks)
        }
    
    def get_active_contracts(self) -> List[Dict[str, Any]]:
        """Get list of active contracts."""
        return [
            {
                "contract_id": contract.contract_id,
                "task_id": contract.task_id,
                "contractor_id": contract.contractor_id,
                "deadline": contract.deadline.isoformat(),
                "payment": contract.payment,
                "status": contract.status
            }
            for contract in self.active_contracts.values()
        ]