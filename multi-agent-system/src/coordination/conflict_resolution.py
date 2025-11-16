"""
Conflict Resolution
Implementation of conflict resolution mechanisms for multi-agent systems.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Callable, Tuple
from enum import Enum
from dataclasses import dataclass, field

from ..utils.logger import get_logger


class ConflictType(Enum):
    """Types of conflicts."""
    RESOURCE = "resource"
    GOAL = "goal"
    BELIEF = "belief"
    PRIORITY = "priority"
    COORDINATION = "coordination"
    COMMUNICATION = "communication"


class ConflictSeverity(Enum):
    """Severity levels of conflicts."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ResolutionStrategy(Enum):
    """Conflict resolution strategies."""
    NEGOTIATION = "negotiation"
    ARBITRATION = "arbitration"
    MEDIATION = "mediation"
    VOTING = "voting"
    PRIORITY_BASED = "priority_based"
    COMPROMISE = "compromise"
    AVOIDANCE = "avoidance"


class ConflictStatus(Enum):
    """Status of conflict resolution."""
    DETECTED = "detected"
    ANALYZING = "analyzing"
    RESOLVING = "resolving"
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    UNRESOLVED = "unresolved"


@dataclass
class ConflictParty:
    """Represents a party involved in a conflict."""
    agent_id: str
    position: Dict[str, Any]
    priority: float = 1.0
    flexibility: float = 0.5  # 0 = rigid, 1 = very flexible
    interests: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Conflict:
    """Represents a conflict between agents."""
    conflict_id: str
    conflict_type: ConflictType
    severity: ConflictSeverity
    description: str
    parties: List[ConflictParty]
    resources_involved: List[str] = field(default_factory=list)
    status: ConflictStatus = ConflictStatus.DETECTED
    detected_at: datetime = field(default_factory=datetime.now)
    resolution_deadline: Optional[datetime] = None
    resolution_strategy: Optional[ResolutionStrategy] = None
    resolution_result: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConflictResolver:
    """
    Comprehensive conflict resolution system for multi-agent environments.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"conflict_resolver.{agent_id}")
        
        # Conflict state
        self.active_conflicts: Dict[str, Conflict] = {}
        self.resolved_conflicts: List[Conflict] = []
        self.conflict_history: List[Dict[str, Any]] = []
        
        # Configuration
        self.default_resolution_timeout = self.config.get("resolution_timeout", 3600)
        self.escalation_threshold = self.config.get("escalation_threshold", 2)
        self.auto_resolve = self.config.get("auto_resolve", True)
        
        # Resolution strategies priority
        self.strategy_preferences = self.config.get("strategy_preferences", [
            ResolutionStrategy.NEGOTIATION,
            ResolutionStrategy.COMPROMISE,
            ResolutionStrategy.MEDIATION,
            ResolutionStrategy.ARBITRATION,
            ResolutionStrategy.VOTING
        ])
        
        # Callbacks
        self.conflict_detection_callback: Optional[Callable] = None
        self.resolution_callback: Optional[Callable] = None
        self.escalation_callback: Optional[Callable] = None
        self.message_sender: Optional[Callable] = None
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        # Statistics
        self.stats = {
            "conflicts_detected": 0,
            "conflicts_resolved": 0,
            "conflicts_escalated": 0,
            "average_resolution_time": 0.0,
            "resolution_success_rate": 0.0,
            "strategy_usage": {strategy.value: 0 for strategy in ResolutionStrategy}
        }
        
        self.logger.info(f"Conflict Resolver initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the conflict resolver."""
        # Start background monitoring
        self.background_tasks.add(asyncio.create_task(self._monitor_conflicts()))
        
        self.logger.info("Conflict Resolver initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the conflict resolver."""
        for task in self.background_tasks:
            task.cancel()
        
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info("Conflict Resolver shutdown")
    
    def set_message_sender(self, callback: Callable) -> None:
        """Set message sender callback."""
        self.message_sender = callback
    
    def set_conflict_detection_callback(self, callback: Callable) -> None:
        """Set conflict detection callback."""
        self.conflict_detection_callback = callback
    
    def set_resolution_callback(self, callback: Callable) -> None:
        """Set resolution callback."""
        self.resolution_callback = callback
    
    def set_escalation_callback(self, callback: Callable) -> None:
        """Set escalation callback."""
        self.escalation_callback = callback    

    async def detect_conflict(
        self,
        conflict_type: ConflictType,
        parties: List[ConflictParty],
        description: str,
        severity: ConflictSeverity = ConflictSeverity.MEDIUM,
        resources_involved: Optional[List[str]] = None,
        resolution_deadline: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Detect and register a new conflict."""
        
        conflict_id = str(uuid.uuid4())
        
        if resolution_deadline is None:
            resolution_deadline = datetime.now() + timedelta(seconds=self.default_resolution_timeout)
        
        conflict = Conflict(
            conflict_id=conflict_id,
            conflict_type=conflict_type,
            severity=severity,
            description=description,
            parties=parties,
            resources_involved=resources_involved or [],
            resolution_deadline=resolution_deadline,
            metadata=metadata or {}
        )
        
        self.active_conflicts[conflict_id] = conflict
        self.stats["conflicts_detected"] += 1
        
        self.logger.info(f"Detected conflict {conflict_id}: {description}")
        
        # Start resolution process if auto-resolve is enabled
        if self.auto_resolve:
            asyncio.create_task(self._resolve_conflict(conflict_id))
        
        # Notify callback
        if self.conflict_detection_callback:
            try:
                await self.conflict_detection_callback(conflict)
            except Exception as e:
                self.logger.error(f"Error in conflict detection callback: {e}")
        
        return conflict_id
    
    async def resolve_conflict(
        self,
        conflict_id: str,
        strategy: Optional[ResolutionStrategy] = None
    ) -> bool:
        """Manually trigger conflict resolution."""
        
        if conflict_id not in self.active_conflicts:
            self.logger.error(f"Conflict {conflict_id} not found")
            return False
        
        conflict = self.active_conflicts[conflict_id]
        
        if strategy:
            conflict.resolution_strategy = strategy
        
        return await self._resolve_conflict(conflict_id)
    
    async def _resolve_conflict(self, conflict_id: str) -> bool:
        """Internal conflict resolution process."""
        
        conflict = self.active_conflicts[conflict_id]
        conflict.status = ConflictStatus.ANALYZING
        
        try:
            # Select resolution strategy
            if not conflict.resolution_strategy:
                conflict.resolution_strategy = await self._select_resolution_strategy(conflict)
            
            self.logger.info(f"Resolving conflict {conflict_id} using {conflict.resolution_strategy.value}")
            
            conflict.status = ConflictStatus.RESOLVING
            
            # Apply resolution strategy
            resolution_result = await self._apply_resolution_strategy(conflict)
            
            if resolution_result and resolution_result.get("success", False):
                # Resolution successful
                conflict.status = ConflictStatus.RESOLVED
                conflict.resolution_result = resolution_result
                
                # Move to resolved conflicts
                self.resolved_conflicts.append(conflict)
                del self.active_conflicts[conflict_id]
                
                # Update statistics
                self.stats["conflicts_resolved"] += 1
                self.stats["strategy_usage"][conflict.resolution_strategy.value] += 1
                
                # Calculate resolution time
                resolution_time = (datetime.now() - conflict.detected_at).total_seconds()
                self._update_average_resolution_time(resolution_time)
                
                # Notify parties
                await self._notify_resolution(conflict, resolution_result)
                
                # Execute resolution callback
                if self.resolution_callback:
                    try:
                        await self.resolution_callback(conflict, resolution_result)
                    except Exception as e:
                        self.logger.error(f"Error in resolution callback: {e}")
                
                self.logger.info(f"Successfully resolved conflict {conflict_id}")
                return True
            
            else:
                # Resolution failed - try escalation
                await self._escalate_conflict(conflict)
                return False
                
        except Exception as e:
            self.logger.error(f"Error resolving conflict {conflict_id}: {e}")
            conflict.status = ConflictStatus.UNRESOLVED
            return False
    
    async def _select_resolution_strategy(self, conflict: Conflict) -> ResolutionStrategy:
        """Select appropriate resolution strategy based on conflict characteristics."""
        
        # Consider conflict type
        if conflict.conflict_type == ConflictType.RESOURCE:
            # Resource conflicts often benefit from negotiation or arbitration
            return ResolutionStrategy.NEGOTIATION
        
        elif conflict.conflict_type == ConflictType.PRIORITY:
            # Priority conflicts can use voting or priority-based resolution
            return ResolutionStrategy.PRIORITY_BASED
        
        elif conflict.conflict_type == ConflictType.GOAL:
            # Goal conflicts may need compromise or mediation
            return ResolutionStrategy.COMPROMISE
        
        # Consider severity
        if conflict.severity == ConflictSeverity.CRITICAL:
            # Critical conflicts may need immediate arbitration
            return ResolutionStrategy.ARBITRATION
        
        # Consider number of parties
        if len(conflict.parties) > 2:
            # Multi-party conflicts may benefit from voting or mediation
            return ResolutionStrategy.VOTING
        
        # Default to first preference
        return self.strategy_preferences[0] if self.strategy_preferences else ResolutionStrategy.NEGOTIATION
    
    async def _apply_resolution_strategy(self, conflict: Conflict) -> Optional[Dict[str, Any]]:
        """Apply the selected resolution strategy."""
        
        strategy = conflict.resolution_strategy
        
        if strategy == ResolutionStrategy.NEGOTIATION:
            return await self._negotiate_resolution(conflict)
        
        elif strategy == ResolutionStrategy.ARBITRATION:
            return await self._arbitrate_resolution(conflict)
        
        elif strategy == ResolutionStrategy.MEDIATION:
            return await self._mediate_resolution(conflict)
        
        elif strategy == ResolutionStrategy.VOTING:
            return await self._vote_resolution(conflict)
        
        elif strategy == ResolutionStrategy.PRIORITY_BASED:
            return await self._priority_based_resolution(conflict)
        
        elif strategy == ResolutionStrategy.COMPROMISE:
            return await self._compromise_resolution(conflict)
        
        elif strategy == ResolutionStrategy.AVOIDANCE:
            return await self._avoidance_resolution(conflict)
        
        else:
            self.logger.error(f"Unknown resolution strategy: {strategy}")
            return None
    
    async def _negotiate_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through negotiation."""
        
        # Simple negotiation: find middle ground
        if len(conflict.parties) == 2:
            party1, party2 = conflict.parties
            
            # Calculate compromise based on flexibility
            total_flexibility = party1.flexibility + party2.flexibility
            
            if total_flexibility > 0:
                party1_weight = party1.flexibility / total_flexibility
                party2_weight = party2.flexibility / total_flexibility
                
                # Create compromise solution
                compromise = {
                    "type": "negotiated_compromise",
                    "party1_concession": party1_weight,
                    "party2_concession": party2_weight,
                    "resolution": "Negotiated settlement based on flexibility"
                }
                
                return {"success": True, "resolution": compromise}
        
        return {"success": False, "reason": "Negotiation failed"}
    
    async def _arbitrate_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through arbitration."""
        
        # Simple arbitration: highest priority wins
        if conflict.parties:
            winner = max(conflict.parties, key=lambda p: p.priority)
            
            resolution = {
                "type": "arbitration",
                "winner": winner.agent_id,
                "decision": f"Awarded to {winner.agent_id} based on priority"
            }
            
            return {"success": True, "resolution": resolution}
        
        return {"success": False, "reason": "No parties to arbitrate"}
    
    async def _mediate_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through mediation."""
        
        # Simple mediation: equal distribution
        if conflict.parties and conflict.resources_involved:
            resources_per_party = len(conflict.resources_involved) // len(conflict.parties)
            
            allocation = {}
            for i, party in enumerate(conflict.parties):
                start_idx = i * resources_per_party
                end_idx = start_idx + resources_per_party
                allocation[party.agent_id] = conflict.resources_involved[start_idx:end_idx]
            
            resolution = {
                "type": "mediation",
                "allocation": allocation,
                "decision": "Equal resource distribution"
            }
            
            return {"success": True, "resolution": resolution}
        
        return {"success": False, "reason": "Mediation not applicable"}
    
    async def _vote_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through voting."""
        
        # Simple voting: majority wins
        if len(conflict.parties) >= 3:
            # In a real implementation, this would involve actual voting
            # For now, we'll simulate based on priorities
            
            votes = {}
            for party in conflict.parties:
                # Higher priority agents get more "votes"
                vote_weight = int(party.priority * 10)
                votes[party.agent_id] = vote_weight
            
            winner = max(votes.items(), key=lambda x: x[1])
            
            resolution = {
                "type": "voting",
                "winner": winner[0],
                "votes": votes,
                "decision": f"Majority vote winner: {winner[0]}"
            }
            
            return {"success": True, "resolution": resolution}
        
        return {"success": False, "reason": "Insufficient parties for voting"}
    
    async def _priority_based_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict based on agent priorities."""
        
        if conflict.parties:
            # Sort by priority (highest first)
            sorted_parties = sorted(conflict.parties, key=lambda p: p.priority, reverse=True)
            
            resolution = {
                "type": "priority_based",
                "priority_order": [p.agent_id for p in sorted_parties],
                "winner": sorted_parties[0].agent_id,
                "decision": f"Resolved in favor of highest priority agent: {sorted_parties[0].agent_id}"
            }
            
            return {"success": True, "resolution": resolution}
        
        return {"success": False, "reason": "No parties to prioritize"}
    
    async def _compromise_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through compromise."""
        
        if conflict.parties:
            # Calculate weighted compromise based on priorities and flexibility
            total_weight = sum(p.priority * p.flexibility for p in conflict.parties)
            
            if total_weight > 0:
                allocations = {}
                for party in conflict.parties:
                    weight = (party.priority * party.flexibility) / total_weight
                    allocations[party.agent_id] = weight
                
                resolution = {
                    "type": "compromise",
                    "allocations": allocations,
                    "decision": "Weighted compromise based on priority and flexibility"
                }
                
                return {"success": True, "resolution": resolution}
        
        return {"success": False, "reason": "Compromise not possible"}
    
    async def _avoidance_resolution(self, conflict: Conflict) -> Dict[str, Any]:
        """Resolve conflict through avoidance."""
        
        # Avoidance: defer the conflict or separate the parties
        resolution = {
            "type": "avoidance",
            "action": "conflict_deferred",
            "decision": "Conflict resolution deferred to avoid escalation"
        }
        
        return {"success": True, "resolution": resolution}
    
    async def _escalate_conflict(self, conflict: Conflict) -> None:
        """Escalate unresolved conflict."""
        
        conflict.status = ConflictStatus.ESCALATED
        self.stats["conflicts_escalated"] += 1
        
        self.logger.warning(f"Escalating conflict {conflict.conflict_id}")
        
        # Try next resolution strategy
        current_strategy_idx = self.strategy_preferences.index(conflict.resolution_strategy)
        if current_strategy_idx < len(self.strategy_preferences) - 1:
            conflict.resolution_strategy = self.strategy_preferences[current_strategy_idx + 1]
            
            # Retry resolution with new strategy
            asyncio.create_task(self._resolve_conflict(conflict.conflict_id))
        
        else:
            # All strategies exhausted
            conflict.status = ConflictStatus.UNRESOLVED
            
            # Execute escalation callback
            if self.escalation_callback:
                try:
                    await self.escalation_callback(conflict)
                except Exception as e:
                    self.logger.error(f"Error in escalation callback: {e}")
    
    async def _notify_resolution(self, conflict: Conflict, resolution_result: Dict[str, Any]) -> None:
        """Notify parties about conflict resolution."""
        
        if not self.message_sender:
            return
        
        notification = {
            "conflict_id": conflict.conflict_id,
            "status": conflict.status.value,
            "resolution_strategy": conflict.resolution_strategy.value,
            "resolution_result": resolution_result,
            "resolved_at": datetime.now().isoformat()
        }
        
        for party in conflict.parties:
            await self.message_sender(party.agent_id, "conflict_resolution", notification)
    
    async def _monitor_conflicts(self) -> None:
        """Monitor active conflicts for timeouts and escalation."""
        
        while True:
            try:
                current_time = datetime.now()
                
                for conflict_id, conflict in list(self.active_conflicts.items()):
                    # Check for resolution deadline
                    if (conflict.resolution_deadline and 
                        current_time > conflict.resolution_deadline and
                        conflict.status not in [ConflictStatus.RESOLVED, ConflictStatus.ESCALATED]):
                        
                        self.logger.warning(f"Conflict {conflict_id} exceeded deadline")
                        await self._escalate_conflict(conflict)
                
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in conflict monitoring: {e}")
    
    def _update_average_resolution_time(self, resolution_time: float) -> None:
        """Update average resolution time statistics."""
        
        current_avg = self.stats["average_resolution_time"]
        resolved_count = self.stats["conflicts_resolved"]
        
        if resolved_count > 1:
            self.stats["average_resolution_time"] = (
                (current_avg * (resolved_count - 1) + resolution_time) / resolved_count
            )
        else:
            self.stats["average_resolution_time"] = resolution_time
    
    def get_conflict_status(self, conflict_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a specific conflict."""
        
        conflict = self.active_conflicts.get(conflict_id)
        if not conflict:
            # Check resolved conflicts
            for resolved_conflict in self.resolved_conflicts:
                if resolved_conflict.conflict_id == conflict_id:
                    conflict = resolved_conflict
                    break
        
        if not conflict:
            return None
        
        return {
            "conflict_id": conflict.conflict_id,
            "conflict_type": conflict.conflict_type.value,
            "severity": conflict.severity.value,
            "status": conflict.status.value,
            "parties": [p.agent_id for p in conflict.parties],
            "resolution_strategy": conflict.resolution_strategy.value if conflict.resolution_strategy else None,
            "detected_at": conflict.detected_at.isoformat(),
            "resolution_deadline": conflict.resolution_deadline.isoformat() if conflict.resolution_deadline else None,
            "resolution_result": conflict.resolution_result
        }
    
    def get_resolver_stats(self) -> Dict[str, Any]:
        """Get conflict resolver statistics."""
        
        total_conflicts = self.stats["conflicts_detected"]
        
        if total_conflicts > 0:
            success_rate = self.stats["conflicts_resolved"] / total_conflicts
        else:
            success_rate = 0.0
        
        return {
            **self.stats,
            "resolution_success_rate": success_rate,
            "active_conflicts": len(self.active_conflicts),
            "resolved_conflicts": len(self.resolved_conflicts)
        }
    
    def list_conflicts(
        self,
        status: Optional[ConflictStatus] = None,
        conflict_type: Optional[ConflictType] = None,
        severity: Optional[ConflictSeverity] = None
    ) -> List[Dict[str, Any]]:
        """List conflicts with optional filtering."""
        
        conflicts = []
        
        # Add active conflicts
        for conflict in self.active_conflicts.values():
            if status and conflict.status != status:
                continue
            if conflict_type and conflict.conflict_type != conflict_type:
                continue
            if severity and conflict.severity != severity:
                continue
            
            conflicts.append({
                "conflict_id": conflict.conflict_id,
                "conflict_type": conflict.conflict_type.value,
                "severity": conflict.severity.value,
                "status": conflict.status.value,
                "parties_count": len(conflict.parties),
                "detected_at": conflict.detected_at.isoformat()
            })
        
        # Add resolved conflicts
        for conflict in self.resolved_conflicts:
            if status and conflict.status != status:
                continue
            if conflict_type and conflict.conflict_type != conflict_type:
                continue
            if severity and conflict.severity != severity:
                continue
            
            conflicts.append({
                "conflict_id": conflict.conflict_id,
                "conflict_type": conflict.conflict_type.value,
                "severity": conflict.severity.value,
                "status": conflict.status.value,
                "parties_count": len(conflict.parties),
                "detected_at": conflict.detected_at.isoformat(),
                "resolved": True
            })
        
        return sorted(conflicts, key=lambda c: c["detected_at"], reverse=True)