"""
Goal Manager - Manages agent goals and objectives.
"""
import asyncio
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import uuid

from ..utils.logger import get_logger


class GoalStatus(Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"


class GoalPriority(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Goal:
    """Represents a goal in the system."""
    id: str
    name: str
    description: str
    priority: GoalPriority = GoalPriority.NORMAL
    status: GoalStatus = GoalStatus.ACTIVE
    
    # Success criteria
    success_conditions: Dict[str, Any] = field(default_factory=dict)
    progress_metrics: Dict[str, float] = field(default_factory=dict)
    
    # Timing
    created_at: datetime = field(default_factory=datetime.now)
    deadline: Optional[datetime] = None
    estimated_completion: Optional[datetime] = None
    
    # Relationships
    parent_goal: Optional[str] = None
    sub_goals: List[str] = field(default_factory=list)
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: Set[str] = field(default_factory=set)


class GoalManager:
    """
    Manages goals and objectives for agents.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"goal_manager.{agent_id}")
        
        # Goal storage
        self.goals: Dict[str, Goal] = {}
        self.goal_hierarchy: Dict[str, List[str]] = {}  # parent_id -> [child_ids]
        
        # Statistics
        self.stats = {
            "goals_created": 0,
            "goals_completed": 0,
            "goals_failed": 0,
            "active_goals": 0
        }
        
        self.logger.info(f"Goal manager initialized for agent {agent_id}")
    
    async def create_goal(
        self,
        name: str,
        description: str,
        priority: GoalPriority = GoalPriority.NORMAL,
        deadline: Optional[datetime] = None,
        parent_goal_id: Optional[str] = None,
        success_conditions: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Create a new goal.
        
        Args:
            name: Goal name
            description: Goal description
            priority: Goal priority
            deadline: Optional deadline
            parent_goal_id: Optional parent goal ID
            success_conditions: Conditions for goal completion
            metadata: Additional metadata
            
        Returns:
            Goal ID
        """
        goal_id = str(uuid.uuid4())
        
        goal = Goal(
            id=goal_id,
            name=name,
            description=description,
            priority=priority,
            deadline=deadline,
            parent_goal=parent_goal_id,
            success_conditions=success_conditions or {},
            metadata=metadata or {}
        )
        
        self.goals[goal_id] = goal
        
        # Update hierarchy
        if parent_goal_id:
            if parent_goal_id not in self.goal_hierarchy:
                self.goal_hierarchy[parent_goal_id] = []
            self.goal_hierarchy[parent_goal_id].append(goal_id)
            
            # Add to parent's sub_goals
            if parent_goal_id in self.goals:
                self.goals[parent_goal_id].sub_goals.append(goal_id)
        
        self.stats["goals_created"] += 1
        self.stats["active_goals"] += 1
        
        self.logger.info(f"Created goal: {name} ({goal_id})")
        return goal_id
    
    async def update_goal_progress(self, goal_id: str, progress_metrics: Dict[str, float]) -> bool:
        """
        Update goal progress metrics.
        
        Args:
            goal_id: Goal ID
            progress_metrics: Progress metrics to update
            
        Returns:
            Success status
        """
        if goal_id not in self.goals:
            return False
        
        goal = self.goals[goal_id]
        goal.progress_metrics.update(progress_metrics)
        
        # Check if goal is completed
        if await self._check_goal_completion(goal):
            await self.complete_goal(goal_id, success=True)
        
        return True
    
    async def complete_goal(self, goal_id: str, success: bool = True, result: Optional[Dict[str, Any]] = None) -> bool:
        """
        Mark a goal as completed.
        
        Args:
            goal_id: Goal ID
            success: Whether goal was completed successfully
            result: Optional result data
            
        Returns:
            Success status
        """
        if goal_id not in self.goals:
            return False
        
        goal = self.goals[goal_id]
        goal.status = GoalStatus.COMPLETED if success else GoalStatus.FAILED
        
        if result:
            goal.metadata["result"] = result
        
        # Update statistics
        if success:
            self.stats["goals_completed"] += 1
        else:
            self.stats["goals_failed"] += 1
        
        self.stats["active_goals"] -= 1
        
        # Check parent goal completion
        if goal.parent_goal:
            await self._check_parent_goal_completion(goal.parent_goal)
        
        status_text = "completed" if success else "failed"
        self.logger.info(f"Goal {status_text}: {goal.name} ({goal_id})")
        return True
    
    async def get_active_goals(self, priority_filter: Optional[GoalPriority] = None) -> List[Goal]:
        """
        Get all active goals, optionally filtered by priority.
        
        Args:
            priority_filter: Optional priority filter
            
        Returns:
            List of active goals
        """
        active_goals = [
            goal for goal in self.goals.values()
            if goal.status == GoalStatus.ACTIVE
        ]
        
        if priority_filter:
            active_goals = [
                goal for goal in active_goals
                if goal.priority == priority_filter
            ]
        
        # Sort by priority and deadline
        active_goals.sort(key=lambda g: (
            -g.priority.value,
            g.deadline or datetime.max
        ))
        
        return active_goals
    
    async def get_goal_hierarchy(self, root_goal_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get goal hierarchy starting from a root goal.
        
        Args:
            root_goal_id: Optional root goal ID (if None, returns all top-level goals)
            
        Returns:
            Hierarchical goal structure
        """
        def build_hierarchy(goal_id: str) -> Dict[str, Any]:
            goal = self.goals.get(goal_id)
            if not goal:
                return {}
            
            hierarchy = {
                "goal": goal,
                "children": []
            }
            
            # Add children
            for child_id in goal.sub_goals:
                child_hierarchy = build_hierarchy(child_id)
                if child_hierarchy:
                    hierarchy["children"].append(child_hierarchy)
            
            return hierarchy
        
        if root_goal_id:
            return build_hierarchy(root_goal_id)
        else:
            # Return all top-level goals
            top_level_goals = [
                goal for goal in self.goals.values()
                if goal.parent_goal is None
            ]
            
            return {
                "top_level_goals": [
                    build_hierarchy(goal.id) for goal in top_level_goals
                ]
            }
    
    async def get_goal_progress(self, goal_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed progress information for a goal.
        
        Args:
            goal_id: Goal ID
            
        Returns:
            Progress information
        """
        if goal_id not in self.goals:
            return None
        
        goal = self.goals[goal_id]
        
        # Calculate overall progress
        overall_progress = 0.0
        if goal.progress_metrics:
            overall_progress = sum(goal.progress_metrics.values()) / len(goal.progress_metrics)
        
        # Calculate sub-goal progress
        sub_goal_progress = []
        for sub_goal_id in goal.sub_goals:
            sub_progress = await self.get_goal_progress(sub_goal_id)
            if sub_progress:
                sub_goal_progress.append(sub_progress)
        
        return {
            "goal_id": goal_id,
            "name": goal.name,
            "status": goal.status.value,
            "priority": goal.priority.value,
            "overall_progress": overall_progress,
            "progress_metrics": goal.progress_metrics,
            "sub_goals": sub_goal_progress,
            "deadline": goal.deadline.isoformat() if goal.deadline else None,
            "created_at": goal.created_at.isoformat()
        }
    
    async def _check_goal_completion(self, goal: Goal) -> bool:
        """Check if a goal meets its completion criteria."""
        if not goal.success_conditions:
            return False
        
        # Check each success condition
        for condition, target_value in goal.success_conditions.items():
            current_value = goal.progress_metrics.get(condition, 0)
            
            if isinstance(target_value, (int, float)):
                if current_value < target_value:
                    return False
            elif isinstance(target_value, str):
                if str(current_value) != target_value:
                    return False
        
        return True
    
    async def _check_parent_goal_completion(self, parent_goal_id: str) -> None:
        """Check if a parent goal should be completed based on sub-goals."""
        if parent_goal_id not in self.goals:
            return
        
        parent_goal = self.goals[parent_goal_id]
        
        # Check if all sub-goals are completed
        all_completed = True
        for sub_goal_id in parent_goal.sub_goals:
            sub_goal = self.goals.get(sub_goal_id)
            if not sub_goal or sub_goal.status != GoalStatus.COMPLETED:
                all_completed = False
                break
        
        if all_completed and parent_goal.status == GoalStatus.ACTIVE:
            await self.complete_goal(parent_goal_id, success=True)
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get goal management statistics."""
        status_counts = {}
        for status in GoalStatus:
            status_counts[status.value] = sum(
                1 for goal in self.goals.values() if goal.status == status
            )
        
        priority_counts = {}
        for priority in GoalPriority:
            priority_counts[priority.value] = sum(
                1 for goal in self.goals.values() 
                if goal.priority == priority and goal.status == GoalStatus.ACTIVE
            )
        
        return {
            **self.stats,
            "total_goals": len(self.goals),
            "status_counts": status_counts,
            "priority_counts": priority_counts,
            "hierarchy_depth": self._calculate_max_depth()
        }
    
    def _calculate_max_depth(self) -> int:
        """Calculate maximum depth of goal hierarchy."""
        def get_depth(goal_id: str, current_depth: int = 0) -> int:
            max_depth = current_depth
            goal = self.goals.get(goal_id)
            if goal:
                for sub_goal_id in goal.sub_goals:
                    depth = get_depth(sub_goal_id, current_depth + 1)
                    max_depth = max(max_depth, depth)
            return max_depth
        
        max_depth = 0
        for goal in self.goals.values():
            if goal.parent_goal is None:  # Top-level goal
                depth = get_depth(goal.id)
                max_depth = max(max_depth, depth)
        
        return max_depth