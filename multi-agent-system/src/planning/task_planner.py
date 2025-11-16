"""
Task Planner - Intelligent task planning and scheduling for agents.
"""
import asyncio
import heapq
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import uuid

from ..utils.logger import get_logger


class TaskStatus(Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


class TaskPriority(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4
    URGENT = 5


@dataclass
class TaskDependency:
    """Represents a dependency between tasks."""
    task_id: str
    dependency_type: str = "finish_to_start"  # finish_to_start, start_to_start, etc.
    delay: int = 0  # Delay in seconds


@dataclass
class Resource:
    """Represents a resource required by tasks."""
    id: str
    name: str
    capacity: int
    available: int
    resource_type: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    """Represents a task in the planning system."""
    id: str
    name: str
    description: str
    task_type: str
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    
    # Timing
    estimated_duration: int = 0  # seconds
    earliest_start: Optional[datetime] = None
    latest_start: Optional[datetime] = None
    deadline: Optional[datetime] = None
    actual_start: Optional[datetime] = None
    actual_end: Optional[datetime] = None
    
    # Dependencies and resources
    dependencies: List[TaskDependency] = field(default_factory=list)
    required_resources: Dict[str, int] = field(default_factory=dict)  # resource_id -> quantity
    assigned_agent: Optional[str] = None
    
    # Task data
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Progress tracking
    progress: float = 0.0  # 0.0 to 1.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


class TaskPlanner:
    """
    Intelligent task planner with dependency resolution, resource allocation,
    and scheduling optimization.
    """
    
    def __init__(self, planner_id: str, config: Optional[Dict[str, Any]] = None):
        self.planner_id = planner_id
        self.config = config or {}
        self.logger = get_logger(f"task_planner.{planner_id}")
        
        # Task storage
        self.tasks: Dict[str, Task] = {}
        self.task_queue: List[Tuple[float, str]] = []  # Priority queue (priority, task_id)
        
        # Resource management
        self.resources: Dict[str, Resource] = {}
        self.resource_allocations: Dict[str, Dict[str, int]] = {}  # task_id -> {resource_id: quantity}
        
        # Scheduling
        self.schedule: List[Tuple[datetime, str, str]] = []  # (time, task_id, event_type)
        self.current_time = datetime.now()
        
        # Planning algorithms
        self.planning_algorithm = self.config.get("planning_algorithm", "priority_first")
        self.resource_allocation_strategy = self.config.get("resource_allocation", "first_fit")
        
        # Configuration
        self.max_concurrent_tasks = self.config.get("max_concurrent_tasks", 10)
        self.planning_horizon = self.config.get("planning_horizon", 86400)  # 24 hours in seconds
        self.replan_interval = self.config.get("replan_interval", 300)  # 5 minutes
        
        # Statistics
        self.stats = {
            "tasks_planned": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "planning_operations": 0,
            "resource_conflicts": 0,
            "deadline_misses": 0
        }
        
        # Background planning
        self.planning_task: Optional[asyncio.Task] = None
        self.shutdown_event = asyncio.Event()
        
        self.logger.info(f"Task planner '{planner_id}' initialized")
    
    async def initialize(self) -> None:
        """Initialize the task planner."""
        try:
            # Start background planning task
            self.planning_task = asyncio.create_task(self._background_planning())
            
            self.logger.info("Task planner initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize task planner: {e}")
            raise
    
    async def add_task(self, task: Task) -> bool:
        """
        Add a task to the planner.
        
        Args:
            task: Task to add
            
        Returns:
            Success status
        """
        try:
            # Validate task
            if not await self._validate_task(task):
                return False
            
            # Add to storage
            self.tasks[task.id] = task
            
            # Add to priority queue
            priority_score = self._calculate_priority_score(task)
            heapq.heappush(self.task_queue, (-priority_score, task.id))  # Negative for max-heap
            
            self.stats["tasks_planned"] += 1
            
            # Trigger replanning
            await self._trigger_replanning()
            
            self.logger.info(f"Added task: {task.name} ({task.id})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add task {task.id}: {e}")
            return False
    
    async def remove_task(self, task_id: str) -> bool:
        """
        Remove a task from the planner.
        
        Args:
            task_id: ID of task to remove
            
        Returns:
            Success status
        """
        try:
            if task_id not in self.tasks:
                return False
            
            task = self.tasks[task_id]
            
            # Check if task can be removed
            if task.status == TaskStatus.RUNNING:
                self.logger.warning(f"Cannot remove running task: {task_id}")
                return False
            
            # Release allocated resources
            await self._release_task_resources(task_id)
            
            # Remove from storage
            del self.tasks[task_id]
            
            # Remove from schedule
            self.schedule = [
                (time, tid, event) for time, tid, event in self.schedule
                if tid != task_id
            ]
            
            # Trigger replanning for dependent tasks
            await self._trigger_replanning()
            
            self.logger.info(f"Removed task: {task_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to remove task {task_id}: {e}")
            return False
    
    async def update_task(self, task_id: str, updates: Dict[str, Any]) -> bool:
        """
        Update a task's properties.
        
        Args:
            task_id: ID of task to update
            updates: Dictionary of updates to apply
            
        Returns:
            Success status
        """
        try:
            if task_id not in self.tasks:
                return False
            
            task = self.tasks[task_id]
            
            # Apply updates
            for key, value in updates.items():
                if hasattr(task, key):
                    setattr(task, key, value)
                elif key == "parameters":
                    task.parameters.update(value)
                elif key == "metadata":
                    task.metadata.update(value)
            
            task.updated_at = datetime.now()
            
            # Trigger replanning if significant changes
            significant_changes = {"priority", "deadline", "dependencies", "required_resources"}
            if any(key in updates for key in significant_changes):
                await self._trigger_replanning()
            
            self.logger.debug(f"Updated task: {task_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update task {task_id}: {e}")
            return False
    
    async def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        return self.tasks.get(task_id)
    
    async def get_ready_tasks(self, agent_id: Optional[str] = None) -> List[Task]:
        """
        Get tasks that are ready to execute.
        
        Args:
            agent_id: Optional agent ID to filter tasks
            
        Returns:
            List of ready tasks
        """
        ready_tasks = []
        
        for task in self.tasks.values():
            if task.status != TaskStatus.READY:
                continue
            
            if agent_id and task.assigned_agent != agent_id:
                continue
            
            # Check if dependencies are satisfied
            if await self._are_dependencies_satisfied(task):
                # Check if resources are available
                if await self._are_resources_available(task):
                    ready_tasks.append(task)
        
        # Sort by priority
        ready_tasks.sort(key=lambda t: t.priority.value, reverse=True)
        
        return ready_tasks
    
    async def start_task(self, task_id: str, agent_id: str) -> bool:
        """
        Start executing a task.
        
        Args:
            task_id: ID of task to start
            agent_id: ID of agent starting the task
            
        Returns:
            Success status
        """
        try:
            if task_id not in self.tasks:
                return False
            
            task = self.tasks[task_id]
            
            # Validate task can be started
            if task.status != TaskStatus.READY:
                self.logger.warning(f"Task {task_id} is not ready to start (status: {task.status})")
                return False
            
            # Check dependencies
            if not await self._are_dependencies_satisfied(task):
                self.logger.warning(f"Dependencies not satisfied for task {task_id}")
                return False
            
            # Allocate resources
            if not await self._allocate_task_resources(task):
                self.logger.warning(f"Cannot allocate resources for task {task_id}")
                return False
            
            # Update task status
            task.status = TaskStatus.RUNNING
            task.assigned_agent = agent_id
            task.actual_start = datetime.now()
            task.updated_at = datetime.now()
            
            # Schedule completion check
            if task.estimated_duration > 0:
                completion_time = task.actual_start + timedelta(seconds=task.estimated_duration)
                self.schedule.append((completion_time, task_id, "check_completion"))
                self.schedule.sort()
            
            self.logger.info(f"Started task: {task.name} ({task_id}) by agent {agent_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start task {task_id}: {e}")
            return False
    
    async def complete_task(self, task_id: str, success: bool = True, result: Optional[Dict[str, Any]] = None) -> bool:
        """
        Mark a task as completed.
        
        Args:
            task_id: ID of task to complete
            success: Whether task completed successfully
            result: Optional result data
            
        Returns:
            Success status
        """
        try:
            if task_id not in self.tasks:
                return False
            
            task = self.tasks[task_id]
            
            # Update task status
            task.status = TaskStatus.COMPLETED if success else TaskStatus.FAILED
            task.actual_end = datetime.now()
            task.progress = 1.0
            task.updated_at = datetime.now()
            
            if result:
                task.metadata["result"] = result
            
            # Release resources
            await self._release_task_resources(task_id)
            
            # Update statistics
            if success:
                self.stats["tasks_completed"] += 1
            else:
                self.stats["tasks_failed"] += 1
            
            # Check for deadline miss
            if task.deadline and task.actual_end > task.deadline:
                self.stats["deadline_misses"] += 1
                self.logger.warning(f"Task {task_id} missed deadline")
            
            # Update dependent tasks
            await self._update_dependent_tasks(task_id)
            
            # Trigger replanning
            await self._trigger_replanning()
            
            status_text = "completed" if success else "failed"
            self.logger.info(f"Task {status_text}: {task.name} ({task_id})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to complete task {task_id}: {e}")
            return False
    
    async def add_resource(self, resource: Resource) -> bool:
        """
        Add a resource to the planner.
        
        Args:
            resource: Resource to add
            
        Returns:
            Success status
        """
        try:
            self.resources[resource.id] = resource
            self.logger.info(f"Added resource: {resource.name} ({resource.id})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add resource {resource.id}: {e}")
            return False
    
    async def get_schedule(self, start_time: Optional[datetime] = None, end_time: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Get the current schedule.
        
        Args:
            start_time: Optional start time filter
            end_time: Optional end time filter
            
        Returns:
            List of scheduled events
        """
        schedule_items = []
        
        for scheduled_time, task_id, event_type in self.schedule:
            # Apply time filters
            if start_time and scheduled_time < start_time:
                continue
            if end_time and scheduled_time > end_time:
                continue
            
            task = self.tasks.get(task_id)
            if task:
                schedule_items.append({
                    "time": scheduled_time.isoformat(),
                    "task_id": task_id,
                    "task_name": task.name,
                    "event_type": event_type,
                    "priority": task.priority.value,
                    "assigned_agent": task.assigned_agent
                })
        
        return schedule_items
    
    async def get_resource_utilization(self) -> Dict[str, Dict[str, Any]]:
        """Get current resource utilization."""
        utilization = {}
        
        for resource_id, resource in self.resources.items():
            allocated = sum(
                allocation.get(resource_id, 0)
                for allocation in self.resource_allocations.values()
            )
            
            utilization[resource_id] = {
                "name": resource.name,
                "capacity": resource.capacity,
                "allocated": allocated,
                "available": resource.capacity - allocated,
                "utilization_percent": (allocated / resource.capacity * 100) if resource.capacity > 0 else 0
            }
        
        return utilization
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get planning statistics."""
        task_status_counts = {}
        for status in TaskStatus:
            task_status_counts[status.value] = sum(
                1 for task in self.tasks.values() if task.status == status
            )
        
        return {
            **self.stats,
            "total_tasks": len(self.tasks),
            "task_status_counts": task_status_counts,
            "active_resources": len(self.resources),
            "scheduled_events": len(self.schedule),
            "planning_algorithm": self.planning_algorithm
        }
    
    def _calculate_priority_score(self, task: Task) -> float:
        """Calculate priority score for task scheduling."""
        base_score = task.priority.value * 100
        
        # Deadline urgency
        if task.deadline:
            time_to_deadline = (task.deadline - datetime.now()).total_seconds()
            if time_to_deadline > 0:
                urgency_score = max(0, 100 - (time_to_deadline / 3600))  # Higher score for closer deadlines
            else:
                urgency_score = 1000  # Overdue tasks get highest priority
            base_score += urgency_score
        
        # Dependency factor (tasks with more dependents get higher priority)
        dependent_count = sum(
            1 for other_task in self.tasks.values()
            if any(dep.task_id == task.id for dep in other_task.dependencies)
        )
        base_score += dependent_count * 10
        
        return base_score
    
    async def _validate_task(self, task: Task) -> bool:
        """Validate a task before adding it to the planner."""
        # Check for circular dependencies
        if await self._has_circular_dependency(task):
            self.logger.error(f"Circular dependency detected for task {task.id}")
            return False
        
        # Validate resource requirements
        for resource_id in task.required_resources:
            if resource_id not in self.resources:
                self.logger.error(f"Unknown resource {resource_id} required by task {task.id}")
                return False
        
        return True
    
    async def _has_circular_dependency(self, task: Task) -> bool:
        """Check if adding a task would create circular dependencies."""
        visited = set()
        rec_stack = set()
        
        def dfs(task_id: str) -> bool:
            if task_id in rec_stack:
                return True
            if task_id in visited:
                return False
            
            visited.add(task_id)
            rec_stack.add(task_id)
            
            current_task = self.tasks.get(task_id, task if task_id == task.id else None)
            if current_task:
                for dep in current_task.dependencies:
                    if dfs(dep.task_id):
                        return True
            
            rec_stack.remove(task_id)
            return False
        
        return dfs(task.id)
    
    async def _are_dependencies_satisfied(self, task: Task) -> bool:
        """Check if all dependencies for a task are satisfied."""
        for dependency in task.dependencies:
            dep_task = self.tasks.get(dependency.task_id)
            if not dep_task:
                return False
            
            if dependency.dependency_type == "finish_to_start":
                if dep_task.status != TaskStatus.COMPLETED:
                    return False
            elif dependency.dependency_type == "start_to_start":
                if dep_task.status not in [TaskStatus.RUNNING, TaskStatus.COMPLETED]:
                    return False
        
        return True
    
    async def _are_resources_available(self, task: Task) -> bool:
        """Check if required resources are available for a task."""
        for resource_id, required_quantity in task.required_resources.items():
            resource = self.resources.get(resource_id)
            if not resource:
                return False
            
            # Calculate currently allocated quantity
            allocated = sum(
                allocation.get(resource_id, 0)
                for allocation in self.resource_allocations.values()
            )
            
            available = resource.capacity - allocated
            if available < required_quantity:
                return False
        
        return True
    
    async def _allocate_task_resources(self, task: Task) -> bool:
        """Allocate resources for a task."""
        try:
            # Check availability first
            if not await self._are_resources_available(task):
                return False
            
            # Allocate resources
            self.resource_allocations[task.id] = task.required_resources.copy()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to allocate resources for task {task.id}: {e}")
            return False
    
    async def _release_task_resources(self, task_id: str) -> None:
        """Release resources allocated to a task."""
        if task_id in self.resource_allocations:
            del self.resource_allocations[task_id]
    
    async def _update_dependent_tasks(self, completed_task_id: str) -> None:
        """Update tasks that depend on a completed task."""
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING:
                # Check if this task was waiting for the completed task
                for dependency in task.dependencies:
                    if dependency.task_id == completed_task_id:
                        # Check if all dependencies are now satisfied
                        if await self._are_dependencies_satisfied(task):
                            task.status = TaskStatus.READY
                            task.updated_at = datetime.now()
                            self.logger.debug(f"Task {task.id} is now ready")
    
    async def _trigger_replanning(self) -> None:
        """Trigger a replanning operation."""
        self.stats["planning_operations"] += 1
        # In a full implementation, this would trigger the planning algorithm
        # For now, we just update task statuses
        await self._update_task_statuses()
    
    async def _update_task_statuses(self) -> None:
        """Update task statuses based on current conditions."""
        for task in self.tasks.values():
            if task.status == TaskStatus.PENDING:
                if await self._are_dependencies_satisfied(task):
                    task.status = TaskStatus.READY
                    task.updated_at = datetime.now()
    
    async def _background_planning(self) -> None:
        """Background task for continuous planning and optimization."""
        while not self.shutdown_event.is_set():
            try:
                # Perform periodic replanning
                await self._trigger_replanning()
                
                # Check for overdue tasks
                await self._check_overdue_tasks()
                
                # Optimize resource allocation
                await self._optimize_resource_allocation()
                
                # Wait for next planning cycle
                try:
                    await asyncio.wait_for(
                        self.shutdown_event.wait(),
                        timeout=self.replan_interval
                    )
                    break  # Shutdown requested
                except asyncio.TimeoutError:
                    continue  # Continue planning cycle
                    
            except Exception as e:
                self.logger.error(f"Error in background planning: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def _check_overdue_tasks(self) -> None:
        """Check for overdue tasks and handle them."""
        current_time = datetime.now()
        
        for task in self.tasks.values():
            if task.deadline and current_time > task.deadline:
                if task.status in [TaskStatus.PENDING, TaskStatus.READY]:
                    # Mark as high priority
                    task.priority = TaskPriority.URGENT
                    task.updated_at = current_time
                    self.logger.warning(f"Task {task.id} is overdue")
    
    async def _optimize_resource_allocation(self) -> None:
        """Optimize resource allocation across tasks."""
        # This is a placeholder for more sophisticated optimization algorithms
        # In a full implementation, this could use linear programming or other optimization techniques
        pass
    
    async def shutdown(self) -> None:
        """Shutdown the task planner."""
        self.shutdown_event.set()
        
        if self.planning_task:
            self.planning_task.cancel()
            try:
                await self.planning_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("Task planner shutdown complete")