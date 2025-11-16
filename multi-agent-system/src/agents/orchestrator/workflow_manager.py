"""
Workflow Manager - Manages complex workflows and task orchestration.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class WorkflowStatus(Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class WorkflowTask:
    """Represents a task within a workflow."""
    id: str
    name: str
    task_type: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    assigned_agent: Optional[str] = None
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0
    max_retries: int = 3


@dataclass
class Workflow:
    """Represents a complete workflow."""
    id: str
    name: str
    description: str
    tasks: Dict[str, WorkflowTask] = field(default_factory=dict)
    status: WorkflowStatus = WorkflowStatus.CREATED
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_by: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timeout: Optional[int] = None  # seconds


class WorkflowManager:
    """
    Manages workflow creation, execution, and monitoring.
    """
    
    def __init__(self, orchestrator_agent):
        self.orchestrator = orchestrator_agent
        self.logger = get_logger("workflow_manager")
        
        # Workflow storage
        self.workflows: Dict[str, Workflow] = {}
        self.active_workflows: Set[str] = set()
        
        # Execution tracking
        self.task_execution_map: Dict[str, str] = {}  # task_id -> workflow_id
        self.workflow_tasks: Dict[str, asyncio.Task] = {}  # workflow_id -> asyncio.Task
        
        self.logger.info("Workflow manager initialized")
    
    async def create_workflow(
        self,
        workflow_definition: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a new workflow from definition."""
        workflow_id = str(uuid.uuid4())
        config = config or {}
        
        try:
            # Parse workflow definition
            workflow = Workflow(
                id=workflow_id,
                name=workflow_definition.get("name", f"Workflow_{workflow_id[:8]}"),
                description=workflow_definition.get("description", ""),
                created_by=config.get("created_by"),
                metadata=workflow_definition.get("metadata", {}),
                timeout=workflow_definition.get("timeout")
            )
            
            # Create tasks
            tasks_def = workflow_definition.get("tasks", [])
            for task_def in tasks_def:
                task = WorkflowTask(
                    id=task_def["id"],
                    name=task_def.get("name", task_def["id"]),
                    task_type=task_def["type"],
                    parameters=task_def.get("parameters", {}),
                    dependencies=task_def.get("dependencies", []),
                    max_retries=task_def.get("max_retries", 3)
                )
                workflow.tasks[task.id] = task
                self.task_execution_map[task.id] = workflow_id
            
            # Validate workflow
            await self._validate_workflow(workflow)
            
            # Store workflow
            self.workflows[workflow_id] = workflow
            
            self.logger.info(f"Created workflow: {workflow.name} ({workflow_id})")
            return workflow_id
            
        except Exception as e:
            self.logger.error(f"Failed to create workflow: {e}")
            raise
    
    async def start_workflow(self, workflow_id: str) -> bool:
        """Start workflow execution."""
        if workflow_id not in self.workflows:
            self.logger.error(f"Workflow not found: {workflow_id}")
            return False
        
        workflow = self.workflows[workflow_id]
        
        if workflow.status != WorkflowStatus.CREATED:
            self.logger.warning(f"Workflow {workflow_id} is not in CREATED state")
            return False
        
        try:
            workflow.status = WorkflowStatus.RUNNING
            workflow.started_at = datetime.now()
            self.active_workflows.add(workflow_id)
            
            # Start workflow execution task
            execution_task = asyncio.create_task(self._execute_workflow(workflow))
            self.workflow_tasks[workflow_id] = execution_task
            
            self.logger.info(f"Started workflow: {workflow.name} ({workflow_id})")
            return True
            
        except Exception as e:
            workflow.status = WorkflowStatus.FAILED
            self.logger.error(f"Failed to start workflow {workflow_id}: {e}")
            return False
    
    async def pause_workflow(self, workflow_id: str) -> bool:
        """Pause workflow execution."""
        if workflow_id not in self.workflows:
            return False
        
        workflow = self.workflows[workflow_id]
        
        if workflow.status == WorkflowStatus.RUNNING:
            workflow.status = WorkflowStatus.PAUSED
            self.logger.info(f"Paused workflow: {workflow_id}")
            return True
        
        return False
    
    async def resume_workflow(self, workflow_id: str) -> bool:
        """Resume paused workflow."""
        if workflow_id not in self.workflows:
            return False
        
        workflow = self.workflows[workflow_id]
        
        if workflow.status == WorkflowStatus.PAUSED:
            workflow.status = WorkflowStatus.RUNNING
            self.logger.info(f"Resumed workflow: {workflow_id}")
            return True
        
        return False
    
    async def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel workflow execution."""
        if workflow_id not in self.workflows:
            return False
        
        workflow = self.workflows[workflow_id]
        workflow.status = WorkflowStatus.CANCELLED
        workflow.completed_at = datetime.now()
        
        # Cancel execution task
        if workflow_id in self.workflow_tasks:
            self.workflow_tasks[workflow_id].cancel()
            del self.workflow_tasks[workflow_id]
        
        self.active_workflows.discard(workflow_id)
        
        self.logger.info(f"Cancelled workflow: {workflow_id}")
        return True
    
    async def get_workflow_status(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get workflow status and progress."""
        if workflow_id not in self.workflows:
            return None
        
        workflow = self.workflows[workflow_id]
        
        # Calculate progress
        total_tasks = len(workflow.tasks)
        completed_tasks = sum(
            1 for task in workflow.tasks.values()
            if task.status == TaskStatus.COMPLETED
        )
        failed_tasks = sum(
            1 for task in workflow.tasks.values()
            if task.status == TaskStatus.FAILED
        )
        
        progress = (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0
        
        return {
            "workflow_id": workflow_id,
            "name": workflow.name,
            "status": workflow.status.value,
            "progress": progress,
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "failed_tasks": failed_tasks,
            "created_at": workflow.created_at.isoformat(),
            "started_at": workflow.started_at.isoformat() if workflow.started_at else None,
            "completed_at": workflow.completed_at.isoformat() if workflow.completed_at else None
        }
    
    async def get_all_workflows_summary(self) -> List[Dict[str, Any]]:
        """Get summary of all workflows."""
        summaries = []
        
        for workflow in self.workflows.values():
            status = await self.get_workflow_status(workflow.id)
            if status:
                summaries.append(status)
        
        return summaries
    
    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get workflow performance metrics."""
        total_workflows = len(self.workflows)
        active_workflows = len(self.active_workflows)
        
        completed_workflows = sum(
            1 for w in self.workflows.values()
            if w.status == WorkflowStatus.COMPLETED
        )
        
        failed_workflows = sum(
            1 for w in self.workflows.values()
            if w.status == WorkflowStatus.FAILED
        )
        
        # Calculate average execution time
        execution_times = []
        for workflow in self.workflows.values():
            if workflow.started_at and workflow.completed_at:
                duration = (workflow.completed_at - workflow.started_at).total_seconds()
                execution_times.append(duration)
        
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0
        
        return {
            "total_workflows": total_workflows,
            "active_workflows": active_workflows,
            "completed_workflows": completed_workflows,
            "failed_workflows": failed_workflows,
            "success_rate": completed_workflows / total_workflows if total_workflows > 0 else 0,
            "average_execution_time": avg_execution_time
        }
    
    async def _execute_workflow(self, workflow: Workflow) -> None:
        """Execute workflow tasks."""
        try:
            # Check for timeout
            timeout_task = None
            if workflow.timeout:
                timeout_task = asyncio.create_task(
                    asyncio.sleep(workflow.timeout)
                )
            
            # Execute tasks based on dependencies
            while True:
                # Check if workflow is paused
                if workflow.status == WorkflowStatus.PAUSED:
                    await asyncio.sleep(1)
                    continue
                
                # Check if workflow is cancelled
                if workflow.status == WorkflowStatus.CANCELLED:
                    break
                
                # Find ready tasks (dependencies satisfied)
                ready_tasks = await self._get_ready_tasks(workflow)
                
                if not ready_tasks:
                    # Check if all tasks are completed or failed
                    if await self._is_workflow_complete(workflow):
                        break
                    
                    # Wait a bit before checking again
                    await asyncio.sleep(1)
                    continue
                
                # Execute ready tasks
                task_futures = []
                for task in ready_tasks:
                    future = asyncio.create_task(self._execute_task(workflow, task))
                    task_futures.append(future)
                
                # Wait for at least one task to complete
                if task_futures:
                    done, pending = await asyncio.wait(
                        task_futures,
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    
                    # Cancel pending tasks if timeout occurred
                    if timeout_task and timeout_task.done():
                        for task in pending:
                            task.cancel()
                        workflow.status = WorkflowStatus.FAILED
                        break
            
            # Determine final status
            if workflow.status == WorkflowStatus.RUNNING:
                if await self._all_tasks_successful(workflow):
                    workflow.status = WorkflowStatus.COMPLETED
                else:
                    workflow.status = WorkflowStatus.FAILED
            
            workflow.completed_at = datetime.now()
            self.active_workflows.discard(workflow.id)
            
            if timeout_task and not timeout_task.done():
                timeout_task.cancel()
            
            self.logger.info(f"Workflow {workflow.id} finished with status: {workflow.status.value}")
            
        except Exception as e:
            workflow.status = WorkflowStatus.FAILED
            workflow.completed_at = datetime.now()
            self.active_workflows.discard(workflow.id)
            self.logger.error(f"Workflow {workflow.id} execution failed: {e}")
    
    async def _execute_task(self, workflow: Workflow, task: WorkflowTask) -> None:
        """Execute a single task."""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now()
        
        try:
            # Delegate task to appropriate agent
            delegation_result = await self.orchestrator.task_delegator.delegate_task(
                {
                    "id": task.id,
                    "type": task.task_type,
                    "parameters": task.parameters,
                    "workflow_id": workflow.id
                },
                {"max_agents": 1}
            )
            
            # Wait for task completion (simplified - in reality would use callbacks)
            await asyncio.sleep(2)  # Placeholder for actual task execution
            
            # Mark task as completed (placeholder)
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            task.result = {"status": "success", "data": "placeholder_result"}
            
            self.logger.info(f"Task {task.id} completed successfully")
            
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.completed_at = datetime.now()
            task.error = str(e)
            
            # Retry logic
            if task.retry_count < task.max_retries:
                task.retry_count += 1
                task.status = TaskStatus.PENDING
                self.logger.warning(f"Task {task.id} failed, retrying ({task.retry_count}/{task.max_retries})")
            else:
                self.logger.error(f"Task {task.id} failed permanently: {e}")
    
    async def _get_ready_tasks(self, workflow: Workflow) -> List[WorkflowTask]:
        """Get tasks that are ready to execute."""
        ready_tasks = []
        
        for task in workflow.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            
            # Check if all dependencies are satisfied
            dependencies_satisfied = True
            for dep_id in task.dependencies:
                if dep_id not in workflow.tasks:
                    dependencies_satisfied = False
                    break
                
                dep_task = workflow.tasks[dep_id]
                if dep_task.status != TaskStatus.COMPLETED:
                    dependencies_satisfied = False
                    break
            
            if dependencies_satisfied:
                ready_tasks.append(task)
        
        return ready_tasks
    
    async def _is_workflow_complete(self, workflow: Workflow) -> bool:
        """Check if workflow is complete."""
        for task in workflow.tasks.values():
            if task.status in [TaskStatus.PENDING, TaskStatus.RUNNING]:
                return False
        return True
    
    async def _all_tasks_successful(self, workflow: Workflow) -> bool:
        """Check if all tasks completed successfully."""
        for task in workflow.tasks.values():
            if task.status != TaskStatus.COMPLETED:
                return False
        return True
    
    async def _validate_workflow(self, workflow: Workflow) -> None:
        """Validate workflow definition."""
        # Check for circular dependencies
        visited = set()
        rec_stack = set()
        
        def has_cycle(task_id: str) -> bool:
            if task_id in rec_stack:
                return True
            if task_id in visited:
                return False
            
            visited.add(task_id)
            rec_stack.add(task_id)
            
            if task_id in workflow.tasks:
                for dep_id in workflow.tasks[task_id].dependencies:
                    if has_cycle(dep_id):
                        return True
            
            rec_stack.remove(task_id)
            return False
        
        for task_id in workflow.tasks:
            if has_cycle(task_id):
                raise ValueError(f"Circular dependency detected in workflow {workflow.id}")
        
        # Check that all dependencies exist
        for task in workflow.tasks.values():
            for dep_id in task.dependencies:
                if dep_id not in workflow.tasks:
                    raise ValueError(f"Task {task.id} depends on non-existent task {dep_id}")