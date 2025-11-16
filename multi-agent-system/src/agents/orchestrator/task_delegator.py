"""
Task Delegator - Handles task delegation and assignment to appropriate agents.
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum

from ..registry import AgentRegistry
from ...utils.logger import get_logger


class DelegationStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LOAD_BALANCED = "load_balanced"
    CAPABILITY_BASED = "capability_based"
    PRIORITY_BASED = "priority_based"


class TaskDelegator:
    """
    Handles task delegation and assignment to appropriate agents.
    """
    
    def __init__(self, orchestrator_agent):
        self.orchestrator = orchestrator_agent
        self.logger = get_logger("task_delegator")
        
        # Task tracking
        self.active_tasks: Dict[str, Dict[str, Any]] = {}
        self.task_history: List[Dict[str, Any]] = []
        
        # Agent assignment tracking
        self.agent_workloads: Dict[str, int] = {}
        self.round_robin_index = 0
        
        self.logger.info("Task delegator initialized")
    
    async def delegate_task(
        self,
        task_definition: Dict[str, Any],
        requirements: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Delegate a task to the most appropriate agent(s).
        
        Args:
            task_definition: Task details and requirements
            requirements: Specific requirements for task execution
            
        Returns:
            Delegation result with assigned agents and task ID
        """
        import uuid
        
        task_id = str(uuid.uuid4())
        task_type = task_definition.get("type", "general")
        
        try:
            # Find suitable agents
            suitable_agents = await self._find_suitable_agents(task_definition, requirements)
            
            if not suitable_agents:
                raise ValueError(f"No suitable agents found for task type: {task_type}")
            
            # Select best agent(s) based on strategy
            strategy = requirements.get("delegation_strategy", "capability_based")
            selected_agents = await self._select_agents(suitable_agents, strategy, requirements)
            
            # Create task record
            task_record = {
                "id": task_id,
                "definition": task_definition,
                "requirements": requirements,
                "assigned_agents": [agent.agent_id for agent in selected_agents],
                "status": "assigned",
                "created_at": datetime.now().isoformat(),
                "delegation_strategy": strategy
            }
            
            self.active_tasks[task_id] = task_record
            
            # Send task to selected agents
            for agent in selected_agents:
                await self._send_task_to_agent(agent, task_definition, task_id)
                
                # Update workload tracking
                self.agent_workloads[agent.agent_id] = self.agent_workloads.get(agent.agent_id, 0) + 1
            
            self.logger.info(f"Delegated task {task_id} to {len(selected_agents)} agents")
            
            return {
                "task_id": task_id,
                "assigned_agents": [agent.agent_id for agent in selected_agents],
                "estimated_completion": self._estimate_completion_time(task_definition, selected_agents)
            }
            
        except Exception as e:
            self.logger.error(f"Task delegation failed: {e}")
            raise
    
    async def _find_suitable_agents(
        self,
        task_definition: Dict[str, Any],
        requirements: Dict[str, Any]
    ) -> List[Any]:
        """Find agents suitable for the task."""
        task_type = task_definition.get("type", "general")
        required_capabilities = requirements.get("capabilities", [])
        
        # Get all active agents
        registry = AgentRegistry()
        all_agents = await registry.get_all_agents()
        
        suitable_agents = []
        
        for agent_info in all_agents:
            if agent_info.status != "active":
                continue
            
            # Check if agent has required capabilities
            agent_capabilities = {cap["name"] for cap in agent_info.capabilities}
            
            if required_capabilities:
                if not set(required_capabilities).issubset(agent_capabilities):
                    continue
            
            # Check agent type compatibility
            if task_type == "research" and "ResearcherAgent" in agent_info.agent_type:
                suitable_agents.append(agent_info)
            elif task_type == "analysis" and "AnalyzerAgent" in agent_info.agent_type:
                suitable_agents.append(agent_info)
            elif task_type == "execution" and "ExecutorAgent" in agent_info.agent_type:
                suitable_agents.append(agent_info)
            elif task_type == "general":
                suitable_agents.append(agent_info)
        
        return suitable_agents
    
    async def _select_agents(
        self,
        suitable_agents: List[Any],
        strategy: str,
        requirements: Dict[str, Any]
    ) -> List[Any]:
        """Select the best agent(s) based on delegation strategy."""
        max_agents = requirements.get("max_agents", 1)
        
        if strategy == DelegationStrategy.ROUND_ROBIN.value:
            return self._select_round_robin(suitable_agents, max_agents)
        
        elif strategy == DelegationStrategy.LOAD_BALANCED.value:
            return self._select_load_balanced(suitable_agents, max_agents)
        
        elif strategy == DelegationStrategy.CAPABILITY_BASED.value:
            return self._select_capability_based(suitable_agents, requirements, max_agents)
        
        elif strategy == DelegationStrategy.PRIORITY_BASED.value:
            return self._select_priority_based(suitable_agents, requirements, max_agents)
        
        else:
            # Default to first available
            return suitable_agents[:max_agents]
    
    def _select_round_robin(self, agents: List[Any], max_agents: int) -> List[Any]:
        """Select agents using round-robin strategy."""
        if not agents:
            return []
        
        selected = []
        for i in range(max_agents):
            agent_index = (self.round_robin_index + i) % len(agents)
            selected.append(agents[agent_index])
        
        self.round_robin_index = (self.round_robin_index + max_agents) % len(agents)
        return selected
    
    def _select_load_balanced(self, agents: List[Any], max_agents: int) -> List[Any]:
        """Select agents with lowest current workload."""
        # Sort agents by current workload
        agents_with_load = [
            (agent, self.agent_workloads.get(agent.agent_id, 0))
            for agent in agents
        ]
        agents_with_load.sort(key=lambda x: x[1])
        
        return [agent for agent, _ in agents_with_load[:max_agents]]
    
    def _select_capability_based(
        self,
        agents: List[Any],
        requirements: Dict[str, Any],
        max_agents: int
    ) -> List[Any]:
        """Select agents based on capability matching."""
        required_capabilities = set(requirements.get("capabilities", []))
        
        # Score agents based on capability match
        agent_scores = []
        for agent in agents:
            agent_capabilities = {cap["name"] for cap in agent.capabilities}
            
            # Calculate match score
            if required_capabilities:
                match_score = len(required_capabilities.intersection(agent_capabilities))
                total_score = match_score / len(required_capabilities)
            else:
                total_score = len(agent_capabilities)  # More capabilities = higher score
            
            agent_scores.append((agent, total_score))
        
        # Sort by score (descending)
        agent_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [agent for agent, _ in agent_scores[:max_agents]]
    
    def _select_priority_based(
        self,
        agents: List[Any],
        requirements: Dict[str, Any],
        max_agents: int
    ) -> List[Any]:
        """Select agents based on priority and performance."""
        # This would typically use historical performance data
        # For now, use a simple heuristic based on agent type and workload
        
        agent_priorities = []
        for agent in agents:
            # Base priority on agent type
            if "ResearcherAgent" in agent.agent_type:
                priority = 0.9
            elif "AnalyzerAgent" in agent.agent_type:
                priority = 0.8
            elif "ExecutorAgent" in agent.agent_type:
                priority = 0.7
            else:
                priority = 0.5
            
            # Adjust for current workload
            workload = self.agent_workloads.get(agent.agent_id, 0)
            priority_adjusted = priority * (1.0 / (1.0 + workload * 0.1))
            
            agent_priorities.append((agent, priority_adjusted))
        
        # Sort by priority (descending)
        agent_priorities.sort(key=lambda x: x[1], reverse=True)
        
        return [agent for agent, _ in agent_priorities[:max_agents]]
    
    async def _send_task_to_agent(
        self,
        agent_info: Any,
        task_definition: Dict[str, Any],
        task_id: str
    ) -> None:
        """Send task to a specific agent."""
        message_content = {
            "task_id": task_id,
            "task": task_definition,
            "delegated_by": self.orchestrator.agent_id,
            "delegated_at": datetime.now().isoformat()
        }
        
        await self.orchestrator.send_message(
            agent_info.agent_id,
            message_content,
            "task_assignment"
        )
    
    def _estimate_completion_time(
        self,
        task_definition: Dict[str, Any],
        selected_agents: List[Any]
    ) -> str:
        """Estimate task completion time."""
        task_type = task_definition.get("type", "general")
        
        # Base time estimates by task type
        base_times = {
            "research": 300,  # 5 minutes
            "analysis": 180,  # 3 minutes
            "execution": 120,  # 2 minutes
            "general": 60     # 1 minute
        }
        
        base_time = base_times.get(task_type, 60)
        
        # Adjust for number of agents (parallel execution)
        if len(selected_agents) > 1:
            base_time = base_time * 0.7  # Assume some parallelization benefit
        
        # Adjust for agent workload
        avg_workload = sum(
            self.agent_workloads.get(agent.agent_id, 0)
            for agent in selected_agents
        ) / len(selected_agents)
        
        adjusted_time = base_time * (1.0 + avg_workload * 0.2)
        
        return f"{int(adjusted_time)} seconds"
    
    async def reassign_task(self, task_id: str, exclude_agents: List[str] = None) -> bool:
        """Reassign a task to different agents."""
        if task_id not in self.active_tasks:
            return False
        
        task_record = self.active_tasks[task_id]
        exclude_agents = exclude_agents or []
        
        try:
            # Find new suitable agents
            suitable_agents = await self._find_suitable_agents(
                task_record["definition"],
                task_record["requirements"]
            )
            
            # Exclude specified agents
            suitable_agents = [
                agent for agent in suitable_agents
                if agent.agent_id not in exclude_agents
            ]
            
            if not suitable_agents:
                self.logger.warning(f"No alternative agents found for task {task_id}")
                return False
            
            # Select new agents
            strategy = task_record["delegation_strategy"]
            new_agents = await self._select_agents(
                suitable_agents,
                strategy,
                task_record["requirements"]
            )
            
            # Update task record
            old_agents = task_record["assigned_agents"]
            task_record["assigned_agents"] = [agent.agent_id for agent in new_agents]
            task_record["reassigned_at"] = datetime.now().isoformat()
            task_record["previous_agents"] = old_agents
            
            # Send task to new agents
            for agent in new_agents:
                await self._send_task_to_agent(
                    agent,
                    task_record["definition"],
                    task_id
                )
            
            # Update workload tracking
            for agent_id in old_agents:
                if agent_id in self.agent_workloads:
                    self.agent_workloads[agent_id] = max(0, self.agent_workloads[agent_id] - 1)
            
            for agent in new_agents:
                self.agent_workloads[agent.agent_id] = self.agent_workloads.get(agent.agent_id, 0) + 1
            
            self.logger.info(f"Reassigned task {task_id} to {len(new_agents)} new agents")
            return True
            
        except Exception as e:
            self.logger.error(f"Task reassignment failed for {task_id}: {e}")
            return False
    
    async def get_agent_tasks(self, agent_id: str) -> List[Dict[str, Any]]:
        """Get all active tasks assigned to an agent."""
        agent_tasks = []
        
        for task_id, task_record in self.active_tasks.items():
            if agent_id in task_record["assigned_agents"]:
                agent_tasks.append({
                    "id": task_id,
                    "type": task_record["definition"].get("type"),
                    "status": task_record["status"],
                    "created_at": task_record["created_at"]
                })
        
        return agent_tasks
    
    async def remove_agent_from_pool(self, agent_id: str) -> None:
        """Remove an agent from the delegation pool."""
        # Update workload tracking
        if agent_id in self.agent_workloads:
            del self.agent_workloads[agent_id]
        
        self.logger.info(f"Removed agent {agent_id} from delegation pool")
    
    async def complete_task(self, task_id: str, result: Dict[str, Any]) -> None:
        """Mark a task as completed."""
        if task_id in self.active_tasks:
            task_record = self.active_tasks[task_id]
            task_record["status"] = "completed"
            task_record["completed_at"] = datetime.now().isoformat()
            task_record["result"] = result
            
            # Update workload tracking
            for agent_id in task_record["assigned_agents"]:
                if agent_id in self.agent_workloads:
                    self.agent_workloads[agent_id] = max(0, self.agent_workloads[agent_id] - 1)
            
            # Move to history
            self.task_history.append(task_record)
            del self.active_tasks[task_id]
            
            self.logger.info(f"Task {task_id} completed")
    
    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get task delegation performance metrics."""
        total_tasks = len(self.task_history) + len(self.active_tasks)
        completed_tasks = len(self.task_history)
        
        # Calculate average completion time
        completion_times = []
        for task in self.task_history:
            if "completed_at" in task and "created_at" in task:
                created = datetime.fromisoformat(task["created_at"])
                completed = datetime.fromisoformat(task["completed_at"])
                completion_times.append((completed - created).total_seconds())
        
        avg_completion_time = sum(completion_times) / len(completion_times) if completion_times else 0
        
        return {
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "active_tasks": len(self.active_tasks),
            "completion_rate": completed_tasks / total_tasks if total_tasks > 0 else 0,
            "average_completion_time": avg_completion_time,
            "agent_workloads": dict(self.agent_workloads)
        }