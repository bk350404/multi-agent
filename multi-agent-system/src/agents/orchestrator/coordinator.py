"""
Orchestrator Agent - Central coordinator for the multi-agent system.
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum

from ..base.agent import BaseAgent, AgentCapability
from ..registry import AgentRegistry
from .workflow_manager import WorkflowManager
from .task_delegator import TaskDelegator
from ...utils.logger import get_logger


class CoordinationStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LOAD_BALANCED = "load_balanced"
    CAPABILITY_BASED = "capability_based"
    PRIORITY_BASED = "priority_based"


class OrchestratorAgent(BaseAgent):
    """
    Central orchestrator agent responsible for coordinating all other agents,
    managing workflows, and delegating tasks across the system.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="OrchestratorAgent",
            config=config or {}
        )
        
        self.workflow_manager = WorkflowManager(self)
        self.task_delegator = TaskDelegator(self)
        
        # Orchestrator-specific state
        self.managed_agents: Dict[str, Dict[str, Any]] = {}
        self.active_workflows: Dict[str, Dict[str, Any]] = {}
        self.coordination_strategy = CoordinationStrategy(
            self.config.get("coordination_strategy", "capability_based")
        )
        
        self.logger.info("Orchestrator Agent initialized")
    
    def _initialize_capabilities(self) -> None:
        """Initialize orchestrator-specific capabilities."""
        self.capabilities = [
            AgentCapability(
                name="workflow_management",
                description="Create, manage, and monitor complex workflows",
                parameters={"max_concurrent_workflows": 10}
            ),
            AgentCapability(
                name="task_delegation",
                description="Delegate tasks to appropriate specialized agents",
                parameters={"delegation_strategies": ["capability_based", "load_balanced"]}
            ),
            AgentCapability(
                name="agent_coordination",
                description="Coordinate activities between multiple agents",
                parameters={"coordination_protocols": ["consensus", "negotiation"]}
            ),
            AgentCapability(
                name="system_monitoring",
                description="Monitor system health and performance",
                parameters={"monitoring_interval": 30}
            ),
            AgentCapability(
                name="resource_management",
                description="Manage and allocate system resources",
                parameters={"resource_types": ["compute", "memory", "network"]}
            )
        ]
    
    async def process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming messages for the orchestrator."""
        message_type = message.get("type", "")
        content = message.get("content", {})
        
        try:
            if message_type == "workflow_request":
                return await self._handle_workflow_request(content)
            
            elif message_type == "task_request":
                return await self._handle_task_request(content)
            
            elif message_type == "agent_registration":
                return await self._handle_agent_registration(content)
            
            elif message_type == "agent_status_update":
                return await self._handle_agent_status_update(content)
            
            elif message_type == "system_query":
                return await self._handle_system_query(content)
            
            elif message_type == "emergency_shutdown":
                return await self._handle_emergency_shutdown(content)
            
            else:
                self.logger.warning(f"Unknown message type: {message_type}")
                return {"status": "error", "message": f"Unknown message type: {message_type}"}
                
        except Exception as e:
            self.logger.error(f"Error processing message: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _handle_workflow_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle workflow creation and management requests."""
        workflow_type = content.get("workflow_type")
        workflow_config = content.get("config", {})
        
        if workflow_type == "create":
            workflow_id = await self.workflow_manager.create_workflow(
                content.get("workflow_definition"),
                workflow_config
            )
            return {
                "status": "success",
                "workflow_id": workflow_id,
                "message": "Workflow created successfully"
            }
        
        elif workflow_type == "status":
            workflow_id = content.get("workflow_id")
            status = await self.workflow_manager.get_workflow_status(workflow_id)
            return {"status": "success", "workflow_status": status}
        
        elif workflow_type == "cancel":
            workflow_id = content.get("workflow_id")
            await self.workflow_manager.cancel_workflow(workflow_id)
            return {"status": "success", "message": "Workflow cancelled"}
        
        else:
            return {"status": "error", "message": "Invalid workflow request type"}
    
    async def _handle_task_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle task delegation requests."""
        task_definition = content.get("task")
        requirements = content.get("requirements", {})
        
        # Delegate the task to appropriate agent(s)
        delegation_result = await self.task_delegator.delegate_task(
            task_definition,
            requirements
        )
        
        return {
            "status": "success",
            "task_id": delegation_result["task_id"],
            "assigned_agents": delegation_result["assigned_agents"],
            "estimated_completion": delegation_result.get("estimated_completion")
        }
    
    async def _handle_agent_registration(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle agent registration with the orchestrator."""
        agent_id = content.get("agent_id")
        agent_info = content.get("agent_info", {})
        
        self.managed_agents[agent_id] = {
            "info": agent_info,
            "registered_at": datetime.now().isoformat(),
            "last_heartbeat": datetime.now().isoformat(),
            "status": "active"
        }
        
        self.logger.info(f"Agent {agent_id} registered with orchestrator")
        
        return {
            "status": "success",
            "message": "Agent registered successfully",
            "orchestrator_id": self.agent_id
        }
    
    async def _handle_agent_status_update(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle status updates from managed agents."""
        agent_id = content.get("agent_id")
        status = content.get("status", {})
        
        if agent_id in self.managed_agents:
            self.managed_agents[agent_id]["last_heartbeat"] = datetime.now().isoformat()
            self.managed_agents[agent_id]["status"] = status.get("state", "unknown")
            
            # Check for agent health issues
            if status.get("state") == "error":
                await self._handle_agent_error(agent_id, status)
        
        return {"status": "acknowledged"}
    
    async def _handle_system_query(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle system-wide queries and status requests."""
        query_type = content.get("query_type")
        
        if query_type == "system_status":
            return await self._get_system_status()
        
        elif query_type == "agent_list":
            return await self._get_agent_list()
        
        elif query_type == "workflow_summary":
            return await self._get_workflow_summary()
        
        elif query_type == "performance_metrics":
            return await self._get_performance_metrics()
        
        else:
            return {"status": "error", "message": "Invalid query type"}
    
    async def _handle_emergency_shutdown(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle emergency shutdown requests."""
        reason = content.get("reason", "Emergency shutdown requested")
        
        self.logger.critical(f"Emergency shutdown initiated: {reason}")
        
        # Notify all managed agents
        for agent_id in self.managed_agents:
            await self.send_message(
                agent_id,
                {"reason": reason, "immediate": True},
                "emergency_shutdown"
            )
        
        # Cancel all active workflows
        for workflow_id in list(self.active_workflows.keys()):
            await self.workflow_manager.cancel_workflow(workflow_id)
        
        # Schedule orchestrator shutdown
        asyncio.create_task(self._delayed_shutdown(5.0))
        
        return {"status": "success", "message": "Emergency shutdown initiated"}
    
    async def _handle_agent_error(self, agent_id: str, status: Dict[str, Any]) -> None:
        """Handle error conditions from managed agents."""
        error_info = status.get("error", "Unknown error")
        
        self.logger.error(f"Agent {agent_id} reported error: {error_info}")
        
        # Attempt recovery strategies
        recovery_strategy = self.config.get("error_recovery", "restart")
        
        if recovery_strategy == "restart":
            await self._restart_agent(agent_id)
        elif recovery_strategy == "reassign":
            await self._reassign_agent_tasks(agent_id)
        elif recovery_strategy == "isolate":
            await self._isolate_agent(agent_id)
    
    async def _restart_agent(self, agent_id: str) -> None:
        """Attempt to restart a failed agent."""
        self.logger.info(f"Attempting to restart agent {agent_id}")
        
        await self.send_message(
            agent_id,
            {"action": "restart", "orchestrator_id": self.agent_id},
            "recovery_command"
        )
    
    async def _reassign_agent_tasks(self, agent_id: str) -> None:
        """Reassign tasks from a failed agent to other agents."""
        self.logger.info(f"Reassigning tasks from agent {agent_id}")
        
        # Get active tasks for the agent
        active_tasks = await self.task_delegator.get_agent_tasks(agent_id)
        
        # Reassign each task
        for task in active_tasks:
            await self.task_delegator.reassign_task(task["id"], exclude_agents=[agent_id])
    
    async def _isolate_agent(self, agent_id: str) -> None:
        """Isolate a problematic agent from the system."""
        self.logger.warning(f"Isolating agent {agent_id}")
        
        if agent_id in self.managed_agents:
            self.managed_agents[agent_id]["status"] = "isolated"
            
        # Remove from active task assignments
        await self.task_delegator.remove_agent_from_pool(agent_id)
    
    async def _get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        total_agents = len(self.managed_agents)
        active_agents = sum(
            1 for agent in self.managed_agents.values()
            if agent["status"] == "active"
        )
        
        return {
            "status": "success",
            "system_status": {
                "orchestrator_id": self.agent_id,
                "total_agents": total_agents,
                "active_agents": active_agents,
                "active_workflows": len(self.active_workflows),
                "system_uptime": (datetime.now() - self.start_time).total_seconds(),
                "coordination_strategy": self.coordination_strategy.value
            }
        }
    
    async def _get_agent_list(self) -> Dict[str, Any]:
        """Get list of all managed agents."""
        agent_list = []
        
        for agent_id, agent_data in self.managed_agents.items():
            agent_list.append({
                "agent_id": agent_id,
                "status": agent_data["status"],
                "registered_at": agent_data["registered_at"],
                "last_heartbeat": agent_data["last_heartbeat"]
            })
        
        return {"status": "success", "agents": agent_list}
    
    async def _get_workflow_summary(self) -> Dict[str, Any]:
        """Get summary of all workflows."""
        return {
            "status": "success",
            "workflows": await self.workflow_manager.get_all_workflows_summary()
        }
    
    async def _get_performance_metrics(self) -> Dict[str, Any]:
        """Get system performance metrics."""
        metrics = {
            "orchestrator_metrics": self.get_metrics().dict(),
            "agent_metrics": {},
            "workflow_metrics": await self.workflow_manager.get_performance_metrics(),
            "task_metrics": await self.task_delegator.get_performance_metrics()
        }
        
        # Collect metrics from all agents
        for agent_id in self.managed_agents:
            try:
                response = await self.send_message(
                    agent_id,
                    {"query": "metrics"},
                    "metrics_request"
                )
                if response:
                    metrics["agent_metrics"][agent_id] = response
            except Exception as e:
                self.logger.warning(f"Failed to get metrics from agent {agent_id}: {e}")
        
        return {"status": "success", "metrics": metrics}
    
    async def _delayed_shutdown(self, delay: float) -> None:
        """Shutdown the orchestrator after a delay."""
        await asyncio.sleep(delay)
        await self.shutdown()
    
    async def start_heartbeat_monitoring(self) -> None:
        """Start monitoring agent heartbeats."""
        asyncio.create_task(self._monitor_agent_heartbeats())
    
    async def _monitor_agent_heartbeats(self) -> None:
        """Monitor agent heartbeats and handle timeouts."""
        heartbeat_timeout = self.config.get("heartbeat_timeout", 300)  # 5 minutes
        
        while not self.shutdown_event.is_set():
            try:
                current_time = datetime.now()
                
                for agent_id, agent_data in list(self.managed_agents.items()):
                    last_heartbeat = datetime.fromisoformat(agent_data["last_heartbeat"])
                    time_since_heartbeat = (current_time - last_heartbeat).total_seconds()
                    
                    if time_since_heartbeat > heartbeat_timeout:
                        self.logger.warning(f"Agent {agent_id} heartbeat timeout")
                        await self._handle_agent_timeout(agent_id)
                
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Error in heartbeat monitoring: {e}")
    
    async def _handle_agent_timeout(self, agent_id: str) -> None:
        """Handle agent heartbeat timeout."""
        if agent_id in self.managed_agents:
            self.managed_agents[agent_id]["status"] = "timeout"
            
            # Attempt to recover the agent
            await self._restart_agent(agent_id)
            
            # If recovery fails, reassign tasks
            await asyncio.sleep(30)  # Wait for restart attempt
            
            if self.managed_agents.get(agent_id, {}).get("status") == "timeout":
                await self._reassign_agent_tasks(agent_id)