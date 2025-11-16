"""
Agent Registry - Central registry for managing all agents in the system.
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass

from ..utils.logger import get_logger


@dataclass
class AgentInfo:
    """Information about a registered agent."""
    agent_id: str
    name: str
    agent_type: str
    capabilities: List[Dict[str, Any]]
    status: str
    registered_at: datetime
    last_heartbeat: datetime
    metadata: Dict[str, Any]


class AgentRegistry:
    """
    Central registry for managing agent lifecycle and discovery.
    """
    
    _instance: Optional['AgentRegistry'] = None
    _initialized = False
    
    def __new__(cls) -> 'AgentRegistry':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.logger = get_logger("agent_registry")
            self.agents: Dict[str, AgentInfo] = {}
            self.agent_types: Dict[str, Set[str]] = {}
            self.capabilities_index: Dict[str, Set[str]] = {}
            self.lock = asyncio.Lock()
            AgentRegistry._initialized = True
    
    async def initialize(self) -> None:
        """Initialize the agent registry."""
        self.logger.info("Agent registry initialized")
    
    async def register_agent(self, agent) -> None:
        """Register an agent with the registry."""
        async with self.lock:
            agent_info = AgentInfo(
                agent_id=agent.agent_id,
                name=agent.name,
                agent_type=agent.__class__.__name__,
                capabilities=[cap.dict() for cap in agent.get_capabilities()],
                status=agent.state.value,
                registered_at=datetime.now(),
                last_heartbeat=datetime.now(),
                metadata={}
            )
            
            self.agents[agent.agent_id] = agent_info
            
            # Update type index
            agent_type = agent_info.agent_type
            if agent_type not in self.agent_types:
                self.agent_types[agent_type] = set()
            self.agent_types[agent_type].add(agent.agent_id)
            
            # Update capabilities index
            for capability in agent_info.capabilities:
                cap_name = capability.get("name", "")
                if cap_name:
                    if cap_name not in self.capabilities_index:
                        self.capabilities_index[cap_name] = set()
                    self.capabilities_index[cap_name].add(agent.agent_id)
            
            self.logger.info(f"Registered agent: {agent.name} ({agent.agent_id})")
    
    async def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent from the registry."""
        async with self.lock:
            if agent_id in self.agents:
                agent_info = self.agents[agent_id]
                
                # Remove from type index
                agent_type = agent_info.agent_type
                if agent_type in self.agent_types:
                    self.agent_types[agent_type].discard(agent_id)
                    if not self.agent_types[agent_type]:
                        del self.agent_types[agent_type]
                
                # Remove from capabilities index
                for capability in agent_info.capabilities:
                    cap_name = capability.get("name", "")
                    if cap_name in self.capabilities_index:
                        self.capabilities_index[cap_name].discard(agent_id)
                        if not self.capabilities_index[cap_name]:
                            del self.capabilities_index[cap_name]
                
                del self.agents[agent_id]
                self.logger.info(f"Unregistered agent: {agent_info.name} ({agent_id})")
    
    async def get_agent(self, agent_id: str) -> Optional[AgentInfo]:
        """Get agent information by ID."""
        return self.agents.get(agent_id)
    
    async def get_agents_by_type(self, agent_type: str) -> List[AgentInfo]:
        """Get all agents of a specific type."""
        agent_ids = self.agent_types.get(agent_type, set())
        return [self.agents[agent_id] for agent_id in agent_ids if agent_id in self.agents]
    
    async def get_agents_by_capability(self, capability: str) -> List[AgentInfo]:
        """Get all agents with a specific capability."""
        agent_ids = self.capabilities_index.get(capability, set())
        return [self.agents[agent_id] for agent_id in agent_ids if agent_id in self.agents]
    
    async def get_all_agents(self) -> List[AgentInfo]:
        """Get all registered agents."""
        return list(self.agents.values())
    
    async def update_agent_status(self, agent_id: str, status: str) -> None:
        """Update agent status."""
        if agent_id in self.agents:
            self.agents[agent_id].status = status
            self.agents[agent_id].last_heartbeat = datetime.now()
    
    async def find_agents(self, criteria: Dict[str, Any]) -> List[AgentInfo]:
        """Find agents matching specific criteria."""
        matching_agents = []
        
        for agent_info in self.agents.values():
            matches = True
            
            # Check type
            if "type" in criteria and agent_info.agent_type != criteria["type"]:
                matches = False
            
            # Check status
            if "status" in criteria and agent_info.status != criteria["status"]:
                matches = False
            
            # Check capabilities
            if "capabilities" in criteria:
                required_caps = set(criteria["capabilities"])
                agent_caps = {cap["name"] for cap in agent_info.capabilities}
                if not required_caps.issubset(agent_caps):
                    matches = False
            
            if matches:
                matching_agents.append(agent_info)
        
        return matching_agents
    
    async def get_registry_stats(self) -> Dict[str, Any]:
        """Get registry statistics."""
        total_agents = len(self.agents)
        active_agents = sum(1 for agent in self.agents.values() if agent.status == "active")
        
        type_counts = {}
        for agent_type, agent_ids in self.agent_types.items():
            type_counts[agent_type] = len(agent_ids)
        
        capability_counts = {}
        for capability, agent_ids in self.capabilities_index.items():
            capability_counts[capability] = len(agent_ids)
        
        return {
            "total_agents": total_agents,
            "active_agents": active_agents,
            "agent_types": type_counts,
            "capabilities": capability_counts,
            "registry_size": len(self.agents)
        }
    
    async def shutdown(self) -> None:
        """Shutdown the registry."""
        async with self.lock:
            self.agents.clear()
            self.agent_types.clear()
            self.capabilities_index.clear()
        
        self.logger.info("Agent registry shutdown complete")