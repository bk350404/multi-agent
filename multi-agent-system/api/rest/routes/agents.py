"""
Agent management API routes.
"""
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from datetime import datetime

from ..app import get_system
from ....src.main import MultiAgentSystem
from ....src.utils.logger import get_logger

router = APIRouter()
logger = get_logger("api.routes.agents")


class AgentInfo(BaseModel):
    """Agent information model."""
    agent_id: str
    name: str
    type: str
    status: str
    capabilities: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    created_at: str


class AgentCreateRequest(BaseModel):
    """Request model for creating agents."""
    agent_type: str = Field(..., description="Type of agent to create")
    name: Optional[str] = Field(None, description="Agent name")
    config: Dict[str, Any] = Field(default_factory=dict, description="Agent configuration")


class MessageRequest(BaseModel):
    """Request model for sending messages to agents."""
    recipient_id: str = Field(..., description="Recipient agent ID")
    message_type: str = Field(..., description="Message type")
    content: Dict[str, Any] = Field(..., description="Message content")


@router.get("/", response_model=List[AgentInfo])
async def list_agents(
    status: Optional[str] = Query(None, description="Filter by agent status"),
    agent_type: Optional[str] = Query(None, description="Filter by agent type"),
    system: MultiAgentSystem = Depends(get_system)
):
    """List all agents in the system."""
    try:
        # Get system status
        system_status = system.get_system_status()
        
        agents = []
        
        # Add orchestrator
        if "orchestrator" in system_status:
            orchestrator_info = system_status["orchestrator"]
            agents.append(AgentInfo(
                agent_id=orchestrator_info.get("agent_id", "orchestrator"),
                name="Orchestrator",
                type="orchestrator",
                status=orchestrator_info.get("state", "unknown"),
                capabilities=[],
                metrics=orchestrator_info.get("metrics", {}),
                created_at=datetime.now().isoformat()
            ))
        
        # Add specialized agents
        for agent_name, agent_info in system_status.get("agents", {}).items():
            if status and agent_info.get("state") != status:
                continue
            if agent_type and agent_name != agent_type:
                continue
                
            agents.append(AgentInfo(
                agent_id=agent_info.get("agent_id", agent_name),
                name=agent_name.title(),
                type=agent_name,
                status=agent_info.get("state", "unknown"),
                capabilities=[],
                metrics=agent_info.get("metrics", {}),
                created_at=datetime.now().isoformat()
            ))
        
        return agents
        
    except Exception as e:
        logger.error(f"Failed to list agents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{agent_id}")
async def get_agent(
    agent_id: str,
    system: MultiAgentSystem = Depends(get_system)
):
    """Get detailed information about a specific agent."""
    try:
        # This would typically query the agent registry
        # For now, return basic info from system status
        system_status = system.get_system_status()
        
        # Check orchestrator
        if agent_id == "orchestrator" or agent_id == system_status.get("orchestrator", {}).get("agent_id"):
            orchestrator_info = system_status.get("orchestrator", {})
            return {
                "agent_id": agent_id,
                "name": "Orchestrator",
                "type": "orchestrator",
                "status": orchestrator_info.get("state", "unknown"),
                "capabilities": [],
                "metrics": orchestrator_info.get("metrics", {}),
                "uptime": orchestrator_info.get("uptime_seconds", 0),
                "last_activity": datetime.now().isoformat()
            }
        
        # Check specialized agents
        for agent_name, agent_info in system_status.get("agents", {}).items():
            if agent_info.get("agent_id") == agent_id or agent_name == agent_id:
                return {
                    "agent_id": agent_id,
                    "name": agent_name.title(),
                    "type": agent_name,
                    "status": agent_info.get("state", "unknown"),
                    "capabilities": [],
                    "metrics": agent_info.get("metrics", {}),
                    "uptime": agent_info.get("uptime_seconds", 0),
                    "last_activity": datetime.now().isoformat()
                }
        
        raise HTTPException(status_code=404, detail="Agent not found")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get agent {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{agent_id}/messages")
async def send_message_to_agent(
    agent_id: str,
    message: MessageRequest,
    system: MultiAgentSystem = Depends(get_system)
):
    """Send a message to a specific agent."""
    try:
        # This would typically use the message bus
        # For now, return a success response
        
        result = {
            "message_id": f"msg_{int(datetime.now().timestamp())}",
            "sender": "api",
            "recipient": agent_id,
            "message_type": message.message_type,
            "status": "sent",
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Message sent to agent {agent_id}: {message.message_type}")
        return result
        
    except Exception as e:
        logger.error(f"Failed to send message to agent {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{agent_id}/status")
async def get_agent_status(
    agent_id: str,
    system: MultiAgentSystem = Depends(get_system)
):
    """Get current status of a specific agent."""
    try:
        # Get agent status from system
        system_status = system.get_system_status()
        
        # Find agent in system status
        agent_status = None
        
        if agent_id == "orchestrator":
            agent_status = system_status.get("orchestrator", {})
        else:
            for agent_name, agent_info in system_status.get("agents", {}).items():
                if agent_info.get("agent_id") == agent_id or agent_name == agent_id:
                    agent_status = agent_info
                    break
        
        if not agent_status:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        return {
            "agent_id": agent_id,
            "status": agent_status.get("state", "unknown"),
            "metrics": agent_status.get("metrics", {}),
            "last_update": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get agent status {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{agent_id}/capabilities")
async def get_agent_capabilities(
    agent_id: str,
    system: MultiAgentSystem = Depends(get_system)
):
    """Get capabilities of a specific agent."""
    try:
        # This would typically query the agent directly
        # For now, return mock capabilities based on agent type
        
        capabilities = {
            "orchestrator": [
                {"name": "workflow_management", "description": "Manage complex workflows"},
                {"name": "task_delegation", "description": "Delegate tasks to agents"},
                {"name": "system_monitoring", "description": "Monitor system health"}
            ],
            "researcher": [
                {"name": "web_research", "description": "Search and analyze web content"},
                {"name": "data_synthesis", "description": "Synthesize research findings"},
                {"name": "fact_verification", "description": "Verify facts and claims"}
            ],
            "analyzer": [
                {"name": "statistical_analysis", "description": "Perform statistical analysis"},
                {"name": "trend_analysis", "description": "Analyze trends and patterns"},
                {"name": "data_visualization", "description": "Create data visualizations"}
            ],
            "executor": [
                {"name": "code_execution", "description": "Execute code in various languages"},
                {"name": "file_operations", "description": "Perform file system operations"},
                {"name": "api_calls", "description": "Make HTTP API requests"}
            ]
        }
        
        # Determine agent type
        agent_type = "unknown"
        system_status = system.get_system_status()
        
        if agent_id == "orchestrator":
            agent_type = "orchestrator"
        else:
            for agent_name in system_status.get("agents", {}):
                if agent_name in agent_id.lower():
                    agent_type = agent_name
                    break
        
        return {
            "agent_id": agent_id,
            "capabilities": capabilities.get(agent_type, []),
            "total_capabilities": len(capabilities.get(agent_type, []))
        }
        
    except Exception as e:
        logger.error(f"Failed to get agent capabilities {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{agent_id}/restart")
async def restart_agent(
    agent_id: str,
    system: MultiAgentSystem = Depends(get_system)
):
    """Restart a specific agent."""
    try:
        # This would typically restart the agent
        # For now, return a success response
        
        result = {
            "agent_id": agent_id,
            "action": "restart",
            "status": "initiated",
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Restart initiated for agent {agent_id}")
        return result
        
    except Exception as e:
        logger.error(f"Failed to restart agent {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{agent_id}/metrics")
async def get_agent_metrics(
    agent_id: str,
    system: MultiAgentSystem = Depends(get_system)
):
    """Get performance metrics for a specific agent."""
    try:
        system_status = system.get_system_status()
        
        # Find agent metrics
        metrics = {}
        
        if agent_id == "orchestrator":
            metrics = system_status.get("orchestrator", {}).get("metrics", {})
        else:
            for agent_name, agent_info in system_status.get("agents", {}).items():
                if agent_info.get("agent_id") == agent_id or agent_name == agent_id:
                    metrics = agent_info.get("metrics", {})
                    break
        
        return {
            "agent_id": agent_id,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get agent metrics {agent_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))