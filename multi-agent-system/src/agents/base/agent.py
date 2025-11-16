"""
Base Agent class providing core functionality for all agents in the system.
"""
import asyncio
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from ..registry import AgentRegistry
from ...communication.message_bus import MessageBus
from ...memory.short_term import ShortTermMemory
from ...memory.long_term import LongTermMemory
from ...utils.logger import get_logger


class AgentState(Enum):
    INITIALIZING = "initializing"
    IDLE = "idle"
    ACTIVE = "active"
    BUSY = "busy"
    ERROR = "error"
    SHUTDOWN = "shutdown"


class AgentCapability(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class AgentMetrics(BaseModel):
    tasks_completed: int = 0
    tasks_failed: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    uptime_seconds: float = 0
    last_activity: Optional[datetime] = None


class BaseAgent(ABC):
    """
    Base class for all agents in the multi-agent system.
    Provides core functionality including communication, memory, and lifecycle management.
    """
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.name = name or f"{self.__class__.__name__}_{self.agent_id[:8]}"
        self.config = config or {}
        
        self.state = AgentState.INITIALIZING
        self.capabilities: List[AgentCapability] = []
        self.metrics = AgentMetrics()
        
        # Core components
        self.logger = get_logger(f"agent.{self.name}")
        self.message_bus: Optional[MessageBus] = None
        self.short_term_memory: Optional[ShortTermMemory] = None
        self.long_term_memory: Optional[LongTermMemory] = None
        
        # Lifecycle management
        self.start_time = datetime.now()
        self.shutdown_event = asyncio.Event()
        self.task_queue = asyncio.Queue()
        self.active_tasks: Set[str] = set()
        
        # Initialize capabilities
        self._initialize_capabilities()
        
        self.logger.info(f"Agent {self.name} initialized with ID: {self.agent_id}")
    
    @abstractmethod
    def _initialize_capabilities(self) -> None:
        """Initialize agent-specific capabilities."""
        pass
    
    @abstractmethod
    async def process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming messages. Must be implemented by subclasses."""
        pass
    
    async def initialize(self, message_bus: MessageBus) -> None:
        """Initialize the agent with required components."""
        self.message_bus = message_bus
        self.short_term_memory = ShortTermMemory(self.agent_id)
        self.long_term_memory = LongTermMemory(self.agent_id)
        
        # Register with the agent registry
        await AgentRegistry.register_agent(self)
        
        # Subscribe to messages
        await self.message_bus.subscribe(self.agent_id, self._handle_message)
        
        self.state = AgentState.IDLE
        self.logger.info(f"Agent {self.name} initialized successfully")
    
    async def start(self) -> None:
        """Start the agent's main processing loop."""
        self.logger.info(f"Starting agent {self.name}")
        self.state = AgentState.ACTIVE
        
        # Start background tasks
        asyncio.create_task(self._process_task_queue())
        asyncio.create_task(self._update_metrics())
        
        # Wait for shutdown signal
        await self.shutdown_event.wait()
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the agent."""
        self.logger.info(f"Shutting down agent {self.name}")
        self.state = AgentState.SHUTDOWN
        
        # Complete active tasks
        while self.active_tasks:
            await asyncio.sleep(0.1)
        
        # Unregister from registry
        await AgentRegistry.unregister_agent(self.agent_id)
        
        # Cleanup resources
        if self.message_bus:
            await self.message_bus.unsubscribe(self.agent_id)
        
        self.shutdown_event.set()
        self.logger.info(f"Agent {self.name} shutdown complete")
    
    async def send_message(
        self,
        recipient_id: str,
        content: Dict[str, Any],
        message_type: str = "general"
    ) -> None:
        """Send a message to another agent."""
        if not self.message_bus:
            raise RuntimeError("Message bus not initialized")
        
        message = {
            "id": str(uuid.uuid4()),
            "sender_id": self.agent_id,
            "recipient_id": recipient_id,
            "type": message_type,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        await self.message_bus.publish(recipient_id, message)
        self.metrics.messages_sent += 1
        self.logger.debug(f"Sent message to {recipient_id}: {message_type}")
    
    async def broadcast_message(
        self,
        content: Dict[str, Any],
        message_type: str = "broadcast"
    ) -> None:
        """Broadcast a message to all agents."""
        if not self.message_bus:
            raise RuntimeError("Message bus not initialized")
        
        message = {
            "id": str(uuid.uuid4()),
            "sender_id": self.agent_id,
            "recipient_id": "broadcast",
            "type": message_type,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        await self.message_bus.broadcast(message)
        self.metrics.messages_sent += 1
        self.logger.debug(f"Broadcast message: {message_type}")
    
    async def add_task(self, task: Dict[str, Any]) -> str:
        """Add a task to the agent's queue."""
        task_id = str(uuid.uuid4())
        task["id"] = task_id
        task["created_at"] = datetime.now().isoformat()
        
        await self.task_queue.put(task)
        self.logger.debug(f"Added task {task_id} to queue")
        return task_id
    
    def get_capabilities(self) -> List[AgentCapability]:
        """Get the agent's capabilities."""
        return [cap for cap in self.capabilities if cap.enabled]
    
    def get_metrics(self) -> AgentMetrics:
        """Get the agent's current metrics."""
        self.metrics.uptime_seconds = (datetime.now() - self.start_time).total_seconds()
        return self.metrics
    
    def get_status(self) -> Dict[str, Any]:
        """Get the agent's current status."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "state": self.state.value,
            "capabilities": len(self.get_capabilities()),
            "active_tasks": len(self.active_tasks),
            "queue_size": self.task_queue.qsize(),
            "metrics": self.get_metrics().dict()
        }
    
    async def _handle_message(self, message: Dict[str, Any]) -> None:
        """Handle incoming messages."""
        try:
            self.metrics.messages_received += 1
            self.metrics.last_activity = datetime.now()
            
            self.logger.debug(f"Received message: {message.get('type', 'unknown')}")
            
            # Process the message
            response = await self.process_message(message)
            
            # Send response if provided
            if response and message.get("sender_id"):
                await self.send_message(
                    message["sender_id"],
                    response,
                    f"response_{message.get('type', 'general')}"
                )
                
        except Exception as e:
            self.logger.error(f"Error handling message: {e}")
            self.state = AgentState.ERROR
    
    async def _process_task_queue(self) -> None:
        """Process tasks from the queue."""
        while not self.shutdown_event.is_set():
            try:
                # Wait for a task with timeout
                task = await asyncio.wait_for(
                    self.task_queue.get(),
                    timeout=1.0
                )
                
                task_id = task["id"]
                self.active_tasks.add(task_id)
                
                try:
                    await self._execute_task(task)
                    self.metrics.tasks_completed += 1
                    self.logger.debug(f"Completed task {task_id}")
                    
                except Exception as e:
                    self.metrics.tasks_failed += 1
                    self.logger.error(f"Task {task_id} failed: {e}")
                    
                finally:
                    self.active_tasks.discard(task_id)
                    self.task_queue.task_done()
                    
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.error(f"Error in task processing: {e}")
    
    async def _execute_task(self, task: Dict[str, Any]) -> None:
        """Execute a specific task. Override in subclasses."""
        self.logger.info(f"Executing task: {task.get('type', 'unknown')}")
        # Default implementation - subclasses should override
        await asyncio.sleep(0.1)
    
    async def _update_metrics(self) -> None:
        """Periodically update metrics."""
        while not self.shutdown_event.is_set():
            try:
                self.metrics.last_activity = datetime.now()
                await asyncio.sleep(60)  # Update every minute
            except Exception as e:
                self.logger.error(f"Error updating metrics: {e}")