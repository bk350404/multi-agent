"""
Message Bus - Central communication hub for the multi-agent system.
"""
import asyncio
import json
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum

from pydantic import BaseModel

# Import channels dynamically to avoid circular imports
from .protocols.fipa_acl import FIPAACLProtocol
from .serialization import MessageSerializer
from ..utils.logger import get_logger


class ChannelType(Enum):
    REDIS = "redis"
    RABBITMQ = "rabbitmq"
    KAFKA = "kafka"
    MEMORY = "memory"


class MessagePriority(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


class Message(BaseModel):
    id: str
    sender_id: str
    recipient_id: str
    type: str
    content: Dict[str, Any]
    timestamp: str
    priority: MessagePriority = MessagePriority.NORMAL
    ttl: Optional[int] = None  # Time to live in seconds
    correlation_id: Optional[str] = None
    reply_to: Optional[str] = None


class MessageChannel(ABC):
    """Abstract base class for message channels."""
    
    @abstractmethod
    async def connect(self) -> None:
        """Connect to the message channel."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the message channel."""
        pass
    
    @abstractmethod
    async def publish(self, topic: str, message: Dict[str, Any]) -> None:
        """Publish a message to a topic."""
        pass
    
    @abstractmethod
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to a topic with a callback."""
        pass
    
    @abstractmethod
    async def unsubscribe(self, topic: str) -> None:
        """Unsubscribe from a topic."""
        pass


class MemoryChannel(MessageChannel):
    """In-memory message channel for testing and development."""
    
    def __init__(self):
        self.subscribers: Dict[str, List[Callable]] = {}
        self.connected = False
        self.logger = get_logger("message_bus.memory_channel")
    
    async def connect(self) -> None:
        """Connect to the memory channel."""
        self.connected = True
        self.logger.info("Memory channel connected")
    
    async def disconnect(self) -> None:
        """Disconnect from the memory channel."""
        self.connected = False
        self.subscribers.clear()
        self.logger.info("Memory channel disconnected")
    
    async def publish(self, topic: str, message: Dict[str, Any]) -> None:
        """Publish a message to a topic."""
        if not self.connected:
            raise RuntimeError("Channel not connected")
        
        if topic in self.subscribers:
            for callback in self.subscribers[topic]:
                try:
                    await callback(message)
                except Exception as e:
                    self.logger.error(f"Error in subscriber callback: {e}")
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to a topic with a callback."""
        if not self.connected:
            raise RuntimeError("Channel not connected")
        
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        
        self.subscribers[topic].append(callback)
        self.logger.debug(f"Subscribed to topic: {topic}")
    
    async def unsubscribe(self, topic: str) -> None:
        """Unsubscribe from a topic."""
        if topic in self.subscribers:
            del self.subscribers[topic]
            self.logger.debug(f"Unsubscribed from topic: {topic}")


class MessageBus:
    """
    Central message bus for agent communication.
    Supports multiple channels and protocols.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("message_bus")
        
        # Message handling
        self.channels: Dict[ChannelType, MessageChannel] = {}
        self.active_channel: Optional[MessageChannel] = None
        self.protocol = FIPAACLProtocol()
        self.serializer = MessageSerializer()
        
        # Subscriptions and routing
        self.subscriptions: Dict[str, List[Callable]] = {}
        self.message_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Message tracking
        self.message_history: List[Message] = []
        self.max_history_size = self.config.get("max_history_size", 1000)
        
        # Performance metrics
        self.metrics = {
            "messages_sent": 0,
            "messages_received": 0,
            "messages_failed": 0,
            "average_latency": 0.0
        }
        
        self.logger.info("Message bus initialized")
    
    async def initialize(self, channel_type: ChannelType = ChannelType.MEMORY) -> None:
        """Initialize the message bus with a specific channel."""
        try:
            # Create and connect to the specified channel
            if channel_type == ChannelType.MEMORY:
                self.active_channel = MemoryChannel()
            elif channel_type == ChannelType.REDIS:
                from .channels.redis import RedisChannel
                self.active_channel = RedisChannel(self.config.get("redis", {}))
            elif channel_type == ChannelType.RABBITMQ:
                from .channels.rabbitmq import RabbitMQChannel
                self.active_channel = RabbitMQChannel(self.config.get("rabbitmq", {}))
            elif channel_type == ChannelType.KAFKA:
                from .channels.kafka import KafkaChannel
                self.active_channel = KafkaChannel(self.config.get("kafka", {}))
            else:
                raise ValueError(f"Unsupported channel type: {channel_type}")
            
            await self.active_channel.connect()
            self.channels[channel_type] = self.active_channel
            
            # Start message processing
            self.processing_task = asyncio.create_task(self._process_messages())
            
            self.logger.info(f"Message bus initialized with {channel_type.value} channel")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize message bus: {e}")
            raise
    
    async def shutdown(self) -> None:
        """Shutdown the message bus."""
        try:
            # Stop message processing
            if self.processing_task:
                self.processing_task.cancel()
                try:
                    await self.processing_task
                except asyncio.CancelledError:
                    pass
            
            # Disconnect all channels
            for channel in self.channels.values():
                await channel.disconnect()
            
            self.channels.clear()
            self.active_channel = None
            
            self.logger.info("Message bus shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during message bus shutdown: {e}")
    
    async def publish(self, recipient_id: str, message: Dict[str, Any]) -> None:
        """Publish a message to a specific recipient."""
        if not self.active_channel:
            raise RuntimeError("Message bus not initialized")
        
        try:
            # Create message object
            msg = Message(
                id=message.get("id", ""),
                sender_id=message.get("sender_id", ""),
                recipient_id=recipient_id,
                type=message.get("type", "general"),
                content=message.get("content", {}),
                timestamp=message.get("timestamp", datetime.now().isoformat()),
                priority=MessagePriority(message.get("priority", MessagePriority.NORMAL.value))
            )
            
            # Serialize message
            serialized_message = self.serializer.serialize(msg.dict())
            
            # Publish to channel
            await self.active_channel.publish(recipient_id, serialized_message)
            
            # Update metrics and history
            self.metrics["messages_sent"] += 1
            self._add_to_history(msg)
            
            self.logger.debug(f"Published message to {recipient_id}: {msg.type}")
            
        except Exception as e:
            self.metrics["messages_failed"] += 1
            self.logger.error(f"Failed to publish message: {e}")
            raise
    
    async def broadcast(self, message: Dict[str, Any]) -> None:
        """Broadcast a message to all subscribers."""
        if not self.active_channel:
            raise RuntimeError("Message bus not initialized")
        
        try:
            # Broadcast to all subscribed topics
            for topic in self.subscriptions.keys():
                await self.publish(topic, message)
            
            self.logger.debug(f"Broadcast message: {message.get('type', 'unknown')}")
            
        except Exception as e:
            self.logger.error(f"Failed to broadcast message: {e}")
            raise
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to messages for a specific topic."""
        if not self.active_channel:
            raise RuntimeError("Message bus not initialized")
        
        try:
            # Add to local subscriptions
            if topic not in self.subscriptions:
                self.subscriptions[topic] = []
                # Subscribe to the channel
                await self.active_channel.subscribe(topic, self._handle_message)
            
            self.subscriptions[topic].append(callback)
            
            self.logger.debug(f"Subscribed to topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to subscribe to topic {topic}: {e}")
            raise
    
    async def unsubscribe(self, topic: str) -> None:
        """Unsubscribe from a topic."""
        if not self.active_channel:
            return
        
        try:
            if topic in self.subscriptions:
                del self.subscriptions[topic]
                await self.active_channel.unsubscribe(topic)
                
                self.logger.debug(f"Unsubscribed from topic: {topic}")
                
        except Exception as e:
            self.logger.error(f"Failed to unsubscribe from topic {topic}: {e}")
    
    async def _handle_message(self, raw_message: Dict[str, Any]) -> None:
        """Handle incoming messages from the channel."""
        try:
            # Deserialize message
            message_data = self.serializer.deserialize(raw_message)
            message = Message(**message_data)
            
            # Add to processing queue
            await self.message_queue.put(message)
            
            self.metrics["messages_received"] += 1
            
        except Exception as e:
            self.metrics["messages_failed"] += 1
            self.logger.error(f"Error handling message: {e}")
    
    async def _process_messages(self) -> None:
        """Process messages from the queue."""
        while True:
            try:
                # Get message from queue
                message = await self.message_queue.get()
                
                # Route message to subscribers
                topic = message.recipient_id
                if topic in self.subscriptions:
                    for callback in self.subscriptions[topic]:
                        try:
                            await callback(message.dict())
                        except Exception as e:
                            self.logger.error(f"Error in message callback: {e}")
                
                # Add to history
                self._add_to_history(message)
                
                # Mark task as done
                self.message_queue.task_done()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error processing message: {e}")
    
    def _add_to_history(self, message: Message) -> None:
        """Add message to history with size limit."""
        self.message_history.append(message)
        
        # Maintain history size limit
        if len(self.message_history) > self.max_history_size:
            self.message_history = self.message_history[-self.max_history_size:]
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get message bus metrics."""
        return {
            "messages_sent": self.metrics["messages_sent"],
            "messages_received": self.metrics["messages_received"],
            "messages_failed": self.metrics["messages_failed"],
            "active_subscriptions": len(self.subscriptions),
            "queue_size": self.message_queue.qsize(),
            "history_size": len(self.message_history),
            "channel_type": type(self.active_channel).__name__ if self.active_channel else None
        }
    
    def get_message_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get message history."""
        history = self.message_history
        if limit:
            history = history[-limit:]
        
        return [msg.dict() for msg in history]
    
    async def send_request_response(
        self,
        recipient_id: str,
        request: Dict[str, Any],
        timeout: float = 30.0
    ) -> Optional[Dict[str, Any]]:
        """Send a request and wait for a response."""
        import uuid
        
        correlation_id = str(uuid.uuid4())
        response_topic = f"response_{correlation_id}"
        response_received = asyncio.Event()
        response_data = None
        
        async def response_handler(message: Dict[str, Any]) -> None:
            nonlocal response_data
            if message.get("correlation_id") == correlation_id:
                response_data = message
                response_received.set()
        
        try:
            # Subscribe to response topic
            await self.subscribe(response_topic, response_handler)
            
            # Send request with correlation ID and reply-to
            request_message = {
                **request,
                "correlation_id": correlation_id,
                "reply_to": response_topic
            }
            
            await self.publish(recipient_id, request_message)
            
            # Wait for response
            await asyncio.wait_for(response_received.wait(), timeout=timeout)
            
            return response_data
            
        except asyncio.TimeoutError:
            self.logger.warning(f"Request to {recipient_id} timed out")
            return None
        
        finally:
            # Cleanup
            await self.unsubscribe(response_topic)