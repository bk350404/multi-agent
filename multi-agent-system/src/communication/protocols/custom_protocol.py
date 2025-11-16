"""
Custom Protocol - Advanced multi-agent communication protocol with enhanced features.
"""
import asyncio
import json
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Callable
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class MessageType(Enum):
    """Types of messages in the custom protocol."""
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"
    BROADCAST = "broadcast"
    MULTICAST = "multicast"
    HEARTBEAT = "heartbeat"
    ACK = "ack"
    NACK = "nack"
    ERROR = "error"


class MessagePriority(Enum):
    """Message priority levels."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4
    CRITICAL = 5


class DeliveryMode(Enum):
    """Message delivery modes."""
    BEST_EFFORT = "best_effort"
    AT_LEAST_ONCE = "at_least_once"
    EXACTLY_ONCE = "exactly_once"
    ORDERED = "ordered"


@dataclass
class MessageHeader:
    """Message header with metadata."""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: Optional[str] = None
    sender_id: str = ""
    recipient_id: str = ""
    message_type: MessageType = MessageType.REQUEST
    priority: MessagePriority = MessagePriority.NORMAL
    delivery_mode: DeliveryMode = DeliveryMode.BEST_EFFORT
    timestamp: datetime = field(default_factory=datetime.now)
    ttl: Optional[int] = None  # Time to live in seconds
    reply_to: Optional[str] = None
    correlation_id: Optional[str] = None
    sequence_number: Optional[int] = None
    retry_count: int = 0
    max_retries: int = 3
    timeout: Optional[int] = None
    encryption: bool = False
    compression: bool = False
    routing_path: List[str] = field(default_factory=list)
    custom_headers: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MessageBody:
    """Message body with content and metadata."""
    content: Any = None
    content_type: str = "application/json"
    content_encoding: str = "utf-8"
    content_length: Optional[int] = None
    checksum: Optional[str] = None
    attachments: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class CustomMessage:
    """Complete custom protocol message."""
    header: MessageHeader
    body: MessageBody
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary."""
        return {
            "header": {
                "message_id": self.header.message_id,
                "conversation_id": self.header.conversation_id,
                "sender_id": self.header.sender_id,
                "recipient_id": self.header.recipient_id,
                "message_type": self.header.message_type.value,
                "priority": self.header.priority.value,
                "delivery_mode": self.header.delivery_mode.value,
                "timestamp": self.header.timestamp.isoformat(),
                "ttl": self.header.ttl,
                "reply_to": self.header.reply_to,
                "correlation_id": self.header.correlation_id,
                "sequence_number": self.header.sequence_number,
                "retry_count": self.header.retry_count,
                "max_retries": self.header.max_retries,
                "timeout": self.header.timeout,
                "encryption": self.header.encryption,
                "compression": self.header.compression,
                "routing_path": self.header.routing_path,
                "custom_headers": self.header.custom_headers
            },
            "body": {
                "content": self.body.content,
                "content_type": self.body.content_type,
                "content_encoding": self.body.content_encoding,
                "content_length": self.body.content_length,
                "checksum": self.body.checksum,
                "attachments": self.body.attachments
            }
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CustomMessage':
        """Create message from dictionary."""
        header_data = data.get("header", {})
        body_data = data.get("body", {})
        
        header = MessageHeader(
            message_id=header_data.get("message_id", str(uuid.uuid4())),
            conversation_id=header_data.get("conversation_id"),
            sender_id=header_data.get("sender_id", ""),
            recipient_id=header_data.get("recipient_id", ""),
            message_type=MessageType(header_data.get("message_type", "request")),
            priority=MessagePriority(header_data.get("priority", 2)),
            delivery_mode=DeliveryMode(header_data.get("delivery_mode", "best_effort")),
            timestamp=datetime.fromisoformat(header_data.get("timestamp", datetime.now().isoformat())),
            ttl=header_data.get("ttl"),
            reply_to=header_data.get("reply_to"),
            correlation_id=header_data.get("correlation_id"),
            sequence_number=header_data.get("sequence_number"),
            retry_count=header_data.get("retry_count", 0),
            max_retries=header_data.get("max_retries", 3),
            timeout=header_data.get("timeout"),
            encryption=header_data.get("encryption", False),
            compression=header_data.get("compression", False),
            routing_path=header_data.get("routing_path", []),
            custom_headers=header_data.get("custom_headers", {})
        )
        
        body = MessageBody(
            content=body_data.get("content"),
            content_type=body_data.get("content_type", "application/json"),
            content_encoding=body_data.get("content_encoding", "utf-8"),
            content_length=body_data.get("content_length"),
            checksum=body_data.get("checksum"),
            attachments=body_data.get("attachments", [])
        )
        
        return cls(header=header, body=body)


class ConversationManager:
    """Manages conversations between agents."""
    
    def __init__(self):
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.logger = get_logger("conversation_manager")
    
    def start_conversation(
        self,
        initiator_id: str,
        participant_ids: List[str],
        topic: str = "",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Start a new conversation."""
        conversation_id = str(uuid.uuid4())
        
        self.conversations[conversation_id] = {
            "id": conversation_id,
            "initiator_id": initiator_id,
            "participant_ids": set(participant_ids + [initiator_id]),
            "topic": topic,
            "metadata": metadata or {},
            "messages": [],
            "started_at": datetime.now(),
            "last_activity": datetime.now(),
            "status": "active"
        }
        
        self.logger.debug(f"Started conversation {conversation_id} with {len(participant_ids)} participants")
        return conversation_id
    
    def add_message(self, conversation_id: str, message: CustomMessage) -> bool:
        """Add a message to a conversation."""
        if conversation_id not in self.conversations:
            return False
        
        conversation = self.conversations[conversation_id]
        conversation["messages"].append(message)
        conversation["last_activity"] = datetime.now()
        
        return True
    
    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Get conversation details."""
        return self.conversations.get(conversation_id)
    
    def end_conversation(self, conversation_id: str) -> bool:
        """End a conversation."""
        if conversation_id not in self.conversations:
            return False
        
        self.conversations[conversation_id]["status"] = "ended"
        self.conversations[conversation_id]["ended_at"] = datetime.now()
        
        self.logger.debug(f"Ended conversation {conversation_id}")
        return True
    
    def cleanup_old_conversations(self, max_age_hours: int = 24) -> int:
        """Clean up old conversations."""
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        
        conversations_to_remove = []
        for conv_id, conversation in self.conversations.items():
            if conversation["last_activity"] < cutoff_time:
                conversations_to_remove.append(conv_id)
        
        for conv_id in conversations_to_remove:
            del self.conversations[conv_id]
        
        return len(conversations_to_remove)


class MessageRouter:
    """Routes messages based on various strategies."""
    
    def __init__(self):
        self.routing_table: Dict[str, str] = {}  # agent_id -> route
        self.routing_strategies: Dict[str, Callable] = {}
        self.logger = get_logger("message_router")
    
    def add_route(self, agent_id: str, route: str) -> None:
        """Add a routing entry."""
        self.routing_table[agent_id] = route
        self.logger.debug(f"Added route for {agent_id}: {route}")
    
    def remove_route(self, agent_id: str) -> bool:
        """Remove a routing entry."""
        if agent_id in self.routing_table:
            del self.routing_table[agent_id]
            self.logger.debug(f"Removed route for {agent_id}")
            return True
        return False
    
    def route_message(self, message: CustomMessage) -> Optional[str]:
        """Route a message to its destination."""
        recipient_id = message.header.recipient_id
        
        # Direct routing
        if recipient_id in self.routing_table:
            route = self.routing_table[recipient_id]
            message.header.routing_path.append(route)
            return route
        
        # Broadcast routing
        if message.header.message_type == MessageType.BROADCAST:
            return "broadcast"
        
        # Multicast routing
        if message.header.message_type == MessageType.MULTICAST:
            return "multicast"
        
        self.logger.warning(f"No route found for recipient {recipient_id}")
        return None
    
    def add_routing_strategy(self, name: str, strategy: Callable) -> None:
        """Add a custom routing strategy."""
        self.routing_strategies[name] = strategy
        self.logger.debug(f"Added routing strategy: {name}")


class MessageQueue:
    """Priority-based message queue with delivery guarantees."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.queues: Dict[MessagePriority, asyncio.Queue] = {
            priority: asyncio.Queue(maxsize=max_size // len(MessagePriority))
            for priority in MessagePriority
        }
        self.pending_acks: Dict[str, CustomMessage] = {}
        self.retry_queue: asyncio.Queue = asyncio.Queue()
        self.logger = get_logger("message_queue")
    
    async def enqueue(self, message: CustomMessage) -> bool:
        """Enqueue a message based on priority."""
        try:
            priority = message.header.priority
            await self.queues[priority].put(message)
            
            # Store for acknowledgment if required
            if message.header.delivery_mode in [DeliveryMode.AT_LEAST_ONCE, DeliveryMode.EXACTLY_ONCE]:
                self.pending_acks[message.header.message_id] = message
            
            return True
            
        except asyncio.QueueFull:
            self.logger.warning(f"Queue full for priority {message.header.priority}")
            return False
    
    async def dequeue(self) -> Optional[CustomMessage]:
        """Dequeue the highest priority message."""
        # Check priorities from highest to lowest
        for priority in sorted(MessagePriority, key=lambda p: p.value, reverse=True):
            try:
                message = self.queues[priority].get_nowait()
                return message
            except asyncio.QueueEmpty:
                continue
        
        return None
    
    async def acknowledge(self, message_id: str) -> bool:
        """Acknowledge message delivery."""
        if message_id in self.pending_acks:
            del self.pending_acks[message_id]
            self.logger.debug(f"Acknowledged message {message_id}")
            return True
        return False
    
    async def retry_message(self, message: CustomMessage) -> bool:
        """Retry a failed message."""
        if message.header.retry_count < message.header.max_retries:
            message.header.retry_count += 1
            await self.retry_queue.put(message)
            self.logger.debug(f"Retrying message {message.header.message_id} (attempt {message.header.retry_count})")
            return True
        else:
            self.logger.warning(f"Message {message.header.message_id} exceeded max retries")
            return False
    
    def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics."""
        return {
            "queue_sizes": {
                priority.name: queue.qsize()
                for priority, queue in self.queues.items()
            },
            "pending_acks": len(self.pending_acks),
            "retry_queue_size": self.retry_queue.qsize(),
            "total_queued": sum(queue.qsize() for queue in self.queues.values())
        }


class CustomProtocol:
    """
    Advanced custom protocol for multi-agent communication.
    Provides enhanced features beyond standard protocols.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"custom_protocol.{agent_id}")
        
        # Protocol components
        self.conversation_manager = ConversationManager()
        self.message_router = MessageRouter()
        self.message_queue = MessageQueue(self.config.get("queue_size", 10000))
        
        # Message handlers
        self.message_handlers: Dict[MessageType, List[Callable]] = {}
        self.middleware: List[Callable] = []
        
        # Protocol state
        self.sequence_numbers: Dict[str, int] = {}  # Per-recipient sequence numbers
        self.message_cache: Dict[str, CustomMessage] = {}  # For duplicate detection
        self.active_requests: Dict[str, Dict[str, Any]] = {}  # Pending requests
        
        # Statistics
        self.stats = {
            "messages_sent": 0,
            "messages_received": 0,
            "messages_failed": 0,
            "conversations_started": 0,
            "average_response_time": 0.0
        }
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        self.logger.info(f"Custom protocol initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the protocol."""
        # Start background tasks
        self.background_tasks.add(asyncio.create_task(self._message_processor()))
        self.background_tasks.add(asyncio.create_task(self._retry_processor()))
        self.background_tasks.add(asyncio.create_task(self._cleanup_processor()))
        
        self.logger.info("Custom protocol initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the protocol."""
        # Cancel background tasks
        for task in self.background_tasks:
            task.cancel()
        
        # Wait for tasks to complete
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info("Custom protocol shutdown")
    
    def add_message_handler(self, message_type: MessageType, handler: Callable) -> None:
        """Add a message handler for a specific message type."""
        if message_type not in self.message_handlers:
            self.message_handlers[message_type] = []
        
        self.message_handlers[message_type].append(handler)
        self.logger.debug(f"Added handler for {message_type.value}")
    
    def add_middleware(self, middleware: Callable) -> None:
        """Add middleware for message processing."""
        self.middleware.append(middleware)
        self.logger.debug("Added middleware")
    
    async def send_message(
        self,
        recipient_id: str,
        content: Any,
        message_type: MessageType = MessageType.REQUEST,
        priority: MessagePriority = MessagePriority.NORMAL,
        delivery_mode: DeliveryMode = DeliveryMode.BEST_EFFORT,
        conversation_id: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs
    ) -> CustomMessage:
        """Send a message using the custom protocol."""
        
        # Create message header
        header = MessageHeader(
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            message_type=message_type,
            priority=priority,
            delivery_mode=delivery_mode,
            conversation_id=conversation_id,
            timeout=timeout,
            sequence_number=self._get_next_sequence_number(recipient_id),
            **kwargs
        )
        
        # Create message body
        body = MessageBody(content=content)
        
        # Create complete message
        message = CustomMessage(header=header, body=body)
        
        # Apply middleware
        for middleware in self.middleware:
            message = await middleware(message, "outbound")
        
        # Route and queue message
        route = self.message_router.route_message(message)
        if route:
            await self.message_queue.enqueue(message)
            
            # Track request if expecting response
            if message_type == MessageType.REQUEST:
                self.active_requests[message.header.message_id] = {
                    "message": message,
                    "sent_at": datetime.now(),
                    "timeout": timeout
                }
            
            self.stats["messages_sent"] += 1
            self.logger.debug(f"Sent message {message.header.message_id} to {recipient_id}")
            
        else:
            self.stats["messages_failed"] += 1
            self.logger.error(f"Failed to route message to {recipient_id}")
        
        return message
    
    async def send_request(
        self,
        recipient_id: str,
        content: Any,
        timeout: int = 30,
        **kwargs
    ) -> Optional[CustomMessage]:
        """Send a request and wait for response."""
        
        # Send request
        request = await self.send_message(
            recipient_id=recipient_id,
            content=content,
            message_type=MessageType.REQUEST,
            timeout=timeout,
            **kwargs
        )
        
        # Wait for response
        try:
            response = await asyncio.wait_for(
                self._wait_for_response(request.header.message_id),
                timeout=timeout
            )
            
            # Calculate response time
            if request.header.message_id in self.active_requests:
                sent_at = self.active_requests[request.header.message_id]["sent_at"]
                response_time = (datetime.now() - sent_at).total_seconds()
                self._update_average_response_time(response_time)
                
                del self.active_requests[request.header.message_id]
            
            return response
            
        except asyncio.TimeoutError:
            self.logger.warning(f"Request {request.header.message_id} timed out")
            if request.header.message_id in self.active_requests:
                del self.active_requests[request.header.message_id]
            return None
    
    async def send_response(
        self,
        request_message: CustomMessage,
        content: Any,
        **kwargs
    ) -> CustomMessage:
        """Send a response to a request."""
        
        response = await self.send_message(
            recipient_id=request_message.header.sender_id,
            content=content,
            message_type=MessageType.RESPONSE,
            conversation_id=request_message.header.conversation_id,
            correlation_id=request_message.header.message_id,
            **kwargs
        )
        
        return response
    
    async def broadcast_message(
        self,
        content: Any,
        priority: MessagePriority = MessagePriority.NORMAL,
        **kwargs
    ) -> CustomMessage:
        """Broadcast a message to all agents."""
        
        message = await self.send_message(
            recipient_id="*",
            content=content,
            message_type=MessageType.BROADCAST,
            priority=priority,
            **kwargs
        )
        
        return message
    
    async def start_conversation(
        self,
        participant_ids: List[str],
        topic: str = "",
        initial_message: Optional[Any] = None
    ) -> str:
        """Start a new conversation."""
        
        conversation_id = self.conversation_manager.start_conversation(
            initiator_id=self.agent_id,
            participant_ids=participant_ids,
            topic=topic
        )
        
        # Send initial message if provided
        if initial_message:
            for participant_id in participant_ids:
                await self.send_message(
                    recipient_id=participant_id,
                    content=initial_message,
                    message_type=MessageType.NOTIFICATION,
                    conversation_id=conversation_id
                )
        
        self.stats["conversations_started"] += 1
        return conversation_id
    
    async def receive_message(self, raw_message: Dict[str, Any]) -> None:
        """Receive and process a raw message."""
        try:
            # Parse message
            message = CustomMessage.from_dict(raw_message)
            
            # Apply middleware
            for middleware in self.middleware:
                message = await middleware(message, "inbound")
            
            # Check for duplicates (for exactly-once delivery)
            if message.header.delivery_mode == DeliveryMode.EXACTLY_ONCE:
                if message.header.message_id in self.message_cache:
                    self.logger.debug(f"Duplicate message {message.header.message_id} ignored")
                    return
                self.message_cache[message.header.message_id] = message
            
            # Add to conversation if applicable
            if message.header.conversation_id:
                self.conversation_manager.add_message(message.header.conversation_id, message)
            
            # Handle message based on type
            await self._handle_message(message)
            
            # Send acknowledgment if required
            if message.header.delivery_mode in [DeliveryMode.AT_LEAST_ONCE, DeliveryMode.EXACTLY_ONCE]:
                await self._send_acknowledgment(message)
            
            self.stats["messages_received"] += 1
            
        except Exception as e:
            self.logger.error(f"Error processing received message: {e}")
            self.stats["messages_failed"] += 1
    
    async def _handle_message(self, message: CustomMessage) -> None:
        """Handle a received message based on its type."""
        message_type = message.header.message_type
        
        # Handle responses to pending requests
        if message_type == MessageType.RESPONSE and message.header.correlation_id:
            await self._handle_response(message)
            return
        
        # Handle other message types with registered handlers
        if message_type in self.message_handlers:
            for handler in self.message_handlers[message_type]:
                try:
                    await handler(message)
                except Exception as e:
                    self.logger.error(f"Message handler error: {e}")
        else:
            self.logger.warning(f"No handler for message type {message_type.value}")
    
    async def _handle_response(self, response: CustomMessage) -> None:
        """Handle a response message."""
        correlation_id = response.header.correlation_id
        
        if correlation_id in self.active_requests:
            # Store response for waiting request
            self.active_requests[correlation_id]["response"] = response
        else:
            self.logger.warning(f"Received response for unknown request {correlation_id}")
    
    async def _wait_for_response(self, request_id: str) -> CustomMessage:
        """Wait for a response to a specific request."""
        while request_id in self.active_requests:
            if "response" in self.active_requests[request_id]:
                return self.active_requests[request_id]["response"]
            
            await asyncio.sleep(0.1)  # Poll every 100ms
        
        raise asyncio.TimeoutError(f"No response received for request {request_id}")
    
    async def _send_acknowledgment(self, message: CustomMessage) -> None:
        """Send acknowledgment for a received message."""
        ack_message = await self.send_message(
            recipient_id=message.header.sender_id,
            content={"acknowledged": message.header.message_id},
            message_type=MessageType.ACK,
            priority=MessagePriority.HIGH,
            correlation_id=message.header.message_id
        )
    
    def _get_next_sequence_number(self, recipient_id: str) -> int:
        """Get the next sequence number for a recipient."""
        if recipient_id not in self.sequence_numbers:
            self.sequence_numbers[recipient_id] = 0
        
        self.sequence_numbers[recipient_id] += 1
        return self.sequence_numbers[recipient_id]
    
    def _update_average_response_time(self, response_time: float) -> None:
        """Update average response time statistics."""
        current_avg = self.stats["average_response_time"]
        messages_count = self.stats["messages_sent"]
        
        if messages_count > 0:
            self.stats["average_response_time"] = (
                (current_avg * (messages_count - 1) + response_time) / messages_count
            )
        else:
            self.stats["average_response_time"] = response_time
    
    async def _message_processor(self) -> None:
        """Background task to process queued messages."""
        while True:
            try:
                message = await self.message_queue.dequeue()
                if message:
                    # Process message (this would typically send to transport layer)
                    self.logger.debug(f"Processing message {message.header.message_id}")
                    
                await asyncio.sleep(0.01)  # Small delay to prevent busy waiting
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Message processor error: {e}")
    
    async def _retry_processor(self) -> None:
        """Background task to process message retries."""
        while True:
            try:
                if not self.message_queue.retry_queue.empty():
                    message = await self.message_queue.retry_queue.get()
                    
                    # Re-queue for retry
                    await self.message_queue.enqueue(message)
                    self.logger.debug(f"Requeued message {message.header.message_id} for retry")
                
                await asyncio.sleep(1)  # Check every second
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Retry processor error: {e}")
    
    async def _cleanup_processor(self) -> None:
        """Background task to clean up old data."""
        while True:
            try:
                # Clean up old conversations
                cleaned_conversations = self.conversation_manager.cleanup_old_conversations()
                if cleaned_conversations > 0:
                    self.logger.debug(f"Cleaned up {cleaned_conversations} old conversations")
                
                # Clean up old message cache entries
                cutoff_time = datetime.now() - timedelta(hours=1)
                cache_keys_to_remove = []
                
                for msg_id, message in self.message_cache.items():
                    if message.header.timestamp < cutoff_time:
                        cache_keys_to_remove.append(msg_id)
                
                for msg_id in cache_keys_to_remove:
                    del self.message_cache[msg_id]
                
                if cache_keys_to_remove:
                    self.logger.debug(f"Cleaned up {len(cache_keys_to_remove)} old cache entries")
                
                # Clean up timed-out requests
                current_time = datetime.now()
                requests_to_remove = []
                
                for req_id, request_data in self.active_requests.items():
                    timeout = request_data.get("timeout", 30)
                    sent_at = request_data["sent_at"]
                    
                    if (current_time - sent_at).total_seconds() > timeout:
                        requests_to_remove.append(req_id)
                
                for req_id in requests_to_remove:
                    del self.active_requests[req_id]
                
                if requests_to_remove:
                    self.logger.debug(f"Cleaned up {len(requests_to_remove)} timed-out requests")
                
                await asyncio.sleep(300)  # Clean up every 5 minutes
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Cleanup processor error: {e}")
    
    def get_protocol_stats(self) -> Dict[str, Any]:
        """Get protocol statistics."""
        queue_stats = self.message_queue.get_queue_stats()
        
        return {
            **self.stats,
            "active_conversations": len([
                c for c in self.conversation_manager.conversations.values()
                if c["status"] == "active"
            ]),
            "active_requests": len(self.active_requests),
            "message_cache_size": len(self.message_cache),
            "queue_stats": queue_stats
        }