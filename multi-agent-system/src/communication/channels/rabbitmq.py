"""
RabbitMQ Channel - RabbitMQ-based message channel for enterprise messaging.
"""
import asyncio
import json
from typing import Any, Callable, Dict, Optional
import aio_pika

from ...utils.logger import get_logger
from ..message_bus import MessageChannel


class RabbitMQChannel(MessageChannel):
    """RabbitMQ-based message channel implementation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("rabbitmq_channel")
        
        # RabbitMQ configuration
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 5672)
        self.username = config.get("username", "guest")
        self.password = config.get("password", "guest")
        self.virtual_host = config.get("virtual_host", "/")
        self.ssl = config.get("ssl", False)
        
        # Connection and channel
        self.connection: Optional[aio_pika.Connection] = None
        self.channel: Optional[aio_pika.Channel] = None
        self.exchange: Optional[aio_pika.Exchange] = None
        
        # Subscriptions
        self.subscriptions: Dict[str, Callable] = {}
        self.queues: Dict[str, aio_pika.Queue] = {}
        
        self.connected = False
    
    async def connect(self) -> None:
        """Connect to RabbitMQ server."""
        try:
            # Build connection URL
            if self.ssl:
                url = f"amqps://{self.username}:{self.password}@{self.host}:{self.port}{self.virtual_host}"
            else:
                url = f"amqp://{self.username}:{self.password}@{self.host}:{self.port}{self.virtual_host}"
            
            # Create connection
            self.connection = await aio_pika.connect_robust(url)
            
            # Create channel
            self.channel = await self.connection.channel()
            
            # Create exchange
            self.exchange = await self.channel.declare_exchange(
                "multi_agent_system",
                aio_pika.ExchangeType.TOPIC,
                durable=True
            )
            
            self.connected = True
            self.logger.info(f"Connected to RabbitMQ at {self.host}:{self.port}")
            
        except Exception as e:
            self.logger.error(f"Failed to connect to RabbitMQ: {e}")
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from RabbitMQ server."""
        try:
            self.connected = False
            
            # Close queues
            for queue in self.queues.values():
                try:
                    await queue.cancel()
                except Exception:
                    pass
            
            # Close channel
            if self.channel:
                await self.channel.close()
            
            # Close connection
            if self.connection:
                await self.connection.close()
            
            self.logger.info("Disconnected from RabbitMQ")
            
        except Exception as e:
            self.logger.error(f"Error disconnecting from RabbitMQ: {e}")
    
    async def publish(self, topic: str, message: Dict[str, Any]) -> None:
        """Publish a message to a topic."""
        if not self.connected or not self.exchange:
            raise RuntimeError("RabbitMQ channel not connected")
        
        try:
            # Serialize message
            message_body = json.dumps(message).encode()
            
            # Create message
            aio_message = aio_pika.Message(
                message_body,
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT
            )
            
            # Publish message
            await self.exchange.publish(aio_message, routing_key=topic)
            
            self.logger.debug(f"Published message to topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to publish message to {topic}: {e}")
            raise
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to a topic with a callback."""
        if not self.connected or not self.channel or not self.exchange:
            raise RuntimeError("RabbitMQ channel not connected")
        
        try:
            # Store callback
            self.subscriptions[topic] = callback
            
            # Create queue
            queue_name = f"agent_queue_{topic}"
            queue = await self.channel.declare_queue(
                queue_name,
                durable=True,
                auto_delete=False
            )
            
            # Bind queue to exchange
            await queue.bind(self.exchange, routing_key=topic)
            
            # Start consuming
            await queue.consume(self._create_message_handler(topic))
            
            self.queues[topic] = queue
            
            self.logger.debug(f"Subscribed to topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to subscribe to {topic}: {e}")
            raise
    
    async def unsubscribe(self, topic: str) -> None:
        """Unsubscribe from a topic."""
        if not self.connected:
            return
        
        try:
            # Remove callback
            if topic in self.subscriptions:
                del self.subscriptions[topic]
            
            # Cancel queue consumption
            if topic in self.queues:
                queue = self.queues[topic]
                await queue.cancel()
                del self.queues[topic]
            
            self.logger.debug(f"Unsubscribed from topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to unsubscribe from {topic}: {e}")
    
    def _create_message_handler(self, topic: str) -> Callable:
        """Create a message handler for a specific topic."""
        async def message_handler(message: aio_pika.IncomingMessage):
            try:
                async with message.process():
                    # Deserialize message
                    message_data = json.loads(message.body.decode())
                    
                    # Find callback
                    callback = self.subscriptions.get(topic)
                    if callback:
                        await callback(message_data)
                    else:
                        self.logger.warning(f"No callback for topic: {topic}")
                        
            except Exception as e:
                self.logger.error(f"Error handling RabbitMQ message: {e}")
        
        return message_handler