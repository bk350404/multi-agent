"""
Redis Channel - Redis-based message channel for distributed communication.
"""
import asyncio
import json
from typing import Any, Callable, Dict, Optional
import aioredis

from ...utils.logger import get_logger
from ..message_bus import MessageChannel


class RedisChannel(MessageChannel):
    """Redis-based message channel implementation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("redis_channel")
        
        # Redis configuration
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 6379)
        self.db = config.get("db", 0)
        self.password = config.get("password")
        self.ssl = config.get("ssl", False)
        
        # Connection
        self.redis: Optional[aioredis.Redis] = None
        self.pubsub: Optional[aioredis.client.PubSub] = None
        
        # Subscriptions
        self.subscriptions: Dict[str, Callable] = {}
        
        # Background task
        self.listener_task: Optional[asyncio.Task] = None
        self.connected = False
    
    async def connect(self) -> None:
        """Connect to Redis server."""
        try:
            # Create Redis connection
            connection_params = {
                "host": self.host,
                "port": self.port,
                "db": self.db,
                "decode_responses": True
            }
            
            if self.password:
                connection_params["password"] = self.password
            
            if self.ssl:
                connection_params["ssl"] = True
            
            self.redis = aioredis.from_url(
                f"redis://{self.host}:{self.port}/{self.db}",
                **{k: v for k, v in connection_params.items() if k not in ["host", "port", "db"]}
            )
            
            # Test connection
            await self.redis.ping()
            
            # Create pub/sub
            self.pubsub = self.redis.pubsub()
            
            # Start listener task
            self.listener_task = asyncio.create_task(self._message_listener())
            
            self.connected = True
            self.logger.info(f"Connected to Redis at {self.host}:{self.port}")
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from Redis server."""
        try:
            self.connected = False
            
            # Cancel listener task
            if self.listener_task:
                self.listener_task.cancel()
                try:
                    await self.listener_task
                except asyncio.CancelledError:
                    pass
            
            # Close pub/sub
            if self.pubsub:
                await self.pubsub.close()
            
            # Close Redis connection
            if self.redis:
                await self.redis.close()
            
            self.logger.info("Disconnected from Redis")
            
        except Exception as e:
            self.logger.error(f"Error disconnecting from Redis: {e}")
    
    async def publish(self, topic: str, message: Dict[str, Any]) -> None:
        """Publish a message to a topic."""
        if not self.connected or not self.redis:
            raise RuntimeError("Redis channel not connected")
        
        try:
            # Serialize message
            message_str = json.dumps(message)
            
            # Publish to Redis
            await self.redis.publish(topic, message_str)
            
            self.logger.debug(f"Published message to topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to publish message to {topic}: {e}")
            raise
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to a topic with a callback."""
        if not self.connected or not self.pubsub:
            raise RuntimeError("Redis channel not connected")
        
        try:
            # Store callback
            self.subscriptions[topic] = callback
            
            # Subscribe to Redis channel
            await self.pubsub.subscribe(topic)
            
            self.logger.debug(f"Subscribed to topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to subscribe to {topic}: {e}")
            raise
    
    async def unsubscribe(self, topic: str) -> None:
        """Unsubscribe from a topic."""
        if not self.connected or not self.pubsub:
            return
        
        try:
            # Remove callback
            if topic in self.subscriptions:
                del self.subscriptions[topic]
            
            # Unsubscribe from Redis channel
            await self.pubsub.unsubscribe(topic)
            
            self.logger.debug(f"Unsubscribed from topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to unsubscribe from {topic}: {e}")
    
    async def _message_listener(self) -> None:
        """Background task to listen for messages."""
        try:
            while self.connected and self.pubsub:
                try:
                    # Get message with timeout
                    message = await asyncio.wait_for(
                        self.pubsub.get_message(ignore_subscribe_messages=True),
                        timeout=1.0
                    )
                    
                    if message and message["type"] == "message":
                        await self._handle_message(message)
                        
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    self.logger.error(f"Error in message listener: {e}")
                    await asyncio.sleep(1)
                    
        except asyncio.CancelledError:
            self.logger.debug("Message listener cancelled")
        except Exception as e:
            self.logger.error(f"Message listener error: {e}")
    
    async def _handle_message(self, redis_message: Dict[str, Any]) -> None:
        """Handle incoming Redis message."""
        try:
            topic = redis_message["channel"]
            data = redis_message["data"]
            
            # Deserialize message
            message = json.loads(data)
            
            # Find callback
            callback = self.subscriptions.get(topic)
            if callback:
                await callback(message)
            else:
                self.logger.warning(f"No callback for topic: {topic}")
                
        except Exception as e:
            self.logger.error(f"Error handling Redis message: {e}")