"""
Kafka Channel - Apache Kafka-based message channel for high-throughput messaging.
"""
import asyncio
import json
from typing import Any, Callable, Dict, List, Optional
from aiokafka import AIOKafkaProducer, AIOKafkaConsumer

from ...utils.logger import get_logger
from ..message_bus import MessageChannel


class KafkaChannel(MessageChannel):
    """Apache Kafka-based message channel implementation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("kafka_channel")
        
        # Kafka configuration
        self.bootstrap_servers = config.get("bootstrap_servers", ["localhost:9092"])
        self.topic_prefix = config.get("topic_prefix", "mas")
        self.security_protocol = config.get("security_protocol", "PLAINTEXT")
        
        # SSL configuration
        self.ssl_cafile = config.get("ssl_cafile")
        self.ssl_certfile = config.get("ssl_certfile")
        self.ssl_keyfile = config.get("ssl_keyfile")
        
        # Producer and consumer
        self.producer: Optional[AIOKafkaProducer] = None
        self.consumers: Dict[str, AIOKafkaConsumer] = {}
        
        # Subscriptions
        self.subscriptions: Dict[str, Callable] = {}
        self.consumer_tasks: Dict[str, asyncio.Task] = {}
        
        self.connected = False
    
    async def connect(self) -> None:
        """Connect to Kafka cluster."""
        try:
            # Producer configuration
            producer_config = {
                "bootstrap_servers": self.bootstrap_servers,
                "security_protocol": self.security_protocol,
                "value_serializer": lambda v: json.dumps(v).encode('utf-8')
            }
            
            # Add SSL configuration if provided
            if self.security_protocol == "SSL":
                if self.ssl_cafile:
                    producer_config["ssl_cafile"] = self.ssl_cafile
                if self.ssl_certfile:
                    producer_config["ssl_certfile"] = self.ssl_certfile
                if self.ssl_keyfile:
                    producer_config["ssl_keyfile"] = self.ssl_keyfile
            
            # Create producer
            self.producer = AIOKafkaProducer(**producer_config)
            await self.producer.start()
            
            self.connected = True
            self.logger.info(f"Connected to Kafka cluster: {self.bootstrap_servers}")
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Kafka: {e}")
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from Kafka cluster."""
        try:
            self.connected = False
            
            # Stop consumer tasks
            for task in self.consumer_tasks.values():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            
            # Stop consumers
            for consumer in self.consumers.values():
                await consumer.stop()
            
            # Stop producer
            if self.producer:
                await self.producer.stop()
            
            self.logger.info("Disconnected from Kafka")
            
        except Exception as e:
            self.logger.error(f"Error disconnecting from Kafka: {e}")
    
    async def publish(self, topic: str, message: Dict[str, Any]) -> None:
        """Publish a message to a topic."""
        if not self.connected or not self.producer:
            raise RuntimeError("Kafka channel not connected")
        
        try:
            # Create full topic name
            full_topic = f"{self.topic_prefix}_{topic}"
            
            # Send message
            await self.producer.send_and_wait(full_topic, message)
            
            self.logger.debug(f"Published message to topic: {full_topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to publish message to {topic}: {e}")
            raise
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to a topic with a callback."""
        if not self.connected:
            raise RuntimeError("Kafka channel not connected")
        
        try:
            # Store callback
            self.subscriptions[topic] = callback
            
            # Create full topic name
            full_topic = f"{self.topic_prefix}_{topic}"
            
            # Consumer configuration
            consumer_config = {
                "bootstrap_servers": self.bootstrap_servers,
                "security_protocol": self.security_protocol,
                "group_id": f"mas_consumer_{topic}",
                "value_deserializer": lambda m: json.loads(m.decode('utf-8')),
                "auto_offset_reset": "latest"
            }
            
            # Add SSL configuration if provided
            if self.security_protocol == "SSL":
                if self.ssl_cafile:
                    consumer_config["ssl_cafile"] = self.ssl_cafile
                if self.ssl_certfile:
                    consumer_config["ssl_certfile"] = self.ssl_certfile
                if self.ssl_keyfile:
                    consumer_config["ssl_keyfile"] = self.ssl_keyfile
            
            # Create consumer
            consumer = AIOKafkaConsumer(full_topic, **consumer_config)
            await consumer.start()
            
            self.consumers[topic] = consumer
            
            # Start consumer task
            task = asyncio.create_task(self._consume_messages(topic, consumer))
            self.consumer_tasks[topic] = task
            
            self.logger.debug(f"Subscribed to topic: {full_topic}")
            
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
            
            # Stop consumer task
            if topic in self.consumer_tasks:
                task = self.consumer_tasks[topic]
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                del self.consumer_tasks[topic]
            
            # Stop consumer
            if topic in self.consumers:
                consumer = self.consumers[topic]
                await consumer.stop()
                del self.consumers[topic]
            
            self.logger.debug(f"Unsubscribed from topic: {topic}")
            
        except Exception as e:
            self.logger.error(f"Failed to unsubscribe from {topic}: {e}")
    
    async def _consume_messages(self, topic: str, consumer: AIOKafkaConsumer) -> None:
        """Consume messages from a Kafka topic."""
        try:
            async for message in consumer:
                try:
                    # Get callback
                    callback = self.subscriptions.get(topic)
                    if callback:
                        await callback(message.value)
                    else:
                        self.logger.warning(f"No callback for topic: {topic}")
                        
                except Exception as e:
                    self.logger.error(f"Error processing Kafka message: {e}")
                    
        except asyncio.CancelledError:
            self.logger.debug(f"Consumer for topic {topic} cancelled")
        except Exception as e:
            self.logger.error(f"Error in Kafka consumer for {topic}: {e}")