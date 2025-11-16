"""
Message Serialization - Handles serialization and deserialization of messages.
"""
import json
import pickle
import base64
from datetime import datetime
from typing import Any, Dict, Optional
from dataclasses import asdict, is_dataclass

from ..utils.logger import get_logger


class MessageSerializer:
    """
    Handles serialization and deserialization of messages between agents.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("message_serializer")
        
        # Serialization format
        self.format = self.config.get("format", "json")  # json, pickle, msgpack
        self.compression = self.config.get("compression", False)
        
    def serialize(self, data: Any) -> Dict[str, Any]:
        """
        Serialize data for transmission.
        
        Args:
            data: Data to serialize
            
        Returns:
            Serialized data
        """
        try:
            # Handle different data types
            if isinstance(data, dict):
                serialized_data = self._serialize_dict(data)
            elif is_dataclass(data):
                serialized_data = self._serialize_dict(asdict(data))
            else:
                serialized_data = data
            
            # Convert datetime objects to ISO strings
            serialized_data = self._convert_datetime_to_string(serialized_data)
            
            return serialized_data
            
        except Exception as e:
            self.logger.error(f"Serialization failed: {e}")
            return {"error": "serialization_failed", "original_type": str(type(data))}
    
    def deserialize(self, data: Dict[str, Any]) -> Any:
        """
        Deserialize data from transmission.
        
        Args:
            data: Serialized data
            
        Returns:
            Deserialized data
        """
        try:
            # Convert ISO strings back to datetime objects
            deserialized_data = self._convert_string_to_datetime(data)
            
            return deserialized_data
            
        except Exception as e:
            self.logger.error(f"Deserialization failed: {e}")
            return data
    
    def _serialize_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize dictionary data."""
        serialized = {}
        
        for key, value in data.items():
            if isinstance(value, dict):
                serialized[key] = self._serialize_dict(value)
            elif isinstance(value, list):
                serialized[key] = [self._serialize_item(item) for item in value]
            else:
                serialized[key] = self._serialize_item(value)
        
        return serialized
    
    def _serialize_item(self, item: Any) -> Any:
        """Serialize individual item."""
        if isinstance(item, datetime):
            return item.isoformat()
        elif isinstance(item, dict):
            return self._serialize_dict(item)
        elif is_dataclass(item):
            return self._serialize_dict(asdict(item))
        elif hasattr(item, '__dict__'):
            # Handle custom objects
            return {
                "__type__": item.__class__.__name__,
                "__data__": item.__dict__
            }
        else:
            return item
    
    def _convert_datetime_to_string(self, data: Any) -> Any:
        """Convert datetime objects to ISO strings recursively."""
        if isinstance(data, datetime):
            return data.isoformat()
        elif isinstance(data, dict):
            return {key: self._convert_datetime_to_string(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._convert_datetime_to_string(item) for item in data]
        else:
            return data
    
    def _convert_string_to_datetime(self, data: Any) -> Any:
        """Convert ISO strings back to datetime objects recursively."""
        if isinstance(data, str):
            # Try to parse as datetime
            try:
                if 'T' in data and (data.endswith('Z') or '+' in data[-6:] or data.count(':') >= 2):
                    return datetime.fromisoformat(data.replace('Z', '+00:00'))
            except (ValueError, TypeError):
                pass
            return data
        elif isinstance(data, dict):
            return {key: self._convert_string_to_datetime(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._convert_string_to_datetime(item) for item in data]
        else:
            return data