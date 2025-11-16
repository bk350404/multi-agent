"""
Short-term Memory - Fast, temporary memory for agents.
"""
import asyncio
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass, field
from collections import OrderedDict
import threading

from ..utils.logger import get_logger


@dataclass
class MemoryEntry:
    """Represents an entry in short-term memory."""
    key: str
    value: Any
    created_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    ttl: Optional[int] = None  # Time to live in seconds
    tags: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ShortTermMemory:
    """
    Fast, temporary memory system for agents.
    Provides LRU eviction, TTL support, and efficient access patterns.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"short_term_memory.{agent_id}")
        
        # Configuration
        self.max_entries = self.config.get("max_entries", 1000)
        self.default_ttl = self.config.get("default_ttl", 1800)  # 30 minutes
        self.cleanup_interval = self.config.get("cleanup_interval", 300)  # 5 minutes
        
        # Memory storage (using OrderedDict for LRU behavior)
        self.memory: OrderedDict[str, MemoryEntry] = OrderedDict()
        self.tags_index: Dict[str, Set[str]] = {}  # tag -> set of keys
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Background cleanup
        self.cleanup_task: Optional[asyncio.Task] = None
        self.shutdown_event = asyncio.Event()
        
        # Statistics
        self.stats = {
            "total_entries": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "expirations": 0,
            "total_accesses": 0
        }
        
        self.logger.info(f"Short-term memory initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the short-term memory system."""
        # Start background cleanup task
        self.cleanup_task = asyncio.create_task(self._cleanup_expired_entries())
        self.logger.info("Short-term memory system started")
    
    async def put(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        tags: Optional[Set[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Store a value in short-term memory.
        
        Args:
            key: Memory key
            value: Value to store
            ttl: Time to live in seconds
            tags: Tags for categorization
            metadata: Additional metadata
        """
        ttl = ttl or self.default_ttl
        tags = tags or set()
        metadata = metadata or {}
        
        with self._lock:
            # Check if we need to make space
            if len(self.memory) >= self.max_entries and key not in self.memory:
                self._evict_lru()
            
            # Create or update entry
            now = datetime.now()
            
            if key in self.memory:
                # Update existing entry
                entry = self.memory[key]
                entry.value = value
                entry.accessed_at = now
                entry.access_count += 1
                entry.ttl = ttl
                entry.tags.update(tags)
                entry.metadata.update(metadata)
                
                # Move to end (most recently used)
                self.memory.move_to_end(key)
            else:
                # Create new entry
                entry = MemoryEntry(
                    key=key,
                    value=value,
                    created_at=now,
                    accessed_at=now,
                    access_count=1,
                    ttl=ttl,
                    tags=tags,
                    metadata=metadata
                )
                
                self.memory[key] = entry
                self.stats["total_entries"] += 1
            
            # Update tags index
            for tag in tags:
                if tag not in self.tags_index:
                    self.tags_index[tag] = set()
                self.tags_index[tag].add(key)
        
        self.logger.debug(f"Stored key: {key} (TTL: {ttl}s)")
    
    async def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a value from short-term memory.
        
        Args:
            key: Memory key
            
        Returns:
            Stored value or None if not found/expired
        """
        with self._lock:
            self.stats["total_accesses"] += 1
            
            if key not in self.memory:
                self.stats["misses"] += 1
                return None
            
            entry = self.memory[key]
            
            # Check if expired
            if self._is_expired(entry):
                self._remove_entry(key)
                self.stats["misses"] += 1
                self.stats["expirations"] += 1
                return None
            
            # Update access information
            entry.accessed_at = datetime.now()
            entry.access_count += 1
            
            # Move to end (most recently used)
            self.memory.move_to_end(key)
            
            self.stats["hits"] += 1
            self.logger.debug(f"Retrieved key: {key}")
            return entry.value
    
    async def get_with_metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a value with its metadata.
        
        Args:
            key: Memory key
            
        Returns:
            Dictionary with value and metadata or None
        """
        with self._lock:
            if key not in self.memory:
                return None
            
            entry = self.memory[key]
            
            # Check if expired
            if self._is_expired(entry):
                self._remove_entry(key)
                return None
            
            # Update access information
            entry.accessed_at = datetime.now()
            entry.access_count += 1
            self.memory.move_to_end(key)
            
            return {
                "value": entry.value,
                "created_at": entry.created_at.isoformat(),
                "accessed_at": entry.accessed_at.isoformat(),
                "access_count": entry.access_count,
                "ttl": entry.ttl,
                "tags": list(entry.tags),
                "metadata": entry.metadata
            }
    
    async def delete(self, key: str) -> bool:
        """
        Delete a key from memory.
        
        Args:
            key: Memory key
            
        Returns:
            True if key was deleted, False if not found
        """
        with self._lock:
            if key in self.memory:
                self._remove_entry(key)
                self.logger.debug(f"Deleted key: {key}")
                return True
            return False
    
    async def exists(self, key: str) -> bool:
        """
        Check if a key exists and is not expired.
        
        Args:
            key: Memory key
            
        Returns:
            True if key exists and is valid
        """
        with self._lock:
            if key not in self.memory:
                return False
            
            entry = self.memory[key]
            if self._is_expired(entry):
                self._remove_entry(key)
                return False
            
            return True
    
    async def keys(self, pattern: Optional[str] = None) -> List[str]:
        """
        Get all keys, optionally filtered by pattern.
        
        Args:
            pattern: Optional regex pattern to filter keys
            
        Returns:
            List of matching keys
        """
        with self._lock:
            all_keys = list(self.memory.keys())
            
            if pattern:
                import re
                compiled_pattern = re.compile(pattern)
                return [key for key in all_keys if compiled_pattern.match(key)]
            
            return all_keys
    
    async def get_by_tags(self, tags: Set[str], match_all: bool = False) -> Dict[str, Any]:
        """
        Get all entries matching specified tags.
        
        Args:
            tags: Set of tags to match
            match_all: If True, entry must have all tags; if False, any tag
            
        Returns:
            Dictionary of key-value pairs
        """
        with self._lock:
            matching_entries = {}
            
            for key, entry in self.memory.items():
                # Check if expired
                if self._is_expired(entry):
                    continue
                
                # Check tag matching
                if match_all:
                    if tags.issubset(entry.tags):
                        matching_entries[key] = entry.value
                else:
                    if tags.intersection(entry.tags):
                        matching_entries[key] = entry.value
            
            return matching_entries
    
    async def update_ttl(self, key: str, ttl: int) -> bool:
        """
        Update the TTL of an existing entry.
        
        Args:
            key: Memory key
            ttl: New TTL in seconds
            
        Returns:
            True if updated, False if key not found
        """
        with self._lock:
            if key in self.memory:
                entry = self.memory[key]
                if not self._is_expired(entry):
                    entry.ttl = ttl
                    entry.accessed_at = datetime.now()
                    self.memory.move_to_end(key)
                    return True
                else:
                    self._remove_entry(key)
            return False
    
    async def extend_ttl(self, key: str, additional_seconds: int) -> bool:
        """
        Extend the TTL of an existing entry.
        
        Args:
            key: Memory key
            additional_seconds: Seconds to add to current TTL
            
        Returns:
            True if extended, False if key not found
        """
        with self._lock:
            if key in self.memory:
                entry = self.memory[key]
                if not self._is_expired(entry):
                    entry.ttl = (entry.ttl or 0) + additional_seconds
                    entry.accessed_at = datetime.now()
                    self.memory.move_to_end(key)
                    return True
                else:
                    self._remove_entry(key)
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        with self._lock:
            hit_rate = (self.stats["hits"] / self.stats["total_accesses"]) if self.stats["total_accesses"] > 0 else 0
            
            return {
                **self.stats,
                "current_entries": len(self.memory),
                "max_entries": self.max_entries,
                "hit_rate": hit_rate,
                "memory_usage_percent": (len(self.memory) / self.max_entries) * 100,
                "total_tags": len(self.tags_index)
            }
    
    async def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory information."""
        with self._lock:
            entries_info = []
            
            for key, entry in self.memory.items():
                entries_info.append({
                    "key": key,
                    "created_at": entry.created_at.isoformat(),
                    "accessed_at": entry.accessed_at.isoformat(),
                    "access_count": entry.access_count,
                    "ttl": entry.ttl,
                    "tags": list(entry.tags),
                    "expired": self._is_expired(entry)
                })
            
            return {
                "agent_id": self.agent_id,
                "entries": entries_info,
                "total_entries": len(self.memory),
                "tags_index": {tag: len(keys) for tag, keys in self.tags_index.items()}
            }
    
    def _is_expired(self, entry: MemoryEntry) -> bool:
        """Check if an entry has expired."""
        if entry.ttl is None:
            return False
        
        expiry_time = entry.created_at + timedelta(seconds=entry.ttl)
        return datetime.now() > expiry_time
    
    def _evict_lru(self) -> None:
        """Evict the least recently used entry."""
        if self.memory:
            # Remove the first item (least recently used)
            key, entry = self.memory.popitem(last=False)
            self._remove_from_tags_index(key, entry.tags)
            self.stats["evictions"] += 1
            self.logger.debug(f"Evicted LRU key: {key}")
    
    def _remove_entry(self, key: str) -> None:
        """Remove an entry and update indices."""
        if key in self.memory:
            entry = self.memory[key]
            del self.memory[key]
            self._remove_from_tags_index(key, entry.tags)
    
    def _remove_from_tags_index(self, key: str, tags: Set[str]) -> None:
        """Remove a key from the tags index."""
        for tag in tags:
            if tag in self.tags_index:
                self.tags_index[tag].discard(key)
                if not self.tags_index[tag]:
                    del self.tags_index[tag]
    
    async def _cleanup_expired_entries(self) -> None:
        """Background task to clean up expired entries."""
        while not self.shutdown_event.is_set():
            try:
                expired_keys = []
                
                with self._lock:
                    for key, entry in self.memory.items():
                        if self._is_expired(entry):
                            expired_keys.append(key)
                
                # Remove expired entries
                for key in expired_keys:
                    with self._lock:
                        if key in self.memory:  # Double-check in case it was removed
                            self._remove_entry(key)
                            self.stats["expirations"] += 1
                
                if expired_keys:
                    self.logger.debug(f"Cleaned up {len(expired_keys)} expired entries")
                
                # Wait for next cleanup cycle
                try:
                    await asyncio.wait_for(
                        self.shutdown_event.wait(),
                        timeout=self.cleanup_interval
                    )
                    break  # Shutdown requested
                except asyncio.TimeoutError:
                    continue  # Continue cleanup cycle
                    
            except Exception as e:
                self.logger.error(f"Error in cleanup task: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def clear(self) -> None:
        """Clear all entries from memory."""
        with self._lock:
            self.memory.clear()
            self.tags_index.clear()
            
            # Reset statistics
            self.stats = {
                "total_entries": 0,
                "hits": 0,
                "misses": 0,
                "evictions": 0,
                "expirations": 0,
                "total_accesses": 0
            }
        
        self.logger.info("Short-term memory cleared")
    
    async def compact(self) -> int:
        """
        Remove expired entries and optimize memory usage.
        
        Returns:
            Number of entries removed
        """
        removed_count = 0
        expired_keys = []
        
        with self._lock:
            for key, entry in self.memory.items():
                if self._is_expired(entry):
                    expired_keys.append(key)
        
        for key in expired_keys:
            with self._lock:
                if key in self.memory:
                    self._remove_entry(key)
                    removed_count += 1
                    self.stats["expirations"] += 1
        
        if removed_count > 0:
            self.logger.info(f"Compacted memory: removed {removed_count} expired entries")
        
        return removed_count
    
    async def shutdown(self) -> None:
        """Shutdown the short-term memory system."""
        self.shutdown_event.set()
        
        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("Short-term memory shutdown complete")