"""
Shared Memory - Distributed shared memory system for multi-agent collaboration.
"""
import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Callable, Tuple
from enum import Enum
from dataclasses import dataclass, field
import threading
from collections import defaultdict

from ..utils.logger import get_logger


class AccessMode(Enum):
    """Memory access modes."""
    READ_ONLY = "read_only"
    WRITE_ONLY = "write_only"
    READ_WRITE = "read_write"
    EXCLUSIVE = "exclusive"


class ConsistencyLevel(Enum):
    """Memory consistency levels."""
    EVENTUAL = "eventual"
    STRONG = "strong"
    SEQUENTIAL = "sequential"
    CAUSAL = "causal"


class LockType(Enum):
    """Types of locks."""
    SHARED = "shared"  # Multiple readers
    EXCLUSIVE = "exclusive"  # Single writer
    INTENT_SHARED = "intent_shared"
    INTENT_EXCLUSIVE = "intent_exclusive"


@dataclass
class MemoryEntry:
    """Represents an entry in shared memory."""
    key: str
    value: Any
    version: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    accessed_at: datetime = field(default_factory=datetime.now)
    owner_id: Optional[str] = None
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    ttl: Optional[int] = None  # Time to live in seconds


@dataclass
class MemoryLock:
    """Represents a lock on shared memory."""
    lock_id: str
    key: str
    lock_type: LockType
    holder_id: str
    acquired_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AccessPermission:
    """Represents access permissions for shared memory."""
    agent_id: str
    key_pattern: str
    access_mode: AccessMode
    granted_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SharedMemory:
    """
    Distributed shared memory system for multi-agent collaboration.
    Provides thread-safe, distributed memory with consistency guarantees.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"shared_memory.{agent_id}")
        
        # Memory storage
        self.memory: Dict[str, MemoryEntry] = {}
        self.locks: Dict[str, MemoryLock] = {}
        self.permissions: Dict[str, List[AccessPermission]] = defaultdict(list)
        
        # Synchronization
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        
        # Configuration
        self.consistency_level = ConsistencyLevel(
            self.config.get("consistency_level", "eventual")
        )
        self.default_ttl = self.config.get("default_ttl", 3600)  # 1 hour
        self.lock_timeout = self.config.get("lock_timeout", 30)  # 30 seconds
        self.max_memory_size = self.config.get("max_memory_size", 1000)
        
        # Distributed coordination
        self.cluster_nodes: Set[str] = set(self.config.get("cluster_nodes", []))
        self.replication_factor = self.config.get("replication_factor", 1)
        self.message_sender: Optional[Callable] = None
        
        # Event handlers
        self.change_listeners: Dict[str, List[Callable]] = defaultdict(list)
        self.access_listeners: List[Callable] = []
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        # Statistics
        self.stats = {
            "reads": 0,
            "writes": 0,
            "locks_acquired": 0,
            "locks_released": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "replication_events": 0,
            "consistency_violations": 0
        }
        
        self.logger.info(f"Shared memory initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the shared memory system."""
        # Start background tasks
        self.background_tasks.add(asyncio.create_task(self._cleanup_expired_entries()))
        self.background_tasks.add(asyncio.create_task(self._cleanup_expired_locks()))
        self.background_tasks.add(asyncio.create_task(self._heartbeat_cluster()))
        
        self.logger.info("Shared memory system initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the shared memory system."""
        # Cancel background tasks
        for task in self.background_tasks:
            task.cancel()
        
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        # Release all locks held by this agent
        await self._release_all_locks()
        
        self.logger.info("Shared memory system shutdown")
    
    def set_message_sender(self, callback: Callable) -> None:
        """Set the callback for sending messages to other nodes."""
        self.message_sender = callback
    
    async def put(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        consistency: Optional[ConsistencyLevel] = None
    ) -> bool:
        """Store a value in shared memory."""
        
        # Check permissions
        if not await self._check_write_permission(key):
            self.logger.warning(f"Write permission denied for key: {key}")
            return False
        
        consistency = consistency or self.consistency_level
        ttl = ttl or self.default_ttl
        
        with self._lock:
            # Check memory size limit
            if len(self.memory) >= self.max_memory_size and key not in self.memory:
                # Remove oldest entry
                oldest_key = min(
                    self.memory.keys(),
                    key=lambda k: self.memory[k].accessed_at
                )
                del self.memory[oldest_key]
                self.logger.debug(f"Removed oldest entry: {oldest_key}")
            
            # Create or update entry
            now = datetime.now()
            
            if key in self.memory:
                entry = self.memory[key]
                entry.value = value
                entry.version += 1
                entry.updated_at = now
                entry.accessed_at = now
                if metadata:
                    entry.metadata.update(metadata)
            else:
                entry = MemoryEntry(
                    key=key,
                    value=value,
                    owner_id=self.agent_id,
                    metadata=metadata or {},
                    ttl=ttl
                )
                self.memory[key] = entry
            
            self.stats["writes"] += 1
            
            # Notify change listeners
            await self._notify_change_listeners(key, "put", entry)
            
            # Handle consistency requirements
            if consistency in [ConsistencyLevel.STRONG, ConsistencyLevel.SEQUENTIAL]:
                await self._replicate_immediately(key, entry)
            elif consistency == ConsistencyLevel.EVENTUAL:
                asyncio.create_task(self._replicate_eventually(key, entry))
            
            self.logger.debug(f"Stored key: {key} (version: {entry.version})")
            return True
    
    async def get(
        self,
        key: str,
        consistency: Optional[ConsistencyLevel] = None
    ) -> Optional[Any]:
        """Retrieve a value from shared memory."""
        
        # Check permissions
        if not await self._check_read_permission(key):
            self.logger.warning(f"Read permission denied for key: {key}")
            return None
        
        consistency = consistency or self.consistency_level
        
        with self._lock:
            if key in self.memory:
                entry = self.memory[key]
                
                # Check TTL
                if entry.ttl and entry.created_at + timedelta(seconds=entry.ttl) < datetime.now():
                    del self.memory[key]
                    self.stats["cache_misses"] += 1
                    return None
                
                # Update access statistics
                entry.accessed_at = datetime.now()
                entry.access_count += 1
                
                self.stats["reads"] += 1
                self.stats["cache_hits"] += 1
                
                # Notify access listeners
                await self._notify_access_listeners(key, "get", entry)
                
                self.logger.debug(f"Retrieved key: {key} (version: {entry.version})")
                return entry.value
            
            else:
                self.stats["cache_misses"] += 1
                
                # For strong consistency, check other nodes
                if consistency == ConsistencyLevel.STRONG:
                    value = await self._fetch_from_cluster(key)
                    if value is not None:
                        return value
                
                return None
    
    async def delete(self, key: str) -> bool:
        """Delete a value from shared memory."""
        
        # Check permissions
        if not await self._check_write_permission(key):
            self.logger.warning(f"Delete permission denied for key: {key}")
            return False
        
        with self._lock:
            if key in self.memory:
                entry = self.memory[key]
                del self.memory[key]
                
                # Notify change listeners
                await self._notify_change_listeners(key, "delete", entry)
                
                # Replicate deletion
                await self._replicate_deletion(key)
                
                self.logger.debug(f"Deleted key: {key}")
                return True
            
            return False
    
    async def exists(self, key: str) -> bool:
        """Check if a key exists in shared memory."""
        with self._lock:
            return key in self.memory
    
    async def keys(self, pattern: Optional[str] = None) -> List[str]:
        """Get all keys, optionally filtered by pattern."""
        import re
        
        with self._lock:
            all_keys = list(self.memory.keys())
            
            if pattern:
                # Convert glob pattern to regex
                regex_pattern = pattern.replace("*", ".*").replace("?", ".")
                compiled_pattern = re.compile(regex_pattern)
                return [key for key in all_keys if compiled_pattern.match(key)]
            
            return all_keys
    
    async def acquire_lock(
        self,
        key: str,
        lock_type: LockType = LockType.EXCLUSIVE,
        timeout: Optional[float] = None
    ) -> Optional[str]:
        """Acquire a lock on a memory key."""
        
        import uuid
        
        lock_id = str(uuid.uuid4())
        timeout = timeout or self.lock_timeout
        expires_at = datetime.now() + timedelta(seconds=timeout)
        
        with self._lock:
            # Check if lock can be acquired
            if await self._can_acquire_lock(key, lock_type):
                lock = MemoryLock(
                    lock_id=lock_id,
                    key=key,
                    lock_type=lock_type,
                    holder_id=self.agent_id,
                    expires_at=expires_at
                )
                
                self.locks[lock_id] = lock
                self.stats["locks_acquired"] += 1
                
                self.logger.debug(f"Acquired {lock_type.value} lock on {key}: {lock_id}")
                return lock_id
            
            return None
    
    async def release_lock(self, lock_id: str) -> bool:
        """Release a lock."""
        
        with self._lock:
            if lock_id in self.locks:
                lock = self.locks[lock_id]
                
                # Verify ownership
                if lock.holder_id != self.agent_id:
                    self.logger.warning(f"Cannot release lock {lock_id}: not owner")
                    return False
                
                del self.locks[lock_id]
                self.stats["locks_released"] += 1
                
                # Notify waiting threads
                self._condition.notify_all()
                
                self.logger.debug(f"Released lock on {lock.key}: {lock_id}")
                return True
            
            return False
    
    async def with_lock(
        self,
        key: str,
        lock_type: LockType = LockType.EXCLUSIVE,
        timeout: Optional[float] = None
    ):
        """Context manager for acquiring and releasing locks."""
        
        class LockContext:
            def __init__(self, shared_memory, key, lock_type, timeout):
                self.shared_memory = shared_memory
                self.key = key
                self.lock_type = lock_type
                self.timeout = timeout
                self.lock_id = None
            
            async def __aenter__(self):
                self.lock_id = await self.shared_memory.acquire_lock(
                    self.key, self.lock_type, self.timeout
                )
                if not self.lock_id:
                    raise RuntimeError(f"Failed to acquire lock on {self.key}")
                return self.lock_id
            
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                if self.lock_id:
                    await self.shared_memory.release_lock(self.lock_id)
        
        return LockContext(self, key, lock_type, timeout)
    
    async def grant_permission(
        self,
        agent_id: str,
        key_pattern: str,
        access_mode: AccessMode,
        expires_in: Optional[int] = None
    ) -> None:
        """Grant access permission to an agent."""
        
        expires_at = None
        if expires_in:
            expires_at = datetime.now() + timedelta(seconds=expires_in)
        
        permission = AccessPermission(
            agent_id=agent_id,
            key_pattern=key_pattern,
            access_mode=access_mode,
            expires_at=expires_at
        )
        
        self.permissions[agent_id].append(permission)
        
        self.logger.info(f"Granted {access_mode.value} permission to {agent_id} for pattern: {key_pattern}")
    
    async def revoke_permission(self, agent_id: str, key_pattern: str) -> bool:
        """Revoke access permission from an agent."""
        
        if agent_id in self.permissions:
            original_count = len(self.permissions[agent_id])
            self.permissions[agent_id] = [
                perm for perm in self.permissions[agent_id]
                if perm.key_pattern != key_pattern
            ]
            
            removed = original_count - len(self.permissions[agent_id])
            if removed > 0:
                self.logger.info(f"Revoked permission from {agent_id} for pattern: {key_pattern}")
                return True
        
        return False
    
    def add_change_listener(self, key_pattern: str, callback: Callable) -> None:
        """Add a listener for memory changes."""
        self.change_listeners[key_pattern].append(callback)
        self.logger.debug(f"Added change listener for pattern: {key_pattern}")
    
    def add_access_listener(self, callback: Callable) -> None:
        """Add a listener for memory access events."""
        self.access_listeners.append(callback)
        self.logger.debug("Added access listener")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get shared memory statistics."""
        with self._lock:
            return {
                **self.stats,
                "memory_entries": len(self.memory),
                "active_locks": len(self.locks),
                "permissions_granted": sum(len(perms) for perms in self.permissions.values()),
                "cluster_nodes": len(self.cluster_nodes),
                "memory_usage_mb": self._calculate_memory_usage()
            }
    
    async def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory information."""
        with self._lock:
            entries_info = []
            
            for key, entry in self.memory.items():
                entries_info.append({
                    "key": key,
                    "version": entry.version,
                    "owner_id": entry.owner_id,
                    "access_count": entry.access_count,
                    "created_at": entry.created_at.isoformat(),
                    "updated_at": entry.updated_at.isoformat(),
                    "accessed_at": entry.accessed_at.isoformat(),
                    "ttl": entry.ttl,
                    "size_bytes": len(str(entry.value).encode())
                })
            
            locks_info = []
            for lock_id, lock in self.locks.items():
                locks_info.append({
                    "lock_id": lock_id,
                    "key": lock.key,
                    "lock_type": lock.lock_type.value,
                    "holder_id": lock.holder_id,
                    "acquired_at": lock.acquired_at.isoformat(),
                    "expires_at": lock.expires_at.isoformat() if lock.expires_at else None
                })
            
            return {
                "entries": entries_info,
                "locks": locks_info,
                "total_entries": len(self.memory),
                "total_locks": len(self.locks)
            }
    
    async def _check_read_permission(self, key: str) -> bool:
        """Check if the current agent has read permission for a key."""
        # Owner always has access
        if key in self.memory and self.memory[key].owner_id == self.agent_id:
            return True
        
        # Check granted permissions
        for permission in self.permissions.get(self.agent_id, []):
            if self._matches_pattern(key, permission.key_pattern):
                if permission.access_mode in [AccessMode.READ_ONLY, AccessMode.READ_WRITE]:
                    # Check expiration
                    if not permission.expires_at or permission.expires_at > datetime.now():
                        return True
        
        return False
    
    async def _check_write_permission(self, key: str) -> bool:
        """Check if the current agent has write permission for a key."""
        # Owner always has access
        if key in self.memory and self.memory[key].owner_id == self.agent_id:
            return True
        
        # Check granted permissions
        for permission in self.permissions.get(self.agent_id, []):
            if self._matches_pattern(key, permission.key_pattern):
                if permission.access_mode in [AccessMode.WRITE_ONLY, AccessMode.READ_WRITE, AccessMode.EXCLUSIVE]:
                    # Check expiration
                    if not permission.expires_at or permission.expires_at > datetime.now():
                        return True
        
        return False
    
    def _matches_pattern(self, key: str, pattern: str) -> bool:
        """Check if a key matches a pattern."""
        import re
        
        # Convert glob pattern to regex
        regex_pattern = pattern.replace("*", ".*").replace("?", ".")
        return bool(re.match(regex_pattern, key))
    
    async def _can_acquire_lock(self, key: str, lock_type: LockType) -> bool:
        """Check if a lock can be acquired on a key."""
        
        # Check existing locks on the key
        existing_locks = [lock for lock in self.locks.values() if lock.key == key]
        
        if not existing_locks:
            return True
        
        # Check lock compatibility
        for existing_lock in existing_locks:
            # Check if lock has expired
            if existing_lock.expires_at and existing_lock.expires_at < datetime.now():
                continue
            
            # Exclusive locks block everything
            if existing_lock.lock_type == LockType.EXCLUSIVE:
                return False
            
            # Requesting exclusive lock blocks if any other locks exist
            if lock_type == LockType.EXCLUSIVE:
                return False
            
            # Shared locks are compatible with other shared locks
            if lock_type == LockType.SHARED and existing_lock.lock_type == LockType.SHARED:
                continue
            
            # Other combinations are not compatible
            return False
        
        return True
    
    async def _notify_change_listeners(self, key: str, operation: str, entry: MemoryEntry) -> None:
        """Notify change listeners about memory modifications."""
        
        for pattern, listeners in self.change_listeners.items():
            if self._matches_pattern(key, pattern):
                for listener in listeners:
                    try:
                        await listener(key, operation, entry)
                    except Exception as e:
                        self.logger.error(f"Error in change listener: {e}")
    
    async def _notify_access_listeners(self, key: str, operation: str, entry: MemoryEntry) -> None:
        """Notify access listeners about memory access."""
        
        for listener in self.access_listeners:
            try:
                await listener(key, operation, entry)
            except Exception as e:
                self.logger.error(f"Error in access listener: {e}")
    
    async def _replicate_immediately(self, key: str, entry: MemoryEntry) -> None:
        """Immediately replicate data to cluster nodes."""
        
        if not self.message_sender or not self.cluster_nodes:
            return
        
        replication_message = {
            "operation": "replicate",
            "key": key,
            "value": entry.value,
            "version": entry.version,
            "metadata": entry.metadata,
            "timestamp": datetime.now().isoformat()
        }
        
        for node_id in self.cluster_nodes:
            try:
                await self.message_sender(node_id, "memory_replication", replication_message)
                self.stats["replication_events"] += 1
            except Exception as e:
                self.logger.error(f"Failed to replicate to node {node_id}: {e}")
    
    async def _replicate_eventually(self, key: str, entry: MemoryEntry) -> None:
        """Eventually replicate data to cluster nodes."""
        
        # Add small delay for eventual consistency
        await asyncio.sleep(0.1)
        await self._replicate_immediately(key, entry)
    
    async def _replicate_deletion(self, key: str) -> None:
        """Replicate deletion to cluster nodes."""
        
        if not self.message_sender or not self.cluster_nodes:
            return
        
        deletion_message = {
            "operation": "delete",
            "key": key,
            "timestamp": datetime.now().isoformat()
        }
        
        for node_id in self.cluster_nodes:
            try:
                await self.message_sender(node_id, "memory_replication", deletion_message)
            except Exception as e:
                self.logger.error(f"Failed to replicate deletion to node {node_id}: {e}")
    
    async def _fetch_from_cluster(self, key: str) -> Optional[Any]:
        """Fetch data from cluster nodes for strong consistency."""
        
        if not self.message_sender or not self.cluster_nodes:
            return None
        
        # Query all nodes and return the most recent version
        responses = []
        
        for node_id in self.cluster_nodes:
            try:
                response = await self.message_sender(
                    node_id,
                    "memory_query",
                    {"key": key, "timestamp": datetime.now().isoformat()}
                )
                if response and response.get("found"):
                    responses.append(response)
            except Exception as e:
                self.logger.error(f"Failed to query node {node_id}: {e}")
        
        if responses:
            # Return the value with the highest version
            latest_response = max(responses, key=lambda r: r.get("version", 0))
            return latest_response.get("value")
        
        return None
    
    async def _release_all_locks(self) -> None:
        """Release all locks held by this agent."""
        
        locks_to_release = [
            lock_id for lock_id, lock in self.locks.items()
            if lock.holder_id == self.agent_id
        ]
        
        for lock_id in locks_to_release:
            await self.release_lock(lock_id)
    
    async def _cleanup_expired_entries(self) -> None:
        """Background task to clean up expired memory entries."""
        
        while True:
            try:
                current_time = datetime.now()
                expired_keys = []
                
                with self._lock:
                    for key, entry in self.memory.items():
                        if entry.ttl:
                            expiry_time = entry.created_at + timedelta(seconds=entry.ttl)
                            if current_time > expiry_time:
                                expired_keys.append(key)
                
                # Remove expired entries
                for key in expired_keys:
                    await self.delete(key)
                    self.logger.debug(f"Expired entry removed: {key}")
                
                await asyncio.sleep(60)  # Check every minute
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in cleanup task: {e}")
    
    async def _cleanup_expired_locks(self) -> None:
        """Background task to clean up expired locks."""
        
        while True:
            try:
                current_time = datetime.now()
                expired_locks = []
                
                with self._lock:
                    for lock_id, lock in self.locks.items():
                        if lock.expires_at and current_time > lock.expires_at:
                            expired_locks.append(lock_id)
                
                # Remove expired locks
                for lock_id in expired_locks:
                    if lock_id in self.locks:
                        del self.locks[lock_id]
                        self.logger.debug(f"Expired lock removed: {lock_id}")
                
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in lock cleanup: {e}")
    
    async def _heartbeat_cluster(self) -> None:
        """Send heartbeat to cluster nodes."""
        
        while True:
            try:
                if self.message_sender and self.cluster_nodes:
                    heartbeat_message = {
                        "agent_id": self.agent_id,
                        "timestamp": datetime.now().isoformat(),
                        "memory_entries": len(self.memory),
                        "active_locks": len(self.locks)
                    }
                    
                    for node_id in self.cluster_nodes:
                        try:
                            await self.message_sender(node_id, "memory_heartbeat", heartbeat_message)
                        except Exception as e:
                            self.logger.warning(f"Heartbeat failed to node {node_id}: {e}")
                
                await asyncio.sleep(30)  # Heartbeat every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in heartbeat: {e}")
    
    def _calculate_memory_usage(self) -> float:
        """Calculate approximate memory usage in MB."""
        
        total_size = 0
        
        for entry in self.memory.values():
            # Rough estimation of memory usage
            total_size += len(str(entry.value).encode())
            total_size += len(json.dumps(entry.metadata).encode())
        
        return total_size / (1024 * 1024)  # Convert to MB