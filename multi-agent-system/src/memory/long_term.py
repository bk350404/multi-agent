"""
Long-term Memory - Persistent memory storage for agents.
"""
import asyncio
import json
import sqlite3
import aiosqlite
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Union
from dataclasses import dataclass, field
import pickle
import hashlib
import threading

from ..utils.logger import get_logger


@dataclass
class LongTermEntry:
    """Represents an entry in long-term memory."""
    id: str
    key: str
    value: Any
    value_type: str
    created_at: datetime
    updated_at: datetime
    accessed_at: datetime
    access_count: int = 0
    importance: float = 1.0
    tags: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)
    compressed: bool = False


class LongTermMemory:
    """
    Persistent memory system for agents with SQLite backend.
    Supports compression, indexing, and efficient querying.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"long_term_memory.{agent_id}")
        
        # Configuration
        self.db_path = self.config.get("db_path", f"data/memory/{agent_id}_long_term.db")
        self.max_entries = self.config.get("max_entries", 100000)
        self.compression_threshold = self.config.get("compression_threshold", 1024)  # bytes
        self.auto_cleanup = self.config.get("auto_cleanup", True)
        self.cleanup_interval = self.config.get("cleanup_interval", 3600)  # 1 hour
        
        # Database connection
        self.db_connection: Optional[aiosqlite.Connection] = None
        
        # Background tasks
        self.cleanup_task: Optional[asyncio.Task] = None
        self.shutdown_event = asyncio.Event()
        
        # Thread safety for sync operations
        self._lock = threading.RLock()
        
        # Statistics
        self.stats = {
            "total_entries": 0,
            "compressed_entries": 0,
            "total_accesses": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "cleanup_operations": 0
        }
        
        self.logger.info(f"Long-term memory initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the long-term memory system."""
        try:
            # Create database directory
            import os
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
            # Connect to database
            self.db_connection = await aiosqlite.connect(self.db_path)
            
            # Create tables
            await self._create_tables()
            
            # Load statistics
            await self._load_stats()
            
            # Start background cleanup if enabled
            if self.auto_cleanup:
                self.cleanup_task = asyncio.create_task(self._background_cleanup())
            
            self.logger.info("Long-term memory system initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize long-term memory: {e}")
            raise
    
    async def _create_tables(self) -> None:
        """Create database tables."""
        await self.db_connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_entries (
                id TEXT PRIMARY KEY,
                key TEXT NOT NULL,
                value BLOB NOT NULL,
                value_type TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL,
                accessed_at TIMESTAMP NOT NULL,
                access_count INTEGER DEFAULT 0,
                importance REAL DEFAULT 1.0,
                compressed BOOLEAN DEFAULT FALSE,
                metadata TEXT
            )
        """)
        
        await self.db_connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_tags (
                entry_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (entry_id, tag),
                FOREIGN KEY (entry_id) REFERENCES memory_entries (id) ON DELETE CASCADE
            )
        """)
        
        # Create indices for better performance
        await self.db_connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_key ON memory_entries (key)
        """)
        
        await self.db_connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_created_at ON memory_entries (created_at)
        """)
        
        await self.db_connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_accessed_at ON memory_entries (accessed_at)
        """)
        
        await self.db_connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_importance ON memory_entries (importance)
        """)
        
        await self.db_connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_tags_tag ON memory_tags (tag)
        """)
        
        await self.db_connection.commit()
    
    async def put(
        self,
        key: str,
        value: Any,
        importance: float = 1.0,
        tags: Optional[Set[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store a value in long-term memory.
        
        Args:
            key: Memory key
            value: Value to store
            importance: Importance score (0.0 to 1.0)
            tags: Tags for categorization
            metadata: Additional metadata
            
        Returns:
            Entry ID
        """
        tags = tags or set()
        metadata = metadata or {}
        
        try:
            # Generate entry ID
            entry_id = self._generate_entry_id(key, value)
            
            # Serialize value
            serialized_value, value_type = self._serialize_value(value)
            
            # Compress if needed
            compressed = False
            if len(serialized_value) > self.compression_threshold:
                serialized_value = self._compress_data(serialized_value)
                compressed = True
            
            now = datetime.now()
            
            # Check if entry already exists
            existing_entry = await self._get_entry_by_key(key)
            
            if existing_entry:
                # Update existing entry
                await self.db_connection.execute("""
                    UPDATE memory_entries 
                    SET value = ?, value_type = ?, updated_at = ?, accessed_at = ?,
                        access_count = access_count + 1, importance = ?, compressed = ?, metadata = ?
                    WHERE key = ?
                """, (
                    serialized_value, value_type, now, now, importance, compressed,
                    json.dumps(metadata), key
                ))
                
                entry_id = existing_entry["id"]
            else:
                # Check capacity
                if await self._get_entry_count() >= self.max_entries:
                    await self._remove_least_important_entry()
                
                # Insert new entry
                await self.db_connection.execute("""
                    INSERT INTO memory_entries 
                    (id, key, value, value_type, created_at, updated_at, accessed_at, 
                     access_count, importance, compressed, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    entry_id, key, serialized_value, value_type, now, now, now,
                    1, importance, compressed, json.dumps(metadata)
                ))
                
                self.stats["total_entries"] += 1
                if compressed:
                    self.stats["compressed_entries"] += 1
            
            # Update tags
            await self._update_tags(entry_id, tags)
            
            await self.db_connection.commit()
            
            self.logger.debug(f"Stored key: {key} (ID: {entry_id}, compressed: {compressed})")
            return entry_id
            
        except Exception as e:
            self.logger.error(f"Failed to store key {key}: {e}")
            await self.db_connection.rollback()
            raise
    
    async def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a value from long-term memory.
        
        Args:
            key: Memory key
            
        Returns:
            Stored value or None if not found
        """
        try:
            entry = await self._get_entry_by_key(key)
            
            if not entry:
                self.stats["cache_misses"] += 1
                return None
            
            # Update access information
            await self.db_connection.execute("""
                UPDATE memory_entries 
                SET accessed_at = ?, access_count = access_count + 1
                WHERE id = ?
            """, (datetime.now(), entry["id"]))
            
            await self.db_connection.commit()
            
            # Deserialize value
            value = self._deserialize_value(entry["value"], entry["value_type"], entry["compressed"])
            
            self.stats["total_accesses"] += 1
            self.stats["cache_hits"] += 1
            
            self.logger.debug(f"Retrieved key: {key}")
            return value
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve key {key}: {e}")
            return None
    
    async def get_with_metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a value with its metadata.
        
        Args:
            key: Memory key
            
        Returns:
            Dictionary with value and metadata or None
        """
        try:
            entry = await self._get_entry_by_key(key)
            
            if not entry:
                return None
            
            # Update access information
            await self.db_connection.execute("""
                UPDATE memory_entries 
                SET accessed_at = ?, access_count = access_count + 1
                WHERE id = ?
            """, (datetime.now(), entry["id"]))
            
            await self.db_connection.commit()
            
            # Deserialize value
            value = self._deserialize_value(entry["value"], entry["value_type"], entry["compressed"])
            
            # Get tags
            tags = await self._get_entry_tags(entry["id"])
            
            return {
                "value": value,
                "id": entry["id"],
                "created_at": entry["created_at"],
                "updated_at": entry["updated_at"],
                "accessed_at": entry["accessed_at"],
                "access_count": entry["access_count"],
                "importance": entry["importance"],
                "tags": list(tags),
                "metadata": json.loads(entry["metadata"]) if entry["metadata"] else {}
            }
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve key with metadata {key}: {e}")
            return None
    
    async def delete(self, key: str) -> bool:
        """
        Delete a key from memory.
        
        Args:
            key: Memory key
            
        Returns:
            True if key was deleted, False if not found
        """
        try:
            cursor = await self.db_connection.execute("""
                DELETE FROM memory_entries WHERE key = ?
            """, (key,))
            
            await self.db_connection.commit()
            
            if cursor.rowcount > 0:
                self.stats["total_entries"] -= cursor.rowcount
                self.logger.debug(f"Deleted key: {key}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to delete key {key}: {e}")
            return False
    
    async def exists(self, key: str) -> bool:
        """
        Check if a key exists in memory.
        
        Args:
            key: Memory key
            
        Returns:
            True if key exists
        """
        try:
            cursor = await self.db_connection.execute("""
                SELECT 1 FROM memory_entries WHERE key = ? LIMIT 1
            """, (key,))
            
            result = await cursor.fetchone()
            return result is not None
            
        except Exception as e:
            self.logger.error(f"Failed to check existence of key {key}: {e}")
            return False
    
    async def keys(self, pattern: Optional[str] = None, limit: Optional[int] = None) -> List[str]:
        """
        Get all keys, optionally filtered by pattern.
        
        Args:
            pattern: Optional SQL LIKE pattern to filter keys
            limit: Maximum number of keys to return
            
        Returns:
            List of matching keys
        """
        try:
            if pattern:
                query = "SELECT key FROM memory_entries WHERE key LIKE ?"
                params = (pattern,)
            else:
                query = "SELECT key FROM memory_entries"
                params = ()
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor = await self.db_connection.execute(query, params)
            rows = await cursor.fetchall()
            
            return [row[0] for row in rows]
            
        except Exception as e:
            self.logger.error(f"Failed to get keys: {e}")
            return []
    
    async def get_by_tags(
        self,
        tags: Set[str],
        match_all: bool = False,
        limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Get all entries matching specified tags.
        
        Args:
            tags: Set of tags to match
            match_all: If True, entry must have all tags; if False, any tag
            limit: Maximum number of entries to return
            
        Returns:
            Dictionary of key-value pairs
        """
        try:
            if match_all:
                # Entry must have all specified tags
                placeholders = ",".join("?" * len(tags))
                query = f"""
                    SELECT e.key, e.value, e.value_type, e.compressed
                    FROM memory_entries e
                    WHERE e.id IN (
                        SELECT entry_id 
                        FROM memory_tags 
                        WHERE tag IN ({placeholders})
                        GROUP BY entry_id 
                        HAVING COUNT(DISTINCT tag) = ?
                    )
                """
                params = list(tags) + [len(tags)]
            else:
                # Entry must have at least one of the specified tags
                placeholders = ",".join("?" * len(tags))
                query = f"""
                    SELECT DISTINCT e.key, e.value, e.value_type, e.compressed
                    FROM memory_entries e
                    JOIN memory_tags t ON e.id = t.entry_id
                    WHERE t.tag IN ({placeholders})
                """
                params = list(tags)
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor = await self.db_connection.execute(query, params)
            rows = await cursor.fetchall()
            
            result = {}
            for row in rows:
                key = row[0]
                value = self._deserialize_value(row[1], row[2], row[3])
                result[key] = value
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to get entries by tags: {e}")
            return {}
    
    async def search(
        self,
        query: str,
        search_keys: bool = True,
        search_values: bool = False,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for entries matching a query.
        
        Args:
            query: Search query
            search_keys: Whether to search in keys
            search_values: Whether to search in values (expensive)
            limit: Maximum number of results
            
        Returns:
            List of matching entries
        """
        try:
            conditions = []
            params = []
            
            if search_keys:
                conditions.append("key LIKE ?")
                params.append(f"%{query}%")
            
            if search_values:
                # Only search in text values for performance
                conditions.append("(value_type = 'str' AND value LIKE ?)")
                params.append(f"%{query}%")
            
            if not conditions:
                return []
            
            sql_query = f"""
                SELECT key, value, value_type, compressed, created_at, importance
                FROM memory_entries 
                WHERE {' OR '.join(conditions)}
                ORDER BY importance DESC, accessed_at DESC
            """
            
            if limit:
                sql_query += f" LIMIT {limit}"
            
            cursor = await self.db_connection.execute(sql_query, params)
            rows = await cursor.fetchall()
            
            results = []
            for row in rows:
                value = self._deserialize_value(row[1], row[2], row[3])
                results.append({
                    "key": row[0],
                    "value": value,
                    "created_at": row[4],
                    "importance": row[5]
                })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to search: {e}")
            return []
    
    async def get_most_important(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the most important entries."""
        try:
            cursor = await self.db_connection.execute("""
                SELECT key, value, value_type, compressed, importance, access_count
                FROM memory_entries 
                ORDER BY importance DESC, access_count DESC
                LIMIT ?
            """, (limit,))
            
            rows = await cursor.fetchall()
            
            results = []
            for row in rows:
                value = self._deserialize_value(row[1], row[2], row[3])
                results.append({
                    "key": row[0],
                    "value": value,
                    "importance": row[4],
                    "access_count": row[5]
                })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get most important entries: {e}")
            return []
    
    async def get_recently_accessed(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the most recently accessed entries."""
        try:
            cursor = await self.db_connection.execute("""
                SELECT key, value, value_type, compressed, accessed_at, access_count
                FROM memory_entries 
                ORDER BY accessed_at DESC
                LIMIT ?
            """, (limit,))
            
            rows = await cursor.fetchall()
            
            results = []
            for row in rows:
                value = self._deserialize_value(row[1], row[2], row[3])
                results.append({
                    "key": row[0],
                    "value": value,
                    "accessed_at": row[4],
                    "access_count": row[5]
                })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get recently accessed entries: {e}")
            return []
    
    async def update_importance(self, key: str, importance: float) -> bool:
        """Update the importance score of an entry."""
        try:
            cursor = await self.db_connection.execute("""
                UPDATE memory_entries SET importance = ? WHERE key = ?
            """, (importance, key))
            
            await self.db_connection.commit()
            return cursor.rowcount > 0
            
        except Exception as e:
            self.logger.error(f"Failed to update importance for key {key}: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        try:
            # Get current counts
            cursor = await self.db_connection.execute("""
                SELECT 
                    COUNT(*) as total,
                    COUNT(CASE WHEN compressed = 1 THEN 1 END) as compressed,
                    AVG(importance) as avg_importance,
                    AVG(access_count) as avg_access_count
                FROM memory_entries
            """)
            
            row = await cursor.fetchone()
            
            if row:
                self.stats["total_entries"] = row[0]
                self.stats["compressed_entries"] = row[1]
                avg_importance = row[2] or 0
                avg_access_count = row[3] or 0
            else:
                avg_importance = 0
                avg_access_count = 0
            
            hit_rate = (self.stats["cache_hits"] / self.stats["total_accesses"]) if self.stats["total_accesses"] > 0 else 0
            
            return {
                **self.stats,
                "hit_rate": hit_rate,
                "average_importance": avg_importance,
                "average_access_count": avg_access_count,
                "memory_usage_percent": (self.stats["total_entries"] / self.max_entries) * 100
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return self.stats
    
    async def _get_entry_by_key(self, key: str) -> Optional[Dict[str, Any]]:
        """Get entry by key."""
        cursor = await self.db_connection.execute("""
            SELECT id, key, value, value_type, created_at, updated_at, accessed_at,
                   access_count, importance, compressed, metadata
            FROM memory_entries WHERE key = ?
        """, (key,))
        
        row = await cursor.fetchone()
        
        if row:
            return {
                "id": row[0],
                "key": row[1],
                "value": row[2],
                "value_type": row[3],
                "created_at": row[4],
                "updated_at": row[5],
                "accessed_at": row[6],
                "access_count": row[7],
                "importance": row[8],
                "compressed": row[9],
                "metadata": row[10]
            }
        
        return None
    
    async def _get_entry_tags(self, entry_id: str) -> Set[str]:
        """Get tags for an entry."""
        cursor = await self.db_connection.execute("""
            SELECT tag FROM memory_tags WHERE entry_id = ?
        """, (entry_id,))
        
        rows = await cursor.fetchall()
        return {row[0] for row in rows}
    
    async def _update_tags(self, entry_id: str, tags: Set[str]) -> None:
        """Update tags for an entry."""
        # Remove existing tags
        await self.db_connection.execute("""
            DELETE FROM memory_tags WHERE entry_id = ?
        """, (entry_id,))
        
        # Add new tags
        for tag in tags:
            await self.db_connection.execute("""
                INSERT INTO memory_tags (entry_id, tag) VALUES (?, ?)
            """, (entry_id, tag))
    
    async def _get_entry_count(self) -> int:
        """Get total number of entries."""
        cursor = await self.db_connection.execute("SELECT COUNT(*) FROM memory_entries")
        row = await cursor.fetchone()
        return row[0] if row else 0
    
    async def _remove_least_important_entry(self) -> None:
        """Remove the least important entry to make space."""
        cursor = await self.db_connection.execute("""
            DELETE FROM memory_entries 
            WHERE id = (
                SELECT id FROM memory_entries 
                ORDER BY importance ASC, accessed_at ASC 
                LIMIT 1
            )
        """)
        
        if cursor.rowcount > 0:
            self.stats["total_entries"] -= 1
            self.logger.debug("Removed least important entry")
    
    def _generate_entry_id(self, key: str, value: Any) -> str:
        """Generate a unique entry ID."""
        content = f"{key}:{str(value)[:100]}:{datetime.now().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _serialize_value(self, value: Any) -> tuple[bytes, str]:
        """Serialize a value for storage."""
        if isinstance(value, str):
            return value.encode('utf-8'), 'str'
        elif isinstance(value, (int, float)):
            return str(value).encode('utf-8'), 'number'
        elif isinstance(value, bool):
            return str(value).encode('utf-8'), 'bool'
        elif isinstance(value, (dict, list)):
            return json.dumps(value).encode('utf-8'), 'json'
        else:
            return pickle.dumps(value), 'pickle'
    
    def _deserialize_value(self, data: bytes, value_type: str, compressed: bool) -> Any:
        """Deserialize a value from storage."""
        if compressed:
            data = self._decompress_data(data)
        
        if value_type == 'str':
            return data.decode('utf-8')
        elif value_type == 'number':
            value_str = data.decode('utf-8')
            return int(value_str) if '.' not in value_str else float(value_str)
        elif value_type == 'bool':
            return data.decode('utf-8') == 'True'
        elif value_type == 'json':
            return json.loads(data.decode('utf-8'))
        elif value_type == 'pickle':
            return pickle.loads(data)
        else:
            return data
    
    def _compress_data(self, data: bytes) -> bytes:
        """Compress data using gzip."""
        import gzip
        return gzip.compress(data)
    
    def _decompress_data(self, data: bytes) -> bytes:
        """Decompress data using gzip."""
        import gzip
        return gzip.decompress(data)
    
    async def _load_stats(self) -> None:
        """Load statistics from database."""
        try:
            cursor = await self.db_connection.execute("""
                SELECT 
                    COUNT(*) as total,
                    COUNT(CASE WHEN compressed = 1 THEN 1 END) as compressed
                FROM memory_entries
            """)
            
            row = await cursor.fetchone()
            if row:
                self.stats["total_entries"] = row[0]
                self.stats["compressed_entries"] = row[1]
                
        except Exception as e:
            self.logger.warning(f"Failed to load stats: {e}")
    
    async def _background_cleanup(self) -> None:
        """Background task for maintenance operations."""
        while not self.shutdown_event.is_set():
            try:
                # Perform cleanup operations
                await self._vacuum_database()
                self.stats["cleanup_operations"] += 1
                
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
                self.logger.error(f"Error in background cleanup: {e}")
                await asyncio.sleep(300)  # Wait 5 minutes before retrying
    
    async def _vacuum_database(self) -> None:
        """Vacuum the database to reclaim space."""
        try:
            await self.db_connection.execute("VACUUM")
            await self.db_connection.commit()
            self.logger.debug("Database vacuumed")
        except Exception as e:
            self.logger.warning(f"Failed to vacuum database: {e}")
    
    async def clear(self) -> None:
        """Clear all entries from memory."""
        try:
            await self.db_connection.execute("DELETE FROM memory_entries")
            await self.db_connection.commit()
            
            # Reset statistics
            self.stats = {
                "total_entries": 0,
                "compressed_entries": 0,
                "total_accesses": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "cleanup_operations": 0
            }
            
            self.logger.info("Long-term memory cleared")
            
        except Exception as e:
            self.logger.error(f"Failed to clear memory: {e}")
    
    async def shutdown(self) -> None:
        """Shutdown the long-term memory system."""
        self.shutdown_event.set()
        
        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
        
        if self.db_connection:
            await self.db_connection.close()
        
        self.logger.info("Long-term memory shutdown complete")