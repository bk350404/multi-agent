"""
Database Query Tool - Database operations and queries.
"""
import asyncio
import sqlite3
import aiosqlite
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

from ..utils.logger import get_logger


class DatabaseQueryTool:
    """
    Database query tool for executing SQL queries and operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("database_query_tool")
        
        # Database configuration
        self.db_type = self.config.get("type", "sqlite")
        self.connection_string = self.config.get("connection_string", "data/database.db")
        self.pool_size = self.config.get("pool_size", 5)
        
        # Query configuration
        self.query_timeout = self.config.get("query_timeout", 30)
        self.max_results = self.config.get("max_results", 1000)
        
        # Connection
        self.connection: Optional[aiosqlite.Connection] = None
        
        self.logger.info(f"Database query tool initialized ({self.db_type})")
    
    async def initialize(self) -> None:
        """Initialize database connection."""
        try:
            if self.db_type == "sqlite":
                # Create directory if needed
                db_path = Path(self.connection_string)
                db_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Connect to SQLite
                self.connection = await aiosqlite.connect(self.connection_string)
                
                # Enable foreign keys
                await self.connection.execute("PRAGMA foreign_keys = ON")
                await self.connection.commit()
                
            else:
                raise ValueError(f"Unsupported database type: {self.db_type}")
            
            self.logger.info("Database connection established")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {e}")
            raise
    
    async def execute_query(
        self,
        query: str,
        parameters: Optional[Union[List, Dict]] = None,
        fetch: bool = True
    ) -> Dict[str, Any]:
        """
        Execute a SQL query.
        
        Args:
            query: SQL query string
            parameters: Query parameters
            fetch: Whether to fetch results
            
        Returns:
            Query results
        """
        if not self.connection:
            await self.initialize()
        
        try:
            start_time = datetime.now()
            
            # Execute query
            if parameters:
                cursor = await self.connection.execute(query, parameters)
            else:
                cursor = await self.connection.execute(query)
            
            result = {
                "success": True,
                "query": query,
                "execution_time": (datetime.now() - start_time).total_seconds(),
                "timestamp": datetime.now().isoformat()
            }
            
            if fetch:
                # Fetch results
                rows = await cursor.fetchall()
                
                # Get column names
                columns = [description[0] for description in cursor.description] if cursor.description else []
                
                # Convert to list of dictionaries
                data = []
                for row in rows[:self.max_results]:
                    data.append(dict(zip(columns, row)))
                
                result.update({
                    "data": data,
                    "row_count": len(data),
                    "columns": columns
                })
            else:
                # For non-fetch queries (INSERT, UPDATE, DELETE)
                await self.connection.commit()
                result.update({
                    "rows_affected": cursor.rowcount
                })
            
            self.logger.debug(f"Query executed successfully: {query[:100]}...")
            return result
            
        except Exception as e:
            self.logger.error(f"Query execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "query": query,
                "timestamp": datetime.now().isoformat()
            }
    
    async def select(
        self,
        table: str,
        columns: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        order_by: Optional[str] = None,
        limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Execute a SELECT query.
        
        Args:
            table: Table name
            columns: Columns to select
            where: WHERE conditions
            order_by: ORDER BY clause
            limit: LIMIT clause
            
        Returns:
            Query results
        """
        # Build query
        if columns:
            columns_str = ", ".join(columns)
        else:
            columns_str = "*"
        
        query = f"SELECT {columns_str} FROM {table}"
        parameters = []
        
        # Add WHERE clause
        if where:
            conditions = []
            for key, value in where.items():
                conditions.append(f"{key} = ?")
                parameters.append(value)
            query += f" WHERE {' AND '.join(conditions)}"
        
        # Add ORDER BY
        if order_by:
            query += f" ORDER BY {order_by}"
        
        # Add LIMIT
        if limit:
            query += f" LIMIT {limit}"
        
        return await self.execute_query(query, parameters)
    
    async def insert(
        self,
        table: str,
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute an INSERT query.
        
        Args:
            table: Table name
            data: Data to insert
            
        Returns:
            Query results
        """
        columns = list(data.keys())
        values = list(data.values())
        placeholders = ", ".join(["?" for _ in columns])
        
        query = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
        
        return await self.execute_query(query, values, fetch=False)
    
    async def update(
        self,
        table: str,
        data: Dict[str, Any],
        where: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute an UPDATE query.
        
        Args:
            table: Table name
            data: Data to update
            where: WHERE conditions
            
        Returns:
            Query results
        """
        # Build SET clause
        set_clauses = []
        parameters = []
        
        for key, value in data.items():
            set_clauses.append(f"{key} = ?")
            parameters.append(value)
        
        # Build WHERE clause
        where_clauses = []
        for key, value in where.items():
            where_clauses.append(f"{key} = ?")
            parameters.append(value)
        
        query = f"UPDATE {table} SET {', '.join(set_clauses)} WHERE {' AND '.join(where_clauses)}"
        
        return await self.execute_query(query, parameters, fetch=False)
    
    async def delete(
        self,
        table: str,
        where: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute a DELETE query.
        
        Args:
            table: Table name
            where: WHERE conditions
            
        Returns:
            Query results
        """
        # Build WHERE clause
        where_clauses = []
        parameters = []
        
        for key, value in where.items():
            where_clauses.append(f"{key} = ?")
            parameters.append(value)
        
        query = f"DELETE FROM {table} WHERE {' AND '.join(where_clauses)}"
        
        return await self.execute_query(query, parameters, fetch=False)
    
    async def create_table(
        self,
        table: str,
        columns: Dict[str, str],
        primary_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create a table.
        
        Args:
            table: Table name
            columns: Column definitions
            primary_key: Primary key column
            
        Returns:
            Query results
        """
        column_defs = []
        
        for name, data_type in columns.items():
            column_def = f"{name} {data_type}"
            if name == primary_key:
                column_def += " PRIMARY KEY"
            column_defs.append(column_def)
        
        query = f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(column_defs)})"
        
        return await self.execute_query(query, fetch=False)
    
    async def search_topic(self, topic: str) -> List[Dict[str, Any]]:
        """
        Search for a topic in the database.
        
        Args:
            topic: Topic to search for
            
        Returns:
            Search results
        """
        # This is a placeholder implementation
        # In practice, this would search across relevant tables
        try:
            # Example: search in a hypothetical 'documents' table
            result = await self.execute_query(
                "SELECT * FROM documents WHERE content LIKE ? LIMIT ?",
                [f"%{topic}%", self.max_results]
            )
            
            if result["success"]:
                return result["data"]
            else:
                return []
                
        except Exception as e:
            self.logger.error(f"Topic search failed: {e}")
            return []
    
    async def query(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Execute a general query with filters.
        
        Args:
            query: Query string
            filters: Query filters
            
        Returns:
            Query results
        """
        try:
            # This is a simplified implementation
            # In practice, this would build complex queries based on filters
            result = await self.execute_query(query)
            
            if result["success"]:
                return result["data"]
            else:
                return []
                
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return []
    
    async def get_table_info(self, table: str) -> Dict[str, Any]:
        """
        Get information about a table.
        
        Args:
            table: Table name
            
        Returns:
            Table information
        """
        try:
            if self.db_type == "sqlite":
                result = await self.execute_query(f"PRAGMA table_info({table})")
                
                if result["success"]:
                    return {
                        "table": table,
                        "columns": result["data"],
                        "exists": len(result["data"]) > 0
                    }
            
            return {"table": table, "exists": False}
            
        except Exception as e:
            self.logger.error(f"Failed to get table info: {e}")
            return {"table": table, "exists": False, "error": str(e)}
    
    async def close(self) -> None:
        """Close database connection."""
        try:
            if self.connection:
                await self.connection.close()
                self.connection = None
            
            self.logger.info("Database connection closed")
            
        except Exception as e:
            self.logger.error(f"Error closing database connection: {e}")