"""
Authentication Manager - Handles authentication and authorization.
"""
import asyncio
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from ..utils.logger import get_logger


class AuthenticationManager:
    """
    Manages authentication and authorization for the multi-agent system.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("authentication_manager")
        
        # Authentication storage
        self.users: Dict[str, Dict[str, Any]] = {}
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.api_keys: Dict[str, Dict[str, Any]] = {}
        
        # Configuration
        self.enabled = self.config.get("enabled", False)
        self.session_timeout = self.config.get("session_timeout", 3600)  # 1 hour
        
        self.logger.info("Authentication manager initialized")
    
    async def initialize(self) -> None:
        """Initialize the authentication manager."""
        if self.enabled:
            # Create default admin user
            await self._create_default_users()
            self.logger.info("Authentication manager started")
    
    async def authenticate_user(self, username: str, password: str) -> Optional[str]:
        """Authenticate a user and return session token."""
        if not self.enabled:
            return "default_session"
        
        user = self.users.get(username)
        if not user:
            return None
        
        # Verify password
        password_hash = self._hash_password(password, user["salt"])
        if password_hash != user["password_hash"]:
            return None
        
        # Create session
        session_token = secrets.token_urlsafe(32)
        self.sessions[session_token] = {
            "username": username,
            "created_at": datetime.now(),
            "expires_at": datetime.now() + timedelta(seconds=self.session_timeout)
        }
        
        self.logger.info(f"User {username} authenticated")
        return session_token
    
    async def validate_session(self, session_token: str) -> Optional[str]:
        """Validate a session token and return username."""
        if not self.enabled:
            return "default_user"
        
        session = self.sessions.get(session_token)
        if not session:
            return None
        
        # Check expiration
        if datetime.now() > session["expires_at"]:
            del self.sessions[session_token]
            return None
        
        return session["username"]
    
    async def create_api_key(self, username: str, name: str) -> Optional[str]:
        """Create an API key for a user."""
        if not self.enabled:
            return "default_api_key"
        
        if username not in self.users:
            return None
        
        api_key = secrets.token_urlsafe(32)
        self.api_keys[api_key] = {
            "username": username,
            "name": name,
            "created_at": datetime.now()
        }
        
        self.logger.info(f"API key created for {username}: {name}")
        return api_key
    
    async def validate_api_key(self, api_key: str) -> Optional[str]:
        """Validate an API key and return username."""
        if not self.enabled:
            return "default_user"
        
        key_info = self.api_keys.get(api_key)
        if not key_info:
            return None
        
        return key_info["username"]
    
    def _hash_password(self, password: str, salt: str) -> str:
        """Hash a password with salt."""
        return hashlib.pbkdf2_hex(password.encode(), salt.encode(), 100000)
    
    async def _create_default_users(self) -> None:
        """Create default users."""
        # Create admin user
        salt = secrets.token_hex(16)
        password_hash = self._hash_password("admin123", salt)
        
        self.users["admin"] = {
            "password_hash": password_hash,
            "salt": salt,
            "role": "admin",
            "created_at": datetime.now()
        }
        
        self.logger.info("Default admin user created (username: admin, password: admin123)")
    
    async def shutdown(self) -> None:
        """Shutdown the authentication manager."""
        self.logger.info("Authentication manager shutdown complete")