"""
API Client Tool - HTTP client for making API requests.
"""
import asyncio
import aiohttp
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin, urlparse

from ..utils.logger import get_logger


class APIClientTool:
    """
    HTTP API client tool for making requests to external services.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("api_client_tool")
        
        # Configuration
        self.timeout = self.config.get("timeout", 30)
        self.max_retries = self.config.get("max_retries", 3)
        self.retry_delay = self.config.get("retry_delay", 1)
        self.user_agent = self.config.get("user_agent", "MultiAgentSystem/1.0")
        
        # Default headers
        self.default_headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Content-Type": "application/json"
        }
        self.default_headers.update(self.config.get("default_headers", {}))
        
        # Authentication
        self.auth_config = self.config.get("authentication", {})
        
        # Rate limiting
        self.rate_limit = self.config.get("rate_limit", 100)  # requests per minute
        self.request_timestamps = []
        
        self.logger.info("API client tool initialized")
    
    async def make_request(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[Union[Dict[str, Any], str]] = None,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
        auth: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Make an HTTP request.
        
        Args:
            url: Request URL
            method: HTTP method
            headers: Request headers
            data: Request body data
            params: URL parameters
            timeout: Request timeout
            auth: Authentication credentials
            
        Returns:
            Response data
        """
        timeout = timeout or self.timeout
        headers = {**self.default_headers, **(headers or {})}
        
        try:
            # Rate limiting check
            await self._check_rate_limit()
            
            # Add authentication
            if auth or self.auth_config:
                headers.update(self._get_auth_headers(auth or self.auth_config))
            
            # Make request with retries
            for attempt in range(self.max_retries + 1):
                try:
                    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                        async with session.request(
                            method=method.upper(),
                            url=url,
                            headers=headers,
                            json=data if isinstance(data, dict) else None,
                            data=data if isinstance(data, str) else None,
                            params=params
                        ) as response:
                            
                            # Get response data
                            content_type = response.headers.get("content-type", "").lower()
                            
                            if "application/json" in content_type:
                                response_data = await response.json()
                            else:
                                response_data = await response.text()
                            
                            result = {
                                "status_code": response.status,
                                "headers": dict(response.headers),
                                "data": response_data,
                                "url": str(response.url),
                                "method": method.upper(),
                                "success": 200 <= response.status < 300,
                                "timestamp": datetime.now().isoformat()
                            }
                            
                            if result["success"]:
                                self.logger.debug(f"API request successful: {method} {url}")
                                return result
                            else:
                                self.logger.warning(f"API request failed: {response.status} {url}")
                                if attempt == self.max_retries:
                                    return result
                                
                except aiohttp.ClientError as e:
                    if attempt == self.max_retries:
                        return {
                            "status_code": 0,
                            "headers": {},
                            "data": None,
                            "url": url,
                            "method": method.upper(),
                            "success": False,
                            "error": str(e),
                            "timestamp": datetime.now().isoformat()
                        }
                
                # Wait before retry
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
            
        except Exception as e:
            self.logger.error(f"API request failed: {e}")
            return {
                "status_code": 0,
                "headers": {},
                "data": None,
                "url": url,
                "method": method.upper(),
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    async def get(self, url: str, **kwargs) -> Dict[str, Any]:
        """Make a GET request."""
        return await self.make_request(url, "GET", **kwargs)
    
    async def post(self, url: str, data: Optional[Union[Dict[str, Any], str]] = None, **kwargs) -> Dict[str, Any]:
        """Make a POST request."""
        return await self.make_request(url, "POST", data=data, **kwargs)
    
    async def put(self, url: str, data: Optional[Union[Dict[str, Any], str]] = None, **kwargs) -> Dict[str, Any]:
        """Make a PUT request."""
        return await self.make_request(url, "PUT", data=data, **kwargs)
    
    async def delete(self, url: str, **kwargs) -> Dict[str, Any]:
        """Make a DELETE request."""
        return await self.make_request(url, "DELETE", **kwargs)
    
    async def patch(self, url: str, data: Optional[Union[Dict[str, Any], str]] = None, **kwargs) -> Dict[str, Any]:
        """Make a PATCH request."""
        return await self.make_request(url, "PATCH", data=data, **kwargs)
    
    async def search(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Generic search method for APIs that support search.
        
        Args:
            query: Search query
            filters: Additional filters
            
        Returns:
            Search results
        """
        # This is a placeholder implementation
        # In practice, this would be customized for specific APIs
        return []
    
    async def research_topic(self, topic: str) -> List[Dict[str, Any]]:
        """
        Research a topic using configured APIs.
        
        Args:
            topic: Topic to research
            
        Returns:
            Research results
        """
        # This is a placeholder implementation
        # In practice, this would integrate with specific research APIs
        return []
    
    def _get_auth_headers(self, auth_config: Dict[str, str]) -> Dict[str, str]:
        """Get authentication headers based on configuration."""
        headers = {}
        
        auth_type = auth_config.get("type", "").lower()
        
        if auth_type == "api_key":
            key_name = auth_config.get("key_name", "X-API-Key")
            api_key = auth_config.get("api_key")
            if api_key:
                headers[key_name] = api_key
        
        elif auth_type == "bearer":
            token = auth_config.get("token")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        
        elif auth_type == "basic":
            username = auth_config.get("username")
            password = auth_config.get("password")
            if username and password:
                import base64
                credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
                headers["Authorization"] = f"Basic {credentials}"
        
        return headers
    
    async def _check_rate_limit(self) -> None:
        """Check and enforce rate limiting."""
        now = datetime.now().timestamp()
        
        # Remove timestamps older than 1 minute
        self.request_timestamps = [
            ts for ts in self.request_timestamps
            if now - ts < 60
        ]
        
        # Check if we're over the rate limit
        if len(self.request_timestamps) >= self.rate_limit:
            sleep_time = 60 - (now - self.request_timestamps[0])
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
        
        # Add current timestamp
        self.request_timestamps.append(now)