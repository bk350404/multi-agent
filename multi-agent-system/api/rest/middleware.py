"""
Middleware for the REST API.
"""
import time
import json
from typing import Dict, Any, Optional
from fastapi import Request, Response, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from collections import defaultdict
from datetime import datetime, timedelta

from ...src.utils.logger import get_logger


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for request/response logging."""
    
    def __init__(self, app):
        super().__init__(app)
        self.logger = get_logger("api.middleware.logging")
    
    async def dispatch(self, request: Request, call_next):
        """Process request and log details."""
        start_time = time.time()
        
        # Log request
        self.logger.info(f"Request: {request.method} {request.url}")
        
        # Process request
        response = await call_next(request)
        
        # Calculate processing time
        process_time = time.time() - start_time
        
        # Log response
        self.logger.info(
            f"Response: {response.status_code} - {process_time:.3f}s"
        )
        
        # Add processing time header
        response.headers["X-Process-Time"] = str(process_time)
        
        return response


class AuthenticationMiddleware(BaseHTTPMiddleware):
    """Middleware for authentication."""
    
    def __init__(self, app):
        super().__init__(app)
        self.logger = get_logger("api.middleware.auth")
        
        # Paths that don't require authentication
        self.public_paths = {
            "/",
            "/health",
            "/docs",
            "/redoc",
            "/openapi.json"
        }
    
    async def dispatch(self, request: Request, call_next):
        """Authenticate requests."""
        # Skip authentication for public paths
        if request.url.path in self.public_paths:
            return await call_next(request)
        
        # Check for API key
        api_key = request.headers.get("X-API-Key")
        if not api_key:
            return JSONResponse(
                status_code=401,
                content={"error": "Missing API key"}
            )
        
        # Validate API key (simplified validation)
        if not self._validate_api_key(api_key):
            return JSONResponse(
                status_code=401,
                content={"error": "Invalid API key"}
            )
        
        # Add user info to request state
        request.state.user_id = self._get_user_from_api_key(api_key)
        
        return await call_next(request)
    
    def _validate_api_key(self, api_key: str) -> bool:
        """Validate API key."""
        # In production, this would check against a database
        valid_keys = {
            "test-key-123": "test-user",
            "admin-key-456": "admin-user"
        }
        return api_key in valid_keys
    
    def _get_user_from_api_key(self, api_key: str) -> str:
        """Get user ID from API key."""
        key_to_user = {
            "test-key-123": "test-user",
            "admin-key-456": "admin-user"
        }
        return key_to_user.get(api_key, "unknown")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Middleware for rate limiting."""
    
    def __init__(self, app):
        super().__init__(app)
        self.logger = get_logger("api.middleware.rate_limit")
        
        # Rate limiting configuration
        self.requests_per_minute = 100
        self.requests_per_hour = 1000
        
        # Storage for request counts
        self.minute_requests = defaultdict(list)
        self.hour_requests = defaultdict(list)
    
    async def dispatch(self, request: Request, call_next):
        """Apply rate limiting."""
        # Get client identifier
        client_id = self._get_client_id(request)
        
        # Check rate limits
        if self._is_rate_limited(client_id):
            return JSONResponse(
                status_code=429,
                content={
                    "error": "Rate limit exceeded",
                    "message": f"Maximum {self.requests_per_minute} requests per minute"
                }
            )
        
        # Record request
        self._record_request(client_id)
        
        # Process request
        response = await call_next(request)
        
        # Add rate limit headers
        remaining = self._get_remaining_requests(client_id)
        response.headers["X-RateLimit-Limit"] = str(self.requests_per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        
        return response
    
    def _get_client_id(self, request: Request) -> str:
        """Get client identifier for rate limiting."""
        # Try to get user ID from authentication
        if hasattr(request.state, 'user_id'):
            return f"user:{request.state.user_id}"
        
        # Fall back to IP address
        client_ip = request.client.host
        return f"ip:{client_ip}"
    
    def _is_rate_limited(self, client_id: str) -> bool:
        """Check if client is rate limited."""
        now = datetime.now()
        
        # Clean old requests
        self._clean_old_requests(client_id, now)
        
        # Check minute limit
        minute_count = len(self.minute_requests[client_id])
        if minute_count >= self.requests_per_minute:
            return True
        
        # Check hour limit
        hour_count = len(self.hour_requests[client_id])
        if hour_count >= self.requests_per_hour:
            return True
        
        return False
    
    def _record_request(self, client_id: str) -> None:
        """Record a request for rate limiting."""
        now = datetime.now()
        
        self.minute_requests[client_id].append(now)
        self.hour_requests[client_id].append(now)
    
    def _clean_old_requests(self, client_id: str, now: datetime) -> None:
        """Clean old requests from storage."""
        # Clean minute requests (older than 1 minute)
        minute_cutoff = now - timedelta(minutes=1)
        self.minute_requests[client_id] = [
            req_time for req_time in self.minute_requests[client_id]
            if req_time > minute_cutoff
        ]
        
        # Clean hour requests (older than 1 hour)
        hour_cutoff = now - timedelta(hours=1)
        self.hour_requests[client_id] = [
            req_time for req_time in self.hour_requests[client_id]
            if req_time > hour_cutoff
        ]
    
    def _get_remaining_requests(self, client_id: str) -> int:
        """Get remaining requests for client."""
        minute_count = len(self.minute_requests[client_id])
        return max(0, self.requests_per_minute - minute_count)


class CacheMiddleware(BaseHTTPMiddleware):
    """Middleware for response caching."""
    
    def __init__(self, app):
        super().__init__(app)
        self.logger = get_logger("api.middleware.cache")
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.cache_ttl = 300  # 5 minutes
    
    async def dispatch(self, request: Request, call_next):
        """Cache responses for GET requests."""
        # Only cache GET requests
        if request.method != "GET":
            return await call_next(request)
        
        # Generate cache key
        cache_key = self._generate_cache_key(request)
        
        # Check cache
        cached_response = self._get_cached_response(cache_key)
        if cached_response:
            self.logger.debug(f"Cache hit for {request.url}")
            return JSONResponse(
                content=cached_response["content"],
                status_code=cached_response["status_code"],
                headers={"X-Cache": "HIT"}
            )
        
        # Process request
        response = await call_next(request)
        
        # Cache successful responses
        if 200 <= response.status_code < 300:
            await self._cache_response(cache_key, response)
            response.headers["X-Cache"] = "MISS"
        
        return response
    
    def _generate_cache_key(self, request: Request) -> str:
        """Generate cache key for request."""
        return f"{request.method}:{request.url}"
    
    def _get_cached_response(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Get cached response if valid."""
        if cache_key not in self.cache:
            return None
        
        cached = self.cache[cache_key]
        
        # Check if expired
        if datetime.now() > cached["expires_at"]:
            del self.cache[cache_key]
            return None
        
        return cached
    
    async def _cache_response(self, cache_key: str, response: Response) -> None:
        """Cache response."""
        try:
            # Read response content
            content = None
            if hasattr(response, 'body'):
                content = json.loads(response.body.decode())
            
            # Store in cache
            self.cache[cache_key] = {
                "content": content,
                "status_code": response.status_code,
                "expires_at": datetime.now() + timedelta(seconds=self.cache_ttl)
            }
            
        except Exception as e:
            self.logger.warning(f"Failed to cache response: {e}")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Middleware for adding security headers."""
    
    async def dispatch(self, request: Request, call_next):
        """Add security headers to responses."""
        response = await call_next(request)
        
        # Add security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        
        return response