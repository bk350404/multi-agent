"""
FastAPI application for Multi-Agent System REST API.
"""
import asyncio
from contextlib import asynccontextmanager
from typing import Dict, Any
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from .middleware import AuthenticationMiddleware, RateLimitMiddleware, LoggingMiddleware
from .routes import agents, tasks, monitoring
from ...src.main import MultiAgentSystem
from ...src.utils.logger import setup_logging, get_logger


# Global system instance
system_instance: MultiAgentSystem = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global system_instance
    
    # Startup
    logger = get_logger("api")
    logger.info("Starting Multi-Agent System API")
    
    try:
        # Initialize the multi-agent system
        system_instance = MultiAgentSystem()
        await system_instance.initialize()
        
        # Store in app state
        app.state.system = system_instance
        
        logger.info("Multi-Agent System API started successfully")
        yield
        
    except Exception as e:
        logger.error(f"Failed to start API: {e}")
        raise
    finally:
        # Shutdown
        if system_instance:
            await system_instance.shutdown()
        logger.info("Multi-Agent System API shutdown complete")


def create_app(config: Dict[str, Any] = None) -> FastAPI:
    """Create and configure FastAPI application."""
    config = config or {}
    
    # Setup logging
    setup_logging(
        level=config.get("log_level", "INFO"),
        log_dir="data/logs/api"
    )
    
    # Create FastAPI app
    app = FastAPI(
        title="Multi-Agent System API",
        description="REST API for the Multi-Agent System",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.get("cors_origins", ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(LoggingMiddleware)
    
    if config.get("auth_enabled", False):
        app.add_middleware(AuthenticationMiddleware)
    
    if config.get("rate_limiting_enabled", True):
        app.add_middleware(RateLimitMiddleware)
    
    # Include routers
    app.include_router(agents.router, prefix="/api/v1/agents", tags=["agents"])
    app.include_router(tasks.router, prefix="/api/v1/tasks", tags=["tasks"])
    app.include_router(monitoring.router, prefix="/api/v1/monitoring", tags=["monitoring"])
    
    # Root endpoint
    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "Multi-Agent System API",
            "version": "1.0.0",
            "status": "running",
            "docs": "/docs"
        }
    
    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        try:
            if hasattr(app.state, 'system') and app.state.system:
                status = app.state.system.get_system_status()
                return {
                    "status": "healthy",
                    "system": status
                }
            else:
                return {
                    "status": "initializing",
                    "message": "System is starting up"
                }
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"System unhealthy: {str(e)}")
    
    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        """Global exception handler."""
        logger = get_logger("api")
        logger.error(f"Unhandled exception: {exc}")
        
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "message": "An unexpected error occurred"
            }
        )
    
    return app


def get_system() -> MultiAgentSystem:
    """Dependency to get the system instance."""
    global system_instance
    if not system_instance:
        raise HTTPException(status_code=503, detail="System not initialized")
    return system_instance


async def main():
    """Run the API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Agent System API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--log-level", default="info", help="Log level")
    
    args = parser.parse_args()
    
    # Create app
    app = create_app({
        "log_level": args.log_level.upper(),
        "cors_origins": ["*"],
        "auth_enabled": False,
        "rate_limiting_enabled": True
    })
    
    # Run server
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level
    )
    
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())