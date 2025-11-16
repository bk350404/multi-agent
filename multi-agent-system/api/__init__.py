"""
API package - REST, GraphQL, and WebSocket APIs for the Multi-Agent System.
"""

__version__ = "1.0.0"
__author__ = "Multi-Agent System Team"

from .rest.app import create_app
from .websocket.handlers import WebSocketManager

__all__ = [
    "create_app",
    "WebSocketManager"
]