"""
Communication package - Message passing and protocols for agents.
"""

from .message_bus import MessageBus, ChannelType, Message

__all__ = [
    "MessageBus",
    "ChannelType", 
    "Message"
]