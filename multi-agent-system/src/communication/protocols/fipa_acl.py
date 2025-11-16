"""
FIPA-ACL Protocol - Foundation for Intelligent Physical Agents Agent Communication Language.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class Performative(Enum):
    """FIPA-ACL performatives (speech acts)."""
    ACCEPT_PROPOSAL = "accept-proposal"
    AGREE = "agree"
    CANCEL = "cancel"
    CFP = "cfp"  # Call for proposal
    CONFIRM = "confirm"
    DISCONFIRM = "disconfirm"
    FAILURE = "failure"
    INFORM = "inform"
    INFORM_IF = "inform-if"
    INFORM_REF = "inform-ref"
    NOT_UNDERSTOOD = "not-understood"
    PROPOSE = "propose"
    QUERY_IF = "query-if"
    QUERY_REF = "query-ref"
    REFUSE = "refuse"
    REJECT_PROPOSAL = "reject-proposal"
    REQUEST = "request"
    REQUEST_WHEN = "request-when"
    REQUEST_WHENEVER = "request-whenever"
    SUBSCRIBE = "subscribe"


@dataclass
class FIPAACLMessage:
    """FIPA-ACL message structure."""
    performative: Performative
    sender: str
    receiver: str
    content: Any
    language: str = "json"
    encoding: str = "utf-8"
    ontology: Optional[str] = None
    protocol: Optional[str] = None
    conversation_id: Optional[str] = None
    reply_with: Optional[str] = None
    in_reply_to: Optional[str] = None
    reply_by: Optional[datetime] = None
    timestamp: datetime = field(default_factory=datetime.now)


class FIPAACLProtocol:
    """
    FIPA-ACL protocol implementation for agent communication.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("fipa_acl_protocol")
        
        # Protocol configuration
        self.default_language = self.config.get("default_language", "json")
        self.default_encoding = self.config.get("default_encoding", "utf-8")
        self.validate_messages = self.config.get("validate_messages", True)
        
    def create_message(
        self,
        performative: Performative,
        sender: str,
        receiver: str,
        content: Any,
        **kwargs
    ) -> FIPAACLMessage:
        """
        Create a FIPA-ACL message.
        
        Args:
            performative: Message performative
            sender: Sender agent ID
            receiver: Receiver agent ID
            content: Message content
            **kwargs: Additional message parameters
            
        Returns:
            FIPA-ACL message
        """
        message = FIPAACLMessage(
            performative=performative,
            sender=sender,
            receiver=receiver,
            content=content,
            language=kwargs.get("language", self.default_language),
            encoding=kwargs.get("encoding", self.default_encoding),
            ontology=kwargs.get("ontology"),
            protocol=kwargs.get("protocol"),
            conversation_id=kwargs.get("conversation_id"),
            reply_with=kwargs.get("reply_with"),
            in_reply_to=kwargs.get("in_reply_to"),
            reply_by=kwargs.get("reply_by")
        )
        
        if self.validate_messages:
            self._validate_message(message)
        
        return message
    
    def parse_message(self, message_data: Dict[str, Any]) -> FIPAACLMessage:
        """
        Parse a message from dictionary format.
        
        Args:
            message_data: Message data dictionary
            
        Returns:
            FIPA-ACL message
        """
        try:
            performative = Performative(message_data["performative"])
            
            message = FIPAACLMessage(
                performative=performative,
                sender=message_data["sender"],
                receiver=message_data["receiver"],
                content=message_data["content"],
                language=message_data.get("language", self.default_language),
                encoding=message_data.get("encoding", self.default_encoding),
                ontology=message_data.get("ontology"),
                protocol=message_data.get("protocol"),
                conversation_id=message_data.get("conversation_id"),
                reply_with=message_data.get("reply_with"),
                in_reply_to=message_data.get("in_reply_to"),
                reply_by=self._parse_datetime(message_data.get("reply_by")),
                timestamp=self._parse_datetime(message_data.get("timestamp", datetime.now().isoformat()))
            )
            
            if self.validate_messages:
                self._validate_message(message)
            
            return message
            
        except Exception as e:
            self.logger.error(f"Failed to parse FIPA-ACL message: {e}")
            raise
    
    def serialize_message(self, message: FIPAACLMessage) -> Dict[str, Any]:
        """
        Serialize a FIPA-ACL message to dictionary format.
        
        Args:
            message: FIPA-ACL message
            
        Returns:
            Message dictionary
        """
        return {
            "performative": message.performative.value,
            "sender": message.sender,
            "receiver": message.receiver,
            "content": message.content,
            "language": message.language,
            "encoding": message.encoding,
            "ontology": message.ontology,
            "protocol": message.protocol,
            "conversation_id": message.conversation_id,
            "reply_with": message.reply_with,
            "in_reply_to": message.in_reply_to,
            "reply_by": message.reply_by.isoformat() if message.reply_by else None,
            "timestamp": message.timestamp.isoformat()
        }
    
    def create_inform(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create an INFORM message."""
        return self.create_message(Performative.INFORM, sender, receiver, content, **kwargs)
    
    def create_request(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a REQUEST message."""
        return self.create_message(Performative.REQUEST, sender, receiver, content, **kwargs)
    
    def create_cfp(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a CFP (Call for Proposal) message."""
        return self.create_message(Performative.CFP, sender, receiver, content, **kwargs)
    
    def create_propose(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a PROPOSE message."""
        return self.create_message(Performative.PROPOSE, sender, receiver, content, **kwargs)
    
    def create_accept_proposal(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create an ACCEPT-PROPOSAL message."""
        return self.create_message(Performative.ACCEPT_PROPOSAL, sender, receiver, content, **kwargs)
    
    def create_reject_proposal(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a REJECT-PROPOSAL message."""
        return self.create_message(Performative.REJECT_PROPOSAL, sender, receiver, content, **kwargs)
    
    def create_agree(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create an AGREE message."""
        return self.create_message(Performative.AGREE, sender, receiver, content, **kwargs)
    
    def create_refuse(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a REFUSE message."""
        return self.create_message(Performative.REFUSE, sender, receiver, content, **kwargs)
    
    def create_failure(self, sender: str, receiver: str, content: Any, **kwargs) -> FIPAACLMessage:
        """Create a FAILURE message."""
        return self.create_message(Performative.FAILURE, sender, receiver, content, **kwargs)
    
    def _validate_message(self, message: FIPAACLMessage) -> None:
        """Validate a FIPA-ACL message."""
        if not message.sender:
            raise ValueError("Message must have a sender")
        
        if not message.receiver:
            raise ValueError("Message must have a receiver")
        
        if message.content is None:
            raise ValueError("Message must have content")
        
        # Additional validation based on performative
        if message.performative in [Performative.ACCEPT_PROPOSAL, Performative.REJECT_PROPOSAL]:
            if not message.in_reply_to:
                self.logger.warning(f"{message.performative.value} message should have in_reply_to")
    
    def _parse_datetime(self, datetime_str: Optional[str]) -> Optional[datetime]:
        """Parse datetime string."""
        if not datetime_str:
            return None
        
        try:
            return datetime.fromisoformat(datetime_str.replace('Z', '+00:00'))
        except (ValueError, TypeError):
            return None