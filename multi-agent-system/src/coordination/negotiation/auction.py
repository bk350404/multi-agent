"""
Auction Protocol
Implementation of various auction mechanisms for multi-agent resource allocation.
"""
import asyncio
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Callable, Tuple
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class AuctionType(Enum):
    """Types of auctions."""
    ENGLISH = "english"  # Ascending price
    DUTCH = "dutch"  # Descending price
    SEALED_BID = "sealed_bid"  # First-price sealed bid
    VICKREY = "vickrey"  # Second-price sealed bid
    COMBINATORIAL = "combinatorial"  # Multiple items
    REVERSE = "reverse"  # Buyers compete, sellers choose


class AuctionStatus(Enum):
    """Status of an auction."""
    CREATED = "created"
    ACTIVE = "active"
    CLOSED = "closed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class BidType(Enum):
    """Types of bids."""
    REGULAR = "regular"
    PROXY = "proxy"  # Automatic bidding up to max
    COMBINATORIAL = "combinatorial"  # Bid on multiple items


@dataclass
class AuctionItem:
    """Represents an item being auctioned."""
    item_id: str
    name: str
    description: str
    category: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    reserve_price: Optional[float] = None
    starting_price: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AuctionBid:
    """Represents a bid in an auction."""
    bid_id: str
    auction_id: str
    bidder_id: str
    amount: float
    items: List[str] = field(default_factory=list)  # For combinatorial auctions
    bid_type: BidType = BidType.REGULAR
    max_amount: Optional[float] = None  # For proxy bids
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Auction:
    """Represents an auction."""
    auction_id: str
    title: str
    description: str
    auction_type: AuctionType
    auctioneer_id: str
    items: List[AuctionItem]
    status: AuctionStatus = AuctionStatus.CREATED
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: int = 3600  # Default 1 hour in seconds
    increment: float = 1.0  # Minimum bid increment
    current_price: Optional[float] = None
    current_winner: Optional[str] = None
    bids: List[AuctionBid] = field(default_factory=list)
    participants: Set[str] = field(default_factory=set)
    rules: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AuctionProtocol:
    """
    Implementation of various auction protocols for multi-agent systems.
    Supports different auction types and bidding strategies.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"auction_protocol.{agent_id}")
        
        # Protocol state
        self.hosted_auctions: Dict[str, Auction] = {}
        self.participated_auctions: Dict[str, Auction] = {}
        self.submitted_bids: Dict[str, AuctionBid] = {}
        self.won_auctions: List[str] = []
        
        # Configuration
        self.default_auction_duration = self.config.get("default_duration", 3600)
        self.auto_extend_threshold = self.config.get("auto_extend_threshold", 300)  # 5 minutes
        self.auto_extend_duration = self.config.get("auto_extend_duration", 600)  # 10 minutes
        self.max_concurrent_auctions = self.config.get("max_concurrent_auctions", 10)
        
        # Callbacks
        self.auction_notification_callback: Optional[Callable] = None
        self.bid_notification_callback: Optional[Callable] = None
        self.auction_end_callback: Optional[Callable] = None
        self.message_sender: Optional[Callable] = None
        
        # Background tasks
        self.background_tasks: Set[asyncio.Task] = set()
        
        # Statistics
        self.stats = {
            "auctions_hosted": 0,
            "auctions_participated": 0,
            "bids_submitted": 0,
            "auctions_won": 0,
            "total_spent": 0.0,
            "total_earned": 0.0,
            "average_winning_bid": 0.0,
            "success_rate": 0.0
        }
        
        self.logger.info(f"Auction Protocol initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the auction protocol."""
        # Start background monitoring tasks
        self.background_tasks.add(asyncio.create_task(self._monitor_auctions()))
        self.background_tasks.add(asyncio.create_task(self._process_proxy_bids()))
        
        self.logger.info("Auction Protocol initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the auction protocol."""
        # Cancel background tasks
        for task in self.background_tasks:
            task.cancel()
        
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info("Auction Protocol shutdown")
    
    def set_message_sender(self, callback: Callable) -> None:
        """Set the callback for sending messages."""
        self.message_sender = callback
    
    def set_auction_notification_callback(self, callback: Callable) -> None:
        """Set callback for auction notifications."""
        self.auction_notification_callback = callback
    
    def set_bid_notification_callback(self, callback: Callable) -> None:
        """Set callback for bid notifications."""
        self.bid_notification_callback = callback
    
    def set_auction_end_callback(self, callback: Callable) -> None:
        """Set callback for auction end events."""
        self.auction_end_callback = callback
    
    async def create_auction(
        self,
        title: str,
        description: str,
        items: List[AuctionItem],
        auction_type: AuctionType = AuctionType.ENGLISH,
        duration: Optional[int] = None,
        starting_price: Optional[float] = None,
        reserve_price: Optional[float] = None,
        increment: float = 1.0,
        rules: Optional[Dict[str, Any]] = None,
        participants: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a new auction."""
        
        if len(self.hosted_auctions) >= self.max_concurrent_auctions:
            raise ValueError("Maximum concurrent auctions reached")
        
        auction_id = str(uuid.uuid4())
        duration = duration or self.default_auction_duration
        
        # Set starting price for items if not specified
        for item in items:
            if item.starting_price is None and starting_price is not None:
                item.starting_price = starting_price
            if item.reserve_price is None and reserve_price is not None:
                item.reserve_price = reserve_price
        
        auction = Auction(
            auction_id=auction_id,
            title=title,
            description=description,
            auction_type=auction_type,
            auctioneer_id=self.agent_id,
            items=items,
            duration=duration,
            increment=increment,
            current_price=starting_price,
            rules=rules or {},
            metadata=metadata or {}
        )
        
        # Add participants if specified
        if participants:
            auction.participants.update(participants)
        
        self.hosted_auctions[auction_id] = auction
        self.stats["auctions_hosted"] += 1
        
        self.logger.info(f"Created auction {auction_id}: {title}")
        return auction_id
    
    async def start_auction(self, auction_id: str) -> bool:
        """Start an auction."""
        if auction_id not in self.hosted_auctions:
            self.logger.error(f"Auction {auction_id} not found")
            return False
        
        auction = self.hosted_auctions[auction_id]
        
        if auction.status != AuctionStatus.CREATED:
            self.logger.error(f"Auction {auction_id} cannot be started (status: {auction.status})")
            return False
        
        # Set auction timing
        auction.start_time = datetime.now()
        auction.end_time = auction.start_time + timedelta(seconds=auction.duration)
        auction.status = AuctionStatus.ACTIVE
        
        # Initialize current price based on auction type
        if auction.auction_type == AuctionType.ENGLISH:
            # Start with lowest starting price
            starting_prices = [item.starting_price for item in auction.items if item.starting_price]
            if starting_prices:
                auction.current_price = min(starting_prices)
        
        elif auction.auction_type == AuctionType.DUTCH:
            # Start with highest starting price
            starting_prices = [item.starting_price for item in auction.items if item.starting_price]
            if starting_prices:
                auction.current_price = max(starting_prices)
        
        # Notify participants
        await self._notify_auction_start(auction)
        
        self.logger.info(f"Started auction {auction_id}")
        return True
    
    async def submit_bid(
        self,
        auction_id: str,
        amount: float,
        items: Optional[List[str]] = None,
        bid_type: BidType = BidType.REGULAR,
        max_amount: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """Submit a bid to an auction."""
        
        # Find auction (could be hosted or participated)
        auction = None
        if auction_id in self.hosted_auctions:
            auction = self.hosted_auctions[auction_id]
        elif auction_id in self.participated_auctions:
            auction = self.participated_auctions[auction_id]
        else:
            self.logger.error(f"Auction {auction_id} not found")
            return None
        
        # Validate bid
        if not await self._validate_bid(auction, amount, items):
            return None
        
        bid_id = str(uuid.uuid4())
        
        # Create bid
        bid = AuctionBid(
            bid_id=bid_id,
            auction_id=auction_id,
            bidder_id=self.agent_id,
            amount=amount,
            items=items or [],
            bid_type=bid_type,
            max_amount=max_amount,
            metadata=metadata or {}
        )
        
        # Store bid
        self.submitted_bids[bid_id] = bid
        auction.bids.append(bid)
        auction.participants.add(self.agent_id)
        
        # Update auction state based on type
        await self._process_bid(auction, bid)
        
        # Notify auctioneer if we're not the auctioneer
        if auction.auctioneer_id != self.agent_id and self.message_sender:
            await self.message_sender(auction.auctioneer_id, "bid_submission", bid)
        
        # Notify other participants
        await self._notify_new_bid(auction, bid)
        
        self.stats["bids_submitted"] += 1
        self.logger.info(f"Submitted bid {bid_id} for auction {auction_id}: {amount}")
        
        return bid_id
    
    async def handle_auction_announcement(self, auction: Auction) -> None:
        """Handle auction announcement."""
        auction_id = auction.auction_id
        
        # Store participated auction
        self.participated_auctions[auction_id] = auction
        self.stats["auctions_participated"] += 1
        
        self.logger.info(f"Received auction announcement {auction_id}: {auction.title}")
        
        # Notify callback if available
        if self.auction_notification_callback:
            try:
                await self.auction_notification_callback(auction)
            except Exception as e:
                self.logger.error(f"Error in auction notification callback: {e}")
    
    async def handle_bid_submission(self, bid: AuctionBid) -> None:
        """Handle bid submission (for auctioneers)."""
        auction_id = bid.auction_id
        
        if auction_id not in self.hosted_auctions:
            self.logger.error(f"Received bid for unknown auction {auction_id}")
            return
        
        auction = self.hosted_auctions[auction_id]
        
        # Validate bid
        if not await self._validate_bid(auction, bid.amount, bid.items):
            await self._reject_bid(auction, bid, "Invalid bid")
            return
        
        # Add bid to auction
        auction.bids.append(bid)
        auction.participants.add(bid.bidder_id)
        
        # Process bid based on auction type
        await self._process_bid(auction, bid)
        
        # Notify other participants
        await self._notify_new_bid(auction, bid)
        
        self.logger.info(f"Received bid {bid.bid_id} for auction {auction_id}: {bid.amount}")
    
    async def _validate_bid(
        self,
        auction: Auction,
        amount: float,
        items: Optional[List[str]] = None
    ) -> bool:
        """Validate a bid."""
        
        # Check auction status
        if auction.status != AuctionStatus.ACTIVE:
            self.logger.error(f"Auction {auction.auction_id} is not active")
            return False
        
        # Check auction timing
        if auction.end_time and datetime.now() > auction.end_time:
            self.logger.error(f"Auction {auction.auction_id} has ended")
            return False
        
        # Check minimum bid amount
        if amount <= 0:
            self.logger.error("Bid amount must be positive")
            return False
        
        # Auction-type specific validation
        if auction.auction_type == AuctionType.ENGLISH:
            # Must be higher than current price + increment
            min_bid = (auction.current_price or 0) + auction.increment
            if amount < min_bid:
                self.logger.error(f"Bid must be at least {min_bid}")
                return False
        
        elif auction.auction_type == AuctionType.DUTCH:
            # Must match current price
            if auction.current_price and amount != auction.current_price:
                self.logger.error(f"Bid must match current price {auction.current_price}")
                return False
        
        # Check reserve price
        for item in auction.items:
            if item.reserve_price and amount < item.reserve_price:
                self.logger.error(f"Bid below reserve price {item.reserve_price}")
                return False
        
        return True
    
    async def _process_bid(self, auction: Auction, bid: AuctionBid) -> None:
        """Process a bid based on auction type."""
        
        if auction.auction_type == AuctionType.ENGLISH:
            # Update current price and winner
            if not auction.current_price or bid.amount > auction.current_price:
                auction.current_price = bid.amount
                auction.current_winner = bid.bidder_id
                
                # Check for auto-extension
                if auction.end_time:
                    time_remaining = (auction.end_time - datetime.now()).total_seconds()
                    if time_remaining < self.auto_extend_threshold:
                        auction.end_time += timedelta(seconds=self.auto_extend_duration)
                        await self._notify_auction_extended(auction)
        
        elif auction.auction_type == AuctionType.DUTCH:
            # First bid wins at current price
            auction.current_winner = bid.bidder_id
            await self._end_auction(auction)
        
        elif auction.auction_type in [AuctionType.SEALED_BID, AuctionType.VICKREY]:
            # Sealed bid auctions - no immediate processing
            pass
        
        elif auction.auction_type == AuctionType.COMBINATORIAL:
            # Complex combinatorial logic would go here
            pass
    
    async def _end_auction(self, auction: Auction) -> None:
        """End an auction and determine winner."""
        
        auction.status = AuctionStatus.CLOSED
        
        # Determine winner based on auction type
        if auction.auction_type == AuctionType.ENGLISH:
            # Winner already determined during bidding
            pass
        
        elif auction.auction_type == AuctionType.SEALED_BID:
            # Highest bid wins
            if auction.bids:
                winning_bid = max(auction.bids, key=lambda b: b.amount)
                auction.current_winner = winning_bid.bidder_id
                auction.current_price = winning_bid.amount
        
        elif auction.auction_type == AuctionType.VICKREY:
            # Second-price auction
            if len(auction.bids) >= 2:
                sorted_bids = sorted(auction.bids, key=lambda b: b.amount, reverse=True)
                auction.current_winner = sorted_bids[0].bidder_id
                auction.current_price = sorted_bids[1].amount  # Second highest price
            elif len(auction.bids) == 1:
                auction.current_winner = auction.bids[0].bidder_id
                auction.current_price = auction.bids[0].amount
        
        # Update statistics
        if auction.current_winner:
            if auction.current_winner == self.agent_id:
                self.stats["auctions_won"] += 1
                self.stats["total_spent"] += auction.current_price or 0
                self.won_auctions.append(auction.auction_id)
            
            if auction.auctioneer_id == self.agent_id:
                self.stats["total_earned"] += auction.current_price or 0
        
        # Notify participants
        await self._notify_auction_end(auction)
        
        # Execute callback
        if self.auction_end_callback:
            try:
                await self.auction_end_callback(auction)
            except Exception as e:
                self.logger.error(f"Error in auction end callback: {e}")
        
        auction.status = AuctionStatus.COMPLETED
        
        self.logger.info(f"Auction {auction.auction_id} ended. Winner: {auction.current_winner}, Price: {auction.current_price}")
    
    async def _notify_auction_start(self, auction: Auction) -> None:
        """Notify participants about auction start."""
        if not self.message_sender:
            return
        
        # Broadcast to participants or all agents
        if auction.participants:
            for participant_id in auction.participants:
                await self.message_sender(participant_id, "auction_start", auction)
        else:
            await self.message_sender("*", "auction_announcement", auction)
    
    async def _notify_new_bid(self, auction: Auction, bid: AuctionBid) -> None:
        """Notify participants about new bid."""
        if not self.message_sender:
            return
        
        bid_notification = {
            "auction_id": auction.auction_id,
            "current_price": auction.current_price,
            "current_winner": auction.current_winner,
            "bid_count": len(auction.bids),
            "time_remaining": (auction.end_time - datetime.now()).total_seconds() if auction.end_time else None
        }
        
        for participant_id in auction.participants:
            if participant_id != bid.bidder_id:  # Don't notify the bidder
                await self.message_sender(participant_id, "bid_update", bid_notification)
    
    async def _notify_auction_extended(self, auction: Auction) -> None:
        """Notify participants about auction extension."""
        if not self.message_sender:
            return
        
        extension_notification = {
            "auction_id": auction.auction_id,
            "new_end_time": auction.end_time.isoformat() if auction.end_time else None,
            "extended_by": self.auto_extend_duration
        }
        
        for participant_id in auction.participants:
            await self.message_sender(participant_id, "auction_extended", extension_notification)
    
    async def _notify_auction_end(self, auction: Auction) -> None:
        """Notify participants about auction end."""
        if not self.message_sender:
            return
        
        end_notification = {
            "auction_id": auction.auction_id,
            "winner": auction.current_winner,
            "winning_price": auction.current_price,
            "total_bids": len(auction.bids),
            "ended_at": datetime.now().isoformat()
        }
        
        for participant_id in auction.participants:
            await self.message_sender(participant_id, "auction_end", end_notification)
    
    async def _reject_bid(self, auction: Auction, bid: AuctionBid, reason: str) -> None:
        """Reject a bid."""
        if self.message_sender:
            await self.message_sender(bid.bidder_id, "bid_rejection", {
                "bid_id": bid.bid_id,
                "auction_id": auction.auction_id,
                "reason": reason,
                "rejected_at": datetime.now().isoformat()
            })
        
        self.logger.debug(f"Rejected bid {bid.bid_id}: {reason}")
    
    async def _monitor_auctions(self) -> None:
        """Monitor auction deadlines and status."""
        while True:
            try:
                current_time = datetime.now()
                
                # Check hosted auctions
                for auction_id, auction in list(self.hosted_auctions.items()):
                    if (auction.status == AuctionStatus.ACTIVE and 
                        auction.end_time and 
                        current_time >= auction.end_time):
                        
                        await self._end_auction(auction)
                
                # Check participated auctions
                for auction_id, auction in list(self.participated_auctions.items()):
                    if (auction.status == AuctionStatus.ACTIVE and 
                        auction.end_time and 
                        current_time >= auction.end_time):
                        
                        auction.status = AuctionStatus.CLOSED
                
                await asyncio.sleep(10)  # Check every 10 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in auction monitoring: {e}")
    
    async def _process_proxy_bids(self) -> None:
        """Process proxy bids automatically."""
        while True:
            try:
                # Check for proxy bids that need to be updated
                for bid_id, bid in self.submitted_bids.items():
                    if bid.bid_type == BidType.PROXY and bid.max_amount:
                        auction = None
                        
                        # Find the auction
                        if bid.auction_id in self.hosted_auctions:
                            auction = self.hosted_auctions[bid.auction_id]
                        elif bid.auction_id in self.participated_auctions:
                            auction = self.participated_auctions[bid.auction_id]
                        
                        if auction and auction.status == AuctionStatus.ACTIVE:
                            # Check if we need to increase our bid
                            if (auction.current_price and 
                                auction.current_winner != self.agent_id and
                                auction.current_price + auction.increment <= bid.max_amount):
                                
                                new_amount = auction.current_price + auction.increment
                                
                                # Submit new bid
                                await self.submit_bid(
                                    auction_id=bid.auction_id,
                                    amount=new_amount,
                                    items=bid.items,
                                    bid_type=BidType.PROXY,
                                    max_amount=bid.max_amount
                                )
                
                await asyncio.sleep(5)  # Check every 5 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in proxy bid processing: {e}")
    
    def get_auction_status(self, auction_id: str) -> Optional[Dict[str, Any]]:
        """Get status of an auction."""
        auction = None
        
        if auction_id in self.hosted_auctions:
            auction = self.hosted_auctions[auction_id]
        elif auction_id in self.participated_auctions:
            auction = self.participated_auctions[auction_id]
        
        if not auction:
            return None
        
        return {
            "auction_id": auction.auction_id,
            "title": auction.title,
            "status": auction.status.value,
            "auction_type": auction.auction_type.value,
            "current_price": auction.current_price,
            "current_winner": auction.current_winner,
            "total_bids": len(auction.bids),
            "participants": len(auction.participants),
            "start_time": auction.start_time.isoformat() if auction.start_time else None,
            "end_time": auction.end_time.isoformat() if auction.end_time else None,
            "time_remaining": (auction.end_time - datetime.now()).total_seconds() if auction.end_time else None
        }
    
    def get_protocol_stats(self) -> Dict[str, Any]:
        """Get auction protocol statistics."""
        total_bids = len(self.submitted_bids)
        
        if total_bids > 0:
            success_rate = self.stats["auctions_won"] / total_bids
        else:
            success_rate = 0.0
        
        if self.stats["auctions_won"] > 0:
            avg_winning_bid = self.stats["total_spent"] / self.stats["auctions_won"]
        else:
            avg_winning_bid = 0.0
        
        return {
            **self.stats,
            "success_rate": success_rate,
            "average_winning_bid": avg_winning_bid,
            "active_hosted_auctions": len([a for a in self.hosted_auctions.values() if a.status == AuctionStatus.ACTIVE]),
            "active_participated_auctions": len([a for a in self.participated_auctions.values() if a.status == AuctionStatus.ACTIVE])
        }
    
    def list_auctions(
        self,
        status: Optional[AuctionStatus] = None,
        auction_type: Optional[AuctionType] = None,
        hosted_only: bool = False
    ) -> List[Dict[str, Any]]:
        """List auctions with optional filtering."""
        auctions = []
        
        # Add hosted auctions
        for auction in self.hosted_auctions.values():
            if status and auction.status != status:
                continue
            if auction_type and auction.auction_type != auction_type:
                continue
            
            auctions.append({
                "auction_id": auction.auction_id,
                "title": auction.title,
                "status": auction.status.value,
                "auction_type": auction.auction_type.value,
                "current_price": auction.current_price,
                "total_bids": len(auction.bids),
                "hosted": True,
                "created_at": auction.created_at.isoformat()
            })
        
        # Add participated auctions if not hosted_only
        if not hosted_only:
            for auction in self.participated_auctions.values():
                if status and auction.status != status:
                    continue
                if auction_type and auction.auction_type != auction_type:
                    continue
                
                auctions.append({
                    "auction_id": auction.auction_id,
                    "title": auction.title,
                    "status": auction.status.value,
                    "auction_type": auction.auction_type.value,
                    "current_price": auction.current_price,
                    "total_bids": len(auction.bids),
                    "hosted": False,
                    "created_at": auction.created_at.isoformat()
                })
        
        return sorted(auctions, key=lambda a: a["created_at"], reverse=True)