"""
Raft Consensus Algorithm
Implementation of the Raft consensus algorithm for distributed systems.
"""
import asyncio
import random
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Callable
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class NodeState(Enum):
    """Raft node states."""
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class LogEntryType(Enum):
    """Types of log entries."""
    COMMAND = "command"
    CONFIGURATION = "configuration"
    NO_OP = "no_op"


@dataclass
class LogEntry:
    """Represents a log entry in the Raft log."""
    index: int
    term: int
    entry_type: LogEntryType
    command: Any
    timestamp: datetime = field(default_factory=datetime.now)
    client_id: Optional[str] = None
    request_id: Optional[str] = None


@dataclass
class AppendEntriesRequest:
    """AppendEntries RPC request."""
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: List[LogEntry]
    leader_commit: int


@dataclass
class AppendEntriesResponse:
    """AppendEntries RPC response."""
    term: int
    success: bool
    match_index: Optional[int] = None
    conflict_index: Optional[int] = None
    conflict_term: Optional[int] = None


@dataclass
class RequestVoteRequest:
    """RequestVote RPC request."""
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass
class RequestVoteResponse:
    """RequestVote RPC response."""
    term: int
    vote_granted: bool


class RaftConsensus:
    """
    Implementation of the Raft consensus algorithm.
    Provides strong consistency and fault tolerance for distributed systems.
    """
    
    def __init__(
        self,
        node_id: str,
        cluster_nodes: List[str],
        config: Optional[Dict[str, Any]] = None
    ):
        self.node_id = node_id
        self.cluster_nodes = set(cluster_nodes)
        self.config = config or {}
        self.logger = get_logger(f"raft_consensus.{node_id}")
        
        # Raft state
        self.state = NodeState.FOLLOWER
        self.current_term = 0
        self.voted_for: Optional[str] = None
        self.log: List[LogEntry] = []
        
        # Volatile state on all servers
        self.commit_index = 0
        self.last_applied = 0
        
        # Volatile state on leaders
        self.next_index: Dict[str, int] = {}
        self.match_index: Dict[str, int] = {}
        
        # Configuration
        self.election_timeout_min = self.config.get("election_timeout_min", 150)  # ms
        self.election_timeout_max = self.config.get("election_timeout_max", 300)  # ms
        self.heartbeat_interval = self.config.get("heartbeat_interval", 50)  # ms
        self.max_entries_per_request = self.config.get("max_entries_per_request", 100)
        
        # Timers and tasks
        self.election_timer: Optional[asyncio.Task] = None
        self.heartbeat_timer: Optional[asyncio.Task] = None
        self.background_tasks: Set[asyncio.Task] = set()
        
        # Communication
        self.message_handlers: Dict[str, Callable] = {}
        self.send_message_callback: Optional[Callable] = None
        
        # State machine
        self.state_machine: Dict[str, Any] = {}
        self.state_machine_callbacks: List[Callable] = []
        
        # Statistics
        self.stats = {
            "elections_started": 0,
            "elections_won": 0,
            "votes_received": 0,
            "votes_granted": 0,
            "append_entries_sent": 0,
            "append_entries_received": 0,
            "log_entries_committed": 0,
            "leadership_changes": 0
        }
        
        self.logger.info(f"Raft node {node_id} initialized with cluster: {cluster_nodes}")
    
    async def initialize(self) -> None:
        """Initialize the Raft node."""
        # Add initial no-op entry
        if not self.log:
            self.log.append(LogEntry(
                index=0,
                term=0,
                entry_type=LogEntryType.NO_OP,
                command=None
            ))
        
        # Start as follower
        await self._become_follower(0)
        
        # Start background tasks
        self.background_tasks.add(asyncio.create_task(self._apply_committed_entries()))
        
        self.logger.info(f"Raft node {self.node_id} initialized")
    
    async def shutdown(self) -> None:
        """Shutdown the Raft node."""
        # Cancel all timers and tasks
        if self.election_timer:
            self.election_timer.cancel()
        
        if self.heartbeat_timer:
            self.heartbeat_timer.cancel()
        
        for task in self.background_tasks:
            task.cancel()
        
        # Wait for tasks to complete
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)
        
        self.logger.info(f"Raft node {self.node_id} shutdown")
    
    def set_message_sender(self, callback: Callable) -> None:
        """Set the callback for sending messages to other nodes."""
        self.send_message_callback = callback
    
    def add_state_machine_callback(self, callback: Callable) -> None:
        """Add a callback for state machine updates."""
        self.state_machine_callbacks.append(callback)
    
    async def submit_command(self, command: Any, client_id: Optional[str] = None) -> Optional[str]:
        """Submit a command to the Raft cluster."""
        if self.state != NodeState.LEADER:
            self.logger.warning("Cannot submit command: not the leader")
            return None
        
        request_id = str(uuid.uuid4())
        
        # Create log entry
        entry = LogEntry(
            index=len(self.log),
            term=self.current_term,
            entry_type=LogEntryType.COMMAND,
            command=command,
            client_id=client_id,
            request_id=request_id
        )
        
        # Append to log
        self.log.append(entry)
        
        # Replicate to followers
        await self._replicate_entries()
        
        self.logger.info(f"Submitted command with request_id: {request_id}")
        return request_id
    
    async def handle_append_entries(self, request: AppendEntriesRequest) -> AppendEntriesResponse:
        """Handle AppendEntries RPC."""
        self.stats["append_entries_received"] += 1
        
        # Update term if necessary
        if request.term > self.current_term:
            await self._update_term(request.term)
            await self._become_follower(request.term)
        
        # Reject if term is outdated
        if request.term < self.current_term:
            return AppendEntriesResponse(
                term=self.current_term,
                success=False
            )
        
        # Reset election timer (valid leader)
        await self._reset_election_timer()
        
        # Check if we have the previous log entry
        if request.prev_log_index > 0:
            if (request.prev_log_index >= len(self.log) or
                self.log[request.prev_log_index].term != request.prev_log_term):
                
                # Find conflict information
                conflict_index = min(request.prev_log_index, len(self.log) - 1)
                conflict_term = self.log[conflict_index].term if conflict_index >= 0 else 0
                
                return AppendEntriesResponse(
                    term=self.current_term,
                    success=False,
                    conflict_index=conflict_index,
                    conflict_term=conflict_term
                )
        
        # Append new entries
        if request.entries:
            # Remove conflicting entries
            insert_index = request.prev_log_index + 1
            
            # Find first conflicting entry
            for i, entry in enumerate(request.entries):
                log_index = insert_index + i
                
                if log_index < len(self.log):
                    if self.log[log_index].term != entry.term:
                        # Remove conflicting entries
                        self.log = self.log[:log_index]
                        break
                else:
                    break
            
            # Append new entries
            for i, entry in enumerate(request.entries):
                log_index = insert_index + i
                
                if log_index >= len(self.log):
                    self.log.append(entry)
        
        # Update commit index
        if request.leader_commit > self.commit_index:
            self.commit_index = min(request.leader_commit, len(self.log) - 1)
        
        match_index = request.prev_log_index + len(request.entries)
        
        return AppendEntriesResponse(
            term=self.current_term,
            success=True,
            match_index=match_index
        )
    
    async def handle_request_vote(self, request: RequestVoteRequest) -> RequestVoteResponse:
        """Handle RequestVote RPC."""
        # Update term if necessary
        if request.term > self.current_term:
            await self._update_term(request.term)
            await self._become_follower(request.term)
        
        # Reject if term is outdated
        if request.term < self.current_term:
            return RequestVoteResponse(
                term=self.current_term,
                vote_granted=False
            )
        
        # Check if we can vote for this candidate
        can_vote = (
            (self.voted_for is None or self.voted_for == request.candidate_id) and
            self._is_log_up_to_date(request.last_log_index, request.last_log_term)
        )
        
        if can_vote:
            self.voted_for = request.candidate_id
            await self._reset_election_timer()
            self.stats["votes_granted"] += 1
            
            self.logger.debug(f"Granted vote to {request.candidate_id} for term {request.term}")
        
        return RequestVoteResponse(
            term=self.current_term,
            vote_granted=can_vote
        )
    
    async def handle_append_entries_response(
        self,
        node_id: str,
        response: AppendEntriesResponse
    ) -> None:
        """Handle AppendEntries response."""
        if self.state != NodeState.LEADER:
            return
        
        # Update term if necessary
        if response.term > self.current_term:
            await self._update_term(response.term)
            await self._become_follower(response.term)
            return
        
        if response.success:
            # Update next_index and match_index
            if response.match_index is not None:
                self.next_index[node_id] = response.match_index + 1
                self.match_index[node_id] = response.match_index
            
            # Check if we can advance commit_index
            await self._advance_commit_index()
            
        else:
            # Decrement next_index and retry
            if response.conflict_index is not None:
                # Fast backup using conflict information
                self.next_index[node_id] = response.conflict_index
            else:
                # Simple decrement
                self.next_index[node_id] = max(1, self.next_index[node_id] - 1)
            
            # Retry immediately
            await self._send_append_entries(node_id)
    
    async def handle_request_vote_response(
        self,
        node_id: str,
        response: RequestVoteResponse
    ) -> None:
        """Handle RequestVote response."""
        if self.state != NodeState.CANDIDATE:
            return
        
        # Update term if necessary
        if response.term > self.current_term:
            await self._update_term(response.term)
            await self._become_follower(response.term)
            return
        
        if response.vote_granted:
            self.stats["votes_received"] += 1
            
            # Count votes (including our own)
            votes_needed = len(self.cluster_nodes) // 2 + 1
            votes_received = self.stats["votes_received"] + 1  # +1 for our own vote
            
            if votes_received >= votes_needed:
                await self._become_leader()
    
    async def _become_follower(self, term: int) -> None:
        """Transition to follower state."""
        old_state = self.state
        self.state = NodeState.FOLLOWER
        self.current_term = term
        self.voted_for = None
        
        # Cancel heartbeat timer if leader
        if self.heartbeat_timer:
            self.heartbeat_timer.cancel()
            self.heartbeat_timer = None
        
        # Start election timer
        await self._reset_election_timer()
        
        if old_state != NodeState.FOLLOWER:
            self.stats["leadership_changes"] += 1
            self.logger.info(f"Became follower for term {term}")
    
    async def _become_candidate(self) -> None:
        """Transition to candidate state and start election."""
        self.state = NodeState.CANDIDATE
        self.current_term += 1
        self.voted_for = self.node_id
        self.stats["elections_started"] += 1
        self.stats["votes_received"] = 0  # Reset vote count
        
        # Cancel heartbeat timer
        if self.heartbeat_timer:
            self.heartbeat_timer.cancel()
            self.heartbeat_timer = None
        
        # Reset election timer
        await self._reset_election_timer()
        
        self.logger.info(f"Became candidate for term {self.current_term}")
        
        # Send RequestVote RPCs to all other nodes
        await self._send_request_votes()
    
    async def _become_leader(self) -> None:
        """Transition to leader state."""
        self.state = NodeState.LEADER
        self.stats["elections_won"] += 1
        self.stats["leadership_changes"] += 1
        
        # Cancel election timer
        if self.election_timer:
            self.election_timer.cancel()
            self.election_timer = None
        
        # Initialize leader state
        last_log_index = len(self.log) - 1
        for node_id in self.cluster_nodes:
            if node_id != self.node_id:
                self.next_index[node_id] = last_log_index + 1
                self.match_index[node_id] = 0
        
        # Send initial heartbeats
        await self._send_heartbeats()
        
        # Start heartbeat timer
        self.heartbeat_timer = asyncio.create_task(self._heartbeat_loop())
        
        self.logger.info(f"Became leader for term {self.current_term}")
        
        # Send no-op entry to commit entries from previous terms
        await self.submit_command(None)
    
    async def _send_request_votes(self) -> None:
        """Send RequestVote RPCs to all other nodes."""
        if not self.send_message_callback:
            return
        
        last_log_index = len(self.log) - 1
        last_log_term = self.log[last_log_index].term if last_log_index >= 0 else 0
        
        request = RequestVoteRequest(
            term=self.current_term,
            candidate_id=self.node_id,
            last_log_index=last_log_index,
            last_log_term=last_log_term
        )
        
        for node_id in self.cluster_nodes:
            if node_id != self.node_id:
                await self.send_message_callback(node_id, "request_vote", request)
    
    async def _send_heartbeats(self) -> None:
        """Send heartbeat (empty AppendEntries) to all followers."""
        for node_id in self.cluster_nodes:
            if node_id != self.node_id:
                await self._send_append_entries(node_id)
    
    async def _send_append_entries(self, node_id: str) -> None:
        """Send AppendEntries RPC to a specific node."""
        if not self.send_message_callback or self.state != NodeState.LEADER:
            return
        
        next_index = self.next_index.get(node_id, len(self.log))
        prev_log_index = next_index - 1
        prev_log_term = self.log[prev_log_index].term if prev_log_index >= 0 else 0
        
        # Determine entries to send
        entries = []
        if next_index < len(self.log):
            end_index = min(next_index + self.max_entries_per_request, len(self.log))
            entries = self.log[next_index:end_index]
        
        request = AppendEntriesRequest(
            term=self.current_term,
            leader_id=self.node_id,
            prev_log_index=prev_log_index,
            prev_log_term=prev_log_term,
            entries=entries,
            leader_commit=self.commit_index
        )
        
        await self.send_message_callback(node_id, "append_entries", request)
        self.stats["append_entries_sent"] += 1
    
    async def _replicate_entries(self) -> None:
        """Replicate log entries to all followers."""
        if self.state != NodeState.LEADER:
            return
        
        for node_id in self.cluster_nodes:
            if node_id != self.node_id:
                await self._send_append_entries(node_id)
    
    async def _advance_commit_index(self) -> None:
        """Advance commit index based on majority replication."""
        if self.state != NodeState.LEADER:
            return
        
        # Find the highest index replicated on a majority of servers
        for index in range(self.commit_index + 1, len(self.log)):
            # Count replicas (including leader)
            replica_count = 1  # Leader always has the entry
            
            for node_id in self.cluster_nodes:
                if node_id != self.node_id:
                    if self.match_index.get(node_id, 0) >= index:
                        replica_count += 1
            
            # Check if majority has replicated this entry
            majority = len(self.cluster_nodes) // 2 + 1
            
            if replica_count >= majority and self.log[index].term == self.current_term:
                self.commit_index = index
                self.stats["log_entries_committed"] += 1
            else:
                break  # Entries must be committed in order
    
    async def _apply_committed_entries(self) -> None:
        """Background task to apply committed entries to state machine."""
        while True:
            try:
                if self.last_applied < self.commit_index:
                    self.last_applied += 1
                    entry = self.log[self.last_applied]
                    
                    if entry.entry_type == LogEntryType.COMMAND and entry.command is not None:
                        # Apply to state machine
                        await self._apply_to_state_machine(entry)
                        
                        self.logger.debug(f"Applied entry {self.last_applied} to state machine")
                
                await asyncio.sleep(0.01)  # Small delay to prevent busy waiting
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error applying committed entries: {e}")
    
    async def _apply_to_state_machine(self, entry: LogEntry) -> None:
        """Apply a log entry to the state machine."""
        # Simple key-value store implementation
        command = entry.command
        
        if isinstance(command, dict):
            if command.get("operation") == "set":
                key = command.get("key")
                value = command.get("value")
                if key is not None:
                    self.state_machine[key] = value
            
            elif command.get("operation") == "delete":
                key = command.get("key")
                if key is not None and key in self.state_machine:
                    del self.state_machine[key]
        
        # Notify callbacks
        for callback in self.state_machine_callbacks:
            try:
                await callback(entry, self.state_machine)
            except Exception as e:
                self.logger.error(f"Error in state machine callback: {e}")
    
    async def _reset_election_timer(self) -> None:
        """Reset the election timeout timer."""
        if self.election_timer:
            self.election_timer.cancel()
        
        # Random timeout to avoid split votes
        timeout = random.uniform(
            self.election_timeout_min / 1000,
            self.election_timeout_max / 1000
        )
        
        self.election_timer = asyncio.create_task(self._election_timeout())
    
    async def _election_timeout(self) -> None:
        """Handle election timeout."""
        try:
            timeout = random.uniform(
                self.election_timeout_min / 1000,
                self.election_timeout_max / 1000
            )
            
            await asyncio.sleep(timeout)
            
            # Start election if we're still a follower or candidate
            if self.state in [NodeState.FOLLOWER, NodeState.CANDIDATE]:
                await self._become_candidate()
                
        except asyncio.CancelledError:
            pass
    
    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats as leader."""
        try:
            while self.state == NodeState.LEADER:
                await self._send_heartbeats()
                await asyncio.sleep(self.heartbeat_interval / 1000)
                
        except asyncio.CancelledError:
            pass
    
    async def _update_term(self, term: int) -> None:
        """Update current term and reset voted_for."""
        if term > self.current_term:
            self.current_term = term
            self.voted_for = None
            self.logger.debug(f"Updated term to {term}")
    
    def _is_log_up_to_date(self, last_log_index: int, last_log_term: int) -> bool:
        """Check if candidate's log is at least as up-to-date as ours."""
        our_last_index = len(self.log) - 1
        our_last_term = self.log[our_last_index].term if our_last_index >= 0 else 0
        
        # Compare terms first, then indices
        if last_log_term != our_last_term:
            return last_log_term > our_last_term
        
        return last_log_index >= our_last_index
    
    def get_state(self) -> Dict[str, Any]:
        """Get current Raft state."""
        return {
            "node_id": self.node_id,
            "state": self.state.value,
            "current_term": self.current_term,
            "voted_for": self.voted_for,
            "log_length": len(self.log),
            "commit_index": self.commit_index,
            "last_applied": self.last_applied,
            "cluster_size": len(self.cluster_nodes),
            "is_leader": self.state == NodeState.LEADER
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Raft statistics."""
        return {
            **self.stats,
            "state_machine_size": len(self.state_machine),
            "log_size": len(self.log),
            "current_state": self.state.value,
            "current_term": self.current_term
        }