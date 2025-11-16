"""
Agent Lifecycle Management
Handles the complete lifecycle of agents including initialization, startup, shutdown, and state transitions.
"""
import asyncio
import signal
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum
from dataclasses import dataclass

from ...utils.logger import get_logger


class LifecycleState(Enum):
    """Agent lifecycle states."""
    CREATED = "created"
    INITIALIZING = "initializing"
    INITIALIZED = "initialized"
    STARTING = "starting"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    RESUMING = "resuming"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
    TERMINATED = "terminated"


class LifecycleEvent(Enum):
    """Lifecycle events."""
    BEFORE_INIT = "before_init"
    AFTER_INIT = "after_init"
    BEFORE_START = "before_start"
    AFTER_START = "after_start"
    BEFORE_PAUSE = "before_pause"
    AFTER_PAUSE = "after_pause"
    BEFORE_RESUME = "before_resume"
    AFTER_RESUME = "after_resume"
    BEFORE_STOP = "before_stop"
    AFTER_STOP = "after_stop"
    ON_ERROR = "on_error"
    ON_HEARTBEAT = "on_heartbeat"


@dataclass
class LifecycleTransition:
    """Represents a lifecycle state transition."""
    from_state: LifecycleState
    to_state: LifecycleState
    timestamp: datetime
    duration: float
    success: bool
    error: Optional[str] = None


class LifecycleHook:
    """Represents a lifecycle hook."""
    
    def __init__(
        self,
        event: LifecycleEvent,
        handler: Callable,
        priority: int = 0,
        async_handler: bool = True
    ):
        self.event = event
        self.handler = handler
        self.priority = priority
        self.async_handler = async_handler
        self.created_at = datetime.now()


class LifecycleManager:
    """
    Manages the complete lifecycle of an agent.
    Handles state transitions, hooks, health monitoring, and graceful shutdown.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"lifecycle.{agent_id}")
        
        # State management
        self.current_state = LifecycleState.CREATED
        self.previous_state: Optional[LifecycleState] = None
        self.state_history: List[LifecycleTransition] = []
        
        # Lifecycle hooks
        self.hooks: Dict[LifecycleEvent, List[LifecycleHook]] = {}
        
        # Health monitoring
        self.health_check_interval = self.config.get("health_check_interval", 30)
        self.heartbeat_interval = self.config.get("heartbeat_interval", 60)
        self.health_check_task: Optional[asyncio.Task] = None
        self.heartbeat_task: Optional[asyncio.Task] = None
        
        # Shutdown management
        self.shutdown_timeout = self.config.get("shutdown_timeout", 30)
        self.shutdown_event = asyncio.Event()
        self.shutdown_handlers: List[Callable] = []
        
        # Error handling
        self.error_count = 0
        self.max_errors = self.config.get("max_errors", 10)
        self.error_recovery_enabled = self.config.get("error_recovery", True)
        
        # Performance tracking
        self.start_time: Optional[datetime] = None
        self.uptime: timedelta = timedelta()
        self.state_durations: Dict[LifecycleState, float] = {}
        
        self.logger.debug(f"Lifecycle manager initialized for agent {agent_id}")
    
    async def initialize(self, init_handler: Optional[Callable] = None) -> bool:
        """Initialize the agent."""
        if self.current_state != LifecycleState.CREATED:
            self.logger.warning(f"Cannot initialize agent in state {self.current_state}")
            return False
        
        try:
            await self._transition_to_state(LifecycleState.INITIALIZING)
            
            # Execute before_init hooks
            await self._execute_hooks(LifecycleEvent.BEFORE_INIT)
            
            # Execute initialization handler
            if init_handler:
                if asyncio.iscoroutinefunction(init_handler):
                    await init_handler()
                else:
                    init_handler()
            
            # Execute after_init hooks
            await self._execute_hooks(LifecycleEvent.AFTER_INIT)
            
            await self._transition_to_state(LifecycleState.INITIALIZED)
            
            self.logger.info(f"Agent {self.agent_id} initialized successfully")
            return True
            
        except Exception as e:
            await self._handle_error(f"Initialization failed: {e}")
            return False
    
    async def start(self, start_handler: Optional[Callable] = None) -> bool:
        """Start the agent."""
        if self.current_state not in [LifecycleState.INITIALIZED, LifecycleState.STOPPED]:
            self.logger.warning(f"Cannot start agent in state {self.current_state}")
            return False
        
        try:
            await self._transition_to_state(LifecycleState.STARTING)
            
            # Execute before_start hooks
            await self._execute_hooks(LifecycleEvent.BEFORE_START)
            
            # Execute start handler
            if start_handler:
                if asyncio.iscoroutinefunction(start_handler):
                    await start_handler()
                else:
                    start_handler()
            
            # Start health monitoring
            await self._start_health_monitoring()
            
            # Execute after_start hooks
            await self._execute_hooks(LifecycleEvent.AFTER_START)
            
            await self._transition_to_state(LifecycleState.RUNNING)
            self.start_time = datetime.now()
            
            # Setup signal handlers for graceful shutdown
            self._setup_signal_handlers()
            
            self.logger.info(f"Agent {self.agent_id} started successfully")
            return True
            
        except Exception as e:
            await self._handle_error(f"Start failed: {e}")
            return False
    
    async def pause(self, pause_handler: Optional[Callable] = None) -> bool:
        """Pause the agent."""
        if self.current_state != LifecycleState.RUNNING:
            self.logger.warning(f"Cannot pause agent in state {self.current_state}")
            return False
        
        try:
            await self._transition_to_state(LifecycleState.PAUSING)
            
            # Execute before_pause hooks
            await self._execute_hooks(LifecycleEvent.BEFORE_PAUSE)
            
            # Execute pause handler
            if pause_handler:
                if asyncio.iscoroutinefunction(pause_handler):
                    await pause_handler()
                else:
                    pause_handler()
            
            # Pause health monitoring
            await self._pause_health_monitoring()
            
            # Execute after_pause hooks
            await self._execute_hooks(LifecycleEvent.AFTER_PAUSE)
            
            await self._transition_to_state(LifecycleState.PAUSED)
            
            self.logger.info(f"Agent {self.agent_id} paused")
            return True
            
        except Exception as e:
            await self._handle_error(f"Pause failed: {e}")
            return False
    
    async def resume(self, resume_handler: Optional[Callable] = None) -> bool:
        """Resume the agent from paused state."""
        if self.current_state != LifecycleState.PAUSED:
            self.logger.warning(f"Cannot resume agent in state {self.current_state}")
            return False
        
        try:
            await self._transition_to_state(LifecycleState.RESUMING)
            
            # Execute before_resume hooks
            await self._execute_hooks(LifecycleEvent.BEFORE_RESUME)
            
            # Execute resume handler
            if resume_handler:
                if asyncio.iscoroutinefunction(resume_handler):
                    await resume_handler()
                else:
                    resume_handler()
            
            # Resume health monitoring
            await self._resume_health_monitoring()
            
            # Execute after_resume hooks
            await self._execute_hooks(LifecycleEvent.AFTER_RESUME)
            
            await self._transition_to_state(LifecycleState.RUNNING)
            
            self.logger.info(f"Agent {self.agent_id} resumed")
            return True
            
        except Exception as e:
            await self._handle_error(f"Resume failed: {e}")
            return False
    
    async def stop(self, stop_handler: Optional[Callable] = None) -> bool:
        """Stop the agent."""
        if self.current_state in [LifecycleState.STOPPED, LifecycleState.TERMINATED]:
            self.logger.warning(f"Agent already in state {self.current_state}")
            return True
        
        try:
            await self._transition_to_state(LifecycleState.STOPPING)
            
            # Execute before_stop hooks
            await self._execute_hooks(LifecycleEvent.BEFORE_STOP)
            
            # Stop health monitoring
            await self._stop_health_monitoring()
            
            # Execute shutdown handlers
            for handler in self.shutdown_handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler()
                    else:
                        handler()
                except Exception as e:
                    self.logger.error(f"Shutdown handler failed: {e}")
            
            # Execute stop handler
            if stop_handler:
                if asyncio.iscoroutinefunction(stop_handler):
                    await stop_handler()
                else:
                    stop_handler()
            
            # Execute after_stop hooks
            await self._execute_hooks(LifecycleEvent.AFTER_STOP)
            
            await self._transition_to_state(LifecycleState.STOPPED)
            
            # Update uptime
            if self.start_time:
                self.uptime += datetime.now() - self.start_time
                self.start_time = None
            
            self.logger.info(f"Agent {self.agent_id} stopped")
            return True
            
        except Exception as e:
            await self._handle_error(f"Stop failed: {e}")
            return False
    
    async def terminate(self) -> None:
        """Forcefully terminate the agent."""
        self.logger.warning(f"Terminating agent {self.agent_id}")
        
        # Cancel all tasks
        await self._cancel_all_tasks()
        
        await self._transition_to_state(LifecycleState.TERMINATED)
        
        # Set shutdown event
        self.shutdown_event.set()
    
    def add_hook(
        self,
        event: LifecycleEvent,
        handler: Callable,
        priority: int = 0,
        async_handler: bool = True
    ) -> None:
        """Add a lifecycle hook."""
        hook = LifecycleHook(event, handler, priority, async_handler)
        
        if event not in self.hooks:
            self.hooks[event] = []
        
        self.hooks[event].append(hook)
        
        # Sort by priority (higher priority first)
        self.hooks[event].sort(key=lambda h: h.priority, reverse=True)
        
        self.logger.debug(f"Added {event.value} hook with priority {priority}")
    
    def remove_hook(self, event: LifecycleEvent, handler: Callable) -> bool:
        """Remove a lifecycle hook."""
        if event not in self.hooks:
            return False
        
        for i, hook in enumerate(self.hooks[event]):
            if hook.handler == handler:
                del self.hooks[event][i]
                self.logger.debug(f"Removed {event.value} hook")
                return True
        
        return False
    
    def add_shutdown_handler(self, handler: Callable) -> None:
        """Add a shutdown handler."""
        self.shutdown_handlers.append(handler)
        self.logger.debug("Added shutdown handler")
    
    def remove_shutdown_handler(self, handler: Callable) -> bool:
        """Remove a shutdown handler."""
        try:
            self.shutdown_handlers.remove(handler)
            self.logger.debug("Removed shutdown handler")
            return True
        except ValueError:
            return False
    
    async def wait_for_shutdown(self) -> None:
        """Wait for shutdown signal."""
        await self.shutdown_event.wait()
    
    def get_state(self) -> LifecycleState:
        """Get current lifecycle state."""
        return self.current_state
    
    def get_uptime(self) -> timedelta:
        """Get agent uptime."""
        current_uptime = self.uptime
        if self.start_time and self.current_state == LifecycleState.RUNNING:
            current_uptime += datetime.now() - self.start_time
        return current_uptime
    
    def get_state_history(self) -> List[LifecycleTransition]:
        """Get state transition history."""
        return self.state_history.copy()
    
    def get_lifecycle_stats(self) -> Dict[str, Any]:
        """Get lifecycle statistics."""
        total_uptime = self.get_uptime().total_seconds()
        
        return {
            "agent_id": self.agent_id,
            "current_state": self.current_state.value,
            "uptime_seconds": total_uptime,
            "error_count": self.error_count,
            "state_transitions": len(self.state_history),
            "state_durations": {
                state.value: duration for state, duration in self.state_durations.items()
            },
            "hooks_registered": sum(len(hooks) for hooks in self.hooks.values()),
            "shutdown_handlers": len(self.shutdown_handlers)
        }
    
    async def _transition_to_state(self, new_state: LifecycleState) -> None:
        """Transition to a new lifecycle state."""
        if self.current_state == new_state:
            return
        
        start_time = datetime.now()
        old_state = self.current_state
        
        try:
            # Update state duration for previous state
            if old_state in self.state_durations:
                self.state_durations[old_state] += (start_time - self._get_last_transition_time()).total_seconds()
            else:
                self.state_durations[old_state] = (start_time - self._get_last_transition_time()).total_seconds()
            
            # Update states
            self.previous_state = self.current_state
            self.current_state = new_state
            
            # Record transition
            transition = LifecycleTransition(
                from_state=old_state,
                to_state=new_state,
                timestamp=start_time,
                duration=0.0,  # Will be updated
                success=True
            )
            
            self.state_history.append(transition)
            
            # Update transition duration
            end_time = datetime.now()
            transition.duration = (end_time - start_time).total_seconds()
            
            self.logger.debug(f"State transition: {old_state.value} -> {new_state.value}")
            
        except Exception as e:
            # Record failed transition
            transition = LifecycleTransition(
                from_state=old_state,
                to_state=new_state,
                timestamp=start_time,
                duration=(datetime.now() - start_time).total_seconds(),
                success=False,
                error=str(e)
            )
            self.state_history.append(transition)
            
            self.logger.error(f"State transition failed: {old_state.value} -> {new_state.value}: {e}")
            raise
    
    async def _execute_hooks(self, event: LifecycleEvent) -> None:
        """Execute hooks for a lifecycle event."""
        if event not in self.hooks:
            return
        
        for hook in self.hooks[event]:
            try:
                if hook.async_handler:
                    await hook.handler()
                else:
                    hook.handler()
                    
            except Exception as e:
                self.logger.error(f"Hook execution failed for {event.value}: {e}")
                # Continue executing other hooks
    
    async def _start_health_monitoring(self) -> None:
        """Start health monitoring tasks."""
        if self.health_check_interval > 0:
            self.health_check_task = asyncio.create_task(self._health_check_loop())
        
        if self.heartbeat_interval > 0:
            self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
    
    async def _pause_health_monitoring(self) -> None:
        """Pause health monitoring tasks."""
        if self.health_check_task:
            self.health_check_task.cancel()
            try:
                await self.health_check_task
            except asyncio.CancelledError:
                pass
        
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass
    
    async def _resume_health_monitoring(self) -> None:
        """Resume health monitoring tasks."""
        await self._start_health_monitoring()
    
    async def _stop_health_monitoring(self) -> None:
        """Stop health monitoring tasks."""
        if self.health_check_task:
            self.health_check_task.cancel()
            try:
                await self.health_check_task
            except asyncio.CancelledError:
                pass
            self.health_check_task = None
        
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass
            self.heartbeat_task = None
    
    async def _health_check_loop(self) -> None:
        """Health check monitoring loop."""
        while self.current_state == LifecycleState.RUNNING:
            try:
                # Perform health check
                await self._perform_health_check()
                
                # Wait for next check
                await asyncio.sleep(self.health_check_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Health check failed: {e}")
                await self._handle_error(f"Health check error: {e}")
    
    async def _heartbeat_loop(self) -> None:
        """Heartbeat monitoring loop."""
        while self.current_state == LifecycleState.RUNNING:
            try:
                # Execute heartbeat hooks
                await self._execute_hooks(LifecycleEvent.ON_HEARTBEAT)
                
                # Wait for next heartbeat
                await asyncio.sleep(self.heartbeat_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Heartbeat failed: {e}")
    
    async def _perform_health_check(self) -> None:
        """Perform agent health check."""
        # Basic health checks
        if self.error_count > self.max_errors:
            raise RuntimeError(f"Too many errors: {self.error_count}")
        
        # Check if agent is responsive
        # This could include checking message queues, database connections, etc.
        
        self.logger.debug("Health check passed")
    
    async def _handle_error(self, error_message: str) -> None:
        """Handle lifecycle errors."""
        self.error_count += 1
        
        # Execute error hooks
        await self._execute_hooks(LifecycleEvent.ON_ERROR)
        
        # Transition to error state
        await self._transition_to_state(LifecycleState.ERROR)
        
        self.logger.error(f"Lifecycle error: {error_message}")
        
        # Attempt recovery if enabled
        if self.error_recovery_enabled and self.error_count <= self.max_errors:
            await self._attempt_recovery()
    
    async def _attempt_recovery(self) -> None:
        """Attempt to recover from error state."""
        try:
            self.logger.info("Attempting error recovery")
            
            # Simple recovery: try to return to previous state
            if self.previous_state and self.previous_state != LifecycleState.ERROR:
                await self._transition_to_state(self.previous_state)
                self.logger.info("Recovery successful")
            else:
                await self._transition_to_state(LifecycleState.STOPPED)
                self.logger.info("Recovery: transitioned to stopped state")
                
        except Exception as e:
            self.logger.error(f"Recovery failed: {e}")
            await self.terminate()
    
    def _setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}, initiating shutdown")
            asyncio.create_task(self.stop())
        
        try:
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
        except ValueError:
            # Signal handling not available (e.g., in threads)
            pass
    
    async def _cancel_all_tasks(self) -> None:
        """Cancel all running tasks."""
        tasks = [
            self.health_check_task,
            self.heartbeat_task
        ]
        
        for task in tasks:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
    
    def _get_last_transition_time(self) -> datetime:
        """Get the timestamp of the last state transition."""
        if self.state_history:
            return self.state_history[-1].timestamp
        else:
            # If no transitions yet, use a default time
            return datetime.now() - timedelta(seconds=1)