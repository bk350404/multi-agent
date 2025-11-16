"""
Main entry point for the Multi-Agent System.
"""
import asyncio
import signal
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import yaml
from pydantic import BaseModel

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

try:
    from agents.orchestrator.coordinator import OrchestratorAgent
    from agents.specialized.researcher_agent import ResearcherAgent
    from agents.specialized.analyzer_agent import AnalyzerAgent
    from agents.specialized.executor_agent import ExecutorAgent
    from agents.registry import AgentRegistry
    from communication.message_bus import MessageBus, ChannelType
    from utils.logger import setup_logging, get_logger
    from monitoring.metrics_collector import MetricsCollector
    from security.authentication import AuthenticationManager
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    
    from agents.orchestrator.coordinator import OrchestratorAgent
    from agents.specialized.researcher_agent import ResearcherAgent
    from agents.specialized.analyzer_agent import AnalyzerAgent
    from agents.specialized.executor_agent import ExecutorAgent
    from agents.registry import AgentRegistry
    from communication.message_bus import MessageBus, ChannelType
    from utils.logger import setup_logging, get_logger
    from monitoring.metrics_collector import MetricsCollector
    from security.authentication import AuthenticationManager


class SystemConfig(BaseModel):
    """System configuration model."""
    environment: str = "development"
    log_level: str = "INFO"
    message_bus: Dict[str, Any] = {}
    agents: Dict[str, Any] = {}
    security: Dict[str, Any] = {}
    monitoring: Dict[str, Any] = {}


class MultiAgentSystem:
    """
    Main Multi-Agent System orchestrator.
    Manages the lifecycle of all agents and system components.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config/environments/development.yaml"
        self.config: Optional[SystemConfig] = None
        self.logger = None
        
        # Core components
        self.message_bus: Optional[MessageBus] = None
        self.agent_registry: Optional[AgentRegistry] = None
        self.metrics_collector: Optional[MetricsCollector] = None
        self.auth_manager: Optional[AuthenticationManager] = None
        
        # Agents
        self.orchestrator: Optional[OrchestratorAgent] = None
        self.agents: Dict[str, Any] = {}
        
        # System state
        self.running = False
        self.shutdown_event = asyncio.Event()
        
    async def initialize(self) -> None:
        """Initialize the multi-agent system."""
        try:
            # Load configuration
            await self._load_config()
            
            # Setup logging
            setup_logging(
                level=self.config.log_level,
                log_dir="data/logs/system"
            )
            self.logger = get_logger("multi_agent_system")
            
            self.logger.info("Initializing Multi-Agent System")
            
            # Initialize core components
            await self._initialize_message_bus()
            await self._initialize_agent_registry()
            await self._initialize_security()
            await self._initialize_monitoring()
            
            # Initialize agents
            await self._initialize_orchestrator()
            await self._initialize_specialized_agents()
            
            # Setup signal handlers
            self._setup_signal_handlers()
            
            self.logger.info("Multi-Agent System initialization complete")
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"System initialization failed: {e}")
            else:
                print(f"System initialization failed: {e}")
            raise
    
    async def start(self) -> None:
        """Start the multi-agent system."""
        if not self.config:
            raise RuntimeError("System not initialized")
        
        self.logger.info("Starting Multi-Agent System")
        self.running = True
        
        try:
            # Start core components
            if self.metrics_collector:
                await self.metrics_collector.start()
            
            # Start orchestrator
            if self.orchestrator:
                orchestrator_task = asyncio.create_task(self.orchestrator.start())
            
            # Start specialized agents
            agent_tasks = []
            for agent in self.agents.values():
                task = asyncio.create_task(agent.start())
                agent_tasks.append(task)
            
            self.logger.info("All agents started successfully")
            
            # Wait for shutdown signal
            await self.shutdown_event.wait()
            
            # Cancel all tasks
            if 'orchestrator_task' in locals():
                orchestrator_task.cancel()
            
            for task in agent_tasks:
                task.cancel()
            
            # Wait for tasks to complete
            if 'orchestrator_task' in locals():
                try:
                    await orchestrator_task
                except asyncio.CancelledError:
                    pass
            
            for task in agent_tasks:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            
        except Exception as e:
            self.logger.error(f"Error during system operation: {e}")
            raise
        finally:
            await self.shutdown()
    
    async def shutdown(self) -> None:
        """Shutdown the multi-agent system gracefully."""
        if not self.running:
            return
        
        self.logger.info("Shutting down Multi-Agent System")
        self.running = False
        
        try:
            # Shutdown agents
            shutdown_tasks = []
            
            if self.orchestrator:
                shutdown_tasks.append(self.orchestrator.shutdown())
            
            for agent in self.agents.values():
                shutdown_tasks.append(agent.shutdown())
            
            # Wait for all agents to shutdown
            if shutdown_tasks:
                await asyncio.gather(*shutdown_tasks, return_exceptions=True)
            
            # Shutdown core components
            if self.metrics_collector:
                await self.metrics_collector.shutdown()
            
            if self.message_bus:
                await self.message_bus.shutdown()
            
            if self.agent_registry:
                await self.agent_registry.shutdown()
            
            self.logger.info("Multi-Agent System shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")
        finally:
            self.shutdown_event.set()
    
    async def _load_config(self) -> None:
        """Load system configuration from file."""
        try:
            config_file = Path(self.config_path)
            
            if not config_file.exists():
                # Create default config if it doesn't exist
                await self._create_default_config(config_file)
            
            with open(config_file, 'r') as f:
                config_data = yaml.safe_load(f)
            
            self.config = SystemConfig(**config_data)
            
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration: {e}")
    
    async def _create_default_config(self, config_file: Path) -> None:
        """Create default configuration file."""
        default_config = {
            "environment": "development",
            "log_level": "INFO",
            "message_bus": {
                "type": "memory",
                "redis": {
                    "host": "localhost",
                    "port": 6379,
                    "db": 0
                }
            },
            "agents": {
                "orchestrator": {
                    "coordination_strategy": "capability_based",
                    "heartbeat_timeout": 300
                },
                "researcher": {
                    "max_search_results": 10,
                    "research_depth": "medium",
                    "fact_checking": True
                },
                "analyzer": {
                    "analysis_timeout": 600,
                    "max_concurrent_analyses": 5
                },
                "executor": {
                    "execution_timeout": 1800,
                    "max_concurrent_executions": 3
                }
            },
            "security": {
                "authentication_enabled": False,
                "encryption_enabled": False,
                "rate_limiting": {
                    "enabled": True,
                    "requests_per_minute": 100
                }
            },
            "monitoring": {
                "metrics_enabled": True,
                "health_checks_enabled": True,
                "performance_tracking": True
            }
        }
        
        # Create config directory if it doesn't exist
        config_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_file, 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False)
    
    async def _initialize_message_bus(self) -> None:
        """Initialize the message bus."""
        bus_config = self.config.message_bus
        channel_type = ChannelType(bus_config.get("type", "memory"))
        
        self.message_bus = MessageBus(bus_config)
        await self.message_bus.initialize(channel_type)
        
        self.logger.info(f"Message bus initialized with {channel_type.value} channel")
    
    async def _initialize_agent_registry(self) -> None:
        """Initialize the agent registry."""
        self.agent_registry = AgentRegistry()
        await self.agent_registry.initialize()
        
        self.logger.info("Agent registry initialized")
    
    async def _initialize_security(self) -> None:
        """Initialize security components."""
        security_config = self.config.security
        
        if security_config.get("authentication_enabled", False):
            self.auth_manager = AuthenticationManager(security_config)
            await self.auth_manager.initialize()
            self.logger.info("Authentication manager initialized")
    
    async def _initialize_monitoring(self) -> None:
        """Initialize monitoring components."""
        monitoring_config = self.config.monitoring
        
        if monitoring_config.get("metrics_enabled", True):
            self.metrics_collector = MetricsCollector(monitoring_config)
            await self.metrics_collector.initialize()
            self.logger.info("Metrics collector initialized")
    
    async def _initialize_orchestrator(self) -> None:
        """Initialize the orchestrator agent."""
        orchestrator_config = self.config.agents.get("orchestrator", {})
        
        self.orchestrator = OrchestratorAgent(orchestrator_config)
        await self.orchestrator.initialize(self.message_bus)
        
        # Start heartbeat monitoring
        await self.orchestrator.start_heartbeat_monitoring()
        
        self.logger.info("Orchestrator agent initialized")
    
    async def _initialize_specialized_agents(self) -> None:
        """Initialize specialized agents."""
        agent_configs = self.config.agents
        
        # Initialize Researcher Agent
        if "researcher" in agent_configs:
            researcher = ResearcherAgent(agent_configs["researcher"])
            await researcher.initialize(self.message_bus)
            self.agents["researcher"] = researcher
            self.logger.info("Researcher agent initialized")
        
        # Initialize Analyzer Agent
        if "analyzer" in agent_configs:
            analyzer = AnalyzerAgent(agent_configs["analyzer"])
            await analyzer.initialize(self.message_bus)
            self.agents["analyzer"] = analyzer
            self.logger.info("Analyzer agent initialized")
        
        # Initialize Executor Agent
        if "executor" in agent_configs:
            executor = ExecutorAgent(agent_configs["executor"])
            await executor.initialize(self.message_bus)
            self.agents["executor"] = executor
            self.logger.info("Executor agent initialized")
        
        # Register all agents with orchestrator
        for agent_name, agent in self.agents.items():
            await agent.send_message(
                self.orchestrator.agent_id,
                {
                    "agent_id": agent.agent_id,
                    "agent_info": {
                        "name": agent.name,
                        "type": agent_name,
                        "capabilities": [cap.dict() for cap in agent.get_capabilities()]
                    }
                },
                "agent_registration"
            )
    
    def _setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}, initiating shutdown")
            asyncio.create_task(self._trigger_shutdown())
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    async def _trigger_shutdown(self) -> None:
        """Trigger system shutdown."""
        self.shutdown_event.set()
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status."""
        status = {
            "running": self.running,
            "environment": self.config.environment if self.config else "unknown",
            "agents": {}
        }
        
        if self.orchestrator:
            status["orchestrator"] = self.orchestrator.get_status()
        
        for name, agent in self.agents.items():
            status["agents"][name] = agent.get_status()
        
        if self.message_bus:
            status["message_bus"] = self.message_bus.get_metrics()
        
        return status


async def main():
    """Main entry point."""
    system = MultiAgentSystem()
    
    try:
        await system.initialize()
        await system.start()
    except KeyboardInterrupt:
        print("\nReceived interrupt signal")
    except Exception as e:
        print(f"System error: {e}")
        sys.exit(1)
    finally:
        await system.shutdown()


if __name__ == "__main__":
    # Run the system
    asyncio.run(main())