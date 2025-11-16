#!/usr/bin/env python3
"""
Agent Initialization Script - Initialize and configure agents for the multi-agent system.
"""
import asyncio
import sys
import os
from pathlib import Path
from typing import Dict, Any, List
import yaml
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from agents.orchestrator.coordinator import OrchestratorAgent
from agents.specialized.researcher_agent import ResearcherAgent
from agents.specialized.analyzer_agent import AnalyzerAgent
from agents.specialized.executor_agent import ExecutorAgent
from communication.message_bus import MessageBus, ChannelType
from memory.shared_memory import SharedMemory
from memory.vector_store import VectorStore
from utils.logger import setup_logging, get_logger


class AgentInitializer:
    """
    Handles initialization and configuration of all agents in the system.
    """
    
    def __init__(self, config_path: str = "config/environments/development.yaml"):
        self.config_path = config_path
        self.config = None
        self.logger = None
        
        # System components
        self.message_bus = None
        self.shared_memory = None
        
        # Agents
        self.orchestrator = None
        self.agents = {}
        
        # Initialization status
        self.initialized_components = []
        self.failed_components = []
    
    async def initialize(self) -> bool:
        """Initialize all agents and system components."""
        try:
            print("🚀 Starting Multi-Agent System Initialization...")
            
            # Load configuration
            await self._load_configuration()
            print("✅ Configuration loaded")
            
            # Setup logging
            await self._setup_logging()
            print("✅ Logging configured")
            
            # Initialize core components
            await self._initialize_message_bus()
            print("✅ Message bus initialized")
            
            await self._initialize_shared_memory()
            print("✅ Shared memory initialized")
            
            # Initialize agents
            await self._initialize_orchestrator()
            print("✅ Orchestrator agent initialized")
            
            await self._initialize_specialized_agents()
            print("✅ Specialized agents initialized")
            
            # Verify system health
            await self._verify_system_health()
            print("✅ System health verified")
            
            # Save initialization report
            await self._save_initialization_report()
            print("✅ Initialization report saved")
            
            print("\n🎉 Multi-Agent System initialization completed successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Initialization failed: {e}")
            if self.logger:
                self.logger.error(f"Initialization failed: {e}")
            return False
    
    async def _load_configuration(self) -> None:
        """Load system configuration."""
        config_file = Path(self.config_path)
        
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(config_file, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Validate required configuration sections
        required_sections = ['agents', 'message_bus', 'memory', 'logging']
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")
        
        self.initialized_components.append("configuration")
    
    async def _setup_logging(self) -> None:
        """Setup system logging."""
        logging_config = self.config.get('logging', {})
        
        setup_logging(
            level=logging_config.get('level', 'INFO'),
            log_dir=logging_config.get('log_dir', 'data/logs'),
            log_format=logging_config.get('format', 'text'),
            enable_console=logging_config.get('enable_console', True),
            enable_file=logging_config.get('enable_file', True)
        )
        
        self.logger = get_logger("agent_initializer")
        self.logger.info("Agent initialization started")
        
        self.initialized_components.append("logging")
    
    async def _initialize_message_bus(self) -> None:
        """Initialize the message bus."""
        try:
            bus_config = self.config['message_bus']
            channel_type = ChannelType(bus_config.get('type', 'memory'))
            
            self.message_bus = MessageBus(bus_config)
            await self.message_bus.initialize(channel_type)
            
            self.logger.info(f"Message bus initialized with {channel_type.value} channel")
            self.initialized_components.append("message_bus")
            
        except Exception as e:
            self.failed_components.append(("message_bus", str(e)))
            raise
    
    async def _initialize_shared_memory(self) -> None:
        """Initialize shared memory system."""
        try:
            memory_config = self.config['memory']['shared_memory']
            
            self.shared_memory = SharedMemory("system", memory_config)
            await self.shared_memory.initialize()
            
            # Set message sender for distributed operations
            if self.message_bus:
                self.shared_memory.set_message_sender(self._send_memory_message)
            
            self.logger.info("Shared memory system initialized")
            self.initialized_components.append("shared_memory")
            
        except Exception as e:
            self.failed_components.append(("shared_memory", str(e)))
            raise
    
    async def _initialize_orchestrator(self) -> None:
        """Initialize the orchestrator agent."""
        try:
            orchestrator_config = self.config['agents'].get('orchestrator', {})
            
            self.orchestrator = OrchestratorAgent(orchestrator_config)
            await self.orchestrator.initialize(self.message_bus)
            
            # Start heartbeat monitoring
            await self.orchestrator.start_heartbeat_monitoring()
            
            self.logger.info("Orchestrator agent initialized")
            self.initialized_components.append("orchestrator")
            
        except Exception as e:
            self.failed_components.append(("orchestrator", str(e)))
            raise
    
    async def _initialize_specialized_agents(self) -> None:
        """Initialize all specialized agents."""
        agent_configs = self.config['agents']
        
        # Initialize Researcher Agent
        if 'researcher' in agent_configs:
            await self._initialize_researcher_agent(agent_configs['researcher'])
        
        # Initialize Analyzer Agent
        if 'analyzer' in agent_configs:
            await self._initialize_analyzer_agent(agent_configs['analyzer'])
        
        # Initialize Executor Agent
        if 'executor' in agent_configs:
            await self._initialize_executor_agent(agent_configs['executor'])
        
        # Register all agents with orchestrator
        await self._register_agents_with_orchestrator()
    
    async def _initialize_researcher_agent(self, config: Dict[str, Any]) -> None:
        """Initialize the researcher agent."""
        try:
            researcher = ResearcherAgent(config)
            await researcher.initialize(self.message_bus)
            
            # Initialize vector store for research
            vector_config = self.config['memory'].get('vector_store', {})
            researcher.vector_store = VectorStore(f"researcher_{researcher.agent_id}", vector_config)
            await researcher.vector_store.initialize()
            
            self.agents['researcher'] = researcher
            self.logger.info("Researcher agent initialized")
            self.initialized_components.append("researcher_agent")
            
        except Exception as e:
            self.failed_components.append(("researcher_agent", str(e)))
            raise
    
    async def _initialize_analyzer_agent(self, config: Dict[str, Any]) -> None:
        """Initialize the analyzer agent."""
        try:
            analyzer = AnalyzerAgent(config)
            await analyzer.initialize(self.message_bus)
            
            # Initialize vector store for analysis
            vector_config = self.config['memory'].get('vector_store', {})
            analyzer.vector_store = VectorStore(f"analyzer_{analyzer.agent_id}", vector_config)
            await analyzer.vector_store.initialize()
            
            self.agents['analyzer'] = analyzer
            self.logger.info("Analyzer agent initialized")
            self.initialized_components.append("analyzer_agent")
            
        except Exception as e:
            self.failed_components.append(("analyzer_agent", str(e)))
            raise
    
    async def _initialize_executor_agent(self, config: Dict[str, Any]) -> None:
        """Initialize the executor agent."""
        try:
            executor = ExecutorAgent(config)
            await executor.initialize(self.message_bus)
            
            self.agents['executor'] = executor
            self.logger.info("Executor agent initialized")
            self.initialized_components.append("executor_agent")
            
        except Exception as e:
            self.failed_components.append(("executor_agent", str(e)))
            raise
    
    async def _register_agents_with_orchestrator(self) -> None:
        """Register all agents with the orchestrator."""
        try:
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
            
            self.logger.info(f"Registered {len(self.agents)} agents with orchestrator")
            self.initialized_components.append("agent_registration")
            
        except Exception as e:
            self.failed_components.append(("agent_registration", str(e)))
            raise
    
    async def _verify_system_health(self) -> None:
        """Verify system health after initialization."""
        try:
            health_checks = []
            
            # Check message bus
            if self.message_bus:
                metrics = self.message_bus.get_metrics()
                health_checks.append(("message_bus", "healthy", metrics))
            
            # Check orchestrator
            if self.orchestrator:
                status = self.orchestrator.get_status()
                health_checks.append(("orchestrator", status.get("state", "unknown"), status))
            
            # Check agents
            for agent_name, agent in self.agents.items():
                status = agent.get_status()
                health_checks.append((agent_name, status.get("state", "unknown"), status))
            
            # Check shared memory
            if self.shared_memory:
                stats = await self.shared_memory.get_stats()
                health_checks.append(("shared_memory", "healthy", stats))
            
            # Log health check results
            for component, state, details in health_checks:
                self.logger.info(f"Health check - {component}: {state}")
            
            self.initialized_components.append("health_verification")
            
        except Exception as e:
            self.failed_components.append(("health_verification", str(e)))
            raise
    
    async def _save_initialization_report(self) -> None:
        """Save initialization report to file."""
        try:
            report = {
                "initialization_timestamp": asyncio.get_event_loop().time(),
                "config_file": self.config_path,
                "initialized_components": self.initialized_components,
                "failed_components": self.failed_components,
                "agents": {
                    "orchestrator": {
                        "id": self.orchestrator.agent_id if self.orchestrator else None,
                        "name": self.orchestrator.name if self.orchestrator else None
                    },
                    "specialized": {
                        name: {
                            "id": agent.agent_id,
                            "name": agent.name,
                            "capabilities": len(agent.get_capabilities())
                        }
                        for name, agent in self.agents.items()
                    }
                },
                "system_status": {
                    "total_agents": len(self.agents) + (1 if self.orchestrator else 0),
                    "message_bus_active": self.message_bus is not None,
                    "shared_memory_active": self.shared_memory is not None
                }
            }
            
            # Create reports directory
            reports_dir = Path("data/reports")
            reports_dir.mkdir(parents=True, exist_ok=True)
            
            # Save report
            report_file = reports_dir / "initialization_report.json"
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)
            
            self.logger.info(f"Initialization report saved to {report_file}")
            
        except Exception as e:
            self.logger.warning(f"Failed to save initialization report: {e}")
    
    async def _send_memory_message(self, recipient_id: str, message_type: str, content: Dict[str, Any]) -> None:
        """Send memory-related messages through the message bus."""
        if self.message_bus:
            message = {
                "id": f"memory_{asyncio.get_event_loop().time()}",
                "sender_id": "shared_memory",
                "recipient_id": recipient_id,
                "type": message_type,
                "content": content,
                "timestamp": asyncio.get_event_loop().time()
            }
            await self.message_bus.publish(recipient_id, message)
    
    async def cleanup(self) -> None:
        """Cleanup resources."""
        try:
            if self.logger:
                self.logger.info("Starting cleanup...")
            
            # Shutdown agents
            for agent in self.agents.values():
                await agent.shutdown()
            
            if self.orchestrator:
                await self.orchestrator.shutdown()
            
            # Shutdown core components
            if self.shared_memory:
                await self.shared_memory.shutdown()
            
            if self.message_bus:
                await self.message_bus.shutdown()
            
            if self.logger:
                self.logger.info("Cleanup completed")
                
        except Exception as e:
            print(f"Error during cleanup: {e}")


async def main():
    """Main initialization function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Initialize Multi-Agent System")
    parser.add_argument(
        "--config",
        default="config/environments/development.yaml",
        help="Configuration file path"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify configuration without initializing"
    )
    
    args = parser.parse_args()
    
    initializer = AgentInitializer(args.config)
    
    try:
        if args.verify_only:
            await initializer._load_configuration()
            print("✅ Configuration is valid")
            return
        
        success = await initializer.initialize()
        
        if success:
            print("\n🎯 System is ready for operation!")
            print("You can now start the system with: python src/main.py")
            sys.exit(0)
        else:
            print("\n❌ Initialization failed. Check logs for details.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Initialization interrupted by user")
        await initializer.cleanup()
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        await initializer.cleanup()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())