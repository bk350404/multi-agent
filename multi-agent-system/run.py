#!/usr/bin/env python3
"""
Run Script - Complete Multi-Agent System launcher with options
"""
import asyncio
import sys
import os
import argparse
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from main import MultiAgentSystem
from utils.logger import setup_logging


def create_directories():
    """Create necessary directories."""
    directories = [
        "data/logs",
        "data/vectors", 
        "data/models",
        "data/memory",
        "data/graphs",
        "workspace",
        "config/environments"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")


def print_banner():
    """Print system banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                    Multi-Agent System                        ║
    ║                                                              ║
    ║  🤖 Intelligent Agent Coordination                          ║
    ║  🧠 Advanced Memory Management                              ║
    ║  🔄 Distributed Communication                               ║
    ║  ⚡ Task Planning & Execution                               ║
    ║  📊 Learning & Adaptation                                   ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


async def run_system(config_path: str, log_level: str, environment: str):
    """Run the multi-agent system."""
    print(f"🚀 Starting Multi-Agent System...")
    print(f"📋 Environment: {environment}")
    print(f"📝 Log Level: {log_level}")
    print(f"⚙️  Config: {config_path}")
    
    # Setup logging
    setup_logging(
        level=log_level,
        log_dir="data/logs",
        enable_console=True,
        enable_file=True
    )
    
    # Create system instance
    system = MultiAgentSystem(config_path)
    
    try:
        print("\n📋 Initializing system components...")
        await system.initialize()
        
        print("✅ System initialized successfully!")
        
        # Print system status
        status = system.get_system_status()
        print(f"🎯 System Status: {status['system_status']['orchestrator_id']}")
        print(f"👥 Total Agents: {status['system_status']['total_agents']}")
        print(f"🏃 Active Agents: {status['system_status']['active_agents']}")
        print(f"🔄 Active Workflows: {status['system_status']['active_workflows']}")
        
        print("\n🎯 System is now running...")
        print("📡 Agents are ready to receive tasks")
        print("🔍 Monitor logs in data/logs/ directory")
        print("⚠️  Press Ctrl+C to stop the system")
        
        # Start the system
        await system.start()
        
    except KeyboardInterrupt:
        print("\n⚠️  Shutdown requested by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        print("\n🔄 Shutting down system...")
        await system.shutdown()
        print("✅ System shutdown complete")
        return 0


async def run_demo():
    """Run the demo."""
    print("🎪 Running Multi-Agent System Demo...")
    
    # Import and run demo
    try:
        from demo import main as demo_main
        await demo_main()
        return 0
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return 1


async def run_health_check():
    """Run health check."""
    print("🏥 Running Health Check...")
    
    try:
        # Import and run health check
        sys.path.insert(0, str(Path(__file__).parent / "scripts" / "maintenance"))
        from health_check import HealthChecker
        
        checker = HealthChecker()
        results = await checker.run_health_check()
        
        # Print results
        checker.print_summary()
        
        # Return appropriate exit code
        if results["overall_status"] in ["critical", "error", "unhealthy"]:
            return 1
        elif results["overall_status"] == "warning":
            return 2
        else:
            return 0
            
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return 1


async def initialize_system():
    """Initialize the system."""
    print("🔧 Initializing Multi-Agent System...")
    
    try:
        # Import and run initialization
        sys.path.insert(0, str(Path(__file__).parent / "scripts" / "setup"))
        from initialize_agents import AgentInitializer
        
        initializer = AgentInitializer()
        success = await initializer.initialize()
        
        if success:
            print("✅ System initialization completed successfully!")
            return 0
        else:
            print("❌ System initialization failed!")
            return 1
            
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent System Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                          # Run with default settings
  python run.py --demo                   # Run demo
  python run.py --health-check           # Run health check
  python run.py --initialize             # Initialize system
  python run.py --environment production # Run in production mode
  python run.py --log-level DEBUG        # Run with debug logging
        """
    )
    
    # Command options
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the system demo"
    )
    
    parser.add_argument(
        "--health-check",
        action="store_true", 
        help="Run system health check"
    )
    
    parser.add_argument(
        "--initialize",
        action="store_true",
        help="Initialize the system"
    )
    
    # Configuration options
    parser.add_argument(
        "--environment",
        choices=["development", "staging", "production"],
        default="development",
        help="Environment to run in (default: development)"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--config",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Create directories
    create_directories()
    
    # Determine config path
    if args.config:
        config_path = args.config
    else:
        config_path = f"config/environments/{args.environment}.yaml"
    
    # Run appropriate command
    try:
        if args.demo:
            exit_code = asyncio.run(run_demo())
        elif args.health_check:
            exit_code = asyncio.run(run_health_check())
        elif args.initialize:
            exit_code = asyncio.run(initialize_system())
        else:
            exit_code = asyncio.run(run_system(config_path, args.log_level, args.environment))
        
        sys.exit(exit_code)
        
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()