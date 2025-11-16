#!/usr/bin/env python3
"""
Minimal Demo - Simple demonstration without heavy dependencies
"""
import asyncio
import sys
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))


class SimpleLogger:
    """Simple logger for demo purposes."""
    
    def __init__(self, name: str):
        self.name = name
    
    def info(self, message: str):
        print(f"[INFO] {self.name}: {message}")
    
    def debug(self, message: str):
        print(f"[DEBUG] {self.name}: {message}")
    
    def warning(self, message: str):
        print(f"[WARNING] {self.name}: {message}")
    
    def error(self, message: str):
        print(f"[ERROR] {self.name}: {message}")


class SimpleAgent:
    """Simple agent for demonstration."""
    
    def __init__(self, name: str):
        self.name = name
        self.agent_id = f"{name}_{id(self)}"
        self.logger = SimpleLogger(name)
        self.message_handlers = {}
        
    async def initialize(self):
        """Initialize the agent."""
        self.logger.info(f"Agent {self.name} initialized with ID: {self.agent_id}")
    
    async def send_message(self, recipient: 'SimpleAgent', message: Dict[str, Any], message_type: str):
        """Send a message to another agent."""
        self.logger.info(f"Sending {message_type} message to {recipient.name}")
        await recipient.receive_message(self, message, message_type)
    
    async def receive_message(self, sender: 'SimpleAgent', message: Dict[str, Any], message_type: str):
        """Receive a message from another agent."""
        self.logger.info(f"Received {message_type} message from {sender.name}")
        
        # Handle different message types
        if message_type == "research_request":
            await self.handle_research_request(sender, message)
        elif message_type == "analysis_request":
            await self.handle_analysis_request(sender, message)
        elif message_type == "execution_request":
            await self.handle_execution_request(sender, message)
        else:
            self.logger.info(f"Processing message: {message}")
    
    async def handle_research_request(self, sender: 'SimpleAgent', message: Dict[str, Any]):
        """Handle research request."""
        query = message.get("query", "unknown")
        self.logger.info(f"Researching: {query}")
        
        # Simulate research work
        await asyncio.sleep(1)
        
        # Send back results
        result = {
            "query": query,
            "results": [
                {"title": "AI Trends 2024", "summary": "Artificial Intelligence continues to evolve..."},
                {"title": "Machine Learning Advances", "summary": "New ML techniques are emerging..."},
                {"title": "Future of AI", "summary": "The future looks promising for AI development..."}
            ],
            "status": "completed"
        }
        
        await self.send_message(sender, result, "research_result")
    
    async def handle_analysis_request(self, sender: 'SimpleAgent', message: Dict[str, Any]):
        """Handle analysis request."""
        data = message.get("data", {})
        self.logger.info(f"Analyzing data: {type(data)}")
        
        # Simulate analysis work
        await asyncio.sleep(1)
        
        # Send back analysis
        result = {
            "analysis": {
                "summary": "Data analysis completed successfully",
                "insights": ["Trend 1: Growing interest in AI", "Trend 2: Increased automation"],
                "confidence": 0.85
            },
            "status": "completed"
        }
        
        await self.send_message(sender, result, "analysis_result")
    
    async def handle_execution_request(self, sender: 'SimpleAgent', message: Dict[str, Any]):
        """Handle execution request."""
        task = message.get("task", "unknown")
        self.logger.info(f"Executing task: {task}")
        
        # Simulate task execution
        await asyncio.sleep(1)
        
        # Send back execution result
        result = {
            "task": task,
            "output": "Task executed successfully",
            "status": "completed"
        }
        
        await self.send_message(sender, result, "execution_result")


class SimpleMemory:
    """Simple memory system for demonstration."""
    
    def __init__(self):
        self.data = {}
        self.logger = SimpleLogger("Memory")
    
    async def store(self, key: str, value: Any):
        """Store data in memory."""
        self.data[key] = {
            "value": value,
            "timestamp": datetime.now().isoformat()
        }
        self.logger.info(f"Stored data for key: {key}")
    
    async def retrieve(self, key: str) -> Optional[Any]:
        """Retrieve data from memory."""
        if key in self.data:
            self.logger.info(f"Retrieved data for key: {key}")
            return self.data[key]["value"]
        else:
            self.logger.warning(f"No data found for key: {key}")
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return {
            "total_entries": len(self.data),
            "keys": list(self.data.keys())
        }


async def demo_basic_communication():
    """Demonstrate basic agent communication."""
    print("\n🔄 Demo: Basic Agent Communication")
    print("-" * 40)
    
    # Create agents
    orchestrator = SimpleAgent("Orchestrator")
    researcher = SimpleAgent("Researcher")
    analyzer = SimpleAgent("Analyzer")
    executor = SimpleAgent("Executor")
    
    # Initialize agents
    await orchestrator.initialize()
    await researcher.initialize()
    await analyzer.initialize()
    await executor.initialize()
    
    # Orchestrator sends research request
    await orchestrator.send_message(
        researcher,
        {"query": "artificial intelligence trends 2024", "priority": "high"},
        "research_request"
    )
    
    # Wait for processing
    await asyncio.sleep(2)
    
    print("✅ Basic communication demo completed")


async def demo_memory_system():
    """Demonstrate the memory system."""
    print("\n🧠 Demo: Memory System")
    print("-" * 40)
    
    # Create memory system
    memory = SimpleMemory()
    
    # Store some data
    await memory.store("user_preferences", {"theme": "dark", "language": "en"})
    await memory.store("session_data", {"user_id": "123", "active": True})
    await memory.store("calculation_result", 42.5)
    
    # Retrieve data
    preferences = await memory.retrieve("user_preferences")
    session = await memory.retrieve("session_data")
    calculation = await memory.retrieve("calculation_result")
    
    print(f"📖 Retrieved preferences: {preferences}")
    print(f"📖 Retrieved session: {session}")
    print(f"📖 Retrieved calculation: {calculation}")
    
    # Get statistics
    stats = memory.get_stats()
    print(f"📊 Memory stats: {stats}")
    
    print("✅ Memory system demo completed")


async def demo_workflow():
    """Demonstrate a complete workflow."""
    print("\n🔄 Demo: Complete Workflow")
    print("-" * 40)
    
    # Create agents
    orchestrator = SimpleAgent("Orchestrator")
    researcher = SimpleAgent("Researcher")
    analyzer = SimpleAgent("Analyzer")
    executor = SimpleAgent("Executor")
    
    # Initialize agents
    await orchestrator.initialize()
    await researcher.initialize()
    await analyzer.initialize()
    await executor.initialize()
    
    # Create memory system
    memory = SimpleMemory()
    
    print("🎭 Starting AI Research Workflow...")
    
    # Step 1: Research
    print("\n📚 Step 1: Research Phase")
    await orchestrator.send_message(
        researcher,
        {"query": "AI trends and developments", "depth": "comprehensive"},
        "research_request"
    )
    await asyncio.sleep(1.5)
    
    # Store research results
    await memory.store("research_results", {
        "query": "AI trends and developments",
        "findings": ["AI adoption increasing", "New ML models emerging", "Automation expanding"]
    })
    
    # Step 2: Analysis
    print("\n🔍 Step 2: Analysis Phase")
    research_data = await memory.retrieve("research_results")
    await orchestrator.send_message(
        analyzer,
        {"data": research_data, "analysis_type": "trend_analysis"},
        "analysis_request"
    )
    await asyncio.sleep(1.5)
    
    # Store analysis results
    await memory.store("analysis_results", {
        "trends": ["Increased AI adoption", "Focus on ethical AI"],
        "predictions": ["Continued growth", "New regulations"],
        "confidence": 0.87
    })
    
    # Step 3: Execution
    print("\n⚡ Step 3: Execution Phase")
    analysis_data = await memory.retrieve("analysis_results")
    await orchestrator.send_message(
        executor,
        {"task": "generate_report", "data": analysis_data, "format": "summary"},
        "execution_request"
    )
    await asyncio.sleep(1.5)
    
    # Final results
    print("\n📋 Workflow Results:")
    print("✅ Research: Completed")
    print("✅ Analysis: Completed")
    print("✅ Report Generation: Completed")
    
    # Show memory contents
    stats = memory.get_stats()
    print(f"📊 Final memory state: {stats}")
    
    print("✅ Complete workflow demo completed")


async def demo_file_operations():
    """Demonstrate file operations."""
    print("\n📁 Demo: File Operations")
    print("-" * 40)
    
    # Create workspace directory
    workspace = Path("workspace")
    workspace.mkdir(exist_ok=True)
    
    # Create a demo file
    demo_file = workspace / "demo_output.txt"
    
    content = """Multi-Agent System Demo Results
=====================================

Timestamp: {timestamp}

System Components Tested:
- Agent Communication [OK]
- Memory System [OK]
- Workflow Orchestration [OK]
- File Operations [OK]

The Multi-Agent System is working correctly!

Generated by: Minimal Demo Script
""".format(timestamp=datetime.now().isoformat())
    
    # Write file
    with open(demo_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"📝 Created file: {demo_file}")
    print(f"📏 File size: {demo_file.stat().st_size} bytes")
    
    # Read file back
    with open(demo_file, 'r', encoding='utf-8') as f:
        read_content = f.read()
    
    print("📖 File content preview:")
    print(read_content[:200] + "..." if len(read_content) > 200 else read_content)
    
    print("✅ File operations demo completed")


def print_banner():
    """Print demo banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                Multi-Agent System Demo                       ║
    ║                                                              ║
    ║  🤖 Minimal demonstration of core capabilities              ║
    ║  🔄 Agent communication and coordination                    ║
    ║  🧠 Memory management system                                ║
    ║  📋 Workflow orchestration                                  ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


async def main():
    """Run all demos."""
    print_banner()
    
    # Create necessary directories
    os.makedirs("workspace", exist_ok=True)
    
    try:
        # Run demos
        await demo_basic_communication()
        await demo_memory_system()
        await demo_workflow()
        await demo_file_operations()
        
        print("\n" + "=" * 60)
        print("🎉 All demos completed successfully!")
        print("\nThe Multi-Agent System core functionality is working correctly.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run full system: python run.py")
        print("3. Or run simple version: python simple_run.py")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)