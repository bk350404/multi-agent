#!/usr/bin/env python3
"""
Demo Script - Demonstrates the Multi-Agent System capabilities
"""
import asyncio
import sys
import json
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from agents.orchestrator.coordinator import OrchestratorAgent
from agents.specialized.researcher_agent import ResearcherAgent
from agents.specialized.analyzer_agent import AnalyzerAgent
from agents.specialized.executor_agent import ExecutorAgent
from communication.message_bus import MessageBus, ChannelType
from memory.shared_memory import SharedMemory
from utils.logger import setup_logging, get_logger


async def demo_basic_communication():
    """Demonstrate basic agent communication."""
    print("\n🔄 Demo: Basic Agent Communication")
    
    # Setup logging
    setup_logging(level="INFO", enable_console=True, enable_file=False)
    logger = get_logger("demo")
    
    # Initialize message bus
    message_bus = MessageBus()
    await message_bus.initialize(ChannelType.MEMORY)
    
    # Create agents
    orchestrator = OrchestratorAgent()
    researcher = ResearcherAgent()
    
    # Initialize agents
    await orchestrator.initialize(message_bus)
    await researcher.initialize(message_bus)
    
    logger.info("✅ Agents initialized")
    
    # Send a message from orchestrator to researcher
    await orchestrator.send_message(
        researcher.agent_id,
        {
            "task": "research",
            "query": "artificial intelligence trends 2024",
            "priority": "high"
        },
        "research_request"
    )
    
    logger.info("📤 Message sent from orchestrator to researcher")
    
    # Wait a bit for message processing
    await asyncio.sleep(2)
    
    # Cleanup
    await orchestrator.shutdown()
    await researcher.shutdown()
    await message_bus.shutdown()
    
    print("✅ Basic communication demo completed")


async def demo_memory_system():
    """Demonstrate the memory system."""
    print("\n🧠 Demo: Memory System")
    
    logger = get_logger("memory_demo")
    
    # Initialize shared memory
    shared_memory = SharedMemory("demo_agent")
    await shared_memory.initialize()
    
    # Store some data
    await shared_memory.put("user_preference", {"theme": "dark", "language": "en"})
    await shared_memory.put("session_data", {"user_id": "123", "login_time": "2024-01-01T10:00:00"})
    await shared_memory.put("temp_calculation", 42.5, ttl=10)  # Expires in 10 seconds
    
    logger.info("📝 Data stored in shared memory")
    
    # Retrieve data
    preferences = await shared_memory.get("user_preference")
    session = await shared_memory.get("session_data")
    calculation = await shared_memory.get("temp_calculation")
    
    logger.info(f"📖 Retrieved preferences: {preferences}")
    logger.info(f"📖 Retrieved session: {session}")
    logger.info(f"📖 Retrieved calculation: {calculation}")
    
    # Get memory statistics
    stats = await shared_memory.get_stats()
    logger.info(f"📊 Memory stats: {stats}")
    
    # Cleanup
    await shared_memory.shutdown()
    
    print("✅ Memory system demo completed")


async def demo_task_execution():
    """Demonstrate task execution."""
    print("\n⚡ Demo: Task Execution")
    
    logger = get_logger("execution_demo")
    
    # Initialize message bus
    message_bus = MessageBus()
    await message_bus.initialize(ChannelType.MEMORY)
    
    # Create executor agent
    executor = ExecutorAgent()
    await executor.initialize(message_bus)
    
    logger.info("🤖 Executor agent initialized")
    
    # Execute a simple Python code
    code_result = await executor._handle_code_execution({
        "code": "print('Hello from Multi-Agent System!')\nresult = 2 + 2\nprint(f'2 + 2 = {result}')",
        "language": "python",
        "timeout": 10
    })
    
    logger.info(f"🐍 Python execution result: {code_result}")
    
    # Execute a file operation
    file_result = await executor._handle_file_operation({
        "operation": "write",
        "file_path": "workspace/demo_file.txt",
        "parameters": {"content": "This is a demo file created by the Multi-Agent System!"}
    })
    
    logger.info(f"📁 File operation result: {file_result}")
    
    # Read the file back
    read_result = await executor._handle_file_operation({
        "operation": "read",
        "file_path": "workspace/demo_file.txt"
    })
    
    logger.info(f"📖 File read result: {read_result}")
    
    # Cleanup
    await executor.shutdown()
    await message_bus.shutdown()
    
    print("✅ Task execution demo completed")


async def demo_workflow():
    """Demonstrate a complete workflow."""
    print("\n🔄 Demo: Complete Workflow")
    
    logger = get_logger("workflow_demo")
    
    # Initialize message bus
    message_bus = MessageBus()
    await message_bus.initialize(ChannelType.MEMORY)
    
    # Create agents
    orchestrator = OrchestratorAgent()
    researcher = ResearcherAgent()
    analyzer = AnalyzerAgent()
    executor = ExecutorAgent()
    
    # Initialize all agents
    await orchestrator.initialize(message_bus)
    await researcher.initialize(message_bus)
    await analyzer.initialize(message_bus)
    await executor.initialize(message_bus)
    
    logger.info("🎭 All agents initialized")
    
    # Simulate a research workflow
    workflow_definition = {
        "name": "AI Research Workflow",
        "description": "Research AI trends and analyze the data",
        "tasks": [
            {
                "id": "research_task",
                "name": "Research AI Trends",
                "type": "research",
                "parameters": {"query": "artificial intelligence trends 2024"}
            },
            {
                "id": "analysis_task", 
                "name": "Analyze Research Data",
                "type": "analysis",
                "dependencies": ["research_task"],
                "parameters": {"analysis_type": "summary"}
            },
            {
                "id": "report_task",
                "name": "Generate Report",
                "type": "execution",
                "dependencies": ["analysis_task"],
                "parameters": {"format": "markdown"}
            }
        ]
    }
    
    # Create workflow
    workflow_result = await orchestrator._handle_workflow_request({
        "workflow_type": "create",
        "workflow_definition": workflow_definition
    })
    
    logger.info(f"📋 Workflow created: {workflow_result}")
    
    # Simulate some processing time
    await asyncio.sleep(3)
    
    # Get workflow status
    if workflow_result.get("status") == "success":
        status_result = await orchestrator._handle_workflow_request({
            "workflow_type": "status",
            "workflow_id": workflow_result["workflow_id"]
        })
        logger.info(f"📊 Workflow status: {status_result}")
    
    # Cleanup
    await orchestrator.shutdown()
    await researcher.shutdown()
    await analyzer.shutdown()
    await executor.shutdown()
    await message_bus.shutdown()
    
    print("✅ Complete workflow demo completed")


async def main():
    """Run all demos."""
    print("🎪 Multi-Agent System Demo")
    print("=" * 50)
    
    # Create necessary directories
    import os
    os.makedirs("data/logs", exist_ok=True)
    os.makedirs("data/vectors", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    os.makedirs("workspace", exist_ok=True)
    
    try:
        # Run demos
        await demo_basic_communication()
        await demo_memory_system()
        await demo_task_execution()
        await demo_workflow()
        
        print("\n🎉 All demos completed successfully!")
        print("\nThe Multi-Agent System is working correctly.")
        print("You can now run the full system with: python simple_run.py")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())