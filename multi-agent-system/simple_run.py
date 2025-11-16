#!/usr/bin/env python3
"""
Simple Run Script - Quick start for the Multi-Agent System
"""
import asyncio
import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import required modules
from main import MultiAgentSystem


async def main():
    """Simple main function to start the system."""
    print("🚀 Starting Multi-Agent System...")
    
    # Create system instance
    system = MultiAgentSystem()
    
    try:
        # Initialize the system
        print("📋 Initializing system components...")
        await system.initialize()
        
        print("✅ System initialized successfully!")
        print("🎯 System is now running...")
        print("Press Ctrl+C to stop the system")
        
        # Start the system
        await system.start()
        
    except KeyboardInterrupt:
        print("\n⚠️  Shutdown requested by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("🔄 Shutting down system...")
        await system.shutdown()
        print("✅ System shutdown complete")


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("data/logs", exist_ok=True)
    os.makedirs("data/vectors", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    os.makedirs("workspace", exist_ok=True)
    
    # Run the system
    asyncio.run(main())