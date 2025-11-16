"""
Command Line Interface for the Multi-Agent System.
"""
import asyncio
import click
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from main import MultiAgentSystem


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """Multi-Agent System CLI"""
    pass


@cli.command()
@click.option("--config", "-c", help="Configuration file path")
@click.option("--environment", "-e", default="development", help="Environment (development, staging, production)")
def start(config, environment):
    """Start the multi-agent system."""
    click.echo(f"Starting Multi-Agent System in {environment} environment...")
    
    config_path = config or f"config/environments/{environment}.yaml"
    system = MultiAgentSystem(config_path)
    
    try:
        asyncio.run(system.initialize())
        asyncio.run(system.start())
    except KeyboardInterrupt:
        click.echo("\nShutting down...")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
def status():
    """Get system status."""
    click.echo("System status: Not implemented yet")


@cli.command()
def agents():
    """List all agents."""
    click.echo("Agent list: Not implemented yet")


if __name__ == "__main__":
    cli()