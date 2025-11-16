#!/usr/bin/env python3
"""
Health Check Script - Monitor system health and component status.
"""
import asyncio
import sys
import os
import time
import json
import psutil
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
import aiohttp
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from utils.logger import get_logger


class HealthChecker:
    """
    Comprehensive health checker for the multi-agent system.
    """
    
    def __init__(self, config_path: str = "config/environments/development.yaml"):
        self.config_path = config_path
        self.config = None
        self.logger = get_logger("health_checker")
        
        # Health check results
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "overall_status": "unknown",
            "components": {},
            "metrics": {},
            "alerts": []
        }
        
        # Thresholds
        self.cpu_threshold = 80.0  # %
        self.memory_threshold = 85.0  # %
        self.disk_threshold = 90.0  # %
        self.response_time_threshold = 5.0  # seconds
    
    async def run_health_check(self) -> Dict[str, Any]:
        """Run comprehensive health check."""
        try:
            self.logger.info("Starting health check...")
            
            # Load configuration
            await self._load_config()
            
            # Check system resources
            await self._check_system_resources()
            
            # Check core services
            await self._check_core_services()
            
            # Check external dependencies
            await self._check_external_dependencies()
            
            # Check application components
            await self._check_application_components()
            
            # Check data integrity
            await self._check_data_integrity()
            
            # Determine overall status
            self._determine_overall_status()
            
            self.logger.info(f"Health check completed - Status: {self.results['overall_status']}")
            return self.results
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            self.results["overall_status"] = "critical"
            self.results["alerts"].append({
                "level": "critical",
                "message": f"Health check failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            })
            return self.results
    
    async def _load_config(self) -> None:
        """Load system configuration."""
        try:
            config_file = Path(self.config_path)
            if config_file.exists():
                with open(config_file, 'r') as f:
                    self.config = yaml.safe_load(f)
            else:
                self.config = {}
                self.results["alerts"].append({
                    "level": "warning",
                    "message": f"Configuration file not found: {self.config_path}",
                    "timestamp": datetime.now().isoformat()
                })
        except Exception as e:
            self.results["alerts"].append({
                "level": "error",
                "message": f"Failed to load configuration: {str(e)}",
                "timestamp": datetime.now().isoformat()
            })
    
    async def _check_system_resources(self) -> None:
        """Check system resource usage."""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_status = "healthy" if cpu_percent < self.cpu_threshold else "warning"
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_status = "healthy" if memory.percent < self.memory_threshold else "warning"
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            disk_status = "healthy" if disk_percent < self.disk_threshold else "warning"
            
            # Network statistics
            network = psutil.net_io_counters()
            
            # Process count
            process_count = len(psutil.pids())
            
            self.results["components"]["system_resources"] = {
                "status": self._get_worst_status([cpu_status, memory_status, disk_status]),
                "details": {
                    "cpu": {
                        "usage_percent": cpu_percent,
                        "status": cpu_status,
                        "cores": psutil.cpu_count()
                    },
                    "memory": {
                        "usage_percent": memory.percent,
                        "total_gb": round(memory.total / (1024**3), 2),
                        "available_gb": round(memory.available / (1024**3), 2),
                        "status": memory_status
                    },
                    "disk": {
                        "usage_percent": disk_percent,
                        "total_gb": round(disk.total / (1024**3), 2),
                        "free_gb": round(disk.free / (1024**3), 2),
                        "status": disk_status
                    },
                    "network": {
                        "bytes_sent": network.bytes_sent,
                        "bytes_recv": network.bytes_recv,
                        "packets_sent": network.packets_sent,
                        "packets_recv": network.packets_recv
                    },
                    "processes": process_count
                }
            }
            
            # Add alerts for resource issues
            if cpu_percent >= self.cpu_threshold:
                self.results["alerts"].append({
                    "level": "warning",
                    "message": f"High CPU usage: {cpu_percent}%",
                    "timestamp": datetime.now().isoformat()
                })
            
            if memory.percent >= self.memory_threshold:
                self.results["alerts"].append({
                    "level": "warning",
                    "message": f"High memory usage: {memory.percent}%",
                    "timestamp": datetime.now().isoformat()
                })
            
            if disk_percent >= self.disk_threshold:
                self.results["alerts"].append({
                    "level": "warning",
                    "message": f"High disk usage: {disk_percent}%",
                    "timestamp": datetime.now().isoformat()
                })
                
        except Exception as e:
            self.results["components"]["system_resources"] = {
                "status": "error",
                "error": str(e)
            }
    
    async def _check_core_services(self) -> None:
        """Check core services like Redis, PostgreSQL, etc."""
        services = []
        
        # Redis
        if self.config and 'message_bus' in self.config:
            redis_config = self.config['message_bus'].get('redis', {})
            if redis_config:
                services.append(('redis', redis_config.get('host', 'localhost'), redis_config.get('port', 6379)))
        
        # PostgreSQL
        if self.config and 'database' in self.config:
            if self.config['database'].get('type') == 'postgresql':
                services.append(('postgresql', 'localhost', 5432))
        
        # RabbitMQ
        if self.config and 'message_bus' in self.config:
            rabbitmq_config = self.config['message_bus'].get('rabbitmq', {})
            if rabbitmq_config:
                services.append(('rabbitmq', rabbitmq_config.get('host', 'localhost'), rabbitmq_config.get('port', 5672)))
        
        service_results = {}
        
        for service_name, host, port in services:
            try:
                # Check if service is listening on port
                import socket
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5)
                result = sock.connect_ex((host, port))
                sock.close()
                
                if result == 0:
                    service_results[service_name] = {
                        "status": "healthy",
                        "host": host,
                        "port": port,
                        "response_time": "< 5s"
                    }
                else:
                    service_results[service_name] = {
                        "status": "unhealthy",
                        "host": host,
                        "port": port,
                        "error": "Connection refused"
                    }
                    self.results["alerts"].append({
                        "level": "error",
                        "message": f"{service_name} service unavailable at {host}:{port}",
                        "timestamp": datetime.now().isoformat()
                    })
                    
            except Exception as e:
                service_results[service_name] = {
                    "status": "error",
                    "host": host,
                    "port": port,
                    "error": str(e)
                }
        
        if service_results:
            overall_status = self._get_worst_status([s["status"] for s in service_results.values()])
            self.results["components"]["core_services"] = {
                "status": overall_status,
                "services": service_results
            }
    
    async def _check_external_dependencies(self) -> None:
        """Check external API dependencies."""
        dependencies = []
        
        # Add external services from config
        if self.config and 'external_services' in self.config:
            ext_services = self.config['external_services']
            
            if ext_services.get('openai', {}).get('enabled'):
                dependencies.append(('openai', 'https://api.openai.com/v1/models'))
            
            if ext_services.get('anthropic', {}).get('enabled'):
                dependencies.append(('anthropic', 'https://api.anthropic.com/v1/messages'))
        
        dependency_results = {}
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            for dep_name, url in dependencies:
                try:
                    start_time = time.time()
                    async with session.get(url) as response:
                        response_time = time.time() - start_time
                        
                        if response.status < 500:  # Accept 4xx as "reachable"
                            status = "healthy" if response_time < self.response_time_threshold else "warning"
                            dependency_results[dep_name] = {
                                "status": status,
                                "url": url,
                                "response_time": round(response_time, 2),
                                "status_code": response.status
                            }
                        else:
                            dependency_results[dep_name] = {
                                "status": "unhealthy",
                                "url": url,
                                "response_time": round(response_time, 2),
                                "status_code": response.status
                            }
                            
                except asyncio.TimeoutError:
                    dependency_results[dep_name] = {
                        "status": "timeout",
                        "url": url,
                        "error": "Request timeout"
                    }
                except Exception as e:
                    dependency_results[dep_name] = {
                        "status": "error",
                        "url": url,
                        "error": str(e)
                    }
        
        if dependency_results:
            overall_status = self._get_worst_status([d["status"] for d in dependency_results.values()])
            self.results["components"]["external_dependencies"] = {
                "status": overall_status,
                "dependencies": dependency_results
            }
    
    async def _check_application_components(self) -> None:
        """Check application-specific components."""
        components = {}
        
        # Check data directories
        data_dirs = ["data/logs", "data/vectors", "data/models", "workspace"]
        for dir_path in data_dirs:
            path = Path(dir_path)
            if path.exists():
                components[f"directory_{path.name}"] = {
                    "status": "healthy",
                    "path": str(path),
                    "exists": True,
                    "writable": os.access(path, os.W_OK)
                }
            else:
                components[f"directory_{path.name}"] = {
                    "status": "warning",
                    "path": str(path),
                    "exists": False,
                    "message": "Directory does not exist"
                }
        
        # Check log files
        log_files = ["data/logs/system.log", "data/logs/errors.log"]
        for log_file in log_files:
            path = Path(log_file)
            if path.exists():
                stat = path.stat()
                components[f"log_{path.stem}"] = {
                    "status": "healthy",
                    "path": str(path),
                    "size_mb": round(stat.st_size / (1024*1024), 2),
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
                }
            else:
                components[f"log_{path.stem}"] = {
                    "status": "info",
                    "path": str(path),
                    "message": "Log file not found (may not be created yet)"
                }
        
        # Check configuration files
        config_files = ["config/environments/development.yaml", "config/environments/production.yaml"]
        for config_file in config_files:
            path = Path(config_file)
            if path.exists():
                components[f"config_{path.stem}"] = {
                    "status": "healthy",
                    "path": str(path),
                    "exists": True
                }
            else:
                components[f"config_{path.stem}"] = {
                    "status": "warning",
                    "path": str(path),
                    "exists": False
                }
        
        overall_status = self._get_worst_status([c["status"] for c in components.values()])
        self.results["components"]["application"] = {
            "status": overall_status,
            "components": components
        }
    
    async def _check_data_integrity(self) -> None:
        """Check data integrity and consistency."""
        integrity_checks = {}
        
        # Check vector store data
        vector_dirs = Path("data/vectors").glob("*") if Path("data/vectors").exists() else []
        for vector_dir in vector_dirs:
            if vector_dir.is_dir():
                documents_file = vector_dir / "documents.pkl"
                index_file = vector_dir / "index.faiss"
                
                integrity_checks[f"vector_store_{vector_dir.name}"] = {
                    "status": "healthy" if documents_file.exists() and index_file.exists() else "warning",
                    "documents_file": documents_file.exists(),
                    "index_file": index_file.exists(),
                    "path": str(vector_dir)
                }
        
        # Check database files
        db_files = ["data/system.db", "data/long_term_memory.db", "data/research.db"]
        for db_file in db_files:
            path = Path(db_file)
            if path.exists():
                stat = path.stat()
                integrity_checks[f"database_{path.stem}"] = {
                    "status": "healthy",
                    "path": str(path),
                    "size_mb": round(stat.st_size / (1024*1024), 2),
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
                }
        
        if integrity_checks:
            overall_status = self._get_worst_status([c["status"] for c in integrity_checks.values()])
            self.results["components"]["data_integrity"] = {
                "status": overall_status,
                "checks": integrity_checks
            }
    
    def _get_worst_status(self, statuses: List[str]) -> str:
        """Get the worst status from a list of statuses."""
        priority = {"critical": 0, "error": 1, "unhealthy": 2, "timeout": 3, "warning": 4, "info": 5, "healthy": 6}
        return min(statuses, key=lambda s: priority.get(s, 999))
    
    def _determine_overall_status(self) -> None:
        """Determine overall system status."""
        component_statuses = [
            comp["status"] for comp in self.results["components"].values()
        ]
        
        if not component_statuses:
            self.results["overall_status"] = "unknown"
        else:
            self.results["overall_status"] = self._get_worst_status(component_statuses)
        
        # Add summary metrics
        self.results["metrics"] = {
            "total_components": len(self.results["components"]),
            "healthy_components": sum(1 for comp in self.results["components"].values() if comp["status"] == "healthy"),
            "warning_components": sum(1 for comp in self.results["components"].values() if comp["status"] == "warning"),
            "error_components": sum(1 for comp in self.results["components"].values() if comp["status"] in ["error", "critical", "unhealthy"]),
            "total_alerts": len(self.results["alerts"])
        }
    
    def print_summary(self) -> None:
        """Print health check summary."""
        status_emoji = {
            "healthy": "✅",
            "warning": "⚠️",
            "error": "❌",
            "critical": "🚨",
            "unhealthy": "💔",
            "timeout": "⏰",
            "unknown": "❓"
        }
        
        print(f"\n{status_emoji.get(self.results['overall_status'], '❓')} Overall Status: {self.results['overall_status'].upper()}")
        print(f"📊 Components: {self.results['metrics']['healthy_components']} healthy, {self.results['metrics']['warning_components']} warnings, {self.results['metrics']['error_components']} errors")
        
        if self.results["alerts"]:
            print(f"\n🚨 Alerts ({len(self.results['alerts'])}):")
            for alert in self.results["alerts"][-5:]:  # Show last 5 alerts
                print(f"  {alert['level'].upper()}: {alert['message']}")
        
        print(f"\n📋 Component Status:")
        for comp_name, comp_data in self.results["components"].items():
            emoji = status_emoji.get(comp_data["status"], "❓")
            print(f"  {emoji} {comp_name}: {comp_data['status']}")


async def main():
    """Main health check function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Agent System Health Check")
    parser.add_argument(
        "--config",
        default="config/environments/development.yaml",
        help="Configuration file path"
    )
    parser.add_argument(
        "--output",
        help="Output file for health check results (JSON)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output (for use in scripts)"
    )
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="Exit with non-zero code if system is unhealthy"
    )
    
    args = parser.parse_args()
    
    checker = HealthChecker(args.config)
    results = await checker.run_health_check()
    
    # Save results to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        if not args.quiet:
            print(f"Health check results saved to {args.output}")
    
    # Print summary unless quiet
    if not args.quiet:
        checker.print_summary()
    
    # Exit with appropriate code
    if args.exit_code:
        if results["overall_status"] in ["critical", "error", "unhealthy"]:
            sys.exit(1)
        elif results["overall_status"] == "warning":
            sys.exit(2)
        else:
            sys.exit(0)


if __name__ == "__main__":
    asyncio.run(main())