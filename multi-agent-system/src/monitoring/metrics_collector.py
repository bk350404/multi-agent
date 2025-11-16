"""
Metrics Collector - Collects and manages system metrics.
"""
import asyncio
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from collections import defaultdict, deque

from ..utils.logger import get_logger


class MetricsCollector:
    """
    Collects and manages system metrics for monitoring and analysis.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("metrics_collector")
        
        # Metrics storage
        self.metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.counters: Dict[str, int] = defaultdict(int)
        self.gauges: Dict[str, float] = defaultdict(float)
        
        # Configuration
        self.collection_interval = self.config.get("collection_interval", 60)  # seconds
        self.enabled = self.config.get("enabled", True)
        
        # Background task
        self.collection_task: Optional[asyncio.Task] = None
        self.shutdown_event = asyncio.Event()
        
        self.logger.info("Metrics collector initialized")
    
    async def initialize(self) -> None:
        """Initialize the metrics collector."""
        if self.enabled:
            self.collection_task = asyncio.create_task(self._collect_metrics())
            self.logger.info("Metrics collection started")
    
    async def start(self) -> None:
        """Start metrics collection."""
        if not self.collection_task and self.enabled:
            self.collection_task = asyncio.create_task(self._collect_metrics())
    
    async def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric value."""
        if not self.enabled:
            return
        
        timestamp = time.time()
        metric_data = {
            "timestamp": timestamp,
            "value": value,
            "tags": tags or {}
        }
        
        self.metrics[name].append(metric_data)
    
    async def increment_counter(self, name: str, value: int = 1) -> None:
        """Increment a counter metric."""
        if self.enabled:
            self.counters[name] += value
    
    async def set_gauge(self, name: str, value: float) -> None:
        """Set a gauge metric."""
        if self.enabled:
            self.gauges[name] = value
    
    async def get_metrics(self) -> Dict[str, Any]:
        """Get all collected metrics."""
        return {
            "metrics": dict(self.metrics),
            "counters": dict(self.counters),
            "gauges": dict(self.gauges),
            "timestamp": datetime.now().isoformat()
        }
    
    async def _collect_metrics(self) -> None:
        """Background metrics collection."""
        while not self.shutdown_event.is_set():
            try:
                # Collect system metrics
                await self._collect_system_metrics()
                
                # Wait for next collection
                try:
                    await asyncio.wait_for(
                        self.shutdown_event.wait(),
                        timeout=self.collection_interval
                    )
                    break
                except asyncio.TimeoutError:
                    continue
                    
            except Exception as e:
                self.logger.error(f"Error collecting metrics: {e}")
                await asyncio.sleep(60)
    
    async def _collect_system_metrics(self) -> None:
        """Collect basic system metrics."""
        try:
            import psutil
            
            # CPU usage
            cpu_percent = psutil.cpu_percent()
            await self.set_gauge("system.cpu.percent", cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            await self.set_gauge("system.memory.percent", memory.percent)
            await self.set_gauge("system.memory.available", memory.available)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            await self.set_gauge("system.disk.percent", disk_percent)
            
        except ImportError:
            # psutil not available, skip system metrics
            pass
        except Exception as e:
            self.logger.warning(f"Failed to collect system metrics: {e}")
    
    async def shutdown(self) -> None:
        """Shutdown the metrics collector."""
        self.shutdown_event.set()
        
        if self.collection_task:
            self.collection_task.cancel()
            try:
                await self.collection_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("Metrics collector shutdown complete")