"""
Logging utilities for the multi-agent system.
"""
import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import structlog
import json


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                          'filename', 'module', 'lineno', 'funcName', 'created',
                          'msecs', 'relativeCreated', 'thread', 'threadName',
                          'processName', 'process', 'getMessage', 'exc_info',
                          'exc_text', 'stack_info']:
                log_entry[key] = value
        
        return json.dumps(log_entry)


def setup_logging(
    level: str = "INFO",
    log_dir: str = "data/logs",
    log_format: str = "json",
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    enable_console: bool = True,
    enable_file: bool = True
) -> None:
    """
    Setup logging configuration for the multi-agent system.
    
    Args:
        level: Logging level
        log_dir: Directory for log files
        log_format: Log format ('json' or 'text')
        max_file_size: Maximum size of log files before rotation
        backup_count: Number of backup files to keep
        enable_console: Enable console logging
        enable_file: Enable file logging
    """
    
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer() if log_format == "json" else structlog.dev.ConsoleRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Setup formatters
    if log_format == "json":
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    # Console handler
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handlers
    if enable_file:
        # System log file
        system_log_file = log_path / "system.log"
        system_handler = logging.handlers.RotatingFileHandler(
            system_log_file,
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        system_handler.setLevel(getattr(logging, level.upper()))
        system_handler.setFormatter(formatter)
        root_logger.addHandler(system_handler)
        
        # Error log file
        error_log_file = log_path / "errors.log"
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        root_logger.addHandler(error_handler)
    
    # Set specific logger levels
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("docker").setLevel(logging.WARNING)
    logging.getLogger("faiss").setLevel(logging.WARNING)
    
    # Log startup message
    logger = get_logger("logging_setup")
    logger.info(f"Logging configured - Level: {level}, Format: {log_format}, Dir: {log_dir}")


def get_logger(name: str) -> structlog.BoundLogger:
    """
    Get a structured logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Structured logger instance
    """
    return structlog.get_logger(name)


class AgentLogger:
    """
    Specialized logger for agents with additional context.
    """
    
    def __init__(self, agent_id: str, agent_name: str):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.logger = get_logger(f"agent.{agent_name}")
        
        # Bind agent context
        self.logger = self.logger.bind(
            agent_id=agent_id,
            agent_name=agent_name
        )
    
    def info(self, message: str, **kwargs):
        """Log info message with agent context."""
        self.logger.info(message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message with agent context."""
        self.logger.debug(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with agent context."""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with agent context."""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with agent context."""
        self.logger.critical(message, **kwargs)
    
    def log_task_start(self, task_id: str, task_type: str, **kwargs):
        """Log task start with context."""
        self.logger.info(
            "Task started",
            task_id=task_id,
            task_type=task_type,
            event="task_start",
            **kwargs
        )
    
    def log_task_complete(self, task_id: str, task_type: str, duration: float, **kwargs):
        """Log task completion with context."""
        self.logger.info(
            "Task completed",
            task_id=task_id,
            task_type=task_type,
            duration=duration,
            event="task_complete",
            **kwargs
        )
    
    def log_task_error(self, task_id: str, task_type: str, error: str, **kwargs):
        """Log task error with context."""
        self.logger.error(
            "Task failed",
            task_id=task_id,
            task_type=task_type,
            error=error,
            event="task_error",
            **kwargs
        )
    
    def log_message_sent(self, recipient_id: str, message_type: str, **kwargs):
        """Log message sent with context."""
        self.logger.debug(
            "Message sent",
            recipient_id=recipient_id,
            message_type=message_type,
            event="message_sent",
            **kwargs
        )
    
    def log_message_received(self, sender_id: str, message_type: str, **kwargs):
        """Log message received with context."""
        self.logger.debug(
            "Message received",
            sender_id=sender_id,
            message_type=message_type,
            event="message_received",
            **kwargs
        )


class PerformanceLogger:
    """
    Logger for performance metrics and monitoring.
    """
    
    def __init__(self, component_name: str):
        self.component_name = component_name
        self.logger = get_logger(f"performance.{component_name}")
        
        # Bind component context
        self.logger = self.logger.bind(
            component=component_name
        )
    
    def log_execution_time(self, operation: str, duration: float, **kwargs):
        """Log execution time for an operation."""
        self.logger.info(
            "Operation completed",
            operation=operation,
            duration=duration,
            event="execution_time",
            **kwargs
        )
    
    def log_memory_usage(self, memory_mb: float, **kwargs):
        """Log memory usage."""
        self.logger.info(
            "Memory usage",
            memory_mb=memory_mb,
            event="memory_usage",
            **kwargs
        )
    
    def log_throughput(self, operation: str, count: int, duration: float, **kwargs):
        """Log throughput metrics."""
        throughput = count / duration if duration > 0 else 0
        self.logger.info(
            "Throughput measurement",
            operation=operation,
            count=count,
            duration=duration,
            throughput=throughput,
            event="throughput",
            **kwargs
        )
    
    def log_resource_usage(self, cpu_percent: float, memory_mb: float, **kwargs):
        """Log resource usage."""
        self.logger.info(
            "Resource usage",
            cpu_percent=cpu_percent,
            memory_mb=memory_mb,
            event="resource_usage",
            **kwargs
        )


class SecurityLogger:
    """
    Logger for security events and audit trails.
    """
    
    def __init__(self):
        self.logger = get_logger("security")
    
    def log_authentication_attempt(self, user_id: str, success: bool, **kwargs):
        """Log authentication attempt."""
        self.logger.info(
            "Authentication attempt",
            user_id=user_id,
            success=success,
            event="authentication",
            **kwargs
        )
    
    def log_authorization_check(self, user_id: str, resource: str, action: str, allowed: bool, **kwargs):
        """Log authorization check."""
        self.logger.info(
            "Authorization check",
            user_id=user_id,
            resource=resource,
            action=action,
            allowed=allowed,
            event="authorization",
            **kwargs
        )
    
    def log_security_violation(self, violation_type: str, details: str, **kwargs):
        """Log security violation."""
        self.logger.warning(
            "Security violation",
            violation_type=violation_type,
            details=details,
            event="security_violation",
            **kwargs
        )
    
    def log_data_access(self, user_id: str, data_type: str, action: str, **kwargs):
        """Log data access."""
        self.logger.info(
            "Data access",
            user_id=user_id,
            data_type=data_type,
            action=action,
            event="data_access",
            **kwargs
        )


def configure_agent_logging(agent_id: str, agent_name: str) -> AgentLogger:
    """
    Configure logging for a specific agent.
    
    Args:
        agent_id: Agent ID
        agent_name: Agent name
        
    Returns:
        Agent logger instance
    """
    return AgentLogger(agent_id, agent_name)


def configure_performance_logging(component_name: str) -> PerformanceLogger:
    """
    Configure performance logging for a component.
    
    Args:
        component_name: Component name
        
    Returns:
        Performance logger instance
    """
    return PerformanceLogger(component_name)


def configure_security_logging() -> SecurityLogger:
    """
    Configure security logging.
    
    Returns:
        Security logger instance
    """
    return SecurityLogger()


def log_system_startup(version: str, environment: str, **kwargs):
    """Log system startup event."""
    logger = get_logger("system")
    logger.info(
        "System startup",
        version=version,
        environment=environment,
        event="system_startup",
        **kwargs
    )


def log_system_shutdown(**kwargs):
    """Log system shutdown event."""
    logger = get_logger("system")
    logger.info(
        "System shutdown",
        event="system_shutdown",
        **kwargs
    )


def log_configuration_change(component: str, changes: Dict[str, Any], **kwargs):
    """Log configuration changes."""
    logger = get_logger("configuration")
    logger.info(
        "Configuration changed",
        component=component,
        changes=changes,
        event="configuration_change",
        **kwargs
    )


def create_log_context(**kwargs) -> Dict[str, Any]:
    """
    Create a logging context dictionary.
    
    Args:
        **kwargs: Context key-value pairs
        
    Returns:
        Context dictionary
    """
    context = {
        "timestamp": datetime.utcnow().isoformat(),
        **kwargs
    }
    return context