"""
Agent Capabilities Management System
Handles capability discovery, registration, and validation for agents.
"""
import asyncio
import inspect
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Union
from enum import Enum
from dataclasses import dataclass, field

from ...utils.logger import get_logger


class CapabilityType(Enum):
    """Types of capabilities an agent can have."""
    COMMUNICATION = "communication"
    COMPUTATION = "computation"
    DATA_PROCESSING = "data_processing"
    EXTERNAL_API = "external_api"
    FILE_SYSTEM = "file_system"
    MEMORY_MANAGEMENT = "memory_management"
    WORKFLOW = "workflow"
    MONITORING = "monitoring"
    SECURITY = "security"


class CapabilityStatus(Enum):
    """Status of a capability."""
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    DISABLED = "disabled"
    ERROR = "error"
    DEPRECATED = "deprecated"


@dataclass
class CapabilityParameter:
    """Parameter definition for a capability."""
    name: str
    type: type
    required: bool = True
    default: Any = None
    description: str = ""
    validation_func: Optional[Callable] = None


@dataclass
class CapabilityMetadata:
    """Metadata for a capability."""
    name: str
    description: str
    capability_type: CapabilityType
    version: str = "1.0.0"
    author: str = ""
    tags: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    parameters: List[CapabilityParameter] = field(default_factory=list)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    documentation_url: str = ""


@dataclass
class CapabilityInstance:
    """Instance of a capability with runtime information."""
    metadata: CapabilityMetadata
    handler: Callable
    status: CapabilityStatus = CapabilityStatus.AVAILABLE
    last_used: Optional[datetime] = None
    usage_count: int = 0
    error_count: int = 0
    average_execution_time: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    enabled: bool = True


class CapabilityRegistry:
    """Registry for managing agent capabilities."""
    
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.logger = get_logger(f"capabilities.{agent_id}")
        
        # Capability storage
        self.capabilities: Dict[str, CapabilityInstance] = {}
        self.capability_groups: Dict[CapabilityType, Set[str]] = {}
        
        # Runtime tracking
        self.execution_history: List[Dict[str, Any]] = []
        self.performance_metrics: Dict[str, Dict[str, float]] = {}
        
        self.logger.debug(f"Capability registry initialized for agent {agent_id}")
    
    def register_capability(
        self,
        name: str,
        handler: Callable,
        metadata: Optional[CapabilityMetadata] = None,
        **kwargs
    ) -> None:
        """Register a new capability."""
        if name in self.capabilities:
            self.logger.warning(f"Capability {name} already registered, overwriting")
        
        # Create metadata if not provided
        if metadata is None:
            metadata = self._create_metadata_from_function(name, handler, **kwargs)
        
        # Create capability instance
        capability = CapabilityInstance(
            metadata=metadata,
            handler=handler,
            status=CapabilityStatus.AVAILABLE
        )
        
        # Validate capability
        if not self._validate_capability(capability):
            raise ValueError(f"Invalid capability: {name}")
        
        # Store capability
        self.capabilities[name] = capability
        
        # Add to capability groups
        cap_type = metadata.capability_type
        if cap_type not in self.capability_groups:
            self.capability_groups[cap_type] = set()
        self.capability_groups[cap_type].add(name)
        
        self.logger.info(f"Registered capability: {name}")
    
    def unregister_capability(self, name: str) -> bool:
        """Unregister a capability."""
        if name not in self.capabilities:
            return False
        
        capability = self.capabilities[name]
        
        # Remove from capability groups
        cap_type = capability.metadata.capability_type
        if cap_type in self.capability_groups:
            self.capability_groups[cap_type].discard(name)
            if not self.capability_groups[cap_type]:
                del self.capability_groups[cap_type]
        
        # Remove capability
        del self.capabilities[name]
        
        self.logger.info(f"Unregistered capability: {name}")
        return True
    
    async def execute_capability(
        self,
        name: str,
        parameters: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None
    ) -> Any:
        """Execute a capability with the given parameters."""
        if name not in self.capabilities:
            raise ValueError(f"Capability not found: {name}")
        
        capability = self.capabilities[name]
        
        # Check if capability is available
        if capability.status != CapabilityStatus.AVAILABLE:
            raise RuntimeError(f"Capability {name} is not available: {capability.status}")
        
        if not capability.enabled:
            raise RuntimeError(f"Capability {name} is disabled")
        
        # Validate parameters
        parameters = parameters or {}
        validated_params = self._validate_parameters(capability, parameters)
        
        # Execute capability
        start_time = datetime.now()
        try:
            # Check if handler is async
            if inspect.iscoroutinefunction(capability.handler):
                if timeout:
                    result = await asyncio.wait_for(
                        capability.handler(**validated_params),
                        timeout=timeout
                    )
                else:
                    result = await capability.handler(**validated_params)
            else:
                result = capability.handler(**validated_params)
            
            # Update metrics
            execution_time = (datetime.now() - start_time).total_seconds()
            self._update_capability_metrics(capability, execution_time, success=True)
            
            # Log execution
            self._log_execution(name, parameters, result, execution_time, success=True)
            
            return result
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            self._update_capability_metrics(capability, execution_time, success=False)
            
            # Log execution
            self._log_execution(name, parameters, None, execution_time, success=False, error=str(e))
            
            self.logger.error(f"Capability {name} execution failed: {e}")
            raise
    
    def get_capability(self, name: str) -> Optional[CapabilityInstance]:
        """Get a capability by name."""
        return self.capabilities.get(name)
    
    def list_capabilities(
        self,
        capability_type: Optional[CapabilityType] = None,
        status: Optional[CapabilityStatus] = None,
        enabled_only: bool = True
    ) -> List[str]:
        """List capabilities with optional filtering."""
        capabilities = []
        
        for name, capability in self.capabilities.items():
            # Filter by type
            if capability_type and capability.metadata.capability_type != capability_type:
                continue
            
            # Filter by status
            if status and capability.status != status:
                continue
            
            # Filter by enabled status
            if enabled_only and not capability.enabled:
                continue
            
            capabilities.append(name)
        
        return sorted(capabilities)
    
    def get_capabilities_by_type(self, capability_type: CapabilityType) -> List[str]:
        """Get all capabilities of a specific type."""
        return list(self.capability_groups.get(capability_type, set()))
    
    def enable_capability(self, name: str) -> bool:
        """Enable a capability."""
        if name not in self.capabilities:
            return False
        
        self.capabilities[name].enabled = True
        self.logger.info(f"Enabled capability: {name}")
        return True
    
    def disable_capability(self, name: str) -> bool:
        """Disable a capability."""
        if name not in self.capabilities:
            return False
        
        self.capabilities[name].enabled = False
        self.logger.info(f"Disabled capability: {name}")
        return True
    
    def get_capability_metadata(self, name: str) -> Optional[CapabilityMetadata]:
        """Get metadata for a capability."""
        capability = self.capabilities.get(name)
        return capability.metadata if capability else None
    
    def get_capability_status(self, name: str) -> Optional[CapabilityStatus]:
        """Get status of a capability."""
        capability = self.capabilities.get(name)
        return capability.status if capability else None
    
    def set_capability_status(self, name: str, status: CapabilityStatus) -> bool:
        """Set status of a capability."""
        if name not in self.capabilities:
            return False
        
        old_status = self.capabilities[name].status
        self.capabilities[name].status = status
        
        self.logger.info(f"Capability {name} status changed: {old_status} -> {status}")
        return True
    
    def get_performance_metrics(self, name: Optional[str] = None) -> Dict[str, Any]:
        """Get performance metrics for capabilities."""
        if name:
            # Get metrics for specific capability
            if name not in self.capabilities:
                return {}
            
            capability = self.capabilities[name]
            return {
                "usage_count": capability.usage_count,
                "error_count": capability.error_count,
                "average_execution_time": capability.average_execution_time,
                "last_used": capability.last_used.isoformat() if capability.last_used else None,
                "success_rate": (capability.usage_count - capability.error_count) / max(capability.usage_count, 1)
            }
        else:
            # Get metrics for all capabilities
            metrics = {}
            for cap_name, capability in self.capabilities.items():
                metrics[cap_name] = {
                    "usage_count": capability.usage_count,
                    "error_count": capability.error_count,
                    "average_execution_time": capability.average_execution_time,
                    "success_rate": (capability.usage_count - capability.error_count) / max(capability.usage_count, 1)
                }
            return metrics
    
    def get_capability_dependencies(self, name: str) -> List[str]:
        """Get dependencies for a capability."""
        capability = self.capabilities.get(name)
        return capability.metadata.dependencies if capability else []
    
    def validate_dependencies(self, name: str) -> bool:
        """Validate that all dependencies for a capability are available."""
        dependencies = self.get_capability_dependencies(name)
        
        for dep in dependencies:
            if dep not in self.capabilities:
                return False
            
            dep_capability = self.capabilities[dep]
            if dep_capability.status != CapabilityStatus.AVAILABLE or not dep_capability.enabled:
                return False
        
        return True
    
    def _create_metadata_from_function(
        self,
        name: str,
        handler: Callable,
        **kwargs
    ) -> CapabilityMetadata:
        """Create metadata from function inspection."""
        # Get function signature
        sig = inspect.signature(handler)
        parameters = []
        
        for param_name, param in sig.parameters.items():
            if param_name in ['self', 'cls']:
                continue
            
            param_info = CapabilityParameter(
                name=param_name,
                type=param.annotation if param.annotation != inspect.Parameter.empty else Any,
                required=param.default == inspect.Parameter.empty,
                default=param.default if param.default != inspect.Parameter.empty else None,
                description=f"Parameter {param_name}"
            )
            parameters.append(param_info)
        
        return CapabilityMetadata(
            name=name,
            description=kwargs.get("description", handler.__doc__ or f"Capability {name}"),
            capability_type=kwargs.get("capability_type", CapabilityType.COMPUTATION),
            version=kwargs.get("version", "1.0.0"),
            author=kwargs.get("author", ""),
            tags=kwargs.get("tags", []),
            dependencies=kwargs.get("dependencies", []),
            parameters=parameters
        )
    
    def _validate_capability(self, capability: CapabilityInstance) -> bool:
        """Validate a capability instance."""
        try:
            # Check if handler is callable
            if not callable(capability.handler):
                return False
            
            # Check metadata
            if not capability.metadata.name:
                return False
            
            # Validate parameters
            for param in capability.metadata.parameters:
                if not param.name:
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Capability validation failed: {e}")
            return False
    
    def _validate_parameters(
        self,
        capability: CapabilityInstance,
        parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate and process parameters for capability execution."""
        validated_params = {}
        
        for param_def in capability.metadata.parameters:
            param_name = param_def.name
            
            if param_name in parameters:
                value = parameters[param_name]
                
                # Type validation
                if param_def.type != Any and not isinstance(value, param_def.type):
                    try:
                        # Try to convert
                        value = param_def.type(value)
                    except (ValueError, TypeError):
                        raise ValueError(f"Parameter {param_name} must be of type {param_def.type.__name__}")
                
                # Custom validation
                if param_def.validation_func:
                    if not param_def.validation_func(value):
                        raise ValueError(f"Parameter {param_name} failed validation")
                
                validated_params[param_name] = value
                
            elif param_def.required:
                if param_def.default is not None:
                    validated_params[param_name] = param_def.default
                else:
                    raise ValueError(f"Required parameter {param_name} is missing")
            
            elif param_def.default is not None:
                validated_params[param_name] = param_def.default
        
        return validated_params
    
    def _update_capability_metrics(
        self,
        capability: CapabilityInstance,
        execution_time: float,
        success: bool
    ) -> None:
        """Update performance metrics for a capability."""
        capability.usage_count += 1
        capability.last_used = datetime.now()
        
        if not success:
            capability.error_count += 1
        
        # Update average execution time
        if capability.usage_count == 1:
            capability.average_execution_time = execution_time
        else:
            # Running average
            capability.average_execution_time = (
                (capability.average_execution_time * (capability.usage_count - 1) + execution_time) /
                capability.usage_count
            )
    
    def _log_execution(
        self,
        name: str,
        parameters: Dict[str, Any],
        result: Any,
        execution_time: float,
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """Log capability execution."""
        log_entry = {
            "capability": name,
            "parameters": parameters,
            "execution_time": execution_time,
            "success": success,
            "timestamp": datetime.now().isoformat(),
            "agent_id": self.agent_id
        }
        
        if not success and error:
            log_entry["error"] = error
        
        self.execution_history.append(log_entry)
        
        # Limit history size
        if len(self.execution_history) > 1000:
            self.execution_history = self.execution_history[-1000:]
    
    def get_execution_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get capability execution history."""
        history = self.execution_history
        if limit:
            history = history[-limit:]
        return history
    
    def clear_execution_history(self) -> None:
        """Clear capability execution history."""
        self.execution_history.clear()
        self.logger.info("Cleared capability execution history")
    
    def export_capabilities(self) -> Dict[str, Any]:
        """Export capabilities configuration."""
        export_data = {
            "agent_id": self.agent_id,
            "capabilities": {},
            "exported_at": datetime.now().isoformat()
        }
        
        for name, capability in self.capabilities.items():
            export_data["capabilities"][name] = {
                "metadata": {
                    "name": capability.metadata.name,
                    "description": capability.metadata.description,
                    "capability_type": capability.metadata.capability_type.value,
                    "version": capability.metadata.version,
                    "author": capability.metadata.author,
                    "tags": capability.metadata.tags,
                    "dependencies": capability.metadata.dependencies,
                    "parameters": [
                        {
                            "name": p.name,
                            "type": p.type.__name__,
                            "required": p.required,
                            "default": p.default,
                            "description": p.description
                        }
                        for p in capability.metadata.parameters
                    ]
                },
                "status": capability.status.value,
                "enabled": capability.enabled,
                "usage_count": capability.usage_count,
                "error_count": capability.error_count,
                "average_execution_time": capability.average_execution_time
            }
        
        return export_data
    
    def get_capability_summary(self) -> Dict[str, Any]:
        """Get summary of all capabilities."""
        total_capabilities = len(self.capabilities)
        enabled_capabilities = sum(1 for c in self.capabilities.values() if c.enabled)
        available_capabilities = sum(
            1 for c in self.capabilities.values() 
            if c.status == CapabilityStatus.AVAILABLE
        )
        
        # Group by type
        type_counts = {}
        for cap_type, cap_names in self.capability_groups.items():
            type_counts[cap_type.value] = len(cap_names)
        
        return {
            "agent_id": self.agent_id,
            "total_capabilities": total_capabilities,
            "enabled_capabilities": enabled_capabilities,
            "available_capabilities": available_capabilities,
            "capabilities_by_type": type_counts,
            "total_executions": sum(c.usage_count for c in self.capabilities.values()),
            "total_errors": sum(c.error_count for c in self.capabilities.values())
        }


def capability(
    name: Optional[str] = None,
    description: Optional[str] = None,
    capability_type: CapabilityType = CapabilityType.COMPUTATION,
    version: str = "1.0.0",
    dependencies: Optional[List[str]] = None,
    tags: Optional[List[str]] = None
):
    """Decorator for registering capabilities."""
    def decorator(func: Callable) -> Callable:
        # Store capability metadata as function attribute
        func._capability_metadata = CapabilityMetadata(
            name=name or func.__name__,
            description=description or func.__doc__ or f"Capability {func.__name__}",
            capability_type=capability_type,
            version=version,
            dependencies=dependencies or [],
            tags=tags or []
        )
        return func
    
    return decorator