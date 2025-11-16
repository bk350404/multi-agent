"""
Resource Allocator - Manages and allocates resources across agents and tasks.
"""
import asyncio
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import heapq

from ..utils.logger import get_logger


class ResourceType(Enum):
    CPU = "cpu"
    MEMORY = "memory"
    STORAGE = "storage"
    NETWORK = "network"
    GPU = "gpu"
    CUSTOM = "custom"


class AllocationStatus(Enum):
    PENDING = "pending"
    ALLOCATED = "allocated"
    ACTIVE = "active"
    RELEASED = "released"
    EXPIRED = "expired"


@dataclass
class Resource:
    """Represents a system resource."""
    id: str
    name: str
    resource_type: ResourceType
    total_capacity: float
    available_capacity: float
    unit: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ResourceRequest:
    """Represents a request for resources."""
    id: str
    requester_id: str
    resource_requirements: Dict[str, float]  # resource_id -> amount
    priority: int = 1
    duration: Optional[int] = None  # seconds
    deadline: Optional[datetime] = None
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResourceAllocation:
    """Represents an allocated resource."""
    id: str
    request_id: str
    resource_id: str
    allocated_amount: float
    requester_id: str
    status: AllocationStatus = AllocationStatus.PENDING
    allocated_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ResourceAllocator:
    """
    Manages resource allocation across agents and tasks with optimization
    and conflict resolution.
    """
    
    def __init__(self, allocator_id: str, config: Optional[Dict[str, Any]] = None):
        self.allocator_id = allocator_id
        self.config = config or {}
        self.logger = get_logger(f"resource_allocator.{allocator_id}")
        
        # Resource management
        self.resources: Dict[str, Resource] = {}
        self.allocations: Dict[str, ResourceAllocation] = {}
        self.pending_requests: List[Tuple[int, str, ResourceRequest]] = []  # Priority queue
        
        # Allocation strategies
        self.allocation_strategy = self.config.get("allocation_strategy", "first_fit")
        self.optimization_enabled = self.config.get("optimization_enabled", True)
        self.preemption_enabled = self.config.get("preemption_enabled", False)
        
        # Configuration
        self.max_allocation_time = self.config.get("max_allocation_time", 3600)  # 1 hour
        self.cleanup_interval = self.config.get("cleanup_interval", 300)  # 5 minutes
        self.reservation_buffer = self.config.get("reservation_buffer", 0.1)  # 10% buffer
        
        # Statistics
        self.stats = {
            "requests_received": 0,
            "requests_fulfilled": 0,
            "requests_rejected": 0,
            "allocations_active": 0,
            "resources_utilized": 0.0,
            "conflicts_resolved": 0
        }
        
        # Background tasks
        self.cleanup_task: Optional[asyncio.Task] = None
        self.optimization_task: Optional[asyncio.Task] = None
        self.shutdown_event = asyncio.Event()
        
        self.logger.info(f"Resource allocator '{allocator_id}' initialized")
    
    async def initialize(self) -> None:
        """Initialize the resource allocator."""
        try:
            # Start background tasks
            self.cleanup_task = asyncio.create_task(self._background_cleanup())
            
            if self.optimization_enabled:
                self.optimization_task = asyncio.create_task(self._background_optimization())
            
            self.logger.info("Resource allocator initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize resource allocator: {e}")
            raise
    
    async def add_resource(self, resource: Resource) -> bool:
        """
        Add a resource to the allocator.
        
        Args:
            resource: Resource to add
            
        Returns:
            Success status
        """
        try:
            self.resources[resource.id] = resource
            self.logger.info(f"Added resource: {resource.name} ({resource.id}) - Capacity: {resource.total_capacity} {resource.unit}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to add resource {resource.id}: {e}")
            return False
    
    async def request_resources(self, request: ResourceRequest) -> Optional[str]:
        """
        Request resource allocation.
        
        Args:
            request: Resource request
            
        Returns:
            Request ID if accepted, None if rejected
        """
        try:
            self.stats["requests_received"] += 1
            
            # Validate request
            if not await self._validate_request(request):
                self.stats["requests_rejected"] += 1
                return None
            
            # Check immediate availability
            if await self._can_fulfill_immediately(request):
                allocation_ids = await self._allocate_resources(request)
                if allocation_ids:
                    self.stats["requests_fulfilled"] += 1
                    self.logger.info(f"Immediately fulfilled request {request.id}")
                    return request.id
            
            # Add to pending queue
            priority = -request.priority  # Negative for max-heap behavior
            heapq.heappush(self.pending_requests, (priority, request.created_at.timestamp(), request))
            
            self.logger.info(f"Queued resource request {request.id} from {request.requester_id}")
            return request.id
            
        except Exception as e:
            self.logger.error(f"Failed to process resource request: {e}")
            self.stats["requests_rejected"] += 1
            return None
    
    async def release_resources(self, requester_id: str, allocation_ids: Optional[List[str]] = None) -> bool:
        """
        Release allocated resources.
        
        Args:
            requester_id: ID of the requester
            allocation_ids: Optional specific allocation IDs to release
            
        Returns:
            Success status
        """
        try:
            released_count = 0
            
            # Find allocations to release
            allocations_to_release = []
            
            if allocation_ids:
                # Release specific allocations
                for alloc_id in allocation_ids:
                    if alloc_id in self.allocations:
                        allocation = self.allocations[alloc_id]
                        if allocation.requester_id == requester_id:
                            allocations_to_release.append(allocation)
            else:
                # Release all allocations for requester
                for allocation in self.allocations.values():
                    if allocation.requester_id == requester_id and allocation.status == AllocationStatus.ACTIVE:
                        allocations_to_release.append(allocation)
            
            # Release allocations
            for allocation in allocations_to_release:
                await self._release_allocation(allocation)
                released_count += 1
            
            # Process pending requests
            await self._process_pending_requests()
            
            self.logger.info(f"Released {released_count} allocations for {requester_id}")
            return released_count > 0
            
        except Exception as e:
            self.logger.error(f"Failed to release resources for {requester_id}: {e}")
            return False
    
    async def get_resource_status(self, resource_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get resource status information.
        
        Args:
            resource_id: Optional specific resource ID
            
        Returns:
            Resource status information
        """
        try:
            if resource_id:
                # Get specific resource status
                if resource_id not in self.resources:
                    return {}
                
                resource = self.resources[resource_id]
                allocations = [
                    alloc for alloc in self.allocations.values()
                    if alloc.resource_id == resource_id and alloc.status == AllocationStatus.ACTIVE
                ]
                
                allocated_amount = sum(alloc.allocated_amount for alloc in allocations)
                
                return {
                    "resource_id": resource_id,
                    "name": resource.name,
                    "type": resource.resource_type.value,
                    "total_capacity": resource.total_capacity,
                    "available_capacity": resource.available_capacity,
                    "allocated_amount": allocated_amount,
                    "utilization_percent": (allocated_amount / resource.total_capacity * 100) if resource.total_capacity > 0 else 0,
                    "active_allocations": len(allocations)
                }
            else:
                # Get all resources status
                status = {}
                for rid in self.resources:
                    status[rid] = await self.get_resource_status(rid)
                
                return {
                    "resources": status,
                    "total_resources": len(self.resources),
                    "pending_requests": len(self.pending_requests),
                    "active_allocations": len([a for a in self.allocations.values() if a.status == AllocationStatus.ACTIVE])
                }
                
        except Exception as e:
            self.logger.error(f"Failed to get resource status: {e}")
            return {}
    
    async def get_allocation_info(self, requester_id: str) -> List[Dict[str, Any]]:
        """
        Get allocation information for a requester.
        
        Args:
            requester_id: ID of the requester
            
        Returns:
            List of allocation information
        """
        try:
            allocations = [
                alloc for alloc in self.allocations.values()
                if alloc.requester_id == requester_id
            ]
            
            allocation_info = []
            for allocation in allocations:
                resource = self.resources.get(allocation.resource_id)
                
                info = {
                    "allocation_id": allocation.id,
                    "resource_id": allocation.resource_id,
                    "resource_name": resource.name if resource else "Unknown",
                    "allocated_amount": allocation.allocated_amount,
                    "status": allocation.status.value,
                    "allocated_at": allocation.allocated_at.isoformat() if allocation.allocated_at else None,
                    "expires_at": allocation.expires_at.isoformat() if allocation.expires_at else None
                }
                allocation_info.append(info)
            
            return allocation_info
            
        except Exception as e:
            self.logger.error(f"Failed to get allocation info for {requester_id}: {e}")
            return []
    
    async def optimize_allocations(self) -> Dict[str, Any]:
        """
        Optimize current resource allocations.
        
        Returns:
            Optimization results
        """
        try:
            optimization_results = {
                "reallocations": 0,
                "efficiency_improvement": 0.0,
                "conflicts_resolved": 0
            }
            
            # Analyze current allocations
            current_efficiency = await self._calculate_allocation_efficiency()
            
            # Find optimization opportunities
            opportunities = await self._find_optimization_opportunities()
            
            # Apply optimizations
            for opportunity in opportunities:
                if await self._apply_optimization(opportunity):
                    optimization_results["reallocations"] += 1
            
            # Calculate new efficiency
            new_efficiency = await self._calculate_allocation_efficiency()
            optimization_results["efficiency_improvement"] = new_efficiency - current_efficiency
            
            self.logger.info(f"Optimization completed: {optimization_results}")
            return optimization_results
            
        except Exception as e:
            self.logger.error(f"Allocation optimization failed: {e}")
            return {"error": str(e)}
    
    async def _validate_request(self, request: ResourceRequest) -> bool:
        """Validate a resource request."""
        # Check if all requested resources exist
        for resource_id in request.resource_requirements:
            if resource_id not in self.resources:
                self.logger.warning(f"Unknown resource {resource_id} in request {request.id}")
                return False
        
        # Check if requested amounts are reasonable
        for resource_id, amount in request.resource_requirements.items():
            resource = self.resources[resource_id]
            if amount > resource.total_capacity:
                self.logger.warning(f"Request {request.id} exceeds resource capacity")
                return False
        
        return True
    
    async def _can_fulfill_immediately(self, request: ResourceRequest) -> bool:
        """Check if a request can be fulfilled immediately."""
        for resource_id, required_amount in request.resource_requirements.items():
            resource = self.resources[resource_id]
            
            # Calculate currently allocated amount
            allocated_amount = sum(
                alloc.allocated_amount for alloc in self.allocations.values()
                if alloc.resource_id == resource_id and alloc.status == AllocationStatus.ACTIVE
            )
            
            available = resource.total_capacity - allocated_amount
            if available < required_amount:
                return False
        
        return True
    
    async def _allocate_resources(self, request: ResourceRequest) -> List[str]:
        """Allocate resources for a request."""
        allocation_ids = []
        
        try:
            for resource_id, amount in request.resource_requirements.items():
                allocation_id = f"{request.id}_{resource_id}"
                
                allocation = ResourceAllocation(
                    id=allocation_id,
                    request_id=request.id,
                    resource_id=resource_id,
                    allocated_amount=amount,
                    requester_id=request.requester_id,
                    status=AllocationStatus.ALLOCATED,
                    allocated_at=datetime.now()
                )
                
                # Set expiration if duration specified
                if request.duration:
                    allocation.expires_at = datetime.now() + timedelta(seconds=request.duration)
                
                self.allocations[allocation_id] = allocation
                allocation_ids.append(allocation_id)
                
                # Update resource availability
                resource = self.resources[resource_id]
                resource.available_capacity -= amount
            
            # Activate allocations
            for allocation_id in allocation_ids:
                self.allocations[allocation_id].status = AllocationStatus.ACTIVE
            
            self.stats["allocations_active"] += len(allocation_ids)
            
        except Exception as e:
            # Rollback on error
            for allocation_id in allocation_ids:
                if allocation_id in self.allocations:
                    allocation = self.allocations[allocation_id]
                    resource = self.resources[allocation.resource_id]
                    resource.available_capacity += allocation.allocated_amount
                    del self.allocations[allocation_id]
            
            self.logger.error(f"Failed to allocate resources for request {request.id}: {e}")
            return []
        
        return allocation_ids
    
    async def _release_allocation(self, allocation: ResourceAllocation) -> None:
        """Release a specific allocation."""
        try:
            # Update resource availability
            resource = self.resources[allocation.resource_id]
            resource.available_capacity += allocation.allocated_amount
            
            # Update allocation status
            allocation.status = AllocationStatus.RELEASED
            
            self.stats["allocations_active"] -= 1
            
        except Exception as e:
            self.logger.error(f"Failed to release allocation {allocation.id}: {e}")
    
    async def _process_pending_requests(self) -> None:
        """Process pending resource requests."""
        fulfilled_requests = []
        
        while self.pending_requests:
            # Get highest priority request
            priority, timestamp, request = heapq.heappop(self.pending_requests)
            
            # Check if request can be fulfilled
            if await self._can_fulfill_immediately(request):
                allocation_ids = await self._allocate_resources(request)
                if allocation_ids:
                    fulfilled_requests.append(request.id)
                    self.stats["requests_fulfilled"] += 1
                    self.logger.info(f"Fulfilled pending request {request.id}")
                else:
                    # Put back in queue if allocation failed
                    heapq.heappush(self.pending_requests, (priority, timestamp, request))
                    break
            else:
                # Put back in queue and stop processing
                heapq.heappush(self.pending_requests, (priority, timestamp, request))
                break
    
    async def _calculate_allocation_efficiency(self) -> float:
        """Calculate current allocation efficiency."""
        total_capacity = sum(resource.total_capacity for resource in self.resources.values())
        if total_capacity == 0:
            return 0.0
        
        total_allocated = sum(
            alloc.allocated_amount for alloc in self.allocations.values()
            if alloc.status == AllocationStatus.ACTIVE
        )
        
        return total_allocated / total_capacity
    
    async def _find_optimization_opportunities(self) -> List[Dict[str, Any]]:
        """Find opportunities for allocation optimization."""
        opportunities = []
        
        # Find fragmented resources
        for resource in self.resources.values():
            allocated_amount = sum(
                alloc.allocated_amount for alloc in self.allocations.values()
                if alloc.resource_id == resource.id and alloc.status == AllocationStatus.ACTIVE
            )
            
            utilization = allocated_amount / resource.total_capacity if resource.total_capacity > 0 else 0
            
            # Look for underutilized resources
            if utilization < 0.3:  # Less than 30% utilized
                opportunities.append({
                    "type": "consolidation",
                    "resource_id": resource.id,
                    "current_utilization": utilization
                })
        
        return opportunities
    
    async def _apply_optimization(self, opportunity: Dict[str, Any]) -> bool:
        """Apply a specific optimization opportunity."""
        try:
            if opportunity["type"] == "consolidation":
                # Implement consolidation logic
                return await self._consolidate_allocations(opportunity["resource_id"])
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to apply optimization: {e}")
            return False
    
    async def _consolidate_allocations(self, resource_id: str) -> bool:
        """Consolidate allocations for a resource."""
        # This is a placeholder for consolidation logic
        # In a real implementation, this would move allocations to optimize resource usage
        return True
    
    async def _background_cleanup(self) -> None:
        """Background task for cleaning up expired allocations."""
        while not self.shutdown_event.is_set():
            try:
                current_time = datetime.now()
                expired_allocations = []
                
                # Find expired allocations
                for allocation in self.allocations.values():
                    if (allocation.expires_at and 
                        current_time > allocation.expires_at and 
                        allocation.status == AllocationStatus.ACTIVE):
                        expired_allocations.append(allocation)
                
                # Release expired allocations
                for allocation in expired_allocations:
                    await self._release_allocation(allocation)
                    allocation.status = AllocationStatus.EXPIRED
                    self.logger.info(f"Expired allocation {allocation.id}")
                
                # Process pending requests if resources were freed
                if expired_allocations:
                    await self._process_pending_requests()
                
                # Wait for next cleanup cycle
                try:
                    await asyncio.wait_for(
                        self.shutdown_event.wait(),
                        timeout=self.cleanup_interval
                    )
                    break  # Shutdown requested
                except asyncio.TimeoutError:
                    continue  # Continue cleanup cycle
                    
            except Exception as e:
                self.logger.error(f"Error in background cleanup: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def _background_optimization(self) -> None:
        """Background task for continuous optimization."""
        optimization_interval = self.config.get("optimization_interval", 1800)  # 30 minutes
        
        while not self.shutdown_event.is_set():
            try:
                await self.optimize_allocations()
                
                # Wait for next optimization cycle
                try:
                    await asyncio.wait_for(
                        self.shutdown_event.wait(),
                        timeout=optimization_interval
                    )
                    break  # Shutdown requested
                except asyncio.TimeoutError:
                    continue  # Continue optimization cycle
                    
            except Exception as e:
                self.logger.error(f"Error in background optimization: {e}")
                await asyncio.sleep(300)  # Wait 5 minutes before retrying
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get resource allocation statistics."""
        # Calculate current utilization
        total_capacity = sum(resource.total_capacity for resource in self.resources.values())
        total_allocated = sum(
            alloc.allocated_amount for alloc in self.allocations.values()
            if alloc.status == AllocationStatus.ACTIVE
        )
        
        utilization = (total_allocated / total_capacity * 100) if total_capacity > 0 else 0
        
        return {
            **self.stats,
            "total_resources": len(self.resources),
            "total_capacity": total_capacity,
            "total_allocated": total_allocated,
            "utilization_percent": utilization,
            "pending_requests": len(self.pending_requests),
            "allocation_strategy": self.allocation_strategy
        }
    
    async def shutdown(self) -> None:
        """Shutdown the resource allocator."""
        self.shutdown_event.set()
        
        # Cancel background tasks
        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass
        
        if self.optimization_task:
            self.optimization_task.cancel()
            try:
                await self.optimization_task
            except asyncio.CancelledError:
                pass
        
        self.logger.info("Resource allocator shutdown complete")