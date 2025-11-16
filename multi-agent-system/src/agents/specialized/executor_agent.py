"""
Executor Agent - Specialized agent for task execution and action implementation.
"""
import asyncio
import subprocess
import tempfile
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from enum import Enum
from pathlib import Path

from ..base.agent import BaseAgent, AgentCapability
from ...tools.code_execution import CodeExecutionTool
from ...tools.file_operations import FileOperationsTool
from ...tools.api_client import APIClientTool
from ...utils.logger import get_logger


class ExecutionStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


class ExecutionEnvironment(Enum):
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    BASH = "bash"
    DOCKER = "docker"
    KUBERNETES = "kubernetes"
    API = "api"
    FILE_SYSTEM = "file_system"


class ExecutorAgent(BaseAgent):
    """
    Specialized agent for executing tasks, running code,
    and performing system operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="ExecutorAgent",
            config=config or {}
        )
        
        # Execution tools
        self.code_executor = CodeExecutionTool(self.config.get("code_execution", {}))
        self.file_operations = FileOperationsTool(self.config.get("file_operations", {}))
        self.api_client = APIClientTool(self.config.get("api_client", {}))
        
        # Execution tracking
        self.active_executions: Dict[str, Dict[str, Any]] = {}
        self.execution_history: List[Dict[str, Any]] = []
        
        # Configuration
        self.execution_timeout = self.config.get("execution_timeout", 1800)  # 30 minutes
        self.max_concurrent_executions = self.config.get("max_concurrent_executions", 3)
        self.sandbox_enabled = self.config.get("sandbox_enabled", True)
        self.allowed_environments = self.config.get("allowed_environments", [
            "python", "javascript", "bash", "api", "file_system"
        ])
        
        # Security settings
        self.restricted_commands = self.config.get("restricted_commands", [
            "rm -rf", "format", "del /f", "shutdown", "reboot"
        ])
        self.allowed_directories = self.config.get("allowed_directories", [
            "/tmp", "/var/tmp", "./workspace"
        ])
        
        self.logger.info("Executor Agent initialized")
    
    def _initialize_capabilities(self) -> None:
        """Initialize executor-specific capabilities."""
        self.capabilities = [
            AgentCapability(
                name="code_execution",
                description="Execute code in various programming languages",
                parameters={
                    "languages": ["python", "javascript", "bash", "sql"],
                    "environments": ["local", "docker", "sandbox"],
                    "timeout_seconds": self.execution_timeout
                }
            ),
            AgentCapability(
                name="file_operations",
                description="Perform file system operations",
                parameters={
                    "operations": ["read", "write", "create", "delete", "move", "copy"],
                    "allowed_paths": self.allowed_directories,
                    "max_file_size": "100MB"
                }
            ),
            AgentCapability(
                name="api_execution",
                description="Execute API calls and web requests",
                parameters={
                    "methods": ["GET", "POST", "PUT", "DELETE", "PATCH"],
                    "authentication": ["api_key", "oauth", "basic_auth"],
                    "rate_limiting": True
                }
            ),
            AgentCapability(
                name="system_commands",
                description="Execute system commands and scripts",
                parameters={
                    "shells": ["bash", "powershell", "cmd"],
                    "sandbox_mode": self.sandbox_enabled,
                    "restricted_commands": self.restricted_commands
                }
            ),
            AgentCapability(
                name="workflow_execution",
                description="Execute complex multi-step workflows",
                parameters={
                    "max_steps": 50,
                    "parallel_execution": True,
                    "error_handling": ["retry", "skip", "abort"]
                }
            ),
            AgentCapability(
                name="container_operations",
                description="Manage Docker containers and Kubernetes pods",
                parameters={
                    "container_runtimes": ["docker", "podman"],
                    "orchestrators": ["kubernetes", "docker-compose"],
                    "resource_limits": True
                }
            )
        ]
    
    async def process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming execution requests."""
        message_type = message.get("type", "")
        content = message.get("content", {})
        
        try:
            if message_type == "execution_request":
                return await self._handle_execution_request(content)
            
            elif message_type == "code_execution":
                return await self._handle_code_execution(content)
            
            elif message_type == "file_operation":
                return await self._handle_file_operation(content)
            
            elif message_type == "api_call":
                return await self._handle_api_call(content)
            
            elif message_type == "system_command":
                return await self._handle_system_command(content)
            
            elif message_type == "workflow_execution":
                return await self._handle_workflow_execution(content)
            
            elif message_type == "container_operation":
                return await self._handle_container_operation(content)
            
            elif message_type == "execution_status":
                return await self._handle_execution_status(content)
            
            elif message_type == "cancel_execution":
                return await self._handle_cancel_execution(content)
            
            else:
                return await self._handle_general_execution(content)
                
        except Exception as e:
            self.logger.error(f"Error processing execution message: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _handle_execution_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle comprehensive execution requests."""
        execution_type = content.get("execution_type")
        execution_data = content.get("execution_data")
        environment = content.get("environment", "python")
        parameters = content.get("parameters", {})
        
        if not execution_data:
            return {"status": "error", "message": "Execution data is required"}
        
        # Check concurrent execution limit
        if len(self.active_executions) >= self.max_concurrent_executions:
            return {"status": "error", "message": "Maximum concurrent executions reached"}
        
        # Validate environment
        if environment not in self.allowed_environments:
            return {"status": "error", "message": f"Environment {environment} not allowed"}
        
        # Create execution session
        execution_id = await self._create_execution_session(
            execution_type, execution_data, environment, parameters
        )
        
        # Start execution task
        execution_task = {
            "type": "comprehensive_execution",
            "execution_id": execution_id,
            "execution_type": execution_type,
            "execution_data": execution_data,
            "environment": environment,
            "parameters": parameters
        }
        
        task_id = await self.add_task(execution_task)
        
        return {
            "status": "accepted",
            "execution_id": execution_id,
            "task_id": task_id,
            "estimated_completion": self._estimate_execution_time(execution_type, execution_data)
        }
    
    async def _handle_code_execution(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle code execution requests."""
        code = content.get("code")
        language = content.get("language", "python")
        environment = content.get("environment", "local")
        timeout = content.get("timeout", self.execution_timeout)
        
        if not code:
            return {"status": "error", "message": "Code is required for execution"}
        
        try:
            # Security check
            if not await self._validate_code_security(code, language):
                return {"status": "error", "message": "Code contains restricted operations"}
            
            # Execute code
            result = await self.code_executor.execute(
                code=code,
                language=language,
                environment=environment,
                timeout=timeout
            )
            
            return {
                "status": "success",
                "execution_type": "code",
                "result": result,
                "metadata": {
                    "language": language,
                    "environment": environment,
                    "execution_time": result.get("execution_time", 0),
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Code execution failed: {e}")
            return {"status": "error", "message": f"Code execution failed: {str(e)}"}
    
    async def _handle_file_operation(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle file operation requests."""
        operation = content.get("operation")
        file_path = content.get("file_path")
        parameters = content.get("parameters", {})
        
        if not operation or not file_path:
            return {"status": "error", "message": "Operation and file path are required"}
        
        try:
            # Security check
            if not await self._validate_file_path(file_path):
                return {"status": "error", "message": "File path not allowed"}
            
            # Perform file operation
            if operation == "read":
                result = await self.file_operations.read_file(file_path)
            elif operation == "write":
                content_data = parameters.get("content", "")
                result = await self.file_operations.write_file(file_path, content_data)
            elif operation == "create":
                result = await self.file_operations.create_file(file_path, parameters.get("content", ""))
            elif operation == "delete":
                result = await self.file_operations.delete_file(file_path)
            elif operation == "move":
                destination = parameters.get("destination")
                result = await self.file_operations.move_file(file_path, destination)
            elif operation == "copy":
                destination = parameters.get("destination")
                result = await self.file_operations.copy_file(file_path, destination)
            else:
                return {"status": "error", "message": f"Unsupported file operation: {operation}"}
            
            return {
                "status": "success",
                "execution_type": "file_operation",
                "result": result,
                "metadata": {
                    "operation": operation,
                    "file_path": file_path,
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"File operation failed: {e}")
            return {"status": "error", "message": f"File operation failed: {str(e)}"}
    
    async def _handle_api_call(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle API call requests."""
        url = content.get("url")
        method = content.get("method", "GET")
        headers = content.get("headers", {})
        data = content.get("data")
        params = content.get("params", {})
        timeout = content.get("timeout", 30)
        
        if not url:
            return {"status": "error", "message": "URL is required for API call"}
        
        try:
            result = await self.api_client.make_request(
                url=url,
                method=method,
                headers=headers,
                data=data,
                params=params,
                timeout=timeout
            )
            
            return {
                "status": "success",
                "execution_type": "api_call",
                "result": result,
                "metadata": {
                    "url": url,
                    "method": method,
                    "status_code": result.get("status_code"),
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"API call failed: {e}")
            return {"status": "error", "message": f"API call failed: {str(e)}"}
    
    async def _handle_system_command(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle system command execution."""
        command = content.get("command")
        shell = content.get("shell", "bash")
        working_directory = content.get("working_directory", "/tmp")
        timeout = content.get("timeout", self.execution_timeout)
        
        if not command:
            return {"status": "error", "message": "Command is required"}
        
        try:
            # Security check
            if not await self._validate_command_security(command):
                return {"status": "error", "message": "Command contains restricted operations"}
            
            # Execute command
            result = await self._execute_system_command(
                command, shell, working_directory, timeout
            )
            
            return {
                "status": "success",
                "execution_type": "system_command",
                "result": result,
                "metadata": {
                    "command": command,
                    "shell": shell,
                    "working_directory": working_directory,
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"System command failed: {e}")
            return {"status": "error", "message": f"System command failed: {str(e)}"}
    
    async def _handle_workflow_execution(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle workflow execution requests."""
        workflow_steps = content.get("workflow_steps", [])
        execution_mode = content.get("execution_mode", "sequential")  # sequential or parallel
        error_handling = content.get("error_handling", "abort")  # abort, skip, retry
        
        if not workflow_steps:
            return {"status": "error", "message": "Workflow steps are required"}
        
        try:
            if execution_mode == "sequential":
                results = await self._execute_workflow_sequential(workflow_steps, error_handling)
            else:
                results = await self._execute_workflow_parallel(workflow_steps, error_handling)
            
            return {
                "status": "success",
                "execution_type": "workflow",
                "result": results,
                "metadata": {
                    "total_steps": len(workflow_steps),
                    "execution_mode": execution_mode,
                    "error_handling": error_handling,
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            return {"status": "error", "message": f"Workflow execution failed: {str(e)}"}
    
    async def _handle_container_operation(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle container operation requests."""
        operation = content.get("operation")
        container_config = content.get("container_config", {})
        
        if not operation:
            return {"status": "error", "message": "Container operation is required"}
        
        try:
            result = await self._execute_container_operation(operation, container_config)
            
            return {
                "status": "success",
                "execution_type": "container_operation",
                "result": result,
                "metadata": {
                    "operation": operation,
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Container operation failed: {e}")
            return {"status": "error", "message": f"Container operation failed: {str(e)}"}
    
    async def _handle_execution_status(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle execution status requests."""
        execution_id = content.get("execution_id")
        
        if execution_id and execution_id in self.active_executions:
            execution = self.active_executions[execution_id]
            return {
                "status": "success",
                "execution_status": execution["status"],
                "progress": execution.get("progress", 0),
                "result": execution.get("result"),
                "error": execution.get("error"),
                "last_updated": execution.get("last_updated")
            }
        else:
            return {
                "status": "success",
                "active_executions": len(self.active_executions),
                "total_executions_completed": len(self.execution_history)
            }
    
    async def _handle_cancel_execution(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle execution cancellation requests."""
        execution_id = content.get("execution_id")
        
        if execution_id and execution_id in self.active_executions:
            execution = self.active_executions[execution_id]
            execution["status"] = ExecutionStatus.CANCELLED.value
            execution["cancelled_at"] = datetime.now().isoformat()
            
            # Cancel the actual execution (implementation depends on execution type)
            await self._cancel_active_execution(execution_id)
            
            return {"status": "success", "message": f"Execution {execution_id} cancelled"}
        else:
            return {"status": "error", "message": "Execution not found or not active"}
    
    async def _handle_general_execution(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle general execution requests."""
        action = content.get("action")
        parameters = content.get("parameters", {})
        
        if not action:
            return {"status": "error", "message": "Action is required"}
        
        try:
            # Simple action execution
            result = await self._execute_simple_action(action, parameters)
            
            return {
                "status": "success",
                "execution_type": "general",
                "result": result,
                "metadata": {
                    "action": action,
                    "execution_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"General execution failed: {e}")
            return {"status": "error", "message": f"General execution failed: {str(e)}"}
    
    # Implementation methods
    async def _create_execution_session(
        self,
        execution_type: str,
        execution_data: Any,
        environment: str,
        parameters: Dict[str, Any]
    ) -> str:
        """Create a new execution session."""
        import uuid
        
        execution_id = str(uuid.uuid4())
        
        self.active_executions[execution_id] = {
            "id": execution_id,
            "execution_type": execution_type,
            "execution_data": execution_data,
            "environment": environment,
            "parameters": parameters,
            "status": ExecutionStatus.PENDING.value,
            "progress": 0,
            "result": None,
            "error": None,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        return execution_id
    
    async def _validate_code_security(self, code: str, language: str) -> bool:
        """Validate code for security issues."""
        # Check for restricted operations
        for restricted in self.restricted_commands:
            if restricted.lower() in code.lower():
                return False
        
        # Language-specific security checks
        if language == "python":
            dangerous_imports = ["os", "subprocess", "sys", "shutil"]
            for imp in dangerous_imports:
                if f"import {imp}" in code or f"from {imp}" in code:
                    return False
        
        return True
    
    async def _validate_file_path(self, file_path: str) -> bool:
        """Validate file path for security."""
        path = Path(file_path).resolve()
        
        # Check if path is within allowed directories
        for allowed_dir in self.allowed_directories:
            allowed_path = Path(allowed_dir).resolve()
            try:
                path.relative_to(allowed_path)
                return True
            except ValueError:
                continue
        
        return False
    
    async def _validate_command_security(self, command: str) -> bool:
        """Validate system command for security."""
        for restricted in self.restricted_commands:
            if restricted.lower() in command.lower():
                return False
        return True
    
    async def _execute_system_command(
        self,
        command: str,
        shell: str,
        working_directory: str,
        timeout: int
    ) -> Dict[str, Any]:
        """Execute a system command."""
        try:
            if shell == "bash":
                cmd = ["bash", "-c", command]
            elif shell == "powershell":
                cmd = ["powershell", "-Command", command]
            else:
                cmd = command.split()
            
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=working_directory
            )
            
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout
            )
            
            return {
                "return_code": process.returncode,
                "stdout": stdout.decode(),
                "stderr": stderr.decode(),
                "success": process.returncode == 0
            }
            
        except asyncio.TimeoutError:
            return {
                "return_code": -1,
                "stdout": "",
                "stderr": "Command timed out",
                "success": False
            }
    
    async def _execute_workflow_sequential(
        self,
        workflow_steps: List[Dict[str, Any]],
        error_handling: str
    ) -> List[Dict[str, Any]]:
        """Execute workflow steps sequentially."""
        results = []
        
        for i, step in enumerate(workflow_steps):
            try:
                result = await self._execute_workflow_step(step)
                results.append(result)
                
                if not result.get("success", False) and error_handling == "abort":
                    break
                    
            except Exception as e:
                error_result = {"success": False, "error": str(e), "step_index": i}
                results.append(error_result)
                
                if error_handling == "abort":
                    break
        
        return results
    
    async def _execute_workflow_parallel(
        self,
        workflow_steps: List[Dict[str, Any]],
        error_handling: str
    ) -> List[Dict[str, Any]]:
        """Execute workflow steps in parallel."""
        tasks = []
        
        for step in workflow_steps:
            task = asyncio.create_task(self._execute_workflow_step(step))
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to error results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "success": False,
                    "error": str(result),
                    "step_index": i
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def _execute_workflow_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single workflow step."""
        step_type = step.get("type")
        step_data = step.get("data", {})
        
        if step_type == "code":
            return await self._handle_code_execution(step_data)
        elif step_type == "api":
            return await self._handle_api_call(step_data)
        elif step_type == "file":
            return await self._handle_file_operation(step_data)
        elif step_type == "command":
            return await self._handle_system_command(step_data)
        else:
            return {"success": False, "error": f"Unknown step type: {step_type}"}
    
    async def _execute_container_operation(
        self,
        operation: str,
        container_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute container operations."""
        # Placeholder implementation for container operations
        return {
            "operation": operation,
            "success": True,
            "message": f"Container operation {operation} completed (placeholder)"
        }
    
    async def _execute_simple_action(self, action: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute simple actions."""
        # Placeholder implementation for simple actions
        return {
            "action": action,
            "parameters": parameters,
            "success": True,
            "message": f"Action {action} completed"
        }
    
    async def _cancel_active_execution(self, execution_id: str) -> None:
        """Cancel an active execution."""
        # Implementation would depend on the execution type
        # For now, just mark as cancelled
        if execution_id in self.active_executions:
            self.active_executions[execution_id]["status"] = ExecutionStatus.CANCELLED.value
    
    def _estimate_execution_time(self, execution_type: str, execution_data: Any) -> str:
        """Estimate execution completion time."""
        base_times = {
            "code": 30,
            "file_operation": 10,
            "api_call": 15,
            "system_command": 60,
            "workflow": 120,
            "container": 180
        }
        
        estimated_seconds = base_times.get(execution_type, 60)
        return f"{estimated_seconds} seconds"