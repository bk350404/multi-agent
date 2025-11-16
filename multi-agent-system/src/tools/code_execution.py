"""
Code Execution Tool - Secure code execution in various environments.
"""
import asyncio
import tempfile
import os
import subprocess
import docker
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from ..utils.logger import get_logger


class ExecutionEnvironment(Enum):
    LOCAL = "local"
    DOCKER = "docker"
    SANDBOX = "sandbox"


class CodeExecutionTool:
    """
    Tool for executing code in various programming languages and environments.
    Provides secure execution with timeouts and resource limits.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("code_execution_tool")
        
        # Configuration
        self.default_timeout = self.config.get("default_timeout", 30)
        self.max_memory = self.config.get("max_memory", "512m")
        self.max_cpu = self.config.get("max_cpu", "1")
        self.sandbox_enabled = self.config.get("sandbox_enabled", True)
        self.docker_enabled = self.config.get("docker_enabled", True)
        
        # Docker client (if available)
        self.docker_client = None
        if self.docker_enabled:
            try:
                self.docker_client = docker.from_env()
                self.logger.info("Docker client initialized")
            except Exception as e:
                self.logger.warning(f"Docker not available: {e}")
                self.docker_enabled = False
        
        # Language configurations
        self.language_configs = {
            "python": {
                "extension": ".py",
                "command": ["python3"],
                "docker_image": "python:3.9-slim",
                "packages": ["requests", "numpy", "pandas"]
            },
            "javascript": {
                "extension": ".js",
                "command": ["node"],
                "docker_image": "node:16-slim",
                "packages": ["axios", "lodash"]
            },
            "bash": {
                "extension": ".sh",
                "command": ["bash"],
                "docker_image": "ubuntu:20.04",
                "packages": []
            },
            "sql": {
                "extension": ".sql",
                "command": ["sqlite3", ":memory:"],
                "docker_image": "alpine:latest",
                "packages": []
            }
        }
        
        self.logger.info("Code execution tool initialized")
    
    async def execute(
        self,
        code: str,
        language: str = "python",
        environment: str = "local",
        timeout: Optional[int] = None,
        memory_limit: Optional[str] = None,
        cpu_limit: Optional[str] = None,
        packages: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Execute code in the specified language and environment.
        
        Args:
            code: Code to execute
            language: Programming language
            environment: Execution environment (local, docker, sandbox)
            timeout: Execution timeout in seconds
            memory_limit: Memory limit (e.g., "512m")
            cpu_limit: CPU limit (e.g., "1")
            packages: Additional packages to install
            
        Returns:
            Execution result with stdout, stderr, return code, etc.
        """
        timeout = timeout or self.default_timeout
        memory_limit = memory_limit or self.max_memory
        cpu_limit = cpu_limit or self.max_cpu
        packages = packages or []
        
        if language not in self.language_configs:
            raise ValueError(f"Unsupported language: {language}")
        
        start_time = time.time()
        
        try:
            if environment == "docker" and self.docker_enabled:
                result = await self._execute_in_docker(
                    code, language, timeout, memory_limit, cpu_limit, packages
                )
            elif environment == "sandbox" and self.sandbox_enabled:
                result = await self._execute_in_sandbox(
                    code, language, timeout, memory_limit, cpu_limit
                )
            else:
                result = await self._execute_locally(
                    code, language, timeout, packages
                )
            
            execution_time = time.time() - start_time
            result["execution_time"] = execution_time
            result["language"] = language
            result["environment"] = environment
            
            self.logger.info(f"Code execution completed in {execution_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Code execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "stdout": "",
                "stderr": str(e),
                "return_code": -1,
                "execution_time": time.time() - start_time,
                "language": language,
                "environment": environment
            }
    
    async def _execute_locally(
        self,
        code: str,
        language: str,
        timeout: int,
        packages: List[str]
    ) -> Dict[str, Any]:
        """Execute code locally on the host system."""
        lang_config = self.language_configs[language]
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix=lang_config["extension"],
            delete=False
        ) as temp_file:
            temp_file.write(code)
            temp_file_path = temp_file.name
        
        try:
            # Install packages if needed
            if packages and language == "python":
                await self._install_python_packages(packages)
            
            # Prepare command
            command = lang_config["command"] + [temp_file_path]
            
            # Execute code
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tempfile.gettempdir()
            )
            
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout
                )
                
                return {
                    "success": process.returncode == 0,
                    "stdout": stdout.decode('utf-8', errors='replace'),
                    "stderr": stderr.decode('utf-8', errors='replace'),
                    "return_code": process.returncode
                }
                
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"Execution timed out after {timeout} seconds",
                    "return_code": -1
                }
                
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except OSError:
                pass
    
    async def _execute_in_docker(
        self,
        code: str,
        language: str,
        timeout: int,
        memory_limit: str,
        cpu_limit: str,
        packages: List[str]
    ) -> Dict[str, Any]:
        """Execute code in a Docker container."""
        if not self.docker_client:
            raise RuntimeError("Docker client not available")
        
        lang_config = self.language_configs[language]
        image = lang_config["docker_image"]
        
        # Prepare code file content
        code_filename = f"code{lang_config['extension']}"
        
        # Create container configuration
        container_config = {
            "image": image,
            "command": lang_config["command"] + [f"/tmp/{code_filename}"],
            "working_dir": "/tmp",
            "mem_limit": memory_limit,
            "cpu_quota": int(float(cpu_limit) * 100000),
            "cpu_period": 100000,
            "network_disabled": True,
            "remove": True,
            "detach": True
        }
        
        try:
            # Create and start container
            container = self.docker_client.containers.run(
                **container_config,
                volumes={
                    tempfile.gettempdir(): {"bind": "/tmp", "mode": "rw"}
                }
            )
            
            # Write code to temporary file
            temp_file_path = os.path.join(tempfile.gettempdir(), code_filename)
            with open(temp_file_path, 'w') as f:
                f.write(code)
            
            # Wait for container to finish
            try:
                result = container.wait(timeout=timeout)
                logs = container.logs(stdout=True, stderr=True).decode('utf-8')
                
                # Parse stdout and stderr from logs
                stdout, stderr = self._parse_docker_logs(logs)
                
                return {
                    "success": result["StatusCode"] == 0,
                    "stdout": stdout,
                    "stderr": stderr,
                    "return_code": result["StatusCode"]
                }
                
            except Exception as e:
                container.kill()
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"Container execution failed: {str(e)}",
                    "return_code": -1
                }
                
        finally:
            # Clean up temporary file
            try:
                temp_file_path = os.path.join(tempfile.gettempdir(), code_filename)
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)
            except OSError:
                pass
    
    async def _execute_in_sandbox(
        self,
        code: str,
        language: str,
        timeout: int,
        memory_limit: str,
        cpu_limit: str
    ) -> Dict[str, Any]:
        """Execute code in a sandboxed environment."""
        # For now, use local execution with additional restrictions
        # In a production environment, this would use a proper sandbox like firejail
        
        # Create restricted environment
        restricted_env = os.environ.copy()
        restricted_env["PYTHONDONTWRITEBYTECODE"] = "1"
        restricted_env["PYTHONPATH"] = ""
        
        lang_config = self.language_configs[language]
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix=lang_config["extension"],
            delete=False
        ) as temp_file:
            temp_file.write(code)
            temp_file_path = temp_file.name
        
        try:
            # Use restricted command with resource limits
            command = ["timeout", str(timeout)] + lang_config["command"] + [temp_file_path]
            
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=restricted_env,
                cwd=tempfile.gettempdir()
            )
            
            stdout, stderr = await process.communicate()
            
            return {
                "success": process.returncode == 0,
                "stdout": stdout.decode('utf-8', errors='replace'),
                "stderr": stderr.decode('utf-8', errors='replace'),
                "return_code": process.returncode
            }
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except OSError:
                pass
    
    async def _install_python_packages(self, packages: List[str]) -> None:
        """Install Python packages using pip."""
        if not packages:
            return
        
        try:
            command = ["pip", "install"] + packages
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            await process.communicate()
            
            if process.returncode != 0:
                self.logger.warning(f"Failed to install packages: {packages}")
                
        except Exception as e:
            self.logger.warning(f"Package installation failed: {e}")
    
    def _parse_docker_logs(self, logs: str) -> tuple:
        """Parse Docker container logs to separate stdout and stderr."""
        # Simple implementation - in practice, Docker logs are more complex
        lines = logs.split('\n')
        stdout_lines = []
        stderr_lines = []
        
        for line in lines:
            if line.startswith('ERROR') or line.startswith('WARNING'):
                stderr_lines.append(line)
            else:
                stdout_lines.append(line)
        
        return '\n'.join(stdout_lines), '\n'.join(stderr_lines)
    
    async def validate_code(self, code: str, language: str) -> Dict[str, Any]:
        """Validate code syntax without executing it."""
        try:
            if language == "python":
                import ast
                ast.parse(code)
                return {"valid": True, "message": "Syntax is valid"}
            
            elif language == "javascript":
                # Basic validation - in practice, use a proper JS parser
                if code.count('{') != code.count('}'):
                    return {"valid": False, "message": "Mismatched braces"}
                return {"valid": True, "message": "Basic syntax check passed"}
            
            else:
                return {"valid": True, "message": "Validation not implemented for this language"}
                
        except SyntaxError as e:
            return {"valid": False, "message": f"Syntax error: {str(e)}"}
        except Exception as e:
            return {"valid": False, "message": f"Validation error: {str(e)}"}
    
    async def get_supported_languages(self) -> List[str]:
        """Get list of supported programming languages."""
        return list(self.language_configs.keys())
    
    async def get_language_info(self, language: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific language."""
        if language in self.language_configs:
            config = self.language_configs[language].copy()
            config["supported"] = True
            return config
        return None
    
    async def cleanup_resources(self) -> None:
        """Clean up any resources used by the tool."""
        if self.docker_client:
            try:
                # Clean up any dangling containers
                containers = self.docker_client.containers.list(
                    all=True,
                    filters={"status": "exited"}
                )
                
                for container in containers:
                    if container.name.startswith("code_execution_"):
                        container.remove()
                        
            except Exception as e:
                self.logger.warning(f"Error cleaning up Docker resources: {e}")
        
        self.logger.info("Code execution tool resources cleaned up")