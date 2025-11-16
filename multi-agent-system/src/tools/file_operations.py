"""
File Operations Tool - Secure file system operations.
"""
import os
import shutil
import tempfile
import hashlib
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import asyncio
import aiofiles

from ..utils.logger import get_logger


class FileOperationsTool:
    """
    Tool for performing secure file system operations.
    Provides file reading, writing, copying, moving, and management.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("file_operations_tool")
        
        # Configuration
        self.max_file_size = self.config.get("max_file_size", 100 * 1024 * 1024)  # 100MB
        self.allowed_extensions = self.config.get("allowed_extensions", [
            ".txt", ".json", ".yaml", ".yml", ".csv", ".md", ".py", ".js", ".html", ".css"
        ])
        self.blocked_extensions = self.config.get("blocked_extensions", [
            ".exe", ".bat", ".sh", ".cmd", ".scr", ".com", ".pif"
        ])
        self.allowed_directories = self.config.get("allowed_directories", [
            "/tmp", "/var/tmp", "./workspace", "./data"
        ])
        
        # Create workspace directory if it doesn't exist
        self.workspace_dir = Path("./workspace")
        self.workspace_dir.mkdir(exist_ok=True)
        
        self.logger.info("File operations tool initialized")
    
    async def read_file(
        self,
        file_path: str,
        encoding: str = "utf-8",
        max_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Read content from a file.
        
        Args:
            file_path: Path to the file
            encoding: File encoding
            max_size: Maximum file size to read
            
        Returns:
            File content and metadata
        """
        try:
            path = Path(file_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "File path not allowed"}
            
            if not path.exists():
                return {"success": False, "error": "File does not exist"}
            
            if not path.is_file():
                return {"success": False, "error": "Path is not a file"}
            
            # Check file size
            file_size = path.stat().st_size
            max_size = max_size or self.max_file_size
            
            if file_size > max_size:
                return {"success": False, "error": f"File too large: {file_size} bytes"}
            
            # Read file content
            async with aiofiles.open(path, 'r', encoding=encoding) as f:
                content = await f.read()
            
            # Get file metadata
            stat = path.stat()
            metadata = {
                "size": file_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "mime_type": mimetypes.guess_type(str(path))[0],
                "encoding": encoding
            }
            
            return {
                "success": True,
                "content": content,
                "metadata": metadata,
                "file_path": str(path)
            }
            
        except UnicodeDecodeError:
            return {"success": False, "error": f"Cannot decode file with encoding: {encoding}"}
        except Exception as e:
            self.logger.error(f"Error reading file {file_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def write_file(
        self,
        file_path: str,
        content: str,
        encoding: str = "utf-8",
        create_dirs: bool = True,
        backup: bool = False
    ) -> Dict[str, Any]:
        """
        Write content to a file.
        
        Args:
            file_path: Path to the file
            content: Content to write
            encoding: File encoding
            create_dirs: Create parent directories if they don't exist
            backup: Create backup of existing file
            
        Returns:
            Operation result
        """
        try:
            path = Path(file_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "File path not allowed"}
            
            if not await self._validate_file_extension(path):
                return {"success": False, "error": "File extension not allowed"}
            
            # Check content size
            content_size = len(content.encode(encoding))
            if content_size > self.max_file_size:
                return {"success": False, "error": f"Content too large: {content_size} bytes"}
            
            # Create parent directories if needed
            if create_dirs:
                path.parent.mkdir(parents=True, exist_ok=True)
            
            # Create backup if requested and file exists
            backup_path = None
            if backup and path.exists():
                backup_path = await self._create_backup(path)
            
            # Write file
            async with aiofiles.open(path, 'w', encoding=encoding) as f:
                await f.write(content)
            
            # Get file metadata
            stat = path.stat()
            metadata = {
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "encoding": encoding,
                "backup_created": backup_path is not None,
                "backup_path": str(backup_path) if backup_path else None
            }
            
            return {
                "success": True,
                "file_path": str(path),
                "bytes_written": content_size,
                "metadata": metadata
            }
            
        except Exception as e:
            self.logger.error(f"Error writing file {file_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def create_file(
        self,
        file_path: str,
        content: str = "",
        encoding: str = "utf-8"
    ) -> Dict[str, Any]:
        """Create a new file with optional content."""
        path = Path(file_path).resolve()
        
        if path.exists():
            return {"success": False, "error": "File already exists"}
        
        return await self.write_file(file_path, content, encoding, create_dirs=True)
    
    async def delete_file(self, file_path: str) -> Dict[str, Any]:
        """
        Delete a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Operation result
        """
        try:
            path = Path(file_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "File path not allowed"}
            
            if not path.exists():
                return {"success": False, "error": "File does not exist"}
            
            if not path.is_file():
                return {"success": False, "error": "Path is not a file"}
            
            # Get file info before deletion
            file_size = path.stat().st_size
            
            # Delete file
            path.unlink()
            
            return {
                "success": True,
                "file_path": str(path),
                "bytes_deleted": file_size
            }
            
        except Exception as e:
            self.logger.error(f"Error deleting file {file_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def copy_file(
        self,
        source_path: str,
        destination_path: str,
        overwrite: bool = False
    ) -> Dict[str, Any]:
        """
        Copy a file to a new location.
        
        Args:
            source_path: Source file path
            destination_path: Destination file path
            overwrite: Whether to overwrite existing file
            
        Returns:
            Operation result
        """
        try:
            src_path = Path(source_path).resolve()
            dst_path = Path(destination_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(src_path):
                return {"success": False, "error": "Source path not allowed"}
            
            if not await self._validate_file_path(dst_path):
                return {"success": False, "error": "Destination path not allowed"}
            
            if not src_path.exists():
                return {"success": False, "error": "Source file does not exist"}
            
            if not src_path.is_file():
                return {"success": False, "error": "Source is not a file"}
            
            if dst_path.exists() and not overwrite:
                return {"success": False, "error": "Destination file already exists"}
            
            # Create destination directory if needed
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Copy file
            await asyncio.get_event_loop().run_in_executor(
                None, shutil.copy2, str(src_path), str(dst_path)
            )
            
            # Get file info
            src_size = src_path.stat().st_size
            dst_size = dst_path.stat().st_size
            
            return {
                "success": True,
                "source_path": str(src_path),
                "destination_path": str(dst_path),
                "bytes_copied": src_size,
                "verified": src_size == dst_size
            }
            
        except Exception as e:
            self.logger.error(f"Error copying file {source_path} to {destination_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def move_file(
        self,
        source_path: str,
        destination_path: str,
        overwrite: bool = False
    ) -> Dict[str, Any]:
        """
        Move a file to a new location.
        
        Args:
            source_path: Source file path
            destination_path: Destination file path
            overwrite: Whether to overwrite existing file
            
        Returns:
            Operation result
        """
        try:
            src_path = Path(source_path).resolve()
            dst_path = Path(destination_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(src_path):
                return {"success": False, "error": "Source path not allowed"}
            
            if not await self._validate_file_path(dst_path):
                return {"success": False, "error": "Destination path not allowed"}
            
            if not src_path.exists():
                return {"success": False, "error": "Source file does not exist"}
            
            if not src_path.is_file():
                return {"success": False, "error": "Source is not a file"}
            
            if dst_path.exists() and not overwrite:
                return {"success": False, "error": "Destination file already exists"}
            
            # Get source file size
            src_size = src_path.stat().st_size
            
            # Create destination directory if needed
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Move file
            await asyncio.get_event_loop().run_in_executor(
                None, shutil.move, str(src_path), str(dst_path)
            )
            
            return {
                "success": True,
                "source_path": str(src_path),
                "destination_path": str(dst_path),
                "bytes_moved": src_size
            }
            
        except Exception as e:
            self.logger.error(f"Error moving file {source_path} to {destination_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def list_directory(
        self,
        directory_path: str,
        recursive: bool = False,
        include_hidden: bool = False
    ) -> Dict[str, Any]:
        """
        List contents of a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to list recursively
            include_hidden: Whether to include hidden files
            
        Returns:
            Directory contents
        """
        try:
            path = Path(directory_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "Directory path not allowed"}
            
            if not path.exists():
                return {"success": False, "error": "Directory does not exist"}
            
            if not path.is_dir():
                return {"success": False, "error": "Path is not a directory"}
            
            files = []
            directories = []
            
            if recursive:
                pattern = "**/*" if include_hidden else "**/[!.]*"
                items = path.glob(pattern)
            else:
                pattern = "*" if include_hidden else "[!.]*"
                items = path.glob(pattern)
            
            for item in items:
                try:
                    stat = item.stat()
                    item_info = {
                        "name": item.name,
                        "path": str(item.relative_to(path)),
                        "size": stat.st_size,
                        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        "is_file": item.is_file(),
                        "is_directory": item.is_dir()
                    }
                    
                    if item.is_file():
                        item_info["mime_type"] = mimetypes.guess_type(str(item))[0]
                        files.append(item_info)
                    elif item.is_dir():
                        directories.append(item_info)
                        
                except (OSError, PermissionError):
                    # Skip items we can't access
                    continue
            
            return {
                "success": True,
                "directory_path": str(path),
                "files": sorted(files, key=lambda x: x["name"]),
                "directories": sorted(directories, key=lambda x: x["name"]),
                "total_files": len(files),
                "total_directories": len(directories)
            }
            
        except Exception as e:
            self.logger.error(f"Error listing directory {directory_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        Get detailed information about a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File information
        """
        try:
            path = Path(file_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "File path not allowed"}
            
            if not path.exists():
                return {"success": False, "error": "File does not exist"}
            
            stat = path.stat()
            
            # Calculate file hash for integrity
            file_hash = await self._calculate_file_hash(path)
            
            info = {
                "success": True,
                "file_path": str(path),
                "name": path.name,
                "size": stat.st_size,
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "accessed": datetime.fromtimestamp(stat.st_atime).isoformat(),
                "is_file": path.is_file(),
                "is_directory": path.is_dir(),
                "is_symlink": path.is_symlink(),
                "mime_type": mimetypes.guess_type(str(path))[0],
                "extension": path.suffix,
                "hash_md5": file_hash,
                "permissions": oct(stat.st_mode)[-3:]
            }
            
            return info
            
        except Exception as e:
            self.logger.error(f"Error getting file info for {file_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def create_directory(
        self,
        directory_path: str,
        parents: bool = True
    ) -> Dict[str, Any]:
        """
        Create a directory.
        
        Args:
            directory_path: Path to the directory
            parents: Whether to create parent directories
            
        Returns:
            Operation result
        """
        try:
            path = Path(directory_path).resolve()
            
            # Security checks
            if not await self._validate_file_path(path):
                return {"success": False, "error": "Directory path not allowed"}
            
            if path.exists():
                return {"success": False, "error": "Directory already exists"}
            
            # Create directory
            path.mkdir(parents=parents, exist_ok=False)
            
            return {
                "success": True,
                "directory_path": str(path),
                "created": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error creating directory {directory_path}: {e}")
            return {"success": False, "error": str(e)}
    
    async def _validate_file_path(self, path: Path) -> bool:
        """Validate that a file path is allowed."""
        try:
            # Check if path is within allowed directories
            for allowed_dir in self.allowed_directories:
                allowed_path = Path(allowed_dir).resolve()
                try:
                    path.relative_to(allowed_path)
                    return True
                except ValueError:
                    continue
            
            return False
            
        except Exception:
            return False
    
    async def _validate_file_extension(self, path: Path) -> bool:
        """Validate that a file extension is allowed."""
        extension = path.suffix.lower()
        
        # Check blocked extensions first
        if extension in self.blocked_extensions:
            return False
        
        # If allowed extensions are specified, check them
        if self.allowed_extensions:
            return extension in self.allowed_extensions
        
        return True
    
    async def _create_backup(self, path: Path) -> Optional[Path]:
        """Create a backup of an existing file."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = path.with_suffix(f"{path.suffix}.backup_{timestamp}")
            
            await asyncio.get_event_loop().run_in_executor(
                None, shutil.copy2, str(path), str(backup_path)
            )
            
            return backup_path
            
        except Exception as e:
            self.logger.warning(f"Failed to create backup for {path}: {e}")
            return None
    
    async def _calculate_file_hash(self, path: Path) -> str:
        """Calculate MD5 hash of a file."""
        try:
            hash_md5 = hashlib.md5()
            
            async with aiofiles.open(path, 'rb') as f:
                while chunk := await f.read(8192):
                    hash_md5.update(chunk)
            
            return hash_md5.hexdigest()
            
        except Exception:
            return ""
    
    async def cleanup_temp_files(self, max_age_hours: int = 24) -> Dict[str, Any]:
        """Clean up temporary files older than specified age."""
        try:
            temp_dir = Path(tempfile.gettempdir())
            current_time = datetime.now()
            max_age = max_age_hours * 3600  # Convert to seconds
            
            cleaned_files = []
            total_size = 0
            
            for temp_file in temp_dir.glob("*"):
                try:
                    if temp_file.is_file():
                        stat = temp_file.stat()
                        age = current_time.timestamp() - stat.st_mtime
                        
                        if age > max_age:
                            file_size = stat.st_size
                            temp_file.unlink()
                            cleaned_files.append(str(temp_file))
                            total_size += file_size
                            
                except (OSError, PermissionError):
                    continue
            
            return {
                "success": True,
                "files_cleaned": len(cleaned_files),
                "bytes_freed": total_size,
                "files": cleaned_files
            }
            
        except Exception as e:
            self.logger.error(f"Error cleaning temp files: {e}")
            return {"success": False, "error": str(e)}