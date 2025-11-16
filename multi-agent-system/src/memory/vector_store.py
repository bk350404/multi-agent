"""
Vector Store - Vector database for semantic search and knowledge management.
"""
import asyncio
import json
import numpy as np
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import pickle
import faiss
from sentence_transformers import SentenceTransformer

from ..utils.logger import get_logger


@dataclass
class Document:
    """Represents a document in the vector store."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class SearchResult:
    """Represents a search result from the vector store."""
    document: Document
    score: float
    rank: int


class VectorStore:
    """
    Vector database for storing and searching documents using semantic embeddings.
    Supports similarity search, clustering, and knowledge management.
    """
    
    def __init__(self, store_name: str, config: Optional[Dict[str, Any]] = None):
        self.store_name = store_name
        self.config = config or {}
        self.logger = get_logger(f"vector_store.{store_name}")
        
        # Configuration
        self.embedding_model_name = self.config.get("embedding_model", "all-MiniLM-L6-v2")
        self.embedding_dimension = self.config.get("embedding_dimension", 384)
        self.max_documents = self.config.get("max_documents", 10000)
        self.similarity_threshold = self.config.get("similarity_threshold", 0.7)
        
        # Storage
        self.documents: Dict[str, Document] = {}
        self.document_ids: List[str] = []
        
        # Vector index
        self.index: Optional[faiss.Index] = None
        self.embedding_model: Optional[SentenceTransformer] = None
        
        # Persistence
        self.persist_path = self.config.get("persist_path", f"data/vectors/{store_name}")
        self.auto_persist = self.config.get("auto_persist", True)
        
        # Statistics
        self.stats = {
            "documents_added": 0,
            "documents_updated": 0,
            "documents_deleted": 0,
            "searches_performed": 0,
            "total_embeddings_generated": 0
        }
        
        self.logger.info(f"Vector store '{store_name}' initialized")
    
    async def initialize(self) -> None:
        """Initialize the vector store."""
        try:
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
            
            # Initialize FAISS index
            self.index = faiss.IndexFlatIP(self.embedding_dimension)  # Inner product for cosine similarity
            
            # Load persisted data if available
            await self._load_persisted_data()
            
            self.logger.info(f"Vector store initialized with {len(self.documents)} documents")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize vector store: {e}")
            raise
    
    async def add_document(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None
    ) -> str:
        """
        Add a document to the vector store.
        
        Args:
            content: Document content
            metadata: Document metadata
            document_id: Optional document ID (generated if not provided)
            
        Returns:
            Document ID
        """
        import uuid
        
        document_id = document_id or str(uuid.uuid4())
        metadata = metadata or {}
        
        try:
            # Generate embedding
            embedding = await self._generate_embedding(content)
            
            # Create document
            document = Document(
                id=document_id,
                content=content,
                metadata=metadata,
                embedding=embedding
            )
            
            # Check if document already exists
            if document_id in self.documents:
                return await self.update_document(document_id, content, metadata)
            
            # Check storage limits
            if len(self.documents) >= self.max_documents:
                await self._remove_oldest_document()
            
            # Add to storage
            self.documents[document_id] = document
            self.document_ids.append(document_id)
            
            # Add to vector index
            if self.index is not None:
                # Normalize embedding for cosine similarity
                normalized_embedding = embedding / np.linalg.norm(embedding)
                self.index.add(normalized_embedding.reshape(1, -1))
            
            self.stats["documents_added"] += 1
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            self.logger.debug(f"Added document {document_id}")
            return document_id
            
        except Exception as e:
            self.logger.error(f"Failed to add document: {e}")
            raise
    
    async def update_document(
        self,
        document_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update an existing document.
        
        Args:
            document_id: Document ID
            content: New content (optional)
            metadata: New metadata (optional)
            
        Returns:
            Success status
        """
        if document_id not in self.documents:
            return False
        
        try:
            document = self.documents[document_id]
            
            # Update content and regenerate embedding if needed
            if content is not None and content != document.content:
                document.content = content
                document.embedding = await self._generate_embedding(content)
                
                # Update vector index
                if self.index is not None:
                    # Find document index
                    doc_index = self.document_ids.index(document_id)
                    
                    # Remove old embedding
                    self.index.remove_ids(np.array([doc_index]))
                    
                    # Add new embedding
                    normalized_embedding = document.embedding / np.linalg.norm(document.embedding)
                    self.index.add(normalized_embedding.reshape(1, -1))
            
            # Update metadata
            if metadata is not None:
                document.metadata.update(metadata)
            
            document.updated_at = datetime.now()
            self.stats["documents_updated"] += 1
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            self.logger.debug(f"Updated document {document_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update document {document_id}: {e}")
            return False
    
    async def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the vector store.
        
        Args:
            document_id: Document ID
            
        Returns:
            Success status
        """
        if document_id not in self.documents:
            return False
        
        try:
            # Find document index
            doc_index = self.document_ids.index(document_id)
            
            # Remove from vector index
            if self.index is not None:
                self.index.remove_ids(np.array([doc_index]))
            
            # Remove from storage
            del self.documents[document_id]
            self.document_ids.remove(document_id)
            
            self.stats["documents_deleted"] += 1
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            self.logger.debug(f"Deleted document {document_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete document {document_id}: {e}")
            return False
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        similarity_threshold: Optional[float] = None,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            metadata_filter: Filter by metadata
            
        Returns:
            List of search results
        """
        if not self.documents or self.index is None:
            return []
        
        try:
            # Generate query embedding
            query_embedding = await self._generate_embedding(query)
            normalized_query = query_embedding / np.linalg.norm(query_embedding)
            
            # Search vector index
            scores, indices = self.index.search(
                normalized_query.reshape(1, -1),
                min(top_k * 2, len(self.documents))  # Get more results for filtering
            )
            
            # Convert to search results
            results = []
            similarity_threshold = similarity_threshold or self.similarity_threshold
            
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx == -1:  # Invalid index
                    continue
                
                if score < similarity_threshold:
                    continue
                
                document_id = self.document_ids[idx]
                document = self.documents[document_id]
                
                # Apply metadata filter
                if metadata_filter and not self._matches_metadata_filter(document, metadata_filter):
                    continue
                
                results.append(SearchResult(
                    document=document,
                    score=float(score),
                    rank=i + 1
                ))
                
                if len(results) >= top_k:
                    break
            
            self.stats["searches_performed"] += 1
            
            self.logger.debug(f"Search returned {len(results)} results")
            return results
            
        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            return []
    
    async def get_document(self, document_id: str) -> Optional[Document]:
        """Get a document by ID."""
        return self.documents.get(document_id)
    
    async def get_all_documents(self) -> List[Document]:
        """Get all documents in the store."""
        return list(self.documents.values())
    
    async def get_similar_documents(
        self,
        document_id: str,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None
    ) -> List[SearchResult]:
        """
        Find documents similar to a given document.
        
        Args:
            document_id: Reference document ID
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of similar documents
        """
        document = self.documents.get(document_id)
        if not document:
            return []
        
        return await self.search(
            document.content,
            top_k + 1,  # +1 to exclude the reference document
            similarity_threshold
        )
    
    async def cluster_documents(
        self,
        n_clusters: int = 5,
        algorithm: str = "kmeans"
    ) -> Dict[str, Any]:
        """
        Cluster documents based on their embeddings.
        
        Args:
            n_clusters: Number of clusters
            algorithm: Clustering algorithm
            
        Returns:
            Clustering results
        """
        if not self.documents:
            return {"clusters": [], "labels": []}
        
        try:
            # Get all embeddings
            embeddings = []
            document_ids = []
            
            for doc_id, document in self.documents.items():
                if document.embedding is not None:
                    embeddings.append(document.embedding)
                    document_ids.append(doc_id)
            
            if not embeddings:
                return {"clusters": [], "labels": []}
            
            embeddings_array = np.array(embeddings)
            
            # Perform clustering
            if algorithm == "kmeans":
                from sklearn.cluster import KMeans
                clusterer = KMeans(n_clusters=n_clusters, random_state=42)
                labels = clusterer.fit_predict(embeddings_array)
                centroids = clusterer.cluster_centers_
            else:
                raise ValueError(f"Unsupported clustering algorithm: {algorithm}")
            
            # Organize results
            clusters = {}
            for i, (doc_id, label) in enumerate(zip(document_ids, labels)):
                label = int(label)
                if label not in clusters:
                    clusters[label] = []
                clusters[label].append({
                    "document_id": doc_id,
                    "document": self.documents[doc_id],
                    "distance_to_centroid": float(np.linalg.norm(embeddings_array[i] - centroids[label]))
                })
            
            # Sort documents in each cluster by distance to centroid
            for cluster_docs in clusters.values():
                cluster_docs.sort(key=lambda x: x["distance_to_centroid"])
            
            return {
                "clusters": clusters,
                "labels": labels.tolist(),
                "n_clusters": n_clusters,
                "algorithm": algorithm
            }
            
        except Exception as e:
            self.logger.error(f"Clustering failed: {e}")
            return {"clusters": [], "labels": []}
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            **self.stats,
            "total_documents": len(self.documents),
            "embedding_dimension": self.embedding_dimension,
            "embedding_model": self.embedding_model_name,
            "index_size": self.index.ntotal if self.index else 0,
            "store_name": self.store_name
        }
    
    async def _generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text."""
        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized")
        
        # Run embedding generation in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            self.embedding_model.encode,
            text
        )
        
        self.stats["total_embeddings_generated"] += 1
        return embedding
    
    def _matches_metadata_filter(
        self,
        document: Document,
        metadata_filter: Dict[str, Any]
    ) -> bool:
        """Check if document matches metadata filter."""
        for key, value in metadata_filter.items():
            if key not in document.metadata:
                return False
            
            doc_value = document.metadata[key]
            
            if isinstance(value, list):
                if doc_value not in value:
                    return False
            elif doc_value != value:
                return False
        
        return True
    
    async def _remove_oldest_document(self) -> None:
        """Remove the oldest document to make space."""
        if not self.documents:
            return
        
        # Find oldest document
        oldest_doc_id = min(
            self.documents.keys(),
            key=lambda doc_id: self.documents[doc_id].created_at
        )
        
        await self.delete_document(oldest_doc_id)
        self.logger.debug(f"Removed oldest document {oldest_doc_id} to make space")
    
    async def _persist_data(self) -> None:
        """Persist vector store data to disk."""
        try:
            import os
            
            # Create directory if it doesn't exist
            os.makedirs(self.persist_path, exist_ok=True)
            
            # Save documents
            documents_file = os.path.join(self.persist_path, "documents.pkl")
            with open(documents_file, 'wb') as f:
                pickle.dump({
                    "documents": self.documents,
                    "document_ids": self.document_ids,
                    "stats": self.stats
                }, f)
            
            # Save FAISS index
            if self.index is not None:
                index_file = os.path.join(self.persist_path, "index.faiss")
                faiss.write_index(self.index, index_file)
            
            self.logger.debug("Vector store data persisted")
            
        except Exception as e:
            self.logger.error(f"Failed to persist data: {e}")
    
    async def _load_persisted_data(self) -> None:
        """Load persisted vector store data from disk."""
        try:
            import os
            
            documents_file = os.path.join(self.persist_path, "documents.pkl")
            index_file = os.path.join(self.persist_path, "index.faiss")
            
            # Load documents
            if os.path.exists(documents_file):
                with open(documents_file, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data.get("documents", {})
                    self.document_ids = data.get("document_ids", [])
                    self.stats = data.get("stats", self.stats)
            
            # Load FAISS index
            if os.path.exists(index_file) and self.index is not None:
                self.index = faiss.read_index(index_file)
            
            self.logger.debug(f"Loaded {len(self.documents)} documents from persistence")
            
        except Exception as e:
            self.logger.warning(f"Failed to load persisted data: {e}")
    
    async def clear(self) -> None:
        """Clear all documents from the vector store."""
        self.documents.clear()
        self.document_ids.clear()
        
        if self.index is not None:
            self.index.reset()
        
        # Reset statistics
        self.stats = {
            "documents_added": 0,
            "documents_updated": 0,
            "documents_deleted": 0,
            "searches_performed": 0,
            "total_embeddings_generated": 0
        }
        
        # Auto-persist if enabled
        if self.auto_persist:
            await self._persist_data()
        
        self.logger.info("Vector store cleared")
    
    async def shutdown(self) -> None:
        """Shutdown the vector store."""
        # Persist data before shutdown
        if self.auto_persist:
            await self._persist_data()
        
        self.logger.info("Vector store shutdown complete")