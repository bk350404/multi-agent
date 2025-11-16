"""
Knowledge Graph - Graph-based knowledge representation and reasoning.
"""
import asyncio
import json
import networkx as nx
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import pickle
import numpy as np

from ..utils.logger import get_logger


class NodeType(Enum):
    ENTITY = "entity"
    CONCEPT = "concept"
    EVENT = "event"
    DOCUMENT = "document"
    AGENT = "agent"
    TASK = "task"


class RelationType(Enum):
    IS_A = "is_a"
    PART_OF = "part_of"
    RELATED_TO = "related_to"
    CAUSED_BY = "caused_by"
    LEADS_TO = "leads_to"
    CONTAINS = "contains"
    CREATED_BY = "created_by"
    DEPENDS_ON = "depends_on"
    SIMILAR_TO = "similar_to"


@dataclass
class KnowledgeNode:
    """Represents a node in the knowledge graph."""
    id: str
    label: str
    node_type: NodeType
    properties: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    confidence: float = 1.0
    source: Optional[str] = None


@dataclass
class KnowledgeRelation:
    """Represents a relation between nodes in the knowledge graph."""
    id: str
    source_id: str
    target_id: str
    relation_type: RelationType
    properties: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    confidence: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    source: Optional[str] = None


class KnowledgeGraph:
    """
    Graph-based knowledge representation system with reasoning capabilities.
    """
    
    def __init__(self, graph_name: str, config: Optional[Dict[str, Any]] = None):
        self.graph_name = graph_name
        self.config = config or {}
        self.logger = get_logger(f"knowledge_graph.{graph_name}")
        
        # Graph storage
        self.graph = nx.MultiDiGraph()
        self.nodes: Dict[str, KnowledgeNode] = {}
        self.relations: Dict[str, KnowledgeRelation] = {}
        
        # Configuration
        self.max_nodes = self.config.get("max_nodes", 100000)
        self.max_relations = self.config.get("max_relations", 500000)
        self.similarity_threshold = self.config.get("similarity_threshold", 0.8)
        
        # Persistence
        self.persist_path = self.config.get("persist_path", f"data/graphs/{graph_name}")
        self.auto_persist = self.config.get("auto_persist", True)
        
        # Reasoning cache
        self.reasoning_cache: Dict[str, Any] = {}
        self.cache_ttl = self.config.get("cache_ttl", 3600)  # 1 hour
        
        # Statistics
        self.stats = {
            "nodes_added": 0,
            "relations_added": 0,
            "queries_executed": 0,
            "reasoning_operations": 0
        }
        
        self.logger.info(f"Knowledge graph '{graph_name}' initialized")
    
    async def initialize(self) -> None:
        """Initialize the knowledge graph."""
        try:
            # Load persisted data if available
            await self._load_persisted_data()
            
            self.logger.info(f"Knowledge graph initialized with {len(self.nodes)} nodes and {len(self.relations)} relations")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize knowledge graph: {e}")
            raise
    
    async def add_node(
        self,
        node_id: str,
        label: str,
        node_type: NodeType,
        properties: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None,
        confidence: float = 1.0,
        source: Optional[str] = None
    ) -> bool:
        """
        Add a node to the knowledge graph.
        
        Args:
            node_id: Unique node identifier
            label: Human-readable label
            node_type: Type of the node
            properties: Additional properties
            embedding: Vector embedding
            confidence: Confidence score
            source: Source of the information
            
        Returns:
            Success status
        """
        try:
            # Check if node already exists
            if node_id in self.nodes:
                return await self.update_node(node_id, properties, embedding, confidence)
            
            # Check capacity
            if len(self.nodes) >= self.max_nodes:
                await self._remove_least_important_node()
            
            # Create node
            node = KnowledgeNode(
                id=node_id,
                label=label,
                node_type=node_type,
                properties=properties or {},
                embedding=embedding,
                confidence=confidence,
                source=source
            )
            
            # Add to storage
            self.nodes[node_id] = node
            self.graph.add_node(node_id, **node.properties)
            
            self.stats["nodes_added"] += 1
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            self.logger.debug(f"Added node: {node_id} ({label})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add node {node_id}: {e}")
            return False
    
    async def add_relation(
        self,
        relation_id: str,
        source_id: str,
        target_id: str,
        relation_type: RelationType,
        properties: Optional[Dict[str, Any]] = None,
        weight: float = 1.0,
        confidence: float = 1.0,
        source: Optional[str] = None
    ) -> bool:
        """
        Add a relation between nodes.
        
        Args:
            relation_id: Unique relation identifier
            source_id: Source node ID
            target_id: Target node ID
            relation_type: Type of relation
            properties: Additional properties
            weight: Relation weight
            confidence: Confidence score
            source: Source of the information
            
        Returns:
            Success status
        """
        try:
            # Check if nodes exist
            if source_id not in self.nodes or target_id not in self.nodes:
                self.logger.warning(f"Cannot add relation: nodes {source_id} or {target_id} not found")
                return False
            
            # Check if relation already exists
            if relation_id in self.relations:
                return await self.update_relation(relation_id, properties, weight, confidence)
            
            # Check capacity
            if len(self.relations) >= self.max_relations:
                await self._remove_least_important_relation()
            
            # Create relation
            relation = KnowledgeRelation(
                id=relation_id,
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
                properties=properties or {},
                weight=weight,
                confidence=confidence,
                source=source
            )
            
            # Add to storage
            self.relations[relation_id] = relation
            self.graph.add_edge(
                source_id,
                target_id,
                key=relation_id,
                relation_type=relation_type.value,
                weight=weight,
                confidence=confidence,
                **relation.properties
            )
            
            self.stats["relations_added"] += 1
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            self.logger.debug(f"Added relation: {source_id} -> {target_id} ({relation_type.value})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add relation {relation_id}: {e}")
            return False
    
    async def update_node(
        self,
        node_id: str,
        properties: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None,
        confidence: Optional[float] = None
    ) -> bool:
        """Update an existing node."""
        if node_id not in self.nodes:
            return False
        
        try:
            node = self.nodes[node_id]
            
            if properties:
                node.properties.update(properties)
                # Update graph node attributes
                self.graph.nodes[node_id].update(properties)
            
            if embedding is not None:
                node.embedding = embedding
            
            if confidence is not None:
                node.confidence = confidence
            
            node.updated_at = datetime.now()
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update node {node_id}: {e}")
            return False
    
    async def update_relation(
        self,
        relation_id: str,
        properties: Optional[Dict[str, Any]] = None,
        weight: Optional[float] = None,
        confidence: Optional[float] = None
    ) -> bool:
        """Update an existing relation."""
        if relation_id not in self.relations:
            return False
        
        try:
            relation = self.relations[relation_id]
            
            if properties:
                relation.properties.update(properties)
            
            if weight is not None:
                relation.weight = weight
            
            if confidence is not None:
                relation.confidence = confidence
            
            # Update graph edge attributes
            edge_data = self.graph.edges[relation.source_id, relation.target_id, relation_id]
            if properties:
                edge_data.update(properties)
            if weight is not None:
                edge_data["weight"] = weight
            if confidence is not None:
                edge_data["confidence"] = confidence
            
            # Auto-persist if enabled
            if self.auto_persist:
                await self._persist_data()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to update relation {relation_id}: {e}")
            return False
    
    async def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)
    
    async def get_relation(self, relation_id: str) -> Optional[KnowledgeRelation]:
        """Get a relation by ID."""
        return self.relations.get(relation_id)
    
    async def find_nodes(
        self,
        node_type: Optional[NodeType] = None,
        properties: Optional[Dict[str, Any]] = None,
        label_pattern: Optional[str] = None
    ) -> List[KnowledgeNode]:
        """Find nodes matching criteria."""
        matching_nodes = []
        
        for node in self.nodes.values():
            # Check node type
            if node_type and node.node_type != node_type:
                continue
            
            # Check properties
            if properties:
                if not all(
                    key in node.properties and node.properties[key] == value
                    for key, value in properties.items()
                ):
                    continue
            
            # Check label pattern
            if label_pattern:
                import re
                if not re.search(label_pattern, node.label, re.IGNORECASE):
                    continue
            
            matching_nodes.append(node)
        
        return matching_nodes
    
    async def find_relations(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
        relation_type: Optional[RelationType] = None
    ) -> List[KnowledgeRelation]:
        """Find relations matching criteria."""
        matching_relations = []
        
        for relation in self.relations.values():
            # Check source
            if source_id and relation.source_id != source_id:
                continue
            
            # Check target
            if target_id and relation.target_id != target_id:
                continue
            
            # Check relation type
            if relation_type and relation.relation_type != relation_type:
                continue
            
            matching_relations.append(relation)
        
        return matching_relations
    
    async def get_neighbors(
        self,
        node_id: str,
        relation_types: Optional[List[RelationType]] = None,
        direction: str = "both"  # "in", "out", "both"
    ) -> List[Tuple[KnowledgeNode, KnowledgeRelation]]:
        """Get neighboring nodes and their relations."""
        if node_id not in self.nodes:
            return []
        
        neighbors = []
        
        # Outgoing relations
        if direction in ["out", "both"]:
            for target_id in self.graph.successors(node_id):
                for edge_key in self.graph[node_id][target_id]:
                    edge_data = self.graph[node_id][target_id][edge_key]
                    relation_type_str = edge_data.get("relation_type")
                    
                    if relation_types:
                        if not any(rt.value == relation_type_str for rt in relation_types):
                            continue
                    
                    if edge_key in self.relations and target_id in self.nodes:
                        neighbors.append((self.nodes[target_id], self.relations[edge_key]))
        
        # Incoming relations
        if direction in ["in", "both"]:
            for source_id in self.graph.predecessors(node_id):
                for edge_key in self.graph[source_id][node_id]:
                    edge_data = self.graph[source_id][node_id][edge_key]
                    relation_type_str = edge_data.get("relation_type")
                    
                    if relation_types:
                        if not any(rt.value == relation_type_str for rt in relation_types):
                            continue
                    
                    if edge_key in self.relations and source_id in self.nodes:
                        neighbors.append((self.nodes[source_id], self.relations[edge_key]))
        
        return neighbors
    
    async def find_path(
        self,
        source_id: str,
        target_id: str,
        max_length: int = 5,
        relation_types: Optional[List[RelationType]] = None
    ) -> List[List[str]]:
        """Find paths between two nodes."""
        if source_id not in self.nodes or target_id not in self.nodes:
            return []
        
        try:
            # Create filtered graph if relation types specified
            if relation_types:
                filtered_graph = self._create_filtered_graph(relation_types)
            else:
                filtered_graph = self.graph
            
            # Find all simple paths
            paths = list(nx.all_simple_paths(
                filtered_graph,
                source_id,
                target_id,
                cutoff=max_length
            ))
            
            return paths
            
        except Exception as e:
            self.logger.error(f"Failed to find path from {source_id} to {target_id}: {e}")
            return []
    
    async def find_similar_nodes(
        self,
        node_id: str,
        similarity_threshold: Optional[float] = None,
        top_k: int = 10
    ) -> List[Tuple[KnowledgeNode, float]]:
        """Find nodes similar to the given node based on embeddings."""
        if node_id not in self.nodes:
            return []
        
        source_node = self.nodes[node_id]
        if source_node.embedding is None:
            return []
        
        threshold = similarity_threshold or self.similarity_threshold
        similar_nodes = []
        
        for other_id, other_node in self.nodes.items():
            if other_id == node_id or other_node.embedding is None:
                continue
            
            # Calculate cosine similarity
            similarity = self._cosine_similarity(source_node.embedding, other_node.embedding)
            
            if similarity >= threshold:
                similar_nodes.append((other_node, similarity))
        
        # Sort by similarity and return top k
        similar_nodes.sort(key=lambda x: x[1], reverse=True)
        return similar_nodes[:top_k]
    
    async def reason_about_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: RelationType
    ) -> Dict[str, Any]:
        """Reason about whether a relation should exist between two nodes."""
        cache_key = f"reason_{source_id}_{target_id}_{relation_type.value}"
        
        # Check cache
        if cache_key in self.reasoning_cache:
            cached_result = self.reasoning_cache[cache_key]
            if (datetime.now().timestamp() - cached_result["timestamp"]) < self.cache_ttl:
                return cached_result["result"]
        
        try:
            reasoning_result = {
                "should_exist": False,
                "confidence": 0.0,
                "evidence": [],
                "reasoning": ""
            }
            
            # Check if nodes exist
            if source_id not in self.nodes or target_id not in self.nodes:
                reasoning_result["reasoning"] = "One or both nodes do not exist"
                return reasoning_result
            
            source_node = self.nodes[source_id]
            target_node = self.nodes[target_id]
            
            # Rule-based reasoning
            evidence_score = 0.0
            evidence = []
            
            # Check for existing similar relations
            similar_relations = await self._find_similar_relation_patterns(
                source_node, target_node, relation_type
            )
            if similar_relations:
                evidence_score += 0.3
                evidence.append(f"Found {len(similar_relations)} similar relation patterns")
            
            # Check for transitive relations
            transitive_paths = await self._find_transitive_paths(
                source_id, target_id, relation_type
            )
            if transitive_paths:
                evidence_score += 0.4
                evidence.append(f"Found {len(transitive_paths)} transitive paths")
            
            # Check node similarity
            if source_node.embedding is not None and target_node.embedding is not None:
                similarity = self._cosine_similarity(source_node.embedding, target_node.embedding)
                if similarity > 0.7:
                    evidence_score += 0.3
                    evidence.append(f"High node similarity: {similarity:.2f}")
            
            reasoning_result["should_exist"] = evidence_score > 0.5
            reasoning_result["confidence"] = min(evidence_score, 1.0)
            reasoning_result["evidence"] = evidence
            reasoning_result["reasoning"] = f"Evidence score: {evidence_score:.2f}"
            
            # Cache result
            self.reasoning_cache[cache_key] = {
                "result": reasoning_result,
                "timestamp": datetime.now().timestamp()
            }
            
            self.stats["reasoning_operations"] += 1
            return reasoning_result
            
        except Exception as e:
            self.logger.error(f"Reasoning failed for {source_id} -> {target_id}: {e}")
            return {
                "should_exist": False,
                "confidence": 0.0,
                "evidence": [],
                "reasoning": f"Error: {str(e)}"
            }
    
    async def get_subgraph(
        self,
        center_node_id: str,
        radius: int = 2,
        node_types: Optional[List[NodeType]] = None,
        relation_types: Optional[List[RelationType]] = None
    ) -> Dict[str, Any]:
        """Extract a subgraph around a center node."""
        if center_node_id not in self.nodes:
            return {"nodes": [], "relations": []}
        
        # BFS to find nodes within radius
        visited = set()
        queue = [(center_node_id, 0)]
        subgraph_nodes = set()
        
        while queue:
            node_id, distance = queue.pop(0)
            
            if node_id in visited or distance > radius:
                continue
            
            visited.add(node_id)
            
            # Check node type filter
            if node_types:
                node = self.nodes[node_id]
                if node.node_type not in node_types:
                    continue
            
            subgraph_nodes.add(node_id)
            
            # Add neighbors
            if distance < radius:
                neighbors = await self.get_neighbors(node_id, relation_types)
                for neighbor_node, relation in neighbors:
                    if neighbor_node.id not in visited:
                        queue.append((neighbor_node.id, distance + 1))
        
        # Extract subgraph
        subgraph_relations = []
        for relation in self.relations.values():
            if (relation.source_id in subgraph_nodes and 
                relation.target_id in subgraph_nodes):
                if not relation_types or relation.relation_type in relation_types:
                    subgraph_relations.append(relation)
        
        return {
            "nodes": [self.nodes[node_id] for node_id in subgraph_nodes],
            "relations": subgraph_relations,
            "center_node": center_node_id,
            "radius": radius
        }
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge graph statistics."""
        node_type_counts = {}
        for node in self.nodes.values():
            node_type_counts[node.node_type.value] = node_type_counts.get(node.node_type.value, 0) + 1
        
        relation_type_counts = {}
        for relation in self.relations.values():
            relation_type_counts[relation.relation_type.value] = relation_type_counts.get(relation.relation_type.value, 0) + 1
        
        return {
            **self.stats,
            "total_nodes": len(self.nodes),
            "total_relations": len(self.relations),
            "node_types": node_type_counts,
            "relation_types": relation_type_counts,
            "graph_density": nx.density(self.graph) if self.graph.number_of_nodes() > 0 else 0,
            "connected_components": nx.number_weakly_connected_components(self.graph),
            "cache_size": len(self.reasoning_cache)
        }
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _create_filtered_graph(self, relation_types: List[RelationType]) -> nx.MultiDiGraph:
        """Create a filtered graph with only specified relation types."""
        filtered_graph = nx.MultiDiGraph()
        
        # Add all nodes
        filtered_graph.add_nodes_from(self.graph.nodes(data=True))
        
        # Add filtered edges
        for source, target, key, data in self.graph.edges(keys=True, data=True):
            relation_type_str = data.get("relation_type")
            if any(rt.value == relation_type_str for rt in relation_types):
                filtered_graph.add_edge(source, target, key=key, **data)
        
        return filtered_graph
    
    async def _find_similar_relation_patterns(
        self,
        source_node: KnowledgeNode,
        target_node: KnowledgeNode,
        relation_type: RelationType
    ) -> List[KnowledgeRelation]:
        """Find similar relation patterns in the graph."""
        similar_relations = []
        
        # Find relations of the same type involving similar nodes
        for relation in self.relations.values():
            if relation.relation_type != relation_type:
                continue
            
            source_similar = (
                relation.source_id in self.nodes and
                self.nodes[relation.source_id].node_type == source_node.node_type
            )
            
            target_similar = (
                relation.target_id in self.nodes and
                self.nodes[relation.target_id].node_type == target_node.node_type
            )
            
            if source_similar and target_similar:
                similar_relations.append(relation)
        
        return similar_relations
    
    async def _find_transitive_paths(
        self,
        source_id: str,
        target_id: str,
        relation_type: RelationType
    ) -> List[List[str]]:
        """Find transitive paths that could support the relation."""
        # Define transitive rules
        transitive_rules = {
            RelationType.IS_A: [RelationType.IS_A],
            RelationType.PART_OF: [RelationType.PART_OF],
            RelationType.LEADS_TO: [RelationType.LEADS_TO, RelationType.CAUSED_BY]
        }
        
        if relation_type not in transitive_rules:
            return []
        
        # Find paths using transitive relation types
        paths = await self.find_path(
            source_id,
            target_id,
            max_length=3,
            relation_types=transitive_rules[relation_type]
        )
        
        return paths
    
    async def _remove_least_important_node(self) -> None:
        """Remove the least important node to make space."""
        if not self.nodes:
            return
        
        # Find node with lowest importance score
        min_score = float('inf')
        least_important_id = None
        
        for node_id, node in self.nodes.items():
            # Calculate importance based on degree and confidence
            degree = self.graph.degree(node_id)
            importance = degree * node.confidence
            
            if importance < min_score:
                min_score = importance
                least_important_id = node_id
        
        if least_important_id:
            await self.remove_node(least_important_id)
    
    async def _remove_least_important_relation(self) -> None:
        """Remove the least important relation to make space."""
        if not self.relations:
            return
        
        # Find relation with lowest confidence
        min_confidence = float('inf')
        least_important_id = None
        
        for relation_id, relation in self.relations.items():
            if relation.confidence < min_confidence:
                min_confidence = relation.confidence
                least_important_id = relation_id
        
        if least_important_id:
            await self.remove_relation(least_important_id)
    
    async def remove_node(self, node_id: str) -> bool:
        """Remove a node and all its relations."""
        if node_id not in self.nodes:
            return False
        
        try:
            # Remove all relations involving this node
            relations_to_remove = []
            for relation_id, relation in self.relations.items():
                if relation.source_id == node_id or relation.target_id == node_id:
                    relations_to_remove.append(relation_id)
            
            for relation_id in relations_to_remove:
                await self.remove_relation(relation_id)
            
            # Remove node
            del self.nodes[node_id]
            self.graph.remove_node(node_id)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to remove node {node_id}: {e}")
            return False
    
    async def remove_relation(self, relation_id: str) -> bool:
        """Remove a relation."""
        if relation_id not in self.relations:
            return False
        
        try:
            relation = self.relations[relation_id]
            
            # Remove from graph
            self.graph.remove_edge(relation.source_id, relation.target_id, relation_id)
            
            # Remove from storage
            del self.relations[relation_id]
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to remove relation {relation_id}: {e}")
            return False
    
    async def _persist_data(self) -> None:
        """Persist knowledge graph data to disk."""
        try:
            import os
            
            # Create directory if it doesn't exist
            os.makedirs(self.persist_path, exist_ok=True)
            
            # Save nodes
            nodes_file = os.path.join(self.persist_path, "nodes.pkl")
            with open(nodes_file, 'wb') as f:
                pickle.dump(self.nodes, f)
            
            # Save relations
            relations_file = os.path.join(self.persist_path, "relations.pkl")
            with open(relations_file, 'wb') as f:
                pickle.dump(self.relations, f)
            
            # Save graph
            graph_file = os.path.join(self.persist_path, "graph.pkl")
            with open(graph_file, 'wb') as f:
                pickle.dump(self.graph, f)
            
            # Save statistics
            stats_file = os.path.join(self.persist_path, "stats.json")
            with open(stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2)
            
            self.logger.debug("Knowledge graph data persisted")
            
        except Exception as e:
            self.logger.error(f"Failed to persist data: {e}")
    
    async def _load_persisted_data(self) -> None:
        """Load persisted knowledge graph data from disk."""
        try:
            import os
            
            nodes_file = os.path.join(self.persist_path, "nodes.pkl")
            relations_file = os.path.join(self.persist_path, "relations.pkl")
            graph_file = os.path.join(self.persist_path, "graph.pkl")
            stats_file = os.path.join(self.persist_path, "stats.json")
            
            # Load nodes
            if os.path.exists(nodes_file):
                with open(nodes_file, 'rb') as f:
                    self.nodes = pickle.load(f)
            
            # Load relations
            if os.path.exists(relations_file):
                with open(relations_file, 'rb') as f:
                    self.relations = pickle.load(f)
            
            # Load graph
            if os.path.exists(graph_file):
                with open(graph_file, 'rb') as f:
                    self.graph = pickle.load(f)
            
            # Load statistics
            if os.path.exists(stats_file):
                with open(stats_file, 'r') as f:
                    self.stats = json.load(f)
            
            self.logger.debug(f"Loaded {len(self.nodes)} nodes and {len(self.relations)} relations from persistence")
            
        except Exception as e:
            self.logger.warning(f"Failed to load persisted data: {e}")
    
    async def clear(self) -> None:
        """Clear all data from the knowledge graph."""
        self.nodes.clear()
        self.relations.clear()
        self.graph.clear()
        self.reasoning_cache.clear()
        
        # Reset statistics
        self.stats = {
            "nodes_added": 0,
            "relations_added": 0,
            "queries_executed": 0,
            "reasoning_operations": 0
        }
        
        # Auto-persist if enabled
        if self.auto_persist:
            await self._persist_data()
        
        self.logger.info("Knowledge graph cleared")
    
    async def shutdown(self) -> None:
        """Shutdown the knowledge graph."""
        # Persist data before shutdown
        if self.auto_persist:
            await self._persist_data()
        
        self.logger.info("Knowledge graph shutdown complete")