"""
Analyzer Agent - Specialized agent for data analysis and processing tasks.
"""
import asyncio
import json
import numpy as np
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from ..base.agent import BaseAgent, AgentCapability
from ...tools.database_query import DatabaseQueryTool
from ...memory.vector_store import VectorStore
from ...utils.logger import get_logger


class AnalysisType(Enum):
    STATISTICAL = "statistical"
    TREND = "trend"
    CORRELATION = "correlation"
    CLASSIFICATION = "classification"
    CLUSTERING = "clustering"
    ANOMALY_DETECTION = "anomaly_detection"
    SENTIMENT = "sentiment"
    TEXT_ANALYSIS = "text_analysis"


class AnalyzerAgent(BaseAgent):
    """
    Specialized agent for data analysis, statistical processing,
    and pattern recognition tasks.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="AnalyzerAgent",
            config=config or {}
        )
        
        # Analysis tools and resources
        self.database_query = DatabaseQueryTool(self.config.get("database", {}))
        self.vector_store = VectorStore(f"analyzer_{self.agent_id}")
        
        # Analysis cache and state
        self.analysis_cache: Dict[str, Any] = {}
        self.active_analyses: Dict[str, Dict[str, Any]] = {}
        
        # Configuration
        self.analysis_timeout = self.config.get("analysis_timeout", 600)  # 10 minutes
        self.max_concurrent_analyses = self.config.get("max_concurrent_analyses", 5)
        self.cache_results = self.config.get("cache_results", True)
        
        self.logger.info("Analyzer Agent initialized")
    
    def _initialize_capabilities(self) -> None:
        """Initialize analyzer-specific capabilities."""
        self.capabilities = [
            AgentCapability(
                name="statistical_analysis",
                description="Perform statistical analysis on datasets",
                parameters={
                    "methods": ["descriptive", "inferential", "regression", "hypothesis_testing"],
                    "data_types": ["numerical", "categorical", "time_series"]
                }
            ),
            AgentCapability(
                name="trend_analysis",
                description="Analyze trends and patterns in time-series data",
                parameters={
                    "techniques": ["moving_averages", "seasonal_decomposition", "forecasting"],
                    "time_ranges": ["short_term", "medium_term", "long_term"]
                }
            ),
            AgentCapability(
                name="correlation_analysis",
                description="Find correlations and relationships between variables",
                parameters={
                    "correlation_types": ["pearson", "spearman", "kendall"],
                    "significance_testing": True
                }
            ),
            AgentCapability(
                name="classification",
                description="Classify data into categories or classes",
                parameters={
                    "algorithms": ["decision_tree", "random_forest", "svm", "neural_network"],
                    "evaluation_metrics": ["accuracy", "precision", "recall", "f1_score"]
                }
            ),
            AgentCapability(
                name="clustering",
                description="Group similar data points together",
                parameters={
                    "algorithms": ["kmeans", "hierarchical", "dbscan", "gaussian_mixture"],
                    "distance_metrics": ["euclidean", "manhattan", "cosine"]
                }
            ),
            AgentCapability(
                name="anomaly_detection",
                description="Detect outliers and anomalies in data",
                parameters={
                    "methods": ["statistical", "isolation_forest", "one_class_svm", "autoencoder"],
                    "sensitivity_levels": ["low", "medium", "high"]
                }
            ),
            AgentCapability(
                name="text_analysis",
                description="Analyze and process text data",
                parameters={
                    "techniques": ["sentiment_analysis", "topic_modeling", "named_entity_recognition"],
                    "languages": ["english", "spanish", "french", "german"]
                }
            ),
            AgentCapability(
                name="data_visualization",
                description="Create visualizations and charts from data",
                parameters={
                    "chart_types": ["line", "bar", "scatter", "histogram", "heatmap"],
                    "formats": ["png", "svg", "pdf", "html"]
                }
            )
        ]
    
    async def process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming analysis requests."""
        message_type = message.get("type", "")
        content = message.get("content", {})
        
        try:
            if message_type == "analysis_request":
                return await self._handle_analysis_request(content)
            
            elif message_type == "data_analysis":
                return await self._handle_data_analysis(content)
            
            elif message_type == "statistical_analysis":
                return await self._handle_statistical_analysis(content)
            
            elif message_type == "trend_analysis":
                return await self._handle_trend_analysis(content)
            
            elif message_type == "correlation_analysis":
                return await self._handle_correlation_analysis(content)
            
            elif message_type == "classification_request":
                return await self._handle_classification_request(content)
            
            elif message_type == "clustering_request":
                return await self._handle_clustering_request(content)
            
            elif message_type == "anomaly_detection":
                return await self._handle_anomaly_detection(content)
            
            elif message_type == "text_analysis":
                return await self._handle_text_analysis(content)
            
            elif message_type == "analysis_status":
                return await self._handle_analysis_status(content)
            
            else:
                return await self._handle_general_analysis(content)
                
        except Exception as e:
            self.logger.error(f"Error processing analysis message: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _handle_analysis_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle comprehensive analysis requests."""
        data = content.get("data")
        analysis_types = content.get("analysis_types", ["statistical"])
        parameters = content.get("parameters", {})
        
        if not data:
            return {"status": "error", "message": "Data is required for analysis"}
        
        # Check concurrent analysis limit
        if len(self.active_analyses) >= self.max_concurrent_analyses:
            return {"status": "error", "message": "Maximum concurrent analyses reached"}
        
        # Create analysis session
        analysis_id = await self._create_analysis_session(data, analysis_types, parameters)
        
        # Start analysis task
        analysis_task = {
            "type": "comprehensive_analysis",
            "analysis_id": analysis_id,
            "data": data,
            "analysis_types": analysis_types,
            "parameters": parameters
        }
        
        task_id = await self.add_task(analysis_task)
        
        return {
            "status": "accepted",
            "analysis_id": analysis_id,
            "task_id": task_id,
            "estimated_completion": self._estimate_analysis_time(data, analysis_types)
        }
    
    async def _handle_statistical_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle statistical analysis requests."""
        data = content.get("data")
        methods = content.get("methods", ["descriptive"])
        
        if not data:
            return {"status": "error", "message": "Data is required for statistical analysis"}
        
        try:
            results = {}
            
            for method in methods:
                if method == "descriptive":
                    results["descriptive"] = await self._descriptive_statistics(data)
                elif method == "inferential":
                    results["inferential"] = await self._inferential_statistics(data, content.get("parameters", {}))
                elif method == "regression":
                    results["regression"] = await self._regression_analysis(data, content.get("parameters", {}))
                elif method == "hypothesis_testing":
                    results["hypothesis_testing"] = await self._hypothesis_testing(data, content.get("parameters", {}))
            
            return {
                "status": "success",
                "analysis_type": "statistical",
                "results": results,
                "metadata": {
                    "data_points": len(data) if isinstance(data, list) else 1,
                    "methods_used": methods,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Statistical analysis failed: {e}")
            return {"status": "error", "message": f"Statistical analysis failed: {str(e)}"}
    
    async def _handle_trend_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle trend analysis requests."""
        data = content.get("data")
        time_column = content.get("time_column", "timestamp")
        value_column = content.get("value_column", "value")
        techniques = content.get("techniques", ["moving_averages"])
        
        if not data:
            return {"status": "error", "message": "Data is required for trend analysis"}
        
        try:
            results = {}
            
            for technique in techniques:
                if technique == "moving_averages":
                    results["moving_averages"] = await self._moving_averages(data, content.get("window_size", 7))
                elif technique == "seasonal_decomposition":
                    results["seasonal_decomposition"] = await self._seasonal_decomposition(data)
                elif technique == "forecasting":
                    results["forecasting"] = await self._forecasting(data, content.get("forecast_periods", 10))
            
            return {
                "status": "success",
                "analysis_type": "trend",
                "results": results,
                "metadata": {
                    "data_points": len(data),
                    "techniques_used": techniques,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Trend analysis failed: {e}")
            return {"status": "error", "message": f"Trend analysis failed: {str(e)}"}
    
    async def _handle_correlation_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle correlation analysis requests."""
        data = content.get("data")
        variables = content.get("variables", [])
        correlation_type = content.get("correlation_type", "pearson")
        
        if not data:
            return {"status": "error", "message": "Data is required for correlation analysis"}
        
        try:
            correlation_matrix = await self._calculate_correlations(data, variables, correlation_type)
            significant_correlations = await self._find_significant_correlations(correlation_matrix)
            
            return {
                "status": "success",
                "analysis_type": "correlation",
                "results": {
                    "correlation_matrix": correlation_matrix,
                    "significant_correlations": significant_correlations,
                    "correlation_type": correlation_type
                },
                "metadata": {
                    "variables_analyzed": len(variables) if variables else "all",
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Correlation analysis failed: {e}")
            return {"status": "error", "message": f"Correlation analysis failed: {str(e)}"}
    
    async def _handle_classification_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle classification requests."""
        training_data = content.get("training_data")
        test_data = content.get("test_data")
        target_column = content.get("target_column", "target")
        algorithm = content.get("algorithm", "random_forest")
        
        if not training_data:
            return {"status": "error", "message": "Training data is required for classification"}
        
        try:
            model_results = await self._train_classifier(training_data, target_column, algorithm)
            
            if test_data:
                predictions = await self._predict_classifier(model_results["model"], test_data)
                evaluation = await self._evaluate_classifier(predictions, test_data, target_column)
                model_results["predictions"] = predictions
                model_results["evaluation"] = evaluation
            
            return {
                "status": "success",
                "analysis_type": "classification",
                "results": model_results,
                "metadata": {
                    "algorithm": algorithm,
                    "training_samples": len(training_data),
                    "test_samples": len(test_data) if test_data else 0,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Classification failed: {e}")
            return {"status": "error", "message": f"Classification failed: {str(e)}"}
    
    async def _handle_clustering_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle clustering requests."""
        data = content.get("data")
        algorithm = content.get("algorithm", "kmeans")
        n_clusters = content.get("n_clusters", 3)
        features = content.get("features", [])
        
        if not data:
            return {"status": "error", "message": "Data is required for clustering"}
        
        try:
            clustering_results = await self._perform_clustering(data, algorithm, n_clusters, features)
            cluster_analysis = await self._analyze_clusters(clustering_results)
            
            return {
                "status": "success",
                "analysis_type": "clustering",
                "results": {
                    "clusters": clustering_results,
                    "cluster_analysis": cluster_analysis,
                    "algorithm": algorithm,
                    "n_clusters": n_clusters
                },
                "metadata": {
                    "data_points": len(data),
                    "features_used": len(features) if features else "all",
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Clustering failed: {e}")
            return {"status": "error", "message": f"Clustering failed: {str(e)}"}
    
    async def _handle_anomaly_detection(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle anomaly detection requests."""
        data = content.get("data")
        method = content.get("method", "statistical")
        sensitivity = content.get("sensitivity", "medium")
        features = content.get("features", [])
        
        if not data:
            return {"status": "error", "message": "Data is required for anomaly detection"}
        
        try:
            anomalies = await self._detect_anomalies(data, method, sensitivity, features)
            anomaly_analysis = await self._analyze_anomalies(anomalies, data)
            
            return {
                "status": "success",
                "analysis_type": "anomaly_detection",
                "results": {
                    "anomalies": anomalies,
                    "anomaly_analysis": anomaly_analysis,
                    "method": method,
                    "sensitivity": sensitivity
                },
                "metadata": {
                    "data_points": len(data),
                    "anomalies_found": len(anomalies),
                    "anomaly_rate": len(anomalies) / len(data) * 100,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Anomaly detection failed: {e}")
            return {"status": "error", "message": f"Anomaly detection failed: {str(e)}"}
    
    async def _handle_text_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle text analysis requests."""
        text_data = content.get("text_data")
        techniques = content.get("techniques", ["sentiment_analysis"])
        language = content.get("language", "english")
        
        if not text_data:
            return {"status": "error", "message": "Text data is required for text analysis"}
        
        try:
            results = {}
            
            for technique in techniques:
                if technique == "sentiment_analysis":
                    results["sentiment"] = await self._sentiment_analysis(text_data, language)
                elif technique == "topic_modeling":
                    results["topics"] = await self._topic_modeling(text_data)
                elif technique == "named_entity_recognition":
                    results["entities"] = await self._named_entity_recognition(text_data, language)
            
            return {
                "status": "success",
                "analysis_type": "text_analysis",
                "results": results,
                "metadata": {
                    "text_samples": len(text_data) if isinstance(text_data, list) else 1,
                    "techniques_used": techniques,
                    "language": language,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Text analysis failed: {e}")
            return {"status": "error", "message": f"Text analysis failed: {str(e)}"}
    
    async def _handle_analysis_status(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle analysis status requests."""
        analysis_id = content.get("analysis_id")
        
        if analysis_id and analysis_id in self.active_analyses:
            analysis = self.active_analyses[analysis_id]
            return {
                "status": "success",
                "analysis_status": analysis["status"],
                "progress": analysis.get("progress", 0),
                "results_available": len(analysis.get("results", {})),
                "last_updated": analysis.get("last_updated")
            }
        else:
            return {
                "status": "success",
                "active_analyses": len(self.active_analyses),
                "cache_size": len(self.analysis_cache),
                "total_analyses_completed": self.metrics.tasks_completed
            }
    
    async def _handle_general_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle general analysis requests."""
        data = content.get("data")
        
        if not data:
            return {"status": "error", "message": "Data is required for analysis"}
        
        try:
            # Perform basic statistical analysis
            basic_stats = await self._descriptive_statistics(data)
            
            return {
                "status": "success",
                "analysis_type": "general",
                "results": {
                    "basic_statistics": basic_stats,
                    "data_summary": {
                        "total_records": len(data) if isinstance(data, list) else 1,
                        "data_type": type(data).__name__
                    }
                }
            }
            
        except Exception as e:
            self.logger.error(f"General analysis failed: {e}")
            return {"status": "error", "message": f"General analysis failed: {str(e)}"}
    
    # Analysis implementation methods
    async def _descriptive_statistics(self, data: List[Union[int, float]]) -> Dict[str, Any]:
        """Calculate descriptive statistics."""
        if not data:
            return {}
        
        # Convert to numpy array for calculations
        arr = np.array([x for x in data if isinstance(x, (int, float))])
        
        if len(arr) == 0:
            return {"error": "No numeric data found"}
        
        return {
            "count": len(arr),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75))
        }
    
    async def _inferential_statistics(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Perform inferential statistics."""
        # Placeholder implementation
        return {"confidence_intervals": "placeholder", "p_values": "placeholder"}
    
    async def _regression_analysis(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Perform regression analysis."""
        # Placeholder implementation
        return {"coefficients": "placeholder", "r_squared": "placeholder"}
    
    async def _hypothesis_testing(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Perform hypothesis testing."""
        # Placeholder implementation
        return {"test_statistic": "placeholder", "p_value": "placeholder"}
    
    async def _moving_averages(self, data: List[Dict[str, Any]], window_size: int) -> Dict[str, Any]:
        """Calculate moving averages."""
        # Placeholder implementation
        return {"moving_average": "placeholder", "window_size": window_size}
    
    async def _seasonal_decomposition(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Perform seasonal decomposition."""
        # Placeholder implementation
        return {"trend": "placeholder", "seasonal": "placeholder", "residual": "placeholder"}
    
    async def _forecasting(self, data: List[Dict[str, Any]], periods: int) -> Dict[str, Any]:
        """Perform forecasting."""
        # Placeholder implementation
        return {"forecast": "placeholder", "confidence_intervals": "placeholder"}
    
    async def _calculate_correlations(self, data: Any, variables: List[str], correlation_type: str) -> Dict[str, Any]:
        """Calculate correlation matrix."""
        # Placeholder implementation
        return {"correlation_matrix": "placeholder"}
    
    async def _find_significant_correlations(self, correlation_matrix: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Find statistically significant correlations."""
        # Placeholder implementation
        return [{"variables": ["var1", "var2"], "correlation": 0.8, "p_value": 0.01}]
    
    async def _train_classifier(self, training_data: Any, target_column: str, algorithm: str) -> Dict[str, Any]:
        """Train a classification model."""
        # Placeholder implementation
        return {"model": "placeholder_model", "accuracy": 0.85, "feature_importance": "placeholder"}
    
    async def _predict_classifier(self, model: Any, test_data: Any) -> List[Any]:
        """Make predictions with classifier."""
        # Placeholder implementation
        return ["class1", "class2", "class1"]
    
    async def _evaluate_classifier(self, predictions: List[Any], test_data: Any, target_column: str) -> Dict[str, Any]:
        """Evaluate classifier performance."""
        # Placeholder implementation
        return {"accuracy": 0.85, "precision": 0.82, "recall": 0.88, "f1_score": 0.85}
    
    async def _perform_clustering(self, data: Any, algorithm: str, n_clusters: int, features: List[str]) -> Dict[str, Any]:
        """Perform clustering analysis."""
        # Placeholder implementation
        return {"cluster_labels": [0, 1, 0, 2, 1], "cluster_centers": "placeholder"}
    
    async def _analyze_clusters(self, clustering_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze clustering results."""
        # Placeholder implementation
        return {"cluster_sizes": [10, 15, 8], "silhouette_score": 0.7}
    
    async def _detect_anomalies(self, data: Any, method: str, sensitivity: str, features: List[str]) -> List[Dict[str, Any]]:
        """Detect anomalies in data."""
        # Placeholder implementation
        return [{"index": 5, "anomaly_score": 0.95}, {"index": 12, "anomaly_score": 0.87}]
    
    async def _analyze_anomalies(self, anomalies: List[Dict[str, Any]], data: Any) -> Dict[str, Any]:
        """Analyze detected anomalies."""
        # Placeholder implementation
        return {"anomaly_patterns": "placeholder", "severity_distribution": "placeholder"}
    
    async def _sentiment_analysis(self, text_data: Union[str, List[str]], language: str) -> Dict[str, Any]:
        """Perform sentiment analysis."""
        # Placeholder implementation
        return {"overall_sentiment": "positive", "sentiment_scores": {"positive": 0.7, "negative": 0.2, "neutral": 0.1}}
    
    async def _topic_modeling(self, text_data: Union[str, List[str]]) -> Dict[str, Any]:
        """Perform topic modeling."""
        # Placeholder implementation
        return {"topics": [{"topic_id": 1, "keywords": ["word1", "word2"], "weight": 0.3}]}
    
    async def _named_entity_recognition(self, text_data: Union[str, List[str]], language: str) -> Dict[str, Any]:
        """Perform named entity recognition."""
        # Placeholder implementation
        return {"entities": [{"text": "John Doe", "label": "PERSON", "confidence": 0.95}]}
    
    async def _create_analysis_session(self, data: Any, analysis_types: List[str], parameters: Dict[str, Any]) -> str:
        """Create a new analysis session."""
        import uuid
        
        analysis_id = str(uuid.uuid4())
        
        self.active_analyses[analysis_id] = {
            "id": analysis_id,
            "data": data,
            "analysis_types": analysis_types,
            "parameters": parameters,
            "status": "created",
            "progress": 0,
            "results": {},
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        return analysis_id
    
    def _estimate_analysis_time(self, data: Any, analysis_types: List[str]) -> str:
        """Estimate analysis completion time."""
        base_time = 30  # 30 seconds base
        data_size_factor = len(data) / 1000 if isinstance(data, list) else 1
        analysis_complexity = len(analysis_types) * 15  # 15 seconds per analysis type
        
        estimated_seconds = base_time + (data_size_factor * 10) + analysis_complexity
        return f"{int(estimated_seconds)} seconds"