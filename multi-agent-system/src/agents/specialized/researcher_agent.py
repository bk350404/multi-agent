"""
Researcher Agent - Specialized agent for information gathering and research tasks.
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional
import json

from ..base.agent import BaseAgent, AgentCapability
from ...tools.web_search import WebSearchTool
from ...tools.database_query import DatabaseQueryTool
from ...tools.api_client import APIClientTool
from ...memory.vector_store import VectorStore
from ...utils.logger import get_logger


class ResearcherAgent(BaseAgent):
    """
    Specialized agent for conducting research, gathering information,
    and analyzing data from various sources.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(
            name="ResearcherAgent",
            config=config or {}
        )
        
        # Research-specific tools
        self.web_search = WebSearchTool(self.config.get("web_search", {}))
        self.database_query = DatabaseQueryTool(self.config.get("database", {}))
        self.api_client = APIClientTool(self.config.get("api_client", {}))
        
        # Research memory and knowledge management
        self.vector_store = VectorStore(f"researcher_{self.agent_id}")
        self.research_cache: Dict[str, Any] = {}
        self.active_research_sessions: Dict[str, Dict[str, Any]] = {}
        
        # Research configuration
        self.max_search_results = self.config.get("max_search_results", 10)
        self.research_depth = self.config.get("research_depth", "medium")
        self.fact_checking_enabled = self.config.get("fact_checking", True)
        
        self.logger.info("Researcher Agent initialized")
    
    def _initialize_capabilities(self) -> None:
        """Initialize researcher-specific capabilities."""
        self.capabilities = [
            AgentCapability(
                name="web_research",
                description="Search and analyze information from web sources",
                parameters={
                    "search_engines": ["google", "bing", "duckduckgo"],
                    "max_results": self.max_search_results,
                    "content_types": ["articles", "papers", "news", "forums"]
                }
            ),
            AgentCapability(
                name="database_research",
                description="Query and analyze data from databases",
                parameters={
                    "supported_databases": ["postgresql", "mysql", "mongodb", "elasticsearch"],
                    "query_types": ["select", "aggregate", "search", "analytics"]
                }
            ),
            AgentCapability(
                name="api_research",
                description="Gather data from external APIs",
                parameters={
                    "supported_apis": ["rest", "graphql", "soap"],
                    "authentication": ["api_key", "oauth", "basic_auth"]
                }
            ),
            AgentCapability(
                name="data_synthesis",
                description="Synthesize and analyze collected research data",
                parameters={
                    "analysis_types": ["summary", "comparison", "trend_analysis", "correlation"]
                }
            ),
            AgentCapability(
                name="fact_verification",
                description="Verify facts and cross-reference information",
                parameters={
                    "verification_sources": ["multiple_sources", "authoritative_databases"],
                    "confidence_scoring": True
                }
            ),
            AgentCapability(
                name="report_generation",
                description="Generate comprehensive research reports",
                parameters={
                    "formats": ["markdown", "json", "pdf", "html"],
                    "sections": ["executive_summary", "methodology", "findings", "conclusions"]
                }
            )
        ]
    
    async def process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming research requests."""
        message_type = message.get("type", "")
        content = message.get("content", {})
        
        try:
            if message_type == "research_request":
                return await self._handle_research_request(content)
            
            elif message_type == "search_query":
                return await self._handle_search_query(content)
            
            elif message_type == "data_analysis":
                return await self._handle_data_analysis(content)
            
            elif message_type == "fact_check":
                return await self._handle_fact_check(content)
            
            elif message_type == "report_request":
                return await self._handle_report_request(content)
            
            elif message_type == "research_status":
                return await self._handle_research_status(content)
            
            else:
                return await self._handle_general_query(content)
                
        except Exception as e:
            self.logger.error(f"Error processing research message: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _handle_research_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle comprehensive research requests."""
        research_topic = content.get("topic")
        research_scope = content.get("scope", "general")
        research_depth = content.get("depth", self.research_depth)
        sources = content.get("sources", ["web", "database", "api"])
        
        if not research_topic:
            return {"status": "error", "message": "Research topic is required"}
        
        # Create research session
        session_id = await self._create_research_session(
            research_topic, research_scope, research_depth, sources
        )
        
        # Start research process
        research_task = {
            "type": "comprehensive_research",
            "session_id": session_id,
            "topic": research_topic,
            "scope": research_scope,
            "depth": research_depth,
            "sources": sources
        }
        
        task_id = await self.add_task(research_task)
        
        return {
            "status": "accepted",
            "session_id": session_id,
            "task_id": task_id,
            "estimated_completion": self._estimate_research_time(research_depth, sources)
        }
    
    async def _handle_search_query(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle specific search queries."""
        query = content.get("query")
        search_type = content.get("type", "web")
        filters = content.get("filters", {})
        
        if not query:
            return {"status": "error", "message": "Search query is required"}
        
        try:
            if search_type == "web":
                results = await self.web_search.search(query, filters)
            elif search_type == "database":
                results = await self.database_query.query(query, filters)
            elif search_type == "api":
                results = await self.api_client.search(query, filters)
            else:
                return {"status": "error", "message": f"Unsupported search type: {search_type}"}
            
            # Store results in vector store for future reference
            await self._store_search_results(query, results)
            
            return {
                "status": "success",
                "query": query,
                "results": results,
                "result_count": len(results) if isinstance(results, list) else 1
            }
            
        except Exception as e:
            self.logger.error(f"Search query failed: {e}")
            return {"status": "error", "message": f"Search failed: {str(e)}"}
    
    async def _handle_data_analysis(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle data analysis requests."""
        data = content.get("data")
        analysis_type = content.get("analysis_type", "summary")
        parameters = content.get("parameters", {})
        
        if not data:
            return {"status": "error", "message": "Data is required for analysis"}
        
        try:
            analysis_result = await self._analyze_data(data, analysis_type, parameters)
            
            return {
                "status": "success",
                "analysis_type": analysis_type,
                "result": analysis_result,
                "metadata": {
                    "data_points": len(data) if isinstance(data, list) else 1,
                    "analysis_timestamp": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Data analysis failed: {e}")
            return {"status": "error", "message": f"Analysis failed: {str(e)}"}
    
    async def _handle_fact_check(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle fact-checking requests."""
        if not self.fact_checking_enabled:
            return {"status": "error", "message": "Fact checking is disabled"}
        
        claims = content.get("claims", [])
        if isinstance(claims, str):
            claims = [claims]
        
        if not claims:
            return {"status": "error", "message": "Claims are required for fact checking"}
        
        try:
            verification_results = []
            
            for claim in claims:
                verification = await self._verify_fact(claim)
                verification_results.append(verification)
            
            return {
                "status": "success",
                "verification_results": verification_results,
                "overall_confidence": self._calculate_overall_confidence(verification_results)
            }
            
        except Exception as e:
            self.logger.error(f"Fact checking failed: {e}")
            return {"status": "error", "message": f"Fact checking failed: {str(e)}"}
    
    async def _handle_report_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle research report generation requests."""
        session_id = content.get("session_id")
        report_format = content.get("format", "markdown")
        sections = content.get("sections", ["summary", "findings", "conclusions"])
        
        if not session_id or session_id not in self.active_research_sessions:
            return {"status": "error", "message": "Invalid or missing research session"}
        
        try:
            report = await self._generate_research_report(session_id, report_format, sections)
            
            return {
                "status": "success",
                "session_id": session_id,
                "report": report,
                "format": report_format,
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            return {"status": "error", "message": f"Report generation failed: {str(e)}"}
    
    async def _handle_research_status(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle research status requests."""
        session_id = content.get("session_id")
        
        if session_id and session_id in self.active_research_sessions:
            session = self.active_research_sessions[session_id]
            return {
                "status": "success",
                "session_status": session["status"],
                "progress": session.get("progress", 0),
                "findings_count": len(session.get("findings", [])),
                "last_updated": session.get("last_updated")
            }
        else:
            # Return general research status
            return {
                "status": "success",
                "active_sessions": len(self.active_research_sessions),
                "cache_size": len(self.research_cache),
                "total_research_completed": self.metrics.tasks_completed
            }
    
    async def _handle_general_query(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """Handle general information queries."""
        query = content.get("query", "")
        
        if not query:
            return {"status": "error", "message": "Query is required"}
        
        # Check cache first
        cached_result = await self._check_research_cache(query)
        if cached_result:
            return {
                "status": "success",
                "source": "cache",
                "result": cached_result
            }
        
        # Perform quick research
        try:
            search_results = await self.web_search.search(query, {"limit": 3})
            analysis = await self._quick_analysis(search_results)
            
            # Cache the result
            await self._cache_research_result(query, analysis)
            
            return {
                "status": "success",
                "source": "research",
                "result": analysis
            }
            
        except Exception as e:
            self.logger.error(f"General query failed: {e}")
            return {"status": "error", "message": f"Query failed: {str(e)}"}
    
    async def _execute_task(self, task: Dict[str, Any]) -> None:
        """Execute research tasks."""
        task_type = task.get("type")
        
        if task_type == "comprehensive_research":
            await self._execute_comprehensive_research(task)
        elif task_type == "data_collection":
            await self._execute_data_collection(task)
        elif task_type == "analysis":
            await self._execute_analysis_task(task)
        else:
            self.logger.warning(f"Unknown task type: {task_type}")
    
    async def _execute_comprehensive_research(self, task: Dict[str, Any]) -> None:
        """Execute comprehensive research task."""
        session_id = task["session_id"]
        topic = task["topic"]
        sources = task["sources"]
        
        session = self.active_research_sessions[session_id]
        session["status"] = "in_progress"
        session["progress"] = 0
        
        try:
            findings = []
            
            # Web research
            if "web" in sources:
                web_results = await self.web_search.search(topic)
                findings.extend(await self._process_web_results(web_results))
                session["progress"] = 33
            
            # Database research
            if "database" in sources:
                db_results = await self.database_query.search_topic(topic)
                findings.extend(await self._process_database_results(db_results))
                session["progress"] = 66
            
            # API research
            if "api" in sources:
                api_results = await self.api_client.research_topic(topic)
                findings.extend(await self._process_api_results(api_results))
                session["progress"] = 100
            
            # Synthesize findings
            synthesis = await self._synthesize_findings(findings)
            
            session["findings"] = findings
            session["synthesis"] = synthesis
            session["status"] = "completed"
            session["completed_at"] = datetime.now().isoformat()
            session["last_updated"] = datetime.now().isoformat()
            
            self.logger.info(f"Completed research session {session_id}")
            
        except Exception as e:
            session["status"] = "failed"
            session["error"] = str(e)
            session["last_updated"] = datetime.now().isoformat()
            self.logger.error(f"Research session {session_id} failed: {e}")
            raise
    
    async def _create_research_session(
        self,
        topic: str,
        scope: str,
        depth: str,
        sources: List[str]
    ) -> str:
        """Create a new research session."""
        import uuid
        
        session_id = str(uuid.uuid4())
        
        self.active_research_sessions[session_id] = {
            "id": session_id,
            "topic": topic,
            "scope": scope,
            "depth": depth,
            "sources": sources,
            "status": "created",
            "progress": 0,
            "findings": [],
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        return session_id
    
    async def _store_search_results(self, query: str, results: List[Dict[str, Any]]) -> None:
        """Store search results in vector store."""
        try:
            for result in results:
                content = result.get("content", "")
                if content:
                    await self.vector_store.add_document(
                        content,
                        metadata={
                            "query": query,
                            "source": result.get("source", "unknown"),
                            "timestamp": datetime.now().isoformat()
                        }
                    )
        except Exception as e:
            self.logger.warning(f"Failed to store search results: {e}")
    
    async def _analyze_data(
        self,
        data: Any,
        analysis_type: str,
        parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze data based on the specified type."""
        if analysis_type == "summary":
            return await self._summarize_data(data)
        elif analysis_type == "comparison":
            return await self._compare_data(data, parameters)
        elif analysis_type == "trend_analysis":
            return await self._analyze_trends(data, parameters)
        elif analysis_type == "correlation":
            return await self._analyze_correlations(data, parameters)
        else:
            raise ValueError(f"Unsupported analysis type: {analysis_type}")
    
    async def _verify_fact(self, claim: str) -> Dict[str, Any]:
        """Verify a fact using multiple sources."""
        try:
            # Search for supporting evidence
            search_results = await self.web_search.search(f'"{claim}" verification')
            
            # Analyze credibility of sources
            credibility_scores = []
            supporting_evidence = []
            contradicting_evidence = []
            
            for result in search_results[:5]:  # Check top 5 results
                source_credibility = await self._assess_source_credibility(result)
                credibility_scores.append(source_credibility)
                
                content_analysis = await self._analyze_content_for_claim(result["content"], claim)
                
                if content_analysis["supports"]:
                    supporting_evidence.append(result)
                elif content_analysis["contradicts"]:
                    contradicting_evidence.append(result)
            
            # Calculate confidence score
            confidence = self._calculate_fact_confidence(
                supporting_evidence,
                contradicting_evidence,
                credibility_scores
            )
            
            return {
                "claim": claim,
                "confidence": confidence,
                "supporting_sources": len(supporting_evidence),
                "contradicting_sources": len(contradicting_evidence),
                "verification_status": "verified" if confidence > 0.7 else "uncertain" if confidence > 0.3 else "disputed"
            }
            
        except Exception as e:
            self.logger.error(f"Fact verification failed for claim '{claim}': {e}")
            return {
                "claim": claim,
                "confidence": 0.0,
                "verification_status": "error",
                "error": str(e)
            }
    
    async def _generate_research_report(
        self,
        session_id: str,
        format_type: str,
        sections: List[str]
    ) -> str:
        """Generate a research report from session data."""
        session = self.active_research_sessions[session_id]
        
        if format_type == "markdown":
            return await self._generate_markdown_report(session, sections)
        elif format_type == "json":
            return json.dumps(session, indent=2)
        else:
            raise ValueError(f"Unsupported report format: {format_type}")
    
    async def _generate_markdown_report(
        self,
        session: Dict[str, Any],
        sections: List[str]
    ) -> str:
        """Generate a markdown research report."""
        report_lines = []
        
        # Title
        report_lines.append(f"# Research Report: {session['topic']}")
        report_lines.append("")
        
        # Executive Summary
        if "summary" in sections:
            report_lines.append("## Executive Summary")
            report_lines.append("")
            if "synthesis" in session:
                report_lines.append(session["synthesis"].get("summary", "No summary available"))
            report_lines.append("")
        
        # Methodology
        if "methodology" in sections:
            report_lines.append("## Methodology")
            report_lines.append("")
            report_lines.append(f"- **Research Scope**: {session['scope']}")
            report_lines.append(f"- **Research Depth**: {session['depth']}")
            report_lines.append(f"- **Sources Used**: {', '.join(session['sources'])}")
            report_lines.append(f"- **Research Period**: {session['created_at']} to {session.get('completed_at', 'In Progress')}")
            report_lines.append("")
        
        # Findings
        if "findings" in sections:
            report_lines.append("## Key Findings")
            report_lines.append("")
            
            findings = session.get("findings", [])
            for i, finding in enumerate(findings[:10], 1):  # Limit to top 10 findings
                report_lines.append(f"{i}. **{finding.get('title', 'Finding')}**")
                report_lines.append(f"   - Source: {finding.get('source', 'Unknown')}")
                report_lines.append(f"   - Summary: {finding.get('summary', 'No summary')}")
                report_lines.append("")
        
        # Conclusions
        if "conclusions" in sections:
            report_lines.append("## Conclusions")
            report_lines.append("")
            if "synthesis" in session:
                conclusions = session["synthesis"].get("conclusions", [])
                for conclusion in conclusions:
                    report_lines.append(f"- {conclusion}")
            report_lines.append("")
        
        # Metadata
        report_lines.append("---")
        report_lines.append(f"*Report generated on {datetime.now().isoformat()}*")
        report_lines.append(f"*Research Session ID: {session['id']}*")
        
        return "\n".join(report_lines)
    
    # Helper methods for data processing and analysis
    async def _summarize_data(self, data: Any) -> Dict[str, Any]:
        """Generate a summary of the data."""
        # Implementation would depend on data type and structure
        return {"summary": "Data summary placeholder", "data_type": type(data).__name__}
    
    async def _compare_data(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Compare data sets or elements."""
        return {"comparison": "Data comparison placeholder"}
    
    async def _analyze_trends(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze trends in the data."""
        return {"trends": "Trend analysis placeholder"}
    
    async def _analyze_correlations(self, data: Any, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze correlations in the data."""
        return {"correlations": "Correlation analysis placeholder"}
    
    def _estimate_research_time(self, depth: str, sources: List[str]) -> str:
        """Estimate research completion time."""
        base_time = {"shallow": 5, "medium": 15, "deep": 30}
        source_multiplier = len(sources) * 0.5
        
        estimated_minutes = base_time.get(depth, 15) + source_multiplier
        return f"{int(estimated_minutes)} minutes"
    
    async def _check_research_cache(self, query: str) -> Optional[Dict[str, Any]]:
        """Check if research result is cached."""
        return self.research_cache.get(query)
    
    async def _cache_research_result(self, query: str, result: Dict[str, Any]) -> None:
        """Cache research result."""
        self.research_cache[query] = {
            "result": result,
            "cached_at": datetime.now().isoformat()
        }
        
        # Limit cache size
        if len(self.research_cache) > 100:
            oldest_key = min(self.research_cache.keys(), 
                           key=lambda k: self.research_cache[k]["cached_at"])
            del self.research_cache[oldest_key]