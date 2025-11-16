"""
Web Search Tool - Comprehensive web search and information retrieval.
"""
import asyncio
import aiohttp
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote, urljoin
from bs4 import BeautifulSoup
import feedparser

from ..utils.logger import get_logger


class WebSearchTool:
    """
    Comprehensive web search tool supporting multiple search engines
    and content extraction methods.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = get_logger("web_search_tool")
        
        # Configuration
        self.timeout = self.config.get("timeout", 30)
        self.max_results = self.config.get("max_results", 10)
        self.user_agent = self.config.get("user_agent", 
            "Mozilla/5.0 (compatible; MultiAgentSystem/1.0; +https://example.com/bot)")
        
        # Search engine configurations
        self.search_engines = {
            "google": {
                "enabled": self.config.get("google", {}).get("enabled", False),
                "api_key": self.config.get("google", {}).get("api_key"),
                "search_engine_id": self.config.get("google", {}).get("search_engine_id"),
                "base_url": "https://www.googleapis.com/customsearch/v1"
            },
            "bing": {
                "enabled": self.config.get("bing", {}).get("enabled", False),
                "api_key": self.config.get("bing", {}).get("api_key"),
                "base_url": "https://api.bing.microsoft.com/v7.0/search"
            },
            "duckduckgo": {
                "enabled": self.config.get("duckduckgo", {}).get("enabled", True),
                "base_url": "https://api.duckduckgo.com/"
            }
        }
        
        # Content extraction settings
        self.extract_content = self.config.get("extract_content", True)
        self.max_content_length = self.config.get("max_content_length", 5000)
        
        # Rate limiting
        self.rate_limit = self.config.get("rate_limit", 10)  # requests per minute
        self.request_timestamps = []
        
        self.logger.info("Web search tool initialized")
    
    async def search(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        engine: str = "auto"
    ) -> List[Dict[str, Any]]:
        """
        Perform web search using specified or best available engine.
        
        Args:
            query: Search query
            filters: Search filters (date range, site, etc.)
            engine: Search engine to use ("google", "bing", "duckduckgo", "auto")
            
        Returns:
            List of search results
        """
        filters = filters or {}
        
        try:
            # Rate limiting check
            await self._check_rate_limit()
            
            # Select search engine
            if engine == "auto":
                engine = self._select_best_engine()
            
            # Perform search based on engine
            if engine == "google" and self.search_engines["google"]["enabled"]:
                results = await self._search_google(query, filters)
            elif engine == "bing" and self.search_engines["bing"]["enabled"]:
                results = await self._search_bing(query, filters)
            elif engine == "duckduckgo" and self.search_engines["duckduckgo"]["enabled"]:
                results = await self._search_duckduckgo(query, filters)
            else:
                # Fallback to DuckDuckGo
                results = await self._search_duckduckgo(query, filters)
            
            # Extract content if requested
            if self.extract_content:
                results = await self._extract_content_from_results(results)
            
            # Apply additional filters
            results = self._apply_filters(results, filters)
            
            # Limit results
            max_results = filters.get("limit", self.max_results)
            results = results[:max_results]
            
            self.logger.info(f"Search completed: {len(results)} results for '{query}'")
            return results
            
        except Exception as e:
            self.logger.error(f"Search failed for query '{query}': {e}")
            return []
    
    async def _search_google(self, query: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search using Google Custom Search API."""
        if not self.search_engines["google"]["api_key"]:
            raise ValueError("Google API key not configured")
        
        params = {
            "key": self.search_engines["google"]["api_key"],
            "cx": self.search_engines["google"]["search_engine_id"],
            "q": query,
            "num": min(filters.get("limit", self.max_results), 10)
        }
        
        # Add date filter
        if "date_range" in filters:
            params["dateRestrict"] = filters["date_range"]
        
        # Add site filter
        if "site" in filters:
            params["q"] += f" site:{filters['site']}"
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            async with session.get(
                self.search_engines["google"]["base_url"],
                params=params,
                headers={"User-Agent": self.user_agent}
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_google_results(data)
                else:
                    self.logger.error(f"Google search failed: {response.status}")
                    return []
    
    async def _search_bing(self, query: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search using Bing Search API."""
        if not self.search_engines["bing"]["api_key"]:
            raise ValueError("Bing API key not configured")
        
        params = {
            "q": query,
            "count": min(filters.get("limit", self.max_results), 50),
            "offset": filters.get("offset", 0)
        }
        
        # Add site filter
        if "site" in filters:
            params["q"] += f" site:{filters['site']}"
        
        headers = {
            "Ocp-Apim-Subscription-Key": self.search_engines["bing"]["api_key"],
            "User-Agent": self.user_agent
        }
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            async with session.get(
                self.search_engines["bing"]["base_url"],
                params=params,
                headers=headers
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_bing_results(data)
                else:
                    self.logger.error(f"Bing search failed: {response.status}")
                    return []
    
    async def _search_duckduckgo(self, query: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search using DuckDuckGo Instant Answer API."""
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1"
        }
        
        # Add site filter
        if "site" in filters:
            params["q"] += f" site:{filters['site']}"
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            async with session.get(
                self.search_engines["duckduckgo"]["base_url"],
                params=params,
                headers={"User-Agent": self.user_agent}
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_duckduckgo_results(data, query)
                else:
                    self.logger.error(f"DuckDuckGo search failed: {response.status}")
                    return []
    
    def _parse_google_results(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse Google Custom Search results."""
        results = []
        
        for item in data.get("items", []):
            result = {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": "google",
                "timestamp": datetime.now().isoformat()
            }
            
            # Add additional metadata
            if "pagemap" in item:
                pagemap = item["pagemap"]
                if "metatags" in pagemap and pagemap["metatags"]:
                    metatags = pagemap["metatags"][0]
                    result["metadata"] = {
                        "description": metatags.get("description", ""),
                        "keywords": metatags.get("keywords", ""),
                        "author": metatags.get("author", "")
                    }
            
            results.append(result)
        
        return results
    
    def _parse_bing_results(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse Bing Search results."""
        results = []
        
        for item in data.get("webPages", {}).get("value", []):
            result = {
                "title": item.get("name", ""),
                "url": item.get("url", ""),
                "snippet": item.get("snippet", ""),
                "source": "bing",
                "timestamp": datetime.now().isoformat()
            }
            
            # Add date if available
            if "dateLastCrawled" in item:
                result["date_crawled"] = item["dateLastCrawled"]
            
            results.append(result)
        
        return results
    
    def _parse_duckduckgo_results(self, data: Dict[str, Any], query: str) -> List[Dict[str, Any]]:
        """Parse DuckDuckGo results."""
        results = []
        
        # Abstract (main answer)
        if data.get("Abstract"):
            results.append({
                "title": data.get("AbstractText", query),
                "url": data.get("AbstractURL", ""),
                "snippet": data.get("Abstract", ""),
                "source": "duckduckgo_abstract",
                "timestamp": datetime.now().isoformat()
            })
        
        # Related topics
        for topic in data.get("RelatedTopics", []):
            if isinstance(topic, dict) and "Text" in topic:
                results.append({
                    "title": topic.get("Text", "").split(" - ")[0] if " - " in topic.get("Text", "") else topic.get("Text", ""),
                    "url": topic.get("FirstURL", ""),
                    "snippet": topic.get("Text", ""),
                    "source": "duckduckgo_related",
                    "timestamp": datetime.now().isoformat()
                })
        
        return results
    
    async def _extract_content_from_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract full content from search result URLs."""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            tasks = []
            for result in results:
                if result.get("url"):
                    task = asyncio.create_task(self._extract_content_from_url(session, result))
                    tasks.append(task)
            
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        
        return results
    
    async def _extract_content_from_url(self, session: aiohttp.ClientSession, result: Dict[str, Any]) -> None:
        """Extract content from a single URL."""
        try:
            async with session.get(
                result["url"],
                headers={"User-Agent": self.user_agent}
            ) as response:
                if response.status == 200:
                    content_type = response.headers.get("content-type", "").lower()
                    
                    if "text/html" in content_type:
                        html = await response.text()
                        content = self._extract_text_from_html(html)
                        result["content"] = content[:self.max_content_length]
                    elif "application/json" in content_type:
                        json_data = await response.json()
                        result["content"] = json.dumps(json_data, indent=2)[:self.max_content_length]
                    else:
                        text = await response.text()
                        result["content"] = text[:self.max_content_length]
                        
        except Exception as e:
            self.logger.debug(f"Failed to extract content from {result['url']}: {e}")
            result["content"] = result.get("snippet", "")
    
    def _extract_text_from_html(self, html: str) -> str:
        """Extract clean text from HTML."""
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "header", "footer", "aside"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
            
        except Exception as e:
            self.logger.debug(f"Failed to parse HTML: {e}")
            return ""
    
    def _apply_filters(self, results: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Apply additional filters to results."""
        filtered_results = results
        
        # Filter by content type
        if "content_type" in filters:
            content_types = filters["content_type"]
            if not isinstance(content_types, list):
                content_types = [content_types]
            
            filtered_results = [
                result for result in filtered_results
                if any(ct.lower() in result.get("url", "").lower() for ct in content_types)
            ]
        
        # Filter by domain
        if "exclude_domains" in filters:
            exclude_domains = filters["exclude_domains"]
            if not isinstance(exclude_domains, list):
                exclude_domains = [exclude_domains]
            
            filtered_results = [
                result for result in filtered_results
                if not any(domain in result.get("url", "") for domain in exclude_domains)
            ]
        
        # Filter by keywords in content
        if "required_keywords" in filters:
            keywords = filters["required_keywords"]
            if not isinstance(keywords, list):
                keywords = [keywords]
            
            filtered_results = [
                result for result in filtered_results
                if any(keyword.lower() in result.get("content", "").lower() or 
                      keyword.lower() in result.get("snippet", "").lower()
                      for keyword in keywords)
            ]
        
        return filtered_results
    
    def _select_best_engine(self) -> str:
        """Select the best available search engine."""
        # Priority order: Google > Bing > DuckDuckGo
        if self.search_engines["google"]["enabled"] and self.search_engines["google"]["api_key"]:
            return "google"
        elif self.search_engines["bing"]["enabled"] and self.search_engines["bing"]["api_key"]:
            return "bing"
        else:
            return "duckduckgo"
    
    async def _check_rate_limit(self) -> None:
        """Check and enforce rate limiting."""
        now = datetime.now().timestamp()
        
        # Remove timestamps older than 1 minute
        self.request_timestamps = [
            ts for ts in self.request_timestamps
            if now - ts < 60
        ]
        
        # Check if we're over the rate limit
        if len(self.request_timestamps) >= self.rate_limit:
            sleep_time = 60 - (now - self.request_timestamps[0])
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
        
        # Add current timestamp
        self.request_timestamps.append(now)
    
    async def search_news(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for news articles."""
        filters = filters or {}
        filters["content_type"] = ["news", "article"]
        
        # Add news-specific sites
        news_sites = [
            "reuters.com", "bbc.com", "cnn.com", "npr.org", "apnews.com",
            "theguardian.com", "nytimes.com", "wsj.com", "bloomberg.com"
        ]
        
        results = []
        for site in news_sites[:3]:  # Search top 3 news sites
            site_filters = filters.copy()
            site_filters["site"] = site
            site_filters["limit"] = 3
            
            site_results = await self.search(query, site_filters)
            results.extend(site_results)
        
        # Sort by relevance/date
        return sorted(results, key=lambda x: x.get("timestamp", ""), reverse=True)
    
    async def search_academic(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for academic papers and scholarly content."""
        filters = filters or {}
        
        # Add academic sites
        academic_sites = [
            "scholar.google.com", "arxiv.org", "pubmed.ncbi.nlm.nih.gov",
            "jstor.org", "ieee.org", "acm.org"
        ]
        
        results = []
        for site in academic_sites[:2]:  # Search top 2 academic sites
            site_filters = filters.copy()
            site_filters["site"] = site
            site_filters["limit"] = 5
            
            site_results = await self.search(query, site_filters)
            results.extend(site_results)
        
        return results
    
    async def get_page_content(self, url: str) -> Dict[str, Any]:
        """Get full content from a specific URL."""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                async with session.get(url, headers={"User-Agent": self.user_agent}) as response:
                    if response.status == 200:
                        content_type = response.headers.get("content-type", "").lower()
                        
                        result = {
                            "url": url,
                            "status_code": response.status,
                            "content_type": content_type,
                            "timestamp": datetime.now().isoformat()
                        }
                        
                        if "text/html" in content_type:
                            html = await response.text()
                            result["content"] = self._extract_text_from_html(html)
                            result["title"] = self._extract_title_from_html(html)
                        else:
                            result["content"] = await response.text()
                        
                        return result
                    else:
                        return {
                            "url": url,
                            "status_code": response.status,
                            "error": f"HTTP {response.status}",
                            "timestamp": datetime.now().isoformat()
                        }
                        
        except Exception as e:
            return {
                "url": url,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def _extract_title_from_html(self, html: str) -> str:
        """Extract title from HTML."""
        try:
            soup = BeautifulSoup(html, 'html.parser')
            title_tag = soup.find('title')
            return title_tag.get_text().strip() if title_tag else ""
        except Exception:
            return ""
    
    async def search_images(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for images (placeholder implementation)."""
        # This would require specific image search APIs
        self.logger.info(f"Image search not implemented: {query}")
        return []
    
    async def get_search_suggestions(self, query: str) -> List[str]:
        """Get search suggestions for a query."""
        try:
            # Use Google's suggestion API
            url = "http://suggestqueries.google.com/complete/search"
            params = {
                "client": "firefox",
                "q": query
            }
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data[1] if len(data) > 1 else []
                        
        except Exception as e:
            self.logger.debug(f"Failed to get search suggestions: {e}")
        
        return []