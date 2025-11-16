"""
Strategy Selector - Selects optimal strategies for goal achievement.
"""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import random

from ..utils.logger import get_logger


class StrategyType(Enum):
    GREEDY = "greedy"
    BALANCED = "balanced"
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"
    ADAPTIVE = "adaptive"


@dataclass
class Strategy:
    """Represents a strategy for achieving goals."""
    id: str
    name: str
    description: str
    strategy_type: StrategyType
    parameters: Dict[str, Any] = field(default_factory=dict)
    success_rate: float = 0.0
    average_cost: float = 0.0
    average_time: float = 0.0
    usage_count: int = 0
    last_used: Optional[datetime] = None


@dataclass
class Context:
    """Represents the current context for strategy selection."""
    goal_id: str
    goal_priority: int
    available_resources: Dict[str, float]
    time_constraints: Optional[float] = None
    risk_tolerance: float = 0.5  # 0.0 = risk-averse, 1.0 = risk-seeking
    current_performance: Dict[str, float] = field(default_factory=dict)
    environmental_factors: Dict[str, Any] = field(default_factory=dict)


class StrategySelector:
    """
    Selects optimal strategies based on context, goals, and historical performance.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"strategy_selector.{agent_id}")
        
        # Strategy storage
        self.strategies: Dict[str, Strategy] = {}
        self.strategy_history: List[Dict[str, Any]] = []
        
        # Selection algorithms
        self.selection_algorithm = self.config.get("selection_algorithm", "weighted_score")
        self.exploration_rate = self.config.get("exploration_rate", 0.1)
        self.learning_rate = self.config.get("learning_rate", 0.1)
        
        # Performance tracking
        self.performance_window = self.config.get("performance_window", 100)
        
        # Statistics
        self.stats = {
            "strategies_evaluated": 0,
            "strategies_selected": 0,
            "successful_selections": 0,
            "failed_selections": 0
        }
        
        self.logger.info(f"Strategy selector initialized for agent {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the strategy selector with default strategies."""
        await self._create_default_strategies()
        self.logger.info("Strategy selector initialized")
    
    async def add_strategy(self, strategy: Strategy) -> bool:
        """
        Add a strategy to the selector.
        
        Args:
            strategy: Strategy to add
            
        Returns:
            Success status
        """
        try:
            self.strategies[strategy.id] = strategy
            self.logger.info(f"Added strategy: {strategy.name} ({strategy.id})")
            return True
        except Exception as e:
            self.logger.error(f"Failed to add strategy {strategy.id}: {e}")
            return False
    
    async def select_strategy(self, context: Context) -> Optional[Strategy]:
        """
        Select the best strategy for the given context.
        
        Args:
            context: Current context for strategy selection
            
        Returns:
            Selected strategy or None if no suitable strategy found
        """
        try:
            self.stats["strategies_evaluated"] += 1
            
            # Get candidate strategies
            candidates = await self._get_candidate_strategies(context)
            
            if not candidates:
                self.logger.warning("No candidate strategies found")
                return None
            
            # Select strategy based on algorithm
            if self.selection_algorithm == "weighted_score":
                selected = await self._select_by_weighted_score(candidates, context)
            elif self.selection_algorithm == "epsilon_greedy":
                selected = await self._select_epsilon_greedy(candidates, context)
            elif self.selection_algorithm == "ucb":
                selected = await self._select_ucb(candidates, context)
            else:
                selected = await self._select_random(candidates)
            
            if selected:
                selected.usage_count += 1
                selected.last_used = datetime.now()
                self.stats["strategies_selected"] += 1
                
                self.logger.info(f"Selected strategy: {selected.name} for goal {context.goal_id}")
            
            return selected
            
        except Exception as e:
            self.logger.error(f"Strategy selection failed: {e}")
            return None
    
    async def update_strategy_performance(
        self,
        strategy_id: str,
        success: bool,
        cost: float,
        time_taken: float,
        context: Context
    ) -> None:
        """
        Update strategy performance based on execution results.
        
        Args:
            strategy_id: ID of the executed strategy
            success: Whether the strategy was successful
            cost: Cost of execution
            time_taken: Time taken for execution
            context: Context in which strategy was executed
        """
        try:
            if strategy_id not in self.strategies:
                return
            
            strategy = self.strategies[strategy_id]
            
            # Update success rate using exponential moving average
            if strategy.usage_count == 1:
                strategy.success_rate = 1.0 if success else 0.0
            else:
                current_rate = strategy.success_rate
                new_rate = 1.0 if success else 0.0
                strategy.success_rate = current_rate + self.learning_rate * (new_rate - current_rate)
            
            # Update average cost and time
            strategy.average_cost = self._update_average(strategy.average_cost, cost, strategy.usage_count)
            strategy.average_time = self._update_average(strategy.average_time, time_taken, strategy.usage_count)
            
            # Record in history
            self.strategy_history.append({
                "strategy_id": strategy_id,
                "context": context,
                "success": success,
                "cost": cost,
                "time_taken": time_taken,
                "timestamp": datetime.now()
            })
            
            # Limit history size
            if len(self.strategy_history) > self.performance_window:
                self.strategy_history = self.strategy_history[-self.performance_window:]
            
            # Update statistics
            if success:
                self.stats["successful_selections"] += 1
            else:
                self.stats["failed_selections"] += 1
            
            self.logger.debug(f"Updated performance for strategy {strategy_id}: success_rate={strategy.success_rate:.2f}")
            
        except Exception as e:
            self.logger.error(f"Failed to update strategy performance: {e}")
    
    async def get_strategy_recommendations(self, context: Context, top_k: int = 3) -> List[Tuple[Strategy, float]]:
        """
        Get top-k strategy recommendations with scores.
        
        Args:
            context: Current context
            top_k: Number of recommendations to return
            
        Returns:
            List of (strategy, score) tuples
        """
        try:
            candidates = await self._get_candidate_strategies(context)
            
            # Calculate scores for all candidates
            scored_strategies = []
            for strategy in candidates:
                score = await self._calculate_strategy_score(strategy, context)
                scored_strategies.append((strategy, score))
            
            # Sort by score and return top-k
            scored_strategies.sort(key=lambda x: x[1], reverse=True)
            return scored_strategies[:top_k]
            
        except Exception as e:
            self.logger.error(f"Failed to get strategy recommendations: {e}")
            return []
    
    async def analyze_strategy_performance(self, strategy_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze strategy performance over time.
        
        Args:
            strategy_id: Optional specific strategy to analyze
            
        Returns:
            Performance analysis
        """
        try:
            if strategy_id:
                # Analyze specific strategy
                if strategy_id not in self.strategies:
                    return {}
                
                strategy = self.strategies[strategy_id]
                history = [h for h in self.strategy_history if h["strategy_id"] == strategy_id]
                
                return {
                    "strategy_id": strategy_id,
                    "name": strategy.name,
                    "success_rate": strategy.success_rate,
                    "average_cost": strategy.average_cost,
                    "average_time": strategy.average_time,
                    "usage_count": strategy.usage_count,
                    "recent_performance": self._analyze_recent_performance(history)
                }
            else:
                # Analyze all strategies
                analysis = {}
                for sid, strategy in self.strategies.items():
                    analysis[sid] = await self.analyze_strategy_performance(sid)
                
                return {
                    "overall_stats": self.stats,
                    "strategy_analysis": analysis,
                    "best_performing": self._get_best_performing_strategy(),
                    "most_used": self._get_most_used_strategy()
                }
                
        except Exception as e:
            self.logger.error(f"Strategy analysis failed: {e}")
            return {}
    
    async def _get_candidate_strategies(self, context: Context) -> List[Strategy]:
        """Get strategies that are suitable for the given context."""
        candidates = []
        
        for strategy in self.strategies.values():
            # Check if strategy is suitable for the context
            if await self._is_strategy_suitable(strategy, context):
                candidates.append(strategy)
        
        return candidates
    
    async def _is_strategy_suitable(self, strategy: Strategy, context: Context) -> bool:
        """Check if a strategy is suitable for the given context."""
        # Check resource requirements
        required_resources = strategy.parameters.get("required_resources", {})
        for resource, amount in required_resources.items():
            if context.available_resources.get(resource, 0) < amount:
                return False
        
        # Check time constraints
        if context.time_constraints and strategy.average_time > context.time_constraints:
            return False
        
        # Check risk tolerance
        strategy_risk = strategy.parameters.get("risk_level", 0.5)
        if abs(strategy_risk - context.risk_tolerance) > 0.5:
            return False
        
        return True
    
    async def _select_by_weighted_score(self, candidates: List[Strategy], context: Context) -> Optional[Strategy]:
        """Select strategy using weighted scoring."""
        if not candidates:
            return None
        
        best_strategy = None
        best_score = -float('inf')
        
        for strategy in candidates:
            score = await self._calculate_strategy_score(strategy, context)
            if score > best_score:
                best_score = score
                best_strategy = strategy
        
        return best_strategy
    
    async def _select_epsilon_greedy(self, candidates: List[Strategy], context: Context) -> Optional[Strategy]:
        """Select strategy using epsilon-greedy algorithm."""
        if not candidates:
            return None
        
        if random.random() < self.exploration_rate:
            # Explore: select random strategy
            return random.choice(candidates)
        else:
            # Exploit: select best strategy
            return await self._select_by_weighted_score(candidates, context)
    
    async def _select_ucb(self, candidates: List[Strategy], context: Context) -> Optional[Strategy]:
        """Select strategy using Upper Confidence Bound algorithm."""
        if not candidates:
            return None
        
        total_usage = sum(s.usage_count for s in candidates)
        if total_usage == 0:
            return random.choice(candidates)
        
        best_strategy = None
        best_ucb = -float('inf')
        
        for strategy in candidates:
            if strategy.usage_count == 0:
                return strategy  # Prioritize unexplored strategies
            
            # Calculate UCB score
            import math
            confidence = math.sqrt(2 * math.log(total_usage) / strategy.usage_count)
            ucb_score = strategy.success_rate + confidence
            
            if ucb_score > best_ucb:
                best_ucb = ucb_score
                best_strategy = strategy
        
        return best_strategy
    
    async def _select_random(self, candidates: List[Strategy]) -> Optional[Strategy]:
        """Select random strategy from candidates."""
        return random.choice(candidates) if candidates else None
    
    async def _calculate_strategy_score(self, strategy: Strategy, context: Context) -> float:
        """Calculate a score for a strategy given the context."""
        score = 0.0
        
        # Success rate component (40% weight)
        score += strategy.success_rate * 0.4
        
        # Cost efficiency component (20% weight)
        if strategy.average_cost > 0:
            cost_efficiency = 1.0 / (1.0 + strategy.average_cost)
            score += cost_efficiency * 0.2
        
        # Time efficiency component (20% weight)
        if strategy.average_time > 0:
            time_efficiency = 1.0 / (1.0 + strategy.average_time)
            score += time_efficiency * 0.2
        
        # Priority alignment component (10% weight)
        strategy_priority = strategy.parameters.get("priority_alignment", 0.5)
        priority_score = 1.0 - abs(strategy_priority - (context.goal_priority / 5.0))
        score += priority_score * 0.1
        
        # Risk alignment component (10% weight)
        strategy_risk = strategy.parameters.get("risk_level", 0.5)
        risk_score = 1.0 - abs(strategy_risk - context.risk_tolerance)
        score += risk_score * 0.1
        
        return score
    
    def _update_average(self, current_avg: float, new_value: float, count: int) -> float:
        """Update running average with new value."""
        if count <= 1:
            return new_value
        return current_avg + (new_value - current_avg) / count
    
    def _analyze_recent_performance(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze recent performance from history."""
        if not history:
            return {"success_rate": 0.0, "sample_size": 0}
        
        recent_history = history[-20:]  # Last 20 executions
        successes = sum(1 for h in recent_history if h["success"])
        
        return {
            "success_rate": successes / len(recent_history),
            "sample_size": len(recent_history),
            "average_cost": sum(h["cost"] for h in recent_history) / len(recent_history),
            "average_time": sum(h["time_taken"] for h in recent_history) / len(recent_history)
        }
    
    def _get_best_performing_strategy(self) -> Optional[Dict[str, Any]]:
        """Get the best performing strategy."""
        if not self.strategies:
            return None
        
        best_strategy = max(self.strategies.values(), key=lambda s: s.success_rate)
        return {
            "id": best_strategy.id,
            "name": best_strategy.name,
            "success_rate": best_strategy.success_rate
        }
    
    def _get_most_used_strategy(self) -> Optional[Dict[str, Any]]:
        """Get the most used strategy."""
        if not self.strategies:
            return None
        
        most_used = max(self.strategies.values(), key=lambda s: s.usage_count)
        return {
            "id": most_used.id,
            "name": most_used.name,
            "usage_count": most_used.usage_count
        }
    
    async def _create_default_strategies(self) -> None:
        """Create default strategies."""
        default_strategies = [
            Strategy(
                id="greedy_fast",
                name="Greedy Fast",
                description="Fast execution with minimal resource usage",
                strategy_type=StrategyType.GREEDY,
                parameters={
                    "required_resources": {"cpu": 0.2, "memory": 0.1},
                    "risk_level": 0.3,
                    "priority_alignment": 0.8
                }
            ),
            Strategy(
                id="balanced_approach",
                name="Balanced Approach",
                description="Balanced resource usage and execution time",
                strategy_type=StrategyType.BALANCED,
                parameters={
                    "required_resources": {"cpu": 0.5, "memory": 0.3},
                    "risk_level": 0.5,
                    "priority_alignment": 0.6
                }
            ),
            Strategy(
                id="conservative_safe",
                name="Conservative Safe",
                description="Safe execution with high resource usage",
                strategy_type=StrategyType.CONSERVATIVE,
                parameters={
                    "required_resources": {"cpu": 0.8, "memory": 0.6},
                    "risk_level": 0.1,
                    "priority_alignment": 0.4
                }
            ),
            Strategy(
                id="aggressive_high_risk",
                name="Aggressive High Risk",
                description="High-risk, high-reward approach",
                strategy_type=StrategyType.AGGRESSIVE,
                parameters={
                    "required_resources": {"cpu": 0.3, "memory": 0.2},
                    "risk_level": 0.9,
                    "priority_alignment": 0.9
                }
            )
        ]
        
        for strategy in default_strategies:
            await self.add_strategy(strategy)
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get strategy selection statistics."""
        return {
            **self.stats,
            "total_strategies": len(self.strategies),
            "selection_algorithm": self.selection_algorithm,
            "exploration_rate": self.exploration_rate,
            "history_size": len(self.strategy_history)
        }