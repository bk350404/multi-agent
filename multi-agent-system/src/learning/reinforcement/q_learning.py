"""
Q-Learning - Reinforcement learning implementation for agent decision making.
"""
import asyncio
import json
import numpy as np
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict, deque
import pickle

from ...utils.logger import get_logger


@dataclass
class State:
    """Represents a state in the Q-learning environment."""
    id: str
    features: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Action:
    """Represents an action in the Q-learning environment."""
    id: str
    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Experience:
    """Represents an experience tuple (state, action, reward, next_state)."""
    state: State
    action: Action
    reward: float
    next_state: Optional[State]
    done: bool = False
    timestamp: datetime = field(default_factory=datetime.now)


class QLearningAgent:
    """
    Q-Learning agent for reinforcement learning in multi-agent environments.
    """
    
    def __init__(self, agent_id: str, config: Optional[Dict[str, Any]] = None):
        self.agent_id = agent_id
        self.config = config or {}
        self.logger = get_logger(f"q_learning.{agent_id}")
        
        # Q-Learning parameters
        self.learning_rate = self.config.get("learning_rate", 0.1)
        self.discount_factor = self.config.get("discount_factor", 0.95)
        self.epsilon = self.config.get("epsilon", 0.1)  # Exploration rate
        self.epsilon_decay = self.config.get("epsilon_decay", 0.995)
        self.epsilon_min = self.config.get("epsilon_min", 0.01)
        
        # Q-table and experience storage
        self.q_table: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.experience_buffer: deque = deque(maxlen=self.config.get("buffer_size", 10000))
        
        # Available actions
        self.actions: Dict[str, Action] = {}
        
        # State preprocessing
        self.state_features = self.config.get("state_features", [])
        self.feature_normalizers: Dict[str, Tuple[float, float]] = {}  # (min, max) for normalization
        
        # Training configuration
        self.batch_size = self.config.get("batch_size", 32)
        self.update_frequency = self.config.get("update_frequency", 100)
        self.target_update_frequency = self.config.get("target_update_frequency", 1000)
        
        # Statistics
        self.stats = {
            "episodes": 0,
            "total_reward": 0.0,
            "average_reward": 0.0,
            "exploration_rate": self.epsilon,
            "q_table_size": 0,
            "experiences": 0
        }
        
        # Persistence
        self.model_path = self.config.get("model_path", f"data/models/q_learning_{agent_id}.pkl")
        self.auto_save = self.config.get("auto_save", True)
        self.save_frequency = self.config.get("save_frequency", 1000)
        
        self.step_count = 0
        self.episode_rewards = deque(maxlen=100)  # Track last 100 episodes
        
        self.logger.info(f"Q-Learning agent initialized for {agent_id}")
    
    async def initialize(self) -> None:
        """Initialize the Q-learning agent."""
        try:
            # Load existing model if available
            await self._load_model()
            
            # Initialize default actions if none provided
            if not self.actions:
                await self._initialize_default_actions()
            
            self.logger.info("Q-Learning agent initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Q-learning agent: {e}")
            raise
    
    async def add_action(self, action: Action) -> None:
        """Add an available action to the agent."""
        self.actions[action.id] = action
        self.logger.debug(f"Added action: {action.name} ({action.id})")
    
    async def select_action(self, state: State, training: bool = True) -> Action:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Selected action
        """
        state_key = self._state_to_key(state)
        
        # Epsilon-greedy action selection
        if training and random.random() < self.epsilon:
            # Explore: random action
            action_id = random.choice(list(self.actions.keys()))
            self.logger.debug(f"Exploring: selected random action {action_id}")
        else:
            # Exploit: best known action
            q_values = self.q_table[state_key]
            
            if not q_values:
                # No Q-values yet, select random action
                action_id = random.choice(list(self.actions.keys()))
            else:
                # Select action with highest Q-value
                action_id = max(q_values.items(), key=lambda x: x[1])[0]
            
            self.logger.debug(f"Exploiting: selected best action {action_id}")
        
        return self.actions[action_id]
    
    async def learn_from_experience(
        self,
        state: State,
        action: Action,
        reward: float,
        next_state: Optional[State],
        done: bool = False
    ) -> None:
        """
        Learn from a single experience using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state (None if terminal)
            done: Whether episode is done
        """
        try:
            # Store experience
            experience = Experience(state, action, reward, next_state, done)
            self.experience_buffer.append(experience)
            self.stats["experiences"] += 1
            
            # Q-learning update
            state_key = self._state_to_key(state)
            action_key = action.id
            
            # Current Q-value
            current_q = self.q_table[state_key][action_key]
            
            # Calculate target Q-value
            if done or next_state is None:
                target_q = reward
            else:
                next_state_key = self._state_to_key(next_state)
                next_q_values = self.q_table[next_state_key]
                
                if next_q_values:
                    max_next_q = max(next_q_values.values())
                else:
                    max_next_q = 0.0
                
                target_q = reward + self.discount_factor * max_next_q
            
            # Update Q-value
            self.q_table[state_key][action_key] = current_q + self.learning_rate * (target_q - current_q)
            
            # Update statistics
            self.step_count += 1
            self.stats["total_reward"] += reward
            
            # Decay exploration rate
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                self.stats["exploration_rate"] = self.epsilon
            
            # Periodic updates
            if self.step_count % self.update_frequency == 0:
                await self._update_feature_normalizers()
            
            # Auto-save model
            if self.auto_save and self.step_count % self.save_frequency == 0:
                await self._save_model()
            
            self.logger.debug(f"Updated Q-value: {state_key}[{action_key}] = {self.q_table[state_key][action_key]:.4f}")
            
        except Exception as e:
            self.logger.error(f"Failed to learn from experience: {e}")
    
    async def batch_learn(self, batch_size: Optional[int] = None) -> None:
        """
        Learn from a batch of experiences (experience replay).
        
        Args:
            batch_size: Size of the batch to sample
        """
        batch_size = batch_size or self.batch_size
        
        if len(self.experience_buffer) < batch_size:
            return
        
        try:
            # Sample random batch
            batch = random.sample(list(self.experience_buffer), batch_size)
            
            # Learn from each experience in batch
            for experience in batch:
                await self.learn_from_experience(
                    experience.state,
                    experience.action,
                    experience.reward,
                    experience.next_state,
                    experience.done
                )
            
            self.logger.debug(f"Batch learning completed with {batch_size} experiences")
            
        except Exception as e:
            self.logger.error(f"Batch learning failed: {e}")
    
    async def end_episode(self, total_reward: float) -> None:
        """
        End an episode and update statistics.
        
        Args:
            total_reward: Total reward for the episode
        """
        self.stats["episodes"] += 1
        self.episode_rewards.append(total_reward)
        
        # Update average reward
        if self.episode_rewards:
            self.stats["average_reward"] = sum(self.episode_rewards) / len(self.episode_rewards)
        
        # Update Q-table size
        self.stats["q_table_size"] = sum(len(actions) for actions in self.q_table.values())
        
        self.logger.info(f"Episode {self.stats['episodes']} ended - Reward: {total_reward:.2f}, Avg: {self.stats['average_reward']:.2f}")
    
    async def get_q_values(self, state: State) -> Dict[str, float]:
        """
        Get Q-values for all actions in a given state.
        
        Args:
            state: State to get Q-values for
            
        Returns:
            Dictionary of action_id -> q_value
        """
        state_key = self._state_to_key(state)
        return dict(self.q_table[state_key])
    
    async def get_best_action(self, state: State) -> Tuple[Action, float]:
        """
        Get the best action and its Q-value for a given state.
        
        Args:
            state: State to evaluate
            
        Returns:
            Tuple of (best_action, q_value)
        """
        q_values = await self.get_q_values(state)
        
        if not q_values:
            # No Q-values, return random action
            action = random.choice(list(self.actions.values()))
            return action, 0.0
        
        best_action_id = max(q_values.items(), key=lambda x: x[1])[0]
        best_q_value = q_values[best_action_id]
        
        return self.actions[best_action_id], best_q_value
    
    async def evaluate_policy(self, num_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate the current policy without exploration.
        
        Args:
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Evaluation metrics
        """
        # This would require an environment to run episodes
        # For now, return current statistics
        return {
            "average_reward": self.stats["average_reward"],
            "total_episodes": self.stats["episodes"],
            "q_table_coverage": len(self.q_table),
            "exploration_rate": self.epsilon
        }
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get learning statistics."""
        return {
            **self.stats,
            "q_table_states": len(self.q_table),
            "experience_buffer_size": len(self.experience_buffer),
            "recent_rewards": list(self.episode_rewards)[-10:],  # Last 10 episodes
            "learning_parameters": {
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "epsilon": self.epsilon,
                "epsilon_decay": self.epsilon_decay
            }
        }
    
    def _state_to_key(self, state: State) -> str:
        """
        Convert a state to a string key for the Q-table.
        
        Args:
            state: State to convert
            
        Returns:
            String representation of the state
        """
        if not self.state_features:
            # Use all features if none specified
            features = state.features
        else:
            # Use only specified features
            features = {k: state.features.get(k, 0) for k in self.state_features}
        
        # Normalize features if normalizers are available
        normalized_features = {}
        for key, value in features.items():
            if key in self.feature_normalizers:
                min_val, max_val = self.feature_normalizers[key]
                if max_val > min_val:
                    normalized_value = (value - min_val) / (max_val - min_val)
                else:
                    normalized_value = 0.0
                normalized_features[key] = round(normalized_value, 3)
            else:
                normalized_features[key] = value
        
        # Create deterministic string representation
        sorted_items = sorted(normalized_features.items())
        return json.dumps(sorted_items, sort_keys=True)
    
    async def _initialize_default_actions(self) -> None:
        """Initialize default actions for the agent."""
        default_actions = [
            Action("explore", "Explore environment"),
            Action("wait", "Wait and observe"),
            Action("communicate", "Communicate with other agents"),
            Action("learn", "Focus on learning"),
            Action("execute", "Execute planned action")
        ]
        
        for action in default_actions:
            await self.add_action(action)
    
    async def _update_feature_normalizers(self) -> None:
        """Update feature normalizers based on observed states."""
        if not self.experience_buffer:
            return
        
        # Collect all feature values
        feature_values = defaultdict(list)
        
        for experience in self.experience_buffer:
            for key, value in experience.state.features.items():
                if isinstance(value, (int, float)):
                    feature_values[key].append(value)
        
        # Update normalizers
        for feature, values in feature_values.items():
            if values:
                min_val = min(values)
                max_val = max(values)
                self.feature_normalizers[feature] = (min_val, max_val)
    
    async def _save_model(self) -> None:
        """Save the Q-learning model to disk."""
        try:
            import os
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            
            model_data = {
                "q_table": dict(self.q_table),
                "actions": {aid: {
                    "id": action.id,
                    "name": action.name,
                    "parameters": action.parameters
                } for aid, action in self.actions.items()},
                "stats": self.stats,
                "parameters": {
                    "learning_rate": self.learning_rate,
                    "discount_factor": self.discount_factor,
                    "epsilon": self.epsilon,
                    "epsilon_decay": self.epsilon_decay,
                    "epsilon_min": self.epsilon_min
                },
                "feature_normalizers": self.feature_normalizers,
                "step_count": self.step_count,
                "episode_rewards": list(self.episode_rewards)
            }
            
            with open(self.model_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            self.logger.debug(f"Model saved to {self.model_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
    
    async def _load_model(self) -> None:
        """Load the Q-learning model from disk."""
        try:
            import os
            
            if not os.path.exists(self.model_path):
                self.logger.info("No existing model found, starting fresh")
                return
            
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Restore Q-table
            self.q_table = defaultdict(lambda: defaultdict(float))
            for state_key, actions in model_data.get("q_table", {}).items():
                for action_key, q_value in actions.items():
                    self.q_table[state_key][action_key] = q_value
            
            # Restore actions
            actions_data = model_data.get("actions", {})
            for action_id, action_info in actions_data.items():
                action = Action(
                    id=action_info["id"],
                    name=action_info["name"],
                    parameters=action_info.get("parameters", {})
                )
                self.actions[action_id] = action
            
            # Restore statistics
            self.stats.update(model_data.get("stats", {}))
            
            # Restore parameters
            params = model_data.get("parameters", {})
            self.learning_rate = params.get("learning_rate", self.learning_rate)
            self.discount_factor = params.get("discount_factor", self.discount_factor)
            self.epsilon = params.get("epsilon", self.epsilon)
            self.epsilon_decay = params.get("epsilon_decay", self.epsilon_decay)
            self.epsilon_min = params.get("epsilon_min", self.epsilon_min)
            
            # Restore other data
            self.feature_normalizers = model_data.get("feature_normalizers", {})
            self.step_count = model_data.get("step_count", 0)
            
            episode_rewards = model_data.get("episode_rewards", [])
            self.episode_rewards = deque(episode_rewards, maxlen=100)
            
            self.logger.info(f"Model loaded from {self.model_path}")
            
        except Exception as e:
            self.logger.warning(f"Failed to load model: {e}")
    
    async def reset_learning(self) -> None:
        """Reset the learning state (clear Q-table and statistics)."""
        self.q_table.clear()
        self.experience_buffer.clear()
        self.episode_rewards.clear()
        self.feature_normalizers.clear()
        
        self.epsilon = self.config.get("epsilon", 0.1)
        self.step_count = 0
        
        self.stats = {
            "episodes": 0,
            "total_reward": 0.0,
            "average_reward": 0.0,
            "exploration_rate": self.epsilon,
            "q_table_size": 0,
            "experiences": 0
        }
        
        self.logger.info("Learning state reset")
    
    async def export_policy(self) -> Dict[str, Any]:
        """
        Export the learned policy for use in other agents.
        
        Returns:
            Dictionary containing the policy
        """
        policy = {}
        
        for state_key, actions in self.q_table.items():
            if actions:
                best_action = max(actions.items(), key=lambda x: x[1])[0]
                policy[state_key] = {
                    "best_action": best_action,
                    "q_values": dict(actions)
                }
        
        return {
            "policy": policy,
            "actions": {aid: {
                "id": action.id,
                "name": action.name,
                "parameters": action.parameters
            } for aid, action in self.actions.items()},
            "feature_normalizers": self.feature_normalizers,
            "metadata": {
                "agent_id": self.agent_id,
                "episodes_trained": self.stats["episodes"],
                "average_reward": self.stats["average_reward"],
                "export_timestamp": datetime.now().isoformat()
            }
        }
    
    async def import_policy(self, policy_data: Dict[str, Any]) -> None:
        """
        Import a policy from another agent.
        
        Args:
            policy_data: Policy data to import
        """
        try:
            # Import Q-table
            policy = policy_data.get("policy", {})
            for state_key, state_data in policy.items():
                q_values = state_data.get("q_values", {})
                for action_key, q_value in q_values.items():
                    self.q_table[state_key][action_key] = q_value
            
            # Import actions
            actions_data = policy_data.get("actions", {})
            for action_id, action_info in actions_data.items():
                if action_id not in self.actions:
                    action = Action(
                        id=action_info["id"],
                        name=action_info["name"],
                        parameters=action_info.get("parameters", {})
                    )
                    self.actions[action_id] = action
            
            # Import feature normalizers
            imported_normalizers = policy_data.get("feature_normalizers", {})
            self.feature_normalizers.update(imported_normalizers)
            
            self.logger.info("Policy imported successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to import policy: {e}")
    
    async def shutdown(self) -> None:
        """Shutdown the Q-learning agent."""
        if self.auto_save:
            await self._save_model()
        
        self.logger.info("Q-Learning agent shutdown complete")