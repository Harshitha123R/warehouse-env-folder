"""Agent graders for evaluating policy performance."""

import numpy as np
from typing import Dict, Any, List, Tuple
from collections import defaultdict

from openenv.environment import WarehouseEnvironment
from openenv.types import Action


class AgentGrader:
    """Base grader for evaluating agent performance."""

    def __init__(self, task_definition):
        self.task = task_definition
        self.metrics = defaultdict(list)

    def grade(
        self,
        agent_policy,
        env: WarehouseEnvironment,
        num_episodes: int = 5,
        max_steps: int = 1000,
    ) -> Dict[str, Any]:
        """
        Evaluate agent policy over multiple episodes.

        Args:
            agent_policy: Function that takes observation and returns action
            env: Environment instance
            num_episodes: Number of evaluation episodes
            max_steps: Max steps per episode

        Returns:
            Dictionary with metrics and overall score (0.0-1.0)
        """
        episode_rewards = []
        episode_metrics = []

        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0.0
            episode_data = {
                "orders_fulfilled": 0,
                "orders_missed": 0,
                "total_orders": 0,
                "on_time_count": 0,
                "stockout_steps": 0,
                "holding_costs": 0.0,
            }

            for step in range(max_steps):
                if state.done:
                    break

                # Get agent action
                action = agent_policy(state.observation)

                # Step environment
                state = env.step(action)
                episode_reward += state.reward_info.total_reward

                # Track metrics
                episode_data["orders_fulfilled"] = env.orders_fulfilled
                episode_data["orders_missed"] = env.orders_missed
                episode_data["total_orders"] = (
                    env.orders_fulfilled + env.orders_missed
                )
                episode_data["holding_costs"] += abs(
                    state.reward_info.holding_cost_penalty
                )
                episode_data["stockout_steps"] += (
                    1 if state.reward_info.stockout_penalty < 0 else 0
                )

            episode_rewards.append(episode_reward)
            episode_metrics.append(episode_data)

        # Compute aggregate metrics
        result = self._compute_metrics(episode_rewards, episode_metrics)
        return result

    def _compute_metrics(
        self,
        rewards: List[float],
        episode_metrics: List[Dict],
    ) -> Dict[str, Any]:
        """Compute evaluation metrics and overall score."""
        avg_reward = np.mean(rewards)

        total_fulfilled = sum(m["orders_fulfilled"] for m in episode_metrics)
        total_missed = sum(m["orders_missed"] for m in episode_metrics)
        total_orders = total_fulfilled + total_missed

        fulfillment_rate = (
            total_fulfilled / total_orders if total_orders > 0 else 0.0
        )

        avg_holding_cost = np.mean([
            m["holding_costs"] for m in episode_metrics
        ])

        stockout_frequency = np.mean([
            m["stockout_steps"] / 1000 for m in episode_metrics
        ])

        # Compute normalized score (0.0-1.0)
        score = self._compute_score(
            fulfillment_rate=fulfillment_rate,
            avg_reward=avg_reward,
            holding_cost=avg_holding_cost,
            stockout_freq=stockout_frequency,
        )

        return {
            "avg_reward": float(avg_reward),
            "std_reward": float(np.std(rewards)),
            "fulfillment_rate": float(fulfillment_rate),
            "total_orders_fulfilled": int(total_fulfilled),
            "total_orders_missed": int(total_missed),
            "avg_holding_cost": float(avg_holding_cost),
            "stockout_frequency": float(stockout_frequency),
            "score": score,
            "num_episodes": len(rewards),
        }

    def _compute_score(
        self,
        fulfillment_rate: float,
        avg_reward: float,
        holding_cost: float,
        stockout_freq: float,
    ) -> float:
        """
        Compute normalized score (0.0-1.0).

        Based on task success criteria.
        """
        # Weight different components
        weights = {
            "fulfillment": 0.5,
            "efficiency": 0.3,
            "stability": 0.2,
        }

        # Fulfillment component (0.0-1.0)
        target_fulfillment = self.task.success_criteria["fulfillment_rate"]
        fulfillment_score = min(1.0, fulfillment_rate / target_fulfillment)

        # Efficiency component (based on holding costs)
        max_holding_cost = self.task.success_criteria.get(
            "max_holding_cost", 50.0
        )
        efficiency_score = max(0.0, 1.0 - (holding_cost / max_holding_cost))

        # Stability component (low stockouts)
        target_stockout = self.task.success_criteria.get(
            "stockout_frequency", 0.2)
        stability_score = max(0.0, 1.0 - (stockout_freq / target_stockout))

        overall_score = (
            weights["fulfillment"] * fulfillment_score
            + weights["efficiency"] * efficiency_score
            + weights["stability"] * stability_score
        )

        return min(1.0, max(0.0, overall_score))


class EasyTaskGrader(AgentGrader):
    """Grader for easy difficulty task."""
    pass


class MediumTaskGrader(AgentGrader):
    """Grader for medium difficulty task."""
    pass


class HardTaskGrader(AgentGrader):
    """Grader for hard difficulty task."""
    pass
