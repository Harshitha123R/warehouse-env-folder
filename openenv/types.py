"""Type definitions for OpenEnv Warehouse Environment."""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any
import numpy as np


@dataclass
class Order:
    """Customer order object."""
    order_id: int
    items_needed: List[float]  # Quantity of each item
    deadline_steps: int
    priority: float  # 0.0 to 1.0
    created_at: int  # Step when order arrived


@dataclass
class Action:
    """Agent action in warehouse environment."""
    fulfill_order_idx: int  # Index in pending orders (-1 for no fulfillment)
    restock_quantities: List[int]  # Restock qty for each item


@dataclass
class Observation:
    """Environment observation for agent."""
    inventory_levels: np.ndarray  # Normalized [0, 1]
    pending_orders: List[Order]
    warehouse_utilization: float
    current_step: int
    holding_cost_total: float
    steps_remaining: int


@dataclass
class RewardInfo:
    """Detailed reward signal breakdown."""
    order_fulfilled_bonus: float = 0.0
    late_order_penalty: float = 0.0
    missed_order_penalty: float = 0.0
    holding_cost_penalty: float = 0.0
    stockout_penalty: float = 0.0
    total_reward: float = 0.0

    def __post_init__(self):
        """Compute total reward."""
        self.total_reward = (
            self.order_fulfilled_bonus
            + self.late_order_penalty
            + self.missed_order_penalty
            + self.holding_cost_penalty
            + self.stockout_penalty
        )


@dataclass
class State:
    """Complete environment state."""
    observation: Observation
    reward_info: RewardInfo = field(default_factory=RewardInfo)
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "inventory_levels": self.observation.inventory_levels.tolist(),
            "pending_orders": [
                {
                    "order_id": o.order_id,
                    "items_needed": o.items_needed,
                    "deadline_steps": o.deadline_steps,
                    "priority": o.priority,
                    "created_at": o.created_at,
                }
                for o in self.observation.pending_orders
            ],
            "warehouse_utilization": self.observation.warehouse_utilization,
            "current_step": self.observation.current_step,
            "holding_cost_total": self.observation.holding_cost_total,
            "steps_remaining": self.observation.steps_remaining,
            "total_reward": self.reward_info.total_reward,
            "done": self.done,
        }
