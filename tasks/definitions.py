"""Task definitions for the warehouse environment."""

from dataclasses import dataclass
from typing import Dict, Any
from enum import Enum


class TaskDifficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class TaskDefinition:
    """Task definition with success criteria."""
    name: str
    difficulty: TaskDifficulty
    description: str
    success_criteria: Dict[str, Any]
    evaluation_metrics: list
    target_reward: float


TASK_EASY = TaskDefinition(
    name="Basic Order Fulfillment",
    difficulty=TaskDifficulty.EASY,
    description="""
    Easy task: 3 item types, small warehouse (100 capacity).
    Agent must fulfill customer orders while managing limited inventory.
    Lower order frequency and longer deadlines.
    
    Success: Fulfill ≥75% of orders, maintain low holding costs.
    """,
    success_criteria={
        "fulfillment_rate": 0.75,  # Fulfill at least 75% of orders
        "on_time_rate": 0.80,      # Meet 80% of deadlines
        "max_holding_cost": 5.0,   # Keep holding cost reasonable
    },
    evaluation_metrics=[
        "total_orders_fulfilled",
        "fulfillment_rate",
        "on_time_delivery_rate",
        "average_holding_cost",
        "cumulative_reward",
    ],
    target_reward=500.0,  # Expected score for good agent
)


TASK_MEDIUM = TaskDefinition(
    name="Complex Inventory Management",
    difficulty=TaskDifficulty.MEDIUM,
    description="""
    Medium task: 8 item types, medium warehouse (250 capacity).
    Agent must handle diverse orders with varying deadlines and priorities.
    Moderate order frequency requires better prediction and allocation.
    
    Success: Fulfill ≥80% of orders, minimize both stockouts and excess inventory.
    """,
    success_criteria={
        "fulfillment_rate": 0.80,
        "on_time_rate": 0.85,
        "stockout_frequency": 0.15,  # Tolerate only 15% stockouts
        "max_holding_cost": 15.0,
    },
    evaluation_metrics=[
        "total_orders_fulfilled",
        "fulfillment_rate",
        "on_time_delivery_rate",
        "stockout_frequency",
        "average_holding_cost",
        "cumulative_reward",
    ],
    target_reward=800.0,
)


TASK_HARD = TaskDefinition(
    name="Large-Scale Warehouse Operations",
    difficulty=TaskDifficulty.HARD,
    description="""
    Hard task: 15 item types, large warehouse (500 capacity).
    High-frequency orders with varied priorities and tight deadlines.
    Agent must optimize complex trade-offs between fulfillment,
    timeliness, and operational costs at scale.
    
    Success: Fulfill ≥85% of orders, meet tight constraints on all metrics.
    """,
    success_criteria={
        "fulfillment_rate": 0.85,
        "on_time_rate": 0.90,
        "stockout_frequency": 0.10,
        "max_holding_cost": 30.0,
        "inventory_turnover": 0.75,  # Should turn over faster
    },
    evaluation_metrics=[
        "total_orders_fulfilled",
        "fulfillment_rate",
        "on_time_delivery_rate",
        "stockout_frequency",
        "average_holding_cost",
        "inventory_turnover_rate",
        "cumulative_reward",
        "operation_efficiency_score",
    ],
    target_reward=1200.0,
)


TASKS = {
    TaskDifficulty.EASY: TASK_EASY,
    TaskDifficulty.MEDIUM: TASK_MEDIUM,
    TaskDifficulty.HARD: TASK_HARD,
}
