"""Core warehouse environment implementation."""

import numpy as np
from typing import Tuple, Optional, List, Dict, Any
import random

from .types import Order, Action, Observation, RewardInfo, State


class WarehouseEnvironment:
    """
    OpenEnv Warehouse Order Fulfillment Environment.

    A realistic simulation where an agent manages warehouse inventory,
    fulfills customer orders, and balances operational costs.
    """

    # Difficulty configurations
    CONFIGS = {
        "easy": {
            "num_items": 3,
            "max_inventory_per_item": 50,
            "warehouse_capacity": 100,
            "initial_inventory": 30,
            "avg_order_arrival_rate": 2,
            "order_size_range": (1, 3),
            "restock_cost_per_unit": 2.0,
            "holding_cost_per_unit": 0.1,
            "max_restock_per_step": 15,
        },
        "medium": {
            "num_items": 8,
            "max_inventory_per_item": 100,
            "warehouse_capacity": 250,
            "initial_inventory": 60,
            "avg_order_arrival_rate": 4,
            "order_size_range": (1, 5),
            "restock_cost_per_unit": 2.0,
            "holding_cost_per_unit": 0.1,
            "max_restock_per_step": 30,
        },
        "hard": {
            "num_items": 15,
            "max_inventory_per_item": 150,
            "warehouse_capacity": 500,
            "initial_inventory": 80,
            "avg_order_arrival_rate": 6,
            "order_size_range": (1, 8),
            "restock_cost_per_unit": 2.0,
            "holding_cost_per_unit": 0.1,
            "max_restock_per_step": 50,
        },
    }

    def __init__(
        self,
        difficulty: str = "easy",
        max_steps: int = 1000,
        seed: Optional[int] = None,
    ):
        """
        Initialize warehouse environment.

        Args:
            difficulty: "easy", "medium", or "hard"
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        assert difficulty in self.CONFIGS, f"Unknown difficulty: {difficulty}"
        self.difficulty = difficulty
        self.config = self.CONFIGS[difficulty]
        self.max_steps = max_steps
        self.seed_value = seed

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Initialize state variables
        self.step_count = 0
        self.inventory = np.zeros(self.config["num_items"])
        self.pending_orders: List[Order] = []
        self.holding_cost_accumulated = 0.0
        self.restock_cost_accumulated = 0.0
        self.orders_fulfilled = 0
        self.orders_missed = 0
        self.next_order_id = 0

        # Reset to initialize
        self.reset()

    def reset(self) -> State:
        """
        Reset environment to initial state.

        Returns:
            Initial state observation
        """
        self.step_count = 0
        self.inventory = np.full(
            self.config["num_items"],
            self.config["initial_inventory"],
            dtype=np.float32
        )
        self.pending_orders = []
        self.holding_cost_accumulated = 0.0
        self.restock_cost_accumulated = 0.0
        self.orders_fulfilled = 0
        self.orders_missed = 0
        self.next_order_id = 0

        # Generate initial orders
        for _ in range(random.randint(1, 3)):
            self._generate_new_order()

        observation = self._get_observation()
        reward_info = RewardInfo()

        return State(
            observation=observation,
            reward_info=reward_info,
            done=False,
            info={
                "difficulty": self.difficulty,
                "step": 0,
            }
        )

    def step(self, action: Action) -> State:
        """
        Execute one step of environment.

        Args:
            action: Agent action containing fulfillment and restock decisions

        Returns:
            New state with reward and termination flag
        """
        self.step_count += 1
        reward_info = RewardInfo()

        # Process fulfillment action
        if 0 <= action.fulfill_order_idx < len(self.pending_orders):
            order = self.pending_orders[action.fulfill_order_idx]
            fulfilled = self._try_fulfill_order(order, reward_info)
            if fulfilled:
                self.pending_orders.pop(action.fulfill_order_idx)

        # Process restocking action
        self._process_restocking(action.restock_quantities, reward_info)

        # Check for late/missed orders
        self._process_order_deadlines(reward_info)

        # Apply holding costs
        self._apply_holding_costs(reward_info)

        # Generate new orders
        self._generate_orders_stochastically()

        # Check termination
        done = self.step_count >= self.max_steps

        observation = self._get_observation()

        return State(
            observation=observation,
            reward_info=reward_info,
            done=done,
            info={
                "difficulty": self.difficulty,
                "step": self.step_count,
                "orders_fulfilled": self.orders_fulfilled,
                "orders_missed": self.orders_missed,
                "inventory_total": float(np.sum(self.inventory)),
            }
        )

    def state(self) -> State:
        """
        Get current state without advancing time.

        Returns:
            Current state observation
        """
        observation = self._get_observation()
        reward_info = RewardInfo()
        done = self.step_count >= self.max_steps

        return State(
            observation=observation,
            reward_info=reward_info,
            done=done,
            info={
                "difficulty": self.difficulty,
                "step": self.step_count,
            }
        )

    def _get_observation(self) -> Observation:
        """Construct current observation."""
        total_inventory = float(np.sum(self.inventory))
        capacity = self.config["warehouse_capacity"]
        utilization = min(1.0, total_inventory / capacity)

        # Normalize inventory to [0, 1]
        max_per_item = self.config["max_inventory_per_item"]
        inventory_normalized = np.clip(
            self.inventory / max_per_item,
            0.0,
            1.0
        ).astype(np.float32)

        return Observation(
            inventory_levels=inventory_normalized,
            pending_orders=self.pending_orders.copy(),
            warehouse_utilization=utilization,
            current_step=self.step_count,
            holding_cost_total=self.holding_cost_accumulated,
            steps_remaining=self.max_steps - self.step_count,
        )

    def _try_fulfill_order(self, order: Order, reward_info: RewardInfo) -> bool:
        """
        Attempt to fulfill an order if inventory allows.

        Returns:
            True if order was fulfilled, False otherwise
        """
        # Check if we have sufficient inventory
        items_needed = np.array(order.items_needed)
        if np.all(self.inventory >= items_needed):
            # Fulfill order
            self.inventory -= items_needed
            self.orders_fulfilled += 1
            reward_info.order_fulfilled_bonus = 10.0
            return True
        return False

    def _process_restocking(self, quantities: List[int], reward_info: RewardInfo):
        """Process restocking action."""
        quantities = np.array(quantities[:self.config["num_items"]])
        quantities = np.clip(quantities, 0, 5)  # Cap at 5 units per item

        # Check warehouse capacity
        total_current = np.sum(self.inventory)
        total_restock = np.sum(quantities)

        if total_current + total_restock <= self.config["warehouse_capacity"]:
            self.inventory += quantities.astype(np.float32)
            restock_cost = (
                float(np.sum(quantities))
                * self.config["restock_cost_per_unit"]
            )
            self.restock_cost_accumulated += restock_cost

    def _process_order_deadlines(self, reward_info: RewardInfo):
        """Check for late/missed orders and apply penalties."""
        remaining_orders = []

        for order in self.pending_orders:
            steps_since_creation = self.step_count - order.created_at
            time_until_deadline = order.deadline_steps - steps_since_creation

            if time_until_deadline < 0:
                # Order missed deadline
                self.orders_missed += 1
                reward_info.missed_order_penalty -= 15.0
            elif time_until_deadline < 2:
                # Order is late (within 2 steps of deadline)
                reward_info.late_order_penalty -= 5.0 * order.priority
                remaining_orders.append(order)
            else:
                remaining_orders.append(order)

        self.pending_orders = remaining_orders

    def _apply_holding_costs(self, reward_info: RewardInfo):
        """Apply per-step holding costs for inventory."""
        total_inventory = float(np.sum(self.inventory))
        holding_cost = total_inventory * self.config["holding_cost_per_unit"]
        self.holding_cost_accumulated += holding_cost
        reward_info.holding_cost_penalty = -holding_cost

        # Stockout penalty
        num_empty = int(np.sum(self.inventory == 0))
        if num_empty > 0:
            reward_info.stockout_penalty = -2.0 * num_empty

    def _generate_orders_stochastically(self):
        """Generate new orders stochastically."""
        # Poisson-distributed number of new orders
        num_new = np.random.poisson(self.config["avg_order_arrival_rate"])
        for _ in range(num_new):
            self._generate_new_order()

    def _generate_new_order(self):
        """Generate a single new order."""
        order_size = random.randint(*self.config["order_size_range"])
        items = []
        for _ in range(self.config["num_items"]):
            if random.random() < (order_size / self.config["num_items"]):
                items.append(random.randint(1, 3))
            else:
                items.append(0)

        # Ensure order has at least one item
        if sum(items) == 0:
            idx = random.randint(0, len(items) - 1)
            items[idx] = random.randint(1, 3)

        deadline = random.randint(5, 50)
        priority = random.random()

        order = Order(
            order_id=self.next_order_id,
            items_needed=items,
            deadline_steps=deadline,
            priority=priority,
            created_at=self.step_count,
        )
        self.pending_orders.append(order)
        self.next_order_id += 1
