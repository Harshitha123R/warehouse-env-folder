"""Baseline inference script with agent policies."""

from openenv.environment import WarehouseEnvironment
from openenv.types import Action, Observation
from tasks.definitions import TaskDifficulty, TASKS
from graders.agent_grader import (
    EasyTaskGrader,
    MediumTaskGrader,
    HardTaskGrader,
)
import sys
import numpy as np
from typing import Callable, List
import json
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class BaselineAgents:
    """Collection of baseline agent policies."""

    @staticmethod
    def random_agent(observation: Observation) -> Action:
        """Random action policy (baseline)."""
        num_items = len(observation.inventory_levels)
        num_orders = len(observation.pending_orders)

        fulfill_idx = -1
        if num_orders > 0:
            fulfill_idx = np.random.randint(0, num_orders)

        restock_quantities = [
            np.random.randint(0, 6) for _ in range(num_items)
        ]

        return Action(
            fulfill_order_idx=fulfill_idx,
            restock_quantities=restock_quantities,
        )

    @staticmethod
    def greedy_fulfillment_agent(observation: Observation) -> Action:
        """
        Greedy policy: prioritize fulfilling high-priority orders.
        """
        num_items = len(observation.inventory_levels)
        inventory = observation.inventory_levels * 100  # Denormalize

        fulfill_idx = -1
        best_priority = -1

        # Find highest priority fulfillable order
        for idx, order in enumerate(observation.pending_orders):
            total_needed = sum(order.items_needed)

            # Check if we can fulfill
            can_fulfill = True
            for item_qty in order.items_needed:
                if item_qty > 0:
                    # Rough check (normalized)
                    if observation.inventory_levels[0] < 0.3:
                        can_fulfill = False
                        break

            if can_fulfill and order.priority > best_priority:
                best_priority = order.priority
                fulfill_idx = idx

        # Simple restocking: maintain moderate inventory
        restock_quantities = []
        for inv_level in observation.inventory_levels:
            if inv_level < 0.5:
                restock_quantities.append(3)
            else:
                restock_quantities.append(0)

        return Action(
            fulfill_order_idx=fulfill_idx,
            restock_quantities=restock_quantities,
        )

    @staticmethod
    def deadline_aware_agent(observation: Observation) -> Action:
        """
        Deadline-aware policy: prioritize orders with tight deadlines.
        """
        num_items = len(observation.inventory_levels)

        fulfill_idx = -1
        best_urgency = -1

        # Find most urgent order
        for idx, order in enumerate(observation.pending_orders):
            urgency = 1.0 / max(1, order.deadline_steps)
            if urgency * order.priority > best_urgency:
                best_urgency = urgency * order.priority
                fulfill_idx = idx

        # Adaptive restocking based on holding cost
        restock_quantities = []
        current_utilization = observation.warehouse_utilization

        for inv_level in observation.inventory_levels:
            if current_utilization > 0.8:
                # Warehouse nearly full, minimal restocking
                restock_quantities.append(0)
            elif inv_level < 0.4:
                # Low inventory, restock aggressively
                restock_quantities.append(4)
            elif inv_level < 0.6:
                # Moderate restocking
                restock_quantities.append(2)
            else:
                restock_quantities.append(0)

        return Action(
            fulfill_order_idx=fulfill_idx,
            restock_quantities=restock_quantities,
        )


def run_baseline_evaluation(difficulty: str, agent_name: str, seed: int = 42):
    """
    Run baseline evaluation for a specific difficulty and agent.

    Returns:
        Dictionary with evaluation results
    """
    # Select agent
    agents = {
        "random": BaselineAgents.random_agent,
        "greedy": BaselineAgents.greedy_fulfillment_agent,
        "deadline": BaselineAgents.deadline_aware_agent,
    }

    agent = agents.get(agent_name)
    if agent is None:
        raise ValueError(f"Unknown agent: {agent_name}")

    # Create environment
    env = WarehouseEnvironment(
        difficulty=difficulty, seed=seed, max_steps=1000)

    # Select grader based on difficulty
    graders = {
        "easy": EasyTaskGrader,
        "medium": MediumTaskGrader,
        "hard": HardTaskGrader,
    }

    grader_class = graders[difficulty]
    task_def = TASKS[TaskDifficulty(difficulty)]
    grader = grader_class(task_def)

    # Run evaluation
    print(f"\nEvaluating {agent_name} agent on {difficulty} task...")
    results = grader.grade(
        agent_policy=agent,
        env=env,
        num_episodes=5,
        max_steps=1000,
    )

    return {
        "agent": agent_name,
        "difficulty": difficulty,
        "task": task_def.name,
        **results,
    }


def main():
    """Main baseline evaluation."""
    print("=" * 80)
    print("WAREHOUSE ORDER FULFILLMENT - BASELINE EVALUATION")
    print("=" * 80)

    all_results = []

    difficulties = ["easy", "medium", "hard"]
    agents_to_test = ["random", "greedy", "deadline"]

    for difficulty in difficulties:
        print(f"\n\n{'=' * 80}")
        print(f"DIFFICULTY: {difficulty.upper()}")
        print(f"{'=' * 80}")

        for agent_name in agents_to_test:
            result = run_baseline_evaluation(difficulty, agent_name, seed=42)
            all_results.append(result)

            # Print results
            print(f"\n  Agent: {agent_name}")
            print(f"  ├─ Score: {result['score']:.3f}")
            print(f"  ├─ Avg Reward: {result['avg_reward']:.1f}")
            print(f"  ├─ Fulfillment Rate: {result['fulfillment_rate']:.1%}")
            print(f"  ├─ Orders Fulfilled: {result['total_orders_fulfilled']}")
            print(f"  ├─ Stock Outages: {result['stockout_frequency']:.1%}")
            print(f"  └─ Avg Holding Cost: ${result['avg_holding_cost']:.2f}")

    # Summary and save results
    print(f"\n\n{'=' * 80}")
    print("SUMMARY TABLE")
    print(f"{'=' * 80}")

    # Create summary by difficulty
    for difficulty in difficulties:
        difficulty_results = [
            r for r in all_results if r["difficulty"] == difficulty]
        print(f"\n{difficulty.upper()}:")
        for result in difficulty_results:
            print(
                f"  {result['agent']:12s} - Score: {result['score']:.3f}, "
                f"Reward: {result['avg_reward']:7.1f}, "
                f"Fulfillment: {result['fulfillment_rate']:5.1%}"
            )

    # Save results to JSON
    output_file = Path(__file__).parent / "baseline_results.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nResults saved to: {output_file}")

    return all_results


if __name__ == "__main__":
    results = main()
