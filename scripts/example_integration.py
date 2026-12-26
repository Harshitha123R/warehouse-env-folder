"""Example script showing how to integrate with custom RL agent."""

from openenv import WarehouseEnvironment
from openenv.types import Action, Observation
from graders.agent_grader import MediumTaskGrader
from tasks.definitions import TASK_MEDIUM
import sys
from pathlib import Path
import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class SimpleRLAgent:
    """
    Example RL agent using basic decision rules.

    In practice, replace this with your trained policy:
    - PPO, DQN, A3C, or other RL algorithms
    - Loaded from checkpoint or trained model
    """

    def __init__(self, num_items: int):
        """Initialize agent."""
        self.num_items = num_items

    def decide(self, observation: Observation) -> Action:
        """
        Make decision based on observation.

        A real RL agent would:
        1. Pass observation through neural network
        2. Get action probabilities or Q-values
        3. Sample or take max
        """
        # Example: prioritize urgent orders and maintain inventory threshold

        inventory = observation.inventory_levels
        orders = observation.pending_orders
        utilization = observation.warehouse_utilization

        # Decision 1: Which order to fulfill?
        fulfill_idx = -1
        max_urgency = -1

        for idx, order in enumerate(orders):
            # Urgency score: deadline + priority
            urgency = (1.0 / max(1, order.deadline_steps)) * order.priority
            if urgency > max_urgency:
                max_urgency = urgency
                fulfill_idx = idx

        # Decision 2: Restocking strategy
        restock_quantities = []
        for inv_level in inventory:
            if inv_level < 0.3:
                # Low inventory - need to restock
                if utilization < 0.7:  # Only if room in warehouse
                    restock_quantities.append(4)
                else:
                    restock_quantities.append(1)
            elif inv_level < 0.5:
                restock_quantities.append(2)
            else:
                restock_quantities.append(0)

        return Action(
            fulfill_order_idx=fulfill_idx,
            restock_quantities=restock_quantities,
        )


def example_usage():
    """Example of using the environment and evaluating an agent."""

    print("=" * 80)
    print("Example: Integrating Custom RL Agent")
    print("=" * 80)

    # Create environment
    env = WarehouseEnvironment(difficulty="medium", seed=42, max_steps=500)

    # Initialize agent
    agent = SimpleRLAgent(num_items=env.config["num_items"])

    # Function to wrap agent for grader
    def agent_policy(observation: Observation) -> Action:
        return agent.decide(observation)

    # Evaluate agent
    grader = MediumTaskGrader(TASK_MEDIUM)
    results = grader.grade(
        agent_policy=agent_policy,
        env=env,
        num_episodes=3,
        max_steps=500,
    )

    # Print results
    print(f"\nAgent Performance (Medium Difficulty):")
    print(f"  Overall Score: {results['score']:.1%}")
    print(f"  Average Reward: {results['avg_reward']:.1f}")
    print(f"  Fulfillment Rate: {results['fulfillment_rate']:.1%}")
    print(f"  Orders Fulfilled: {results['total_orders_fulfilled']}")
    print(f"  Stockout Frequency: {results['stockout_frequency']:.1%}")
    print(f"  Avg Holding Cost: ${results['avg_holding_cost']:.2f}")

    print(f"\nSuccess Criteria:")
    print(
        f"  Target Fulfillment: {TASK_MEDIUM.success_criteria['fulfillment_rate']:.0%}")
    print(
        f"  Target On-Time: {TASK_MEDIUM.success_criteria['on_time_rate']:.0%}")

    if results['score'] >= 0.7:
        print(f"\n✓ Agent successfully solves the task!")
    else:
        print(f"\n✗ Agent needs improvement. Focus on:")
        if results['fulfillment_rate'] < TASK_MEDIUM.success_criteria['fulfillment_rate']:
            print(
                f"  - Fulfillment rate is too low ({results['fulfillment_rate']:.1%})")
        if results['stockout_frequency'] > TASK_MEDIUM.success_criteria.get('stockout_frequency', 0.2):
            print(
                f"  - Too many stockouts ({results['stockout_frequency']:.1%})")


def example_step_by_step():
    """Example of manual step-by-step interaction."""

    print("\n" + "=" * 80)
    print("Example: Step-by-Step Environment Interaction")
    print("=" * 80)

    # Create environment
    env = WarehouseEnvironment(difficulty="easy", max_steps=20)

    # Reset
    state = env.reset()
    print(f"\nInitial State:")
    print(f"  Inventory: {state.observation.inventory_levels}")
    print(f"  Pending Orders: {len(state.observation.pending_orders)}")
    print(
        f"  Warehouse Utilization: {state.observation.warehouse_utilization:.1%}")

    total_reward = 0

    # Simulate 5 steps
    for step in range(5):
        # Create action
        action = Action(
            fulfill_order_idx=0 if state.observation.pending_orders else -1,
            restock_quantities=[1, 1, 1]
        )

        # Step environment
        state = env.step(action)
        total_reward += state.reward_info.total_reward

        print(f"\nStep {step + 1}:")
        print(
            f"  Action: Fulfill order {action.fulfill_order_idx}, Restock {action.restock_quantities}")
        print(f"  Reward: {state.reward_info.total_reward:.1f}")
        print(f"  Inventory: {state.observation.inventory_levels}")
        print(f"  Pending Orders: {len(state.observation.pending_orders)}")
        print(f"  Done: {state.done}")

    print(f"\nTotal Reward over 5 steps: {total_reward:.1f}")


if __name__ == "__main__":
    # Run examples
    example_usage()
    example_step_by_step()

    print("\n" + "=" * 80)
    print("Examples completed! Check baseline_inference.py for full evaluation.")
    print("=" * 80)
