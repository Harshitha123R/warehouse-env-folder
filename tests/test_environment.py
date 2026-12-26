"""Test suite for warehouse environment."""

from tasks.definitions import TASK_EASY, TaskDifficulty, TASKS
from graders.agent_grader import EasyTaskGrader
from openenv.types import Action, Order, Observation
from openenv import WarehouseEnvironment
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEnvironmentInitialization:
    """Test environment creation and initialization."""

    def test_easy_environment_creation(self):
        """Test creating easy environment."""
        env = WarehouseEnvironment(difficulty="easy")
        assert env.config["num_items"] == 3
        assert env.config["warehouse_capacity"] == 100
        assert env.step_count == 0

    def test_medium_environment_creation(self):
        """Test creating medium environment."""
        env = WarehouseEnvironment(difficulty="medium")
        assert env.config["num_items"] == 8
        assert env.config["warehouse_capacity"] == 250

    def test_hard_environment_creation(self):
        """Test creating hard environment."""
        env = WarehouseEnvironment(difficulty="hard")
        assert env.config["num_items"] == 15
        assert env.config["warehouse_capacity"] == 500

    def test_invalid_difficulty(self):
        """Test invalid difficulty raises error."""
        with pytest.raises(AssertionError):
            WarehouseEnvironment(difficulty="impossible")


class TestReset:
    """Test reset functionality."""

    def test_reset_returns_state(self):
        """Test reset returns proper state object."""
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()

        assert state is not None
        assert state.observation is not None
        assert state.done is False
        assert state.step_count == 0 or state.info["step"] == 0

    def test_reset_initializes_inventory(self):
        """Test reset initializes inventory correctly."""
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()

        inv = state.observation.inventory_levels
        assert len(inv) == 3
        assert np.all((inv >= 0) & (inv <= 1))

    def test_reset_reproducibility(self):
        """Test same seed produces same initial state."""
        env1 = WarehouseEnvironment(difficulty="easy", seed=42)
        env2 = WarehouseEnvironment(difficulty="easy", seed=42)

        state1 = env1.reset()
        state2 = env2.reset()

        assert np.allclose(
            state1.observation.inventory_levels,
            state2.observation.inventory_levels
        )


class TestStep:
    """Test step functionality."""

    def test_step_advances_time(self):
        """Test step increments step counter."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)

        assert state.info["step"] == 1
        assert env.step_count == 1

    def test_step_returns_state(self):
        """Test step returns complete state."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)

        assert hasattr(state, "observation")
        assert hasattr(state, "reward_info")
        assert hasattr(state, "done")
        assert hasattr(state, "info")

    def test_step_produces_reward(self):
        """Test step produces reward signal."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)

        assert isinstance(state.reward_info.total_reward, float)

    def test_step_terminates_at_max_steps(self):
        """Test episode terminates at max steps."""
        env = WarehouseEnvironment(difficulty="easy", max_steps=10)
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])

        for _ in range(9):
            state = env.step(action)
            assert not state.done

        state = env.step(action)
        assert state.done

    def test_reproducible_trajectories(self):
        """Test same seed produces same trajectory."""
        def rollout(env_):
            state = env_.reset()
            rewards = []
            for _ in range(10):
                action = Action(fulfill_order_idx=-1,
                                restock_quantities=[0, 0, 0])
                state = env_.step(action)
                rewards.append(state.reward_info.total_reward)
            return rewards

        env1 = WarehouseEnvironment(difficulty="easy", seed=42)
        env2 = WarehouseEnvironment(difficulty="easy", seed=42)

        rewards1 = rollout(env1)
        rewards2 = rollout(env2)

        assert np.allclose(rewards1, rewards2)


class TestObservation:
    """Test observation structure."""

    def test_observation_has_required_fields(self):
        """Test observation contains all required fields."""
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()
        obs = state.observation

        assert hasattr(obs, "inventory_levels")
        assert hasattr(obs, "pending_orders")
        assert hasattr(obs, "warehouse_utilization")
        assert hasattr(obs, "current_step")
        assert hasattr(obs, "holding_cost_total")
        assert hasattr(obs, "steps_remaining")

    def test_inventory_normalized(self):
        """Test inventory is normalized to [0, 1]."""
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()

        inv = state.observation.inventory_levels
        assert np.all(inv >= 0)
        assert np.all(inv <= 1)

    def test_warehouse_utilization(self):
        """Test warehouse utilization is valid."""
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()

        util = state.observation.warehouse_utilization
        assert 0 <= util <= 1


class TestRewardFunction:
    """Test reward calculation."""

    def test_reward_has_components(self):
        """Test reward info has all components."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)
        reward_info = state.reward_info

        assert hasattr(reward_info, "order_fulfilled_bonus")
        assert hasattr(reward_info, "late_order_penalty")
        assert hasattr(reward_info, "missed_order_penalty")
        assert hasattr(reward_info, "holding_cost_penalty")
        assert hasattr(reward_info, "stockout_penalty")
        assert hasattr(reward_info, "total_reward")

    def test_holding_cost_penalty(self):
        """Test holding cost produces negative rewards."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)

        # Holding cost should be negative
        assert state.reward_info.holding_cost_penalty <= 0

    def test_total_reward_calculation(self):
        """Test total reward sums components correctly."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)
        reward_info = state.reward_info

        expected_total = (
            reward_info.order_fulfilled_bonus
            + reward_info.late_order_penalty
            + reward_info.missed_order_penalty
            + reward_info.holding_cost_penalty
            + reward_info.stockout_penalty
        )

        assert np.isclose(reward_info.total_reward, expected_total)


class TestActionHandling:
    """Test action processing."""

    def test_valid_action_execution(self):
        """Test valid action executes without error."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(
            fulfill_order_idx=0,
            restock_quantities=[1, 1, 1]
        )

        state = env.step(action)
        assert not state.done or state.info["step"] >= env.max_steps

    def test_negative_fulfill_idx(self):
        """Test -1 fulfill index means no fulfillment."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()
        initial_fulfilled = env.orders_fulfilled

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        env.step(action)

        # Orders fulfilled shouldn't increase without attempting fulfillment
        assert env.orders_fulfilled == initial_fulfilled

    def test_inventory_bounds(self):
        """Test inventory respects warehouse capacity."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        # Try to restock excessively
        action = Action(
            fulfill_order_idx=-1,
            restock_quantities=[100, 100, 100]  # Way over capacity
        )
        env.step(action)

        # Total inventory should not exceed capacity
        total_inv = float(np.sum(env.inventory))
        assert total_inv <= env.config["warehouse_capacity"]


class TestStateMethod:
    """Test state() method without side effects."""

    def test_state_returns_observation(self):
        """Test state returns observation without modifying."""
        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        state1 = env.state()
        state2 = env.state()

        assert np.allclose(
            state1.observation.inventory_levels,
            state2.observation.inventory_levels
        )


class TestAgentGrader:
    """Test agent grading functionality."""

    def test_grader_initialization(self):
        """Test grader creates successfully."""
        grader = EasyTaskGrader(TASK_EASY)
        assert grader.task == TASK_EASY

    def test_grader_evaluates_agent(self):
        """Test grader can evaluate a simple agent."""
        env = WarehouseEnvironment(difficulty="easy")
        grader = EasyTaskGrader(TASK_EASY)

        def dummy_agent(obs):
            return Action(
                fulfill_order_idx=-1,
                restock_quantities=[0, 0, 0]
            )

        results = grader.grade(dummy_agent, env, num_episodes=2)

        assert "score" in results
        assert "avg_reward" in results
        assert "fulfillment_rate" in results

    def test_grader_score_in_range(self):
        """Test grader produces score in [0, 1]."""
        env = WarehouseEnvironment(difficulty="easy")
        grader = EasyTaskGrader(TASK_EASY)

        def dummy_agent(obs):
            return Action(
                fulfill_order_idx=-1,
                restock_quantities=[0, 0, 0]
            )

        results = grader.grade(dummy_agent, env, num_episodes=2)

        assert 0.0 <= results["score"] <= 1.0


class TestTaskDefinitions:
    """Test task definitions."""

    def test_all_difficulties_have_tasks(self):
        """Test all difficulty levels have task definitions."""
        for difficulty in [TaskDifficulty.EASY, TaskDifficulty.MEDIUM, TaskDifficulty.HARD]:
            assert difficulty in TASKS
            assert TASKS[difficulty] is not None

    def test_task_has_success_criteria(self):
        """Test tasks have success criteria."""
        for task in TASKS.values():
            assert "fulfillment_rate" in task.success_criteria
            assert "on_time_rate" in task.success_criteria


def test_full_episode():
    """Integration test: full episode with random agent."""
    env = WarehouseEnvironment(difficulty="easy", max_steps=50)
    state = env.reset()

    total_reward = 0
    for step in range(50):
        # Random action
        action = Action(
            fulfill_order_idx=np.random.randint(-1, 3),
            restock_quantities=[np.random.randint(0, 3) for _ in range(3)]
        )

        state = env.step(action)
        total_reward += state.reward_info.total_reward

        if state.done:
            break

    # Should have accumulated some reward
    assert isinstance(total_reward, (int, float))
    print(f"\nFull episode total reward: {total_reward}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
