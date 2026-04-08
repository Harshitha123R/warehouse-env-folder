#!/usr/bin/env python
"""
Verification script - Checks that all components work correctly.
Run this to ensure the environment is properly set up.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def check_imports():
    """Verify all imports work."""
    print("✓ Checking imports...")
    try:
        from openenv import WarehouseEnvironment, State, Action
        from tasks.definitions import TASKS
        from graders.agent_grader import EasyTaskGrader
        print("  ✓ All core imports successful")
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def check_environment_creation():
    """Verify environment can be created."""
    print("✓ Checking environment creation...")
    try:
        from openenv import WarehouseEnvironment

        for difficulty in ["easy", "medium", "hard"]:
            env = WarehouseEnvironment(difficulty=difficulty, seed=42)
            print(
                f"  ✓ Created {difficulty} environment (capacity: {env.config['warehouse_capacity']})")
        return True
    except Exception as e:
        print(f"  ✗ Environment creation failed: {e}")
        return False


def check_reset():
    """Verify reset works."""
    print("✓ Checking reset...")
    try:
        from openenv import WarehouseEnvironment
        env = WarehouseEnvironment(difficulty="easy")
        state = env.reset()
        print(f"  ✓ Reset successful")
        print(
            f"    - Inventory shape: {state.observation.inventory_levels.shape}")
        print(f"    - Pending orders: {len(state.observation.pending_orders)}")
        return True
    except Exception as e:
        print(f"  ✗ Reset failed: {e}")
        return False


def check_step():
    """Verify step works."""
    print("✓ Checking step...")
    try:
        from openenv import WarehouseEnvironment
        from openenv.types import Action

        env = WarehouseEnvironment(difficulty="easy")
        env.reset()

        action = Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])
        state = env.step(action)

        print(f"  ✓ Step successful")
        print(f"    - Reward: {state.reward_info.total_reward}")
        print(f"    - Done: {state.done}")
        return True
    except Exception as e:
        print(f"  ✗ Step failed: {e}")
        return False


def check_reproducibility():
    """Verify reproducibility with seeds."""
    print("✓ Checking reproducibility...")
    try:
        from openenv import WarehouseEnvironment
        import numpy as np

        env1 = WarehouseEnvironment(difficulty="easy", seed=42)
        env2 = WarehouseEnvironment(difficulty="easy", seed=42)

        state1 = env1.reset()
        state2 = env2.reset()

        if np.allclose(state1.observation.inventory_levels, state2.observation.inventory_levels):
            print(f"  ✓ Reproducibility verified (same seed produces identical state)")
            return True
        else:
            print(f"  ✗ Reproducibility failed (different states with same seed)")
            return False
    except Exception as e:
        print(f"  ✗ Reproducibility check failed: {e}")
        return False


def check_grading():
    """Verify grading works."""
    print("✓ Checking grading...")
    try:
        from openenv import WarehouseEnvironment
        from openenv.types import Action
        from graders.agent_grader import EasyTaskGrader
        from tasks.definitions import TASK_EASY

        env = WarehouseEnvironment(difficulty="easy")
        grader = EasyTaskGrader(TASK_EASY)

        def dummy_agent(obs):
            return Action(fulfill_order_idx=-1, restock_quantities=[0, 0, 0])

        results = grader.grade(dummy_agent, env, num_episodes=1)

        print(f"  ✓ Grading successful")
        print(f"    - Score: {results['score']:.1%}")
        print(f"    - Fulfillment: {results['fulfillment_rate']:.1%}")
        return True
    except Exception as e:
        print(f"  ✗ Grading check failed: {e}")
        return False


def check_files():
    """Verify all required files exist."""
    print("✓ Checking required files...")

    required_files = [
        "openenv/__init__.py",
        "openenv/environment.py",
        "openenv/types.py",
        "openenv/openenv.yaml",
        "tasks/definitions.py",
        "graders/agent_grader.py",
        "scripts/baseline_inference.py",
        "tests/test_environment.py",
        "app.py",
        "Dockerfile",
        "README.md",
        "setup.py",
    ]

    all_exist = True
    script_dir = Path(__file__).parent
    for file_path in required_files:
        full_path = script_dir / file_path
        exists = full_path.exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {file_path}")
        if not exists:
            all_exist = False

    return all_exist


def main():
    """Run all checks."""
    print("=" * 70)
    print("WAREHOUSE ENVIRONMENT - VERIFICATION SCRIPT")
    print("=" * 70)
    print()

    checks = [
        ("Imports", check_imports),
        ("Environment Creation", check_environment_creation),
        ("Reset", check_reset),
        ("Step", check_step),
        ("Reproducibility", check_reproducibility),
        ("Grading", check_grading),
        ("Files", check_files),
    ]

    results = {}
    for name, check_func in checks:
        results[name] = check_func()
        print()

    # Summary
    print("=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, result in results.items():
        status = "✓" if result else "✗"
        print(f"{status} {name}")

    print()
    print(f"Result: {passed}/{total} checks passed")

    if passed == total:
        print("\n✓ All checks passed! Environment is ready to use.")
        print("\nNext steps:")
        print("  1. Run baseline evaluation: python scripts/baseline_inference.py")
        print("  2. Analyze results: python scripts/analyze_results.py")
        print("  3. Try custom agent: python scripts/example_integration.py")
        return 0
    else:
        print(f"\n✗ {total - passed} checks failed. Please review errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
