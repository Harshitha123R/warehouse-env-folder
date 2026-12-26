"""Visualization and analysis utilities."""

import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np


def load_baseline_results(results_file: str = None) -> List[Dict]:
    """Load baseline results from JSON file."""
    if results_file is None:
        # Default to same directory as this script
        results_file = Path(__file__).parent / "baseline_results.json"
    else:
        results_file = Path(results_file)

    if not results_file.exists():
        print(f"Results file not found: {results_file}")
        return []

    with open(results_file, 'r') as f:
        return json.load(f)


def print_summary_table(results: List[Dict]):
    """Print formatted summary table of results."""
    if not results:
        print("No results to display")
        return

    # Group by difficulty
    by_difficulty = {}
    for result in results:
        diff = result["difficulty"]
        if diff not in by_difficulty:
            by_difficulty[diff] = []
        by_difficulty[diff].append(result)

    print("\n" + "=" * 100)
    print("WAREHOUSE ENVIRONMENT - BASELINE RESULTS SUMMARY")
    print("=" * 100)

    for difficulty in ["easy", "medium", "hard"]:
        if difficulty not in by_difficulty:
            continue

        print(f"\n{difficulty.upper()} DIFFICULTY:")
        print("-" * 100)
        print(
            f"{'Agent':<20} {'Score':<10} {'Reward':<15} {'Fulfillment':<15} {'Stockouts':<15}")
        print("-" * 100)

        for result in sorted(by_difficulty[difficulty], key=lambda x: x["score"], reverse=True):
            agent = result["agent"]
            score = result["score"]
            reward = result["avg_reward"]
            fulfillment = result["fulfillment_rate"]
            stockouts = result["stockout_frequency"]

            print(
                f"{agent:<20} "
                f"{score:6.1%}     "
                f"{reward:10.1f}    "
                f"{fulfillment:6.1%}           "
                f"{stockouts:6.1%}"
            )


def compare_agents(results: List[Dict], difficulty: str = "easy"):
    """Compare all agents on a specific difficulty."""
    filtered = [r for r in results if r["difficulty"] == difficulty]

    if not filtered:
        print(f"No results for difficulty: {difficulty}")
        return

    print(f"\n{difficulty.upper()} DIFFICULTY - DETAILED COMPARISON")
    print("=" * 80)

    for result in sorted(filtered, key=lambda x: x["score"], reverse=True):
        agent = result["agent"]
        print(f"\n{agent.upper()}:")
        print(f"  Score:              {result['score']:.1%}")
        print(f"  Avg Reward:         {result['avg_reward']:.1f}")
        print(f"  Fulfillment Rate:   {result['fulfillment_rate']:.1%}")
        print(f"  Orders Fulfilled:   {result['total_orders_fulfilled']:,}")
        print(f"  Orders Missed:      {result['total_orders_missed']:,}")
        print(f"  Holding Costs:      ${result['avg_holding_cost']:.2f}")
        print(f"  Stockout Frequency: {result['stockout_frequency']:.1%}")


def plot_difficulty_progression(results: List[Dict]):
    """Show how scores progress with difficulty."""
    print("\n" + "=" * 60)
    print("DIFFICULTY PROGRESSION ANALYSIS")
    print("=" * 60)

    agents = set(r["agent"] for r in results)

    for agent in sorted(agents):
        agent_results = sorted(
            [r for r in results if r["agent"] == agent],
            key=lambda x: ["easy", "medium", "hard"].index(x["difficulty"])
        )

        print(f"\n{agent.upper()}:")
        for result in agent_results:
            difficulty = result["difficulty"]
            score = result["score"]
            fulfillment = result["fulfillment_rate"]

            # Create bar chart representation
            bar_length = int(score * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)

            print(
                f"  {difficulty:8s} {bar} {score:.1%} (fulfillment: {fulfillment:.1%})")


def main():
    """Run analysis."""
    print("Warehouse Environment - Results Analysis Tool")
    print("=" * 100)

    results = load_baseline_results()

    if not results:
        print("No results found. Run: python scripts/baseline_inference.py")
        return

    # Print summary
    print_summary_table(results)

    # Detailed comparison
    for difficulty in ["easy", "medium", "hard"]:
        compare_agents(results, difficulty)

    # Progression analysis
    plot_difficulty_progression(results)

    print("\n" + "=" * 100)
    print(f"Analysis complete! ({len(results)} results analyzed)")


if __name__ == "__main__":
    main()
