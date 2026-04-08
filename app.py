"""HuggingFace Spaces deployment interface."""

from graders.agent_grader import EasyTaskGrader, MediumTaskGrader, HardTaskGrader
from tasks.definitions import TaskDifficulty, TASKS
from scripts.baseline_inference import BaselineAgents
from openenv.types import Action, Observation
from openenv.environment import WarehouseEnvironment
import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def create_interface():
    """
    Create web interface for HuggingFace Spaces.

    This function creates an interactive demo where users can:
    1. Select difficulty level
    2. Select baseline agent
    3. Run evaluation
    4. View results and visualizations
    """
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Install with: pip install gradio")
        return None

    agents_dict = {
        "Random (Baseline)": BaselineAgents.random_agent,
        "Greedy (Fulfillment)": BaselineAgents.greedy_fulfillment_agent,
        "Deadline-Aware": BaselineAgents.deadline_aware_agent,
    }

    def evaluate(difficulty: str, agent_name: str, num_episodes: int = 3) -> str:
        """Run evaluation and return formatted results."""
        try:
            agent = agents_dict.get(agent_name)
            if not agent:
                return "Error: Unknown agent"

            env = WarehouseEnvironment(
                difficulty=difficulty,
                seed=42,
                max_steps=1000,
            )

            graders = {
                "easy": EasyTaskGrader,
                "medium": MediumTaskGrader,
                "hard": HardTaskGrader,
            }

            task_def = TASKS[TaskDifficulty(difficulty)]
            grader = graders[difficulty](task_def)

            results = grader.grade(agent, env, num_episodes=num_episodes)

            # Format results
            output = f"""
## Results: {agent_name} on {difficulty.upper()} Task

### Task: {task_def.name}
{task_def.description}

### Performance Metrics
- **Overall Score**: {results['score']:.1%}
- **Average Reward**: {results['avg_reward']:.1f} ± {results['std_reward']:.1f}
- **Fulfillment Rate**: {results['fulfillment_rate']:.1%}
- **Orders Fulfilled**: {results['total_orders_fulfilled']}
- **Orders Missed**: {results['total_orders_missed']}
- **On-Time Performance**: TensorBoard metrics
- **Average Holding Cost**: ${results['avg_holding_cost']:.2f}
- **Stockout Frequency**: {results['stockout_frequency']:.1%}

### Success Criteria
- Target Fulfillment: {task_def.success_criteria['fulfillment_rate']:.0%}
- Target On-Time: {task_def.success_criteria['on_time_rate']:.0%}
- Max Holding Cost: ${task_def.success_criteria.get('max_holding_cost', 'N/A')}

### Reward Breakdown
- Fulfillment Rewards: +10.0 per order
- Late Order Penalty: -5.0 per order
- Missed Order Penalty: -15.0 per order
- Holding Cost: -0.01 per unit per step
- Stockout Penalty: -2.0 per stockout
            """
            return output

        except Exception as e:
            return f"Error: {str(e)}"

    # Create Gradio interface
    with gr.Blocks(title="Warehouse Order Fulfillment Environment") as demo:
        gr.Markdown("# 🏭 Warehouse Order Fulfillment Environment")
        gr.Markdown(
            "### Real-world RL environment for inventory and operations optimization")

        with gr.Row():
            difficulty = gr.Radio(
                choices=["easy", "medium", "hard"],
                value="easy",
                label="Task Difficulty",
                info="Easy: 3 items, Medium: 8 items, Hard: 15 items"
            )
            agent = gr.Dropdown(
                choices=list(agents_dict.keys()),
                value="Deadline-Aware",
                label="Agent Policy",
            )

        num_episodes = gr.Slider(
            minimum=1,
            maximum=10,
            value=3,
            step=1,
            label="Number of Episodes",
        )

        eval_btn = gr.Button("Run Evaluation", variant="primary", scale=2)

        output = gr.Markdown()

        eval_btn.click(
            fn=evaluate,
            inputs=[difficulty, agent, num_episodes],
            outputs=output,
        )

        gr.Markdown("""
---
## Environment Overview

The **Warehouse Order Fulfillment Environment** is a realistic simulation
where RL agents learn to manage inventory and fulfill customer orders optimally.

### Key Features
- **3 Progressive Difficulty Levels**: Easy → Medium → Hard
- **3 Baseline Agents**: Random, Greedy, Deadline-Aware (for comparison)
- **Dense Reward Signals**: Tracks fulfillment, timeliness, and costs
- **Real-world Constraints**: Warehouse capacity, stockouts, deadlines

### Use Cases
- Train RL agents for warehouse operations
- Benchmark different decision-making strategies
- Study trade-offs between fulfillment, cost, and efficiency

### Technical Details
- **Environment API**: OpenEnv spec (reset/step/state)
- **State Space**: Inventory, orders, utilization, costs (structured observation)
- **Action Space**: Order fulfillment decisions + restocking quantities
- **Episode Length**: Up to 1000 steps
        """)

    return demo


if __name__ == "__main__":
    demo = create_interface()
    if demo:
        demo.launch()
