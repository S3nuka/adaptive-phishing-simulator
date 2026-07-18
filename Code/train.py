"""
============================================================
Adaptive Phishing Simulator - DQN Training Loop
============================================================
Full training pipeline:
1. Initialize DQN agent + user population
2. Run episodes: sample user → reset env → step loop → train
3. Log metrics per episode
4. Plot convergence graphs with matplotlib

Usage:
    python train.py                    # Fast training (no LLM)
    python train.py --episodes 500     # Custom episode count
    python train.py --with-llm         # Use LLM generation
    python train.py --plot-only        # Re-plot from saved data
"""

import argparse
import json
import os
import sys
import io
import time
import numpy as np

# Fix Windows console encoding for Unicode output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    NUM_SIMULATED_USERS,
    NUM_EPISODES,
    STEPS_PER_EPISODE,
    NIST_LEVELS,
    CIALDINI_PRINCIPLES,
    PLOT_ROLLING_WINDOW,
    PLOT_DIR,
    SAVE_PLOTS,
    TARGET_UPDATE,
)


def train(num_episodes=None, use_llm=False, save_agent=True):
    """
    Full DQN training loop.

    Args:
        num_episodes: Number of training episodes
        use_llm: Whether to use LLM for email generation
        save_agent: Whether to save the trained agent

    Returns:
        Tuple of (agent, training_log)
    """
    from src.simulation.user_bots import UserPopulation
    from src.rl_tutor.environment import PhishingTutorEnv, FastPhishingTutorEnv
    from src.rl_tutor.dqn import DQNAgent

    num_episodes = num_episodes or NUM_EPISODES

    # ---- Initialize components ----
    print("\n" + "="*60)
    print("  INITIALIZING TRAINING")
    print("="*60)

    # User population
    population = UserPopulation(num_users=NUM_SIMULATED_USERS, seed=42)

    # DQN Agent
    agent = DQNAgent()

    # LLM components (if enabled)
    generator = None
    critic = None
    if use_llm:
        from src.rag_engine.vector_store import VectorStore
        from src.llm_agents.generator import GeneratorAgent
        from src.llm_agents.critic import CriticAgent
        from src.config import ENRON_DATA_PATH, PHISH_DATA_PATH, USING_REAL_DATA

        # Ensure data exists
        if not os.path.exists(ENRON_DATA_PATH):
            from src.data_pipeline.synthetic_data import generate_synthetic_data
            generate_synthetic_data()

        print(f"[i] Using {'REAL' if USING_REAL_DATA else 'SYNTHETIC'} datasets for RAG")
        vs = VectorStore()
        vs.build_from_data(ENRON_DATA_PATH, PHISH_DATA_PATH)
        generator = GeneratorAgent(vector_store=vs)
        critic = CriticAgent()
        print("[OK] LLM agents initialized")

    # Training log
    training_log = {
        "episode_rewards": [],
        "episode_lengths": [],
        "epsilons": [],
        "click_rates": [],
        "report_rates": [],
        "zpd_rates": [],
        "avg_nist_levels": [],
        "losses": [],
        "action_counts": np.zeros(len(NIST_LEVELS) * len(CIALDINI_PRINCIPLES)),
    }

    # ---- Training loop ----
    print("\n" + "="*60)
    print(f"  TRAINING: {num_episodes} episodes × {STEPS_PER_EPISODE} steps")
    print(f"  Population: {len(population)} users")
    print(f"  LLM: {'Enabled' if use_llm else 'Disabled (Fast Mode)'}")
    print("="*60 + "\n")

    start_time = time.time()

    for episode in range(1, num_episodes + 1):
        # Sample a random user
        user = population.get_random_user()

        # Create environment
        if use_llm:
            env = PhishingTutorEnv(
                generator_agent=generator,
                critic_agent=critic,
                simulated_user=user,
                max_steps=STEPS_PER_EPISODE,
                use_llm=True,
            )
        else:
            env = FastPhishingTutorEnv(
                simulated_user=user,
                max_steps=STEPS_PER_EPISODE,
            )

        # Reset environment
        state, info = env.reset(options={"user": user})

        episode_reward = 0
        episode_responses = []
        episode_nist_levels = []
        episode_losses = []

        # Step through episode
        for step in range(STEPS_PER_EPISODE):
            # Select action
            action = agent.select_action(state, training=True)

            # Environment step
            next_state, reward, terminated, truncated, info = env.step(action)

            # Store transition
            agent.store_transition(state, action, reward, next_state, terminated)

            # Train on mini-batch
            loss = agent.train_step()
            if loss is not None:
                episode_losses.append(loss)

            # Track metrics
            episode_reward += reward
            episode_responses.append(info["response"])
            episode_nist_levels.append(info["nist_level"])
            training_log["action_counts"][action] += 1

            state = next_state

            if terminated or truncated:
                break

        # End of episode updates
        agent.decay_epsilon()

        if agent.should_update_target():
            agent.update_target_network()

        # Log episode metrics
        num_clicks = sum(1 for r in episode_responses if "clicked" in r)
        num_reports = sum(1 for r in episode_responses if "reported" in r)
        num_zpd = sum(1 for r in episode_responses if r == "hesitated_reported")
        num_steps = len(episode_responses)

        training_log["episode_rewards"].append(episode_reward)
        training_log["episode_lengths"].append(num_steps)
        training_log["epsilons"].append(agent.epsilon)
        training_log["click_rates"].append(num_clicks / max(num_steps, 1))
        training_log["report_rates"].append(num_reports / max(num_steps, 1))
        training_log["zpd_rates"].append(num_zpd / max(num_steps, 1))
        training_log["avg_nist_levels"].append(np.mean(episode_nist_levels))
        training_log["losses"].append(np.mean(episode_losses) if episode_losses else 0)

        # Print progress
        if episode % 100 == 0 or episode == 1:
            elapsed = time.time() - start_time
            avg_reward = np.mean(training_log["episode_rewards"][-100:])
            avg_zpd = np.mean(training_log["zpd_rates"][-100:])
            avg_loss = np.mean(training_log["losses"][-100:]) if training_log["losses"] else 0

            print(
                f"  Episode {episode:>5}/{num_episodes} │ "
                f"ε={agent.epsilon:.4f} │ "
                f"Avg Reward={avg_reward:>+7.2f} │ "
                f"ZPD Rate={avg_zpd:.1%} │ "
                f"Loss={avg_loss:.4f} │ "
                f"Time={elapsed:.0f}s"
            )

    # ---- Training complete ----
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Total Time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Final ε: {agent.epsilon:.4f}")
    print(f"  Buffer Size: {len(agent.replay_buffer)}")
    print(f"{'='*60}")

    # Save agent
    if save_agent:
        os.makedirs("checkpoints", exist_ok=True)
        agent.save("checkpoints/dqn_agent_final.pt")

    # Save training log
    log_path = "checkpoints/training_log.json"
    serializable_log = {
        k: v.tolist() if isinstance(v, np.ndarray) else v
        for k, v in training_log.items()
    }
    with open(log_path, "w") as f:
        json.dump(serializable_log, f, indent=2)
    print(f"[✓] Training log saved: {log_path}")

    return agent, training_log


def plot_results(training_log=None, log_path="checkpoints/training_log.json"):
    """
    Generate matplotlib convergence plots.

    Plots:
    1. Reward per episode (with rolling average)
    2. Epsilon decay curve
    3. Click/Report/ZPD rates over time
    4. Action distribution heatmap (NIST × Cialdini)
    5. Average NIST level selected over time
    6. Training loss curve
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for Colab/servers

    # Load log if not provided
    if training_log is None:
        with open(log_path, "r") as f:
            training_log = json.load(f)

    os.makedirs(PLOT_DIR, exist_ok=True)

    episodes = range(1, len(training_log["episode_rewards"]) + 1)
    window = PLOT_ROLLING_WINDOW

    # ---- Figure 1: Reward Convergence ----
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Adaptive Phishing Simulator - DQN Training Results", fontsize=16, fontweight="bold")

    # 1. Reward per episode
    ax = axes[0, 0]
    rewards = training_log["episode_rewards"]
    ax.plot(episodes, rewards, alpha=0.3, color="steelblue", label="Per Episode")
    if len(rewards) >= window:
        rolling_avg = np.convolve(rewards, np.ones(window)/window, mode="valid")
        ax.plot(range(window, len(rewards)+1), rolling_avg, color="darkblue",
                linewidth=2, label=f"Rolling Avg ({window})")
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Episode Reward Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Epsilon decay
    ax = axes[0, 1]
    ax.plot(episodes, training_log["epsilons"], color="orange", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon (ε)")
    ax.set_title("Exploration Rate Decay")
    ax.grid(True, alpha=0.3)

    # 3. Click/Report/ZPD rates
    ax = axes[0, 2]
    rates_window = min(window, len(training_log["click_rates"]))
    if len(training_log["click_rates"]) >= rates_window:
        click_smooth = np.convolve(training_log["click_rates"],
                                    np.ones(rates_window)/rates_window, mode="valid")
        report_smooth = np.convolve(training_log["report_rates"],
                                     np.ones(rates_window)/rates_window, mode="valid")
        zpd_smooth = np.convolve(training_log["zpd_rates"],
                                  np.ones(rates_window)/rates_window, mode="valid")
        x_range = range(rates_window, len(training_log["click_rates"])+1)
        ax.plot(x_range, click_smooth, color="red", linewidth=2, label="Click Rate")
        ax.plot(x_range, report_smooth, color="green", linewidth=2, label="Report Rate")
        ax.plot(x_range, zpd_smooth, color="blue", linewidth=2, label="ZPD Rate")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rate")
    ax.set_title("Response Rates (Rolling Average)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Action Distribution Heatmap
    ax = axes[1, 0]
    action_counts = np.array(training_log["action_counts"]).reshape(
        len(NIST_LEVELS), len(CIALDINI_PRINCIPLES)
    )
    # Normalize to percentages
    if action_counts.sum() > 0:
        action_pct = action_counts / action_counts.sum() * 100
    else:
        action_pct = action_counts

    im = ax.imshow(action_pct, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(CIALDINI_PRINCIPLES)))
    ax.set_xticklabels([p[:6] for p in CIALDINI_PRINCIPLES], rotation=45, ha="right")
    ax.set_yticks(range(len(NIST_LEVELS)))
    ax.set_yticklabels([f"NIST {l}" for l in NIST_LEVELS])
    ax.set_title("Action Distribution (%)")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Add text annotations
    for i in range(len(NIST_LEVELS)):
        for j in range(len(CIALDINI_PRINCIPLES)):
            ax.text(j, i, f"{action_pct[i, j]:.1f}%",
                    ha="center", va="center", fontsize=8,
                    color="white" if action_pct[i, j] > action_pct.max()/2 else "black")

    # 5. Average NIST Level over time
    ax = axes[1, 1]
    nist_levels = training_log["avg_nist_levels"]
    ax.plot(episodes, nist_levels, alpha=0.3, color="purple")
    if len(nist_levels) >= window:
        nist_smooth = np.convolve(nist_levels, np.ones(window)/window, mode="valid")
        ax.plot(range(window, len(nist_levels)+1), nist_smooth,
                color="purple", linewidth=2, label=f"Rolling Avg ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("NIST Level")
    ax.set_title("Average NIST Difficulty Selected")
    ax.set_ylim(0.5, 5.5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. Training Loss
    ax = axes[1, 2]
    losses = training_log["losses"]
    ax.plot(episodes, losses, alpha=0.3, color="brown")
    if len(losses) >= window:
        loss_smooth = np.convolve(losses, np.ones(window)/window, mode="valid")
        ax.plot(range(window, len(losses)+1), loss_smooth,
                color="brown", linewidth=2, label=f"Rolling Avg ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("DQN Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if SAVE_PLOTS:
        plot_path = os.path.join(PLOT_DIR, "training_results.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"[✓] Training plots saved: {plot_path}")

    plt.close()

    # ---- Additional Plot: Per-Archetype Performance ----
    print(f"[✓] All plots generated in: {PLOT_DIR}/")


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Phishing Simulator - DQN Training"
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help=f"Number of training episodes (default: {NUM_EPISODES})"
    )
    parser.add_argument(
        "--with-llm", action="store_true",
        help="Enable LLM generation during training (slow, uses API)"
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Only generate plots from existing training log"
    )
    args = parser.parse_args()

    print("\n" + "█"*60)
    print("  ADAPTIVE PHISHING SIMULATOR - DQN TRAINING")
    print("█"*60)

    if args.plot_only:
        plot_results()
        return

    # Ensure data exists (real or synthetic)
    from src.config import ENRON_DATA_PATH, PHISH_DATA_PATH, USING_REAL_DATA
    if not os.path.exists(ENRON_DATA_PATH):
        from src.data_pipeline.synthetic_data import generate_synthetic_data
        generate_synthetic_data()
    print(f"[i] Data: {'REAL datasets' if USING_REAL_DATA else 'Synthetic fallback'}")

    # Train
    agent, training_log = train(
        num_episodes=args.episodes,
        use_llm=args.with_llm,
    )

    # Plot results
    plot_results(training_log)

    print("\n" + "█"*60)
    print("  TRAINING PIPELINE COMPLETE")
    print("  Plots: plots/training_results.png")
    print("  Agent: checkpoints/dqn_agent_final.pt")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()
