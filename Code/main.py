"""
============================================================
Adaptive Phishing Simulator - Main Orchestrator
============================================================
Entry point that demonstrates the full system pipeline:

1. Generate synthetic data
2. Build RAG vector store
3. Initialize LLM agents (Generator + Critic)
4. Run a single demo episode showing the complete loop:
   DQN -> LLM -> Critic -> User Bot -> Reward -> Update

Usage:
    python main.py                    # Full demo with LLM
    python main.py --fast             # Fast demo without LLM
    python main.py --generate-data    # Only generate synthetic data
"""

import argparse
import json
import os
import sys
import io
import numpy as np

# Fix Windows console encoding for Unicode output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    ENRON_DATA_PATH,
    PHISH_DATA_PATH,
    USING_REAL_DATA,
    NIST_LEVELS,
    CIALDINI_PRINCIPLES,
    DATA_PROCESSED_DIR,
    GROQ_API_KEY,
)


def ensure_data():
    """Step 1: Ensure datasets are available (real or synthetic fallback)."""
    print("\n" + "="*60)
    print("  STEP 1: Data Pipeline")
    print("="*60)

    if USING_REAL_DATA:
        print(f"[OK] Using REAL datasets:")
        print(f"     Enron:    {ENRON_DATA_PATH}")
        print(f"     Phishing: {PHISH_DATA_PATH}")
    else:
        print("[i] Real datasets not found, generating synthetic fallback...")
        from src.data_pipeline.synthetic_data import generate_synthetic_data
        generate_synthetic_data()


def build_vector_store():
    """Step 2: Build ChromaDB vector store."""
    print("\n" + "="*60)
    print("  STEP 2: Building RAG Vector Store")
    print("="*60)

    from src.rag_engine.vector_store import VectorStore

    vs = VectorStore()
    vs.build_from_data(ENRON_DATA_PATH, PHISH_DATA_PATH)
    vs.get_collection_stats()
    return vs


def init_agents(vector_store=None):
    """Step 3: Initialize LLM agents."""
    print("\n" + "="*60)
    print("  STEP 3: Initializing LLM Agents")
    print("="*60)

    from src.llm_agents.generator import GeneratorAgent
    from src.llm_agents.critic import CriticAgent

    generator = GeneratorAgent(vector_store=vector_store)
    critic = CriticAgent()

    return generator, critic


def run_demo_episode(generator=None, critic=None, use_llm=True):
    """
    Step 4: Run a single demo episode showing the full pipeline.
    """
    print("\n" + "="*60)
    print("  STEP 4: Running Demo Episode")
    print("="*60)

    from src.simulation.user_bots import SimulatedUser
    from src.rl_tutor.environment import PhishingTutorEnv, FastPhishingTutorEnv
    from src.rl_tutor.dqn import DQNAgent

    # Create a test user (Anxious Intern - high Neuroticism)
    test_user = SimulatedUser(
        name="Anxious Intern",
        openness=0.4,
        conscientiousness=0.3,
        extraversion=0.3,
        agreeableness=0.6,
        neuroticism=0.9,
    )
    print(f"\n[i] Test User: {test_user}")

    # Create environment
    if use_llm and generator is not None:
        env = PhishingTutorEnv(
            generator_agent=generator,
            critic_agent=critic,
            simulated_user=test_user,
            max_steps=5,  # Short demo
            use_llm=True,
        )
    else:
        env = FastPhishingTutorEnv(
            simulated_user=test_user,
            max_steps=5,
        )

    # Create DQN agent
    agent = DQNAgent()

    # Run episode
    state, info = env.reset(options={"user": test_user})
    total_reward = 0

    print(f"\n{'─'*70}")
    print(f"  {'Step':>4} │ {'NIST':>4} │ {'Principle':>14} │ {'Response':>20} │ {'Reward':>7}")
    print(f"{'─'*70}")

    for step in range(5):
        # Agent selects action
        action = agent.select_action(state, training=True)

        # Environment steps
        next_state, reward, terminated, truncated, info = env.step(action)

        # Store transition
        agent.store_transition(state, action, reward, next_state, terminated)

        # Print step details
        nist_level = info["nist_level"]
        principle = info["principle"]
        response = info["response"]

        print(
            f"  {step+1:>4} │ {nist_level:>4} │ {principle:>14} │ {response:>20} │ {reward:>+7.1f}"
        )

        # Show generated email subject if available
        if info.get("email_subject") and info["email_subject"] != "Fast Mode":
            print(f"       └── Email: \"{info['email_subject']}\"")

        total_reward += reward
        state = next_state

        if terminated:
            break

    print(f"{'─'*70}")
    print(f"  Total Reward: {total_reward:+.1f}")

    # Try a training step
    loss = agent.train_step()
    if loss is not None:
        print(f"  Training Loss: {loss:.6f}")
    else:
        print(f"  Training: Buffer needs more samples ({len(agent.replay_buffer)}/64)")

    # Episode summary
    summary = env.get_episode_summary()
    print(f"\n[i] Episode Summary:")
    print(f"    Click Rate: {summary['click_rate']:.1%}")
    print(f"    Report Rate: {summary['report_rate']:.1%}")
    print(f"    ZPD Rate: {summary['zpd_rate']:.1%}")
    print(f"    Avg NIST Level: {summary['avg_nist_level']:.1f}")

    return agent


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Adaptive Phishing Simulator - Phase 4 Prototype"
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Run without LLM calls (fast mode for testing RL logic)"
    )
    parser.add_argument(
        "--generate-data", action="store_true",
        help="Only generate synthetic data and exit"
    )
    args = parser.parse_args()

    print("\n" + "█"*60)
    print("  ADAPTIVE PHISHING SIMULATOR")
    print("  Phase 4 Prototype - MVP Demo")
    print("█"*60)

    # Step 1: Ensure data is available
    ensure_data()

    if args.generate_data:
        print("\n[✓] Data generation complete. Exiting.")
        return

    if args.fast:
        # Fast mode: skip RAG and LLM
        print("\n[i] Running in FAST MODE (no LLM calls)")
        run_demo_episode(use_llm=False)
    else:
        # Full mode: build RAG + use LLM
        api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            print("\n[!] GROQ_API_KEY not set. Falling back to fast mode.")
            print("    Set it with: export GROQ_API_KEY='your-key'")
            run_demo_episode(use_llm=False)
        else:
            vs = build_vector_store()
            generator, critic = init_agents(vector_store=vs)
            run_demo_episode(generator=generator, critic=critic, use_llm=True)

    print("\n" + "█"*60)
    print("  DEMO COMPLETE")
    print("  Run 'python train.py' for full DQN training loop")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()
