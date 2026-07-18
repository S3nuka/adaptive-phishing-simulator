"""
============================================================
Adaptive Phishing Simulator - ZPD Reward Function
============================================================
Implements the Zone of Proximal Development (Vygotsky, 1978)
reward shaping for the DQN agent.

The reward function ensures the agent optimizes for LEARNING,
not just clicks or reports. It penalizes both extremes
(too hard = frustration, too easy = boredom) and rewards
the sweet spot where the user struggles but succeeds.

Usage:
    from src.rl_tutor.reward import compute_reward
    reward = compute_reward(response="hesitated_reported", history=[...])
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


def compute_reward(response, recent_history=None):
    """
    Compute the ZPD-based reward for a single interaction.

    Reward Rules (Zone of Proximal Development):
    ┌──────────────────────┬─────────┬────────────────────────────────────┐
    │ Response             │ Reward  │ Rationale                          │
    ├──────────────────────┼─────────┼────────────────────────────────────┤
    │ clicked              │  -1.0   │ Too hard: user overwhelmed         │
    │ reported             │  -0.5   │ Too easy: user not challenged      │
    │ hesitated_reported   │ +10.0   │ ZPD achieved! Optimal learning     │
    │ hesitated_clicked    │  +2.0   │ Near-miss: some learning occurred  │
    └──────────────────────┴─────────┴────────────────────────────────────┘

    The asymmetric penalty (-1.0 vs -0.5) incentivizes the agent to
    err slightly easier rather than overwhelm the user, aligned with
    Vygotsky's theory that frustration is worse than mild boredom.

    Args:
        response: String - one of "clicked", "reported",
                  "hesitated_reported", "hesitated_clicked"
        recent_history: Optional list of recent responses for
                       progression bonus calculation

    Returns:
        Float reward value
    """
    # Base rewards
    REWARD_MAP = {
        "clicked":              -1.0,   # Too hard → disengagement
        "reported":             -0.5,   # Too easy → boredom
        "hesitated_reported":  +10.0,   # ZPD sweet spot → optimal learning
        "hesitated_clicked":    +2.0,   # Near-miss → partial learning
    }

    base_reward = REWARD_MAP.get(response, 0.0)

    # Progression bonus: reward the agent for increasing difficulty
    # when the user is consistently improving
    progression_bonus = _compute_progression_bonus(recent_history)

    total_reward = base_reward + progression_bonus

    return float(total_reward)


def _compute_progression_bonus(recent_history):
    """
    Compute a bonus reward if the user shows consistent improvement.

    If the user has successfully reported 3+ consecutive emails,
    award a +1.0 bonus to encourage the agent to ramp up difficulty.

    Args:
        recent_history: List of recent response strings

    Returns:
        Float bonus value (0.0 or 1.0)
    """
    if recent_history is None or len(recent_history) < 3:
        return 0.0

    # Check if last 3 responses were successful (any "reported")
    last_3 = recent_history[-3:]
    successful_streak = all("reported" in r for r in last_3)

    if successful_streak:
        return 1.0  # Encourage difficulty increase

    return 0.0


def compute_batch_rewards(responses, histories=None):
    """
    Compute rewards for a batch of interactions.

    Args:
        responses: List of response strings
        histories: Optional list of history lists

    Returns:
        Numpy array of rewards
    """
    rewards = []
    for i, response in enumerate(responses):
        history = histories[i] if histories else None
        r = compute_reward(response, history)
        rewards.append(r)

    return np.array(rewards, dtype=np.float32)


def get_reward_stats(rewards):
    """
    Compute summary statistics for a batch of rewards.

    Args:
        rewards: List or array of reward values

    Returns:
        Dict with statistics
    """
    rewards = np.array(rewards)
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "min": float(np.min(rewards)),
        "max": float(np.max(rewards)),
        "positive_pct": float(np.sum(rewards > 0) / len(rewards) * 100),
        "zpd_rate": float(np.sum(rewards >= 10.0) / len(rewards) * 100),
    }


if __name__ == "__main__":
    # Test reward function
    print("=== Reward Function Tests ===\n")

    test_cases = [
        ("clicked", None, "Too hard"),
        ("reported", None, "Too easy"),
        ("hesitated_reported", None, "ZPD optimal"),
        ("hesitated_clicked", None, "Near-miss"),
        ("hesitated_reported", ["reported", "reported", "reported"], "ZPD + progression"),
        ("clicked", ["clicked", "clicked", "clicked"], "Consistently too hard"),
    ]

    for response, history, label in test_cases:
        reward = compute_reward(response, history)
        print(f"  {label:25s} → response='{response}', reward={reward:+.1f}")
