"""
============================================================
Adaptive Phishing Simulator - Custom Gymnasium Environment
============================================================
Defines PhishingTutorEnv(gymnasium.Env), the RL environment
where the DQN agent learns to select optimal training
strategies for each simulated user.

The environment:
1. Receives actions from the DQN (NIST level + Cialdini principle)
2. Generates phishing emails via the LLM pipeline
3. Delivers them to simulated user bots
4. Returns rewards based on the ZPD reward function

Usage:
    from src.rl_tutor.environment import PhishingTutorEnv
    env = PhishingTutorEnv(generator, critic, user)
    state, info = env.reset()
    state, reward, terminated, truncated, info = env.step(action)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    STATE_DIM,
    ACTION_SPACE_SIZE,
    NIST_LEVELS,
    CIALDINI_PRINCIPLES,
    STEPS_PER_EPISODE,
)
from src.rl_tutor.reward import compute_reward


class PhishingTutorEnv(gym.Env):
    """
    Custom Gymnasium environment for the Adaptive Phishing Simulator.

    State Space (Box, shape=(10,)):
        [O, C, E, A, N, h_t-1, h_t-2, h_t-3, h_t-4, h_t-5]
        - Big Five traits: continuous [0.0, 1.0]
        - Recent history: 0.0=clicked, 0.25=hesitate_click,
                         0.75=hesitate_report, 1.0=reported

    Action Space (Discrete(30)):
        action = nist_level_index * 6 + cialdini_index
        Decoded to (nist_level, cialdini_principle)

    Reward:
        ZPD-based reward from reward.py
    """

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(self, generator_agent=None, critic_agent=None,
                 simulated_user=None, max_steps=None, use_llm=True):
        """
        Initialize the Phishing Tutor Environment.

        Args:
            generator_agent: GeneratorAgent instance (or None for fast mode)
            critic_agent: CriticAgent instance (or None for fast mode)
            simulated_user: SimulatedUser instance
            max_steps: Maximum steps per episode
            use_llm: If False, skip LLM generation (for fast training)
        """
        super().__init__()

        # Core components
        self.generator = generator_agent
        self.critic = critic_agent
        self.user = simulated_user
        self.use_llm = use_llm

        # Episode config
        self.max_steps = max_steps or STEPS_PER_EPISODE
        self.current_step = 0

        # Define spaces
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(STATE_DIM,),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

        # Logging
        self.episode_log = []

    def _decode_action(self, action):
        """
        Decode a discrete action index into (nist_level, principle).

        action = nist_index * 6 + cialdini_index
        """
        nist_index = action // len(CIALDINI_PRINCIPLES)
        cialdini_index = action % len(CIALDINI_PRINCIPLES)

        nist_level = NIST_LEVELS[nist_index]
        principle = CIALDINI_PRINCIPLES[cialdini_index]

        return nist_level, principle

    def _encode_action(self, nist_level, principle):
        """Encode (nist_level, principle) into a discrete action index."""
        nist_index = NIST_LEVELS.index(nist_level)
        cialdini_index = CIALDINI_PRINCIPLES.index(principle)
        return nist_index * len(CIALDINI_PRINCIPLES) + cialdini_index

    def reset(self, seed=None, options=None):
        """
        Reset the environment for a new episode.

        Args:
            seed: Random seed
            options: Optional dict, can include "user" to set a specific user

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        # Optionally set a new user
        if options and "user" in options:
            self.user = options["user"]

        if self.user is None:
            raise ValueError("No simulated user set. Pass a user via reset(options={'user': user})")

        # Reset episode state
        self.current_step = 0
        self.episode_log = []

        # Get initial state from user
        observation = self.user.get_state_vector()

        info = {
            "user_name": self.user.name,
            "user_traits": dict(self.user.traits),
            "step": 0,
        }

        return observation, info

    def step(self, action):
        """
        Execute one step in the environment.

        1. Decode action → (nist_level, principle)
        2. Generate email (LLM) or skip (fast mode)
        3. Validate via Critic
        4. User responds
        5. Compute reward
        6. Update state

        Args:
            action: Integer action index [0, 29]

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        self.current_step += 1

        # 1. Decode action
        nist_level, principle = self._decode_action(action)

        # 2. Generate email
        email_data = None
        critic_result = None

        if self.use_llm and self.generator is not None:
            email_data = self._generate_with_retry(nist_level, principle)

        # 3. Simulate user response
        response = self.user.respond(nist_level, principle)

        # 4. Compute reward
        recent_history = list(self.user.history[-6:-1]) if len(self.user.history) > 1 else []
        reward = compute_reward(response, recent_history)

        # 5. Get new state
        observation = self.user.get_state_vector()

        # 6. Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False

        # 7. Build info dict
        info = {
            "step": self.current_step,
            "action": action,
            "nist_level": nist_level,
            "principle": principle,
            "response": response,
            "reward": reward,
            "email_subject": email_data.get("subject", "N/A") if email_data else "Fast Mode",
            "critic_approved": critic_result.get("approved", True) if critic_result else True,
        }

        # Log for analysis
        self.episode_log.append(info)

        return observation, reward, terminated, truncated, info

    def _generate_with_retry(self, nist_level, principle, max_retries=3):
        """
        Generate and validate an email with retry logic.

        If the Critic rejects the email, retry up to max_retries times.
        Falls back to a template if all retries fail.
        """
        for attempt in range(max_retries):
            try:
                email_data = self.generator.generate(nist_level, principle)

                if email_data is None:
                    continue

                # Validate with Critic
                if self.critic is not None:
                    critic_result = self.critic.validate(email_data, nist_level)
                    if critic_result.get("approved", False):
                        return email_data
                    else:
                        # Retry with feedback
                        continue
                else:
                    return email_data

            except Exception as e:
                print(f"[!] Generation attempt {attempt + 1} failed: {e}")
                continue

        # Fallback to template
        if self.generator is not None:
            return self.generator.generate_fallback(nist_level, principle)
        return None

    def get_episode_summary(self):
        """Return a summary of the current episode."""
        if not self.episode_log:
            return {}

        responses = [log["response"] for log in self.episode_log]
        rewards = [log["reward"] for log in self.episode_log]
        nist_levels = [log["nist_level"] for log in self.episode_log]

        return {
            "user": self.user.name if self.user else "Unknown",
            "total_steps": len(self.episode_log),
            "total_reward": sum(rewards),
            "avg_reward": np.mean(rewards),
            "click_rate": sum(1 for r in responses if "clicked" in r) / len(responses),
            "report_rate": sum(1 for r in responses if "reported" in r) / len(responses),
            "zpd_rate": sum(1 for r in responses if r == "hesitated_reported") / len(responses),
            "avg_nist_level": np.mean(nist_levels),
            "nist_distribution": {l: nist_levels.count(l) for l in set(nist_levels)},
        }

    def render(self):
        """Render the current state (text mode)."""
        if not self.episode_log:
            print("[Environment] No interactions yet.")
            return

        last = self.episode_log[-1]
        print(
            f"[Step {last['step']}/{self.max_steps}] "
            f"Action: NIST-{last['nist_level']}/{last['principle']} | "
            f"Response: {last['response']} | "
            f"Reward: {last['reward']:+.1f}"
        )

    def close(self):
        """Clean up resources."""
        pass


class FastPhishingTutorEnv(PhishingTutorEnv):
    """
    A lightweight version of PhishingTutorEnv that skips LLM calls.
    Used for fast DQN training where we only need the RL loop
    (user probability model + reward computation).
    """

    def __init__(self, simulated_user=None, max_steps=None):
        super().__init__(
            generator_agent=None,
            critic_agent=None,
            simulated_user=simulated_user,
            max_steps=max_steps,
            use_llm=False,
        )
