"""
============================================================
Adaptive Phishing Simulator - Deep Q-Network (DQN)
============================================================
PyTorch implementation of the DQN agent with:
  - Multi-Layer Perceptron (MLP) Q-network
  - Experience Replay Buffer
  - Target Network (soft/hard update)
  - Epsilon-Greedy exploration

The DQN learns to select optimal (NIST level, Cialdini principle)
combinations for each user profile to maximize ZPD-based rewards.

Architecture:
    Input(10) → Linear(128) → ReLU → Linear(64) → ReLU → Linear(30)

Based on the Bellman equation:
    Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]

Usage:
    from src.rl_tutor.dqn import DQNAgent
    agent = DQNAgent()
    action = agent.select_action(state)
    agent.store_transition(state, action, reward, next_state, done)
    agent.train_step()
"""

import random
import numpy as np
from collections import deque
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from src.config import (
    STATE_DIM,
    ACTION_SPACE_SIZE,
    DQN_HIDDEN_1,
    DQN_HIDDEN_2,
    GAMMA,
    LR,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY,
    REPLAY_BUFFER_SIZE,
    BATCH_SIZE,
    TARGET_UPDATE,
)


# ==============================================================
# Q-Network Architecture
# ==============================================================
class DQN(nn.Module):
    """
    Deep Q-Network: Multi-Layer Perceptron for Q-value approximation.

    Architecture:
        Input(STATE_DIM=10) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(ACTION_SPACE=30)

    Input: State vector [O, C, E, A, N, h1, h2, h3, h4, h5]
    Output: Q-values for each of the 30 possible actions
            (5 NIST levels × 6 Cialdini principles)
    """

    def __init__(self, state_dim=None, action_dim=None):
        super(DQN, self).__init__()

        state_dim = state_dim or STATE_DIM
        action_dim = action_dim or ACTION_SPACE_SIZE

        self.fc1 = nn.Linear(state_dim, DQN_HIDDEN_1)
        self.fc2 = nn.Linear(DQN_HIDDEN_1, DQN_HIDDEN_2)
        self.fc3 = nn.Linear(DQN_HIDDEN_2, action_dim)

    def forward(self, x):
        """Forward pass: state → Q-values."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # Raw Q-values (no activation)


# ==============================================================
# Experience Replay Buffer
# ==============================================================
class ReplayBuffer:
    """
    Stores (state, action, reward, next_state, done) transitions
    for experience replay training.

    Uses a deque with fixed maxlen for O(1) insertions and
    automatic eviction of oldest transitions when full.
    """

    def __init__(self, capacity=None):
        self.capacity = capacity or REPLAY_BUFFER_SIZE
        self.memory = deque(maxlen=self.capacity)

    def push(self, state, action, reward, next_state, done):
        """Store a transition."""
        self.memory.append((
            np.array(state, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size=None):
        """
        Sample a random mini-batch of transitions.

        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
            as PyTorch tensors
        """
        batch_size = batch_size or BATCH_SIZE
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=torch.long),
            torch.tensor(np.array(rewards), dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(np.array(dones), dtype=torch.float32),
        )

    def __len__(self):
        return len(self.memory)

    def is_ready(self, batch_size=None):
        """Check if buffer has enough samples for training."""
        batch_size = batch_size or BATCH_SIZE
        return len(self.memory) >= batch_size


# ==============================================================
# DQN Agent
# ==============================================================
class DQNAgent:
    """
    Deep Q-Network Agent that manages:
    - Policy network (updated every step)
    - Target network (synced periodically for stability)
    - Epsilon-greedy exploration strategy
    - Experience replay training

    The agent learns to select (NIST level, Cialdini principle)
    actions that maximize the ZPD-based reward signal.
    """

    def __init__(self, state_dim=None, action_dim=None, device=None):
        """
        Initialize the DQN Agent.

        Args:
            state_dim: Input dimension (default: STATE_DIM=10)
            action_dim: Output dimension (default: ACTION_SPACE_SIZE=30)
            device: PyTorch device (auto-detects GPU)
        """
        self.state_dim = state_dim or STATE_DIM
        self.action_dim = action_dim or ACTION_SPACE_SIZE

        # Device selection
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        print(f"[i] DQN Agent using device: {self.device}")

        # Policy network (trained every step)
        self.policy_net = DQN(self.state_dim, self.action_dim).to(self.device)

        # Target network (synced periodically for stability)
        self.target_net = DQN(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target net is never trained directly

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)

        # Replay buffer
        self.replay_buffer = ReplayBuffer()

        # Exploration parameters
        self.epsilon = EPSILON_START
        self.epsilon_end = EPSILON_END
        self.epsilon_decay = EPSILON_DECAY

        # Training counters
        self.steps_done = 0
        self.episodes_done = 0
        self.training_losses = []

        print(f"[✓] DQN Agent initialized")
        print(f"    Network: {self.state_dim} → {DQN_HIDDEN_1} → {DQN_HIDDEN_2} → {self.action_dim}")
        print(f"    Parameters: {sum(p.numel() for p in self.policy_net.parameters()):,}")
        print(f"    Epsilon: {self.epsilon:.2f} → {self.epsilon_end:.2f} (decay={self.epsilon_decay})")

    def select_action(self, state, training=True):
        """
        Select an action using epsilon-greedy strategy.

        During training:
            - With probability ε: random action (exploration)
            - With probability 1-ε: argmax Q-value (exploitation)

        During evaluation:
            - Always argmax Q-value (greedy)

        Args:
            state: Numpy array of shape (STATE_DIM,)
            training: If False, always use greedy selection

        Returns:
            Integer action index [0, ACTION_SPACE_SIZE-1]
        """
        if training and random.random() < self.epsilon:
            # Exploration: random action
            return random.randrange(self.action_dim)
        else:
            # Exploitation: best Q-value
            with torch.no_grad():
                state_tensor = torch.tensor(
                    state, dtype=torch.float32
                ).unsqueeze(0).to(self.device)

                q_values = self.policy_net(state_tensor)
                return q_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.steps_done += 1

    def train_step(self):
        """
        Perform one training step using experience replay.

        Implements the DQN update rule (Bellman equation):
            L = (1/N) Σ (r + γ · max_a' Q_target(s', a') - Q_policy(s, a))²

        Returns:
            Float loss value, or None if buffer not ready
        """
        if not self.replay_buffer.is_ready():
            return None

        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample()

        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values: Q(s, a) from policy network
        # Gather selects the Q-value for the action that was taken
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values: r + γ · max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + (GAMMA * next_q_max * (1 - dones))

        # Compute loss (MSE / Huber)
        loss = F.smooth_l1_loss(current_q, target_q)

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

        self.optimizer.step()

        loss_value = loss.item()
        self.training_losses.append(loss_value)

        return loss_value

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay
        )
        self.episodes_done += 1

    def update_target_network(self):
        """Hard copy policy network weights to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def should_update_target(self):
        """Check if it's time to sync the target network."""
        return self.episodes_done % TARGET_UPDATE == 0

    def get_q_values(self, state):
        """
        Get Q-values for all actions given a state.
        Useful for visualization and analysis.

        Args:
            state: Numpy array of shape (STATE_DIM,)

        Returns:
            Numpy array of Q-values, shape (ACTION_SPACE_SIZE,)
        """
        with torch.no_grad():
            state_tensor = torch.tensor(
                state, dtype=torch.float32
            ).unsqueeze(0).to(self.device)

            q_values = self.policy_net(state_tensor)
            return q_values.cpu().numpy().flatten()

    def get_training_stats(self):
        """Return training statistics."""
        stats = {
            "episodes": self.episodes_done,
            "total_steps": self.steps_done,
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
            "buffer_capacity": self.replay_buffer.capacity,
        }

        if self.training_losses:
            recent_losses = self.training_losses[-100:]
            stats["avg_loss"] = np.mean(recent_losses)
            stats["min_loss"] = np.min(recent_losses)
            stats["max_loss"] = np.max(recent_losses)

        return stats

    def save(self, path):
        """Save agent state to disk."""
        torch.save({
            "policy_net_state": self.policy_net.state_dict(),
            "target_net_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "episodes_done": self.episodes_done,
            "steps_done": self.steps_done,
            "training_losses": self.training_losses,
        }, path)
        print(f"[✓] Agent saved to: {path}")

    def load(self, path):
        """Load agent state from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net_state"])
        self.target_net.load_state_dict(checkpoint["target_net_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.epsilon = checkpoint["epsilon"]
        self.episodes_done = checkpoint["episodes_done"]
        self.steps_done = checkpoint["steps_done"]
        self.training_losses = checkpoint.get("training_losses", [])
        print(f"[✓] Agent loaded from: {path} (episode {self.episodes_done}, ε={self.epsilon:.4f})")


if __name__ == "__main__":
    # Quick test: verify network architecture and forward pass
    print("=== DQN Architecture Test ===\n")

    agent = DQNAgent()

    # Test forward pass
    test_state = np.random.rand(STATE_DIM).astype(np.float32)
    q_values = agent.get_q_values(test_state)
    print(f"State shape: {test_state.shape}")
    print(f"Q-values shape: {q_values.shape}")
    print(f"Q-values range: [{q_values.min():.4f}, {q_values.max():.4f}]")

    # Test action selection
    action = agent.select_action(test_state, training=True)
    print(f"\nSelected action (training, ε={agent.epsilon:.2f}): {action}")

    greedy_action = agent.select_action(test_state, training=False)
    print(f"Selected action (greedy): {greedy_action}")

    # Test replay buffer
    for i in range(100):
        s = np.random.rand(STATE_DIM).astype(np.float32)
        a = random.randrange(ACTION_SPACE_SIZE)
        r = random.uniform(-1, 10)
        s_next = np.random.rand(STATE_DIM).astype(np.float32)
        done = i == 99
        agent.store_transition(s, a, r, s_next, done)

    print(f"\nReplay buffer size: {len(agent.replay_buffer)}")

    # Test training step
    loss = agent.train_step()
    print(f"Training loss: {loss:.6f}")

    # Test save/load
    agent.save("test_agent.pt")
    agent.load("test_agent.pt")

    # Cleanup
    if os.path.exists("test_agent.pt"):
        os.remove("test_agent.pt")

    print("\n[✓] All DQN tests passed!")
