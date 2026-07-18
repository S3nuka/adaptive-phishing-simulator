# ==========================================
# CELL 1: Upload & Setup
# ==========================================
"""
# Upload your Code.zip to Colab first (drag & drop into left panel)
!unzip -o -q /content/Code.zip -d /content/
%cd /content/Code

# Verify
import os
print("✓ Current directory:", os.getcwd())
for f in sorted(os.listdir('.')):
    print(f"  {f}")
"""


# ==========================================
# CELL 2: Install Dependencies
# ==========================================
"""
# This takes about 1-2 minutes on a fresh Colab runtime.
# Most packages (numpy, pandas, torch) are already pre-installed.
!pip install -q gymnasium langchain langchain-groq langchain-community chromadb sentence-transformers tqdm

# Verify key imports work
import torch
import gymnasium
print(f"✓ PyTorch {torch.__version__}")
print(f"✓ Gymnasium {gymnasium.__version__}")
print(f"✓ CUDA available: {torch.cuda.is_available()}")
"""


# ==========================================
# CELL 3: Set Groq API Key (OPTIONAL)
# ==========================================
# This is ONLY needed if you want to run the full LLM pipeline.
# For DQN training and fast demo, you can SKIP this cell entirely.
"""
import os

# ⚠️ PASTE FREE API KEY HERE (get one at https://console.groq.com/)
os.environ["GROQ_API_KEY"] = ""  # <-- paste your key between the quotes

# Verify
key = os.environ.get("GROQ_API_KEY", "")
if key:
    print(f"✓ API Key set ({key[:8]}...{key[-4:]})")
else:
    print("ℹ No API key set. Fast Mode will be used (DQN-only, no LLM).")
    print("  This is perfectly fine for training and demo!")
"""


# ==========================================
# CELL 4: Quick Smoke Test (No API needed)
# ==========================================
# This runs a 5-step demo episode using the DQN agent
# and simulated user bots. No LLM calls, no vector store.
# Should complete in ~5 seconds.
"""
!python main.py --fast
"""


# ==========================================
# CELL 5: DQN Training - Short Run
# ==========================================
# Trains the DQN agent for 2000 episodes.
# Uses 1000 simulated users with Big Five personality profiles.
# No API key needed - runs entirely with the probability model.
# Takes ~40 seconds on Colab.
"""
!python train.py --episodes 2000
"""


# ==========================================
# CELL 6: View Training Results
# ==========================================
# Displays the 6-panel training convergence plot:
#   1. Reward per episode       2. Epsilon decay
#   3. Click/Report/ZPD rates   4. Action distribution heatmap
#   5. Avg NIST level          6. Training loss
"""
from IPython.display import Image, display
display(Image("plots/training_results.png", width=1200))
"""


# ==========================================
# CELL 7: DQN Training - Full Run (10,000 episodes)
# ==========================================
# This is the full training run described in the thesis.
# 10,000 episodes × 20 steps × 1000 users.
# Takes ~3-5 minutes on Colab. No API key needed.
"""
!python train.py --episodes 10000
"""


# ==========================================
# CELL 8: View Full Training Results
# ==========================================
"""
from IPython.display import Image, display
display(Image("plots/training_results.png", width=1200))

# Print final metrics
import json
import numpy as np

with open("checkpoints/training_log.json") as f:
    log = json.load(f)

print(f"Total Episodes: {len(log['episode_rewards'])}")
print(f"Final Epsilon: {log['epsilons'][-1]:.4f}")
print(f"Avg Reward (last 500): {np.mean(log['episode_rewards'][-500:]):.2f}")
print(f"Avg ZPD Rate (last 500): {np.mean(log['zpd_rates'][-500:]):.1%}")
print(f"Avg Click Rate (last 500): {np.mean(log['click_rates'][-500:]):.1%}")
print(f"Avg Report Rate (last 500): {np.mean(log['report_rates'][-500:]):.1%}")
"""


# ==========================================
# CELL 9: Full Pipeline with LLM (OPTIONAL)
# ==========================================
# ⚠️ REQUIRES: Cell 3 (API key must be set)
#
# This runs the FULL pipeline:
#   1. Builds ChromaDB vector store from data/processed/ (~2 min)
#   2. Initializes Groq LLM (Llama 3.3 70B)
#   3. DQN selects an action (NIST level + Cialdini principle)
#   4. Generator creates a phishing email via LLM + RAG context
#   5. Critic validates the email for safety + NIST alignment
#   6. Simulated user responds based on personality model
#   7. ZPD reward is computed
#
# Total runtime: ~3-5 minutes (mostly vector store building)
"""
!python main.py
"""


# ==========================================
# CELL 10: LLM Training (OPTIONAL, SLOW)
# ==========================================
# ⚠️ REQUIRES: Cell 3 (API key must be set)
#
# Trains with live LLM email generation.
# Each step makes 2 API calls (generate + critique).
# 100 episodes × 20 steps = 2000 API calls.
# Takes ~30-60 minutes due to API latency.
# The free Groq tier supports this but may hit rate limits.
"""
!python train.py --episodes 100 --with-llm
"""


# ==========================================
# CELL 11: Interactive Analysis
# ==========================================
# Explore what the trained agent learned.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '.')

# Load training log
with open("checkpoints/training_log.json") as f:
    log = json.load(f)

from src.config import NIST_LEVELS, CIALDINI_PRINCIPLES

# Print final stats
print("=" * 50)
print("  TRAINING RESULTS SUMMARY")
print("=" * 50)
print(f"  Total Episodes:    {len(log['episode_rewards'])}")
print(f"  Final Epsilon:     {log['epsilons'][-1]:.4f}")
print(f"  Avg Reward (last): {np.mean(log['episode_rewards'][-100:]):.2f}")
print(f"  Avg ZPD Rate:      {np.mean(log['zpd_rates'][-100:]):.1%}")
print(f"  Avg Click Rate:    {np.mean(log['click_rates'][-100:]):.1%}")
print(f"  Avg Report Rate:   {np.mean(log['report_rates'][-100:]):.1%}")

# Show what action combinations the agent prefers
action_counts = np.array(log['action_counts']).reshape(5, 6)
action_pct = action_counts / action_counts.sum() * 100

print(f"\n  Top 5 Action Selections:")
top_actions = np.argsort(action_counts.flatten())[::-1][:5]
for rank, a in enumerate(top_actions, 1):
    nist = NIST_LEVELS[a // 6]
    principle = CIALDINI_PRINCIPLES[a % 6]
    pct = action_pct.flatten()[a]
    print(f"    {rank}. NIST {nist} + {principle}: {pct:.1f}%")
"""


# ==========================================
# CELL 12: Test Agent on Specific Users
# ==========================================
# See what the DQN agent recommends for different personality types.
"""
import sys
sys.path.insert(0, '.')

from src.simulation.user_bots import SimulatedUser
from src.rl_tutor.dqn import DQNAgent
from src.config import NIST_LEVELS, CIALDINI_PRINCIPLES

# Load trained agent
agent = DQNAgent()
agent.load("checkpoints/dqn_agent_final.pt")

# Define test archetypes
archetypes = {
    "Anxious Intern":       {"openness": 0.4, "conscientiousness": 0.3, "extraversion": 0.3, "agreeableness": 0.6, "neuroticism": 0.9},
    "Diligent Manager":     {"openness": 0.6, "conscientiousness": 0.9, "extraversion": 0.6, "agreeableness": 0.7, "neuroticism": 0.3},
    "Social Butterfly":     {"openness": 0.7, "conscientiousness": 0.4, "extraversion": 0.9, "agreeableness": 0.8, "neuroticism": 0.4},
    "Skeptical Engineer":   {"openness": 0.8, "conscientiousness": 0.7, "extraversion": 0.3, "agreeableness": 0.3, "neuroticism": 0.2},
    "Compliant Executive":  {"openness": 0.5, "conscientiousness": 0.8, "extraversion": 0.7, "agreeableness": 0.9, "neuroticism": 0.5},
}

print("=" * 60)
print("  DQN AGENT RECOMMENDATIONS PER USER ARCHETYPE")
print("=" * 60)

for name, traits in archetypes.items():
    user = SimulatedUser(name=name, **traits)
    state = user.get_state_vector()

    # Get greedy action (no exploration)
    q_values = agent.get_q_values(state)
    best_action = q_values.argmax()
    nist = NIST_LEVELS[best_action // 6]
    principle = CIALDINI_PRINCIPLES[best_action % 6]

    print(f"\n  {name}")
    print(f"    Personality: O={traits['openness']}, C={traits['conscientiousness']}, "
          f"E={traits['extraversion']}, A={traits['agreeableness']}, N={traits['neuroticism']}")
    print(f"    → Agent picks: NIST {nist} + {principle} (Q={q_values[best_action]:.3f})")
"""


# ==========================================
# CELL 13: Regenerate Plots from Saved Log
# ==========================================
# If you want to regenerate the training plots without retraining.
"""
!python train.py --plot-only
from IPython.display import Image, display
display(Image("plots/training_results.png", width=1200))
"""


# ============================================================
# TROUBLESHOOTING
# ============================================================
#
# Q: "ModuleNotFoundError: No module named 'src'"
# A: Make sure you %cd into the Code/ directory first (Cell 1).
#
# Q: "GROQ_API_KEY not set. Falling back to fast mode."
# A: This is fine! Fast mode runs the DQN training without LLM.
#    Set the key in Cell 3 only if you want live email generation.
#
# Q: "UnicodeEncodeError: 'charmap' codec can't encode..."
# A: This only happens on Windows. On Colab (Linux) this won't occur.
#
# Q: "Rate limit exceeded" from Groq API
# A: The free tier has limits (~30 req/min). Wait a minute or
#    reduce --episodes. DQN training in fast mode is unaffected.
#
# Q: The vector store build is slow
# A: First build embeds 8,000 documents (~2 min on Colab).
#    Subsequent runs reuse the persisted chroma_db/ directory.
#
# Q: Can I use GPU on Colab?
# A: Yes! The DQN will automatically detect and use it.
#    Go to Runtime → Change runtime type → GPU (T4).
#    But honestly CPU is fast enough (~3 min for 10K episodes).
#
# ============================================================
