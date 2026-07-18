"""
============================================================
Adaptive Phishing Simulator - Central Configuration
============================================================
All hyperparameters, model names, and constants used across
the system are defined here for easy tuning.
"""

import os

# ==============================================================
# LLM Configuration
# ==============================================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.7          # Creativity for email generation
LLM_MAX_TOKENS = 1024          # Max output tokens per generation
LLM_MAX_RETRIES = 3            # Critic rejection retry limit

# ==============================================================
# Embedding & RAG Configuration
# ==============================================================
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = "./chroma_db"
RAG_TOP_K = 3                  # Number of documents to retrieve

# ==============================================================
# NIST Phish Scale Configuration
# ==============================================================
NIST_LEVELS = [1, 2, 3, 4, 5]

# Mapping: NIST Level -> approximate cue count for the Generator
NIST_CUE_MAP = {
    1: {"cue_count": 15, "cue_category": "Many",  "description": "Very Easy - Obvious red flags"},
    2: {"cue_count": 11, "cue_category": "Some",  "description": "Easy - Minor formatting issues"},
    3: {"cue_count": 7,  "cue_category": "Some",  "description": "Medium - Plausible but detectable"},
    4: {"cue_count": 3,  "cue_category": "Few",   "description": "Hard - Strong premise, few cues"},
    5: {"cue_count": 1,  "cue_category": "Few",   "description": "Very Hard - Nearly undetectable"},
}

# ==============================================================
# Cialdini's Principles of Influence
# ==============================================================
CIALDINI_PRINCIPLES = [
    "Authority",
    "Scarcity",
    "Social_Proof",
    "Reciprocity",
    "Commitment",
    "Liking",
]

# ==============================================================
# RL / DQN Configuration
# ==============================================================
# Action space: 5 NIST levels × 6 Cialdini principles = 30 actions
ACTION_SPACE_SIZE = len(NIST_LEVELS) * len(CIALDINI_PRINCIPLES)  # 30

# State space: 5 Big Five traits + 5 recent interaction results
STATE_DIM = 10

# DQN Network Architecture
DQN_HIDDEN_1 = 128             # First hidden layer neurons
DQN_HIDDEN_2 = 64              # Second hidden layer neurons

# Training Hyperparameters
GAMMA = 0.99                   # Discount factor (future reward weight)
LR = 0.001                     # Adam optimizer learning rate
EPSILON_START = 1.0            # Initial exploration rate
EPSILON_END = 0.01             # Minimum exploration rate
EPSILON_DECAY = 0.995          # Multiplicative decay per episode
REPLAY_BUFFER_SIZE = 50_000    # Experience replay buffer capacity
BATCH_SIZE = 64                # Mini-batch size for DQN updates
TARGET_UPDATE = 10             # Sync target network every N episodes

# ==============================================================
# Simulation Configuration
# ==============================================================
NUM_SIMULATED_USERS = 1_000    # Number of user bots (Phase 4B: 1,000)
NUM_EPISODES = 10_000          # Total training episodes (Phase 4B: 10,000)
STEPS_PER_EPISODE = 20         # Interactions per user per episode

# ==============================================================
# Data Paths
# ==============================================================
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"

# Synthetic data (hardcoded fallback)
ENRON_SYNTHETIC_PATH = os.path.join(DATA_PROCESSED_DIR, "enron_synthetic.json")
PHISH_SYNTHETIC_PATH = os.path.join(DATA_PROCESSED_DIR, "phish_synthetic.json")

# Real parsed data (from Kaggle downloads)
ENRON_CLEAN_PATH = os.path.join(DATA_PROCESSED_DIR, "enron_clean.json")
PHISH_CLEAN_PATH = os.path.join(DATA_PROCESSED_DIR, "phish_clean.json")

NIST_LABELED_PATH = os.path.join(DATA_PROCESSED_DIR, "nist_labeled.json")


def get_dataset_paths():
    """
    Auto-detect which datasets to use.
    Prefers real cleaned data over synthetic fallback.

    Returns:
        Tuple of (enron_path, phish_path, is_real_data)
    """
    has_real_enron = os.path.exists(ENRON_CLEAN_PATH)
    has_real_phish = os.path.exists(PHISH_CLEAN_PATH)

    if has_real_enron and has_real_phish:
        return ENRON_CLEAN_PATH, PHISH_CLEAN_PATH, True
    elif has_real_enron:
        return ENRON_CLEAN_PATH, PHISH_SYNTHETIC_PATH, False
    elif has_real_phish:
        return ENRON_SYNTHETIC_PATH, PHISH_CLEAN_PATH, False
    else:
        return ENRON_SYNTHETIC_PATH, PHISH_SYNTHETIC_PATH, False


# Active dataset paths (auto-detected at import time)
ENRON_DATA_PATH, PHISH_DATA_PATH, USING_REAL_DATA = get_dataset_paths()

# ==============================================================
# Visualization
# ==============================================================
PLOT_ROLLING_WINDOW = 50       # Rolling average window for reward plots
SAVE_PLOTS = True              # Save plots to disk
PLOT_DIR = "plots"

