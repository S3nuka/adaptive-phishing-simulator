# Adaptive Phishing Simulator (RL + LLM + RAG)

An adaptive cybersecurity training simulator that combines a **PyTorch Deep Q-Network (DQN)** tutor, **Zone of Proximal Development (ZPD)** reward shaping, **ChromaDB RAG**, and **LangChain / Groq LLM** Generator–Critic agents to dynamically calibrate phishing simulations to individual user profiles.

![DQN Training Convergence Results](Code/plots/training_results.png)

## System Architecture

```text
Simulated User (Big Five OCEAN Profile + History)
        │
        ▼
  Gymnasium Environment (10-dim state)
        │
        ▼
  PyTorch DQN Tutor  ──► Selects Action (5 NIST Levels × 6 Cialdini Principles = 30 actions)
        │
        ├──► Fast Mode: Probabilistic response simulation for rapid RL training
        └──► Full LLM Mode:
               ├── ChromaDB RAG (all-MiniLM-L6-v2) retrieves realistic email context
               ├── Generator Agent (Groq / llama-3.3-70b-versatile) drafts phishing email
               └── Critic Agent validates NIST cue density & Cialdini alignment (retry loop)
        │
        ▼
  ZPD Reward Function (Vygotsky)  ──► Updates DQN Replay Buffer & Target Network
```

## Key Components
- **Deep Q-Network Tutor (`Code/src/rl_tutor/`):** PyTorch MLP (`10 → 128 → 64 → 30`) with experience replay, target network updates, and epsilon-greedy exploration across a 30-action space (**NIST Phish Scale Levels 1–5** × **6 Cialdini Principles of Influence**).
- **ZPD Reward Shaping (`Code/src/rl_tutor/reward.py`):** Optimizes for *learning* rather than raw click or report rates — rewarding the "sweet spot" (`hesitated_reported: +10.0`, `hesitated_clicked: +2.0`) while asymmetrically penalizing frustration (`clicked: -1.0`) and boredom (`reported: -0.5`).
- **Simulated User Population (`Code/src/simulation/user_bots.py`):** Big Five (OCEAN) personality-driven user personas modeling susceptibility, hesitation, and learning progression.
- **Generator–Critic LLM Pipeline (`Code/src/llm_agents/`):** LangChain + Groq (`llama-3.3-70b-versatile`) email generation grounded via **ChromaDB** (`all-MiniLM-L6-v2` embeddings) with automated critic verification.
- **Data Pipeline (`Code/src/data_pipeline/`):** Parsers and NIST cue labelers for Enron / phishing datasets with automatic synthetic data fallback.

## Project Structure

```text
Code/
├── main.py                # End-to-end demo orchestrator (fast & full LLM modes)
├── train.py               # DQN training loop & convergence plot generator
├── colab_setup.py         # Google Colab helper cells
├── requirements.txt       # Python dependencies
├── checkpoints/           # Saved DQN weights & training logs
├── plots/                 # Generated convergence & action heatmap plots
└── src/
    ├── config.py          # Hyperparameters, NIST scale, Cialdini principles
    ├── data_pipeline/     # Enron/phishing parsers, NIST labeler, synthetic fallback
    ├── rag_engine/        # ChromaDB vector store & Sentence-Transformers
    ├── llm_agents/        # Generator & Critic agents (LangChain + Groq)
    ├── rl_tutor/          # Gymnasium env, PyTorch DQN, ZPD reward function
    └── simulation/        # Big Five personality simulated user bots
```

## Quick Start

1. **Install dependencies (Python 3.10+)**
   ```bash
   cd Code
   pip install -r requirements.txt
   ```

2. **Run a fast demo episode (no API key required)**
   ```bash
   python main.py --fast
   ```

3. **Run full DQN training & generate plots**
   ```bash
   python train.py --episodes 500
   ```

4. **Run with full LLM + RAG email generation (optional)**
   Set your [Groq](https://console.groq.com/) API key as an environment variable:
   ```bash
   export GROQ_API_KEY="your_groq_api_key"
   python main.py
   ```

## Tech Stack
- **Deep Learning & RL:** PyTorch, Gymnasium, NumPy
- **LLM & RAG:** LangChain, Groq (`llama-3.3-70b-versatile`), ChromaDB, Sentence-Transformers
- **Data & Visualization:** Pandas, Matplotlib, tqdm

## Disclaimer
This project was built strictly for **defensive cybersecurity research and educational phishing awareness training** in a simulated environment.

## License
[MIT](LICENSE)
