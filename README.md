# Snake AI — Deep Q-Learning (Reinforcement Learning)

A Snake game where an AI agent learns to play on its own using Deep Q-Learning (DQN). Built with Python, PyTorch, and Pygame. No prior ML experience needed to run it.

---

## Demo

> The agent starts by moving randomly, then progressively learns to chase food and avoid walls over ~100–200 games.

<img width="1536" height="864" alt="HelloSnake_Demo" src="https://github.com/user-attachments/assets/cac882b7-a638-4ef1-9dd4-5e358fddee12" />

---

## How it works

This project uses **Deep Q-Learning**, a Reinforcement Learning algorithm where an agent learns by trial and error:

1. **Observe** — the agent sees 11 values describing the game state (danger nearby, snake direction, food location)
2. **Act** — it picks an action: go straight, turn right, or turn left
3. **Reward** — it gets +10 for eating food, -10 for dying, and 0 otherwise
4. **Learn** — a neural network updates its weights to predict better actions next time

Over hundreds of games, the agent goes from moving randomly to actively hunting food while avoiding walls.

### Architecture

```
State (11 values)
      ↓
Linear Layer (256 neurons) + ReLU
      ↓
Linear Layer (3 outputs)
      ↓
Q-values → pick best action
```

### State representation (11 booleans)

| Index | Meaning |
|-------|---------|
| 0 | Danger straight ahead |
| 1 | Danger to the right |
| 2 | Danger to the left |
| 3–6 | Current direction (left / right / up / down) |
| 7–10 | Food position relative to head (left / right / up / down) |

---

## Project structure

```
snake-rl/
├── game.py          # Pygame snake environment
├── model.py         # Neural network + Q-Trainer
├── agent.py         # RL agent (state, memory, decisions)
├── train.py         # Main training loop
├── plotter.py       # Live score chart
├── model.pth        # Saved model weights (generated after training)
├── requirements.txt
└── README.md
```

---

## Getting started

### Prerequisites

- Python 3.10 or higher
- A CPU is enough — no GPU required

### Installation

```bash
# Clone the repo
git clone https://github.com/ahmed-mannan/HelloSnake.git
cd snake-rl

# Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run training

```terminal
python train.py
```

A Pygame window opens showing the snake playing in real time. A separate matplotlib chart tracks the score and rolling average as training progresses.

The best model is automatically saved to `model.pth` whenever a new high score is reached.

---

## Results

| Metric | Value |
|--------|-------|
| Games to first improvement | ~50 |
| Average score after 200 games | 20–40 |
| Best score achieved | varies |

Training on a low-end CPU typically takes 20–40 minutes for 200 games.

---

## Key concepts

**Deep Q-Learning (DQN)** — combines Q-Learning (a classic RL algorithm) with a neural network to handle complex state spaces.

**Bellman Equation** — the core update rule:
```
Q(state, action) = reward + γ × max(Q(next_state, all_actions))
```

**Epsilon-greedy** — early in training the agent acts randomly (explores), gradually shifting to using its learned policy (exploits).

**Experience Replay** — the agent stores 100,000 past experiences and trains on random batches of 1,000, which stabilizes learning.

---

## Dependencies

```
pygame
torch
numpy
matplotlib
ipython
```

Install all with:
```terminal
pip install -r requirements.txt
```

---

## What I learned

- How reinforcement learning agents interact with an environment
- Implementing Deep Q-Learning from scratch with PyTorch
- Experience replay and epsilon-greedy exploration
- Training and saving neural network models

---

## Resources

- [AlphaGo Documentary](https://www.youtube.com/watch?v=WXuK6gekU1Y) — the inspiration for this project
- [Deep Q-Learning paper (Mnih et al., 2015)](https://www.nature.com/articles/nature14236)
- [PyTorch documentation](https://pytorch.org/docs/)
- [Pygame documentation](https://www.pygame.org/docs/)

---

