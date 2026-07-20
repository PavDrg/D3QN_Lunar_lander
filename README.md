# LunarLander-v3 Resolution via Dueling Double DQN (PyTorch)

This repository contains a clean, modular PyTorch implementation of a **Dueling Double Deep Q-Network (D3QN)** trained to master the `LunarLander-v3` environment from Gymnasium.

## 🚀 Agent Performance

![Lunar Lander Solution](assets/agent_demo.gif)

*The trained agent consistently executes smooth, controlled landings inside the designated pad.*

---

## 🧠 Architecture Details & D3QN Deep Dive

To achieve stable convergence and mitigate common Reinforcement Learning issues, this project implements two powerful enhancements over standard DQN:

### 1. Dueling Network Architecture
Instead of directly estimating the Q-values for all actions, the network branches into two separate streams after the shared feature extractor:
* **Value Stream $V(s)$:** Estimates the absolute goodness of being in a particular state.
* **Advantage Stream $A(s, a)$:** Determines the relative importance of each action compared to others in that state.

They are combined using a stable aggregation function to calculate the final Q-value:
$$Q(s, a) = V(s) + \left( A(s, a) - \frac{1}{|A|} \sum_{a'} A(s, a') \right)$$
*Subtracting the mean of the advantages helps identifiable states and ensures unique identifiability of $V(s)$ and $A(s, a)$.*

### 2. Double DQN (DDQN) Update
To prevent the **overestimation bias** inherent in classic DQN, the action selection is decoupled from the action evaluation:
1. The **Policy Network** selects the best next action: $a^* = \arg\max_{a} Q_{policy}(s', a)$
2. The **Target Network** evaluates the value of this action: $Q_{target}(s', a^*)$

---

## 📂 Project Structure

The repository is organized as follows:
* `src/agent.py` — Deep learning components (`ReplayBuffer` and the dual-stream `DuelingDQN` neural network using LayerNorm and GELU).
* `src/train.py` — Core RL training loop logic implementing the Double DQN loss calculation and epsilon-decay.
* `main.py` — Entry point to kick off training, generate history plots, and record evaluation videos.
* `assets/` — Visual assets including training curves and execution animations.

---

## 📈 Training Progress

Below is the training curve showing the total reward per episode alongside a 50-episode moving average.

![Training Plot](assets/training_plot.png)

---


