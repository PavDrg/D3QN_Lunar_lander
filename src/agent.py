import random
from collections import deque
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ReplayBuffer:
    def __init__(self, max_len):
        self.buffer = deque(maxlen=max_len)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def __len__(self):
        return len(self.buffer)
        
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (
            torch.FloatTensor(state).to(device),
            torch.LongTensor(action).to(device),
            torch.FloatTensor(reward).to(device),
            torch.FloatTensor(next_state).to(device),
            torch.FloatTensor(done).to(device)
        )

class DuelingDQN(nn.Module):
    def __init__(self, action_dim, state_dim):
        super().__init__()
        self.features_branch = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.value_branch = nn.Sequential(
            nn.Linear(128, 1)
        )
        self.advantage_branch = nn.Sequential(
            nn.Linear(128, action_dim)
        )
        
    def forward(self, x):
        features = self.features_branch(x)
        values = self.value_branch(features)
        advantages = self.advantage_branch(features)
        return values + (advantages - advantages.mean(-1, keepdim=True))