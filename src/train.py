import random
import torch
from torch import nn
import gymnasium as gym
from src.agent import DuelingDQN, ReplayBuffer, device

def train_agent(num_episodes=1000, batch_size=64, gamma=0.99, lr=1e-3):
    env = gym.make("LunarLander-v3")
    action_dim = env.action_space.n
    state_dim = env.observation_space.shape[0]
    
    policy_net = DuelingDQN(action_dim, state_dim).to(device)
    target_net = DuelingDQN(action_dim, state_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    
    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    memory = ReplayBuffer(10000)
    
    epsilon = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.995
    target_update_frequencies = 10
    
    rewards_history = []
    best_reward = -float('inf')
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    action = policy_net(state_t).argmax(1).item()
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = truncated or terminated
            memory.push(state, action, reward, next_state, terminated)
            episode_reward += reward
            state = next_state
            
            if len(memory) > 100:
                states, actions, rewards, next_states, dones = memory.sample(batch_size)
                
                q_values = policy_net(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
                
                with torch.no_grad():
                    sample_actions = policy_net(next_states).argmax(-1)
                    next_q_values = target_net(next_states).gather(-1, sample_actions.unsqueeze(-1)).squeeze(-1)
                    expected_q_values = rewards + gamma * next_q_values * (1 - dones)
                    
                loss = loss_fn(q_values, expected_q_values)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 1)
                optimizer.step()
                
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        rewards_history.append(episode_reward)
        
        if episode_reward > best_reward and episode > 100:
            best_reward = episode_reward
            torch.save(policy_net.state_dict(), "best_agent.pth")
            
        if (episode + 1) % 10 == 0:
            print(f"Episode: {episode + 1} | Reward: {episode_reward:.2f} | Epsilon: {epsilon:.3f}")
            
        if (episode + 1) % target_update_frequencies == 0:
            target_net.load_state_dict(policy_net.state_dict())
            
    env.close()
    return rewards_history