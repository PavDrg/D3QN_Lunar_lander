import os
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd
from gymnasium.wrappers import RecordVideo

from src.agent import DuelingDQN, device
from src.train import train_agent

def main():
    
    os.makedirs("assets", exist_ok=True)
    
    print("--- Starting Training ---")
    rewards = train_agent(num_episodes=1000)
    print("Training finished!")
    
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, color='blue', label='Episode Reward')
    smooth_rewards = pd.Series(rewards).rolling(window=50, min_periods=1).mean()
    plt.plot(smooth_rewards, color='red', linewidth=2, label='Moving Average (50 eps)')
    plt.title('Dueling Double DQN Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig('assets/training_plot.png', bbox_inches='tight')
    plt.close()
    print("Training plot saved to assets/training_plot.png")
    
   
    print("\n--- Recording Evaluation Video ---")
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RecordVideo(env, video_folder="assets", name_prefix="eval", episode_trigger=lambda x: True)
    
    action_dim = env.action_space.n
    state_dim = env.observation_space.shape[0]
    
   
    agent = DuelingDQN(action_dim, state_dim).to(device)
    if os.path.exists("best_agent.pth"):
        agent.load_state_dict(torch.load("best_agent.pth"))
    agent.eval()
    
    for episode in range(3):
        state, _ = env.reset()
        done = False
        ep_reward = 0
        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = agent(state_t).argmax(1).item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        print(f"Evaluation Episode {episode + 1} Reward: {ep_reward:.2f}")
        
    env.close()
    print("Videos saved to assets folder. You can now convert the mp4 to gif!")

if __name__ == "__main__":
    main()