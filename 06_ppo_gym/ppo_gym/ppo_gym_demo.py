
import os
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# PPO with Gymnasium CartPole-v1
import os
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Linear(128, 1)
    def forward(self, x):
        x = self.shared(x)
        return self.actor(x), self.critic(x)

class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.values = []
    def clear(self):
        self.actions.clear()
        self.states.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.is_terminals.clear()
        self.values.clear()

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2, K_epochs=4):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()
    def select_action(self, state, memory):
        state = torch.FloatTensor(state).to(self.device)
        probs, value = self.policy_old(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        memory.states.append(state.cpu().numpy())
        memory.actions.append(action.item())
        memory.logprobs.append(dist.log_prob(action).item())
        memory.values.append(value.item())
        return action.item()
    def update(self, memory):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        old_states = torch.tensor(np.array(memory.states), dtype=torch.float32).to(self.device)
        old_actions = torch.tensor(memory.actions, dtype=torch.long).to(self.device)
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32).to(self.device)
        old_values = torch.tensor(memory.values, dtype=torch.float32).to(self.device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        for _ in range(self.K_epochs):
            probs, values = self.policy(old_states)
            dist = torch.distributions.Categorical(probs)
            entropy = dist.entropy().mean()
            new_logprobs = dist.log_prob(old_actions)
            ratios = torch.exp(new_logprobs - old_logprobs)
            advantages = rewards - values.squeeze()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = self.MseLoss(values.squeeze(), rewards)
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self.policy_old.load_state_dict(self.policy.state_dict())

def plot_rewards(rewards, save_dir):
    plt.figure()
    plt.plot(rewards)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('PPO on CartPole-v1')
    plt.savefig(os.path.join(save_dir, 'ppo_cartpole_rewards.png'))
    plt.close()

def main():
    # env = gym.make('CartPole-v1', render_mode='human')
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)
    agent = PPOAgent(state_dim, action_dim)
    memory = Memory()
    max_episodes = 500
    max_timesteps = 500
    log_interval = 10
    rewards_history = []
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        for t in range(max_timesteps):
            action = agent.select_action(state, memory)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            state = next_state
            episode_reward += reward
            if done:
                break
        agent.update(memory)
        memory.clear()
        rewards_history.append(episode_reward)
        if episode % log_interval == 0:
            avg_reward = np.mean(rewards_history[-log_interval:])
            logging.info(f'Episode {episode}\tAverage Reward: {avg_reward:.2f}')
    plot_rewards(rewards_history, save_dir)
    torch.save(agent.policy.state_dict(), os.path.join(save_dir, 'ppo_cartpole.pth'))
    logging.info('Training finished. Model and reward curve saved.')

if __name__ == '__main__':
    main()
