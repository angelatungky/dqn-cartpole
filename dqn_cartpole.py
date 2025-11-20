import random
import math
from collections import deque

import gym
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ======================
# 1. Hyper-parameters
# ======================
GAMMA = 0.99             # discount factor
LR = 1e-3                # learning rate
BATCH_SIZE = 64
BUFFER_SIZE = 50_000
TARGET_UPDATE_FREQ = 10  # how often (in episodes) to copy weights to target net
MAX_EPISODES = 500
MAX_STEPS_PER_EPISODE = 500

EPS_START = 1.0          # initial epsilon for ε-greedy
EPS_END = 0.05           # minimum epsilon
EPS_DECAY = 400          # larger = slower decay

SEED = 42                # for reproducibility


# ======================
# 2. Replay Buffer
# ======================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # state / next_state are 1D tensors of shape (4,)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.stack(states)                       # (B, 4)
        next_states = torch.stack(next_states)             # (B, 4)
        actions = torch.tensor(actions, dtype=torch.long)  # (B,)
        rewards = torch.tensor(rewards, dtype=torch.float32)  # (B,)
        dones = torch.tensor(dones, dtype=torch.float32)   # (B,)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# ======================
# 3. Q-Network
# ======================
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Simple 2-layer MLP, no dropout (stable for CartPole)
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_values = self.out(x)
        return q_values


# ======================
# 4. Epsilon schedule
# ======================
def get_epsilon(step):
    # classic exponential decay
    return EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * step / EPS_DECAY)


# ======================
# 5. Training function
# ======================
def train_dqn():
    # ---- environment ----
    env = gym.make("CartPole-v1")

    # new style seeding (gym / gymnasium >= 0.21)
    env.reset(seed=SEED)
    try:
        env.action_space.seed(SEED)
    except AttributeError:
        pass

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- networks ----
    policy_net = QNetwork(state_dim, action_dim).to(device)
    target_net = QNetwork(state_dim, action_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()  # we never backprop through target_net

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay_buffer = ReplayBuffer(BUFFER_SIZE)

    # ---- training loop ----
    all_rewards = []
    global_step = 0

    for episode in range(1, MAX_EPISODES + 1):
        reset_result = env.reset()
        # gym < 0.26 returns state; gymnasium returns (state, info)
        if isinstance(reset_result, tuple):
            state = reset_result[0]
        else:
            state = reset_result

        state = torch.tensor(state, dtype=torch.float32, device=device)
        episode_reward = 0

        for t in range(MAX_STEPS_PER_EPISODE):
            global_step += 1

            # ε-greedy action selection
            epsilon = get_epsilon(global_step)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q_vals = policy_net(state.unsqueeze(0))  # (1, action_dim)
                    action = q_vals.argmax(dim=1).item()

            # environment step (support both gym & gymnasium APIs)
            step_result = env.step(action)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result

            next_state_t = torch.tensor(next_state, dtype=torch.float32, device=device)
            episode_reward += reward

            # store transition
            replay_buffer.push(
                state,
                action,
                reward,
                next_state_t,
                float(done)
            )

            state = next_state_t

            # ---- optimization step ----
            if len(replay_buffer) >= BATCH_SIZE:
                states_b, actions_b, rewards_b, next_states_b, dones_b = replay_buffer.sample(BATCH_SIZE)

                states_b = states_b.to(device)
                next_states_b = next_states_b.to(device)
                actions_b = actions_b.to(device)
                rewards_b = rewards_b.to(device)
                dones_b = dones_b.to(device)

                # current Q(s,a)
                q_values = policy_net(states_b).gather(1, actions_b.unsqueeze(1)).squeeze(1)

                # target Q values
                with torch.no_grad():
                    next_q_values = target_net(next_states_b).max(dim=1)[0]
                    targets = rewards_b + GAMMA * next_q_values * (1.0 - dones_b)

                loss = F.mse_loss(q_values, targets)

                optimizer.zero_grad()
                loss.backward()
                # optional gradient clipping for stability
                nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
                optimizer.step()

            if done:
                break

        all_rewards.append(episode_reward)

        # update target network periodically
        if episode % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # print some info
        if episode % 10 == 0:
            recent_avg = np.mean(all_rewards[-10:])
            print(f"Episode {episode:4d} | Reward: {episode_reward:5.1f} | "
                  f"Last 10 avg: {recent_avg:6.2f} | epsilon: {epsilon:.3f}")

    env.close()

    # save model
    torch.save(policy_net.state_dict(), "dqn_cartpole_model.pt")
    print("Model saved to dqn_cartpole_model.pt")

    # plot rewards
    plt.figure(figsize=(8, 5))
    plt.plot(all_rewards, label="Reward per episode")
    if len(all_rewards) >= 20:
        window = 20
        moving_avg = np.convolve(all_rewards, np.ones(window)/window, mode="valid")
        plt.plot(range(window-1, len(all_rewards)), moving_avg, label=f"{window}-episode moving avg")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("DQN on CartPole-v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dqn_cartpole_rewards.png")
    plt.show()

    return policy_net


# ======================
# 6. Visual evaluation
# ======================
def watch_trained_agent(policy_net, episodes=5):
    """
    Run a few episodes with a window showing the CartPole animation.
    Works with newer Gym versions using render_mode='human'.
    """
    # IMPORTANT: use render_mode="human"
    env = gym.make("CartPole-v1", render_mode="human")
    device = next(policy_net.parameters()).device

    for ep in range(episodes):
        reset_result = env.reset()
        # gym >=0.26 returns (obs, info)
        if isinstance(reset_result, tuple):
            state = reset_result[0]
        else:
            state = reset_result

        state = torch.tensor(state, dtype=torch.float32, device=device)
        total_reward = 0.0
        done = False

        while not done:
            # With render_mode="human", step() automatically updates the window.
            with torch.no_grad():
                q_vals = policy_net(state.unsqueeze(0))
                action = q_vals.argmax(dim=1).item()

            step_result = env.step(action)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_result

            total_reward += reward
            state = torch.tensor(next_state, dtype=torch.float32, device=device)

        print(f"[Watch] Episode {ep+1}: total reward = {total_reward:.1f}")

    env.close()



if __name__ == "__main__":
    trained_policy = train_dqn()
    # after training finishes, run a few episodes with visualization
    watch_trained_agent(trained_policy, episodes=3)
