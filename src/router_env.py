# Gym environment on top of a score table. Guide: steps D2-D3.
# action = which expert (0..5)
# reward = -(error of that expert - average error of the 6 experts at this window + lambda * switch) / average error
# (switch = 1 if the choice changed). Subtracting the window's own average does not change which policy is best,
# it only removes the 'this window was hard for everybody' noise.
# lambda is in units of the average expert error, so the same grid works for both datasets.
# No LSTM runs here: the reward is just a lookup in the table.
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RouterEnv(gym.Env):
    def __init__(self, feats, table, lam, episode_len=256, seed=0, subtract_mean=True):
        # feats [n, 13] and table [n, 6] of the windows the router may train on
        self.feats = feats
        self.table = table
        self.lam = lam
        self.subtract_mean = subtract_mean              # False = the first version of the reward
        self.episode_len = episode_len
        self.n_experts = table.shape[1]
        self.scale = table.mean()                       # average error, used to scale the reward
        self.rng = np.random.RandomState(seed)
        self.action_space = spaces.Discrete(self.n_experts)
        self.observation_space = spaces.Box(-np.inf, np.inf, (feats.shape[1] + self.n_experts,), np.float32)

    def obs(self):
        prev = np.zeros(self.n_experts, dtype=np.float32)
        if self.prev >= 0:
            prev[self.prev] = 1
        t = min(self.t, len(self.feats) - 1)            # after the last step the observation is not used
        return np.concatenate([self.feats[t], prev]).astype(np.float32)

    def reset(self, seed=None, options=None):
        # start at a random window and walk forward in time
        last_start = len(self.table) - self.episode_len
        self.t = self.rng.randint(0, last_start + 1)
        self.stop = self.t + self.episode_len
        self.prev = -1
        return self.obs(), {}

    def step(self, action):
        switch = 1.0 if (self.prev >= 0 and action != self.prev) else 0.0
        row = self.table[self.t]
        base = row.mean() if self.subtract_mean else 0.0
        reward = -(row[action] - base + self.lam * self.scale * switch) / self.scale
        self.prev = int(action)
        self.t += 1
        done = self.t >= self.stop
        return self.obs(), float(reward), done, False, {}


def run_router(model, feats, table):
    # walk through the windows in time order with the frozen policy, return the chosen experts
    n_experts = table.shape[1]
    prev = -1
    choices = []
    for t in range(len(table)):
        one_hot = np.zeros(n_experts, dtype=np.float32)
        if prev >= 0:
            one_hot[prev] = 1
        obs = np.concatenate([feats[t], one_hot]).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        prev = int(action)
        choices.append(prev)
    return np.array(choices)
