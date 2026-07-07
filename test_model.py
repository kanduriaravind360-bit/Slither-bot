from env9 import slitherenv
import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from collections import deque

class SpacedFrameStack(gym.Wrapper):
    def __init__(self, env, spacing=10, num_frames=11):
        super().__init__(env)
        self.spacing = spacing
        self.num_frames = num_frames
        self.history = deque(
            maxlen=(num_frames - 1) * spacing + 1
        )
        old_space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.tile(old_space.low, num_frames),
            high=np.tile(old_space.high, num_frames),
            dtype=np.float32
        )
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.history.clear()
        for _ in range(self.history.maxlen):
            self.history.append(obs.copy())
        return self._get_stacked_obs(), info
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.history.append(obs.copy())
        return (
            self._get_stacked_obs(),
            reward,
            terminated,
            truncated,
            info
        )
    def _get_stacked_obs(self):
        history_list = list(self.history)
        selected = []
        for i in range(self.num_frames):
            index = -1 - i * self.spacing
            selected.append(
                history_list[index]
            )
        return np.concatenate(selected).astype(np.float32)

env9 = DummyVecEnv([
    lambda: Monitor(
        SpacedFrameStack(
            slitherenv(),
            spacing=10,
            num_frames=11
        )
    )
])
from stable_baselines3 import PPO
policy_kwargs = dict(
    net_arch=[512, 512, 256]
)
model = PPO.load(
    "checkpoints6/slither_1050000_steps.zip",
    env=env9,
    device="cuda",
    policy_kwargs=policy_kwargs,
)
obs = env9.reset()
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env9.step(action)
    if done:
        obs = env9.reset()