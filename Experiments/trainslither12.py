from env12 import slitherenv

import gymnasium as gym
import numpy as np
from collections import deque

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback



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


env12 = DummyVecEnv([
    lambda: Monitor(
        SpacedFrameStack(
            slitherenv(),
            spacing=10,
            num_frames=11
        )
    )
])


checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./checkpoints8/",
    name_prefix="slither"
)
policy_kwargs = dict(
    net_arch=[512, 512, 256]
)
model = PPO(
    "MlpPolicy",
    env12,
    device="cuda",
    policy_kwargs=policy_kwargs,
    learning_rate=1.5e-4,
    n_steps=2048,
    batch_size=512,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1,
    n_epochs=5,
    tensorboard_log="./tensorboard_logs/"
)
model.learn(
    total_timesteps=1000000,
    callback=checkpoint_callback,
    tb_log_name="Slither"
)
model.save("Slitherppo_v2.11")