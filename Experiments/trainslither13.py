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
model = PPO.load(
    "checkpoints8/slither_1050000_steps.zip",
    env=env12,
    device='cuda',
    tensorboard_log="./tensorboard_logs/",
)
new_lr = 1e-4
model.learning_rate = new_lr
model.lr_schedule = lambda progress_remaining: new_lr
for param_group in model.policy.optimizer.param_groups:
    param_group['lr'] = new_lr
model.learn(
    total_timesteps=2000000,
    callback=checkpoint_callback,
    tb_log_name="Slithercontinues",
    reset_num_timesteps=False,
)
model.save("Slitherppo_v2.11")