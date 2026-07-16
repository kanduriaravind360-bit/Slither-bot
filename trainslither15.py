from env14 import slitherenv

import gymnasium as gym
import numpy as np
from collections import deque

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback



class HybridFrameStack(gym.Wrapper):
    def __init__(self, env, frame_offsets):
        super().__init__(env)
        self.frame_offsets = sorted(frame_offsets)
        self.history = deque(
            maxlen=max(self.frame_offsets) + 1
        )
        old_space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.tile(old_space.low, len(self.frame_offsets)),
            high=np.tile(old_space.high, len(self.frame_offsets)),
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
        for offset in self.frame_offsets:
            selected.append(
                history_list[-1 - offset]
            )
        return np.concatenate(selected).astype(np.float32)


frame_offsets = [
    0,
    1,
    2,
    3,
    5,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100
]

env14 = DummyVecEnv([
    lambda: Monitor(
        HybridFrameStack(
            slitherenv(),
            frame_offsets=frame_offsets
        )
    )
])

checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./checkpoints10/",
    name_prefix="slither"
)
model = PPO.load(
    "checkpoints10/slither_1550000_steps.zip",
    env=env14,
    device='cuda',
    tensorboard_log="./tensorboard_logs/",
)
new_lr = 5e-5
model.learning_rate = new_lr
model.lr_schedule = lambda progress_remaining: new_lr
for param_group in model.policy.optimizer.param_groups:
    param_group['lr'] = new_lr
model.learn(
    total_timesteps=2048,
    callback=checkpoint_callback,
    tb_log_name="Slitherv2_continuedagain",
    reset_num_timesteps=False,
)
model.save("Slitherppo_v2.12")