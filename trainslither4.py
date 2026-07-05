from env4 import slitherenv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecFrameStack

env4 = DummyVecEnv([
    lambda: Monitor(slitherenv())
])
env4 = VecFrameStack(env4, 4)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./checkpoints3/",
    name_prefix="slither"
)
model = PPO.load(
    "checkpoints3/slither_2100000_steps.zip",
    env=env4,

    device='cuda',
)
model.learn(total_timesteps=2000000, callback=checkpoint_callback, reset_num_timesteps=False)
model.save("Slitherppo_v2.4")