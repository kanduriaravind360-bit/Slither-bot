# Slither.io RL Bot

A reinforcement learning agent that plays the live game [Slither.io](https://slither.io) using only what it sees on the screen. It has no access to the game's internal data.

**Paper:** [Learning Adaptive Behaviour from Visual Perception in an Uninstrumented Multi-Agent Environment: A Slither.io Case Study](paper.pdf) (unpublished manuscript, 2026)

## Results

| Agent | Mean survival time |
|---|---|
| **PPO agent** (50 live games) | 362 ± 253 s |
| Rule-based agent (same vision pipeline) | about 170 ± 34 s |

- Trained for 1.55 million steps on the live game
- Runs in real time at 30–35 FPS
- Results come from a single training run, and survival time varies a lot between games

## How it works

1. **Capture** the game screen with DxCam.
2. **Detect** food, dead snake food, enemy snakes and walls with OpenCV.
3. **Build the observation:** the area around the snake is split into 64 sectors. Each sector has a score for food, dead snake food and threats. With the boost state and last steering direction, that makes 194 values.
4. **Stack 15 observations** (the 4 most recent, plus older ones up to 100 frames back), so the agent can sense motion and cope with short detection failures.
5. **Choose an action** with a PPO policy: 5 steering directions, each with or without boost.
6. **Control the game** by moving the mouse with PyAutoGUI.

Death is detected with optical flow: when most of the screen stops moving, the episode ends.

## What it learned

- Steers towards food and avoids snakes and walls
- Boosts to reach valuable dead snake food
- Sometimes boosts to escape nearby snakes

The reward and observation design may have encouraged some of these behaviours. The paper discusses this.

## Limitations

- Only tested on Slither.io, in low graphics mode
- Does not know its own length or its true heading
- Can miss enemy snakes when their outlines merge with its own, especially while boosting
- Struggles against aggressive players who cut it off or surround it

## Run it

You need Windows (DxCam only works there), Python, and Chrome or Brave. The script runs the model on an NVIDIA GPU. Without one, change `device="cuda"` to `device="cpu"` in `test_model2.py`.

1. Clone the repository and install the libraries:

   ```bash
   git clone https://github.com/kanduriaravind360-bit/slither-bot.git
   cd slither-bot
   pip install opencv-python numpy dxcam pyautogui pygetwindow stable-baselines3 gymnasium
   ```

2. Open Slither.io **before** running the script, set the graphics to **Low Quality**, and go **fullscreen**.
3. Run the trained model:

   ```bash
   python test_model2.py
   ```

4. To stop the bot, press **Alt + F4** while the game window is active.

## Files

| File | What it is |
|---|---|
| `paper.pdf` | The full paper |
| `env14.py` | The environment: vision, observations, reward and death detection |
| `main.py` | The earlier rule-based bot (no learning) |
| `trainslither14.py`, `trainslither15.py` | Training scripts |
| `test_model2.py` | Runs the trained agent |
| `Slitherppo_v2.12` | The trained model |
| `tensorboard_logs/` | Training logs |
| `Experiments/` | Earlier versions of the environment, models and training scripts |

## Author

Aravind Kanduri, B.Tech Mechanical Engineering, NIT Warangal

https://github.com/user-attachments/assets/9354c779-f257-4d7d-b9e9-6485f0ca88b7

