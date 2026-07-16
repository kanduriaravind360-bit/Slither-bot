# Slither Bot V2

A Computer Vision and Reinforcement Learning-based Slither.io bot built with Python, OpenCV, DxCam, Stable-Baselines3 (PPO), and PyAutoGUI.

## Features

- Real-time screen capture using DxCam
- Computer vision pipeline for food and threat detection
- Hybrid temporal frame stacking for improved motion understanding
- PPO-based reinforcement learning agent
- Tactical boost usage
- Dead snake food prioritization
- Improved threat avoidance and survival behavior
- Mouse control using PyAutoGUI
- Fully vision-based (no access to game internals)

## How It Works

1. Capture the game screen in real time.
2. Detect food pellets and dead snake food using computer vision.
3. Detect nearby snake bodies and walls.
4. Convert the environment into a sector-based observation space.
5. Stack observations across multiple time intervals.
6. Use a PPO policy to choose steering and boost actions.
7. Control the mouse and boost key to play the game autonomously.

## Technologies Used

- Python
- OpenCV
- NumPy
- DxCam
- PyAutoGUI
- Stable-Baselines3 (PPO)
- Gymnasium

## Current Capabilities

- Learns to survive for extended periods
- Uses boost tactically to reach valuable dead snake food
- Uses boost defensively in some dangerous situations
- Prioritizes survival over greed in many scenarios
- Generalizes across different multiplayer environments

## Current Limitations

- Does not explicitly know its own snake size.
- Does not explicitly know its own heading.
- Can struggle against highly aggressive human players performing rapid cut-offs or encirclement.
- Relies entirely on computer vision, making perception errors possible under difficult visual conditions.


## Version

Current release: **V2.12**

## How to Test

1. Download the `Slitherppo_v2.12` model.
2. Open `test_model2.py` and `env14.py`.
3. Launch Slither.io in Google Chrome or Brave.
4. Set the game to **Low Quality** and **Fullscreen**.
5. Run:

```bash
python test_model2.py
```
6. To stop the bot, press Alt + F4 while the game window is active.