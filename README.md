# OBELIX: The Warehouse Robot (CS780 Capstone)

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Version](https://img.shields.io/badge/version-1.0.0-green)

> An autonomous Reinforcement Learning agent trained to solve complex Partially Observable Markov Decision Processes (POMDPs) in a dynamic 2D warehouse environment.

## Table of Contents
- [About the Project](#about-the-project)
- [Features](#features)
- [Built With](#built-with)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
- [Model Architecture & Evolution](#model-architecture--evolution)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

---

## About the Project

This project focuses on training "OBELIX," a simulated warehouse robot, to perform a complex physical manipulation task: finding, intercepting, and pushing a target box to a boundary line. The environment is highly constrained; the robot operates using a limited 18-bit local sensor array and must navigate dynamic wall obstacles. 

The core challenge of this project is its progression from a fully observable environment to a complex **Partially Observable Markov Decision Process (POMDP)**. In the final difficulty level, the target box dynamically moves across the arena and periodically "blinks" out of existence, rendering the robot temporarily blind.

We successfully engineered an agent to solve this task by transitioning from value-based baseline methods to a fully scaled **Proximal Policy Optimization (PPO)** architecture equipped with a 72-dimensional temporal memory stack.

### Features
* **Progressive Difficulty Curriculum:** Scripts and environments designed to train agents across three distinct levels: Level 1 (Static Box), Level 2 (Blinking Box), and Level 3 (Moving + Blinking Box with Walls).
* **Multiple RL Implementations:** Includes full training pipelines for a Dueling Double Deep Q-Network (D3QN) and a Proximal Policy Optimization (PPO) Actor-Critic network.
* **Temporal Memory (Frame Stacking):** Implements a 4-frame (72-bit) sliding memory buffer to allow the agent to calculate object velocity and coast through sensor blindness.
* **Optimized GPU Training:** Features a highly optimized training script with pre-allocated GAE numpy arrays and persistent state checkpointing, allowing for continuous 5,000+ episode training runs.

### Built With
* Python 3.10
* [PyTorch](https://pytorch.org/) (Core Deep Learning Framework)
* NumPy (Optimized Matrix Operations)
* Codabench Environment API (Custom Physics Engine)

---
