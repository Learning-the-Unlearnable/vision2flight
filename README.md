# vision2flight

RGB-D path planning for autonomous drones using a pre-trained vision-language model and a reinforcement learning controller.

## Overview

vision2flight explores whether a drone can navigate around obstacles and complete assigned tasks using a vision-language model (VLM) for path planning and a learned flight controller for path following.

The VLM receives a task in natural language, an RGB-D image, the drone's current state, and its exact dimensions. The depth channel provides information about the distance to surrounding objects. The VLM proposes a geometric path as a sequence of 3D waypoints without specifying speeds or arrival times.

A feasibility checker tests whether the drone fits along the proposed path. If a segment fails, the checker describes the problem in text. The VLM receives this feedback at runtime and proposes revised waypoints. Its weights remain fixed.

The VLM uses a receding horizon. It plans a limited distance ahead and updates the path using new observations as the drone moves forward.

Only the flight controller is trained. It learns through reinforcement learning (RL) in simulation to follow the reference path and compensate for disturbances.

## Research Objective

Can a drone use a pre-trained VLM and an RL flight controller to navigate through obstacles and complete tasks given in natural language? How close can the system come to real-time operation?

## Methodology

### Stage 1 — Flight Controller Training

1. Generate reference paths with varying lengths, curvatures, and altitude changes.
2. Train the controller in simulation to follow each path using the drone's state and upcoming waypoints.
3. Introduce disturbances during training so the controller learns to recover from deviations.
4. Use the trained controller for flight execution.

### Stage 2 — Path Planning and Flight Execution

1. Provide the pre-trained VLM with the task, drone dimensions, current state, and RGB-D observation.
2. Request a sequence of 3D waypoints for the current planning horizon.
3. Check the proposed path against the drone's dimensions and observed obstacles.
4. If the path is infeasible, return a textual explanation to the VLM and check the revised waypoints.
5. Let the controller follow the first section of the accepted path.
6. Update the VLM's observations and repeat the planning cycle as the drone progresses toward the goal.

## Reward Function

The reward function applies only to the flight controller during training. It rewards progress along the reference path and stable flight while penalizing deviations, abrupt control inputs, and loss of control.

The VLM uses the feasibility checker's messages as context for its next prediction. No model parameters are updated during flight.

## Evaluation

The experiment will test whether the drone can navigate an obstacle course and complete an assigned task in simulation. Each task will have a specific success condition. For the warehouse task, the drone must pass through the doorway without a collision and hold position above the correct landing pad.

The evaluation will measure the following outcomes across repeated runs.

- **Obstacle navigation:** How often does the drone pass the required obstacles without a collision?
- **Task completion:** How often does the drone satisfy all conditions of the instruction?
- **Completion time:** How long does the drone take to complete a successful run?
- **Planning latency:** How much wall-clock time elapses from capturing an RGB-D observation to receiving a feasible path, including any feedback and revisions?
- **Controller latency:** How much wall-clock time elapses from receiving a state update to issuing a control command?

To assess real-time performance, we will compare planning latency with the time available before the drone reaches the end of its current path. We will also measure how often the controller issues a command within its required update interval. These measurements will show whether the drone can keep moving while the VLM replans and how often it must wait for new waypoints.

## Proposed Tech Stack

- Python
- PyTorch
- A pre-trained vision-language model
- A physics simulator with drone dynamics and onboard RGB-D rendering

## Roadmap

- [ ] Set up the drone simulation and onboard RGB-D camera
- [ ] Generate reference paths for controller training
- [ ] Train the RL flight controller to follow paths under disturbances
- [ ] Integrate the pre-trained VLM for receding-horizon path planning
- [ ] Implement feasibility checks and textual feedback
- [ ] Connect the planner and flight controller in simulation
- [ ] Evaluate obstacle navigation, task completion, and real-time performance

## Project Status

Research prototype — under development.