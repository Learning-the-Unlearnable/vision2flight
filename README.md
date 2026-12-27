# vision2flight

RGB-D path planning for autonomous drones using a pre-trained vision-language model and a reinforcement learning controller.

## Overview

vision2flight explores whether a drone can navigate around obstacles and complete assigned tasks using a vision-language model (VLM) for path planning and a learned flight controller for path following.

On the freight courses, the VLM receives a task in natural language, an annotated RGB image, sampled depth and a relative goal. On the rings and slalom maps, the model chooses the ring sequence from the instruction and the front camera image. It selects image-space waypoints. The tool uses camera geometry and the full depth frame to convert them into a short 3D path.

A feasibility checker tests whether the drone fits along the proposed path. If a segment fails, the checker describes the problem in text. The VLM receives this feedback at runtime and proposes revised waypoints. Its weights remain fixed.

The VLM uses a receding horizon. It plans a limited distance ahead and updates the path using new observations as the drone moves forward.

Only the flight controller is trained. It learns through reinforcement learning (RL) in simulation to follow the reference path and compensate for disturbances.

## Research Objective

Can a drone use a pre-trained VLM and an RL flight controller to navigate through obstacles and complete tasks given in natural language? How close can the system come to real-time operation?

## Methodology

### Stage 1 — Interactive simulation

Run from the repository root with uv and Python 3.12.

```sh
uv sync --locked
uv run vision2flight
```

Camera rendering runs on a dedicated thread so MuJoCo cannot replace the graphics context used by the Pygame window. On Linux with Wayland, it defaults to EGL. You can override the backend with `MUJOCO_GL`.

The drone starts hovering at 1 m in an 18 × 10 × 5 m freight hall. With `--planner astar` the cyan line shows the planned route above containers, around pillars and under a bridge. Cross the six numbered rings in order. The short line on each map marker points in the required direction. The selected ring is yellow and the display shows its height and the required altitude change. Completed markers turn green. Any physical contact freezes the simulation and displays the object name.

Rings are virtual checkpoints with a 65 cm radius. Only the drone center needs to cross the disk in the indicated direction. The pilot sees rings overlaid on the front view. They are absent from physical geometry, raw RGB-D and range observations. Edit the map in `src/vision2flight/simulation/course.xml` and the ordered ring centers and normals in `src/vision2flight/path_planning/astar.py`.

| Keys | Action |
| --- | --- |
| W / S | Forward / backward |
| A / D | Left / right |
| Space / Shift | Climb / descend |
| Q / E | Turn left / right |
| R / Esc | Reset / quit |

Release the keys to brake and hover. MuJoCo simulates a 35 g rigid body with a 13 × 13 × 5 cm collision box. A feedback controller applies collective thrust and attitude torques. This is a simplified Crazyflie-sized model with ideal sensors. Individual motors, battery limits and camera payload dynamics are outside this first version.

The Python API is available via `from vision2flight import Simulation`.

- `step(forward, left, up, yaw_rate)` advances 20 ms at 200 Hz physics unless contact ends the step early. Commands are heading-relative velocities in m/s and yaw rate in rad/s. It returns the first contacted object name or `None`.
- `observe()` returns position, orientation, linear velocity, angular rates, contact, time, six body-axis ranges and aligned front RGB and metric depth arrays (320 × 240, 70° vertical field of view). Depth measures distance along the optical axis. The camera sits 6.6 cm ahead of the center. Only the display clips depth to 6 m.
- `ranges()` measures from the body center along front, rear, left, right, up and down. Single rays can miss narrow objects. Account for the hull and braking distance when choosing clearance.
- `reset()` restores the initial hover. Call `close()` to release rendering resources.

Run `uv run --extra train python -m unittest -v` to test policy export, mid-flight updates, delayed plans, obstacle response and experiment storage.

### Stage 2 — Path following without a VLM

#### Try a flight

```sh
uv run vision2flight --course random
uv run vision2flight --course 123 --planner astar --controller baseline
uv run vision2flight --course 123 --planner astar --controller ppo --replan --obstacle --gust 0.45
```

Select the map independently with `--map freight` (default), `--map rings` or `--map slalom`. Each has fixed positions by default. Use `--course random` for a new layout on each launch or pass the printed seed to repeat it. R resets the current layout. The legacy `--course rings` selects the standard rings map. On the open map, manual flight and A* use red, blue, green in order and allow crossing from either side. The front view shows visible hoops. The map uses their actual colors.

```bash
uv run --no-sync vision2flight --map rings
uv run --no-sync vision2flight --map rings --course random
uv run --no-sync vision2flight --map rings --course 99 --planner astar --controller ppo
```

Omit the controller to fly manually. A planner alone shows a guide line. Automatic flight requires a planner and either `baseline`, `ppo` or a checkpoint file. Names resolve to the highest numbered experiment containing the relevant weights. The original course is `standard`. Use the printed numeric seed to repeat a random course.

- `--replan` streams 2.4 seconds of A* trajectory at a time. Subsequent messages revise lateral waypoints every 1.6 seconds. Every fifth message cycle takes 2.9 seconds, leaving a gap. The pilot sees the current plan in cyan.
- `--obstacle` introduces a physical block after planning and removes it three seconds later. Press B to schedule another block when enough path remains.
- `--gust 0.45` adds independent velocity impulses of up to 0.45 m/s per axis every four seconds, starting at 2.5 seconds.

#### Train and compare

```sh
uv run --extra train vision2flight-train --device cuda
uv run python -m vision2flight.controller.compare --seed 950000 --courses 12
```

The headless trainer defaults to 480 updates, four optimization epochs per update, 1,024 environments and 48 decisions per rollout. This gives 23,592,960 samples. Eight new seeded courses are generated every 20 updates. The terminal prints training progress and paired validation against the baseline every 60 updates. Use `--updates`, `--epochs`, `--envs`, `--courses`, `--checkpoint-every` and `--interval` to change the schedule. The seed defaults to 42.

The baseline uses six linear feedback weights trained by cross-entropy policy search. Run `uv run vision2flight-baseline` to fit a new baseline. Use `--baseline <file.npy>` to pin the reference for training or comparison. The comparison command also accepts `--ppo <file.npz>` and `--output <new-file.csv>`.

Experiments live under `src/vision2flight/controller/models/{baseline,ppo}/experiment-N/`. The two series are numbered independently. Existing runs are preserved. Use `--run <empty-directory>` to override the destination. The baseline saves `policy.npy`. PPO saves the following files.

| File | Contents |
| --- | --- |
| `config.json`, `baseline.json` | Settings and paired baseline scores |
| `step-N.npz`, `latest.npz` | Atomic inference checkpoints every 20 updates and before each validation |
| `metrics.csv` | Validation history and training rewards |
| `best.npz`, `best.json` | Selected actor and scores. Selection prioritizes avoiding collisions, finishing routes and stopping before tracking quality |

To inspect training without changing its environment, run a separate viewer. R reloads a checkpoint. In watch mode the arrow keys select earlier or later validated checkpoints. Esc closes only the viewer.

```sh
uv run --no-sync vision2flight --course random --planner astar --controller src/vision2flight/controller/models/ppo/experiment-3/best.npz --replan
uv run --no-sync vision2flight --course 900000 --planner astar --watch src/vision2flight/controller/models/ppo/experiment-3 --replan --obstacle
```

#### Controller and planner interface

A* searches a 26-connected 0.5 m grid. Each ring defines entry, center and exit points. The planner tests edges against axis-aligned bounds expanded by 32 cm on each side. Smoothing and revised previews can change clearance. The nominal speed is 0.85 m/s.

One PPO actor produces three residual velocity commands and a hold decision at 10 Hz. The stabilizer receives filtered commands at 50 Hz. Yaw follows the next 0.6 seconds of path. Holding freezes trajectory progress while physics continues. The actor uses tracking state, velocity preview, range information and a flag for an expiring path. Six ideal beams sample the upcoming path. Two additional near-side beams compare current returns with the known static map. These measurements can miss obstacles. RGB-D perception and automatic detours remain future work.

The planner registry is in `path_planning/`. A future planner can call `Execution.replace_path(points, final=False)` with successive N × 3 absolute waypoints in metres. The splice uses the current reference position and preserves flight state and ring progress. Send `final=True` for the last segment. A caller must check feasibility before submission. `RollingPlan` simulates revisions and delays without calling a VLM.

Training uses reduced dynamics on the GPU with randomized response times, drift, velocity impulses, new route segments and temporary blockages. The actor learns the hold output jointly with the velocity corrections using PPO and an auxiliary classification loss. The reference clock pauses on a hold. Evaluation runs full flights with MuJoCo contacts.

#### Paired evaluation

The terminal reports PPO minus baseline. Rate differences are percentage points. Both controllers receive the same course, revision schedule and disturbances. Tracking metrics use flights without a block so that early contact cannot artificially improve a tracking score. Blocked runs count as stopped when mean speed is below 0.10 m/s during the final two seconds of the blockage and the flight has no contact. Finishing requires all six rings without contact. The baseline has no learned stop output. Its comparisons include this difference in functionality.

The final check of PPO experiment 3 used 12 previously unused layouts (seeds 950000–950011), with and without a three-second blockage, rolling plans and 0.45 m/s impulses. The 24 PPO flights finished without contact. All 12 blocked flights passed the stop criterion. Baseline experiment 1 completed all 12 clear flights and contacted the block in all 12 blocked flights. Mean tracking RMS on clear flights was 5.46 cm for PPO and 7.56 cm for the baseline. Minimum estimated clearance from the block was 29.4 cm for PPO using a bounding sphere around the drone. See [final-test.csv](src/vision2flight/controller/models/ppo/experiment-3/final-test.csv). Earlier validation logs predate the side-beam and hover damping adjustments.

### Stage 3 — Local Qwen3-VL waypoint planning

The second planner lives in `src/vision2flight/path_planning/vlm/`. It uses the frozen [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) model with a constrained call to `set_waypoints`. No fine-tuning is required.

#### One-time setup

```sh
uv sync --extra vlm --extra train
uv run --no-sync vision2flight-vlm install
```

Installation downloads one pinned snapshot into `models/vlm/Qwen3-VL-2B-Instruct/` in the repository root. This directory is ignored by Git. Allow about 4.3 GB of disk space. Only the explicit install command contacts Hugging Face. Inference uses local files, with Hub access disabled. Override the directory with `--model-dir`.

#### Keep Qwen loaded between flights

From the repository root, copy `.env.example` to `.env` once if needed. Start the server in a separate terminal and leave it open for all flights. It binds to 127.0.0.1 and loads the existing local weights once. Stop with Ctrl+C to release GPU memory.

```bash
uv run --no-sync vision2flight-vlm serve
```

The example sets `V2F_BACKEND=server`, `V2F_DEVICE=cuda`, `V2F_PORT=18421` and `V2F_MODEL_DIR=models/vlm/Qwen3-VL-2B-Instruct`. Clients report the connected server's device and PID. The server owns the model directory and device. Restart it after changing either setting. Command-line options override environment variables, which override the working directory's `.env`. Without configuration the backend defaults to in-process loading. Use `--backend local` to select it explicitly. Manual flight and A* require no model server.

#### Flight and timing

```sh
uv run --no-sync vision2flight --planner vlm --controller ppo --course standard
uv run --no-sync vision2flight --planner vlm --controller ppo --course 123 --task "Approach the yellow gate through open space"
MUJOCO_GL=egl uv run --no-sync vision2flight-vlm benchmark --runs 20 --points 2
MUJOCO_GL=egl uv run --no-sync vision2flight-vlm rollout --seconds 30
```

Use a CUDA GPU for interactive flight. For CPU inference pass `--device cpu` to the server or use `--backend local --device cpu`. The benchmark repeats the initial frame and reports model loading, first call and warm median/p95 from RGB-D input to checked waypoint output. It excludes camera rendering, transfer to the controller and physics. In server mode it includes local communication. The rollout runs the asynchronous planner with PPO and reports gate count and contacts. The VLM handles its own replanning. Use `--replan` only with A*.

#### Front camera and slalom

Manual flight, A* and Qwen use the same body-mounted 320 × 240 RGB-D camera on both ring maps. Turning, pitching and rolling change the image. The simulator intersects camera rays with the virtual hoops and checks depth against the scene, so nearer objects hide distant hoops. The top-down display is only for the pilot.

- `--map rings` has three hoops and an open floor. The default order is red, blue, green.
- `--map slalom` has five hoops, tall pylons and two low barriers. The standard course goes through red, blue, green, yellow and purple at heights of 2, 4.5, 2, 5 and 2 metres. Random layouts vary the side, lateral offsets and heights. A custom order can leave the next hoop behind an obstacle.
- `--speed` sets cruise speed in m/s from 0.3 to 3. The ring maps default to 1.7 m/s, freight to 0.85 m/s. Higher settings can increase tracking error. The console displays measured speed.

```bash
uv run --no-sync vision2flight --map slalom
uv run --no-sync vision2flight --map slalom --course random --planner astar --controller ppo
uv run --no-sync vision2flight --map slalom --planner vlm --controller ppo --speed 1.7
uv run --no-sync vision2flight --map rings --planner vlm --controller ppo --task "Fliege durch den roten Ring"
MUJOCO_GL=egl uv run --no-sync vision2flight-vlm rollout --map slalom --course 42 --seconds 50
MUJOCO_GL=egl uv run --no-sync vision2flight-vlm benchmark --map rings --runs 10
```

Qwen chooses a sequence of distinct colors once per mission. Only crossings in that order advance the mission. Either direction counts. Press R to restart and interpret the task again. The server retains the model weights. Each waypoint request starts a fresh model context. The planner keeps the selected order and a filtered 3D estimate for each observed color until reset.

If the target leaves the image, the drone continues along its current plan. When it needs another plan, it turns and adjusts altitude toward the last RGB-D estimate. If the target remains hidden, the drone scans toward three heights (3, 1.2 and 5.2 metres), checking vertical clearance as it moves. After three unsuccessful sweeps it hovers and keeps observing. A fully occluded hoop can require a different approach. The planner has no global obstacle route.

On the ring maps, the simulator smooths changes in commanded world velocity and yaw rate across flight, search and braking. The VLM controller starts slowing down as it approaches the measured hoop position and settles into a hover after the last crossing. Cruise speed remains configurable. Allow extra time for acceleration and turns.

For each update Qwen receives the current color, the front image and visible ring measurements estimated by fitting circles to RGB-D rim pixels. It predicts four pixel and distance triples. For example, `[x=150,y=012,d=6]` means pixel (150,12) and six metres from the camera at capture time. Each distance is 1–9 whole metres along the world-space unit ray, capped at the measured optical depth converted to ray distance minus 0.28 m. For faster decoding the system drafts four points along the measured center ray at 1, 2, 3 and 4 m. Qwen checks every digit against its own constrained greedy output in one causal forward pass. Any disagreement triggers full sequential decoding. No A* path or ground-truth goal coordinates are supplied.

The planner requests a new capture two physics ticks (40 ms) after processing a prediction, at the next available frame. One inference runs at a time while PPO follows the current path. New waypoints replace the remaining path at the current reference position. Passed or duplicate points are skipped and replies for a previous ring are discarded. If inference takes longer than the path lasts, the controller can pause. CPU inference may take many seconds per prediction.

#### Freight course image-space tool

The model sees the current RGB frame with labeled pixels, optical depth values at those locations, the relative goal, and the task. The known next ring is projected as G when in view. This is a simulation hint. The raw sensor images remain unchanged. The other markers sample a 3 × 3 grid. The pilot can see the resulting path in cyan.

The tool filters the marker list using target direction and observed clearance. The default call selects two marker/distance pairs in four tokens. The first distance level is restricted to 3–5 and the second to 6–10. For example, `G4G8` requests points at 1 m and 2 m on the ray through G. Each distance level is 25 cm. Digit 0 encodes level 10. Distances are absolute from the same camera pose. The tool also accepts explicit pixel coordinates and levels from 1 through 10. Decoding uses the unchanged output weights for the allowed symbols and a per-call KV cache.

The tool unprojects the selected pixels with the camera's vertical field of view, position and rotation. It caps distance against optical depth, samples the proposed segments with a hull margin and keeps a valid prefix. The planner discards old answers after a ring change or significant motion and checks the splice against the captured depth again. A rejected proposal is reported in the next prompt. After repeated rejections the camera turns to inspect other directions. PPO follows the current segment while one worker plans the next one. When the horizon expires it can hold. The simulator turns toward the active target when the camera needs to reacquire it.

In one 60-second offline flight on the standard course, the drone passed three of six rings without contact. The 40 actual model calls had a median latency of 126 ms, excluding frames rejected before inference. In a separate back-to-back benchmark on the same laptop GPU, 20 warm calls on the initial frame had a median of 367.5 ms and p95 of 421.1 ms. The two workloads have different spacing between calls.

This is experimental local planning. A single depth frame cannot certify unseen space. The pilot still uses known ring coordinates and the controller's simulated range sensors. Free-form tasks guide waypoint selection within the gate mission. They do not define new mission completion conditions automatically.

## Reward Function

PPO penalizes tracking error, abrupt commands, acceleration changes, incorrect hold decisions, speed during stops and insufficient clearance. Contact ends MuJoCo evaluation.

The planned obstacle avoidance reward prioritizes collision avoidance and clearance. It rewards stable progress and penalizes tracking error on clear segments, abrupt commands and loss of control. When blocked, reduce the tracking penalty and reward safe braking or a clear detour. End the episode on contact. Test unnecessary stops separately to detect policies that simply hover.

The VLM uses the feasibility checker's messages as context for its next prediction. No model parameters are updated during flight.

## Evaluation

The experiment will test whether the drone can navigate an obstacle course and complete an assigned task in simulation. Each task will have a specific success condition. For the freight hall task, the drone must cross all six rings in order without contact.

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

- [x] Set up the drone simulation, RGB-D camera, range sensors and obstacle course
- [x] Generate reference paths for controller training
- [x] Train a baseline policy on clear paths
- [x] Train the RL flight controller to follow paths under disturbances
- [x] Learn to stop and resume on temporarily blocked paths
- [x] Test revised and delayed short-horizon plans
- [ ] Learn detours and rejoining the path
- [x] Integrate the pre-trained VLM for receding-horizon path planning
- [ ] Implement feasibility checks and textual feedback
- [ ] Connect the planner and flight controller in simulation
- [ ] Evaluate obstacle navigation, task completion, and real-time performance

## Project Status

Research prototype — under development.