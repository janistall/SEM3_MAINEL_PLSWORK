# Decentralised UAV Swarm with MARL (`SEM3_MAINEL_PLSWORK`)

ROS 2 Humble / Gazebo Harmonic / PX4 SITL workspace for a 10-drone decentralised UAV swarm (Contract v2 `swarm-coop-enu-v2`), Pure-PyTorch MAPPO training stack (`marl_training/`), read-only simulation diagnostics MCP bridge (`tools/sim_diagnostics_mcp/`), and a standalone interactive Gazebo visual research demonstration (`demos/visual_demo/`).

> **Important Distinction — Scripted Visualization vs. Autonomous Flight**
>
> - **Standalone Visual Demonstration (`demos/visual_demo/`):** *"Scripted illustration of proposed LiDAR and AI-assisted navigation."* All drone trajectories, destination zone routes, LiDAR rings/rays, obstacle proximity highlights, weather, wind ribbons, animated birds, and obstacle clutter are **prerecorded / deterministic cosmetic visual effects** completely disconnected from PX4, ROS 2 flight control, MAVLink, DDS, live sensing, and policy inference.
> - **Autonomous Flight & MARL (`src/`, `marl_training/`):**
>   - **Grounded 10-drone headless SITL validation:** Passed (`10/10` drones connected, sustained `RTF = 0.999`, `0/10` freshness violations, `10/10` valid PX4 ULogs with zero dropouts, clean `SIGINT` shutdown).
>   - **Genuine Stage 1 (`stage1_open`) MAPPO evaluation (250 iters / 600k steps, Colab T4, 20-ep held-out eval):** `70%` full-swarm success (`92%` docking, `0` collisions) with CBF shield enabled (`L+S`), vs. `10%` success (`75%` collision rate) with shield disabled (`L`) — below the `≥ 85%` Stage 1 gate. **M2 training (Stage 1 convergence + Stages 2–4) remains deferred.**
>   - **Active-flight SITL validation remains blocked** pending safety review of four confirmed `PX4AdapterNode` lifecycle safety defects (D1–D4) tracked in **[GitHub Issue #2](https://github.com/janistall/SEM3_MAINEL_PLSWORK/issues/2)**.
>
> See [PROJECT_PLAN.md](PROJECT_PLAN.md) for full technical audit, contract details, and resume instructions.

---

## Standalone Interactive Gazebo Visual Demonstration

### Single Launch Command

```bash
bash /home/siddharthg/SEM3_MAINEL_PLSWORK/demos/visual_demo/launch_visual_demo.sh
```

This starts Gazebo Harmonic in an isolated loopback partition (`GZ_IP=127.0.0.1`, `GZ_PARTITION=swarm_visual_demo`, with ROS/DDS environment variables unset) and opens the interactive dark research dashboard at **`http://127.0.0.1:8788`**.

Optional launcher flags:
- `--loop` — continuously replay the active 54-second sequence.
- `--start-idle` — stage drones on `START_ZONE` until **Run Simulation** is clicked.
- `--no-browser` — serve `http://127.0.0.1:8788` without opening a browser tab automatically.
- `--speed 1.25` — set the initial playback speed multiplier (default `1.0`).

### Interactive Dashboard Usage (`http://127.0.0.1:8788`)

1. **Interactive 2D Arena Map & Destination Zones (A, B, C):** Click **Zone A (NE Baseline)**, **Zone B (SE Corridor)**, or **Zone C (NW Sector)** directly on the 2D arena map (or sidebar buttons) to select its prerecorded 54-second animation and relocate the 10 destination beacons (`goal_beacon_0..9`) and selection ring in Gazebo without restarting.
2. **Weather Condition (Cosmetic):** Switch live between `Clear`, `Light Rain`, `Heavy Rain`, `Fog`, `Thunderstorm`, and `Night` to update Gazebo sun lighting and 3D atmospheric visual models.
3. **Wind Effect Intensity (`0–100%`):** Adjust cosmetic wind streamlines, rain slant, and bounded visual gust sway on airborne drones (tapered to zero on the ground and at final arrival).
4. **Cosmetic Scene Elements:** Toggle **Animated Birds** (`bird_0..5`) and **Obstacle Clutter** (`clutter_0..7`, verified collision-free across all 3 zones).
5. **Stress-Test Presets:** Select `Baseline`, `Heavy visual load`, `Combined conditions`, `Repeated playback`, `Dashboard load`, or `Extended endurance test` to test visualization software performance under controlled load profiles.
6. **Playback Controls & Persistent Lifecycle:**
   - **Run Simulation / Replay Simulation:** Starts or replays the selected configuration from `t = 0.0 s`.
   - **Pause / Resume:** Freezes and resumes playback at the exact timestamp.
   - **Reset:** Returns playback to `t = 0.0 s` (`IDLE`) on `START_ZONE` without terminating the backend.
   - **Stop:** Stops active playback (`STOPPED`) while keeping the server and collected performance reports accessible.
   - After a 54-second run finishes (`COMPLETED`, `100%`), Gazebo and the Python HTTP backend stay running and hold the final scene for unlimited scenario changes, replays, and report exports. Press **`Ctrl+C`** in the launch terminal to shut down both the backend and Gazebo cleanly.
7. **Software Performance Monitor & Exportable Reports:** Displays genuine Linux `/proc` CPU% & RAM (host, Python backend, Gazebo process tree), playback tick rate/p95/jitter/overruns, Gazebo `Pose_V` IPC latency, HTTP server latency, and browser canvas FPS / fetch RTT. Unavailable metrics (such as Gazebo GUI render FPS) are explicitly marked unavailable. Click **Export JSON Report** or **Export Markdown Report** to download the session stress report.

---

## Offline Verification Tests

```bash
# Interactive visual demonstration regression suite (8/8 passing)
python3 -m unittest discover -s demos/visual_demo -p 'test_*.py' -v

# Swarm control, Contract v2, CBF shield, M1 migration & MARL tests (requires NumPy)
PYTHONPATH=src/swarm_control python3 -m unittest discover -s src/swarm_control/test -v

# PX4 adapter lifecycle safety defect evidence tests (Issue #2)
PYTHONPATH=src/px4_adapter python3 -m unittest discover -s src/px4_adapter/test -v
```
