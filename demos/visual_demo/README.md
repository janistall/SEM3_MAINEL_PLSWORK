# 10-Drone Gazebo Visual Research Demonstration

> **Scripted illustration of proposed LiDAR and AI-assisted navigation.**
>
> All drone motion, destination zone routes, obstacle highlights, LiDAR scanning rings/rays, movement trails, weather, wind ribbons, animated birds, and obstacle clutter are **fixed prerecorded or deterministic cosmetic visualization effects** authored manually for visual demonstration only. This demo is **completely disconnected** from PX4 SITL, ROS 2 flight-control topics, MAVLink, MicroXRCEAgent, DDS, live sensing, autonomous path planning, and policy inference. No AI performance metrics are produced or implied.

## Launch Command (Single Host Terminal)

```bash
bash /home/siddharthg/SEM3_MAINEL_PLSWORK/demos/visual_demo/launch_visual_demo.sh
```

Optional flags:
- `--loop` — continuously replay the active 54-second sequence.
- `--start-idle` — stage drones on `START_ZONE` until **Run Simulation** is clicked in the dashboard.
- `--no-browser` — keep the dashboard running at `http://127.0.0.1:8788` without auto-opening a browser tab.
- `--speed 1.25` — adjust initial playback speed multiplier (default `1.0`).

Press **`Ctrl+C`** in the launch terminal to cleanly shut down both the Python HTTP backend and Gazebo.

## Interactive Research Dashboard Usage (`http://127.0.0.1:8788`)

1. **Interactive 2D Arena Map & Selectable Destination Zones (A, B, C):**
   - **Zone A (NE Baseline):** Exact preserved 54-second 6-act baseline animation into `GOAL_ZONE`.
   - **Zone B (SE Corridor):** Prerecorded 54-second dual-wing animation into the Southeast sector.
   - **Zone C (NW Sector):** Prerecorded 54-second dual-wing northern-arc animation into the Northwest sector.
   - Click Zone A, B, or C directly on the 2D arena map (or sidebar buttons) to switch the prerecorded animation and relocate the 10 color-matched `goal_beacon_0..9` markers and `active_zone_ring` in Gazebo without editing files or restarting.
2. **Cosmetic Weather Modes:** `Clear`, `Light Rain`, `Heavy Rain`, `Fog`, `Thunderstorm`, and `Night` — dynamically controlling Gazebo sun lighting (`light_config`) and visual-only rain sheets, fog mist layers, storm clouds, periodic lightning flashes, and night canopy.
3. **Wind Effect Intensity (`0–100%`):** Scales cosmetic aerodynamic wind streamlines in Gazebo & 2D map, rain slant, and bounded visual gust sway on airborne drones (tapered cleanly to zero at ground staging and final arrival).
4. **Animated Birds Toggle:** Enables or disables 6 sculpted visual-only high-altitude flock models (`bird_0..5`) synced between Gazebo and the 2D arena map.
5. **Obstacle Clutter Toggle:** Enables or disables 8 additional visual-only clutter props (`clutter_0..7`) verified collision-free across all three scenarios.
6. **Stress-Test Presets:** `Baseline`, `Heavy visual load`, `Combined conditions`, `Repeated playback`, `Dashboard load`, and `Extended endurance test`.
7. **Playback Controls & Persistent Lifecycle:**
   - **Run Simulation / Replay Simulation**, **Pause**, **Resume**, **Reset**, and **Stop** operate live over loopback HTTP (`127.0.0.1:8788`).
   - When a 54-second run finishes (`COMPLETED`, `100%`), the Python HTTP backend and Gazebo hold the final visual scene indefinitely so you can inspect metrics, export reports, switch scenarios, or replay unlimited times without restarting.
   - **Reset** returns to `IDLE` (`t = 0.0 s`) and **Stop** halts playback (`STOPPED`, preserving session metrics/reports) without terminating the server. Only explicit application shutdown (`Ctrl+C` / `SIGTERM`) terminates the backend.
8. **Genuine Software Performance Monitoring & Exportable Reports:** Measures real Linux `/proc` CPU & RAM (host, Python backend, and Gazebo process tree), playback tick rate/jitter/overruns, Gazebo `Pose_V` IPC latency, HTTP server latency, browser `requestAnimationFrame` canvas FPS, and client RTT. Unavailable measurements (such as Gazebo GUI Ogre2 render FPS) are explicitly marked unavailable. Export reports directly via **Export JSON Report** or **Export Markdown Report**.

## Offline Regression Tests

```bash
python3 -m unittest discover -s demos/visual_demo -p 'test_*.py' -v
```

Latest verified result: **8/8 tests passing** (`5.315 s`, zero warnings), covering SDF isolation, Zones A/B/C geometry & clearances, cosmetic effects, loopback HTTP API, stress presets, report export, and full subprocess backend lifecycle across completion, reset, stop, pause/resume, and replays.
