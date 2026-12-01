"""Offline verification tests for the interactive 10-drone Gazebo visual research demo.

Covers:
  - Gazebo SDF structural integrity, new cosmetic models, and strict PX4/ROS/MAVLink/DDS isolation
  - Baseline 54-second animation (Zone A) plus selectable Destination Zones B and C
  - Cosmetic environmental pose/lighting generation (weather, wind, birds, clutter, zone beacons)
  - Loopback-only HTTP control API, dashboard HTML controls, and playback state machine
  - Genuine software performance monitoring, unavailable-metric distinction, stress presets,
    concurrent dashboard load testing, repeated playback cycling, and report export (JSON/Markdown)
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[1]
SCENARIO_PATH = REPO_ROOT / "src" / "swarm_bringup" / "config" / "scenario.json"
WORLD_PATH = DEMO_DIR / "worlds" / "swarm_visual_demo.sdf"
TRAJ_PATH = DEMO_DIR / "trajectories.json"
DASHBOARD_HTML = DEMO_DIR / "dashboard.html"
LAUNCH_SCRIPT = DEMO_DIR / "launch_visual_demo.sh"
PLAYER_SCRIPT = DEMO_DIR / "play_demo.py"
PERF_SCRIPT = DEMO_DIR / "perf_monitor.py"
README_FILE = DEMO_DIR / "README.md"

REQUIRED_LABEL = "Scripted illustration of proposed LiDAR and AI-assisted navigation."

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import perf_monitor  # noqa: E402
import play_demo  # noqa: E402


def _http_json(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


class TestUpgradedVisualDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = json.loads(TRAJ_PATH.read_text(encoding="utf-8"))
        cls.scenario = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))

    def test_world_sdf_obstacles_lidar_trails_camera_and_zero_px4_ros_coupling(self) -> None:
        self.assertTrue(WORLD_PATH.is_file(), f"Missing generated world SDF: {WORLD_PATH}")
        sdf_text = WORLD_PATH.read_text(encoding="utf-8")
        self.assertIn(REQUIRED_LABEL, sdf_text)

        root = ET.fromstring(sdf_text)
        self.assertEqual(root.tag, "sdf")
        world = root.find("world")
        self.assertIsNotNone(world)
        assert world is not None
        self.assertEqual(world.attrib.get("name"), "swarm_visual_demo")

        # Strict isolation in serialized XML tree (zero PX4/ROS/MAVLink/DDS/motor/sensor elements).
        xml_no_comments = ET.tostring(root, encoding="unicode").lower()
        for forbidden in (
            "multicoptermotormodel",
            "motorfailure",
            "rclpy",
            "px4_msgs",
            "mavlink",
            "microxrce",
            "fastdds",
            "<sensor",
        ):
            self.assertNotIn(forbidden, xml_no_comments)

        gui = world.find("gui")
        self.assertIsNotNone(gui)
        assert gui is not None
        self.assertIn("<camera_pose>", ET.tostring(gui, encoding="unicode"))

        model_names = {m.attrib.get("name") for m in world.findall("model")}
        for required in (
            "ground_plane",
            "arena_grid",
            "START_ZONE",
            "GOAL_ZONE",
            "zone_b_pad",
            "zone_c_pad",
            "active_zone_ring",
            "showcase_low_bunker",
            "showcase_monolith",
            "showcase_north_block",
            "showcase_south_wall",
            "showcase_radar_tower",
            "showcase_gantry_arch",
            "night_canopy",
            "lightning_bolt_0",
            "bird_0",
            "clutter_0",
            "rain_sheet_0",
            "fog_layer_0",
            "storm_cloud_0",
            "wind_ribbon_0",
        ):
            self.assertIn(required, model_names)

        for i in range(7):
            self.assertIn(f"obstacle_{i}", model_names)
        for i in range(10):
            self.assertIn(f"goal_beacon_{i}", model_names)
            self.assertIn(f"demo_drone_{i}", model_names)
            self.assertIn(f"lidar_clear_{i}", model_names)
            self.assertIn(f"lidar_alert_{i}", model_names)
            self.assertIn(f"trail_{i}_0", model_names)
        self.assertIn("obs_glow_showcase_monolith", model_names)

        for mesh_uri in (
            "model://x500_base/meshes/NXP-HGD-CF.dae",
            "model://x500_base/meshes/5010Base.dae",
            "model://x500_base/meshes/5010Bell.dae",
            "model://x500_base/meshes/1345_prop_ccw.stl",
            "model://x500_base/meshes/1345_prop_cw.stl",
        ):
            self.assertIn(mesh_uri, sdf_text)

    def test_trajectories_duration_separation_regrouping_clearance_and_arrival(self) -> None:
        self.assertTrue(TRAJ_PATH.is_file(), f"Missing trajectories: {TRAJ_PATH}")
        data = self.bundle
        scenario = self.scenario

        self.assertEqual(data["label"], REQUIRED_LABEL)
        self.assertEqual(data["mode"], "SCRIPTED_VISUALIZATION_ONLY")
        self.assertAlmostEqual(float(data["duration"]), 54.0, places=3)
        self.assertEqual(len(data["drones"]), 10)
        self.assertGreaterEqual(len(data["trail_schedule"]), 12)

        def _wing_centroid_dist(state: dict) -> float:
            n_x = sum(d["x"] for d in state["drones"][:5]) / 5.0
            n_y = sum(d["y"] for d in state["drones"][:5]) / 5.0
            s_x = sum(d["x"] for d in state["drones"][5:]) / 5.0
            s_y = sum(d["y"] for d in state["drones"][5:]) / 5.0
            return math.hypot(n_x - s_x, n_y - s_y)

        # Verify all 3 selectable destination zones A (baseline), B, and C.
        seen_final_centroids: list[tuple[float, float]] = []
        for zid in ("A", "B", "C"):
            sc = play_demo.get_scenario_view(data, zid)
            self.assertAlmostEqual(float(sc["duration"]), 54.0, places=3, msg=f"Zone {zid} duration")
            self.assertEqual(len(sc["goals"]), 10)

            first = sc["frames"][0]["poses"]
            for i, (pose, start) in enumerate(zip(first, scenario["starts"])):
                self.assertAlmostEqual(pose[0], start[0], places=3, msg=f"Zone {zid} drone {i} start x")
                self.assertAlmostEqual(pose[1], start[1], places=3, msg=f"Zone {zid} drone {i} start y")
                self.assertAlmostEqual(pose[2], 0.24, places=3, msg=f"Zone {zid} drone {i} ground z")

            expected_goals = scenario["goals"] if zid == "A" else data["destination_zones"][zid]["goals"]
            last = sc["frames"][-1]["poses"]
            for i, (pose, goal) in enumerate(zip(last, expected_goals)):
                err = math.sqrt(
                    (pose[0] - goal[0]) ** 2 + (pose[1] - goal[1]) ** 2 + (pose[2] - goal[2]) ** 2
                )
                self.assertLess(err, 1e-3, msg=f"Zone {zid} drone {i} final arrival error {err}")

            end_cx = sum(p[0] for p in last) / 10.0
            end_cy = sum(p[1] for p in last) / 10.0
            seen_final_centroids.append((end_cx, end_cy))

            mid_frame = play_demo.sample_frame_state(sc, 25.0)
            end_frame = play_demo.sample_frame_state(sc, float(sc["duration"]))
            self.assertGreater(_wing_centroid_dist(mid_frame), 8.0, f"Zone {zid} wing separation")
            self.assertLess(_wing_centroid_dist(end_frame), 4.0, f"Zone {zid} wing regrouping")

            checks = sc["geometry_checks"]
            self.assertGreaterEqual(checks["min_pair_separation_m"], 1.15, f"Zone {zid} pair sep")
            self.assertGreaterEqual(checks["min_obstacle_clearance_m"], 0.45, f"Zone {zid} obs clear")
            self.assertGreaterEqual(checks["min_clutter_clearance_m"], 0.45, f"Zone {zid} clutter clear")
            self.assertGreater(checks["scripted_alert_drone_frames"], 200, f"Zone {zid} alert frames")

            dt = float(sc["dt"])
            for prev, curr in zip(sc["frames"], sc["frames"][1:]):
                for p0, p1 in zip(prev["poses"], curr["poses"]):
                    step_dist = math.sqrt(
                        (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2
                    )
                    self.assertLess(step_dist / dt, 4.5, f"Zone {zid} abrupt jump")

        # Verify Zones A, B, and C actually arrive at distinct arena sectors (> 10 m apart).
        for i in range(3):
            for j in range(i + 1, 3):
                dist = math.hypot(
                    seen_final_centroids[i][0] - seen_final_centroids[j][0],
                    seen_final_centroids[i][1] - seen_final_centroids[j][1],
                )
                self.assertGreater(dist, 10.0, "Destination zones A, B, C must be distinct sectors")

    def test_cosmetic_environment_effects_and_bounded_wind_sway(self) -> None:
        # Weather modes activate/hide corresponding visual models cleanly.
        for weather, expected_visible_prefix in (
            ("light_rain", "rain_sheet_0"),
            ("heavy_rain", "storm_cloud_0"),
            ("fog", "fog_layer_0"),
            ("thunderstorm", "lightning_bolt_0"),
            ("night", "night_canopy"),
        ):
            cfg = {"zone": "B", "weather": weather, "wind_pct": 75, "birds": True, "clutter": True}
            # t = 0.10 s triggers lightning flash window in thunderstorm.
            updates, env_meta = play_demo.compute_environment_pose_updates(
                self.bundle, cfg, 0.10, include_static_toggles=True
            )
            by_name = dict(updates)
            self.assertGreater(by_name[expected_visible_prefix][2], -1.0, f"{weather} should show {expected_visible_prefix}")
            self.assertGreater(by_name["bird_0"][2], 4.0)
            self.assertEqual(len(env_meta["birds"]), 6)
            self.assertAlmostEqual(by_name["clutter_0"][2], 0.0, places=3)
            self.assertGreater(by_name["wind_ribbon_0"][2], 0.5)
            # Goal beacons relocated to Zone B coordinates.
            zb_goal0 = self.bundle["destination_zones"]["B"]["goals"][0]
            self.assertAlmostEqual(by_name["goal_beacon_0"][0], zb_goal0[0], places=3)
            self.assertAlmostEqual(by_name["goal_beacon_0"][1], zb_goal0[1], places=3)

        # Clear + 0% wind + birds OFF + clutter OFF parks all cosmetic effects at HIDDEN_Z.
        clear_cfg = {"zone": "A", "weather": "clear", "wind_pct": 0, "birds": False, "clutter": False}
        updates_clear, env_clear = play_demo.compute_environment_pose_updates(
            self.bundle, clear_cfg, 1.0, include_static_toggles=True
        )
        clear_map = dict(updates_clear)
        for hidden_name in ("rain_sheet_0", "fog_layer_0", "storm_cloud_0", "lightning_bolt_0", "night_canopy", "bird_0", "clutter_0", "wind_ribbon_0"):
            self.assertAlmostEqual(clear_map[hidden_name][2], play_demo.HIDDEN_Z, places=2)
        self.assertEqual(env_clear["active_wind_ribbons"], 0)
        self.assertEqual(len(env_clear["birds"]), 0)

        # Wind sway is strictly bounded mid-flight and exactly zero at t=0 and final hold t=54.
        st0 = play_demo.sample_frame_state(self.bundle, 0.0)
        st0_w = play_demo.apply_cosmetic_wind_sway(st0, 100.0, 5.0)
        self.assertEqual(st0["named_poses"], st0_w["named_poses"])

        st_end = play_demo.sample_frame_state(self.bundle, 54.0)
        st_end_w = play_demo.apply_cosmetic_wind_sway(st_end, 100.0, 10.0)
        self.assertEqual(st_end["named_poses"], st_end_w["named_poses"])

        st_mid = play_demo.sample_frame_state(self.bundle, 25.0)
        st_mid_w = play_demo.apply_cosmetic_wind_sway(st_mid, 100.0, 5.0)
        max_disp = max(
            math.dist(a[1][:3], b[1][:3]) for a, b in zip(st_mid["named_poses"], st_mid_w["named_poses"])
        )
        self.assertGreater(max_disp, 0.005)
        self.assertLess(max_disp, 0.15)

        # Sun light request formatting works for every weather profile.
        for key in play_demo.WEATHER_LIGHT_PROFILES:
            light_req = play_demo.format_sun_light_req(key)
            self.assertIn('name: "sun"', light_req)
            self.assertIn("intensity:", light_req)

    def test_player_scene_updates_dashboard_and_strict_honesty_labels(self) -> None:
        data = self.bundle
        mid = play_demo.sample_frame_state(data, 22.0)
        updates = play_demo.build_scene_pose_updates(
            data, mid, newly_dropped_beads=[(0, data["trail_schedule"][0]["positions"])]
        )
        names = {n for n, _ in updates}
        self.assertIn("demo_drone_0", names)
        self.assertIn("lidar_clear_0", names)
        self.assertIn("lidar_alert_0", names)
        self.assertIn("obs_glow_showcase_monolith", names)
        self.assertIn("trail_0_0", names)

        req_str = play_demo.format_pose_vector_req(updates[:12])
        self.assertIn('name: "demo_drone_0"', req_str)

        term = play_demo.render_terminal_dashboard(
            mid, dashboard_url="http://127.0.0.1:8788", backend="python:gz.transport13"
        )
        self.assertIn(REQUIRED_LABEL, term)
        self.assertIn("demo_drone_0", term)
        self.assertIn("demo_drone_9", term)

        html = DASHBOARD_HTML.read_text(encoding="utf-8")
        self.assertIn(REQUIRED_LABEL, html)
        self.assertIn("No live sensor data or AI performance metrics", html)
        for required_ui in (
            'id="arena"',
            'data-zone="A"',
            'data-zone="B"',
            'data-zone="C"',
            'data-weather="clear"',
            'data-weather="light_rain"',
            'data-weather="heavy_rain"',
            'data-weather="fog"',
            'data-weather="thunderstorm"',
            'data-weather="night"',
            'id="wind-slider"',
            'id="toggle-birds"',
            'id="toggle-clutter"',
            'id="preset-select"',
            'value="baseline"',
            'value="heavy_visual_load"',
            'value="combined_conditions"',
            'value="repeated_playback"',
            'value="dashboard_load"',
            'value="extended_endurance"',
            'id="btn-run"',
            'id="btn-pause"',
            'id="btn-resume"',
            'id="btn-reset"',
            'id="btn-stop"',
            'id="btn-export-json"',
            'id="btn-export-md"',
        ):
            self.assertIn(required_ui, html)

        self.assertIn(REQUIRED_LABEL, README_FILE.read_text(encoding="utf-8"))

        for src_path in (PLAYER_SCRIPT, PERF_SCRIPT):
            src = src_path.read_text(encoding="utf-8").lower()
            for forbidden in ("import rclpy", "px4_msgs", "swarm_interfaces", "pymavlink", "microxrce"):
                self.assertNotIn(forbidden, src)

    def test_playback_state_machine_controls_and_repeated_playback_stress_preset(self) -> None:
        perf = perf_monitor.PerformanceMonitor(gz_pid=None, gazebo_connected=False)
        ctrl = play_demo.PlaybackController(self.bundle, perf, auto_start=False)

        self.assertEqual(ctrl.get_playback_summary()["status"], "IDLE")

        # Run -> advance -> Pause -> frozen clock -> Resume -> advances -> Reset -> Stop.
        ctrl.control("run")
        self.assertEqual(ctrl.get_playback_summary()["status"], "RUNNING")
        t_base = time.monotonic()
        ctrl._last_step_mono = t_base
        ctrl.step(t_base + 0.4)
        t_after_run = ctrl.get_playback_summary()["t"]
        self.assertGreater(t_after_run, 0.35)

        ctrl.control("pause")
        self.assertEqual(ctrl.get_playback_summary()["status"], "PAUSED")
        ctrl.step(t_base + 0.8)
        self.assertAlmostEqual(ctrl.get_playback_summary()["t"], t_after_run, places=3)

        ctrl.control("resume")
        self.assertEqual(ctrl.get_playback_summary()["status"], "RUNNING")
        ctrl._last_step_mono = t_base + 0.8
        ctrl.step(t_base + 1.2)
        self.assertGreater(ctrl.get_playback_summary()["t"], t_after_run + 0.35)

        # Switching zone resets cleanly to Zone C without server restart.
        ctrl.apply_config({"zone": "C", "weather": "fog", "wind_pct": 55, "birds": True, "clutter": True})
        self.assertEqual(ctrl.get_config()["zone"], "C")
        self.assertEqual(ctrl.get_config()["preset"], "custom")
        self.assertAlmostEqual(ctrl.get_playback_summary()["t"], 0.0, places=3)

        ctrl.control("reset")
        self.assertEqual(ctrl.get_playback_summary()["status"], "IDLE")
        ctrl.control("stop")
        self.assertEqual(ctrl.get_playback_summary()["status"], "STOPPED")

        # Test all 6 stress-test presets apply cleanly.
        for pid in (
            "baseline",
            "heavy_visual_load",
            "combined_conditions",
            "repeated_playback",
            "dashboard_load",
            "extended_endurance",
        ):
            ctrl.apply_preset(pid)
            self.assertEqual(ctrl.get_config()["preset"], pid)

        # Simulate full 3-cycle repeated_playback preset completion offline.
        ctrl.apply_preset("repeated_playback")
        ctrl.control("run")
        sim_clock = time.monotonic()
        ctrl._last_step_mono = sim_clock
        for _ in range(420):
            sim_clock += 0.25
            ctrl.step(sim_clock)
            if ctrl.get_playback_summary()["status"] == "COMPLETED":
                break
        summary = ctrl.get_playback_summary()
        self.assertEqual(summary["status"], "COMPLETED")
        self.assertEqual(summary["cycles_completed"], 3)

    def test_loopback_http_api_dashboard_load_stress_and_exportable_reports(self) -> None:
        perf = perf_monitor.PerformanceMonitor(gz_pid=None, gazebo_connected=False)
        ctrl = play_demo.PlaybackController(self.bundle, perf, auto_start=False)
        meta = play_demo.build_meta_payload(self.bundle, backend="offline-test")
        server = play_demo._DashboardServer(meta, controller=ctrl, perf=perf, port=0)
        try:
            # Verify strictly loopback-only binding.
            self.assertIsNotNone(server.server)
            assert server.server is not None
            self.assertEqual(server.server.server_address[0], "127.0.0.1")
            self.assertTrue(server.url.startswith("http://127.0.0.1:"))

            # GET / returns interactive dashboard HTML.
            with urllib.request.urlopen(server.url + "/", timeout=4.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn(REQUIRED_LABEL, resp.read().decode("utf-8"))

            # GET /api/meta returns all zones, weather options, and stress presets.
            st, meta_resp = _http_json(server.url + "/api/meta")
            self.assertEqual(st, 200)
            self.assertEqual(sorted(meta_resp["destination_zones"].keys()), ["A", "B", "C"])
            self.assertEqual(len(meta_resp["weather_options"]), 6)
            self.assertEqual(len(meta_resp["stress_presets"]), 6)

            # POST /api/config & /api/preset & /api/control end-to-end.
            st, cfg_resp = _http_json(
                server.url + "/api/config",
                method="POST",
                body={"zone": "B", "weather": "thunderstorm", "wind_pct": 80, "birds": True, "clutter": True},
            )
            self.assertEqual(st, 200)
            self.assertEqual(cfg_resp["state"]["config"]["zone"], "B")
            self.assertEqual(cfg_resp["state"]["config"]["weather"], "thunderstorm")

            # Validation rejects invalid inputs cleanly with 400.
            st_bad, _ = _http_json(server.url + "/api/config", method="POST", body={"zone": "Z"})
            self.assertEqual(st_bad, 400)
            st_bad_w, _ = _http_json(server.url + "/api/config", method="POST", body={"wind_pct": 150})
            self.assertEqual(st_bad_w, 400)
            st_bad_p, _ = _http_json(server.url + "/api/preset", method="POST", body={"preset": "nonexistent"})
            self.assertEqual(st_bad_p, 400)

            # Apply dashboard_load preset and run concurrent HTTP load burst.
            st, p_resp = _http_json(server.url + "/api/preset", method="POST", body={"preset": "dashboard_load"})
            self.assertEqual(st, 200)
            self.assertEqual(p_resp["state"]["config"]["poll_ms"], 40)

            st, _ = _http_json(server.url + "/api/control", method="POST", body={"action": "run"})
            self.assertEqual(st, 200)

            # Submit genuine client telemetry sample.
            st, _ = _http_json(
                server.url + "/api/client-metrics",
                method="POST",
                body={"canvas_fps": 59.8, "client_rtt_ms": 2.4, "client_rtt_p95_ms": 4.1, "client_errors": 0},
            )
            self.assertEqual(st, 200)

            # Execute concurrent HTTP stress burst (40 parallel requests across 4 worker threads).
            def _fetch_state(_i: int) -> int:
                code, _ = _http_json(server.url + "/api/state")
                return code

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                codes = list(pool.map(_fetch_state, range(40)))
            self.assertTrue(all(c == 200 for c in codes))

            # Record a couple ticks & inspect genuine /api/metrics.
            for _ in range(5):
                t0 = time.monotonic()
                ctrl.step(t0 + 0.05)
                perf.record_tick((time.monotonic() - t0) * 1000.0, 20.0)
            perf.sample_system_resources(force=True)

            st, metrics = _http_json(server.url + "/api/metrics")
            self.assertEqual(st, 200)
            self.assertIsNotNone(metrics["ram"]["backend_mb"])
            self.assertGreater(metrics["ram"]["backend_mb"], 0.0)
            self.assertGreaterEqual(metrics["dashboard_http"]["requests"], 40)
            self.assertEqual(metrics["rendering"]["browser_canvas_fps"], 59.8)
            # Explicitly distinguishes unavailable measurements instead of faking them!
            self.assertIsNone(metrics["rendering"]["gazebo_gui_render_fps"])
            self.assertIn("gazebo_gui_render_fps", metrics["unavailable_metrics"])
            self.assertIn("gazebo_process_ram_mb", metrics["unavailable_metrics"])
            self.assertIn("gazebo_ipc_latency_ms", metrics["unavailable_metrics"])

            # Export JSON and Markdown stress-test reports.
            st, report_json = _http_json(server.url + "/api/report?format=json")
            self.assertEqual(st, 200)
            self.assertEqual(report_json["report_schema"], "visual-demo-software-stress-report-v1")
            self.assertEqual(report_json["label"], REQUIRED_LABEL)
            self.assertIn("unavailable_metrics", report_json)
            self.assertIn("measured_performance", report_json)

            with urllib.request.urlopen(server.url + "/api/report?format=markdown", timeout=4.0) as resp:
                self.assertEqual(resp.status, 200)
                md = resp.read().decode("utf-8")
                self.assertIn("# Gazebo Visual Demonstration — Software Performance & Stress-Test Report", md)
                self.assertIn("## Unavailable Measurements (Explicitly Distinguished)", md)
                self.assertIn("gazebo_gui_render_fps", md)
        finally:
            server.close()

    def test_launcher_script_syntax_and_isolation(self) -> None:
        proc = subprocess.run(["bash", "-n", str(LAUNCH_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        launch_src = LAUNCH_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(REQUIRED_LABEL, launch_src)
        self.assertIn('GZ_PARTITION="swarm_visual_demo"', launch_src)
        exec_lines = "\n".join(
            line for line in launch_src.splitlines() if not line.lstrip().startswith("#")
        )
        for forbidden in ("MicroXRCEAgent", "ros2 launch", "px4_sitl", "mavlink"):
            self.assertNotIn(forbidden, exec_lines)

    def test_backend_lifecycle_survives_completion_reset_stop_gz_exit_and_replays(self) -> None:
        """Regression test: backend HTTP server must remain alive after completion,
        reset, stop, pause/resume, repeated replays, and even if --gz-pid exits."""
        # Pick a free loopback port.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        # Spawn a dummy short-lived process to simulate --gz-pid exiting mid-session.
        dummy_gz = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.4)"])
        proc = subprocess.Popen(
            [
                sys.executable,
                str(PLAYER_SCRIPT),
                "--trajectories",
                str(TRAJ_PATH),
                "--offline",
                "--no-browser",
                "--speed",
                "45.0",
                "--fps",
                "20.0",
                "--dashboard-port",
                str(port),
                "--gz-pid",
                str(dummy_gz.pid),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        base_url = f"http://127.0.0.1:{port}"

        try:
            # 1. Wait for server startup.
            state = None
            for _ in range(50):
                try:
                    st, state = _http_json(base_url + "/api/state")
                    if st == 200:
                        break
                except Exception:
                    time.sleep(0.08)
            self.assertIsNotNone(state, "Backend server failed to start")

            # 2. Wait for 54s animation (at 45x -> ~1.2 s) to reach COMPLETED (100%)
            #    AND wait for dummy_gz PID to exit completely.
            dummy_gz.wait(timeout=4.0)
            completed = False
            for _ in range(50):
                self.assertIsNone(proc.poll(), "Backend exited prematurely before completion!")
                st, state = _http_json(base_url + "/api/state")
                self.assertEqual(st, 200)
                if state["playback"]["status"] == "COMPLETED":
                    completed = True
                    break
                time.sleep(0.1)
            self.assertTrue(completed, "Animation did not reach COMPLETED state")
            self.assertAlmostEqual(float(state["progress_pct"]), 100.0, places=1)

            # 3. Hold past completion for >1 s: server MUST stay alive & hold COMPLETED scene.
            time.sleep(1.1)
            self.assertIsNone(proc.poll(), "Backend terminated after animation completion!")
            st, held = _http_json(base_url + "/api/state")
            self.assertEqual(st, 200)
            self.assertEqual(held["playback"]["status"], "COMPLETED")
            self.assertAlmostEqual(float(held["progress_pct"]), 100.0, places=1)

            # 4. Reports & metrics MUST remain accessible after completion.
            st_m, metrics = _http_json(base_url + "/api/metrics")
            self.assertEqual(st_m, 200)
            self.assertGreater(metrics["playback_timing"]["total_ticks"], 0)
            st_r, rep_json = _http_json(base_url + "/api/report?format=json")
            self.assertEqual(st_r, 200)
            self.assertEqual(rep_json["playback_summary"]["status"], "COMPLETED")
            with urllib.request.urlopen(base_url + "/api/report?format=markdown", timeout=4.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("COMPLETED", resp.read().decode("utf-8"))

            # 5. Switch destination zone & environment after completion -> Reset -> Run -> Pause -> Resume -> Complete!
            st_c, cfg_res = _http_json(
                base_url + "/api/config",
                method="POST",
                body={"zone": "B", "weather": "heavy_rain", "wind_pct": 60, "birds": True, "clutter": True, "speed": 4.0},
            )
            self.assertEqual(st_c, 200)
            self.assertEqual(cfg_res["state"]["config"]["zone"], "B")
            self.assertEqual(cfg_res["state"]["playback"]["status"], "IDLE")

            st_run, _ = _http_json(base_url + "/api/control", method="POST", body={"action": "run"})
            self.assertEqual(st_run, 200)
            time.sleep(0.35)
            st_p, paused = _http_json(base_url + "/api/control", method="POST", body={"action": "pause"})
            self.assertEqual(st_p, 200)
            self.assertEqual(paused["state"]["playback"]["status"], "PAUSED")
            t_paused = float(paused["state"]["t"])
            self.assertGreater(t_paused, 0.2)
            time.sleep(0.30)
            _, still_paused = _http_json(base_url + "/api/state")
            self.assertAlmostEqual(float(still_paused["t"]), t_paused, places=2)

            st_res, resumed = _http_json(base_url + "/api/control", method="POST", body={"action": "resume"})
            self.assertEqual(st_res, 200)
            self.assertEqual(resumed["state"]["playback"]["status"], "RUNNING")
            time.sleep(0.35)
            _, after_resume = _http_json(base_url + "/api/state")
            self.assertGreater(float(after_resume["t"]), t_paused + 0.2)

            # 6. Reset returns to initial IDLE state without terminating backend.
            st_rst, reset_res = _http_json(base_url + "/api/control", method="POST", body={"action": "reset"})
            self.assertEqual(st_rst, 200)
            self.assertEqual(reset_res["state"]["playback"]["status"], "IDLE")
            self.assertAlmostEqual(float(reset_res["state"]["t"]), 0.0, places=2)
            self.assertIsNone(proc.poll(), "Backend terminated on Reset!")

            # 7. Replay Zone C, then Stop -> stops playback without terminating backend; reports remain accessible.
            st_z, _ = _http_json(base_url + "/api/config", method="POST", body={"zone": "C", "speed": 4.0})
            self.assertEqual(st_z, 200)
            st_r2, _ = _http_json(base_url + "/api/control", method="POST", body={"action": "run"})
            self.assertEqual(st_r2, 200)
            time.sleep(0.25)
            st_stp, stop_res = _http_json(base_url + "/api/control", method="POST", body={"action": "stop"})
            self.assertEqual(st_stp, 200)
            self.assertEqual(stop_res["state"]["playback"]["status"], "STOPPED")
            self.assertAlmostEqual(float(stop_res["state"]["t"]), 0.0, places=2)
            time.sleep(0.3)
            self.assertIsNone(proc.poll(), "Backend terminated on Stop!")
            st_rep_after_stop, _ = _http_json(base_url + "/api/report?format=json")
            self.assertEqual(st_rep_after_stop, 200)

            # 8. Explicit shutdown (SIGINT) cleanly terminates the backend with exit code 0.
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=5.0)
            self.assertEqual(rc, 0)
        finally:
            if dummy_gz.poll() is None:
                dummy_gz.terminate()
                dummy_gz.wait(timeout=2.0)
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5.0)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
