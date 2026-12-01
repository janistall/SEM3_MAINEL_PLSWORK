#!/usr/bin/env python3
"""Interactive prerecorded animation & live research dashboard player for Gazebo Harmonic.

Scripted illustration of proposed LiDAR and AI-assisted navigation.
Replays fixed prerecorded poses for selectable Destination Zones A, B, and C alongside
spinning LiDAR scan rings/rays, obstacle proximity highlights, movement trails, and
cosmetic visual-only weather, wind, bird, and obstacle-clutter effects over Gazebo
Harmonic's `/world/swarm_visual_demo/set_pose_vector` (and optional `light_config`)
services.

Serves an interactive loopback-only (127.0.0.1) browser control panel and genuine
software performance monitor. Completely disconnected from PX4, ROS 2 flight-control
topics, MAVLink, DDS, live sensing, and policy inference.
"""
from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from perf_monitor import PerformanceMonitor, render_markdown_report  # noqa: E402

DEFAULT_TRAJECTORIES = DEMO_DIR / "trajectories.json"
DASHBOARD_HTML = DEMO_DIR / "dashboard.html"
HIDDEN_Z = -12.0
REQUIRED_LABEL = "Scripted illustration of proposed LiDAR and AI-assisted navigation."

VALID_ZONES = ("A", "B", "C")
VALID_WEATHERS = ("clear", "light_rain", "heavy_rain", "fog", "thunderstorm", "night")
VALID_ACTIONS = ("run", "pause", "resume", "reset", "stop")

# Gazebo directional sun lighting profiles (diffuse RGB, specular RGB, intensity).
WEATHER_LIGHT_PROFILES: dict[str, dict[str, Any]] = {
    "clear": {"diffuse": (0.92, 0.92, 0.90), "specular": (0.30, 0.30, 0.30), "intensity": 1.05},
    "light_rain": {"diffuse": (0.64, 0.68, 0.74), "specular": (0.18, 0.20, 0.24), "intensity": 0.68},
    "heavy_rain": {"diffuse": (0.42, 0.46, 0.54), "specular": (0.12, 0.14, 0.18), "intensity": 0.45},
    "fog": {"diffuse": (0.68, 0.71, 0.74), "specular": (0.12, 0.12, 0.12), "intensity": 0.62},
    "thunderstorm": {"diffuse": (0.28, 0.31, 0.40), "specular": (0.10, 0.12, 0.18), "intensity": 0.30},
    "thunderstorm_flash": {"diffuse": (0.95, 0.97, 1.00), "specular": (0.65, 0.72, 0.85), "intensity": 1.75},
    "night": {"diffuse": (0.10, 0.14, 0.26), "specular": (0.06, 0.08, 0.14), "intensity": 0.14},
}


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return [qx, qy, qz, qw]


def _euler_yaw_quat(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]


def _quat_mul(q1: list[float], q2: list[float]) -> list[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def _slerp(
    q0: list[float], q1: list[float], alpha: float
) -> tuple[float, float, float, float]:
    """Shortest-arc spherical linear quaternion interpolation."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    if dot > 0.9995:
        x = x0 + alpha * (x1 - x0)
        y = y0 + alpha * (y1 - y0)
        z = z0 + alpha * (z1 - z0)
        w = w0 + alpha * (w1 - w0)
    else:
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * alpha
        s0 = math.sin(theta_0 - theta) / sin_theta_0
        s1 = math.sin(theta) / sin_theta_0
        x = s0 * x0 + s1 * x1
        y = s0 * y0 + s1 * y1
        z = s0 * z0 + s1 * z1
        w = s0 * w0 + s1 * w1
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    return x / norm, y / norm, z / norm, w / norm


def get_scenario_view(bundle: dict[str, Any], zone_id: str = "A") -> dict[str, Any]:
    """Return a unified scenario dict for Destination Zone A, B, or C."""
    zid = str(zone_id).upper()
    if zid == "A" or zid not in bundle.get("scenarios", {}):
        return bundle
    sc = bundle["scenarios"][zid]
    merged = dict(bundle)
    merged["goals"] = sc["goals"]
    merged["duration"] = sc["duration"]
    merged["dt"] = sc["dt"]
    merged["trail_schedule"] = sc["trail_schedule"]
    merged["geometry_checks"] = sc["geometry_checks"]
    merged["frames"] = sc["frames"]
    merged["active_zone"] = zid
    return merged


def current_act(data: dict[str, Any], t_sec: float) -> tuple[str, str]:
    for act in data.get("acts", []):
        if float(act["start"]) <= t_sec <= float(act["end"]):
            aid = str(act["id"])
            short_map = {
                "ground_staging": "STAGED",
                "takeoff": "TAKEOFF",
                "separation": "SPLITTING",
                "avoidance_weave": "WEAVING",
                "regrouping": "REGROUPING",
                "arrival_hold": "ARRIVED",
            }
            return str(act["name"]), short_map.get(aid, "IN FLIGHT")
    return "Destination Arrival & Final Hold", "ARRIVED"


def sample_frame_state(data: dict[str, Any], t_sec: float) -> dict[str, Any]:
    """Interpolate fixed prerecorded poses and lookup scripted visual perception flags."""
    drones: list[str] = data["drones"]
    wings: list[str] = data.get("wings", ["North Wing"] * 5 + ["South Wing"] * 5)
    frames: list[dict[str, Any]] = data["frames"]
    dt = float(data["dt"])
    duration = float(data["duration"])

    t_clamped = max(0.0, min(duration, float(t_sec)))
    idx_f = t_clamped / dt
    i0 = min(int(math.floor(idx_f)), len(frames) - 1)
    i1 = min(i0 + 1, len(frames) - 1)
    alpha = max(0.0, min(1.0, idx_f - i0))

    f0 = frames[i0]
    f1 = frames[i1]
    poses_out: list[tuple[str, list[float]]] = []
    drone_rows: list[dict[str, Any]] = []

    for idx, (name, p0, p1) in enumerate(zip(drones, f0["poses"], f1["poses"])):
        if i0 == i1 or alpha <= 1e-9:
            pose = list(p0)
        else:
            x = p0[0] + alpha * (p1[0] - p0[0])
            y = p0[1] + alpha * (p1[1] - p0[1])
            z = p0[2] + alpha * (p1[2] - p0[2])
            qx, qy, qz, qw = _slerp(p0[3:7], p1[3:7], alpha)
            pose = [x, y, z, qx, qy, qz, qw]
        poses_out.append((name, pose))
        alert = bool(f0["alerts"][idx])
        nearest = str(f0["nearest"][idx])
        arrived = bool(f0["arrived"][idx])
        drone_rows.append(
            {
                "id": name,
                "wing": wings[idx],
                "x": round(pose[0], 3),
                "y": round(pose[1], 3),
                "z": round(pose[2], 3),
                "alert": alert,
                "nearest": nearest,
                "arrived": arrived,
            }
        )

    act_name, short_stage = current_act(data, t_clamped)
    return {
        "t": t_clamped,
        "duration": duration,
        "progress_pct": (100.0 * t_clamped / duration) if duration > 0 else 100.0,
        "label": str(data.get("label", REQUIRED_LABEL)),
        "act_name": act_name,
        "short_stage": short_stage,
        "named_poses": poses_out,
        "drones": drone_rows,
        "glows": list(f0.get("glows", [])),
    }


def apply_cosmetic_wind_sway(
    state: dict[str, Any], wind_pct: float, env_time: float
) -> dict[str, Any]:
    """Apply bounded purely-cosmetic visual wind flutter to airborne prerecorded poses.

    Tapers cleanly to zero on the ground (t < 3.5 s) and during final goal hold (t > 44.5 s)
    so exact START_ZONE staging and GOAL_ZONE arrival alignment are preserved.
    """
    strength = max(0.0, min(1.0, float(wind_pct) / 100.0))
    if strength <= 1e-4:
        return state

    t = float(state["t"])
    # Smooth envelope: 0 on ground & final hold, 1 mid-flight.
    if t <= 3.5 or t >= 44.8:
        env = 0.0
    elif t < 7.0:
        env = (t - 3.5) / 3.5
    elif t > 42.0:
        env = (44.8 - t) / 2.8
    else:
        env = 1.0

    if env <= 1e-4:
        return state

    out_poses: list[tuple[str, list[float]]] = []
    out_drones: list[dict[str, Any]] = []
    for idx, ((name, pose), drow) in enumerate(zip(state["named_poses"], state["drones"])):
        x, y, z, qx, qy, qz, qw = pose
        if z <= 0.45:
            out_poses.append((name, list(pose)))
            out_drones.append(dict(drow))
            continue

        phase = env_time * (2.6 + 1.8 * strength) + idx * 0.93
        gust = math.sin(phase) + 0.45 * math.sin(phase * 1.73 + 0.6)
        # Strictly bounded visual flutter (<= 0.11 m at 100% wind) — well inside clearances.
        amp_xy = 0.075 * strength * env
        amp_z = 0.035 * strength * env
        dx = amp_xy * gust * 0.92
        dy = amp_xy * math.cos(phase * 0.85) * 0.65
        dz = amp_z * math.sin(phase * 1.35)

        d_roll = 0.085 * strength * env * gust
        d_pitch = 0.060 * strength * env * math.cos(phase * 1.1)
        q_sway = _euler_to_quat(d_roll, d_pitch, 0.0)
        q_new = _quat_mul([qx, qy, qz, qw], q_sway)
        norm = math.sqrt(sum(c * c for c in q_new)) or 1.0
        q_new = [c / norm for c in q_new]

        nx, ny, nz = x + dx, y + dy, max(0.35, z + dz)
        out_poses.append((name, [nx, ny, nz, q_new[0], q_new[1], q_new[2], q_new[3]]))
        nd = dict(drow)
        nd["x"] = round(nx, 3)
        nd["y"] = round(ny, 3)
        nd["z"] = round(nz, 3)
        out_drones.append(nd)

    updated = dict(state)
    updated["named_poses"] = out_poses
    updated["drones"] = out_drones
    return updated


def compute_birds_poses(
    bundle: dict[str, Any], env_time: float, enabled: bool
) -> tuple[list[tuple[str, list[float]]], list[dict[str, Any]]]:
    """Compute cosmetic visual-only animated bird poses for Gazebo and 2D arena map."""
    birds_cfg = bundle.get("birds_config", [])
    updates: list[tuple[str, list[float]]] = []
    birds_2d: list[dict[str, Any]] = []

    for idx, b in enumerate(birds_cfg):
        bid = str(b.get("id", f"bird_{idx}"))
        if not enabled:
            updates.append((bid, [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))
            continue

        theta = float(b["phase"]) + float(b["omega"]) * env_time
        cx, cy = float(b["cx"]), float(b["cy"])
        rx, ry = float(b["rx"]), float(b["ry"])
        x = cx + rx * math.cos(theta)
        y = cy + ry * math.sin(theta)
        z = float(b["z_base"]) + float(b["z_amp"]) * math.sin(2.0 * theta + idx)

        vx = -rx * float(b["omega"]) * math.sin(theta)
        vy = ry * float(b["omega"]) * math.cos(theta)
        yaw = math.atan2(vy, vx)
        bank = 0.24 * math.sin(theta * 2.0 + idx)
        pitch = -0.08 * math.cos(2.0 * theta + idx)
        q = _euler_to_quat(bank, pitch, yaw)
        updates.append((bid, [x, y, z, q[0], q[1], q[2], q[3]]))
        birds_2d.append({"id": bid, "x": round(x, 2), "y": round(y, 2), "z": round(z, 2), "yaw": round(yaw, 3)})

    return updates, birds_2d


def compute_environment_pose_updates(
    bundle: dict[str, Any],
    config: dict[str, Any],
    env_time: float,
    *,
    include_static_toggles: bool = True,
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]]:
    """Build Gazebo Pose_V updates for destination zones, clutter, birds, weather, and wind."""
    updates: list[tuple[str, list[float]]] = []
    counts = bundle.get("effect_counts", {})
    n_rain = int(counts.get("rain_sheets", 12))
    n_fog = int(counts.get("fog_layers", 4))
    n_clouds = int(counts.get("storm_clouds", 4))
    n_bolts = int(counts.get("lightning_bolts", 2))
    n_wind = int(counts.get("wind_ribbons", 10))

    zone_id = str(config.get("zone", "A")).upper()
    weather = str(config.get("weather", "clear"))
    wind_pct = max(0.0, min(100.0, float(config.get("wind_pct", 0))))
    wind_frac = wind_pct / 100.0
    birds_on = bool(config.get("birds", False))
    clutter_on = bool(config.get("clutter", False))

    # 1. Destination zone beacons + active selection ring.
    zones = bundle.get("destination_zones", {})
    z_info = zones.get(zone_id) or zones.get("A")
    if z_info is not None:
        zcx, zcy = float(z_info["center"][0]), float(z_info["center"][1])
        q_ring = _euler_yaw_quat(env_time * 0.35)
        updates.append(("active_zone_ring", [zcx, zcy, 0.0, q_ring[0], q_ring[1], q_ring[2], q_ring[3]]))
        if include_static_toggles:
            for idx, gp in enumerate(z_info["goals"]):
                updates.append((f"goal_beacon_{idx}", [float(gp[0]), float(gp[1]), float(gp[2]), 0.0, 0.0, 0.0, 1.0]))

    # 2. Obstacle clutter toggle.
    if include_static_toggles:
        for cobs in bundle.get("clutter_obstacles", []):
            cid = str(cobs["id"])
            cx, cy = float(cobs["x"]), float(cobs["y"])
            cyaw = float(cobs.get("yaw", 0.0))
            cq = _euler_yaw_quat(cyaw)
            cz = 0.0 if clutter_on else HIDDEN_Z
            updates.append((cid, [cx, cy, cz, cq[0], cq[1], cq[2], cq[3]]))

    # 3. Animated birds.
    bird_updates, birds_2d = compute_birds_poses(bundle, env_time, birds_on)
    if birds_on or include_static_toggles:
        updates.extend(bird_updates)

    # 4. Weather visuals: rain sheets, fog layers, storm clouds, lightning bolts, night canopy.
    active_rain = 0
    if weather == "light_rain":
        active_rain = min(n_rain, 6)
    elif weather in ("heavy_rain", "thunderstorm"):
        active_rain = n_rain

    rain_speed = 7.5 if weather == "light_rain" else 13.5
    rain_slant_pitch = 0.06 + 0.32 * wind_frac
    q_rain = _euler_to_quat(0.0, rain_slant_pitch, 0.28)
    for i in range(n_rain):
        if i < active_rain:
            col = i % 4
            row = i // 4
            rx = -9.5 + col * 6.3 + 0.9 * math.sin(env_time * 0.7 + i)
            ry = -8.0 + row * 8.0 + 0.7 * math.cos(env_time * 0.5 + i)
            rz = 10.5 - ((env_time * rain_speed + i * 1.45) % 9.5)
            updates.append((f"rain_sheet_{i}", [rx, ry, rz, q_rain[0], q_rain[1], q_rain[2], q_rain[3]]))
        elif include_static_toggles:
            updates.append((f"rain_sheet_{i}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))

    fog_active = weather == "fog"
    for i in range(n_fog):
        if fog_active:
            fx = 2.2 * math.sin(env_time * (0.18 + 0.04 * i) + i * 1.3)
            fy = 2.2 * math.cos(env_time * (0.14 + 0.03 * i) + i * 0.9)
            fz = 1.4 + i * 1.65
            updates.append((f"fog_layer_{i}", [fx, fy, fz, 0.0, 0.0, 0.0, 1.0]))
        elif include_static_toggles:
            updates.append((f"fog_layer_{i}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))

    clouds_active = weather in ("heavy_rain", "thunderstorm")
    cloud_anchors = ((-7.0, -5.5, 10.4), (7.0, -5.0, 10.9), (-6.5, 6.0, 11.2), (6.8, 6.2, 10.6))
    for i in range(n_clouds):
        if clouds_active:
            ax, ay, az = cloud_anchors[i % len(cloud_anchors)]
            drift = (env_time * (0.45 + 0.9 * wind_frac) + i * 3.1) % 8.0 - 4.0
            updates.append((f"storm_cloud_{i}", [ax + drift * 0.6, ay + drift * 0.2, az, 0.0, 0.0, 0.0, 1.0]))
        elif include_static_toggles:
            updates.append((f"storm_cloud_{i}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))

    # Periodic brief lightning bolt flashes in Thunderstorm (~0.24 s flash every 4.2 s).
    lightning_active = False
    if weather == "thunderstorm":
        cycle_pos = env_time % 4.2
        if cycle_pos < 0.24 or (0.36 < cycle_pos < 0.48):
            lightning_active = True
    bolt_spots = ((-11.2, 11.4), (11.8, -10.8), (-11.6, -11.2), (11.4, 11.2))
    flash_slot = int(env_time // 4.2) % len(bolt_spots)
    for i in range(n_bolts):
        if lightning_active and (i == 0 or (env_time % 8.4 < 0.24)):
            bx, by = bolt_spots[(flash_slot + i) % len(bolt_spots)]
            updates.append((f"lightning_bolt_{i}", [bx, by, 0.0, 0.0, 0.0, 0.0, 1.0]))
        elif weather == "thunderstorm" or include_static_toggles:
            updates.append((f"lightning_bolt_{i}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))

    if include_static_toggles:
        night_z = 0.0 if weather == "night" else HIDDEN_Z
        updates.append(("night_canopy", [0.0, 0.0, night_z, 0.0, 0.0, 0.0, 1.0]))

    # 5. Wind ribbons (WSW -> ENE streamlines scaling with wind_pct).
    active_wind = 0 if wind_pct <= 0.0 else max(2, min(n_wind, int(round(n_wind * wind_frac))))
    wind_yaw = 0.28
    q_wind = _euler_yaw_quat(wind_yaw)
    wind_speed = 4.2 + 11.0 * wind_frac
    cos_w, sin_w = math.cos(wind_yaw), math.sin(wind_yaw)
    for i in range(n_wind):
        if i < active_wind:
            s = ((env_time * wind_speed + i * 3.7) % 30.0) - 15.0
            lane = -11.0 + (i % 5) * 5.5 + (1.4 if i >= 5 else 0.0)
            wx = s * cos_w - lane * sin_w
            wy = s * sin_w + lane * cos_w
            wz = 1.6 + (i % 4) * 1.35 + 0.25 * math.sin(env_time * 2.5 + i)
            updates.append((f"wind_ribbon_{i}", [wx, wy, wz, q_wind[0], q_wind[1], q_wind[2], q_wind[3]]))
        elif include_static_toggles:
            updates.append((f"wind_ribbon_{i}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))

    env_meta = {
        "birds": birds_2d,
        "lightning_active": lightning_active,
        "active_rain_sheets": active_rain,
        "active_wind_ribbons": active_wind,
        "wind_dir_rad": wind_yaw,
    }
    return updates, env_meta


def build_scene_pose_updates(
    data: dict[str, Any],
    state: dict[str, Any],
    *,
    newly_dropped_beads: list[tuple[int, list[list[float]]]] = (),
    reset_all_trails: bool = False,
) -> list[tuple[str, list[float]]]:
    """Assemble Gazebo Pose_V updates for drones, spinning LiDAR rings, obstacle glows, and trails."""
    t = float(state["t"])
    updates: list[tuple[str, list[float]]] = list(state["named_poses"])

    for idx, d in enumerate(state["drones"]):
        x, y, z = float(d["x"]), float(d["y"]), float(d["z"])
        airborne = z > 0.34
        spin_yaw = 2.8 * t + idx * 0.62
        q_spin = _euler_yaw_quat(spin_yaw)
        hidden_pose = [x, y, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]
        active_pose = [x, y, z, q_spin[0], q_spin[1], q_spin[2], q_spin[3]]

        if not airborne:
            updates.append((f"lidar_clear_{idx}", hidden_pose))
            updates.append((f"lidar_alert_{idx}", hidden_pose))
        elif d["alert"]:
            updates.append((f"lidar_clear_{idx}", hidden_pose))
            updates.append((f"lidar_alert_{idx}", active_pose))
        else:
            updates.append((f"lidar_clear_{idx}", active_pose))
            updates.append((f"lidar_alert_{idx}", hidden_pose))

    active_glows = set(state.get("glows", []))
    for obs in data.get("glow_obstacles", []):
        oid = str(obs["id"])
        ox, oy = float(obs["x"]), float(obs["y"])
        gz = 0.0 if oid in active_glows else HIDDEN_Z
        updates.append((f"obs_glow_{oid}", [ox, oy, gz, 0.0, 0.0, 0.0, 1.0]))

    num_drones = len(data["drones"])
    if reset_all_trails:
        for i in range(num_drones):
            for k in range(int(data.get("trail_beads_per_drone", 16))):
                updates.append((f"trail_{i}_{k}", [0.0, 0.0, HIDDEN_Z, 0.0, 0.0, 0.0, 1.0]))
    for bead_idx, positions in newly_dropped_beads:
        for i, pos in enumerate(positions):
            updates.append((f"trail_{i}_{bead_idx}", [pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0]))

    return updates


def format_pose_vector_req(named_poses: list[tuple[str, list[float]]]) -> str:
    """Format `gz.msgs.Pose_V` protobuf text payload for `gz service`."""
    entries: list[str] = []
    for name, p in named_poses:
        x, y, z, qx, qy, qz, qw = p
        entries.append(
            f'pose {{ name: "{name}" '
            f"position {{ x: {x:.4f} y: {y:.4f} z: {z:.4f} }} "
            f"orientation {{ x: {qx:.5f} y: {qy:.5f} z: {qz:.5f} w: {qw:.5f} }} }}"
        )
    return " ".join(entries)


def format_sun_light_req(profile_key: str) -> str:
    """Format `gz.msgs.Light` protobuf text payload for `/world/.../light_config`."""
    prof = WEATHER_LIGHT_PROFILES.get(profile_key, WEATHER_LIGHT_PROFILES["clear"])
    dr, dg, db = prof["diffuse"]
    sr, sg, sb = prof["specular"]
    intensity = float(prof["intensity"])
    return (
        'name: "sun" type: DIRECTIONAL '
        f"diffuse {{ r: {dr:.3f} g: {dg:.3f} b: {db:.3f} a: 1.0 }} "
        f"specular {{ r: {sr:.3f} g: {sg:.3f} b: {sb:.3f} a: 1.0 }} "
        f"intensity: {intensity:.3f} "
        "direction { x: 0.001 y: 0.625 z: -0.780 } cast_shadows: false"
    )


class _GzPoseClient:
    """Sends prerecorded `Pose_V` & optional sun lighting updates to Gazebo Harmonic."""

    def __init__(self, world_name: str, *, offline: bool = False) -> None:
        self.world_name = world_name
        self.service = f"/world/{world_name}/set_pose_vector"
        self.light_service = f"/world/{world_name}/light_config"
        self.offline = bool(offline)
        self._node = None
        self._pose_v_cls = None
        self._light_cls = None
        self._bool_cls = None
        self.backend = "offline-simulation" if self.offline else "gz-service-cli"

        if self.offline:
            return

        for transport_mod, msgs_pkg in (
            ("gz.transport13", "gz.msgs10"),
            ("gz.transport13", "gz.msgs"),
            ("gz.transport", "gz.msgs"),
        ):
            try:
                t_mod = __import__(transport_mod, fromlist=["Node"])
                p_mod = __import__(f"{msgs_pkg}.pose_v_pb2", fromlist=["Pose_V"])
                b_mod = __import__(f"{msgs_pkg}.boolean_pb2", fromlist=["Boolean"])
                self._node = t_mod.Node()
                self._pose_v_cls = p_mod.Pose_V
                self._bool_cls = b_mod.Boolean
                try:
                    l_mod = __import__(f"{msgs_pkg}.light_pb2", fromlist=["Light"])
                    self._light_cls = l_mod.Light
                except Exception:
                    self._light_cls = None
                self.backend = f"python:{transport_mod}"
                break
            except Exception:
                continue

    def send(self, named_poses: list[tuple[str, list[float]]], timeout_ms: int = 500) -> bool:
        if self.offline:
            return True
        if self._node is not None and self._pose_v_cls is not None and self._bool_cls is not None:
            req = self._pose_v_cls()
            for name, p in named_poses:
                item = req.pose.add()
                item.name = name
                item.position.x, item.position.y, item.position.z = p[0], p[1], p[2]
                item.orientation.x, item.orientation.y, item.orientation.z, item.orientation.w = (
                    p[3],
                    p[4],
                    p[5],
                    p[6],
                )
            ok, rep = self._node.request(
                self.service, req, self._pose_v_cls, self._bool_cls, int(timeout_ms)
            )
            return bool(ok and getattr(rep, "data", True))

        req_str = format_pose_vector_req(named_poses)
        try:
            proc = subprocess.run(
                [
                    "gz",
                    "service",
                    "-s",
                    self.service,
                    "--reqtype",
                    "gz.msgs.Pose_V",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    str(int(timeout_ms)),
                    "--req",
                    req_str,
                ],
                capture_output=True,
                text=True,
                timeout=max(1.8, timeout_ms / 1000.0 + 1.0),
                check=False,
            )
            return proc.returncode == 0 and "data: true" in proc.stdout.lower()
        except Exception:
            return False

    def set_sun_light(self, profile_key: str, timeout_ms: int = 350) -> bool:
        """Best-effort sun lighting update in Gazebo Harmonic (never blocks playback)."""
        if self.offline:
            return True
        prof = WEATHER_LIGHT_PROFILES.get(profile_key, WEATHER_LIGHT_PROFILES["clear"])
        if self._node is not None and self._light_cls is not None and self._bool_cls is not None:
            try:
                req = self._light_cls()
                req.name = "sun"
                req.type = 2  # DIRECTIONAL
                req.diffuse.r, req.diffuse.g, req.diffuse.b = prof["diffuse"]
                req.diffuse.a = 1.0
                req.specular.r, req.specular.g, req.specular.b = prof["specular"]
                req.specular.a = 1.0
                req.intensity = float(prof["intensity"])
                req.direction.x, req.direction.y, req.direction.z = 0.001, 0.625, -0.780
                req.cast_shadows = False
                ok, rep = self._node.request(
                    self.light_service, req, self._light_cls, self._bool_cls, int(timeout_ms)
                )
                return bool(ok and getattr(rep, "data", True))
            except Exception:
                return False

        req_str = format_sun_light_req(profile_key)
        try:
            proc = subprocess.run(
                [
                    "gz",
                    "service",
                    "-s",
                    self.light_service,
                    "--reqtype",
                    "gz.msgs.Light",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    str(int(timeout_ms)),
                    "--req",
                    req_str,
                ],
                capture_output=True,
                text=True,
                timeout=max(1.0, timeout_ms / 1000.0 + 0.6),
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False


class PlaybackController:
    """Thread-safe interactive playback and cosmetic scenario state machine."""

    def __init__(
        self,
        bundle: dict[str, Any],
        perf: PerformanceMonitor,
        *,
        speed: float = 1.0,
        fps: float = 18.0,
        loop: bool = False,
        auto_start: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.bundle = bundle
        self.perf = perf

        self._presets_by_id: dict[str, dict[str, Any]] = {
            str(p["id"]): p for p in bundle.get("stress_presets", [])
        }
        self._config: dict[str, Any] = {
            "zone": "A",
            "weather": "clear",
            "wind_pct": 0,
            "birds": False,
            "clutter": False,
            "preset": "baseline",
            "speed": float(speed),
            "target_fps": float(fps),
            "loop": bool(loop),
            "target_cycles": None if loop else 1,
            "poll_ms": 120,
            "burst_concurrency": 1,
        }

        self._status: str = "RUNNING" if auto_start else "IDLE"
        self._sim_t: float = 0.0
        self._env_time: float = 0.0
        self._last_step_mono: float = time.monotonic()
        self._cycles_completed: int = 0
        self._next_trail_idx: int = 0
        self._dropped_trails_2d: list[dict[str, Any]] = []
        self._need_trail_reset: bool = True
        self._need_static_sync: bool = True
        self._last_light_profile: str = ""
        self._gazebo_connected: bool = False
        self._backend_name: str = "local"
        self._last_public_state: dict[str, Any] = {}

        # Initialize initial preview snapshot immediately.
        self._last_public_state = self._build_preview_state()

    def set_gazebo_info(self, *, connected: bool, backend: str | None = None) -> None:
        with self._lock:
            self._gazebo_connected = bool(connected)
            if backend is not None:
                self._backend_name = str(backend)
            if self._last_public_state:
                self._last_public_state["gazebo"] = {
                    "connected": self._gazebo_connected,
                    "backend": self._backend_name,
                }

    def sync_clock_now(self, now_mono: float | None = None) -> None:
        """Align step clock right after Gazebo becomes ready so t=0 starts smoothly."""
        with self._lock:
            self._last_step_mono = time.monotonic() if now_mono is None else float(now_mono)

    def build_initial_sync_updates(self) -> tuple[list[tuple[str, list[float]]], dict[str, Any], str]:
        """Build initial t=0.0 Gazebo sync poses without advancing the playback clock."""
        with self._lock:
            scen = self._active_scenario()
            state = sample_frame_state(scen, 0.0)
            updates = build_scene_pose_updates(scen, state, reset_all_trails=True)
            env_updates, env_meta = compute_environment_pose_updates(
                self.bundle, self._config, 0.0, include_static_toggles=True
            )
            updates.extend(env_updates)
            public_state = self._compose_public_state(state, env_meta)
            self._last_public_state = public_state
            return updates, public_state, str(self._config["weather"])

    def _active_scenario(self) -> dict[str, Any]:
        return get_scenario_view(self.bundle, str(self._config["zone"]))

    def _build_preview_state(self) -> dict[str, Any]:
        scen = self._active_scenario()
        state = sample_frame_state(scen, self._sim_t)
        state = apply_cosmetic_wind_sway(state, self._config["wind_pct"], self._env_time)
        _, env_meta = compute_environment_pose_updates(
            self.bundle, self._config, self._env_time, include_static_toggles=False
        )
        return self._compose_public_state(state, env_meta)

    def _compose_public_state(
        self, frame_state: dict[str, Any], env_meta: dict[str, Any]
    ) -> dict[str, Any]:
        zid = str(self._config["zone"])
        z_meta = self.bundle.get("destination_zones", {}).get(zid, {})
        pub = {k: v for k, v in frame_state.items() if k != "named_poses"}
        pub["dropped_trails"] = list(self._dropped_trails_2d)
        pub["playback"] = {
            "status": self._status,
            "t": round(self._sim_t, 3),
            "duration": float(frame_state["duration"]),
            "cycles_completed": self._cycles_completed,
            "target_cycles": self._config["target_cycles"],
            "zone": zid,
            "zone_name": str(z_meta.get("name", f"Zone {zid}")),
            "zone_description": str(z_meta.get("description", "")),
            "geometry_checks": z_meta.get("geometry_checks", self.bundle.get("geometry_checks", {})),
        }
        pub["config"] = dict(self._config)
        pub["environment"] = env_meta
        pub["gazebo"] = {
            "connected": self._gazebo_connected,
            "backend": self._backend_name,
        }
        return pub

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._config)

    def get_playback_summary(self) -> dict[str, Any]:
        with self._lock:
            zid = str(self._config["zone"])
            z_meta = self.bundle.get("destination_zones", {}).get(zid, {})
            return {
                "status": self._status,
                "t": round(self._sim_t, 3),
                "duration": float(self._active_scenario()["duration"]),
                "cycles_completed": self._cycles_completed,
                "target_cycles": self._config["target_cycles"],
                "zone": zid,
                "zone_name": str(z_meta.get("name", f"Zone {zid}")),
            }

    def get_public_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_public_state)

    def get_target_fps(self) -> float:
        with self._lock:
            return float(self._config["target_fps"])

    def _reset_timeline_locked(self) -> None:
        self._sim_t = 0.0
        self._next_trail_idx = 0
        self._dropped_trails_2d = []
        self._need_trail_reset = True
        self._need_static_sync = True

    def apply_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply configuration changes immediately without restarting Gazebo."""
        if not isinstance(patch, dict):
            raise ValueError("Config payload must be a JSON object.")

        with self._lock:
            changed_zone = False
            manual_override = False

            if "zone" in patch:
                z = str(patch["zone"]).upper().strip()
                if z not in VALID_ZONES:
                    raise ValueError(f"Invalid destination zone '{z}'. Expected one of {VALID_ZONES}.")
                if z != self._config["zone"]:
                    self._config["zone"] = z
                    changed_zone = True
                    manual_override = True

            if "weather" in patch:
                w = str(patch["weather"]).lower().strip()
                if w not in VALID_WEATHERS:
                    raise ValueError(f"Invalid weather '{w}'. Expected one of {VALID_WEATHERS}.")
                if w != self._config["weather"]:
                    self._config["weather"] = w
                    self._need_static_sync = True
                    manual_override = True

            if "wind_pct" in patch:
                try:
                    wp = int(round(float(patch["wind_pct"])))
                except (TypeError, ValueError) as exc:
                    raise ValueError("wind_pct must be a number between 0 and 100.") from exc
                if wp < 0 or wp > 100:
                    raise ValueError("wind_pct must be between 0 and 100.")
                if wp != self._config["wind_pct"]:
                    self._config["wind_pct"] = wp
                    self._need_static_sync = True
                    manual_override = True

            if "birds" in patch:
                b = bool(patch["birds"])
                if b != self._config["birds"]:
                    self._config["birds"] = b
                    self._need_static_sync = True
                    manual_override = True

            if "clutter" in patch:
                c = bool(patch["clutter"])
                if c != self._config["clutter"]:
                    self._config["clutter"] = c
                    self._need_static_sync = True
                    manual_override = True

            if "speed" in patch:
                try:
                    sp = float(patch["speed"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("speed must be a positive number.") from exc
                if not (0.25 <= sp <= 4.0):
                    raise ValueError("speed must be between 0.25 and 4.0.")
                if abs(sp - self._config["speed"]) > 1e-6:
                    self._config["speed"] = round(sp, 2)
                    manual_override = True

            if "loop" in patch:
                lp = bool(patch["loop"])
                if lp != self._config["loop"]:
                    self._config["loop"] = lp
                    self._config["target_cycles"] = None if lp else 1
                    manual_override = True

            if manual_override and "preset" not in patch:
                self._config["preset"] = "custom"

            if changed_zone:
                self._reset_timeline_locked()
                if self._status in ("COMPLETED", "STOPPED"):
                    self._status = "IDLE"

            self._last_public_state = self._build_preview_state()
            return dict(self._last_public_state)

    def apply_preset(self, preset_id: str) -> dict[str, Any]:
        """Apply one of the 6 stress-test presets cleanly."""
        pid = str(preset_id).lower().strip()
        preset = self._presets_by_id.get(pid)
        if preset is None:
            raise ValueError(
                f"Invalid stress-test preset '{pid}'. Expected one of {sorted(self._presets_by_id)}."
            )

        with self._lock:
            pcfg = preset["config"]
            self._config.update(
                {
                    "zone": str(pcfg["zone"]),
                    "weather": str(pcfg["weather"]),
                    "wind_pct": int(pcfg["wind_pct"]),
                    "birds": bool(pcfg["birds"]),
                    "clutter": bool(pcfg["clutter"]),
                    "speed": float(pcfg["speed"]),
                    "target_fps": float(pcfg["target_fps"]),
                    "loop": bool(pcfg["loop"]),
                    "target_cycles": pcfg.get("target_cycles"),
                    "poll_ms": int(pcfg.get("poll_ms", 120)),
                    "burst_concurrency": int(pcfg.get("burst_concurrency", 1)),
                    "preset": pid,
                }
            )
            self._cycles_completed = 0
            self._reset_timeline_locked()
            self.perf.reset_run_metrics()
            if self._status in ("COMPLETED", "STOPPED"):
                self._status = "IDLE"
            self._last_step_mono = time.monotonic()
            self._last_public_state = self._build_preview_state()
            return dict(self._last_public_state)

    def control(self, action: str) -> dict[str, Any]:
        """Execute Run, Pause, Resume, Reset, or Stop playback commands."""
        act = str(action).lower().strip()
        if act not in VALID_ACTIONS:
            raise ValueError(f"Invalid control action '{act}'. Expected one of {VALID_ACTIONS}.")

        with self._lock:
            now = time.monotonic()
            if act == "run":
                if self._status == "PAUSED":
                    self._status = "RUNNING"
                    self._last_step_mono = now
                else:
                    self._cycles_completed = 0
                    self._reset_timeline_locked()
                    self.perf.reset_run_metrics()
                    self._status = "RUNNING"
                    self._last_step_mono = now
            elif act == "pause":
                if self._status == "RUNNING":
                    self._status = "PAUSED"
                    self.perf.mark_pause_gap()
            elif act == "resume":
                if self._status == "PAUSED":
                    self._status = "RUNNING"
                    self._last_step_mono = now
            elif act == "reset":
                self._cycles_completed = 0
                self._reset_timeline_locked()
                self.perf.reset_run_metrics()
                self._status = "IDLE"
                self._last_step_mono = now
            elif act == "stop":
                self._reset_timeline_locked()
                self._status = "STOPPED"
                self.perf.mark_pause_gap()
                self._last_step_mono = now

            self._last_public_state = self._build_preview_state()
            return dict(self._last_public_state)

    def step(
        self, now_mono: float | None = None
    ) -> tuple[list[tuple[str, list[float]]], dict[str, Any], str | None]:
        """Advance playback & cosmetic animations by one tick and produce Gazebo Pose_V updates."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            dt_wall = max(0.0, min(0.5, now - self._last_step_mono))
            self._last_step_mono = now

            scen = self._active_scenario()
            duration = float(scen["duration"])
            trail_schedule: list[dict[str, Any]] = scen.get("trail_schedule", [])

            if self._status == "RUNNING":
                self._env_time += dt_wall
                self._sim_t += dt_wall * float(self._config["speed"])
                if self._sim_t >= duration:
                    self._cycles_completed += 1
                    target_cycles = self._config.get("target_cycles")
                    should_loop = bool(self._config.get("loop")) and (
                        target_cycles is None or self._cycles_completed < int(target_cycles)
                    )
                    if should_loop:
                        self._reset_timeline_locked()
                    else:
                        self._sim_t = duration
                        self._status = "COMPLETED"
            elif self._status == "COMPLETED":
                # Keep LiDAR rings & cosmetic weather/birds gently animating in final hold.
                self._env_time += dt_wall
            elif self._status in ("IDLE", "STOPPED"):
                # Keep cosmetic environment preview gently moving while staged on START_ZONE.
                self._env_time += dt_wall * 0.65

            state = sample_frame_state(scen, self._sim_t)
            state = apply_cosmetic_wind_sway(state, self._config["wind_pct"], self._env_time)
            # Use env_time for smooth spinning LiDAR rings during hold as well.
            if self._status == "COMPLETED":
                state["t"] = duration + (self._env_time % 1000.0)

            newly_dropped: list[tuple[int, list[list[float]]]] = []
            while self._next_trail_idx < len(trail_schedule) and self._sim_t >= float(
                trail_schedule[self._next_trail_idx]["t"]
            ):
                entry = trail_schedule[self._next_trail_idx]
                newly_dropped.append((int(entry["index"]), entry["positions"]))
                for d_idx, pos in enumerate(entry["positions"]):
                    self._dropped_trails_2d.append({"drone_idx": d_idx, "x": pos[0], "y": pos[1]})
                self._next_trail_idx += 1

            updates = build_scene_pose_updates(
                scen,
                state,
                newly_dropped_beads=newly_dropped,
                reset_all_trails=self._need_trail_reset,
            )
            self._need_trail_reset = False

            env_updates, env_meta = compute_environment_pose_updates(
                self.bundle,
                self._config,
                self._env_time,
                include_static_toggles=self._need_static_sync,
            )
            self._need_static_sync = False
            updates.extend(env_updates)

            # Determine desired Gazebo sun light profile (only send when changed).
            desired_light = (
                "thunderstorm_flash"
                if (self._config["weather"] == "thunderstorm" and env_meta["lightning_active"])
                else str(self._config["weather"])
            )
            light_to_send: str | None = None
            if desired_light != self._last_light_profile:
                self._last_light_profile = desired_light
                light_to_send = desired_light

            # Restore real sim_t on public state.
            state["t"] = min(duration, self._sim_t)
            public_state = self._compose_public_state(state, env_meta)
            self._last_public_state = public_state
            return updates, public_state, light_to_send


class _DashboardServer:
    """Loopback-only HTTP server (127.0.0.1) serving the interactive dashboard & API."""

    def __init__(
        self,
        meta_payload: dict[str, Any],
        *,
        controller: PlaybackController | None = None,
        perf: PerformanceMonitor | None = None,
        port: int = 8788,
    ) -> None:
        self._lock = threading.Lock()
        self._meta_bytes = json.dumps(meta_payload).encode("utf-8")
        self._state_bytes = b"{}"
        self._html_bytes = (
            DASHBOARD_HTML.read_bytes()
            if DASHBOARD_HTML.is_file()
            else b"<h1>Dashboard missing</h1>"
        )
        self.controller = controller
        self.perf = perf
        self.server: http.server.ThreadingHTTPServer | None = None
        self.url: str = ""
        self.host: str = "127.0.0.1"
        self.port: int = 0

        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status: int,
                content_type: str,
                body: bytes,
                *,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, obj: Any) -> None:
                self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 1024 * 256:
                    raise ValueError("Invalid or empty request body.")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object.")
                return data

            def do_GET(self) -> None:  # noqa: N802
                t0 = time.monotonic()
                status = 200
                try:
                    parsed = urllib.parse.urlparse(self.path)
                    path = parsed.path
                    qs = urllib.parse.parse_qs(parsed.query)

                    if path in ("/", "/index.html"):
                        self._send_bytes(200, "text/html; charset=utf-8", outer._html_bytes)
                    elif path == "/api/meta":
                        self._send_bytes(200, "application/json; charset=utf-8", outer._meta_bytes)
                    elif path == "/api/state":
                        if outer.controller is not None:
                            payload = json.dumps(outer.controller.get_public_state()).encode("utf-8")
                        else:
                            with outer._lock:
                                payload = outer._state_bytes
                        self._send_bytes(200, "application/json; charset=utf-8", payload)
                    elif path == "/api/metrics":
                        if outer.perf is None:
                            status = 503
                            self._send_json(status, {"error": "Performance monitor not attached."})
                        else:
                            self._send_json(200, outer.perf.snapshot())
                    elif path == "/api/report":
                        if outer.perf is None or outer.controller is None:
                            status = 503
                            self._send_json(status, {"error": "Report service not initialized."})
                        else:
                            fmt = (qs.get("format", ["json"])[0] or "json").lower()
                            report = outer.perf.build_report(
                                config=outer.controller.get_config(),
                                playback=outer.controller.get_playback_summary(),
                            )
                            if fmt in ("md", "markdown"):
                                md = render_markdown_report(report).encode("utf-8")
                                self._send_bytes(
                                    200,
                                    "text/markdown; charset=utf-8",
                                    md,
                                    extra_headers={
                                        "Content-Disposition": 'attachment; filename="visual_demo_stress_report.md"'
                                    },
                                )
                            else:
                                raw = json.dumps(report, indent=2).encode("utf-8")
                                self._send_bytes(
                                    200,
                                    "application/json; charset=utf-8",
                                    raw,
                                    extra_headers={
                                        "Content-Disposition": 'attachment; filename="visual_demo_stress_report.json"'
                                    },
                                )
                    else:
                        status = 404
                        self._send_json(status, {"error": f"Not found: {path}"})
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    status = 500
                    if outer.perf is not None:
                        outer.perf.record_exception()
                    try:
                        self._send_json(status, {"error": str(exc)})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    if outer.perf is not None:
                        outer.perf.record_http(status, (time.monotonic() - t0) * 1000.0)

            def do_POST(self) -> None:  # noqa: N802
                t0 = time.monotonic()
                status = 200
                try:
                    path = urllib.parse.urlparse(self.path).path
                    if outer.controller is None:
                        status = 503
                        self._send_json(status, {"error": "Interactive controller unavailable."})
                        return

                    body = self._read_json_body()
                    if path == "/api/config":
                        state = outer.controller.apply_config(body)
                        self._send_json(200, {"ok": True, "state": state})
                    elif path == "/api/control":
                        state = outer.controller.control(str(body.get("action", "")))
                        self._send_json(200, {"ok": True, "state": state})
                    elif path == "/api/preset":
                        state = outer.controller.apply_preset(str(body.get("preset", "")))
                        self._send_json(200, {"ok": True, "state": state})
                    elif path == "/api/client-metrics":
                        if outer.perf is not None:
                            outer.perf.update_client_metrics(body)
                        self._send_json(200, {"ok": True})
                    else:
                        status = 404
                        self._send_json(status, {"error": f"Not found: {path}"})
                except (BrokenPipeError, ConnectionResetError):
                    return
                except ValueError as exc:
                    status = 400
                    try:
                        self._send_json(status, {"ok": False, "error": str(exc)})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                except Exception as exc:
                    status = 500
                    if outer.perf is not None:
                        outer.perf.record_exception()
                    try:
                        self._send_json(status, {"ok": False, "error": str(exc)})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    if outer.perf is not None:
                        outer.perf.record_http(status, (time.monotonic() - t0) * 1000.0)

        class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        for candidate_port in (int(port), 0):
            try:
                self.server = _ReusableThreadingHTTPServer(("127.0.0.1", candidate_port), _Handler)
                bound_port = self.server.server_address[1]
                self.port = bound_port
                self.url = f"http://127.0.0.1:{bound_port}"
                thread = threading.Thread(target=self.server.serve_forever, daemon=True)
                thread.start()
                break
            except OSError:
                continue

    def update(self, public_state: dict[str, Any]) -> None:
        raw = json.dumps(public_state).encode("utf-8")
        with self._lock:
            self._state_bytes = raw

    def close(self) -> None:
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass


def build_meta_payload(bundle: dict[str, Any], *, backend: str = "gz-service-cli") -> dict[str, Any]:
    """Assemble static arena & control-panel metadata served at GET /api/meta."""
    return {
        "label": bundle.get("label", REQUIRED_LABEL),
        "disclaimer": bundle.get("disclaimer", ""),
        "backend": backend,
        "acts": bundle.get("acts", []),
        "drones": bundle["drones"],
        "colors_rgb": bundle["colors_rgb"],
        "starts": bundle["starts"],
        "goals": bundle["goals"],
        "obstacles": bundle["obstacles"],
        "clutter_obstacles": bundle.get("clutter_obstacles", []),
        "destination_zones": bundle.get("destination_zones", {}),
        "weather_options": bundle.get("weather_options", []),
        "stress_presets": bundle.get("stress_presets", []),
    }


def render_terminal_dashboard(
    state: dict[str, Any], *, dashboard_url: str, backend: str
) -> str:
    """Build a compact ANSI terminal status readout for the host terminal."""
    pct = float(state["progress_pct"])
    filled = int(round(pct / 100.0 * 32))
    bar = "#" * filled + "-" * (32 - filled)
    clear_n = sum(1 for d in state["drones"] if not d["alert"])
    alert_n = sum(1 for d in state["drones"] if d["alert"])
    arrived_n = sum(1 for d in state["drones"] if d["arrived"])
    cfg = state.get("config", {})
    pb = state.get("playback", {})

    lines = [
        "=" * 86,
        f"  {state['label']}",
        "  VISUAL ANIMATION ONLY — NO PX4 / ROS 2 / MAVLINK / DDS / LIVE SENSING / AI METRICS",
        "=" * 86,
        f"  Scenario : Zone {cfg.get('zone', 'A')} | Status={pb.get('status', 'RUNNING')} | "
        f"Preset={cfg.get('preset', 'baseline')} | Cycles={pb.get('cycles_completed', 0)}",
        f"  Env      : Weather={cfg.get('weather', 'clear')} | Wind={cfg.get('wind_pct', 0)}% | "
        f"Birds={'ON' if cfg.get('birds') else 'OFF'} | Clutter={'ON' if cfg.get('clutter') else 'OFF'}",
        f"  Act      : {state['act_name']}",
        f"  Progress : [{bar}] {pct:5.1f}%  ({state['t']:4.1f}s / {state['duration']:.1f}s)",
        f"  Summary  : Clear={clear_n}/10 | Nearby-Obstacle Highlight={alert_n}/10 | Arrived={arrived_n}/10",
        f"  Web UI   : {dashboard_url or 'disabled'}   (Gazebo backend: {backend})",
        "-" * 86,
        f"  {'DRONE ID':<14} {'WING':<11} {'ALT(m)':>6}   {'ILLUSTRATED PERCEPTION':<28} {'DESTINATION'}",
    ]
    for d in state["drones"]:
        perc = (
            f"\033[91mNEAR: {d['nearest']}\033[0m"
            if d["alert"]
            else "\033[92mCLEAR SPACE\033[0m"
        )
        if d["arrived"]:
            dest = "\033[92mARRIVED\033[0m"
        elif d["z"] > 0.35:
            dest = state["short_stage"]
        else:
            dest = "STAGED"
        raw_perc = f"NEAR: {d['nearest']}" if d["alert"] else "CLEAR SPACE"
        pad = " " * max(1, 28 - len(raw_perc))
        lines.append(
            f"  {d['id']:<14} {d['wing']:<11} {d['z']:>6.2f}   {perc}{pad} {dest}"
        )
    lines.append("-" * 86)
    lines.append("  Use the browser dashboard to switch zones/weather/presets. Ctrl+C to exit.")
    return "\n".join(lines)


def _pid_alive(pid: int | None) -> bool:
    """Return True if pid is None/unset or refers to a live (non-zombie) process."""
    if pid is None or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen >= 0:
            fields = raw[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        pass
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive 10-drone Gazebo visual research demo player and dashboard server."
    )
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--speed", type=float, default=1.0, help="Initial playback speed multiplier.")
    parser.add_argument("--fps", type=float, default=18.0, help="Target animation update Hz.")
    parser.add_argument("--loop", action="store_true", help="Continuously loop playback.")
    parser.add_argument("--start-idle", action="store_true", help="Start staged on START_ZONE instead of auto-playing.")
    parser.add_argument("--offline", action="store_true", help="Run dashboard & playback loop without connecting to Gazebo.")
    parser.add_argument("--dashboard-port", type=int, default=8788, help="Loopback HTTP port (default 8788).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser dashboard.")
    parser.add_argument("--gz-pid", type=int, default=None, help="Gazebo PID to monitor for CPU/RAM metrics.")
    parser.add_argument("--ready-timeout", type=float, default=35.0)
    args = parser.parse_args(argv)

    if args.speed <= 0.0 or args.fps <= 0.0:
        raise SystemExit("--speed and --fps must be > 0")

    bundle = json.loads(args.trajectories.read_text(encoding="utf-8"))
    world_name = str(bundle["world_name"])

    running = True

    def _handle_stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    client = _GzPoseClient(world_name, offline=bool(args.offline))
    perf = PerformanceMonitor(gz_pid=args.gz_pid, gazebo_connected=False)
    controller = PlaybackController(
        bundle,
        perf,
        speed=args.speed,
        fps=args.fps,
        loop=args.loop,
        auto_start=not args.start_idle,
    )
    controller.set_gazebo_info(connected=False, backend=client.backend)
    meta_payload = build_meta_payload(bundle, backend=client.backend)
    dashboard = _DashboardServer(
        meta_payload,
        controller=controller,
        perf=perf,
        port=args.dashboard_port,
    )

    print("=" * 86)
    print(f"  {bundle.get('label', REQUIRED_LABEL)}")
    print("  VISUAL ANIMATION ONLY — NO PX4 / ROS 2 / MAVLINK / DDS")
    print("=" * 86)
    print(f"Dashboard  : {dashboard.url}")
    if dashboard.port != int(args.dashboard_port) and int(args.dashboard_port) != 0:
        print(
            f"WARNING    : Requested port {args.dashboard_port} was busy; bound to {dashboard.url}",
            file=sys.stderr,
        )
    print(f"Backend    : {client.backend} (partition={os.environ.get('GZ_PARTITION', 'default')})")
    if not args.offline:
        print("Waiting for Gazebo scene to become ready...")

    if dashboard.url and not args.no_browser:
        try:
            webbrowser.open(dashboard.url, new=2)
        except Exception:
            pass

    gazebo_ready = False
    if not args.offline:
        init_updates, init_state, init_light = controller.build_initial_sync_updates()
        dashboard.update(init_state)
        deadline = time.monotonic() + float(args.ready_timeout)
        while running and time.monotonic() < deadline:
            t_ipc0 = time.monotonic()
            ok = client.send(init_updates, timeout_ms=600)
            perf.record_ipc((time.monotonic() - t_ipc0) * 1000.0, ok, len(init_updates))
            if ok:
                gazebo_ready = True
                perf.set_gazebo_status(connected=True)
                controller.set_gazebo_info(connected=True, backend=client.backend)
                if init_light:
                    client.set_sun_light(init_light, timeout_ms=350)
                break
            if args.gz_pid is not None and not _pid_alive(args.gz_pid):
                break
            time.sleep(0.35)

        if not running:
            dashboard.close()
            return 0
        if not gazebo_ready:
            print(
                f"WARNING: Gazebo service {client.service} did not respond within "
                f"{args.ready_timeout:.0f}s; keeping HTTP dashboard active at {dashboard.url}.",
                file=sys.stderr,
            )

    # Start playback timeline cleanly after Gazebo readiness handshake completes.
    controller.sync_clock_now()

    is_tty = sys.stdout.isatty()
    stdout_broken = False
    last_term_draw = 0.0
    consecutive_ipc_failures = 0
    next_ipc_retry_mono = 0.0

    try:
        # Stay alive until explicit shutdown (SIGINT/SIGTERM) — NEVER exit on animation
        # completion, Reset, Stop, or Gazebo PID changes.
        while running:
            tick_start = time.monotonic()
            target_fps = controller.get_target_fps()
            frame_period = 1.0 / max(1.0, target_fps)

            try:
                updates, public_state, light_profile = controller.step(tick_start)
                if not args.offline:
                    should_send = gazebo_ready or (tick_start >= next_ipc_retry_mono)
                    if should_send:
                        t_ipc0 = time.monotonic()
                        ok = client.send(updates, timeout_ms=450)
                        perf.record_ipc((time.monotonic() - t_ipc0) * 1000.0, ok, len(updates))
                        if ok:
                            consecutive_ipc_failures = 0
                            if not gazebo_ready:
                                gazebo_ready = True
                                perf.set_gazebo_status(connected=True)
                                controller.set_gazebo_info(connected=True, backend=client.backend)
                            if light_profile:
                                client.set_sun_light(light_profile, timeout_ms=300)
                        else:
                            consecutive_ipc_failures += 1
                            if consecutive_ipc_failures >= 5:
                                gazebo_ready = False
                                perf.set_gazebo_status(connected=False)
                                controller.set_gazebo_info(connected=False, backend=client.backend)
                                next_ipc_retry_mono = tick_start + 1.5
                dashboard.update(public_state)
            except Exception:
                perf.record_exception()

            try:
                tick_ms = (time.monotonic() - tick_start) * 1000.0
                perf.record_tick(tick_ms, target_fps)
                perf.sample_system_resources()
            except Exception:
                perf.record_exception()

            if not stdout_broken and (tick_start - last_term_draw >= 0.5):
                last_term_draw = tick_start
                try:
                    cur_state = controller.get_public_state()
                    if is_tty:
                        frame_text = render_terminal_dashboard(
                            cur_state, dashboard_url=dashboard.url, backend=client.backend
                        )
                        sys.stdout.write("\033[2J\033[H" + frame_text + "\n")
                        sys.stdout.flush()
                    else:
                        cfg = cur_state.get("config", {})
                        pb = cur_state.get("playback", {})
                        print(
                            f"[{pb.get('status', 'RUN')} Zone={cfg.get('zone', 'A')} "
                            f"t={cur_state['t']:4.1f}s/{cur_state['duration']:.1f}s] "
                            f"{cur_state['act_name']} | weather={cfg.get('weather')} wind={cfg.get('wind_pct')}%",
                            flush=True,
                        )
                except BrokenPipeError:
                    stdout_broken = True
                except Exception:
                    perf.record_exception()

            sleep_for = frame_period - (time.monotonic() - tick_start)
            if sleep_for > 0.0:
                time.sleep(sleep_for)
    finally:
        dashboard.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
