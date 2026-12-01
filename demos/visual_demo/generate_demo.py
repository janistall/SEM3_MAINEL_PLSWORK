#!/usr/bin/env python3
"""Generate the interactive multi-scenario 10-drone Gazebo visual research demo.

Scripted illustration of proposed LiDAR and AI-assisted navigation.
Generates:
  - demos/visual_demo/worlds/swarm_visual_demo.sdf
  - demos/visual_demo/trajectories.json

Preserves the existing 54-second baseline animation (Destination Zone A) and adds
two additional prerecorded 54-second animations (Destination Zones B and C), plus
cosmetic visual-only SDF models for weather (rain, fog, storm clouds, lightning,
night canopy), wind ribbons, animated birds, and toggleable obstacle clutter.

All trajectories, obstacle highlights, LiDAR scan rings/rays, movement trails,
and environmental effects are fixed prerecorded / deterministic visual illustrations.
Completely disconnected from PX4, ROS 2, MAVLink, DDS, live sensing, autonomous
path planning, flight control, and policy inference.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
PACKAGED_SCENARIO = REPO_ROOT / "src" / "swarm_bringup" / "config" / "scenario.json"
PACKAGED_WORLD = REPO_ROOT / "src" / "swarm_bringup" / "worlds" / "swarm.sdf"
OUT_WORLD = DEMO_DIR / "worlds" / "swarm_visual_demo.sdf"
OUT_TRAJECTORIES = DEMO_DIR / "trajectories.json"

WORLD_NAME = "swarm_visual_demo"
GROUND_REST_Z = 0.24
HIDDEN_Z = -12.0  # Parked cleanly beneath opaque ground_plane when inactive.

REQUIRED_LABEL = "Scripted illustration of proposed LiDAR and AI-assisted navigation."

# Matches the exact 10-color palette of goal_beacon_0..9 in worlds/swarm.sdf.
DRONE_COLORS: list[tuple[float, float, float]] = [
    (0.10, 0.75, 1.00),
    (1.00, 0.45, 0.15),
    (0.70, 0.30, 1.00),
    (0.20, 0.90, 0.35),
    (1.00, 0.85, 0.15),
    (1.00, 0.25, 0.55),
    (0.25, 0.90, 0.80),
    (0.95, 0.55, 0.75),
    (0.55, 0.75, 1.00),
    (0.85, 0.95, 0.30),
]

# Total animation length: 54.0 s @ 20 Hz (1081 prerecorded frames) for every scenario.
TOTAL_DURATION = 54.0
SAMPLE_DT = 0.05
TRAIL_BEADS_PER_DRONE = 16
PROXIMITY_HIGHLIGHT_DIST = 2.45  # Illustrated proximity threshold (surface-to-surface, m).

# Counts of cosmetic visual-only models embedded in the SDF.
NUM_BIRDS = 6
NUM_RAIN_SHEETS = 12
NUM_FOG_LAYERS = 4
NUM_STORM_CLOUDS = 4
NUM_LIGHTNING_BOLTS = 2
NUM_WIND_RIBBONS = 10

# Prominent showcase obstacles of different shapes and heights added to the arena.
SHOWCASE_OBSTACLES: list[dict[str, Any]] = [
    {
        "id": "showcase_low_bunker",
        "label": "Low Bunker Block",
        "shape": "box",
        "x": -0.75,
        "y": -2.05,
        "sx": 1.45,
        "sy": 1.45,
        "height": 2.60,
        "yaw": 0.7854,
        "radius_eq": 1.03,
        "color": (0.34, 0.38, 0.44),
        "accent": (0.92, 0.55, 0.12),
        "glow": True,
    },
    {
        "id": "showcase_monolith",
        "label": "Central Stepped Tower",
        "shape": "stepped_tower",
        "x": 0.55,
        "y": 0.65,
        "sx": 2.00,
        "sy": 2.00,
        "height": 7.20,
        "yaw": 0.0,
        "radius_eq": 1.42,
        "color": (0.24, 0.28, 0.34),
        "accent": (0.95, 0.42, 0.12),
        "glow": True,
    },
    {
        "id": "showcase_north_block",
        "label": "North Stepped Structure",
        "shape": "box",
        "x": -3.10,
        "y": 9.40,
        "sx": 2.40,
        "sy": 1.25,
        "height": 4.60,
        "yaw": -0.30,
        "radius_eq": 1.35,
        "color": (0.22, 0.35, 0.48),
        "accent": (0.95, 0.72, 0.16),
        "glow": True,
    },
    {
        "id": "showcase_south_wall",
        "label": "South Barrier Wall",
        "shape": "box",
        "x": 2.20,
        "y": -2.85,
        "sx": 2.70,
        "sy": 1.05,
        "height": 3.80,
        "yaw": 0.52,
        "radius_eq": 1.45,
        "color": (0.42, 0.30, 0.26),
        "accent": (0.95, 0.48, 0.14),
        "glow": True,
    },
    {
        "id": "showcase_radar_tower",
        "label": "Tall Cylindrical Tower",
        "shape": "radar_tower",
        "x": 2.40,
        "y": 3.10,
        "radius": 0.76,
        "height": 6.40,
        "yaw": 0.0,
        "radius_eq": 0.76,
        "color": (0.28, 0.32, 0.38),
        "accent": (0.95, 0.35, 0.15),
        "glow": True,
    },
    {
        "id": "showcase_gantry_arch",
        "label": "East Portal Frame",
        "shape": "archway",
        "x": 12.60,
        "y": -2.80,
        "span": 3.60,
        "pillar_w": 0.55,
        "height": 5.80,
        "yaw": 0.7854,
        "radius_eq": 2.10,
        "color": (0.26, 0.34, 0.40),
        "accent": (0.92, 0.62, 0.14),
        "glow": False,
    },
]

# Toggleable cosmetic obstacle clutter props verified collision-free against Zones A, B, and C.
CLUTTER_OBSTACLES: list[dict[str, Any]] = [
    {
        "id": "clutter_0",
        "label": "Clutter Cargo Crate W",
        "shape": "crate",
        "x": -11.80,
        "y": -5.80,
        "sx": 1.25,
        "sy": 0.95,
        "height": 2.40,
        "yaw": 0.35,
        "radius_eq": 0.80,
        "color": (0.48, 0.38, 0.22),
        "accent": (0.95, 0.72, 0.15),
    },
    {
        "id": "clutter_1",
        "label": "Clutter Barrier S",
        "shape": "barrier",
        "x": -8.90,
        "y": -11.40,
        "sx": 1.90,
        "sy": 0.65,
        "height": 2.10,
        "yaw": -0.25,
        "radius_eq": 1.00,
        "color": (0.40, 0.44, 0.50),
        "accent": (0.92, 0.42, 0.12),
    },
    {
        "id": "clutter_2",
        "label": "Clutter Container SE",
        "shape": "crate",
        "x": 2.90,
        "y": -13.10,
        "sx": 1.70,
        "sy": 0.90,
        "height": 2.80,
        "yaw": 0.15,
        "radius_eq": 0.96,
        "color": (0.25, 0.40, 0.48),
        "accent": (0.95, 0.65, 0.18),
    },
    {
        "id": "clutter_3",
        "label": "Clutter Pylon E",
        "shape": "bollard",
        "x": 12.80,
        "y": 3.40,
        "radius": 0.58,
        "height": 4.40,
        "yaw": 0.0,
        "radius_eq": 0.58,
        "color": (0.42, 0.36, 0.46),
        "accent": (0.96, 0.52, 0.14),
    },
    {
        "id": "clutter_4",
        "label": "Clutter Stack NE",
        "shape": "crate",
        "x": 12.60,
        "y": 11.40,
        "sx": 1.40,
        "sy": 1.10,
        "height": 3.20,
        "yaw": -0.55,
        "radius_eq": 0.90,
        "color": (0.45, 0.34, 0.26),
        "accent": (0.94, 0.70, 0.16),
    },
    {
        "id": "clutter_5",
        "label": "Clutter Barrier E-North",
        "shape": "barrier",
        "x": 12.20,
        "y": 6.40,
        "sx": 1.85,
        "sy": 0.70,
        "height": 2.50,
        "yaw": 1.35,
        "radius_eq": 0.98,
        "color": (0.36, 0.42, 0.48),
        "accent": (0.92, 0.50, 0.14),
    },
    {
        "id": "clutter_6",
        "label": "Clutter Relay Mast NW",
        "shape": "bollard",
        "x": -12.80,
        "y": 11.90,
        "radius": 0.55,
        "height": 4.80,
        "yaw": 0.0,
        "radius_eq": 0.55,
        "color": (0.32, 0.38, 0.46),
        "accent": (0.96, 0.45, 0.14),
    },
    {
        "id": "clutter_7",
        "label": "Clutter Crate SW-Mid",
        "shape": "crate",
        "x": -12.60,
        "y": -0.80,
        "sx": 1.30,
        "sy": 1.00,
        "height": 2.90,
        "yaw": 0.48,
        "radius_eq": 0.82,
        "color": (0.44, 0.38, 0.30),
        "accent": (0.92, 0.62, 0.16),
    },
]

# Act timeline for dashboard & choreography clarity (54.0 s total).
ACTS: list[dict[str, Any]] = [
    {"id": "ground_staging", "name": "Ground Staging (START_ZONE)", "start": 0.0, "end": 3.0},
    {"id": "takeoff", "name": "Staggered Vertical Takeoff", "start": 3.0, "end": 9.0},
    {"id": "separation", "name": "Formation Separation (Dual Wings)", "start": 9.0, "end": 19.0},
    {"id": "avoidance_weave", "name": "Scripted Obstacle-Avoidance Weave", "start": 19.0, "end": 34.0},
    {"id": "regrouping", "name": "Formation Regrouping & Approach", "start": 34.0, "end": 45.0},
    {"id": "arrival_hold", "name": "Destination Arrival & Final Hold", "start": 45.0, "end": TOTAL_DURATION},
]

# Weather options (purely cosmetic visual profiles).
WEATHER_OPTIONS: list[dict[str, Any]] = [
    {"id": "clear", "label": "Clear", "description": "Bright daylight sky, clear visibility"},
    {"id": "light_rain", "label": "Light Rain", "description": "Cool overcast lighting with light rain curtains"},
    {"id": "heavy_rain", "label": "Heavy Rain", "description": "Dense falling rain sheets and storm cloud cover"},
    {"id": "fog", "label": "Fog", "description": "Drifting multi-altitude haze layers and soft lighting"},
    {"id": "thunderstorm", "label": "Thunderstorm", "description": "Dark storm cover, heavy rain, and periodic lightning"},
    {"id": "night", "label": "Night", "description": "Low-light night sky highlighting emissive rings and beacons"},
]

# Stress-test presets (purely software / visualization load profiles).
STRESS_PRESETS: list[dict[str, Any]] = [
    {
        "id": "baseline",
        "label": "Baseline",
        "description": "Original 54 s Zone A animation, Clear weather, 0% wind, birds & clutter off.",
        "config": {
            "zone": "A",
            "weather": "clear",
            "wind_pct": 0,
            "birds": False,
            "clutter": False,
            "speed": 1.0,
            "target_fps": 18.0,
            "loop": False,
            "target_cycles": 1,
            "poll_ms": 120,
            "burst_concurrency": 1,
        },
    },
    {
        "id": "heavy_visual_load",
        "label": "Heavy visual load",
        "description": "Heavy Rain, 65% wind, animated birds & clutter enabled at 24 Hz scene updates.",
        "config": {
            "zone": "A",
            "weather": "heavy_rain",
            "wind_pct": 65,
            "birds": True,
            "clutter": True,
            "speed": 1.0,
            "target_fps": 24.0,
            "loop": False,
            "target_cycles": 1,
            "poll_ms": 100,
            "burst_concurrency": 1,
        },
    },
    {
        "id": "combined_conditions",
        "label": "Combined conditions",
        "description": "Zone B corridor with Thunderstorm, 85% wind, birds, and obstacle clutter active.",
        "config": {
            "zone": "B",
            "weather": "thunderstorm",
            "wind_pct": 85,
            "birds": True,
            "clutter": True,
            "speed": 1.0,
            "target_fps": 22.0,
            "loop": False,
            "target_cycles": 1,
            "poll_ms": 90,
            "burst_concurrency": 1,
        },
    },
    {
        "id": "repeated_playback",
        "label": "Repeated playback",
        "description": "Executes 3 consecutive accelerated (2.0x) replay cycles to verify reset stability.",
        "config": {
            "zone": "A",
            "weather": "light_rain",
            "wind_pct": 30,
            "birds": True,
            "clutter": False,
            "speed": 2.0,
            "target_fps": 20.0,
            "loop": True,
            "target_cycles": 3,
            "poll_ms": 100,
            "burst_concurrency": 1,
        },
    },
    {
        "id": "dashboard_load",
        "label": "Dashboard load",
        "description": "High-frequency dashboard polling (40 ms, 4 concurrent fetches) for API latency stress.",
        "config": {
            "zone": "C",
            "weather": "fog",
            "wind_pct": 40,
            "birds": True,
            "clutter": True,
            "speed": 1.25,
            "target_fps": 20.0,
            "loop": True,
            "target_cycles": None,
            "poll_ms": 40,
            "burst_concurrency": 4,
        },
    },
    {
        "id": "extended_endurance",
        "label": "Extended endurance test",
        "description": "Continuous looping soak test tracking CPU, RAM drift, jitter, and IPC stability.",
        "config": {
            "zone": "A",
            "weather": "night",
            "wind_pct": 50,
            "birds": True,
            "clutter": True,
            "speed": 1.5,
            "target_fps": 20.0,
            "loop": True,
            "target_cycles": None,
            "poll_ms": 100,
            "burst_concurrency": 1,
        },
    },
]

# Deterministic prerecorded high-altitude flock orbits for cosmetic birds (z in 5.4..7.6 m).
BIRDS_CONFIG: list[dict[str, Any]] = [
    {"id": "bird_0", "cx": -1.5, "cy": 1.0, "rx": 9.5, "ry": 6.2, "z_base": 5.8, "z_amp": 0.45, "omega": 0.34, "phase": 0.0},
    {"id": "bird_1", "cx": 0.5, "cy": -1.0, "rx": 10.2, "ry": 5.8, "z_base": 6.2, "z_amp": 0.35, "omega": 0.34, "phase": 0.32},
    {"id": "bird_2", "cx": -0.5, "cy": 0.0, "rx": 8.8, "ry": 6.8, "z_base": 6.5, "z_amp": 0.40, "omega": 0.34, "phase": 0.64},
    {"id": "bird_3", "cx": 2.0, "cy": 2.5, "rx": 7.6, "ry": 8.2, "z_base": 6.9, "z_amp": 0.50, "omega": -0.29, "phase": 1.20},
    {"id": "bird_4", "cx": -2.5, "cy": -2.0, "rx": 8.4, "ry": 7.4, "z_base": 7.3, "z_amp": 0.42, "omega": -0.29, "phase": 1.55},
    {"id": "bird_5", "cx": 0.0, "cy": 1.5, "rx": 11.0, "ry": 4.8, "z_base": 5.5, "z_amp": 0.30, "omega": 0.41, "phase": 2.40},
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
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
    return qx, qy, qz, qw


def _eval_catmull_rom_track(
    keyframes: list[tuple[float, float, float, float]], t: float
) -> tuple[float, float, float]:
    """Evaluate C^1 smooth Catmull-Rom spline over manually authored `(time, x, y, z)` keyframes."""
    if t <= keyframes[0][0]:
        return keyframes[0][1], keyframes[0][2], keyframes[0][3]
    if t >= keyframes[-1][0]:
        return keyframes[-1][1], keyframes[-1][2], keyframes[-1][3]

    seg = 0
    for idx in range(len(keyframes) - 1):
        if keyframes[idx][0] <= t <= keyframes[idx + 1][0]:
            seg = idx
            break

    t0 = keyframes[seg][0]
    t1 = keyframes[seg + 1][0]
    dt = max(1e-6, t1 - t0)
    u = (t - t0) / dt

    def _tangent(idx: int, axis: int) -> float:
        if idx <= 0 or idx >= len(keyframes) - 1:
            return 0.0
        tp, vp = keyframes[idx - 1][0], keyframes[idx - 1][axis]
        tc, vc = keyframes[idx][0], keyframes[idx][axis]
        tn, vn = keyframes[idx + 1][0], keyframes[idx + 1][axis]
        if abs(vc - vp) < 1e-5 or abs(vn - vc) < 1e-5:
            return 0.0
        m_prev = (vc - vp) / max(1e-6, tc - tp)
        m_next = (vn - vc) / max(1e-6, tn - tc)
        if m_prev * m_next <= 0.0:
            return 0.0
        return 0.5 * (m_prev + m_next)

    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2

    vals: list[float] = []
    for axis in (1, 2, 3):
        p0 = keyframes[seg][axis]
        p1 = keyframes[seg + 1][axis]
        m0 = _tangent(seg, axis) * dt
        m1 = _tangent(seg + 1, axis) * dt
        vals.append(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1)
    return vals[0], vals[1], vals[2]


def _make_zone_ring_goals(
    starts: list[list[float]], cx: float, cy: float, *, scale: float = 0.92, z: float = 2.5
) -> list[list[float]]:
    """Build non-crossing 10-drone goal ring preserving exact start-ring slot angular ordering."""
    scx = sum(p[0] for p in starts) / len(starts)
    scy = sum(p[1] for p in starts) / len(starts)
    return [
        [round(cx + scale * (p[0] - scx), 4), round(cy + scale * (p[1] - scy), 4), z]
        for p in starts
    ]


def _build_zone_keyframes(
    starts: list[list[float]],
    goals: list[list[float]],
    north_wing_centers: list[tuple[float, float, float, float, float]],
    south_wing_centers: list[tuple[float, float, float, float, float]],
) -> list[list[tuple[float, float, float, float]]]:
    """Assemble 6-act dual-wing keyframes for all 10 drones from manually authored wing waypoints."""
    north_start_cx = sum(starts[i][0] for i in range(5)) / 5.0
    north_start_cy = sum(starts[i][1] for i in range(5)) / 5.0
    south_start_cx = sum(starts[i][0] for i in range(5, 10)) / 5.0
    south_start_cy = sum(starts[i][1] for i in range(5, 10)) / 5.0

    wing_z_wave = (-0.18, 0.06, 0.22, 0.08, -0.14)

    all_tracks: list[list[tuple[float, float, float, float]]] = []
    for i in range(10):
        sx, sy, _ = starts[i]
        gx, gy, gz = goals[i]

        t_lift_0 = 3.0 + i * 0.22
        t_lift_1 = t_lift_0 + 3.6
        hover_z = 2.50 + (0.20 if i < 5 else 0.0)

        kf: list[tuple[float, float, float, float]] = [
            (0.0, sx, sy, GROUND_REST_Z),
            (t_lift_0, sx, sy, GROUND_REST_Z),
            (t_lift_1, sx, sy, hover_z),
            (9.0, sx, sy, hover_z),
        ]

        if i < 5:
            rel_x = sx - north_start_cx
            rel_y = sy - north_start_cy
            dz = wing_z_wave[i]
            for wp in north_wing_centers:
                wt, wx, wy, wz = wp[0], wp[1], wp[2], wp[3]
                sc_x = wp[4]
                sc_y = wp[5] if len(wp) > 5 else wp[4]
                kf.append((wt, wx + sc_x * rel_x, wy + sc_y * rel_y, wz + dz))
        else:
            rel_x = sx - south_start_cx
            rel_y = sy - south_start_cy
            dz = wing_z_wave[i - 5]
            for wp in south_wing_centers:
                wt, wx, wy, wz = wp[0], wp[1], wp[2], wp[3]
                sc_x = wp[4]
                sc_y = wp[5] if len(wp) > 5 else wp[4]
                kf.append((wt, wx + sc_x * rel_x, wy + sc_y * rel_y, wz + dz))

        kf.append((45.0, gx, gy, gz))
        kf.append((TOTAL_DURATION, gx, gy, gz))
        all_tracks.append(kf)

    return all_tracks


def _build_manual_drone_keyframes(
    starts: list[list[float]], goals: list[list[float]]
) -> list[list[tuple[float, float, float, float]]]:
    """Exact original 6-act keyframes for Zone A (54 s baseline scenario)."""
    north_wing_centers = [
        (14.5, -4.80, 0.50, 2.85, 0.86),
        (20.5, -2.50, 5.10, 3.35, 0.84),
        (27.0, 0.10, 7.05, 3.55, 0.84),
        (33.5, 3.10, 7.45, 3.15, 0.88),
        (39.5, 5.05, 7.75, 2.75, 0.96),
    ]
    south_wing_centers = [
        (14.5, 0.90, -7.80, 2.55, 0.86),
        (20.5, 6.10, -5.80, 2.95, 0.84),
        (27.0, 7.60, -1.10, 3.15, 0.84),
        (33.5, 7.20, 2.55, 2.90, 0.88),
        (39.5, 7.35, 4.40, 2.65, 0.96),
    ]
    return _build_zone_keyframes(starts, goals, north_wing_centers, south_wing_centers)


def _build_zone_b_keyframes(
    starts: list[list[float]], goals: list[list[float]]
) -> list[list[tuple[float, float, float, float]]]:
    """Manually authored 6-act keyframes for Zone B (Southeast Corridor)."""
    north_wing_centers = [
        (14.5, -4.90, 0.80, 2.95, 0.84),
        (21.0, -0.40, 7.20, 3.45, 0.82),
        (27.5, 6.20, 6.10, 3.50, 0.82),
        (34.0, 6.70, -1.60, 3.10, 0.84),
        (39.5, 7.20, -5.60, 2.75, 0.92),
    ]
    south_wing_centers = [
        (14.5, -1.00, -7.80, 2.60, 0.80),
        (21.0, 2.10, -8.50, 2.90, 0.80),
        (27.5, 4.60, -9.20, 3.10, 0.80),
        (34.0, 6.40, -9.60, 2.85, 0.84),
        (39.5, 7.60, -9.70, 2.65, 0.92),
    ]
    return _build_zone_keyframes(starts, goals, north_wing_centers, south_wing_centers)


def _build_zone_c_keyframes(
    starts: list[list[float]], goals: list[list[float]]
) -> list[list[tuple[float, float, float, float]]]:
    """Manually authored 6-act keyframes for Zone C (Northwest Sector)."""
    north_wing_centers = [
        (14.5, -4.80, 0.50, 2.95, 0.84),
        (20.5, -2.50, 5.10, 3.45, 0.82),
        (26.5, 4.80, 8.20, 3.65, 0.82),
        (32.5, 4.60, 13.50, 3.85, 0.82),
        (38.0, -3.20, 13.60, 4.10, 0.82),
        (41.8, -8.30, 12.70, 3.85, 0.82),
    ]
    south_wing_centers = [
        (14.5, 1.20, -7.80, 2.55, 0.84),
        (20.5, 6.60, -5.00, 2.85, 0.82),
        (26.5, 7.80, 1.50, 3.05, 0.82),
        (32.0, 8.20, 10.20, 2.80, 0.82),
        (36.5, 3.40, 13.40, 2.50, 0.82),
        (41.0, -3.40, 13.20, 2.25, 0.82),
    ]
    return _build_zone_keyframes(starts, goals, north_wing_centers, south_wing_centers)


def _all_arena_obstacles(scenario: dict) -> list[dict[str, Any]]:
    """Combine existing seed-7 cylinders + showcase obstacles for clearance checks."""
    obs_list: list[dict[str, Any]] = []
    glow_pillars = {1, 2, 3, 5, 6}
    for idx, (ox, oy, orad, oheight) in enumerate(scenario["obstacles"]):
        obs_list.append(
            {
                "id": f"obstacle_{idx}",
                "label": f"Arena Pillar {idx}",
                "shape": "cylinder",
                "x": float(ox),
                "y": float(oy),
                "radius_eq": float(orad),
                "height": float(oheight),
                "glow": idx in glow_pillars,
            }
        )
    for item in SHOWCASE_OBSTACLES:
        obs_list.append(dict(item))
    return obs_list


def _distance_to_obstacle_surface(x: float, y: float, obs: dict[str, Any]) -> float:
    """2-D surface-to-surface clearance (accounting for 0.45 m visual drone radius)."""
    return math.hypot(x - float(obs["x"]), y - float(obs["y"])) - float(obs["radius_eq"]) - 0.45


def _sample_scenario(
    *,
    zone_id: str,
    zone_name: str,
    zone_description: str,
    starts: list[list[float]],
    goals: list[list[float]],
    tracks: list[list[tuple[float, float, float, float]]],
    all_obs: list[dict[str, Any]],
    clutter_obs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Sample manually authored keyframes into fixed 20 Hz prerecorded frames for one zone."""
    num_drones = len(starts)
    start_cx = sum(p[0] for p in starts) / num_drones
    start_cy = sum(p[1] for p in starts) / num_drones
    goal_cx = sum(p[0] for p in goals) / num_drones
    goal_cy = sum(p[1] for p in goals) / num_drones
    corridor_yaw = math.atan2(goal_cy - start_cy, goal_cx - start_cx)

    glow_obs_ids = {o["id"] for o in all_obs if o.get("glow")}

    num_frames = int(round(TOTAL_DURATION / SAMPLE_DT)) + 1
    times = [round(idx * SAMPLE_DT, 4) for idx in range(num_frames)]

    raw_pos: list[list[tuple[float, float, float]]] = []
    for t in times:
        raw_pos.append([_eval_catmull_rom_track(tracks[i], t) for i in range(num_drones)])

    trail_drop_times = [
        round(6.0 + k * (38.0 / max(1, TRAIL_BEADS_PER_DRONE - 1)), 2)
        for k in range(TRAIL_BEADS_PER_DRONE)
    ]

    frames: list[dict[str, Any]] = []
    min_pair_sep = float("inf")
    min_obs_clear = float("inf")
    min_clutter_clear = float("inf")
    alert_frame_count = 0

    prev_yaws = [corridor_yaw for _ in range(num_drones)]

    for f_idx, t in enumerate(times):
        i_prev = max(0, f_idx - 1)
        i_next = min(num_frames - 1, f_idx + 1)
        dt_span = max(SAMPLE_DT, (i_next - i_prev) * SAMPLE_DT)

        poses: list[list[float]] = []
        alerts: list[int] = []
        nearest_obs_names: list[str] = []
        arrived_flags: list[int] = []
        active_glows: set[str] = set()

        for i in range(num_drones):
            x, y, z = raw_pos[f_idx][i]
            xp, yp, _ = raw_pos[i_prev][i]
            xn, yn, _ = raw_pos[i_next][i]

            vx = (xn - xp) / dt_span
            vy = (yn - yp) / dt_span
            ax = (xn - 2.0 * x + xp) / (SAMPLE_DT * SAMPLE_DT) if 0 < f_idx < num_frames - 1 else 0.0
            ay = (yn - 2.0 * y + yp) / (SAMPLE_DT * SAMPLE_DT) if 0 < f_idx < num_frames - 1 else 0.0

            speed_xy = math.hypot(vx, vy)
            if t < 8.8 or t > 44.2:
                target_yaw = corridor_yaw
            elif speed_xy > 0.15:
                target_yaw = math.atan2(vy, vx)
            else:
                target_yaw = prev_yaws[i]

            yaw_diff = _wrap_angle(target_yaw - prev_yaws[i])
            yaw = _wrap_angle(prev_yaws[i] + 0.18 * yaw_diff)
            prev_yaws[i] = yaw

            if 9.0 <= t <= 44.8:
                cy_a, sy_a = math.cos(yaw), math.sin(yaw)
                a_fwd = cy_a * ax + sy_a * ay
                a_left = -sy_a * ax + cy_a * ay
                pitch = _clamp(0.11 * a_fwd + 0.03 * speed_xy, -0.15, 0.15)
                roll = _clamp(-0.11 * a_left, -0.15, 0.15)
            else:
                roll, pitch = 0.0, 0.0

            qx, qy, qz, qw = _euler_to_quat(roll, pitch, yaw)
            poses.append(
                [
                    round(x, 4),
                    round(y, 4),
                    round(z, 4),
                    round(qx, 5),
                    round(qy, 5),
                    round(qz, 5),
                    round(qw, 5),
                ]
            )

            best_clear = float("inf")
            best_obs_id = ""
            best_obs_label = "Clear Space"
            for obs in all_obs:
                c = _distance_to_obstacle_surface(x, y, obs)
                if c < min_obs_clear:
                    min_obs_clear = c
                if c < best_clear:
                    best_clear = c
                    best_obs_id = str(obs["id"])
                    best_obs_label = str(obs["label"])

            for cobs in clutter_obs:
                cc = _distance_to_obstacle_surface(x, y, cobs)
                if cc < min_clutter_clear:
                    min_clutter_clear = cc

            is_airborne = z > GROUND_REST_Z + 0.35
            is_alert = bool(is_airborne and t < 44.5 and best_clear < PROXIMITY_HIGHLIGHT_DIST)
            alerts.append(1 if is_alert else 0)
            nearest_obs_names.append(best_obs_label if is_alert else "Clear Space")
            if is_alert:
                alert_frame_count += 1
                if best_obs_id in glow_obs_ids:
                    active_glows.add(best_obs_id)

            gx, gy, gz = goals[i]
            goal_dist = math.sqrt((x - gx) ** 2 + (y - gy) ** 2 + (z - gz) ** 2)
            arrived_flags.append(1 if (t >= 44.8 and goal_dist < 0.05) else 0)

        for i in range(num_drones):
            xi, yi, zi = raw_pos[f_idx][i]
            for j in range(i + 1, num_drones):
                xj, yj, zj = raw_pos[f_idx][j]
                d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
                if d < min_pair_sep:
                    min_pair_sep = d

        frames.append(
            {
                "t": t,
                "poses": poses,
                "alerts": alerts,
                "nearest": nearest_obs_names,
                "arrived": arrived_flags,
                "glows": sorted(active_glows),
            }
        )

    trail_schedule: list[dict[str, Any]] = []
    for bead_idx, drop_t in enumerate(trail_drop_times):
        f_idx = min(num_frames - 1, int(round(drop_t / SAMPLE_DT)))
        bead_positions = [
            [
                round(raw_pos[f_idx][i][0], 4),
                round(raw_pos[f_idx][i][1], 4),
                round(raw_pos[f_idx][i][2], 4),
            ]
            for i in range(num_drones)
        ]
        trail_schedule.append({"index": bead_idx, "t": drop_t, "positions": bead_positions})

    # Precomputed lightweight route preview polylines for North & South wings (for 2D map preview).
    north_preview = []
    south_preview = []
    for f_idx in range(0, num_frames, 36):
        nx = sum(raw_pos[f_idx][i][0] for i in range(5)) / 5.0
        ny = sum(raw_pos[f_idx][i][1] for i in range(5)) / 5.0
        sx = sum(raw_pos[f_idx][i][0] for i in range(5, 10)) / 5.0
        sy = sum(raw_pos[f_idx][i][1] for i in range(5, 10)) / 5.0
        north_preview.append([round(nx, 2), round(ny, 2)])
        south_preview.append([round(sx, 2), round(sy, 2)])

    return {
        "zone_id": zone_id,
        "name": zone_name,
        "description": zone_description,
        "center": [round(goal_cx, 4), round(goal_cy, 4)],
        "duration": TOTAL_DURATION,
        "dt": SAMPLE_DT,
        "goals": goals,
        "trail_schedule": trail_schedule,
        "route_preview": {"north": north_preview, "south": south_preview},
        "geometry_checks": {
            "min_pair_separation_m": round(min_pair_sep, 4),
            "min_obstacle_clearance_m": round(min_obs_clear, 4),
            "min_clutter_clearance_m": round(min_clutter_clear, 4),
            "scripted_alert_drone_frames": alert_frame_count,
        },
        "frames": frames,
    }


def build_prerecorded_trajectories(scenario: dict) -> dict[str, Any]:
    """Build multi-zone prerecorded bundle while preserving Zone A at top level for compatibility."""
    starts: list[list[float]] = scenario["starts"]
    goals_a: list[list[float]] = scenario["goals"]
    num_drones = len(starts)
    if num_drones != 10 or len(goals_a) != 10:
        raise ValueError(f"Expected 10 starts and 10 goals, got {len(starts)} and {len(goals_a)}")

    all_obs = _all_arena_obstacles(scenario)
    clutter_obs = [dict(c) for c in CLUTTER_OBSTACLES]

    goals_b = _make_zone_ring_goals(starts, 7.80, -8.20, scale=0.92, z=2.5)
    goals_c = _make_zone_ring_goals(starts, -7.60, 11.40, scale=0.82, z=2.5)

    scen_a = _sample_scenario(
        zone_id="A",
        zone_name="Zone A — Northeast Baseline",
        zone_description="Original 54 s baseline twin-wing weave into Northeast GOAL_ZONE.",
        starts=starts,
        goals=goals_a,
        tracks=_build_manual_drone_keyframes(starts, goals_a),
        all_obs=all_obs,
        clutter_obs=clutter_obs,
    )
    scen_b = _sample_scenario(
        zone_id="B",
        zone_name="Zone B — Southeast Corridor",
        zone_description="Dual-wing sweep around Central Monolith & South Barrier into Southeast Sector.",
        starts=starts,
        goals=goals_b,
        tracks=_build_zone_b_keyframes(starts, goals_b),
        all_obs=all_obs,
        clutter_obs=clutter_obs,
    )
    scen_c = _sample_scenario(
        zone_id="C",
        zone_name="Zone C — Northwest Sector",
        zone_description="Inner-corridor and eastern-flank dual-wing convergence into Northwest Sector.",
        starts=starts,
        goals=goals_c,
        tracks=_build_zone_c_keyframes(starts, goals_c),
        all_obs=all_obs,
        clutter_obs=clutter_obs,
    )

    destination_zones = {
        "A": {
            "id": "A",
            "name": scen_a["name"],
            "short_label": "ZONE A",
            "sector": "NE Baseline",
            "description": scen_a["description"],
            "center": scen_a["center"],
            "radius": 4.0,
            "color": "#10b981",
            "goals": goals_a,
            "route_preview": scen_a["route_preview"],
            "geometry_checks": scen_a["geometry_checks"],
            "duration": TOTAL_DURATION,
        },
        "B": {
            "id": "B",
            "name": scen_b["name"],
            "short_label": "ZONE B",
            "sector": "SE Corridor",
            "description": scen_b["description"],
            "center": scen_b["center"],
            "radius": 3.8,
            "color": "#38bdf8",
            "goals": goals_b,
            "route_preview": scen_b["route_preview"],
            "geometry_checks": scen_b["geometry_checks"],
            "duration": TOTAL_DURATION,
        },
        "C": {
            "id": "C",
            "name": scen_c["name"],
            "short_label": "ZONE C",
            "sector": "NW Sector",
            "description": scen_c["description"],
            "center": scen_c["center"],
            "radius": 3.4,
            "color": "#a78bfa",
            "goals": goals_c,
            "route_preview": scen_c["route_preview"],
            "geometry_checks": scen_c["geometry_checks"],
            "duration": TOTAL_DURATION,
        },
    }

    return {
        "label": REQUIRED_LABEL,
        "disclaimer": (
            f"{REQUIRED_LABEL} "
            "Fixed prerecorded animation keyframes and scripted visual highlights only — "
            "NOT validated autonomous flight, live LiDAR sensing, path planning, or policy inference. "
            "Completely disconnected from PX4, ROS 2 flight-control topics, MAVLink, and DDS."
        ),
        "mode": "SCRIPTED_VISUALIZATION_ONLY",
        "world_name": WORLD_NAME,
        "source_scenario_seed": scenario.get("seed", 7),
        "dt": SAMPLE_DT,
        "duration": TOTAL_DURATION,
        "acts": ACTS,
        "drones": [f"demo_drone_{i}" for i in range(num_drones)],
        "wings": ["North Wing" if i < 5 else "South Wing" for i in range(num_drones)],
        "colors_rgb": [list(c) for c in DRONE_COLORS],
        "starts": starts,
        # Top-level baseline Zone A fields preserved verbatim for backwards compatibility.
        "goals": goals_a,
        "obstacles": all_obs,
        "clutter_obstacles": clutter_obs,
        "glow_obstacles": [o for o in all_obs if o.get("glow")],
        "trail_beads_per_drone": TRAIL_BEADS_PER_DRONE,
        "trail_schedule": scen_a["trail_schedule"],
        "geometry_checks": scen_a["geometry_checks"],
        "frames": scen_a["frames"],
        # Multi-zone interactive metadata + additional prerecorded scenarios B and C.
        "destination_zones": destination_zones,
        "weather_options": WEATHER_OPTIONS,
        "stress_presets": STRESS_PRESETS,
        "birds_config": BIRDS_CONFIG,
        "effect_counts": {
            "birds": NUM_BIRDS,
            "rain_sheets": NUM_RAIN_SHEETS,
            "fog_layers": NUM_FOG_LAYERS,
            "storm_clouds": NUM_STORM_CLOUDS,
            "lightning_bolts": NUM_LIGHTNING_BOLTS,
            "wind_ribbons": NUM_WIND_RIBBONS,
        },
        "scenarios": {
            "B": scen_b,
            "C": scen_c,
        },
    }


def _visual_drone_sdf(
    index: int,
    start_xy: tuple[float, float],
    yaw: float,
    color_rgb: tuple[float, float, float],
) -> str:
    """Visual-only x500 SDF model reusing PX4's exact x500_base meshes (zero sensors/motors)."""
    r, g, b = color_rgb
    sx, sy = start_xy
    prop_scale = "0.8461538461538461 0.8461538461538461 0.8461538461538461"

    rotors = [
        ("rotor_0", (0.174, -0.174, 0.028), (0.152, -0.320384615, 0.044), "1345_prop_ccw.stl"),
        ("rotor_1", (-0.174, 0.174, 0.028), (-0.196, 0.027615385, 0.044), "1345_prop_ccw.stl"),
        ("rotor_2", (0.174, 0.174, 0.028), (0.152, 0.027615385, 0.044), "1345_prop_cw.stl"),
        ("rotor_3", (-0.174, -0.174, 0.028), (-0.196, -0.320384615, 0.044), "1345_prop_cw.stl"),
    ]
    rotor_blocks = [
        f"""      <visual name="{rname}_bell">
        <pose>{bx:.6f} {by:.6f} {bz:.6f} 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><mesh><scale>1 1 1</scale><uri>model://x500_base/meshes/5010Bell.dae</uri></mesh></geometry>
      </visual>
      <visual name="{rname}_prop">
        <pose>{px:.6f} {py:.6f} {pz:.6f} 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><mesh><scale>{prop_scale}</scale><uri>model://x500_base/meshes/{pmesh}</uri></mesh></geometry>
        <material><ambient>0.16 0.16 0.18 1</ambient><diffuse>0.20 0.20 0.22 1</diffuse><specular>0.35 0.35 0.35 1</specular></material>
      </visual>"""
        for rname, (bx, by, bz), (px, py, pz), pmesh in rotors
    ]
    motor_bases = [
        f"""      <visual name="5010_motor_base_{k}">
        <pose>{mpose}</pose><cast_shadows>false</cast_shadows>
        <geometry><mesh><scale>1 1 1</scale><uri>model://x500_base/meshes/5010Base.dae</uri></mesh></geometry>
      </visual>"""
        for k, mpose in enumerate(
            (
                "0.174 0.174 0.032 0 0 -0.45",
                "-0.174 0.174 0.032 0 0 -0.45",
                "0.174 -0.174 0.032 0 0 -0.45",
                "-0.174 -0.174 0.032 0 0 -0.45",
            )
        )
    ]

    return f"""  <model name="demo_drone_{index}">
    <pose>{sx:.5f} {sy:.5f} {GROUND_REST_Z:.4f} 0 0 {yaw:.5f}</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="base_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>1.0</mass><inertia><ixx>0.01</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.01</iyy><iyz>0</iyz><izz>0.02</izz></inertia></inertial>
      <visual name="base_link_visual">
        <pose>0 0 0.025 0 0 3.141592654</pose><cast_shadows>false</cast_shadows>
        <geometry><mesh><scale>1 1 1</scale><uri>model://x500_base/meshes/NXP-HGD-CF.dae</uri></mesh></geometry>
      </visual>
{chr(10).join(motor_bases)}
{chr(10).join(rotor_blocks)}
      <visual name="NXP_FMUK66_FRONT">
        <pose>0.047 0.001 0.043 1 0 1.57</pose><cast_shadows>false</cast_shadows>
        <geometry><plane><normal>0 0 1</normal><size>0.013 0.007</size></plane></geometry>
        <material><diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular><pbr><metal><albedo_map>model://x500_base/materials/textures/nxp.png</albedo_map></metal></pbr></material>
      </visual>
      <visual name="NXP_FMUK66_TOP">
        <pose>-0.023 0 0.0515 0 0 -1.57</pose><cast_shadows>false</cast_shadows>
        <geometry><plane><normal>0 0 1</normal><size>0.013 0.007</size></plane></geometry>
        <material><diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular><pbr><metal><albedo_map>model://x500_base/materials/textures/nxp.png</albedo_map></metal></pbr></material>
      </visual>
      <visual name="RDDRONE_FMUK66_TOP">
        <pose>-0.03 0 0.0515 0 0 -1.57</pose><cast_shadows>false</cast_shadows>
        <geometry><plane><normal>0 0 1</normal><size>0.032 0.0034</size></plane></geometry>
        <material><diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular><pbr><metal><albedo_map>model://x500_base/materials/textures/rd.png</albedo_map></metal></pbr></material>
      </visual>
      <visual name="slot_id_beacon">
        <pose>0 0 0.075 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><cylinder><radius>0.068</radius><length>0.018</length></cylinder></geometry>
        <material><ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient><diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse><emissive>{r*0.65:.2f} {g*0.65:.2f} {b*0.65:.2f} 1</emissive></material>
      </visual>
    </link>
  </model>"""


def _kinematic_goal_beacon_sdf(index: int, pos: list[float], color_rgb: tuple[float, float, float]) -> str:
    """Movable visual-only goal beacon that relocates cleanly to Zone A, B, or C."""
    r, g, b = color_rgb
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    return (
        f'  <model name="goal_beacon_{index}">'
        f"<pose>{x:.5f} {y:.5f} {z:.4f} 0 0 0</pose>"
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="beacon"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="beacon"><cast_shadows>false</cast_shadows>'
        f"<geometry><sphere><radius>0.10</radius></sphere></geometry>"
        f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>"
        f"<diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse>"
        f"<emissive>{r*0.75:.2f} {g*0.75:.2f} {b*0.75:.2f} 1</emissive></material>"
        f"</visual></link></model>"
    )


def _zone_pad_sdf(name: str, cx: float, cy: float, radius: float, rgb: tuple[float, float, float]) -> str:
    """Static floor marker disc for selectable destination zones B and C."""
    r, g, b = rgb
    return (
        f'  <model name="{name}"><static>true</static>'
        f"<pose>{cx:.4f} {cy:.4f} 0.024 0 0 0</pose>"
        f'<link name="marker"><visual name="disk"><cast_shadows>false</cast_shadows>'
        f"<geometry><cylinder><radius>{radius:.2f}</radius><length>0.022</length></cylinder></geometry>"
        f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 0.72</ambient>"
        f"<diffuse>{r:.2f} {g:.2f} {b:.2f} 0.72</diffuse>"
        f"<emissive>{r*0.25:.2f} {g*0.25:.2f} {b*0.25:.2f} 0.72</emissive></material>"
        f"</visual></link></model>"
    )


def _active_zone_ring_sdf(cx: float, cy: float) -> str:
    """Kinematic glowing perimeter ring highlighting the active Destination Zone (A, B, or C)."""
    segs = 24
    ring_r = 4.18
    seg_len = 2.0 * ring_r * math.sin(math.pi / segs) + 0.05
    visuals = []
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        px = ring_r * math.cos(ang)
        py = ring_r * math.sin(ang)
        visuals.append(
            f'      <visual name="zring_{s}"><pose>{px:.4f} {py:.4f} 0.06 0 0 {ang + math.pi/2:.4f}</pose>'
            f"<cast_shadows>false</cast_shadows>"
            f"<geometry><box><size>{seg_len:.4f} 0.14 0.06</size></box></geometry>"
            f"<material><ambient>0.12 0.96 0.62 0.92</ambient><diffuse>0.12 0.96 0.62 0.92</diffuse>"
            f"<emissive>0.10 0.90 0.55 0.92</emissive></material></visual>"
        )
    return f"""  <model name="active_zone_ring">
    <pose>{cx:.4f} {cy:.4f} 0.0 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="ring_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.1</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
{chr(10).join(visuals)}
    </link>
  </model>"""


def _lidar_ring_sdf(name: str, *, alert: bool) -> str:
    """Build a visual-only animated LiDAR scanning ring + 8 radial rays (green or orange-red)."""
    if alert:
        r, g, b = 1.00, 0.28, 0.06
        ray_len = 1.25
        ring_r = 0.72
        alpha_disc = 0.24
    else:
        r, g, b = 0.08, 0.92, 0.45
        ray_len = 0.95
        ring_r = 0.62
        alpha_disc = 0.16

    visuals: list[str] = []
    segs = 12
    seg_len = 2.0 * ring_r * math.sin(math.pi / segs) + 0.02
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        px = ring_r * math.cos(ang)
        py = ring_r * math.sin(ang)
        visuals.append(
            f'      <visual name="ring_{s}"><pose>{px:.4f} {py:.4f} 0.01 0 0 {ang + math.pi/2:.4f}</pose>'
            f"<cast_shadows>false</cast_shadows>"
            f"<geometry><box><size>{seg_len:.4f} 0.024 0.014</size></box></geometry>"
            f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 0.85</ambient><diffuse>{r:.2f} {g:.2f} {b:.2f} 0.85</diffuse>"
            f"<emissive>{r*0.85:.2f} {g*0.85:.2f} {b*0.85:.2f} 0.85</emissive></material></visual>"
        )

    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0
        cur_len = ray_len * (1.28 if k == 0 else (0.95 if k % 2 == 0 else 0.70))
        thick = 0.032 if k == 0 else 0.016
        dist = 0.22 + 0.5 * cur_len
        px = dist * math.cos(ang)
        py = dist * math.sin(ang)
        visuals.append(
            f'      <visual name="ray_{k}"><pose>{px:.4f} {py:.4f} 0.012 0 0 {ang:.4f}</pose>'
            f"<cast_shadows>false</cast_shadows>"
            f"<geometry><box><size>{cur_len:.4f} {thick:.4f} 0.010</size></box></geometry>"
            f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 0.80</ambient><diffuse>{r:.2f} {g:.2f} {b:.2f} 0.80</diffuse>"
            f"<emissive>{r*0.90:.2f} {g*0.90:.2f} {b*0.90:.2f} 0.80</emissive></material></visual>"
        )

    visuals.append(
        f'      <visual name="scan_disc"><pose>0 0 0.005 0 0 0</pose><cast_shadows>false</cast_shadows>'
        f"<geometry><cylinder><radius>{ring_r:.3f}</radius><length>0.006</length></cylinder></geometry>"
        f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} {alpha_disc:.2f}</ambient>"
        f"<diffuse>{r:.2f} {g:.2f} {b:.2f} {alpha_disc:.2f}</diffuse>"
        f"<emissive>{r*0.55:.2f} {g*0.55:.2f} {b*0.55:.2f} {alpha_disc:.2f}</emissive></material></visual>"
    )

    return f"""  <model name="{name}">
    <pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="scan_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.1</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
{chr(10).join(visuals)}
    </link>
  </model>"""


def _showcase_obstacle_sdf(obs: dict[str, Any]) -> str:
    """Build prominent multi-shape, multi-height architectural showcase obstacle."""
    oid = obs["id"]
    x, y, h = float(obs["x"]), float(obs["y"]), float(obs["height"])
    yaw = float(obs.get("yaw", 0.0))
    cr, cg, cb = obs["color"]
    ar, ag, ab = obs["accent"]
    shape = obs["shape"]

    visuals: list[str] = []
    if shape == "stepped_tower":
        sx, sy = float(obs["sx"]), float(obs["sy"])
        visuals.append(
            f'      <visual name="base"><pose>0 0 {h*0.18:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx:.3f} {sy:.3f} {h*0.36:.3f}</size></box></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="mid"><pose>0 0 {h*0.56:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx*0.80:.3f} {sy*0.80:.3f} {h*0.42:.3f}</size></box></geometry>"
            f"<material><ambient>{cr+0.05:.2f} {cg+0.05:.2f} {cb+0.05:.2f} 1</ambient><diffuse>{cr+0.05:.2f} {cg+0.05:.2f} {cb+0.05:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="top"><pose>0 0 {h*0.88:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx*0.58:.3f} {sy*0.58:.3f} {h*0.24:.3f}</size></box></geometry>"
            f"<material><ambient>{cr+0.10:.2f} {cg+0.10:.2f} {cb+0.10:.2f} 1</ambient><diffuse>{cr+0.10:.2f} {cg+0.10:.2f} {cb+0.10:.2f} 1</diffuse></material></visual>"
        )
        for idx_b, (bz, bscale) in enumerate(((h * 0.36, 1.02), (h * 0.77, 0.82))):
            visuals.append(
                f'      <visual name="band_{idx_b}"><pose>0 0 {bz:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
                f"<geometry><box><size>{sx*bscale:.3f} {sy*bscale:.3f} 0.22</size></box></geometry>"
                f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse>"
                f"<emissive>{ar*0.4:.2f} {ag*0.4:.2f} {ab*0.4:.2f} 1</emissive></material></visual>"
            )
        visuals.append(
            f'      <visual name="spire"><pose>0 0 {h + 0.35:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><sphere><radius>0.18</radius></sphere></geometry>"
            f"<material><ambient>1.0 0.22 0.10 1</ambient><diffuse>1.0 0.22 0.10 1</diffuse><emissive>0.9 0.18 0.08 1</emissive></material></visual>"
        )
    elif shape == "radar_tower":
        rad = float(obs["radius"])
        visuals.append(
            f'      <visual name="shaft"><pose>0 0 {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><cylinder><radius>{rad:.3f}</radius><length>{h:.3f}</length></cylinder></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="collar"><pose>0 0 {h*0.72:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><cylinder><radius>{rad*1.16:.3f}</radius><length>0.32</length></cylinder></geometry>"
            f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse>"
            f"<emissive>{ar*0.4:.2f} {ag*0.4:.2f} {ab*0.4:.2f} 1</emissive></material></visual>"
        )
        visuals.append(
            f'      <visual name="dome"><pose>0 0 {h + 0.35:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><sphere><radius>{rad*0.85:.3f}</radius></sphere></geometry>"
            f"<material><ambient>0.82 0.86 0.90 1</ambient><diffuse>0.82 0.86 0.90 1</diffuse></material></visual>"
        )
    elif shape == "archway":
        span = float(obs["span"])
        pw = float(obs["pillar_w"])
        visuals.append(
            f'      <visual name="left_col"><pose>0 {-span*0.5:.3f} {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{pw:.3f} {pw:.3f} {h:.3f}</size></box></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="right_col"><pose>0 {span*0.5:.3f} {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{pw:.3f} {pw:.3f} {h:.3f}</size></box></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="beam"><pose>0 0 {h - 0.30:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{pw*1.15:.3f} {span + pw:.3f} 0.60</size></box></geometry>"
            f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse></material></visual>"
        )
    else:
        sx, sy = float(obs["sx"]), float(obs["sy"])
        visuals.append(
            f'      <visual name="body"><pose>0 0 {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="trim"><pose>0 0 {h - 0.25:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx+0.08:.3f} {sy+0.08:.3f} 0.26</size></box></geometry>"
            f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse>"
            f"<emissive>{ar*0.35:.2f} {ag*0.35:.2f} {ab*0.35:.2f} 1</emissive></material></visual>"
        )

    return f"""  <model name="{oid}">
    <static>true</static>
    <pose>{x:.4f} {y:.4f} 0 0 0 {yaw:.4f}</pose>
    <link name="structure">
{chr(10).join(visuals)}
    </link>
  </model>"""


def _clutter_obstacle_sdf(obs: dict[str, Any]) -> str:
    """Kinematic visual-only clutter prop parked beneath the floor until toggled ON."""
    oid = obs["id"]
    x, y, h = float(obs["x"]), float(obs["y"]), float(obs["height"])
    yaw = float(obs.get("yaw", 0.0))
    cr, cg, cb = obs["color"]
    ar, ag, ab = obs["accent"]
    shape = obs["shape"]

    visuals: list[str] = []
    if shape == "bollard":
        rad = float(obs["radius"])
        visuals.append(
            f'      <visual name="body"><pose>0 0 {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><cylinder><radius>{rad:.3f}</radius><length>{h:.3f}</length></cylinder></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="stripe"><pose>0 0 {h*0.80:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><cylinder><radius>{rad*1.10:.3f}</radius><length>0.26</length></cylinder></geometry>"
            f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse>"
            f"<emissive>{ar*0.35:.2f} {ag*0.35:.2f} {ab*0.35:.2f} 1</emissive></material></visual>"
        )
    else:
        sx, sy = float(obs["sx"]), float(obs["sy"])
        visuals.append(
            f'      <visual name="body"><pose>0 0 {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry>"
            f"<material><ambient>{cr:.2f} {cg:.2f} {cb:.2f} 1</ambient><diffuse>{cr:.2f} {cg:.2f} {cb:.2f} 1</diffuse></material></visual>"
        )
        visuals.append(
            f'      <visual name="cap"><pose>0 0 {h - 0.14:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><box><size>{sx+0.06:.3f} {sy+0.06:.3f} 0.22</size></box></geometry>"
            f"<material><ambient>{ar:.2f} {ag:.2f} {ab:.2f} 1</ambient><diffuse>{ar:.2f} {ag:.2f} {ab:.2f} 1</diffuse>"
            f"<emissive>{ar*0.30:.2f} {ag*0.30:.2f} {ab*0.30:.2f} 1</emissive></material></visual>"
        )

    return f"""  <model name="{oid}">
    <pose>{x:.4f} {y:.4f} {HIDDEN_Z:.1f} 0 0 {yaw:.4f}</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="clutter_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.2</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
{chr(10).join(visuals)}
    </link>
  </model>"""


def _bird_sdf(index: int) -> str:
    """Cosmetic visual-only sculpted V-wing bird model (zero physics/sensors)."""
    return f"""  <model name="bird_{index}">
    <pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="bird_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
      <visual name="fuselage"><pose>0 0 0 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.46 0.10 0.08</size></box></geometry>
        <material><ambient>0.12 0.14 0.18 1</ambient><diffuse>0.16 0.18 0.22 1</diffuse><emissive>0.06 0.08 0.12 1</emissive></material>
      </visual>
      <visual name="wing_left"><pose>-0.04 0.34 0.06 0.22 0 -0.28</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.22 0.64 0.025</size></box></geometry>
        <material><ambient>0.18 0.20 0.25 1</ambient><diffuse>0.22 0.25 0.30 1</diffuse><emissive>0.08 0.10 0.14 1</emissive></material>
      </visual>
      <visual name="wing_right"><pose>-0.04 -0.34 0.06 -0.22 0 0.28</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.22 0.64 0.025</size></box></geometry>
        <material><ambient>0.18 0.20 0.25 1</ambient><diffuse>0.22 0.25 0.30 1</diffuse><emissive>0.08 0.10 0.14 1</emissive></material>
      </visual>
      <visual name="wingtip_l"><pose>-0.10 0.64 0.11 0.22 0 -0.32</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.16 0.18 0.02</size></box></geometry>
        <material><ambient>0.92 0.94 0.98 1</ambient><diffuse>0.92 0.94 0.98 1</diffuse><emissive>0.35 0.38 0.42 1</emissive></material>
      </visual>
      <visual name="wingtip_r"><pose>-0.10 -0.64 0.11 -0.22 0 0.32</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.16 0.18 0.02</size></box></geometry>
        <material><ambient>0.92 0.94 0.98 1</ambient><diffuse>0.92 0.94 0.98 1</diffuse><emissive>0.35 0.38 0.42 1</emissive></material>
      </visual>
    </link>
  </model>"""


def _rain_sheet_sdf(index: int) -> str:
    """Cosmetic visual-only multi-streak falling rain cluster."""
    visuals: list[str] = []
    # 10 staggered translucent cyan-blue streaks per sheet.
    offsets = [
        (-4.2, -3.5, 0.8),
        (-2.6, 2.8, 1.9),
        (-1.1, -1.6, 0.3),
        (0.4, 3.9, 2.6),
        (1.9, -2.9, 1.4),
        (3.4, 1.5, 0.7),
        (-3.3, 0.6, 2.2),
        (0.9, -0.4, 3.1),
        (4.1, -1.8, 1.8),
        (-0.8, 3.2, 1.1),
    ]
    for k, (ox, oy, oz) in enumerate(offsets):
        visuals.append(
            f'      <visual name="drop_{k}"><pose>{ox:.2f} {oy:.2f} {oz:.2f} 0 0 0</pose><cast_shadows>false</cast_shadows>'
            f"<geometry><cylinder><radius>0.018</radius><length>1.35</length></cylinder></geometry>"
            f"<material><ambient>0.55 0.78 0.98 0.58</ambient><diffuse>0.60 0.82 1.0 0.58</diffuse>"
            f"<emissive>0.28 0.48 0.72 0.58</emissive></material></visual>"
        )
    return f"""  <model name="rain_sheet_{index}">
    <pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="rain_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
{chr(10).join(visuals)}
    </link>
  </model>"""


def _fog_layer_sdf(index: int) -> str:
    """Cosmetic visual-only wide translucent mist veil for Fog weather."""
    alpha = 0.22 + 0.03 * (index % 2)
    return (
        f'  <model name="fog_layer_{index}"><pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>'
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="fog_link"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="mist"><cast_shadows>false</cast_shadows>'
        f"<geometry><box><size>34.0 34.0 0.06</size></box></geometry>"
        f"<material><ambient>0.82 0.86 0.90 {alpha:.2f}</ambient>"
        f"<diffuse>0.84 0.88 0.92 {alpha:.2f}</diffuse>"
        f"<emissive>0.38 0.42 0.46 {alpha:.2f}</emissive></material>"
        f"</visual></link></model>"
    )


def _storm_cloud_sdf(index: int) -> str:
    """Cosmetic visual-only overhead storm cloud canopy for Heavy Rain / Thunderstorm."""
    return (
        f'  <model name="storm_cloud_{index}"><pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>'
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="cloud_link"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="slab"><cast_shadows>false</cast_shadows>'
        f"<geometry><box><size>16.0 13.0 0.85</size></box></geometry>"
        f"<material><ambient>0.14 0.17 0.22 0.72</ambient>"
        f"<diffuse>0.18 0.21 0.27 0.72</diffuse>"
        f"<emissive>0.05 0.06 0.09 0.72</emissive></material>"
        f"</visual></link></model>"
    )


def _lightning_bolt_sdf(index: int) -> str:
    """Cosmetic visual-only jagged glowing lightning bolt flashed during Thunderstorm."""
    return f"""  <model name="lightning_bolt_{index}">
    <pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="bolt_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
      <visual name="seg0"><pose>0.0 0.0 8.5 0 0.22 0</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.14 0.14 3.4</size></box></geometry>
        <material><ambient>0.92 0.97 1.0 0.95</ambient><diffuse>0.95 0.98 1.0 0.95</diffuse><emissive>0.95 0.98 1.0 0.95</emissive></material>
      </visual>
      <visual name="seg1"><pose>0.35 0.15 5.4 0 -0.30 0</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.12 0.12 3.2</size></box></geometry>
        <material><ambient>0.90 0.96 1.0 0.95</ambient><diffuse>0.95 0.98 1.0 0.95</diffuse><emissive>0.95 0.98 1.0 0.95</emissive></material>
      </visual>
      <visual name="seg2"><pose>-0.15 -0.10 2.3 0 0.24 0</pose><cast_shadows>false</cast_shadows>
        <geometry><box><size>0.10 0.10 3.0</size></box></geometry>
        <material><ambient>0.88 0.95 1.0 0.92</ambient><diffuse>0.92 0.97 1.0 0.92</diffuse><emissive>0.92 0.97 1.0 0.92</emissive></material>
      </visual>
    </link>
  </model>"""


def _night_canopy_sdf() -> str:
    """Cosmetic visual-only dark translucent night-sky backdrop shell for Night weather."""
    return (
        f'  <model name="night_canopy"><pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>'
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="night_link"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="night_floor_tint"><pose>0 0 0.014 0 0 0</pose><cast_shadows>false</cast_shadows>'
        f"<geometry><box><size>38.0 38.0 0.010</size></box></geometry>"
        f"<material><ambient>0.03 0.05 0.10 0.62</ambient>"
        f"<diffuse>0.03 0.05 0.10 0.62</diffuse>"
        f"<emissive>0.01 0.02 0.05 0.62</emissive></material>"
        f"</visual></link></model>"
    )


def _wind_ribbon_sdf(index: int) -> str:
    """Cosmetic visual-only aerodynamic wind streak ribbon sweeping across the arena."""
    return (
        f'  <model name="wind_ribbon_{index}"><pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>'
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="wind_link"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.02</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="streak_main"><pose>0 0 0 0 0 0</pose><cast_shadows>false</cast_shadows>'
        f"<geometry><box><size>3.40 0.045 0.025</size></box></geometry>"
        f"<material><ambient>0.72 0.90 1.0 0.55</ambient><diffuse>0.78 0.94 1.0 0.55</diffuse>"
        f"<emissive>0.42 0.72 0.95 0.55</emissive></material></visual>"
        f'<visual name="streak_tail"><pose>-2.10 0.08 0.02 0 0 0</pose><cast_shadows>false</cast_shadows>'
        f"<geometry><box><size>1.40 0.028 0.018</size></box></geometry>"
        f"<material><ambient>0.72 0.90 1.0 0.35</ambient><diffuse>0.78 0.94 1.0 0.35</diffuse>"
        f"<emissive>0.35 0.60 0.85 0.35</emissive></material></visual>"
        f"</link></model>"
    )


def _obstacle_glow_sdf(obs: dict[str, Any]) -> str:
    """Orange-red translucent proximity highlight collar for an obstacle (hidden until active)."""
    oid = obs["id"]
    rad = float(obs["radius_eq"]) + 0.32
    h = min(float(obs["height"]), 4.2)
    return f"""  <model name="obs_glow_{oid}">
    <pose>{float(obs['x']):.4f} {float(obs['y']):.4f} {HIDDEN_Z:.1f} 0 0 0</pose>
    <static>false</static><self_collide>false</self_collide>
    <link name="glow_link">
      <gravity>false</gravity><kinematic>true</kinematic>
      <inertial><mass>0.1</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>
      <visual name="glow_shell">
        <pose>0 0 {h*0.5:.3f} 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><cylinder><radius>{rad:.3f}</radius><length>{h:.3f}</length></cylinder></geometry>
        <material>
          <ambient>1.0 0.30 0.05 0.26</ambient>
          <diffuse>1.0 0.30 0.05 0.26</diffuse>
          <emissive>1.0 0.24 0.04 0.26</emissive>
        </material>
      </visual>
      <visual name="glow_base_ring">
        <pose>0 0 0.06 0 0 0</pose><cast_shadows>false</cast_shadows>
        <geometry><cylinder><radius>{rad + 0.18:.3f}</radius><length>0.05</length></cylinder></geometry>
        <material>
          <ambient>1.0 0.22 0.04 0.65</ambient>
          <diffuse>1.0 0.22 0.04 0.65</diffuse>
          <emissive>1.0 0.20 0.04 0.65</emissive>
        </material>
      </visual>
    </link>
  </model>"""


def _trail_bead_sdf(drone_idx: int, bead_idx: int, color_rgb: tuple[float, float, float]) -> str:
    """Visual-only glowing movement trail marker parked beneath the floor until dropped."""
    r, g, b = color_rgb
    return (
        f'  <model name="trail_{drone_idx}_{bead_idx}"><pose>0 0 {HIDDEN_Z:.1f} 0 0 0</pose>'
        f"<static>false</static><self_collide>false</self_collide>"
        f'<link name="bead"><gravity>false</gravity><kinematic>true</kinematic>'
        f"<inertial><mass>0.05</mass><inertia><ixx>0.001</ixx><ixy>0</ixy><ixz>0</ixz><iyy>0.001</iyy><iyz>0</iyz><izz>0.001</izz></inertia></inertial>"
        f'<visual name="v"><cast_shadows>false</cast_shadows>'
        f"<geometry><sphere><radius>0.095</radius></sphere></geometry>"
        f"<material><ambient>{r:.2f} {g:.2f} {b:.2f} 0.85</ambient>"
        f"<diffuse>{r:.2f} {g:.2f} {b:.2f} 0.85</diffuse>"
        f"<emissive>{r*0.75:.2f} {g*0.75:.2f} {b*0.75:.2f} 0.85</emissive></material>"
        f"</visual></link></model>"
    )


def build_visual_world_sdf(
    packaged_sdf_path: Path, scenario: dict, trajectories: dict[str, Any]
) -> str:
    """Build the interactive visual-only Gazebo Harmonic SDF world with cosmetic effects."""
    root = ET.parse(packaged_sdf_path).getroot()
    src_world = root.find("world")
    if src_world is None:
        raise ValueError(f"No <world> element found in {packaged_sdf_path}")

    starts: list[list[float]] = scenario["starts"]
    goals: list[list[float]] = scenario["goals"]
    num_drones = len(starts)
    start_cx = sum(p[0] for p in starts) / num_drones
    start_cy = sum(p[1] for p in starts) / num_drones
    goal_cx = sum(p[0] for p in goals) / num_drones
    goal_cy = sum(p[1] for p in goals) / num_drones
    corridor_yaw = math.atan2(goal_cy - start_cy, goal_cx - start_cx)

    # Reuse scene, sun light, ground_plane, arena_grid, START_ZONE, GOAL_ZONE, obstacle_0..6.
    # Replace static goal_beacon_0..9 with kinematic equivalents so they move cleanly across Zones A/B/C.
    reused_elements: list[str] = []
    for child in src_world:
        if child.tag in ("scene", "light", "model"):
            if child.tag == "model" and str(child.attrib.get("name", "")).startswith("goal_beacon_"):
                continue
            reused_elements.append("  " + ET.tostring(child, encoding="unicode"))

    zones = trajectories["destination_zones"]
    zone_elements = [
        _zone_pad_sdf("zone_b_pad", zones["B"]["center"][0], zones["B"]["center"][1], zones["B"]["radius"], (0.08, 0.42, 0.62)),
        _zone_pad_sdf("zone_c_pad", zones["C"]["center"][0], zones["C"]["center"][1], zones["C"]["radius"], (0.36, 0.22, 0.62)),
        _active_zone_ring_sdf(zones["A"]["center"][0], zones["A"]["center"][1]),
    ]
    beacon_elements = [
        _kinematic_goal_beacon_sdf(idx, goals[idx], DRONE_COLORS[idx % len(DRONE_COLORS)])
        for idx in range(num_drones)
    ]

    showcase_elements = [_showcase_obstacle_sdf(obs) for obs in SHOWCASE_OBSTACLES]
    clutter_elements = [_clutter_obstacle_sdf(obs) for obs in CLUTTER_OBSTACLES]
    glow_elements = [_obstacle_glow_sdf(obs) for obs in trajectories["glow_obstacles"]]
    drone_elements = [
        _visual_drone_sdf(
            idx,
            (float(starts[idx][0]), float(starts[idx][1])),
            corridor_yaw,
            DRONE_COLORS[idx % len(DRONE_COLORS)],
        )
        for idx in range(num_drones)
    ]
    lidar_elements: list[str] = []
    for idx in range(num_drones):
        lidar_elements.append(_lidar_ring_sdf(f"lidar_clear_{idx}", alert=False))
        lidar_elements.append(_lidar_ring_sdf(f"lidar_alert_{idx}", alert=True))

    trail_elements: list[str] = []
    for idx in range(num_drones):
        for b in range(TRAIL_BEADS_PER_DRONE):
            trail_elements.append(_trail_bead_sdf(idx, b, DRONE_COLORS[idx % len(DRONE_COLORS)]))

    env_elements: list[str] = []
    env_elements.extend(_bird_sdf(i) for i in range(NUM_BIRDS))
    env_elements.extend(_rain_sheet_sdf(i) for i in range(NUM_RAIN_SHEETS))
    env_elements.extend(_fog_layer_sdf(i) for i in range(NUM_FOG_LAYERS))
    env_elements.extend(_storm_cloud_sdf(i) for i in range(NUM_STORM_CLOUDS))
    env_elements.extend(_lightning_bolt_sdf(i) for i in range(NUM_LIGHTNING_BOLTS))
    env_elements.append(_night_canopy_sdf())
    env_elements.extend(_wind_ribbon_sdf(i) for i in range(NUM_WIND_RIBBONS))

    gui_block = """  <gui fullscreen="0">
    <plugin filename="MinimalScene" name="3D View">
      <gz-gui>
        <title>3D View</title>
        <property type="bool" key="showTitleBar">false</property>
        <property type="string" key="state">docked</property>
      </gz-gui>
      <engine>ogre2</engine>
      <scene>scene</scene>
      <ambient_light>0.48 0.48 0.50</ambient_light>
      <background_color>0.74 0.78 0.84</background_color>
      <camera_pose>17.0 -16.0 15.5 0.0 0.52 2.34</camera_pose>
    </plugin>
    <plugin filename="GzSceneManager" name="Scene Manager">
      <gz-gui>
        <property key="resizable" type="bool">false</property>
        <property key="width" type="double">5</property>
        <property key="height" type="double">5</property>
        <property key="state" type="string">floating</property>
        <property key="showTitleBar" type="bool">false</property>
      </gz-gui>
    </plugin>
    <plugin filename="InteractiveViewControl" name="Interactive view control">
      <gz-gui>
        <property key="resizable" type="bool">false</property>
        <property key="width" type="double">5</property>
        <property key="height" type="double">5</property>
        <property key="state" type="string">floating</property>
        <property key="showTitleBar" type="bool">false</property>
      </gz-gui>
    </plugin>
    <plugin filename="WorldControl" name="World control">
      <gz-gui>
        <title>World control</title>
        <property type="bool" key="showTitleBar">false</property>
        <property type="bool" key="resizable">false</property>
        <property type="double" key="height">72</property>
        <property type="double" key="width">121</property>
        <property type="double" key="z">1</property>
        <property type="string" key="state">floating</property>
        <anchors target="3D View">
          <line own="left" target="left"/>
          <line own="bottom" target="bottom"/>
        </anchors>
      </gz-gui>
      <play_pause>true</play_pause>
      <step>false</step>
      <start_paused>false</start_paused>
    </plugin>
    <plugin filename="WorldStats" name="World stats">
      <gz-gui>
        <title>World stats</title>
        <property type="bool" key="showTitleBar">false</property>
        <property type="bool" key="resizable">false</property>
        <property type="double" key="height">90</property>
        <property type="double" key="width">260</property>
        <property type="double" key="z">1</property>
        <property type="string" key="state">floating</property>
        <anchors target="3D View">
          <line own="right" target="right"/>
          <line own="bottom" target="bottom"/>
        </anchors>
      </gz-gui>
      <sim_time>true</sim_time>
      <real_time>true</real_time>
      <real_time_factor>true</real_time_factor>
      <iterations>false</iterations>
    </plugin>
  </gui>"""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
  {REQUIRED_LABEL}
  STANDALONE SCRIPTED VISUALIZATION ONLY — NOT VALIDATED AUTONOMOUS FLIGHT.
  Reuses the packaged 10-drone arena appearance, obstacles, destination markers,
  and x500_base drone meshes alongside selectable destination zones A/B/C,
  toggleable clutter props, cosmetic weather/wind/bird illustrations, animated
  LiDAR rings/rays, proximity glow halos, and movement trails. Completely
  disconnected from PX4, ROS 2, MAVLink, and DDS.
-->
<sdf version="1.9">
<world name="{WORLD_NAME}">
  <physics name="visual_demo_physics" type="ode">
    <max_step_size>0.01</max_step_size>
    <real_time_factor>1.0</real_time_factor>
    <real_time_update_rate>100</real_time_update_rate>
  </physics>
  <gravity>0 0 0</gravity>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
{gui_block}
{chr(10).join(reused_elements)}
{chr(10).join(zone_elements)}
{chr(10).join(beacon_elements)}
{chr(10).join(showcase_elements)}
{chr(10).join(clutter_elements)}
{chr(10).join(glow_elements)}
{chr(10).join(drone_elements)}
{chr(10).join(lidar_elements)}
{chr(10).join(trail_elements)}
{chr(10).join(env_elements)}
</world>
</sdf>
"""


def main() -> int:
    scenario = json.loads(PACKAGED_SCENARIO.read_text(encoding="utf-8"))
    trajectories = build_prerecorded_trajectories(scenario)
    world_sdf = build_visual_world_sdf(PACKAGED_WORLD, scenario, trajectories)

    OUT_WORLD.parent.mkdir(parents=True, exist_ok=True)
    OUT_WORLD.write_text(world_sdf, encoding="utf-8")
    OUT_TRAJECTORIES.write_text(
        json.dumps(trajectories, separators=(",", ":")), encoding="utf-8"
    )

    print(f"Wrote {OUT_WORLD}")
    print(f"Wrote {OUT_TRAJECTORIES} ({OUT_TRAJECTORIES.stat().st_size / (1024*1024):.2f} MB)")
    for zid in ("A", "B", "C"):
        checks = trajectories["destination_zones"][zid]["geometry_checks"]
        print(
            f"  Zone {zid}: min_pair_sep={checks['min_pair_separation_m']} m, "
            f"min_obs_clear={checks['min_obstacle_clearance_m']} m, "
            f"min_clutter_clear={checks['min_clutter_clearance_m']} m, "
            f"alert_frames={checks['scripted_alert_drone_frames']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
