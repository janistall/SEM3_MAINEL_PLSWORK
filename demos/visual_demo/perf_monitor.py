#!/usr/bin/env python3
"""Genuine software performance monitor and stress-test report generator.

Measures real host/process CPU, RAM, playback loop timing, Gazebo IPC latency,
HTTP dashboard response latency, browser canvas FPS (reported by client), and
stability metrics using standard Linux /proc interfaces (zero external dependencies).

Strictly distinguishes genuinely measured metrics from unavailable measurements.
Produces software/visualization metrics ONLY — never AI, perception, or flight-control metrics.
"""
from __future__ import annotations

import collections
import datetime
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

REQUIRED_LABEL = "Scripted illustration of proposed LiDAR and AI-assisted navigation."
CLK_TCK = float(os.sysconf(os.sysconf_names["SC_CLK_TCK"])) if hasattr(os, "sysconf") else 100.0
CPU_COUNT = max(1, os.cpu_count() or 1)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (k - f) * (s[c] - s[f])


def _read_system_cpu_ticks() -> tuple[int, int] | None:
    """Read (idle_ticks, total_ticks) from /proc/stat."""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            first = fh.readline()
        parts = first.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        nums = [int(x) for x in parts[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        return idle, sum(nums)
    except OSError:
        return None


def _read_system_mem_mb() -> tuple[float, float] | None:
    """Read (used_mb, total_mb) from /proc/meminfo."""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("MemTotal:", "MemAvailable:", "MemFree:")):
                    k, rest = line.split(":", 1)
                    info[k] = int(rest.strip().split()[0])
        total_kb = info.get("MemTotal")
        avail_kb = info.get("MemAvailable", info.get("MemFree"))
        if total_kb is None or avail_kb is None:
            return None
        used_mb = (total_kb - avail_kb) / 1024.0
        total_mb = total_kb / 1024.0
        return round(used_mb, 2), round(total_mb, 2)
    except OSError:
        return None


def _read_proc_cpu_ticks(pid: int) -> int | None:
    """Read utime + stime ticks for a single PID from /proc/<pid>/stat."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2 :].split()
        if len(fields) < 13:
            return None
        utime = int(fields[11])
        stime = int(fields[12])
        return utime + stime
    except (OSError, ValueError):
        return None


def _read_proc_rss_mb(pid: int) -> float | None:
    """Read VmRSS in MiB for a single PID from /proc/<pid>/status."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
        return None
    except (OSError, ValueError):
        return None


def _collect_process_tree_pids(root_pid: int | None) -> list[int]:
    """Return root_pid plus all live descendant PIDs by scanning /proc/<pid>/stat PPIDs."""
    if root_pid is None or root_pid <= 0:
        return []
    if not Path(f"/proc/{root_pid}").is_dir():
        return []

    children_map: dict[int, list[int]] = {}
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                rparen = raw.rfind(")")
                if rparen < 0:
                    continue
                fields = raw[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_map.setdefault(ppid, []).append(pid)
            except (OSError, ValueError):
                continue
    except OSError:
        return [root_pid]

    result: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        result.append(cur)
        for child in children_map.get(cur, ()):
            if child not in seen:
                stack.append(child)
    return result


class PerformanceMonitor:
    """Thread-safe collector for genuine visualization software performance metrics."""

    def __init__(
        self,
        *,
        gz_pid: int | None = None,
        gazebo_connected: bool = False,
        window_size: int = 240,
        max_history: int = 3600,
    ) -> None:
        self._lock = threading.Lock()
        self._backend_pid = os.getpid()
        self._gz_pid = gz_pid
        self._gazebo_connected = bool(gazebo_connected)
        self._start_mono = time.monotonic()
        self._run_start_mono = self._start_mono
        self._window_size = max(20, int(window_size))
        self._max_history = max(60, int(max_history))

        # CPU sampling state
        self._prev_sys_cpu = _read_system_cpu_ticks()
        self._prev_backend_cpu = _read_proc_cpu_ticks(self._backend_pid)
        self._prev_gz_cpu: dict[int, int] = {}
        self._prev_sample_mono = self._start_mono

        # Current resource measurements
        self._system_cpu_pct: float | None = None
        self._backend_cpu_pct: float | None = None
        self._gazebo_cpu_pct: float | None = None
        self._system_ram_used_mb: float | None = None
        self._system_ram_total_mb: float | None = None
        self._backend_ram_mb: float | None = None
        self._backend_ram_baseline_mb: float | None = None
        self._backend_ram_peak_mb: float | None = None
        self._gazebo_ram_mb: float | None = None
        self._gazebo_ram_baseline_mb: float | None = None
        self._gazebo_ram_peak_mb: float | None = None
        self._gazebo_proc_count: int = 0

        # Playback loop timing
        self._tick_ms_window: collections.deque[float] = collections.deque(maxlen=self._window_size)
        self._inter_tick_ms_window: collections.deque[float] = collections.deque(maxlen=self._window_size)
        self._last_tick_mono: float | None = None
        self._target_fps: float = 18.0
        self._total_ticks: int = 0
        self._overrun_ticks: int = 0

        # Gazebo IPC timing
        self._ipc_ms_window: collections.deque[float] = collections.deque(maxlen=self._window_size)
        self._ipc_calls: int = 0
        self._ipc_failures: int = 0
        self._last_pose_count: int = 0

        # Gazebo optional stats (RTF / GUI FPS — strictly None when unavailable)
        self._gazebo_rtf: float | None = None
        self._gazebo_gui_render_fps: float | None = None

        # HTTP server response metrics
        self._http_ms_window: collections.deque[float] = collections.deque(maxlen=self._window_size)
        self._http_timestamps: collections.deque[float] = collections.deque(maxlen=600)
        self._http_requests: int = 0
        self._http_errors: int = 0

        # Browser-reported client telemetry
        self._client_metrics: dict[str, Any] = {}
        self._client_last_mono: float | None = None

        # Backend runtime exceptions
        self._backend_exceptions: int = 0

        # 1 Hz history snapshots for charts and endurance reporting
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=self._max_history)
        self._last_history_mono: float = 0.0

        # Perform an immediate baseline memory reading.
        self.sample_system_resources(force=True)

    def set_gazebo_status(self, *, gz_pid: int | None = None, connected: bool | None = None) -> None:
        with self._lock:
            if gz_pid is not None:
                self._gz_pid = gz_pid
            if connected is not None:
                self._gazebo_connected = bool(connected)

    def reset_run_metrics(self) -> None:
        """Reset per-run counters when starting a fresh simulation or stress test."""
        with self._lock:
            self._run_start_mono = time.monotonic()
            self._tick_ms_window.clear()
            self._inter_tick_ms_window.clear()
            self._last_tick_mono = None
            self._total_ticks = 0
            self._overrun_ticks = 0
            self._ipc_ms_window.clear()
            self._ipc_calls = 0
            self._ipc_failures = 0
            self._http_ms_window.clear()
            self._http_timestamps.clear()
            self._http_requests = 0
            self._http_errors = 0
            self._backend_exceptions = 0
            self._backend_ram_baseline_mb = self._backend_ram_mb
            self._backend_ram_peak_mb = self._backend_ram_mb
            self._gazebo_ram_baseline_mb = self._gazebo_ram_mb
            self._gazebo_ram_peak_mb = self._gazebo_ram_mb
            self._history.clear()
            self._last_history_mono = 0.0

    def record_tick(self, tick_ms: float, target_fps: float) -> None:
        now = time.monotonic()
        target_period_ms = 1000.0 / max(1.0, float(target_fps))
        with self._lock:
            self._target_fps = float(target_fps)
            self._total_ticks += 1
            self._tick_ms_window.append(float(tick_ms))
            if self._last_tick_mono is not None:
                dt_ms = (now - self._last_tick_mono) * 1000.0
                if dt_ms < 5000.0:  # Ignore pause gaps
                    self._inter_tick_ms_window.append(dt_ms)
                    if dt_ms > target_period_ms * 1.50:
                        self._overrun_ticks += 1
            self._last_tick_mono = now

    def mark_pause_gap(self) -> None:
        """Clear inter-tick timer so pausing does not count as a dropped frame overrun."""
        with self._lock:
            self._last_tick_mono = None

    def record_ipc(self, latency_ms: float, success: bool, pose_count: int) -> None:
        with self._lock:
            self._ipc_calls += 1
            if not success:
                self._ipc_failures += 1
            self._ipc_ms_window.append(float(latency_ms))
            self._last_pose_count = int(pose_count)

    def record_http(self, status_code: int, duration_ms: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._http_requests += 1
            if int(status_code) >= 400:
                self._http_errors += 1
            self._http_ms_window.append(float(duration_ms))
            self._http_timestamps.append(now)

    def record_exception(self) -> None:
        with self._lock:
            self._backend_exceptions += 1

    def update_client_metrics(self, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        clean: dict[str, Any] = {}
        for key in (
            "canvas_fps",
            "client_rtt_ms",
            "client_rtt_mean_ms",
            "client_rtt_p95_ms",
            "client_rtt_max_ms",
            "client_errors",
            "poll_ms",
            "burst_concurrency",
        ):
            val = payload.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val):
                clean[key] = round(float(val), 2)
        with self._lock:
            self._client_metrics = clean
            self._client_last_mono = now

    def update_gazebo_world_stats(self, *, rtf: float | None = None) -> None:
        with self._lock:
            if rtf is not None and math.isfinite(rtf):
                self._gazebo_rtf = round(float(rtf), 3)

    def sample_system_resources(self, *, force: bool = False) -> None:
        """Sample genuine CPU% and RSS memory from Linux /proc (throttled to ~0.75 s)."""
        now = time.monotonic()
        with self._lock:
            elapsed = now - self._prev_sample_mono
            if not force and elapsed < 0.75:
                return
            gz_pid = self._gz_pid

        sys_cpu_now = _read_system_cpu_ticks()
        sys_mem_now = _read_system_mem_mb()
        be_cpu_now = _read_proc_cpu_ticks(self._backend_pid)
        be_ram_now = _read_proc_rss_mb(self._backend_pid)

        gz_pids = _collect_process_tree_pids(gz_pid)
        gz_cpu_map: dict[int, int] = {}
        gz_ram_sum = 0.0
        gz_ram_found = False
        for pid in gz_pids:
            ct = _read_proc_cpu_ticks(pid)
            if ct is not None:
                gz_cpu_map[pid] = ct
            rm = _read_proc_rss_mb(pid)
            if rm is not None:
                gz_ram_sum += rm
                gz_ram_found = True

        with self._lock:
            elapsed = max(1e-3, now - self._prev_sample_mono)

            if sys_cpu_now is not None and self._prev_sys_cpu is not None:
                d_idle = sys_cpu_now[0] - self._prev_sys_cpu[0]
                d_total = sys_cpu_now[1] - self._prev_sys_cpu[1]
                if d_total > 0:
                    self._system_cpu_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total))), 2)
            self._prev_sys_cpu = sys_cpu_now

            if be_cpu_now is not None and self._prev_backend_cpu is not None and not force:
                d_proc = max(0, be_cpu_now - self._prev_backend_cpu)
                self._backend_cpu_pct = round(100.0 * (d_proc / CLK_TCK) / elapsed, 2)
            self._prev_backend_cpu = be_cpu_now

            if gz_cpu_map:
                if self._prev_gz_cpu and not force:
                    d_gz = 0
                    for pid, cur_ticks in gz_cpu_map.items():
                        prev_ticks = self._prev_gz_cpu.get(pid)
                        if prev_ticks is not None and cur_ticks >= prev_ticks:
                            d_gz += cur_ticks - prev_ticks
                    self._gazebo_cpu_pct = round(100.0 * (d_gz / CLK_TCK) / elapsed, 2)
                self._prev_gz_cpu = gz_cpu_map
                self._gazebo_proc_count = len(gz_cpu_map)
            else:
                self._gazebo_cpu_pct = None
                self._prev_gz_cpu = {}
                self._gazebo_proc_count = 0

            if sys_mem_now is not None:
                self._system_ram_used_mb, self._system_ram_total_mb = sys_mem_now

            if be_ram_now is not None:
                self._backend_ram_mb = round(be_ram_now, 2)
                if self._backend_ram_baseline_mb is None:
                    self._backend_ram_baseline_mb = self._backend_ram_mb
                if self._backend_ram_peak_mb is None or self._backend_ram_mb > self._backend_ram_peak_mb:
                    self._backend_ram_peak_mb = self._backend_ram_mb

            if gz_ram_found:
                self._gazebo_ram_mb = round(gz_ram_sum, 2)
                if self._gazebo_ram_baseline_mb is None:
                    self._gazebo_ram_baseline_mb = self._gazebo_ram_mb
                if self._gazebo_ram_peak_mb is None or self._gazebo_ram_mb > self._gazebo_ram_peak_mb:
                    self._gazebo_ram_peak_mb = self._gazebo_ram_mb
            else:
                self._gazebo_ram_mb = None

            self._prev_sample_mono = now

            if now - self._last_history_mono >= 1.0:
                self._last_history_mono = now
                tick_vals = list(self._tick_ms_window)
                http_vals = list(self._http_ms_window)
                self._history.append(
                    {
                        "elapsed_s": round(now - self._run_start_mono, 1),
                        "system_cpu_pct": self._system_cpu_pct,
                        "backend_cpu_pct": self._backend_cpu_pct,
                        "gazebo_cpu_pct": self._gazebo_cpu_pct,
                        "backend_ram_mb": self._backend_ram_mb,
                        "gazebo_ram_mb": self._gazebo_ram_mb,
                        "tick_mean_ms": round(sum(tick_vals) / len(tick_vals), 2) if tick_vals else None,
                        "http_p95_ms": round(_percentile(http_vals, 95) or 0.0, 2) if http_vals else None,
                        "canvas_fps": self._client_metrics.get("canvas_fps"),
                        "client_rtt_ms": self._client_metrics.get("client_rtt_ms"),
                    }
                )

    def snapshot(self) -> dict[str, Any]:
        """Return full structured performance snapshot with explicit measured vs unavailable fields."""
        self.sample_system_resources()
        now = time.monotonic()
        with self._lock:
            tick_vals = list(self._tick_ms_window)
            inter_vals = list(self._inter_tick_ms_window)
            ipc_vals = list(self._ipc_ms_window)
            http_vals = list(self._http_ms_window)

            measured_hz: float | None = None
            jitter_ms: float | None = None
            if inter_vals:
                mean_dt = sum(inter_vals) / len(inter_vals)
                if mean_dt > 0:
                    measured_hz = round(1000.0 / mean_dt, 2)
                var = sum((x - mean_dt) ** 2 for x in inter_vals) / len(inter_vals)
                jitter_ms = round(math.sqrt(var), 2)

            overrun_pct = (
                round(100.0 * self._overrun_ticks / self._total_ticks, 2)
                if self._total_ticks > 0
                else 0.0
            )

            # HTTP request rate over last 5 seconds
            recent_http = sum(1 for ts in self._http_timestamps if now - ts <= 5.0)
            http_rps = round(recent_http / 5.0, 2)
            http_err_pct = (
                round(100.0 * self._http_errors / self._http_requests, 2)
                if self._http_requests > 0
                else 0.0
            )
            ipc_success_pct = (
                round(100.0 * (self._ipc_calls - self._ipc_failures) / self._ipc_calls, 2)
                if self._ipc_calls > 0
                else None
            )

            backend_ram_drift = (
                round(self._backend_ram_mb - self._backend_ram_baseline_mb, 2)
                if (self._backend_ram_mb is not None and self._backend_ram_baseline_mb is not None)
                else None
            )
            gazebo_ram_drift = (
                round(self._gazebo_ram_mb - self._gazebo_ram_baseline_mb, 2)
                if (self._gazebo_ram_mb is not None and self._gazebo_ram_baseline_mb is not None)
                else None
            )

            client_fresh = (
                self._client_last_mono is not None and (now - self._client_last_mono) <= 6.0
            )
            client_data = dict(self._client_metrics) if client_fresh else {}

            unavailable: dict[str, str] = {}
            if self._gazebo_gui_render_fps is None:
                unavailable["gazebo_gui_render_fps"] = (
                    "Unavailable: Gazebo Harmonic GUI render FPS is not exposed on gz-transport without a custom Ogre2 render plugin."
                )
            if self._gazebo_rtf is None:
                unavailable["gazebo_real_time_factor"] = (
                    "Unavailable: No Gazebo WorldStatistics telemetry received."
                )
            if self._gazebo_cpu_pct is None:
                unavailable["gazebo_process_cpu_pct"] = (
                    "Unavailable: No live Gazebo PID attached."
                    if self._gz_pid is None
                    else "Unavailable: Waiting for next /proc CPU delta sample."
                )
            if self._gazebo_ram_mb is None:
                unavailable["gazebo_process_ram_mb"] = (
                    "Unavailable: No live Gazebo PID attached."
                )
            if not self._gazebo_connected or self._ipc_calls == 0:
                unavailable["gazebo_ipc_latency_ms"] = (
                    "Unavailable: Offline mode (Gazebo Pose_V IPC not active)."
                    if not self._gazebo_connected
                    else "Unavailable: No Gazebo Pose_V calls recorded yet."
                )
            if not client_fresh or "canvas_fps" not in client_data:
                unavailable["browser_canvas_fps"] = (
                    "Unavailable: No active browser client reporting requestAnimationFrame FPS."
                )
            if not client_fresh or "client_rtt_ms" not in client_data:
                unavailable["client_fetch_rtt_ms"] = (
                    "Unavailable: No active browser client reporting HTTP fetch RTT."
                )

            # Stability verdict computed strictly from genuine software indicators.
            reasons: list[str] = []
            status = "STABLE"
            if self._backend_exceptions > 0:
                status = "DEGRADED"
                reasons.append(f"{self._backend_exceptions} backend exception(s) recorded")
            if self._http_requests >= 10 and http_err_pct > 2.0:
                status = "DEGRADED"
                reasons.append(f"HTTP error rate elevated ({http_err_pct:.1f}%)")
            if self._ipc_calls >= 10 and ipc_success_pct is not None and ipc_success_pct < 95.0:
                status = "DEGRADED"
                reasons.append(f"Gazebo IPC success rate dropped to {ipc_success_pct:.1f}%")
            if self._total_ticks >= 20 and overrun_pct > 15.0:
                status = "DEGRADED"
                reasons.append(f"Playback frame overruns at {overrun_pct:.1f}%")
            if backend_ram_drift is not None and backend_ram_drift > 80.0:
                status = "DEGRADED"
                reasons.append(f"Backend RAM grew by +{backend_ram_drift:.1f} MB")
            if not reasons:
                reasons.append("All active software indicators within nominal bounds.")

            return {
                "uptime_s": round(now - self._start_mono, 1),
                "run_elapsed_s": round(now - self._run_start_mono, 1),
                "cpu_count": CPU_COUNT,
                "gazebo_connected": self._gazebo_connected,
                "gazebo_pid": self._gz_pid,
                "gazebo_proc_count": self._gazebo_proc_count,
                "cpu": {
                    "system_pct": self._system_cpu_pct,
                    "backend_pct": self._backend_cpu_pct,
                    "gazebo_pct": self._gazebo_cpu_pct,
                },
                "ram": {
                    "system_used_mb": self._system_ram_used_mb,
                    "system_total_mb": self._system_ram_total_mb,
                    "backend_mb": self._backend_ram_mb,
                    "backend_peak_mb": self._backend_ram_peak_mb,
                    "backend_drift_mb": backend_ram_drift,
                    "gazebo_mb": self._gazebo_ram_mb,
                    "gazebo_peak_mb": self._gazebo_ram_peak_mb,
                    "gazebo_drift_mb": gazebo_ram_drift,
                },
                "playback_timing": {
                    "target_hz": round(self._target_fps, 2),
                    "measured_hz": measured_hz,
                    "tick_mean_ms": round(sum(tick_vals) / len(tick_vals), 2) if tick_vals else None,
                    "tick_p95_ms": round(_percentile(tick_vals, 95) or 0.0, 2) if tick_vals else None,
                    "tick_max_ms": round(max(tick_vals), 2) if tick_vals else None,
                    "jitter_ms": jitter_ms,
                    "total_ticks": self._total_ticks,
                    "overrun_ticks": self._overrun_ticks,
                    "overrun_pct": overrun_pct,
                },
                "gazebo_ipc": {
                    "calls": self._ipc_calls,
                    "failures": self._ipc_failures,
                    "success_rate_pct": ipc_success_pct,
                    "mean_ms": round(sum(ipc_vals) / len(ipc_vals), 2) if ipc_vals else None,
                    "p95_ms": round(_percentile(ipc_vals, 95) or 0.0, 2) if ipc_vals else None,
                    "max_ms": round(max(ipc_vals), 2) if ipc_vals else None,
                    "last_pose_count": self._last_pose_count,
                },
                "rendering": {
                    "browser_canvas_fps": client_data.get("canvas_fps"),
                    "gazebo_gui_render_fps": self._gazebo_gui_render_fps,
                    "gazebo_real_time_factor": self._gazebo_rtf,
                },
                "dashboard_http": {
                    "requests": self._http_requests,
                    "errors": self._http_errors,
                    "error_rate_pct": http_err_pct,
                    "requests_per_sec": http_rps,
                    "server_mean_ms": round(sum(http_vals) / len(http_vals), 2) if http_vals else None,
                    "server_p95_ms": round(_percentile(http_vals, 95) or 0.0, 2) if http_vals else None,
                    "server_max_ms": round(max(http_vals), 2) if http_vals else None,
                    "client_rtt_ms": client_data.get("client_rtt_ms"),
                    "client_rtt_mean_ms": client_data.get("client_rtt_mean_ms"),
                    "client_rtt_p95_ms": client_data.get("client_rtt_p95_ms"),
                    "client_rtt_max_ms": client_data.get("client_rtt_max_ms"),
                    "client_errors": client_data.get("client_errors"),
                },
                "stability": {
                    "status": status,
                    "backend_exceptions": self._backend_exceptions,
                    "reasons": reasons,
                },
                "unavailable_metrics": unavailable,
                "history": list(self._history)[-90:],
            }

    def build_report(self, *, config: dict[str, Any], playback: dict[str, Any]) -> dict[str, Any]:
        """Build an exportable structured JSON software stress-test report."""
        snap = self.snapshot()
        return {
            "report_schema": "visual-demo-software-stress-report-v1",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "label": REQUIRED_LABEL,
            "disclaimer": (
                "Software and visualization playback performance report ONLY. "
                "All drone trajectories, LiDAR rings, weather, wind, birds, and clutter are "
                "prerecorded/cosmetic illustrations. Zero PX4, ROS 2, MAVLink, DDS, live sensing, "
                "or AI navigation metrics are produced."
            ),
            "configuration": dict(config),
            "playback_summary": dict(playback),
            "measured_performance": {
                "uptime_s": snap["uptime_s"],
                "run_elapsed_s": snap["run_elapsed_s"],
                "cpu_count": snap["cpu_count"],
                "gazebo_connected": snap["gazebo_connected"],
                "cpu": snap["cpu"],
                "ram": snap["ram"],
                "playback_timing": snap["playback_timing"],
                "gazebo_ipc": snap["gazebo_ipc"],
                "rendering": snap["rendering"],
                "dashboard_http": snap["dashboard_http"],
            },
            "stability": snap["stability"],
            "unavailable_metrics": snap["unavailable_metrics"],
            "history_samples": snap["history"],
        }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a structured stress-test report as a clean Markdown document."""
    cfg = report.get("configuration", {})
    pb = report.get("playback_summary", {})
    perf = report.get("measured_performance", {})
    stab = report.get("stability", {})
    unavail = report.get("unavailable_metrics", {})

    def _fmt(val: Any, unit: str = "") -> str:
        if val is None:
            return "Unavailable"
        return f"{val}{(' ' + unit) if unit else ''}"

    cpu = perf.get("cpu", {})
    ram = perf.get("ram", {})
    pt = perf.get("playback_timing", {})
    ipc = perf.get("gazebo_ipc", {})
    rnd = perf.get("rendering", {})
    http = perf.get("dashboard_http", {})

    lines = [
        "# Gazebo Visual Demonstration — Software Performance & Stress-Test Report",
        "",
        f"> **{report.get('label', REQUIRED_LABEL)}**",
        f"> {report.get('disclaimer', '')}",
        "",
        f"- **Generated (UTC):** `{report.get('generated_at_utc', '')}`",
        f"- **Stability Verdict:** `{stab.get('status', 'UNKNOWN')}`",
        f"- **Run Elapsed:** `{perf.get('run_elapsed_s', 0)} s` (Uptime `{perf.get('uptime_s', 0)} s`)",
        "",
        "## Active Scenario & Configuration",
        "",
        f"- **Destination Zone:** `{cfg.get('zone')}` ({pb.get('zone_name', '')})",
        f"- **Stress-Test Preset:** `{cfg.get('preset')}`",
        f"- **Weather:** `{cfg.get('weather')}`",
        f"- **Wind Effect Intensity:** `{cfg.get('wind_pct')}%`",
        f"- **Animated Birds:** `{'Enabled' if cfg.get('birds') else 'Disabled'}`",
        f"- **Obstacle Clutter:** `{'Enabled' if cfg.get('clutter') else 'Disabled'}`",
        f"- **Playback State:** `{pb.get('status')}` — `{pb.get('t', 0):.1f}s / {pb.get('duration', 54.0):.1f}s`, Cycles Completed: `{pb.get('cycles_completed', 0)}`",
        "",
        "## Measured Software Performance",
        "",
        "| Metric | Measured Value |",
        "| --- | --- |",
        f"| System CPU Usage | {_fmt(cpu.get('system_pct'), '%')} |",
        f"| Python Backend CPU Usage | {_fmt(cpu.get('backend_pct'), '%')} |",
        f"| Gazebo Process Tree CPU Usage | {_fmt(cpu.get('gazebo_pct'), '%')} |",
        f"| Python Backend RAM (RSS) | {_fmt(ram.get('backend_mb'), 'MB')} (Peak: {_fmt(ram.get('backend_peak_mb'), 'MB')}, Drift: {_fmt(ram.get('backend_drift_mb'), 'MB')}) |",
        f"| Gazebo Process Tree RAM (RSS) | {_fmt(ram.get('gazebo_mb'), 'MB')} (Peak: {_fmt(ram.get('gazebo_peak_mb'), 'MB')}, Drift: {_fmt(ram.get('gazebo_drift_mb'), 'MB')}) |",
        f"| System RAM Used / Total | {_fmt(ram.get('system_used_mb'), 'MB')} / {_fmt(ram.get('system_total_mb'), 'MB')} |",
        f"| Playback Update Rate (Measured / Target) | {_fmt(pt.get('measured_hz'), 'Hz')} / {_fmt(pt.get('target_hz'), 'Hz')} |",
        f"| Playback Tick Duration (Mean / P95 / Max) | {_fmt(pt.get('tick_mean_ms'), 'ms')} / {_fmt(pt.get('tick_p95_ms'), 'ms')} / {_fmt(pt.get('tick_max_ms'), 'ms')} |",
        f"| Playback Timing Jitter | {_fmt(pt.get('jitter_ms'), 'ms')} |",
        f"| Frame Overruns | {pt.get('overrun_ticks', 0)} / {pt.get('total_ticks', 0)} ({pt.get('overrun_pct', 0)}%) |",
        f"| Gazebo Pose_V IPC Latency (Mean / P95 / Max) | {_fmt(ipc.get('mean_ms'), 'ms')} / {_fmt(ipc.get('p95_ms'), 'ms')} / {_fmt(ipc.get('max_ms'), 'ms')} |",
        f"| Gazebo IPC Success Rate | {_fmt(ipc.get('success_rate_pct'), '%')} ({ipc.get('calls', 0)} calls, {ipc.get('failures', 0)} failures) |",
        f"| Browser Dashboard Canvas FPS | {_fmt(rnd.get('browser_canvas_fps'), 'FPS')} |",
        f"| Gazebo GUI Render FPS | {_fmt(rnd.get('gazebo_gui_render_fps'), 'FPS')} |",
        f"| Gazebo Real-Time Factor | {_fmt(rnd.get('gazebo_real_time_factor'))} |",
        f"| Dashboard HTTP Server Latency (Mean / P95 / Max) | {_fmt(http.get('server_mean_ms'), 'ms')} / {_fmt(http.get('server_p95_ms'), 'ms')} / {_fmt(http.get('server_max_ms'), 'ms')} |",
        f"| Dashboard Client Fetch RTT (Current / P95 / Max) | {_fmt(http.get('client_rtt_ms'), 'ms')} / {_fmt(http.get('client_rtt_p95_ms'), 'ms')} / {_fmt(http.get('client_rtt_max_ms'), 'ms')} |",
        f"| Dashboard HTTP Throughput & Errors | {http.get('requests', 0)} reqs ({http.get('requests_per_sec', 0)} req/s), {http.get('errors', 0)} errors ({http.get('error_rate_pct', 0)}%) |",
        "",
        "## Stability Notes",
        "",
    ]
    for reason in stab.get("reasons", []):
        lines.append(f"- {reason}")

    lines.extend(["", "## Unavailable Measurements (Explicitly Distinguished)", ""])
    if unavail:
        for key, note in unavail.items():
            lines.append(f"- **`{key}`**: {note}")
    else:
        lines.append("- None — all tracked software metrics were actively measured.")
    lines.append("")
    return "\n".join(lines)
