#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistik performa komputer untuk dashboard CCTV People Counter (v6).

Sengaja HANYA memakai stdlib (tanpa psutil / dependensi baru):
  - FPS pemrosesan + latensi frame P50/P95: dicatat dari loop utama
    (PerfTracker), murni perhitungan deque.
  - CPU % dan RAM: /proc di Linux, Win32 API (ctypes) di Windows.
  - GPU NVIDIA: parsing `nvidia-smi` dengan timeout + cache beberapa
    detik. Bila nvidia-smi tidak ada / gagal, GPU dilaporkan None dan
    dashboard menampilkan "tidak tersedia" — tidak pernah crash.

Sampling sistem hanya terjadi saat dashboard meminta data (tiap ~2
detik) dan hasilnya di-cache, jadi loop pemrosesan frame tidak
terbebani.
"""

import os
import shutil
import subprocess
import threading
import time
from collections import deque


# ----------------------------------------------------------------------
# Fungsi murni: persentil + parsing nvidia-smi (mudah diuji)
# ----------------------------------------------------------------------

def percentile(values, p):
    """Persentil p (0-100) dari daftar angka, interpolasi linear.

    Mengembalikan None bila daftar kosong.
    """
    vals = sorted(values)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    rank = (p / 100.0) * (len(vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(vals) - 1)
    frac = rank - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def _to_float(text):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi_csv(text):
    """Parse keluaran:
      nvidia-smi --query-gpu=name,utilization.gpu,memory.used,
                 memory.total,temperature.gpu
                 --format=csv,noheader,nounits
    Contoh baris: "NVIDIA GeForce GTX 1060 6GB, 37, 1234, 6144, 55"
    Nilai "[N/A]" menjadi None. Mengembalikan dict GPU pertama atau
    None bila tidak ada baris valid.
    """
    if not text:
        return None
    for line in str(text).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0]:
            continue
        return {
            "name": parts[0],
            "util_percent": _to_float(parts[1]),
            "vram_used_mb": _to_float(parts[2]),
            "vram_total_mb": _to_float(parts[3]),
            "temp_c": _to_float(parts[4]),
        }
    return None


# ----------------------------------------------------------------------
# FPS pemrosesan + latensi frame (dicatat loop utama)
# ----------------------------------------------------------------------

class PerfTracker:
    """Catat frame yang BENAR-BENAR diproses (deteksi jalan) dan
    latensi pemrosesannya (ms), lalu hitung FPS + P50/P95."""

    def __init__(self, window_s=10.0, max_samples=600):
        self.window_s = window_s
        self._frame_times = deque(maxlen=max_samples)
        self._latencies_ms = deque(maxlen=max_samples)
        self._lock = threading.Lock()

    def record_frame(self, latency_ms=None, now=None):
        now = time.time() if now is None else now
        with self._lock:
            self._frame_times.append(now)
            if latency_ms is not None and latency_ms >= 0:
                self._latencies_ms.append(float(latency_ms))

    def snapshot(self, now=None):
        now = time.time() if now is None else now
        with self._lock:
            times = [t for t in self._frame_times
                     if now - t <= self.window_s]
            lat = list(self._latencies_ms)
        fps = 0.0
        if len(times) >= 2:
            span = times[-1] - times[0]
            if span > 0:
                fps = (len(times) - 1) / span
        return {
            "process_fps": round(fps, 1),
            "latency_p50_ms": (round(percentile(lat, 50), 1)
                               if lat else None),
            "latency_p95_ms": (round(percentile(lat, 95), 1)
                               if lat else None),
            "latency_samples": len(lat),
        }


# ----------------------------------------------------------------------
# CPU / RAM lewat stdlib (Linux /proc, Windows ctypes)
# ----------------------------------------------------------------------

def _cpu_times_linux():
    """(idle, total) jiffies dari /proc/stat, atau None."""
    try:
        with open("/proc/stat", "r", encoding="utf-8") as fh:
            parts = fh.readline().split()
        if not parts or parts[0] != "cpu":
            return None
        vals = [int(v) for v in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle+iowait
        return idle, sum(vals)
    except Exception:
        return None


def _cpu_times_windows():
    """(idle, total) 100-ns tick dari GetSystemTimes, atau None."""
    try:
        import ctypes

        class FILETIME(ctypes.Structure):
            _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]

        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        ok = ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        if not ok:
            return None

        def val(ft):
            return (ft.hi << 32) | ft.lo
        # kernel time sudah termasuk idle time di Windows.
        return val(idle), val(kernel) + val(user)
    except Exception:
        return None


def _cpu_times():
    if os.name == "nt":
        return _cpu_times_windows()
    return _cpu_times_linux()


def _ram_linux():
    """(terpakai_bytes, total_bytes) dari /proc/meminfo, atau None."""
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                info[key.strip()] = int(rest.split()[0]) * 1024  # kB->B
        total = info.get("MemTotal")
        avail = info.get("MemAvailable", info.get("MemFree"))
        if total and avail is not None:
            return max(0, total - avail), total
    except Exception:
        pass
    return None


def _ram_windows():
    """(terpakai_bytes, total_bytes) dari GlobalMemoryStatusEx."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(stat)):
            return None
        total = int(stat.ullTotalPhys)
        return max(0, total - int(stat.ullAvailPhys)), total
    except Exception:
        return None


def _ram():
    if os.name == "nt":
        return _ram_windows()
    return _ram_linux()


# ----------------------------------------------------------------------
# Monitor sistem dengan cache (dipanggil dashboard, bukan loop frame)
# ----------------------------------------------------------------------

class SystemMonitor:
    """CPU %, RAM, GPU — di-cache supaya nvidia-smi tidak dipanggil
    terus-menerus. Semua kegagalan degradasi jadi None."""

    def __init__(self, cache_s=3.0, gpu_fail_cache_s=30.0):
        self.cache_s = cache_s
        self.gpu_fail_cache_s = gpu_fail_cache_s
        self._lock = threading.Lock()
        self._cached = None
        self._cached_at = 0.0
        self._gpu = None
        self._gpu_at = 0.0
        self._gpu_ok = None  # None=belum dicoba, True/False hasil akhir
        self._prev_cpu = None

    def _cpu_percent(self):
        cur = _cpu_times()
        if cur is None:
            return None
        prev, self._prev_cpu = self._prev_cpu, cur
        if prev is None:
            return None  # sampel pertama: belum ada delta
        idle_d = cur[0] - prev[0]
        total_d = cur[1] - prev[1]
        if total_d <= 0:
            return None
        pct = 100.0 * (1.0 - idle_d / total_d)
        return round(min(100.0, max(0.0, pct)), 1)

    def _gpu_sample(self, now):
        # Cache hasil sukses sebentar, kegagalan lebih lama (mis. PC
        # tanpa GPU NVIDIA tidak perlu spawn proses tiap 2 detik).
        ttl = self.cache_s if self._gpu_ok else self.gpu_fail_cache_s
        if self._gpu_ok is not None and now - self._gpu_at < ttl:
            return self._gpu
        gpu = None
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                out = subprocess.run(
                    [exe,
                     "--query-gpu=name,utilization.gpu,memory.used,"
                     "memory.total,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2)
                if out.returncode == 0:
                    gpu = parse_nvidia_smi_csv(out.stdout)
            except Exception:
                gpu = None
        self._gpu = gpu
        self._gpu_ok = gpu is not None
        self._gpu_at = now
        return gpu

    def sample(self, now=None):
        now = time.time() if now is None else now
        with self._lock:
            if (self._cached is not None
                    and now - self._cached_at < self.cache_s):
                return self._cached
            ram = _ram()
            data = {
                "cpu_percent": self._cpu_percent(),
                "ram_used_mb": (round(ram[0] / 1048576) if ram else None),
                "ram_total_mb": (round(ram[1] / 1048576) if ram else None),
                "gpu": self._gpu_sample(now),
            }
            self._cached = data
            self._cached_at = now
            return data
