#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Konfigurasi multi-kamera untuk CCTV People Counter (v7).

Daftar kamera disimpan di `cameras.json` di folder program (lokal di PC
user, TIDAK ikut zip). File itu berisi URL RTSP lengkap termasuk
password kamera, jadi:

  - URL utuh tidak pernah ditampilkan ke dashboard/console/log;
    yang ditampilkan hanya versi tersamar (skema + host + port).
  - File ditulis atomik (tulis .tmp lalu os.replace).
  - Kamera pertama diimpor otomatis dari `config-kamera.txt` lama
    (launcher satu klik v6) bila cameras.json belum ada, supaya user
    lama tidak perlu migrasi manual.

Modul ini stdlib saja supaya logikanya bisa diuji tanpa
OpenCV/InsightFace/GPU.
"""

import json
import os
import re
import threading
import time
from urllib.parse import urlparse

_PLACEHOLDER = ("USERNAME:PASSWORD", "IP_KAMERA")
_CAMERA_ID_RE = re.compile(r"[^a-z0-9]+")


def sanitize_camera_name(name):
    """Nama kamera aman untuk ditampilkan/disimpan, atau None.

    Membuang karakter kontrol dan pemisah path, merapikan spasi,
    membatasi 60 karakter. Nama boleh mengandung spasi/strip.
    """
    if name is None:
        return None
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', " ", str(name))
    cleaned = " ".join(tok for tok in cleaned.split()
                       if tok.strip("."))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return None
    return cleaned[:60].strip(" .") or None


def validate_rtsp_url(url):
    """(True, url_bersih) bila URL RTSP valid, selain itu (False, pesan).

    Hanya skema rtsp/rtsps, wajib ada host, tanpa spasi, dan bukan
    placeholder contoh. Pesan error tidak menggemakan URL-nya.
    """
    if url is None:
        return False, "URL kosong"
    cleaned = str(url).strip()
    if not cleaned:
        return False, "URL kosong"
    if any(ch.isspace() for ch in cleaned):
        return False, "URL tidak boleh mengandung spasi"
    if any(ph in cleaned for ph in _PLACEHOLDER):
        return False, "URL masih memakai placeholder contoh"
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return False, "URL tidak bisa dibaca"
    if parsed.scheme.lower() not in ("rtsp", "rtsps"):
        return False, "URL harus diawali rtsp:// atau rtsps://"
    if not parsed.hostname:
        return False, "URL tidak punya alamat host kamera"
    return True, cleaned


def mask_rtsp_url(url):
    """Versi tersamar URL untuk dashboard/console: skema+host+port saja.

    Username, password, dan path tidak pernah ditampilkan.
    Contoh: rtsp://192.168.1.10:554/•••
    """
    try:
        parsed = urlparse(str(url or ""))
    except Exception:
        return "(tidak diketahui)"
    if not parsed.hostname:
        return "(tidak diketahui)"
    scheme = (parsed.scheme or "rtsp").lower()
    host = parsed.hostname
    if ":" in host and not host.startswith("["):  # IPv6
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{scheme}://{host}{port}/•••"


def camera_id_from_name(name, existing_ids=()):
    """ID stabil dari nama: 'Pintu Masuk' -> 'pintu-masuk' (+ -2, -3)."""
    base = _CAMERA_ID_RE.sub("-", str(name or "").lower()).strip("-")
    base = base[:40].strip("-") or "kamera"
    existing = set(existing_ids)
    if base not in existing:
        return base
    n = 2
    while f"{base}-{n}" in existing:
        n += 1
    return f"{base}-{n}"


def parse_legacy_config(text):
    """URL RTSP dari isi config-kamera.txt lama, atau None.

    Baris pertama yang bukan kosong/komentar (#, ;, //) dan valid.
    """
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "//")):
            continue
        ok, value = validate_rtsp_url(line)
        return value if ok else None
    return None


class CameraStore:
    """Daftar kamera persisten di cameras.json (lokal, berisi kredensial).

    Format: {"cameras": [{"id", "name", "url", "enabled", "roi"}]}
    `roi` opsional (ENTRY ZONE per kamera, format "x1,y1,x2,y2").
    Semua mutasi ditulis atomik dan diserialisasi lock.
    """

    def __init__(self, path="cameras.json"):
        self.path = path
        self.lock = threading.Lock()
        self._cameras = self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            cams = data.get("cameras", []) if isinstance(data, dict) else []
        except (OSError, ValueError):
            return []
        out = []
        seen = set()
        for cam in cams:
            if not isinstance(cam, dict):
                continue
            name = sanitize_camera_name(cam.get("name"))
            ok, url = validate_rtsp_url(cam.get("url"))
            if not name or not ok:
                continue
            cid = str(cam.get("id") or "").strip()
            if not cid or cid in seen:
                cid = camera_id_from_name(name, seen)
            seen.add(cid)
            roi = str(cam.get("roi") or "").strip()
            out.append({"id": cid, "name": name, "url": url,
                        "enabled": bool(cam.get("enabled", True)),
                        "roi": roi})
        return out

    def _save_locked(self):
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"cameras": self._cameras}, fh,
                      ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass  # Windows: chmod terbatas, abaikan

    def list(self, masked=True):
        """Daftar kamera. masked=True (default): tanpa URL utuh."""
        with self.lock:
            out = []
            for cam in self._cameras:
                item = {"id": cam["id"], "name": cam["name"],
                        "enabled": cam["enabled"], "roi": cam["roi"],
                        "url_masked": mask_rtsp_url(cam["url"])}
                if not masked:
                    item["url"] = cam["url"]
                out.append(item)
            return out

    def get(self, camera_id, masked=False):
        with self.lock:
            for cam in self._cameras:
                if cam["id"] == camera_id:
                    item = dict(cam)
                    item["url_masked"] = mask_rtsp_url(cam["url"])
                    if masked:
                        item.pop("url", None)
                    return item
        return None

    def add(self, name, url, enabled=True, roi=""):
        """Tambah kamera. Mengembalikan (kamera_tersamar, None) atau
        (None, pesan_error). URL duplikat persis ditolak."""
        clean_name = sanitize_camera_name(name)
        if not clean_name:
            return None, "nama kamera kosong / tidak valid"
        ok, value = validate_rtsp_url(url)
        if not ok:
            return None, value
        roi = str(roi or "").strip()
        if roi and not re.fullmatch(
                r"\d*\.?\d+,\d*\.?\d+,\d*\.?\d+,\d*\.?\d+", roi):
            return None, 'format zona (roi) harus "x1,y1,x2,y2"'
        with self.lock:
            if any(c["url"] == value for c in self._cameras):
                return None, "kamera dengan URL itu sudah terdaftar"
            cid = camera_id_from_name(
                clean_name, [c["id"] for c in self._cameras])
            cam = {"id": cid, "name": clean_name, "url": value,
                   "enabled": bool(enabled), "roi": roi}
            self._cameras.append(cam)
            self._save_locked()
        return self.get(cid, masked=True), None

    def remove(self, camera_id):
        with self.lock:
            before = len(self._cameras)
            self._cameras = [c for c in self._cameras
                             if c["id"] != camera_id]
            if len(self._cameras) == before:
                return False
            self._save_locked()
            return True

    def set_enabled(self, camera_id, enabled):
        with self.lock:
            for cam in self._cameras:
                if cam["id"] == camera_id:
                    cam["enabled"] = bool(enabled)
                    self._save_locked()
                    return True
        return False

    def import_legacy_config(self, config_path,
                             default_name="Pintu Masuk"):
        """Impor kamera pertama dari config-kamera.txt lama.

        Hanya bila daftar masih kosong. Mengembalikan kamera yang
        diimpor (tersamar) atau None. File lama tidak dihapus/diubah.
        """
        with self.lock:
            if self._cameras:
                return None
        try:
            with open(config_path, "r", encoding="utf-8",
                      errors="ignore") as fh:
                url = parse_legacy_config(fh.read())
        except OSError:
            return None
        if not url:
            return None
        cam, _err = self.add(default_name, url, enabled=True)
        return cam


# ----------------------------------------------------------------------
# Lock antar-proses (worker kamera terpisah menulis DB bersama)
# ----------------------------------------------------------------------

class InterProcessLock:
    """Lock file eksklusif lintas proses (Windows msvcrt / POSIX fcntl).

    Dipakai hanya di sekitar keputusan identitas customer (cek wajah
    dikenal -> dedup -> daftar) supaya dua worker kamera tidak
    mendaftarkan orang yang sama dua kali / nomor customer dobel.
    Bila lock tidak didapat dalam timeout, lanjut tanpa lock daripada
    menggantung selamanya (SQLite WAL + busy_timeout tetap menjaga
    integritas file; risiko terburuknya duplikat sesaat).
    """

    def __init__(self, path, timeout=10.0):
        self.path = path
        self.timeout = timeout
        self._fh = None
        self.acquired = False

    def __enter__(self):
        try:
            folder = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(folder, exist_ok=True)
            self._fh = open(self.path, "a+")
            deadline = time.time() + self.timeout
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt
                        self._fh.seek(0)
                        msvcrt.locking(self._fh.fileno(),
                                       msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self._fh.fileno(),
                                    fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.acquired = True
                    break
                except OSError:
                    if time.time() >= deadline:
                        break
                    time.sleep(0.05)
        except Exception:
            self.acquired = False
        return self

    def __exit__(self, *exc):
        if self._fh is not None:
            try:
                if self.acquired:
                    if os.name == "nt":
                        import msvcrt
                        self._fh.seek(0)
                        msvcrt.locking(self._fh.fileno(),
                                       msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        return False


# ----------------------------------------------------------------------
# State runtime worker <-> supervisor (file JSON atomik di runtime/)
# ----------------------------------------------------------------------

def _safe_id(camera_id):
    return _CAMERA_ID_RE.sub("-", str(camera_id or "").lower()).strip("-") \
        or "kamera"


def state_path(runtime_dir, camera_id):
    return os.path.join(runtime_dir, f"state-{_safe_id(camera_id)}.json")


def control_path(runtime_dir, camera_id):
    return os.path.join(runtime_dir, f"control-{_safe_id(camera_id)}.json")


def preview_path(runtime_dir, camera_id):
    return os.path.join(runtime_dir, f"preview-{_safe_id(camera_id)}.jpg")


def write_json_atomic(path, data):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


class ControlWatcher:
    """Baca file kontrol worker (preview on/off, stop) dengan cache mtime.

    Supervisor menulis control-<id>.json; worker memeriksa paling
    sering sekali per detik. Tanpa file kontrol: preview mengikuti
    default awal, tidak stop.
    """

    def __init__(self, runtime_dir, camera_id, preview_default=True):
        self.path = control_path(runtime_dir, camera_id) \
            if runtime_dir and camera_id else None
        self.preview_enabled = bool(preview_default)
        self.stop = False
        self._mtime = None
        self._last_check = 0.0
        self.refresh(force=True)

    def refresh(self, force=False):
        if not self.path:
            return
        now = time.time()
        if not force and now - self._last_check < 1.0:
            return
        self._last_check = now
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return
        if mtime == self._mtime:
            return
        self._mtime = mtime
        data = read_json(self.path, {}) or {}
        if "preview_enabled" in data:
            self.preview_enabled = bool(data["preview_enabled"])
        if data.get("stop"):
            self.stop = True
