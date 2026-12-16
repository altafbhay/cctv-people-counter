#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
People Counter untuk CCTV (RTSP) — Windows / Linux / macOS

Menghitung orang dari stream RTSP kamera CCTV memakai YOLOv8 (kelas
"person") + pelacakan ByteTrack. Riwayat versi:

v2 — akurasi:
  - Model default yolov8s.pt, resolusi deteksi 960 (--imgsz)
  - Mode visible menghitung ID unik aktif dari tracker (tidak berkedip)
  - ROI (--roi) membatasi area hitung

v3 — deteksi wajah InsightFace (opsional, --faces):
  - Wajah (SCRFD) yang tidak tertutup kotak tubuh dihitung sebagai orang
    tambahan. Butuh requirements-face.txt.

v4 — mode CUSTOMERS (seperti sistem absensi wajah, tapi untuk customer):
  - Orang yang masuk ENTRY ZONE (atur dengan --roi) diidentifikasi dari
    wajahnya (InsightFace: deteksi + embedding ArcFace dari buffalo_l)
  - Customer baru: nomor urut hari itu (Customer 1, 2, 3, ...), foto
    wajahnya disimpan di folder faces/<tanggal>/, embedding-nya disimpan
    di database SQLite (customers.db)
  - Wajah yang SAMA pada hari yang sama dikenali lagi (cosine similarity
    >= --face-threshold) dan TIDAK dihitung sebagai customer baru
  - Orang yang wajahnya tidak tertangkap (membelakangi kamera/topi/masker)
    tetap dihitung sekali sebagai customer "tanpa wajah" dengan foto
    potongan tubuh — supaya hitungan pintu tetap akurat
  - Dashboard web (seperti contoh absensi): buka http://localhost:8080
    untuk melihat stream + daftar customer hari ini beserta foto wajah
  - Nomor customer & database wajah direset otomatis tiap hari

v5 — wajah DIKENAL manual + akurasi:
  - Foto wajah karyawan/pemilik ditaruh di folder enrolled/ (nama file
    = nama orang) lalu enroll_faces.bat menyimpannya ke known_faces.db
    (persisten, tidak direset harian). Mode customers juga otomatis
    membangun ulang dari folder itu saat start bila isinya berubah.
  - Wajah yang cocok dengan database dikenal TIDAK dihitung sebagai
    customer; berlabel "DIKENAL: <nama>", kemunculannya tetap tercatat
    di dashboard (bagian "Dikenal hari ini") supaya bisa diverifikasi.
  - Bisa juga menyimpan wajah langsung dari dashboard (tombol
    "Simpan dikenal" pada baris customer).
  - Akurasi: det_size wajah default naik 640 -> 960, embedding
    dirata-ratakan dari beberapa frame terbaik per orang (bukan satu
    frame), filter wajah terlalu kecil/buram/miring profil, dan foto
    enrollment dirata-ratakan per orang.

v6 — dashboard: performa komputer + kelola foto karyawan:
  - Panel performa di dashboard: FPS pemrosesan, latensi frame
    P50/P95, CPU %, RAM, dan GPU NVIDIA (utilisasi/VRAM/suhu lewat
    nvidia-smi; "tidak tersedia" bila tidak ada). Tanpa dependensi
    baru (stdlib saja, tanpa psutil).
  - Tambah/hapus foto wajah karyawan langsung dari dashboard web:
    upload foto + nama (divalidasi ada wajahnya sebelum disimpan ke
    enrolled/), daftar karyawan dengan thumbnail, hapus per foto /
    per karyawan. Perubahan langsung berlaku tanpa restart; hitungan
    customer dan catatan kemunculan hari ini tidak disentuh.
  - Dashboard hanya bind localhost (127.0.0.1) karena sekarang ada
    endpoint upload/hapus.

v7 — background hemat + multi-kamera:
  - Mode background (--background / menu launcher): tanpa jendela
    video, preview dashboard mati secara default (tidak ada encode
    JPEG sama sekali). Stream RTSP TETAP harus terhubung selama
    menghitung — frame harus didecode untuk dideteksi; yang dimatikan
    hanya tampilan. Profil hemat (--profile hemat): deteksi lebih
    jarang + resolusi lebih rendah, dengan trade-off orang yang lewat
    sangat cepat bisa terlewat.
  - Multi-kamera (--multi, dipakai JALANKAN-SEMUA.bat): satu proses
    supervisor memegang dashboard 8080, tiap kamera dijalankan worker
    proses terpisah (crash/reconnect satu stream tidak menjatuhkan
    kamera lain). Kamera ditambah/dihapus/dinyalakan dari dashboard;
    daftarnya di cameras.json lokal (berisi kredensial, tidak ikut
    zip, URL tidak pernah ditampilkan utuh). Database customer +
    wajah dikenal BERSAMA untuk semua kamera: orang yang sama di dua
    kamera outlet yang sama tidak dihitung dobel.

GPU (NVIDIA CUDA) — otomatis:
  - Jika PyTorch membaca GPU NVIDIA, deteksi tubuh jalan di GPU (device 0)
  - Wajah ikut ke GPU jika onnxruntime-gpu terpasang
  - Paksa CPU dengan --device cpu. Di GTX 1060 jangan pakai --half
    (FP16 di Pascal versi konsumen lambat; FP32 bawaan lebih cepat)

Tiga mode:
  1) visible   : jumlah orang yang TERLIHAT di frame saat ini (default)
  2) occupancy : hitung orang MASUK/KELUAR melewati garis virtual,
                 estimasi jumlah orang "di dalam" area = masuk - keluar.
  3) customers : identifikasi customer di pintu masuk (wajah + database
                 harian + dashboard web). Wajib InsightFace
                 (requirements-face.txt).

Contoh:
  python people_counter.py --url "rtsp://admin:pass@172.16.1.66:554/..."
  python people_counter.py --url "rtsp://..." --roi 0.1,0.15,0.9,1.0
  python people_counter.py --url "rtsp://..." --mode occupancy --line-pos 0.55
  python people_counter.py --url "rtsp://..." --mode customers \
      --roi 0.2,0.1,0.8,1.0
  (di Windows cukup klik run_customers.bat lalu isi --url seperti biasa)

Hasil:
  - Jendela live dengan kotak deteksi + label (kecuali --no-window)
  - Dashboard web mode customers: http://localhost:8080 (--port)
  - counts.csv : log berkala
  - customers.db + faces/<tanggal>/*.jpg : database customer (mode customers)
  - snapshots/ : snapshot beranotasi setiap jumlah berubah (jika --snapshot)

Tombol: q = keluar, s = simpan snapshot manual, r = reset counter (occupancy)
"""

import argparse
import csv
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Paksa RTSP lewat TCP (lebih stabil daripada UDP untuk CCTV) — harus di-set
# SEBELUM VideoCapture dibuka.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|max_delay;500000"
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Counter jumlah orang dari CCTV (RTSP)")
    p.add_argument(
        "--url",
        default=os.environ.get("CCTV_RTSP_URL", ""),
        help="URL RTSP kamera. Bisa juga dari environment variable CCTV_RTSP_URL.",
    )
    p.add_argument("--mode", choices=["visible", "occupancy", "customers"],
                   default="visible")
    p.add_argument("--model", default="yolov8s.pt",
                   help="Model YOLO. Default yolov8s.pt (akurat). yolov8n.pt = paling "
                        "ringan, yolov8m.pt = lebih akurat lagi tapi berat.")
    p.add_argument("--imgsz", type=int, default=960,
                   help="Resolusi deteksi. Default 960. Naikkan ke 1280 untuk orang "
                        "yang sangat kecil/jauh; turunkan ke 640 jika CPU berat.")
    p.add_argument("--conf", type=float, default=0.45,
                   help="Ambang confidence deteksi (0-1). Naikkan jika banyak salah deteksi.")
    p.add_argument("--roi", default="",
                   help='Batasi area hitung: "x1,y1,x2,y2" dalam fraksi 0-1, mis. '
                        '"0.1,0.2,0.9,1.0". Hanya orang yang titik kakinya di dalam '
                        "kotak ini yang dihitung. Di mode customers, ROI = ENTRY ZONE "
                        "(zona pintu tempat customer diidentifikasi).")
    p.add_argument("--faces", action="store_true",
                   help="Aktifkan deteksi wajah InsightFace (SCRFD) sebagai pelengkap "
                        "mode visible: wajah tanpa kotak tubuh ikut dihitung. Butuh "
                        "requirements-face.txt terpasang. (Mode customers selalu "
                        "memakai wajah, flag ini tidak perlu.)")
    p.add_argument("--face-model", default="buffalo_l",
                   help="Paket model InsightFace: buffalo_l (akurat, default) atau "
                        "buffalo_s (lebih ringan).")
    p.add_argument("--face-det-size", type=int, default=960,
                   help="Resolusi deteksi wajah. Default 960 (akurasi; di "
                        "GTX 1060 masih nyaman bersama YOLO 960 karena "
                        "deteksi diproses tiap 2 frame). Turunkan ke 640 "
                        "bila FPS drop; naikkan ke 1280 untuk wajah "
                        "sangat kecil/jauh (paling berat).")
    p.add_argument("--face-conf", type=float, default=0.5,
                   help="Ambang confidence deteksi wajah (0-1). Default 0.5.")
    p.add_argument("--device", default="auto",
                   help="Device pemrosesan: auto (GPU jika ada, default), cpu, "
                        "atau nomor GPU (0, 1, ...).")
    p.add_argument("--half", action="store_true",
                   help="Presisi FP16 di GPU (GPU modern saja; di GTX 1060 "
                        "justru lebih lambat — biarkan mati).")
    p.add_argument("--process-every", type=int, default=2,
                   help="Proses deteksi tiap N frame (hemat CPU). Default 2.")
    p.add_argument("--log-interval", type=float, default=5.0,
                   help="Tulis log CSV tiap N detik. Default 5.")
    p.add_argument("--csv", default="counts.csv", help="Nama file log CSV")
    p.add_argument("--snapshot", action="store_true",
                   help="Simpan snapshot beranotasi setiap jumlah berubah")
    p.add_argument("--no-window", action="store_true",
                   help="Tanpa jendela live (headless); hanya log + console")
    # Mode occupancy
    p.add_argument("--line-pos", type=float, default=0.5,
                   help="Posisi garis virtual, 0-1 dari atas (horizontal) / kiri (vertikal)")
    p.add_argument("--line-orientation", choices=["horizontal", "vertical"],
                   default="horizontal")
    p.add_argument("--invert", action="store_true",
                   help="Balik arah MASUK/KELUAR pada mode occupancy")
    # Mode customers
    p.add_argument("--face-threshold", type=float, default=0.5,
                   help="Ambang kemiripan wajah (cosine similarity 0-1) untuk "
                        "menganggap dua wajah orang yang sama. Default 0.5. "
                        "Naikkan (0.55-0.6) jika ada orang berbeda yang tertukar; "
                        "turunkan (0.45) jika orang yang sama sering terdaftar "
                        "dua kali.")
    p.add_argument("--face-min-size", type=int, default=50,
                   help="Lebar minimum wajah (piksel) agar dipakai untuk "
                        "identifikasi. Default 50 (di bawah ini embedding "
                        "ArcFace kurang bisa dipercaya).")
    p.add_argument("--face-max-pose", type=float, default=0.65,
                   help="Batas kemiringan wajah (offset hidung dari tengah "
                        "mata, dinormalkan jarak antar-mata). Frame yang "
                        "lebih miring dari ini (profil samping) tidak "
                        "dipakai untuk identifikasi. Default 0.65.")
    p.add_argument("--known-threshold", type=float, default=0.45,
                   help="Ambang kemiripan (cosine) untuk menganggap wajah "
                        "cocok dengan database wajah DIKENAL manual "
                        "(enrolled/ + dashboard) sehingga TIDAK dihitung "
                        "sebagai customer. Default 0.45, sedikit di bawah "
                        "--face-threshold karena embedding acuan hasil "
                        "rata-rata beberapa foto dan embedding live "
                        "rata-rata beberapa frame. Naikkan ke 0.5-0.55 "
                        "bila customer asli ikut terabaikan; turunkan ke "
                        "0.4 bila karyawan masih sering terhitung.")
    p.add_argument("--known-db", default="known_faces.db",
                   help="File database wajah dikenal (persisten). "
                        "Default known_faces.db")
    p.add_argument("--enrolled-dir", default="enrolled",
                   help="Folder foto wajah dikenal. Default enrolled/")
    p.add_argument("--no-known", action="store_true",
                   help="Matikan fitur wajah dikenal manual (semua orang "
                        "dihitung sebagai customer seperti v4).")
    p.add_argument("--id-window", type=float, default=5.0,
                   help="Berapa detik sistem mencoba menangkap wajah seseorang "
                        "di zona sebelum memutuskan. Default 5.")
    p.add_argument("--db", default="customers.db",
                   help="File database SQLite customer. Default customers.db")
    p.add_argument("--faces-dir", default="faces",
                   help="Folder foto wajah customer. Default faces/")
    p.add_argument("--port", type=int, default=8080,
                   help="Port dashboard web mode customers. Default 8080.")
    p.add_argument("--no-dashboard", action="store_true",
                   help="Matikan dashboard web (mode customers tetap jalan).")
    p.add_argument("--cam-name", default="Pintu Masuk",
                   help='Nama kamera di dashboard, mis. "Pintu Kaca Lobi".')
    # v7: background hemat + multi-kamera
    p.add_argument("--background", action="store_true",
                   help="Mode background hemat resource: tanpa jendela "
                        "video dan preview dashboard mati secara "
                        "default (tidak ada encode JPEG). Stream RTSP "
                        "tetap terhubung dan dihitung seperti biasa; "
                        "dashboard tetap bisa dibuka untuk angka, "
                        "performa, dan karyawan. Preview bisa "
                        "dinyalakan lagi dari dashboard.")
    p.add_argument("--profile", choices=["normal", "hemat"],
                   default="normal",
                   help="Profil resource. 'hemat': deteksi tiap 4 "
                        "frame, resolusi deteksi tubuh+wajah 640 "
                        "(kecuali diatur eksplisit). Lebih ringan, "
                        "tapi orang yang lewat sangat cepat / wajah "
                        "kecil lebih mungkin terlewat.")
    p.add_argument("--preview", dest="preview", action="store_true",
                   default=None,
                   help="Nyalakan preview MJPEG dashboard sejak start "
                        "(default: nyala, kecuali --background).")
    p.add_argument("--no-preview", dest="preview", action="store_false",
                   help="Matikan preview MJPEG dashboard sejak start: "
                        "tidak ada encode JPEG sama sekali sampai "
                        "dinyalakan dari dashboard.")
    p.add_argument("--multi", "--supervisor", dest="multi",
                   action="store_true",
                   help="Mode multi-kamera: proses ini jadi supervisor "
                        "(dashboard 8080 saja, tanpa model), tiap "
                        "kamera di cameras.json dijalankan sebagai "
                        "worker proses terpisah. Kamera pertama "
                        "diimpor otomatis dari config-kamera.txt lama.")
    p.add_argument("--cameras-file", default="cameras.json",
                   help="File daftar kamera multi (lokal, berisi "
                        "kredensial RTSP — jangan dibagikan). "
                        "Default cameras.json")
    p.add_argument("--config-kamera", default="config-kamera.txt",
                   help="File URL kamera lama untuk impor otomatis "
                        "sebagai kamera pertama. "
                        "Default config-kamera.txt")
    p.add_argument("--runtime-dir", default="runtime",
                   help="Folder state/preview/kontrol worker "
                        "multi-kamera. Default runtime/")
    p.add_argument("--worker-camera-id", default="",
                   help=argparse.SUPPRESS)  # internal: id worker multi
    return p.parse_args()


def _arg_given(*names):
    return any(a == n or a.startswith(n + "=")
               for a in sys.argv[1:] for n in names)


def apply_profile(args):
    """Terapkan --background / --profile hemat / preview default.

    Mengembalikan preview_enabled awal. Nilai eksplisit user untuk
    --process-every/--imgsz/--face-det-size tidak ditimpa profil hemat.
    """
    if args.background:
        args.no_window = True
    if args.profile == "hemat":
        if not _arg_given("--process-every"):
            args.process_every = max(args.process_every, 4)
        if not _arg_given("--imgsz"):
            args.imgsz = min(args.imgsz, 640)
        if not _arg_given("--face-det-size"):
            args.face_det_size = min(args.face_det_size, 640)
    if args.preview is None:
        preview_enabled = not args.background
    else:
        preview_enabled = bool(args.preview)
    return preview_enabled


def parse_roi(text, w, h):
    """'0.1,0.2,0.9,1.0' -> (px1, py1, px2, py2) atau None jika kosong."""
    if not text:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError:
        print('ERROR: format --roi harus "x1,y1,x2,y2", mis. "0.1,0.2,0.9,1.0"')
        sys.exit(2)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        print("ERROR: nilai --roi harus 0-1 dan x1<x2, y1<y2.")
        sys.exit(2)
    return (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))


def open_stream(url):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ambil frame terbaru, jangan menumpuk
    return cap


class CsvLogger:
    def __init__(self, path, mode):
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            if mode == "visible":
                self.w.writerow(["timestamp", "count_raw", "count_smooth"])
            elif mode == "customers":
                self.w.writerow(["timestamp", "customers_today", "in_zone",
                                 "known_seen_today"])
            else:
                self.w.writerow(["timestamp", "in", "out", "inside"])
            self.f.flush()

    def log_visible(self, raw, smooth):
        self.w.writerow([datetime.now().isoformat(timespec="seconds"), raw, smooth])
        self.f.flush()

    def log_occupancy(self, cin, cout):
        self.w.writerow([datetime.now().isoformat(timespec="seconds"),
                         cin, cout, max(0, cin - cout)])
        self.f.flush()

    def log_customers(self, total_today, in_zone, known_seen_today=0):
        self.w.writerow([datetime.now().isoformat(timespec="seconds"),
                         total_today, in_zone, known_seen_today])
        self.f.flush()

    def close(self):
        self.f.close()


class CustomerDB:
    """Database customer harian (SQLite).

    Satu baris per customer per hari: nomor urut, waktu pertama/terakhir
    terlihat, jumlah kunjungan (kedatangan terpisah), path foto wajah, dan
    embedding wajah (float32 mentah) untuk pencocokan di hari yang sama.
    """

    def __init__(self, path):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False,
                                    timeout=10.0)
        self.lock = threading.Lock()
        with self.lock:
            # WAL + busy_timeout: beberapa worker kamera (v7) menulis
            # database bersama ini dari proses terpisah.
            try:
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA busy_timeout=10000")
                self.conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass
        with self.lock, self.conn:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS customers (
                       day        TEXT NOT NULL,
                       cust_no    INTEGER NOT NULL,
                       first_seen TEXT NOT NULL,
                       last_seen  TEXT NOT NULL,
                       visits     INTEGER NOT NULL DEFAULT 1,
                       photo_path TEXT,
                       no_face    INTEGER NOT NULL DEFAULT 0,
                       embedding  BLOB,
                       PRIMARY KEY (day, cust_no)
                   )""")

            # v7: kamera asal pendaftaran / kamera terakhir terlihat.
            cols = {r[1] for r in self.conn.execute(
                "PRAGMA table_info(customers)")}
            if "camera" not in cols:
                self.conn.execute(
                    "ALTER TABLE customers ADD COLUMN camera TEXT")
            if "last_camera" not in cols:
                self.conn.execute(
                    "ALTER TABLE customers ADD COLUMN last_camera TEXT")

    @staticmethod
    def today():
        return datetime.now().strftime("%Y-%m-%d")

    def next_no(self, day):
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(cust_no), 0) + 1 FROM customers "
                "WHERE day = ?", (day,)).fetchone()
        return int(row[0])

    def total(self, day):
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM customers WHERE day = ?",
                (day,)).fetchone()
        return int(row[0])

    def total_camera(self, day, camera_id):
        """Customer hari ini yang pertama terdaftar lewat kamera ini.

        Database bersama semua kamera: total outlet = total(day);
        angka per kamera menunjukkan pintu masuk pertamanya.
        """
        if not camera_id:
            return self.total(day)
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM customers "
                "WHERE day = ? AND camera = ?",
                (day, camera_id)).fetchone()
        return int(row[0])

    def match(self, day, embedding, threshold):
        """Cari customer hari ini dengan wajah paling mirip.

        Mengembalikan (cust_no, similarity) atau None bila di bawah ambang.
        """
        if embedding is None:
            return None
        emb = np.asarray(embedding, dtype=np.float32).ravel()
        n = float(np.linalg.norm(emb))
        if n == 0:
            return None
        emb = emb / n
        with self.lock:
            rows = self.conn.execute(
                "SELECT cust_no, embedding FROM customers "
                "WHERE day = ? AND embedding IS NOT NULL", (day,)).fetchall()
        best_no, best_sim = None, -1.0
        for cust_no, blob in rows:
            other = np.frombuffer(blob, dtype=np.float32)
            if other.shape != emb.shape:
                continue
            sim = float(np.dot(emb, other))
            if sim > best_sim:
                best_no, best_sim = cust_no, sim
        if best_no is not None and best_sim >= threshold:
            return best_no, best_sim
        return None

    def register(self, day, cust_no, photo_path, embedding, no_face,
                 camera=None):
        now = datetime.now().strftime("%H:%M:%S")
        blob = None
        if embedding is not None:
            emb = np.asarray(embedding, dtype=np.float32).ravel()
            n = float(np.linalg.norm(emb))
            if n > 0:
                blob = (emb / n).tobytes()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO customers "
                "(day, cust_no, first_seen, last_seen, visits, photo_path, "
                " no_face, embedding, camera, last_camera) "
                "VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)",
                (day, cust_no, now, now, photo_path, int(no_face), blob,
                 camera, camera))

    def touch(self, day, cust_no, camera=None):
        """Catat kedatangan ulang customer yang sudah dikenal."""
        now = datetime.now().strftime("%H:%M:%S")
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE customers SET last_seen = ?, visits = visits + 1, "
                "last_camera = COALESCE(?, last_camera) "
                "WHERE day = ? AND cust_no = ?", (now, camera, day, cust_no))

    def list_day(self, day):
        with self.lock:
            rows = self.conn.execute(
                "SELECT cust_no, first_seen, last_seen, visits, photo_path, "
                "no_face, camera, last_camera FROM customers "
                "WHERE day = ? ORDER BY cust_no",
                (day,)).fetchall()
        return [
            {"no": r[0], "first_seen": r[1], "last_seen": r[2],
             "visits": r[3], "photo": r[4], "no_face": bool(r[5]),
             "camera": r[6], "last_camera": r[7]}
            for r in rows
        ]

    def get_embedding(self, day, cust_no):
        """Embedding tersimpan satu customer (untuk tombol dashboard
        'Simpan dikenal'), atau None."""
        with self.lock:
            row = self.conn.execute(
                "SELECT embedding FROM customers "
                "WHERE day = ? AND cust_no = ?",
                (day, cust_no)).fetchone()
        if row is None or row[0] is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32)

    def delete(self, day, cust_no):
        """Hapus satu customer hari ini (mis. ternyata karyawan yang
        baru disimpan sebagai wajah dikenal dari dashboard)."""
        with self.lock, self.conn:
            cur = self.conn.execute(
                "DELETE FROM customers WHERE day = ? AND cust_no = ?",
                (day, cust_no))
        return cur.rowcount > 0

    def close(self):
        with self.lock:
            self.conn.close()


MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # batas foto upload dashboard: 8 MB


def parse_multipart(body, content_type):
    """Parse multipart/form-data sederhana (stdlib saja, tanpa cgi).

    Mengembalikan {nama_field: {"filename": str|None, "data": bytes}}
    atau {} bila format tidak dikenali. Cukup untuk form upload foto
    dashboard (field teks nama + satu file foto).
    """
    fields = {}
    if not body or not content_type:
        return fields
    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[len("boundary="):].strip().strip('"')
    if not boundary:
        return fields
    delimiter = b"--" + boundary.encode("utf-8", "ignore")
    for chunk in body.split(delimiter):
        if not chunk or chunk in (b"--", b"--\r\n", b"\r\n"):
            continue
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        if chunk.endswith(b"--"):
            chunk = chunk[:-2]
            if chunk.endswith(b"\r\n"):
                chunk = chunk[:-2]
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = ""
        for line in head.decode("utf-8", "ignore").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disposition = line
        params = {}
        for piece in disposition.split(";")[1:]:
            piece = piece.strip()
            if "=" in piece:
                key, _, val = piece.partition("=")
                params[key.strip()] = val.strip().strip('"')
        name = params.get("name")
        if name:
            fields[name] = {"filename": params.get("filename"),
                            "data": data}
    return fields


def image_ext_from_magic(data):
    """Ekstensi gambar dari magic bytes (jpg/png/webp), atau None.

    Upload dashboard divalidasi dari isinya, bukan nama file, supaya
    file bukan gambar tidak bisa menyamar lewat ekstensi.
    """
    if not data:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Counter - __CAM_NAME__</title>
<style>
  body { margin:0; background:#0b0b0f; color:#eee; font-family:Segoe UI, Arial, sans-serif; }
  header { display:flex; align-items:center; gap:18px; padding:10px 18px; background:#14141c; border-bottom:1px solid #262633; flex-wrap:wrap; }
  .live { color:#ff5252; font-weight:700; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; background:#ff5252; margin-right:6px; }
  .cam { font-size:18px; font-weight:600; }
  .clock { color:#9a9ab0; }
  .counters { margin-left:auto; display:flex; gap:12px; }
  .counter { background:#1d1d29; border:1px solid #2e2e42; border-radius:8px; padding:6px 14px; text-align:center; }
  .counter b { font-size:20px; display:block; }
  .counter span { font-size:11px; color:#9a9ab0; text-transform:uppercase; letter-spacing:1px; }
  main { display:flex; gap:0; align-items:flex-start; }
  .view { flex:2; padding:14px; }
  .view img { width:100%; border-radius:10px; border:1px solid #262633; }
  aside { flex:1; min-width:300px; max-height:calc(100vh - 60px); overflow-y:auto; padding:14px 14px 14px 0; }
  h2 { font-size:14px; letter-spacing:1px; color:#c9c9da; margin:4px 0 10px; text-transform:uppercase; }
  .row { display:flex; gap:12px; align-items:center; background:#14141c; border:1px solid #262633; border-radius:10px; padding:8px 10px; margin-bottom:8px; }
  .row img { width:52px; height:52px; object-fit:cover; border-radius:8px; background:#222; }
  .row .nm { font-weight:700; font-size:16px; }
  .row .meta { color:#9a9ab0; font-size:12.5px; line-height:1.5; }
  .pill { margin-left:auto; font-size:11px; font-weight:700; padding:4px 9px; border-radius:99px; background:#123d22; color:#4ade80; white-space:nowrap; }
  .pill.again { background:#3d3412; color:#facc15; }
  .pill.noface { background:#3a3a48; color:#b9b9cc; }
  .pill.known { background:#12303d; color:#38bdf8; }
  .savebtn { margin-left:8px; font-size:11px; font-weight:700; padding:4px 9px; border-radius:99px; background:#1d1d29; color:#38bdf8; border:1px solid #2e4a5a; cursor:pointer; white-space:nowrap; }
  .savebtn:hover { background:#12303d; }
  .empty { color:#77778c; font-size:14px; padding:10px 2px; }
  .perf { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin:12px 0 4px; }
  .perf .card { background:#14141c; border:1px solid #262633; border-radius:10px; padding:10px 12px; }
  .perf .card b { font-size:19px; display:block; }
  .perf .card span { font-size:11px; color:#9a9ab0; text-transform:uppercase; letter-spacing:1px; }
  .perf .card small { color:#77778c; font-size:11.5px; }
  .upload { background:#14141c; border:1px solid #262633; border-radius:10px; padding:12px; margin-bottom:10px; }
  .upload input[type=text] { width:100%; box-sizing:border-box; background:#0b0b0f; color:#eee; border:1px solid #2e2e42; border-radius:8px; padding:8px 10px; margin-bottom:8px; font-size:14px; }
  .upload input[type=file] { width:100%; color:#c9c9da; font-size:13px; margin-bottom:8px; }
  .upload button { background:#12303d; color:#38bdf8; border:1px solid #2e4a5a; border-radius:8px; padding:8px 14px; font-weight:700; cursor:pointer; }
  .upload button:disabled { opacity:.5; cursor:wait; }
  #upload-msg { font-size:13px; margin-top:8px; line-height:1.5; }
  .thumbs { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }
  .thumb { position:relative; }
  .thumb img { width:52px; height:52px; object-fit:cover; border-radius:8px; background:#222; display:block; }
  .thumb button { position:absolute; top:-6px; right:-6px; width:20px; height:20px; border-radius:50%; border:1px solid #5a2e2e; background:#3d1212; color:#f87171; font-size:12px; line-height:1; cursor:pointer; padding:0; }
  .delbtn { margin-left:8px; font-size:11px; font-weight:700; padding:4px 9px; border-radius:99px; background:#1d1d29; color:#f87171; border:1px solid #5a2e2e; cursor:pointer; white-space:nowrap; }
  footer { padding:8px 18px; color:#77778c; font-size:12.5px; border-top:1px solid #262633; }
  .camctl { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .camctl button, .cambtn { background:#1d1d29; color:#c9c9da; border:1px solid #2e2e42; border-radius:8px; padding:7px 12px; font-weight:700; cursor:pointer; font-size:13px; }
  .camctl button.on { background:#12303d; color:#38bdf8; border-color:#2e4a5a; }
  .preview-off { border:1px dashed #2e2e42; border-radius:10px; padding:34px 18px; text-align:center; color:#9a9ab0; line-height:1.6; }
  .camrow { display:flex; gap:10px; align-items:center; background:#14141c; border:1px solid #262633; border-radius:10px; padding:9px 11px; margin-bottom:8px; flex-wrap:wrap; }
  .camrow.sel { border-color:#2e4a5a; }
  .camrow .nm { font-weight:700; }
  .camrow .meta { color:#9a9ab0; font-size:12.5px; line-height:1.5; }
  .warn { color:#facc15; font-size:12.5px; line-height:1.55; margin-top:8px; }
  .upload input[type=password] { width:100%; box-sizing:border-box; background:#0b0b0f; color:#eee; border:1px solid #2e2e42; border-radius:8px; padding:8px 10px; margin-bottom:8px; font-size:14px; }
</style></head>
<body>
<header>
  <span class="live"><span class="dot"></span>LIVE</span>
  <span class="cam">__CAM_NAME__</span>
  <span class="clock" id="clock"></span>
  <div class="counters">
    <div class="counter"><b id="c-total">0</b><span>Customer hari ini</span></div>
    <div class="counter"><b id="c-known">0</b><span>Dikenal (tidak dihitung)</span></div>
    <div class="counter"><b id="c-zone">0</b><span>Di zona pintu</span></div>
  </div>
</header>
<main>
  <div class="view">
    <div class="camctl">
      <button id="preview-btn" onclick="togglePreview()">Preview: …</button>
      <span class="meta" id="preview-note" style="color:#9a9ab0;font-size:12.5px"></span>
    </div>
    <img id="preview-img" alt="stream" style="display:none">
    <div class="preview-off" id="preview-off">Preview mati (mode background hemat) — tidak ada encode JPEG.<br>Penghitungan tetap jalan; nyalakan preview hanya saat perlu melihat gambar.</div>
    <h2 style="margin-top:16px">Kamera (<span id="c-cams">1</span>)</h2>
    <div id="camera-list"><div class="empty">Memuat kamera…</div></div>
    <div class="upload">
      <input type="text" id="cam-name" placeholder="Nama kamera, mis. Pintu Belakang" maxlength="60">
      <input type="password" id="cam-url" placeholder="URL RTSP kamera (rtsp://user:pass@IP:554/…)" autocomplete="off">
      <input type="text" id="cam-roi" placeholder="Zona pintu (opsional) x1,y1,x2,y2 — kosong = seluruh frame" maxlength="40">
      <button id="cam-add-btn" onclick="addCamera()">Tambah kamera</button>
      <div id="camera-msg">URL disimpan hanya di cameras.json di PC ini dan tidak pernah ditampilkan utuh di dashboard. Kamera baru langsung dijalankan sebagai worker terpisah.</div>
      <div class="warn">Setiap kamera tambahan menambah beban GPU/CPU (model tubuh + wajah per kamera). Di GTX 1060 realistisnya hanya sedikit kamera, apalagi di resolusi/FPS normal — pakai sub stream dan profil hemat untuk kamera tambahan, pantau panel performa di bawah.</div>
    </div>
    <h2 style="margin-top:14px">Performa komputer</h2>
    <div class="perf">
      <div class="card"><b id="p-fps">-</b><span>FPS pemrosesan</span><br><small id="p-fps-sub"></small></div>
      <div class="card"><b id="p-lat">-</b><span>Latensi frame</span><br><small>P50 / P95</small></div>
      <div class="card"><b id="p-cpu">-</b><span>CPU</span></div>
      <div class="card"><b id="p-ram">-</b><span>RAM</span><br><small id="p-ram-sub"></small></div>
      <div class="card"><b id="p-gpu">-</b><span>GPU</span><br><small id="p-gpu-sub"></small></div>
      <div class="card"><b id="p-vram">-</b><span>VRAM</span><br><small id="p-vram-sub"></small></div>
    </div>
  </div>
  <aside>
    <h2>Karyawan dikenal — tidak dihitung</h2>
    <div class="upload">
      <input type="text" id="up-name" placeholder="Nama karyawan, mis. Budi" maxlength="60">
      <input type="file" id="up-photo" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp">
      <button id="up-btn" onclick="uploadPhoto()">Tambah foto wajah</button>
      <div id="upload-msg">Foto wajah menghadap kamera, terang, satu wajah. Upload 3-5 foto per orang (satu per satu) supaya akurat. Langsung berlaku tanpa restart.</div>
    </div>
    <div id="known-people"><div class="empty">Belum ada karyawan dikenal</div></div>
    <h2>Dikenal hari ini — tidak dihitung (<span id="c-known2">0</span>)</h2>
    <div id="known-list"><div class="empty">Belum ada wajah dikenal lewat</div></div>
    <h2 style="margin-top:18px">Customer terdaftar (<span id="c-total2">0</span>)</h2>
    <div id="list"><div class="empty">Belum ada customer terdaftar</div></div>
  </aside>
</main>
<footer>Anti-duplikat: 1 wajah = 1 customer per hari (ambang kemiripan __THRESHOLD__) &middot; wajah dikenal manual (folder enrolled/) tidak dihitung &middot; <span id="fps"></span></footer>
<script>
function arg(s) { return "decodeURIComponent('" + encodeURIComponent(s).replace(/'/g, '%27') + "')"; }
function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function fmtMb(mb) { return mb == null ? '-' : (mb >= 1024 ? (mb/1024).toFixed(1) + ' GB' : Math.round(mb) + ' MB'); }
async function uploadPhoto() {
  const name = document.getElementById('up-name').value.trim();
  const file = document.getElementById('up-photo').files[0];
  const msg = document.getElementById('upload-msg');
  const btn = document.getElementById('up-btn');
  if (!name) { msg.textContent = 'Isi nama karyawan dulu.'; return; }
  if (!file) { msg.textContent = 'Pilih file foto dulu.'; return; }
  const fd = new FormData(); fd.append('name', name); fd.append('photo', file);
  btn.disabled = true; msg.textContent = 'Memeriksa wajah di foto...';
  try {
    const r = await fetch('/api/known/upload', {method:'POST', body: fd});
    const d = await r.json();
    msg.textContent = d.ok ? ('Tersimpan: ' + d.file + ' — ' + d.name + ' sekarang punya ' + d.n_photos + ' foto dan langsung dikenali tanpa restart.')
                           : ('Gagal: ' + (d.error || 'tidak diketahui'));
    if (d.ok) document.getElementById('up-photo').value = '';
  } catch (e) { msg.textContent = 'Gagal: tidak bisa menghubungi server dashboard.'; }
  btn.disabled = false; refresh();
}
async function deletePhoto(path, name) {
  if (!confirm('Hapus foto ini dari karyawan ' + name + '?\\nOrang itu tetap dikenal dari foto lainnya (kalau masih ada).')) return;
  const r = await fetch('/api/known/photo/delete', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({path: path})});
  const d = await r.json();
  if (!d.ok) alert('Gagal menghapus: ' + (d.error || 'tidak diketahui'));
  refresh();
}
async function deletePerson(name) {
  if (!confirm('Hapus ' + name + ' dari daftar karyawan dikenal?\\nSemua fotonya dihapus dan ia akan dihitung sebagai customer lagi mulai frame berikutnya. Hitungan hari ini yang sudah tercatat tidak berubah.')) return;
  const r = await fetch('/api/known/person/delete', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({name: name})});
  const d = await r.json();
  if (!d.ok) alert('Gagal menghapus: ' + (d.error || 'tidak diketahui'));
  refresh();
}
function renderPerf(p, streamFps) {
  p = p || {};
  document.getElementById('p-fps').textContent = p.process_fps != null ? p.process_fps.toFixed(1) : '-';
  document.getElementById('p-fps-sub').textContent = streamFps ? ('stream ' + streamFps.toFixed(1) + ' FPS') : '';
  document.getElementById('p-lat').textContent = p.latency_p50_ms != null
    ? (Math.round(p.latency_p50_ms) + ' / ' + Math.round(p.latency_p95_ms) + ' ms') : '-';
  document.getElementById('p-cpu').textContent = p.cpu_percent != null ? Math.round(p.cpu_percent) + '%' : 'tidak tersedia';
  document.getElementById('p-ram').textContent = p.ram_used_mb != null ? fmtMb(p.ram_used_mb) : 'tidak tersedia';
  document.getElementById('p-ram-sub').textContent = p.ram_total_mb != null ? ('dari ' + fmtMb(p.ram_total_mb)) : '';
  const g = p.gpu;
  document.getElementById('p-gpu').textContent = g && g.util_percent != null ? Math.round(g.util_percent) + '%' : 'tidak tersedia';
  document.getElementById('p-gpu-sub').textContent = g ? (g.name + (g.temp_c != null ? ' · ' + Math.round(g.temp_c) + '°C' : '')) : 'nvidia-smi tidak terbaca';
  document.getElementById('p-vram').textContent = g && g.vram_used_mb != null ? fmtMb(g.vram_used_mb) : 'tidak tersedia';
  document.getElementById('p-vram-sub').textContent = g && g.vram_total_mb != null ? ('dari ' + fmtMb(g.vram_total_mb)) : '';
}
function renderKnownPeople(people, photos) {
  const el = document.getElementById('known-people');
  const byName = {};
  (photos || []).forEach(ph => { (byName[ph.name] = byName[ph.name] || []).push(ph); });
  const names = new Set([...(people || []).map(p => p.name), ...Object.keys(byName)]);
  if (!names.size) { el.innerHTML = '<div class="empty">Belum ada karyawan dikenal — tambah lewat form di atas.</div>'; return; }
  el.innerHTML = [...names].sort().map(name => {
    const person = (people || []).find(p => p.name === name);
    const ph = byName[name] || [];
    const meta = person ? (person.n_photos + ' foto terpakai' + (person.source === 'dashboard' && !ph.length ? ' · dari tangkapan kamera' : ''))
                        : 'foto belum terbaca wajahnya';
    const thumbs = ph.length ? '<div class="thumbs">' + ph.map(x =>
      '<span class="thumb"><img src="/enrolled/' + x.path.split('/').map(encodeURIComponent).join('/') + '" title="' + esc(x.file) + '">' +
      '<button title="Hapus foto ini" onclick="deletePhoto(' + arg(x.path) + ',' + arg(name) + ')">×</button></span>').join('') + '</div>' : '';
    return '<div class="row"><div style="flex:1"><div class="nm">' + esc(name) + '</div>' +
      '<div class="meta">' + esc(meta) + '</div>' + thumbs + '</div>' +
      '<button class="delbtn" onclick="deletePerson(' + arg(name) + ')">Hapus karyawan</button></div>';
  }).join('');
}
async function saveKnown(no) {
  const name = prompt('Simpan Customer ' + no + ' sebagai wajah dikenal (tidak dihitung lagi ke depan).\\nNama orangnya siapa?');
  if (!name) return;
  const r = await fetch('/api/known/enroll', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({cust_no: no, name: name})});
  const d = await r.json();
  alert(d.ok ? ('Tersimpan: ' + d.name + ' sekarang wajah dikenal dan dihapus dari hitungan customer hari ini.')
             : ('Gagal: ' + (d.error || 'tidak diketahui')));
  refresh();
}
let selectedCam = null;
let lastPreviewOn = null;
let lastStreamCam = null;
async function togglePreview() {
  const on = !(lastPreviewOn === true);
  await fetch('/api/preview', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({enabled: on, camera_id: selectedCam})});
  refresh();
}
async function addCamera() {
  const name = document.getElementById('cam-name').value.trim();
  const url = document.getElementById('cam-url').value.trim();
  const roi = document.getElementById('cam-roi').value.trim();
  const msg = document.getElementById('camera-msg');
  const btn = document.getElementById('cam-add-btn');
  if (!name) { msg.textContent = 'Isi nama kamera dulu.'; return; }
  if (!url) { msg.textContent = 'Isi URL RTSP kamera dulu.'; return; }
  btn.disabled = true; msg.textContent = 'Menambah kamera…';
  try {
    const r = await fetch('/api/cameras/add', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({name: name, url: url, roi: roi})});
    const d = await r.json();
    msg.textContent = d.ok ? d.message : ('Gagal: ' + (d.error || 'tidak diketahui'));
    if (d.ok) { document.getElementById('cam-url').value = ''; document.getElementById('cam-name').value = ''; document.getElementById('cam-roi').value = ''; }
  } catch (e) { msg.textContent = 'Gagal: tidak bisa menghubungi server dashboard.'; }
  btn.disabled = false; refresh();
}
async function toggleCamera(id, enabled, name) {
  if (!enabled && !confirm('Matikan kamera ' + name + '? Penghitungan kamera itu berhenti sampai dinyalakan lagi.')) return;
  const r = await fetch('/api/cameras/toggle', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({id: id, enabled: enabled})});
  const d = await r.json();
  if (!d.ok) alert('Gagal: ' + (d.error || 'tidak diketahui'));
  refresh();
}
async function deleteCamera(id, name) {
  if (!confirm('Hapus kamera ' + name + ' dari daftar?\\nWorker-nya dihentikan dan URL-nya dihapus dari cameras.json. Hitungan yang sudah tercatat tidak berubah.')) return;
  const r = await fetch('/api/cameras/delete', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({id: id})});
  const d = await r.json();
  if (!d.ok) alert('Gagal menghapus: ' + (d.error || 'tidak diketahui'));
  if (selectedCam === id) selectedCam = null;
  refresh();
}
function selectCamera(id) { selectedCam = id; lastStreamCam = null; refresh(); }
function renderCameras(cams) {
  cams = cams || [];
  document.getElementById('c-cams').textContent = cams.length;
  if (!selectedCam || !cams.some(c => c.id === selectedCam)) {
    const first = cams.find(c => c.enabled) || cams[0];
    selectedCam = first ? first.id : null;
  }
  const el = document.getElementById('camera-list');
  if (!cams.length) { el.innerHTML = '<div class="empty">Belum ada kamera — tambah lewat form di bawah.</div>'; return null; }
  el.innerHTML = cams.map(c => {
    const p = c.perf || {};
    const perf = p.process_fps != null ? (' · ' + p.process_fps.toFixed(1) + ' FPS proses' +
      (p.latency_p95_ms != null ? ' · P95 ' + Math.round(p.latency_p95_ms) + ' ms' : '')) : '';
    const pillCls = c.status === 'terhubung' ? 'pill' : (c.status === 'nonaktif' ? 'pill noface' : 'pill again');
    return '<div class="camrow' + (c.id === selectedCam ? ' sel' : '') + '">' +
      '<div style="flex:1;min-width:180px"><div class="nm">' + esc(c.name) + '</div>' +
      '<div class="meta">' + esc(c.url_masked || '') + '<br>' + esc(c.status_text || c.status || '') +
      ' · di zona: ' + (c.in_zone || 0) + ' · customer dari kamera ini hari ini: ' + (c.customers_today_camera || 0) + perf + '</div></div>' +
      '<span class="' + pillCls + '">' + esc((c.status || '').toUpperCase()) + '</span>' +
      '<button class="cambtn" onclick="selectCamera(' + arg(c.id) + ')">Lihat</button>' +
      '<button class="cambtn" onclick="toggleCamera(' + arg(c.id) + ',' + (!c.enabled) + ',' + arg(c.name) + ')">' + (c.enabled ? 'Matikan' : 'Nyalakan') + '</button>' +
      '<button class="delbtn" onclick="deleteCamera(' + arg(c.id) + ',' + arg(c.name) + ')">Hapus</button></div>';
  }).join('');
  return cams.find(c => c.id === selectedCam) || null;
}
function renderPreview(on, cam) {
  lastPreviewOn = !!on;
  const btn = document.getElementById('preview-btn');
  btn.textContent = on ? 'Preview: NYALA (klik untuk hemat)' : 'Preview: MATI — hemat (klik untuk nyalakan)';
  btn.className = on ? 'on' : '';
  document.getElementById('preview-note').textContent = on
    ? ('Menampilkan ' + (cam ? cam.name : 'kamera') + '. Encode JPEG jalan hanya untuk preview ini.')
    : 'Tidak ada encode JPEG. Stream tetap terhubung dan dihitung di background.';
  const img = document.getElementById('preview-img');
  const off = document.getElementById('preview-off');
  if (on && cam) {
    off.style.display = 'none'; img.style.display = '';
    if (lastStreamCam !== cam.id) {
      lastStreamCam = cam.id;
      img.src = '/stream.mjpg?cam=' + encodeURIComponent(cam.id);
    }
  } else {
    img.style.display = 'none'; img.removeAttribute('src');
    lastStreamCam = null; off.style.display = '';
  }
}
async function refresh() {
  try {
    const r = await fetch('/api/customers'); const d = await r.json();
    document.getElementById('clock').textContent = d.now;
    document.getElementById('c-total').textContent = d.total;
    document.getElementById('c-total2').textContent = d.total;
    document.getElementById('c-known').textContent = (d.known_seen || []).length;
    document.getElementById('c-known2').textContent = (d.known_seen || []).length;
    const selCam = renderCameras(d.cameras);
    renderPreview(selCam ? selCam.preview_enabled : d.preview_enabled, selCam);
    document.getElementById('c-zone').textContent = selCam ? (selCam.in_zone || 0) : d.in_zone;
    document.getElementById('fps').textContent = d.fps ? (d.fps.toFixed(1) + ' FPS') : '';
    renderPerf(d.perf, d.fps);
    renderKnownPeople(d.known_people, d.known_photos);
    const klist = document.getElementById('known-list');
    if (!(d.known_seen || []).length) {
      klist.innerHTML = '<div class="empty">Belum ada wajah dikenal lewat' +
        ((d.known_people || []).length ? ' (tersimpan: ' + d.known_people.map(p => esc(p.name)).join(', ') + ')' : ' — tambah foto karyawan lewat form di atas') + '</div>';
    } else {
      klist.innerHTML = d.known_seen.slice().reverse().map(k =>
        '<div class="row"><div><div class="nm">' + esc(k.name) + '</div>' +
        '<div class="meta">Pertama ' + k.first_seen + ' &middot; terakhir ' + k.last_seen +
        ' &middot; lewat ' + k.sightings + 'x</div></div>' +
        '<span class="pill known">DIKENAL</span></div>').join('');
    }
    const list = document.getElementById('list');
    if (!d.customers.length) { list.innerHTML = '<div class="empty">Belum ada customer terdaftar</div>'; return; }
    list.innerHTML = d.customers.slice().reverse().map(c => {
      const pill = c.no_face ? '<span class="pill noface">TANPA WAJAH</span>'
        : (c.visits > 1 ? '<span class="pill again">DATANG LAGI</span>' : '<span class="pill">BARU</span>');
      const img = c.photo ? '<img src="/' + c.photo + '">' : '<img>';
      const visits = c.visits > 1 ? ' &middot; kunjungan ke-' + c.visits : '';
      const btn = c.no_face ? '' : '<button class="savebtn" onclick="saveKnown(' + c.no + ')">Simpan dikenal</button>';
      return '<div class="row">' + img + '<div><div class="nm">Customer ' + c.no + '</div>' +
        '<div class="meta">Masuk ' + c.first_seen + visits + '<br>Terakhir ' + c.last_seen + '</div></div>' + pill + btn + '</div>';
    }).join('');
  } catch (e) { /* server sibuk, coba lagi siklus berikut */ }
}
setInterval(refresh, 2000); refresh();
</script>
</body></html>"""


class Dashboard:
    """Dashboard web sederhana (stdlib saja): stream MJPEG + daftar
    customer + panel performa + kelola foto karyawan dikenal (v6).

    Hanya bind localhost: endpoint upload/hapus tidak punya login,
    jadi tidak boleh diekspos ke jaringan lain.
    """

    def __init__(self, db, faces_dir, cam_name, threshold, state,
                 known_db=None, enrolled_dir="enrolled", face_app=None,
                 face_lock=None, perf_tracker=None, camera_store=None,
                 supervisor=None, preview_enabled=True,
                 face_app_loader=None):
        self.db = db
        self.known_db = known_db
        self.faces_dir = os.path.abspath(faces_dir)
        self.enrolled_dir = os.path.abspath(enrolled_dir)
        self.face_app = face_app
        # Lock yang sama dengan loop utama untuk face_app.get():
        # upload/hapus dari thread dashboard tidak boleh balapan
        # dengan deteksi wajah live.
        self.face_lock = face_lock or threading.Lock()
        self.enroll_lock = threading.Lock()  # serialisasi upload/hapus
        self._face_load_lock = threading.Lock()
        self.perf_tracker = perf_tracker
        self._system_monitor = None
        self.cam_name = cam_name
        self.threshold = threshold
        # v7 multi-kamera: store daftar kamera + supervisor worker.
        # supervisor=None pada mode satu kamera manual: CRUD kamera
        # tetap tersimpan, berlaku saat jalan lewat --multi/launcher.
        self.camera_store = camera_store
        self.supervisor = supervisor
        self.face_app_loader = face_app_loader
        self.state = state  # dict bersama: jpeg, in_zone, fps, preview_enabled
        self.state.setdefault("preview_enabled", bool(preview_enabled))
        self.lock = threading.Lock()
        self.httpd = None

    def _ensure_face_app(self):
        """Detektor wajah dashboard; di supervisor dimuat malas (CPU)
        hanya saat upload/hapus foto, supaya supervisor tidak memakan
        VRAM GPU yang dibutuhkan worker kamera."""
        if self.face_app is None and self.face_app_loader is not None:
            with self._face_load_lock:
                if self.face_app is None:
                    self.face_app = self.face_app_loader()
        return self.face_app

    def _known_photos(self):
        if self.known_db is None:
            return []
        try:
            from known_faces import list_enrolled_photos
            return list_enrolled_photos(self.enrolled_dir)
        except Exception:
            return []

    def perf_snapshot(self):
        """Performa komputer untuk panel dashboard (tidak pernah
        melempar error; bagian yang tidak tersedia jadi None)."""
        data = {}
        try:
            if self.perf_tracker is not None:
                data.update(self.perf_tracker.snapshot())
            if self._system_monitor is None:
                from perf_stats import SystemMonitor
                self._system_monitor = SystemMonitor()
            data.update(self._system_monitor.sample())
        except Exception:
            pass
        return data

    # --- kelola foto karyawan dikenal (v6) ---
    def handle_upload_photo(self, raw_name, data):
        """Upload satu foto karyawan. Mengembalikan (kode, dict).

        Wajah divalidasi DULU dari bytes-nya; foto tanpa wajah tidak
        disimpan sama sekali. Foto valid disimpan ke enrolled/ dengan
        penamaan v5 lalu entri orang itu dibangun ulang, jadi langsung
        dikenali frame berikutnya tanpa restart.
        """
        from known_faces import (next_enrolled_filename,
                                 sanitize_person_name)
        if self.known_db is None:
            return 400, {"ok": False,
                         "error": "fitur wajah dikenal mati (--no-known)"}
        if self._ensure_face_app() is None:
            return 400, {"ok": False,
                         "error": "detektor wajah tidak tersedia"}
        name = sanitize_person_name(raw_name)
        if not name:
            return 400, {"ok": False,
                         "error": "nama karyawan kosong / tidak valid"}
        if not data:
            return 400, {"ok": False, "error": "file foto kosong"}
        if len(data) > MAX_UPLOAD_BYTES:
            return 413, {"ok": False,
                         "error": "foto terlalu besar (maks 8 MB)"}
        ext = image_ext_from_magic(data)
        if ext is None:
            return 400, {"ok": False,
                         "error": "file bukan gambar JPG/PNG/WebP"}
        from enroll_faces import (embedding_from_image_bytes,
                                  rebuild_person_from_enrolled)
        with self.face_lock:
            emb, info = embedding_from_image_bytes(self.face_app, data)
        if emb is None:
            return 400, {"ok": False,
                         "error": f"foto ditolak: {info}. Pakai foto "
                                  f"wajah menghadap kamera, terang, "
                                  f"satu wajah."}
        with self.enroll_lock:
            os.makedirs(self.enrolled_dir, exist_ok=True)
            filename = next_enrolled_filename(self.enrolled_dir,
                                              name, ext)
            full = os.path.join(self.enrolled_dir, filename)
            tmp = full + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, full)
            with self.face_lock:
                n_photos = rebuild_person_from_enrolled(
                    self.face_app, self.enrolled_dir, self.known_db,
                    name)
            if n_photos == 0:
                # Seharusnya tidak terjadi (wajah sudah terdeteksi),
                # tapi jangan tinggalkan foto yang tidak terpakai.
                try:
                    os.remove(full)
                except OSError:
                    pass
                return 400, {"ok": False,
                             "error": "wajah gagal diproses, foto "
                                      "tidak disimpan"}
        print(f"[{datetime.now():%H:%M:%S}] Dashboard: foto karyawan "
              f"'{name}' ditambah ({filename}, {info}); sekarang "
              f"{n_photos} foto, langsung dikenali.")
        return 200, {"ok": True, "name": name, "file": filename,
                     "n_photos": n_photos, "info": info}

    def handle_delete_photo(self, relpath):
        """Hapus satu foto karyawan + bangun ulang entrinya."""
        from known_faces import delete_enrolled_photo
        if self.known_db is None:
            return 400, {"ok": False,
                         "error": "fitur wajah dikenal mati (--no-known)"}
        with self.enroll_lock:
            result = delete_enrolled_photo(self.enrolled_dir, relpath)
            if result is None:
                return 404, {"ok": False,
                             "error": "foto tidak ditemukan / "
                                      "path tidak valid"}
            name, remaining = result
            n_photos = self._rebuild_person(name)
        print(f"[{datetime.now():%H:%M:%S}] Dashboard: foto "
              f"'{relpath}' dihapus; '{name}' tersisa {remaining} "
              f"foto ({n_photos} terpakai).")
        return 200, {"ok": True, "name": name, "remaining": remaining,
                     "n_photos": n_photos}

    def handle_delete_person(self, raw_name):
        """Hapus karyawan: semua fotonya + entri database dikenal.

        Hitungan customer hari ini dan catatan kemunculan yang sudah
        tercatat TIDAK dihapus.
        """
        from known_faces import (delete_enrolled_person,
                                 sanitize_person_name)
        if self.known_db is None:
            return 400, {"ok": False,
                         "error": "fitur wajah dikenal mati (--no-known)"}
        name = sanitize_person_name(raw_name)
        if not name:
            return 400, {"ok": False, "error": "nama tidak valid"}
        with self.enroll_lock:
            removed_files = delete_enrolled_person(self.enrolled_dir,
                                                   name)
            removed_db = self.known_db.remove(name)
            from known_faces import enrolled_fingerprint
            self.known_db.set_meta(
                "enrolled_fingerprint",
                enrolled_fingerprint(self.enrolled_dir))
        if not removed_files and not removed_db:
            return 404, {"ok": False,
                         "error": f"'{name}' tidak ditemukan"}
        print(f"[{datetime.now():%H:%M:%S}] Dashboard: karyawan "
              f"'{name}' dihapus ({removed_files} foto); mulai frame "
              f"berikutnya dihitung sebagai customer lagi.")
        return 200, {"ok": True, "name": name,
                     "removed_files": removed_files}

    def _rebuild_person(self, name):
        if self._ensure_face_app() is None:
            # Tanpa detektor wajah entri lama tidak bisa dibangun
            # ulang; hapus saja supaya foto yang sudah dihapus tidak
            # terus dikenali dari embedding lama.
            self.known_db.remove(name)
            return 0
        from enroll_faces import rebuild_person_from_enrolled
        with self.face_lock:
            return rebuild_person_from_enrolled(
                self.face_app, self.enrolled_dir, self.known_db, name)

    @property
    def preview_enabled(self):
        return bool(self.state.get("preview_enabled", True))

    def set_preview(self, enabled, camera_id=None):
        """Nyalakan/matikan preview. Saat mati TIDAK ada encode JPEG
        sama sekali (penghematan nyata mode background)."""
        enabled = bool(enabled)
        if self.supervisor is not None:
            return self.supervisor.set_preview(enabled, camera_id)
        self.state["preview_enabled"] = enabled
        if not enabled:
            with self.lock:
                self.state["jpeg"] = None
        return {"ok": True, "preview_enabled": enabled}

    def push_frame(self, frame):
        """Encode frame untuk preview dashboard. Mengembalikan False
        tanpa encode apa pun bila preview mati."""
        if not self.preview_enabled:
            return False
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            with self.lock:
                self.state["jpeg"] = buf.tobytes()
            return True
        return False

    # --- kelola kamera (v7) ---
    def cameras_snapshot(self):
        if self.supervisor is not None:
            return self.supervisor.cameras_snapshot()
        if self.camera_store is not None:
            day = CustomerDB.today()
            out = []
            for cam in self.camera_store.list(masked=True):
                cam = dict(cam)
                current = cam["id"] == self.state.get("camera_id")
                cam.update({
                    "status": "terhubung" if current else "tersimpan",
                    "status_text": ("Terhubung (mode satu kamera)"
                                    if current else
                                    "Tersimpan — jalan lewat launcher/"
                                    "--multi"),
                    "in_zone": (self.state.get("in_zone", 0)
                                if current else 0),
                    "fps": self.state.get("fps", 0.0) if current else 0.0,
                    "perf": {},
                    "preview_enabled": self.preview_enabled,
                    "customers_today_camera":
                        self.db.total_camera(day, cam["id"]),
                })
                out.append(cam)
            return out
        return [{"id": "kamera-1", "name": self.cam_name,
                 "enabled": True, "roi": "", "url_masked": "",
                 "status": "terhubung", "status_text": "Terhubung",
                 "in_zone": self.state.get("in_zone", 0),
                 "fps": self.state.get("fps", 0.0), "perf": {},
                 "preview_enabled": self.preview_enabled,
                 "customers_today_camera":
                     self.db.total(CustomerDB.today())}]

    def handle_camera_add(self, name, url, roi=""):
        if self.camera_store is None:
            return 400, {"ok": False, "error": "daftar kamera tidak "
                                               "tersedia di mode ini"}
        cam, err = self.camera_store.add(name, url, enabled=True, roi=roi)
        if err:
            return 400, {"ok": False, "error": err}
        note = ""
        if self.supervisor is not None:
            self.supervisor.sync_workers()
            note = " Worker kamera langsung dijalankan."
        else:
            note = (" Berlaku saat program dijalankan lewat "
                    "JALANKAN-SEMUA.bat / --multi.")
        print(f"[{datetime.now():%H:%M:%S}] Dashboard: kamera "
              f"'{cam['name']}' ditambah ({cam['url_masked']}).")
        return 200, {"ok": True, "camera": cam,
                     "message": f"Kamera {cam['name']} ditambah." + note}

    def handle_camera_delete(self, camera_id):
        if self.camera_store is None:
            return 400, {"ok": False, "error": "daftar kamera tidak "
                                               "tersedia di mode ini"}
        cam = self.camera_store.get(camera_id, masked=True)
        if cam is None:
            return 404, {"ok": False, "error": "kamera tidak ditemukan"}
        if self.supervisor is not None:
            self.supervisor.stop_worker(camera_id)
        self.camera_store.remove(camera_id)
        print(f"[{datetime.now():%H:%M:%S}] Dashboard: kamera "
              f"'{cam['name']}' dihapus.")
        return 200, {"ok": True, "camera": cam,
                     "message": f"Kamera {cam['name']} dihapus. "
                                f"Hitungan yang sudah tercatat tidak "
                                f"berubah."}

    def handle_camera_toggle(self, camera_id, enabled):
        if self.camera_store is None:
            return 400, {"ok": False, "error": "daftar kamera tidak "
                                               "tersedia di mode ini"}
        cam = self.camera_store.get(camera_id, masked=True)
        if cam is None:
            return 404, {"ok": False, "error": "kamera tidak ditemukan"}
        self.camera_store.set_enabled(camera_id, bool(enabled))
        if self.supervisor is not None:
            if enabled:
                self.supervisor.sync_workers()
            else:
                self.supervisor.stop_worker(camera_id)
        cam = self.camera_store.get(camera_id, masked=True)
        return 200, {"ok": True, "camera": cam,
                     "message": f"Kamera {cam['name']} "
                                f"{'dinyalakan' if enabled else 'dimatikan'}."}

    def start(self, port):
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # senyapkan log HTTP
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)
                if path == "/":
                    html = (DASHBOARD_HTML
                            .replace("__CAM_NAME__", dash.cam_name)
                            .replace("__THRESHOLD__", f"{dash.threshold:.2f}"))
                    self._send(200, "text/html; charset=utf-8",
                               html.encode("utf-8"))
                elif path == "/stream.mjpg":
                    cam_id = (query.get("cam") or [None])[0]
                    # Preview mati = tidak ada stream sama sekali
                    # (worker pun tidak encode JPEG).
                    if dash.supervisor is not None:
                        if not dash.supervisor.preview_enabled(cam_id):
                            self._send(404, "text/plain; charset=utf-8",
                                       "Preview mati (mode hemat). "
                                       "Nyalakan dari dashboard."
                                       .encode("utf-8"))
                            return
                    elif not dash.preview_enabled:
                        self._send(404, "text/plain; charset=utf-8",
                                   "Preview mati (mode hemat). "
                                   "Nyalakan dari dashboard."
                                   .encode("utf-8"))
                        return
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last_marker = None
                    try:
                        while True:
                            if dash.supervisor is not None:
                                jpeg, marker = \
                                    dash.supervisor.preview_jpeg(cam_id)
                                if not dash.supervisor.preview_enabled(
                                        cam_id):
                                    break
                            else:
                                with dash.lock:
                                    jpeg = dash.state.get("jpeg")
                                marker = id(jpeg)
                                if not dash.preview_enabled:
                                    break
                            if jpeg and marker != last_marker:
                                last_marker = marker
                                self.wfile.write(b"--frame\r\n")
                                self.wfile.write(
                                    b"Content-Type: image/jpeg\r\n\r\n")
                                self.wfile.write(jpeg)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                elif path == "/api/customers":
                    day = CustomerDB.today()
                    data = {
                        "date": day,
                        "now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "total": dash.db.total(day),
                        "in_zone": dash.state.get("in_zone", 0),
                        "fps": dash.state.get("fps", 0.0),
                        "customers": dash.db.list_day(day),
                        "known_seen": (dash.known_db.seen_day(day)
                                       if dash.known_db else []),
                        "known_people": (dash.known_db.list_people()
                                         if dash.known_db else []),
                        "known_photos": dash._known_photos(),
                        "perf": dash.perf_snapshot(),
                        "cameras": dash.cameras_snapshot(),
                        "preview_enabled": dash.preview_enabled,
                        "multi": dash.supervisor is not None,
                    }
                    self._send(200, "application/json",
                               json.dumps(data).encode("utf-8"))
                elif path == "/api/cameras":
                    self._send(200, "application/json", json.dumps(
                        {"ok": True,
                         "cameras": dash.cameras_snapshot(),
                         "preview_enabled": dash.preview_enabled}
                    ).encode("utf-8"))
                elif path.startswith("/enrolled/"):
                    # Thumbnail foto karyawan. Path divalidasi ketat
                    # (basename/relatif aman, tanpa ..) oleh
                    # safe_enrolled_path.
                    from urllib.parse import unquote
                    from known_faces import safe_enrolled_path
                    rel = unquote(path[len("/enrolled/"):])
                    full = safe_enrolled_path(dash.enrolled_dir, rel)
                    if full and os.path.isfile(full):
                        ext = os.path.splitext(full)[1].lower()
                        ctype = {".jpg": "image/jpeg",
                                 ".jpeg": "image/jpeg",
                                 ".png": "image/png",
                                 ".webp": "image/webp",
                                 ".bmp": "image/bmp"}.get(
                                     ext, "application/octet-stream")
                        with open(full, "rb") as fh:
                            self._send(200, ctype, fh.read())
                    else:
                        self._send(404, "text/plain", b"not found")
                elif path.startswith("/faces/"):
                    rel = path[len("/faces/"):]
                    full = os.path.abspath(
                        os.path.join(dash.faces_dir, rel))
                    if (full.startswith(dash.faces_dir)
                            and os.path.isfile(full)):
                        with open(full, "rb") as fh:
                            self._send(200, "image/jpeg", fh.read())
                    else:
                        self._send(404, "text/plain", b"not found")
                else:
                    self._send(404, "text/plain", b"not found")

            def do_POST(self):
                # Semua mutasi wajah dikenal lewat POST saja.
                # Dashboard hanya bind localhost dan tidak punya
                # login — jangan diekspos ke jaringan lain/internet.
                path = self.path.split("?")[0]
                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = 0
                if length < 0 or length > MAX_UPLOAD_BYTES + 65536:
                    self._send(413, "application/json", json.dumps(
                        {"ok": False,
                         "error": "permintaan terlalu besar "
                                  "(foto maks 8 MB)"}).encode("utf-8"))
                    return
                body = self.rfile.read(length) if length else b""
                if path == "/api/known/upload":
                    fields = parse_multipart(
                        body, self.headers.get("Content-Type", ""))
                    name = fields.get("name", {}).get(
                        "data", b"").decode("utf-8", "ignore")
                    photo = fields.get("photo", {}).get("data", b"")
                    code, result = dash.handle_upload_photo(name, photo)
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                try:
                    payload = json.loads(body or b"{}")
                except Exception:
                    payload = {}
                if path == "/api/cameras/add":
                    code, result = dash.handle_camera_add(
                        str(payload.get("name", "")),
                        str(payload.get("url", "")),
                        str(payload.get("roi", "")))
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if path == "/api/cameras/delete":
                    code, result = dash.handle_camera_delete(
                        str(payload.get("id", "")))
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if path == "/api/cameras/toggle":
                    code, result = dash.handle_camera_toggle(
                        str(payload.get("id", "")),
                        bool(payload.get("enabled")))
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if path == "/api/preview":
                    result = dash.set_preview(
                        bool(payload.get("enabled")),
                        payload.get("camera_id") or None)
                    self._send(200, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if path == "/api/known/photo/delete":
                    code, result = dash.handle_delete_photo(
                        str(payload.get("path", "")))
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if path == "/api/known/person/delete":
                    code, result = dash.handle_delete_person(
                        str(payload.get("name", "")))
                    self._send(code, "application/json",
                               json.dumps(result).encode("utf-8"))
                    return
                if dash.known_db is None:
                    self._send(400, "application/json", json.dumps(
                        {"ok": False,
                         "error": "fitur wajah dikenal mati "
                                  "(--no-known)"}).encode("utf-8"))
                    return
                if path == "/api/known/enroll":
                    from known_faces import sanitize_person_name
                    name = sanitize_person_name(
                        str(payload.get("name", ""))) or ""
                    cust_no = payload.get("cust_no")
                    day = CustomerDB.today()
                    emb = (dash.db.get_embedding(day, cust_no)
                           if cust_no is not None else None)
                    if not name:
                        err = "nama kosong"
                    elif emb is None:
                        err = ("customer tidak ditemukan / tidak punya "
                               "embedding wajah")
                    else:
                        err = None
                    if err:
                        self._send(400, "application/json", json.dumps(
                            {"ok": False, "error": err}).encode("utf-8"))
                        return
                    dash.known_db.upsert(name, emb, n_photos=1,
                                         source="dashboard", merge=True)
                    # Orang ini ternyata bukan customer: hapus dari
                    # hitungan hari ini dan catat sebagai dikenal.
                    dash.db.delete(day, cust_no)
                    dash.known_db.record_seen(day, name)
                    print(f"[{datetime.now():%H:%M:%S}] Dashboard: "
                          f"Customer {cust_no} disimpan sebagai wajah "
                          f"dikenal '{name}' (dihapus dari hitungan "
                          f"hari ini).")
                    self._send(200, "application/json", json.dumps(
                        {"ok": True, "name": name}).encode("utf-8"))
                elif path == "/api/known/delete":
                    name = str(payload.get("name", "")).strip()
                    ok = bool(name) and dash.known_db.remove(name)
                    self._send(200, "application/json", json.dumps(
                        {"ok": ok, "name": name}).encode("utf-8"))
                else:
                    self._send(404, "text/plain", b"not found")

        # Localhost saja: dashboard sekarang bisa upload/hapus foto
        # karyawan dan tidak punya login.
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        print(f"Dashboard web: http://localhost:{port} "
              f"(hanya dari PC ini)")

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()


# ----------------------------------------------------------------------
# v7: supervisor multi-kamera
# ----------------------------------------------------------------------

def make_cpu_face_app(args):
    """InsightFace CPU untuk dashboard supervisor (validasi upload foto
    karyawan). Dimuat malas dan di CPU supaya VRAM GPU penuh untuk
    worker kamera; satu foto sesekali tidak masalah di CPU."""
    from insightface.app import FaceAnalysis
    print("Memuat InsightFace CPU untuk validasi foto dashboard "
          "(sekali saja)...")
    app = FaceAnalysis(name=args.face_model,
                       providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1,
                det_size=(args.face_det_size, args.face_det_size),
                det_thresh=args.face_conf)
    return app


class Supervisor:
    """Satu supervisor (dashboard 8080) + worker proses per kamera.

    Worker adalah proses terpisah menjalankan script ini mode
    customers --no-window --no-dashboard: crash/reconnect satu stream
    tidak menjatuhkan kamera lain, dan tiap worker memuat modelnya
    sendiri (itu sebabnya kamera tambahan menambah beban GPU/CPU).
    Komunikasi supervisor<->worker lewat file kecil di runtime/:
    control-<id>.json (preview/stop), state-<id>.json (heartbeat),
    preview-<id>.jpg (hanya ditulis worker bila preview nyala).
    Database customer + wajah dikenal bersama (SQLite WAL); keputusan
    identitas diserialisasi lock antar-proses di worker.
    """

    MAX_RESTARTS = 5

    def __init__(self, args, store, cust_db, preview_default=True):
        self.args = args
        self.store = store
        self.db = cust_db
        self.runtime_dir = args.runtime_dir
        os.makedirs(self.runtime_dir, exist_ok=True)
        self.preview_default = bool(preview_default)
        self.preview_overrides = {}
        self.workers = {}  # id -> {proc, started, restarts, next_at}
        self.lock = threading.Lock()
        self.dashboard = None
        self._stop = threading.Event()
        self._monitor = None

    # --- kontrol preview ---
    def preview_enabled(self, camera_id=None):
        if camera_id:
            return self.preview_overrides.get(
                camera_id, self.preview_default)
        cams = self.store.list(masked=True)
        first = next((c for c in cams if c["enabled"]), None)
        if first:
            return self.preview_enabled(first["id"])
        return self.preview_default

    def set_preview(self, enabled, camera_id=None):
        enabled = bool(enabled)
        targets = [camera_id] if camera_id else [
            c["id"] for c in self.store.list(masked=True)]
        for cid in targets:
            self.preview_overrides[cid] = enabled
            self._write_control(cid)
        if self.dashboard is not None:
            self.dashboard.state["preview_enabled"] = enabled
        status = ("dinyalakan" if enabled
                  else "dimatikan (hemat, tanpa encode JPEG)")
        print(f"[{datetime.now():%H:%M:%S}] Preview {status}"
              + (f" untuk kamera {camera_id}" if camera_id else "")
              + ".")
        return {"ok": True, "preview_enabled": enabled,
                "camera_id": camera_id}

    def _write_control(self, camera_id, stop=False):
        from cameras import control_path, write_json_atomic
        try:
            write_json_atomic(
                control_path(self.runtime_dir, camera_id),
                {"preview_enabled": self.preview_enabled(camera_id),
                 "stop": bool(stop)})
        except OSError:
            pass

    # --- worker lifecycle ---
    def _worker_command(self, cam):
        a = self.args
        cmd = [sys.executable, os.path.abspath(__file__),
               "--mode", "customers", "--no-window", "--no-dashboard",
               "--worker-camera-id", cam["id"],
               "--runtime-dir", self.runtime_dir,
               "--cameras-file", a.cameras_file,
               "--csv", f"counts-{cam['id']}.csv",
               "--cam-name", cam["name"],
               "--profile", a.profile,
               "--process-every", str(a.process_every),
               "--imgsz", str(a.imgsz),
               "--face-det-size", str(a.face_det_size),
               "--face-model", a.face_model,
               "--face-conf", str(a.face_conf),
               "--face-threshold", str(a.face_threshold),
               "--face-min-size", str(a.face_min_size),
               "--face-max-pose", str(a.face_max_pose),
               "--known-threshold", str(a.known_threshold),
               "--id-window", str(a.id_window),
               "--db", a.db, "--known-db", a.known_db,
               "--enrolled-dir", a.enrolled_dir,
               "--faces-dir", a.faces_dir,
               "--device", str(a.device), "--model", a.model,
               "--conf", str(a.conf),
               "--log-interval", str(a.log_interval),
               "--preview" if self.preview_enabled(cam["id"])
               else "--no-preview"]
        roi = cam.get("roi") or a.roi
        if roi:
            cmd += ["--roi", roi]
        if a.no_known:
            cmd.append("--no-known")
        if a.half:
            cmd.append("--half")
        return cmd

    def _start_worker(self, cam):
        cid = cam["id"]
        self._write_control(cid, stop=False)
        env = dict(os.environ)
        env["CCTV_RTSP_URL"] = cam["url"]  # bukan argv: tidak tampil di ps
        env["CCTV_CAMERA_ID"] = cid
        env["PYTHONUNBUFFERED"] = "1"
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(self._worker_command(cam), env=env,
                                **kwargs)
        prev = self.workers.get(cid, {})
        self.workers[cid] = {
            "proc": proc, "started": time.time(),
            "restarts": prev.get("restarts", 0), "next_at": 0.0}
        print(f"[{datetime.now():%H:%M:%S}] Worker kamera "
              f"'{cam['name']}' dijalankan "
              f"({cam['url_masked']}, preview "
              f"{'nyala' if self.preview_enabled(cid) else 'mati'}).")

    def sync_workers(self):
        """Jalankan worker kamera aktif yang belum jalan; hentikan
        yang nonaktif/terhapus."""
        with self.lock:
            cams = {c["id"]: c
                    for c in self.store.list(masked=False)}
            for cid, cam in cams.items():
                cam = dict(cam)
                from cameras import mask_rtsp_url
                cam["url_masked"] = mask_rtsp_url(cam["url"])
                w = self.workers.get(cid)
                running = w and w["proc"].poll() is None
                if cam["enabled"] and not running:
                    if w and w.get("restarts", 0) >= self.MAX_RESTARTS \
                            and time.time() < w.get("next_at", 0):
                        continue
                    try:
                        self._start_worker(cam)
                    except Exception as e:
                        print(f"PERINGATAN: worker '{cam['name']}' "
                              f"gagal dijalankan ({e}).")
                elif not cam["enabled"] and running:
                    self._stop_worker_locked(cid)
            for cid in list(self.workers):
                if cid not in cams:
                    self._stop_worker_locked(cid)
                    self.workers.pop(cid, None)

    def _stop_worker_locked(self, camera_id):
        w = self.workers.get(camera_id)
        if not w:
            return
        proc = w["proc"]
        if proc.poll() is not None:
            return
        self._write_control(camera_id, stop=True)
        try:
            proc.wait(timeout=4)
            return
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def stop_worker(self, camera_id):
        with self.lock:
            self._stop_worker_locked(camera_id)
            self.workers.pop(camera_id, None)

    def _monitor_loop(self):
        while not self._stop.wait(2.0):
            with self.lock:
                cams = {c["id"]: c
                        for c in self.store.list(masked=False)}
                for cid, w in list(self.workers.items()):
                    cam = cams.get(cid)
                    if cam is None or not cam["enabled"]:
                        continue
                    proc = w["proc"]
                    if proc.poll() is None:
                        if time.time() - w["started"] > 120:
                            w["restarts"] = 0
                        continue
                    # Worker berhenti sendiri: restart terbatas.
                    if w["restarts"] >= self.MAX_RESTARTS:
                        continue
                    if time.time() < w.get("next_at", 0):
                        continue
                    w["restarts"] += 1
                    w["next_at"] = time.time() + min(
                        5 * w["restarts"], 30)
                    from cameras import mask_rtsp_url
                    cam = dict(cam)
                    cam["url_masked"] = mask_rtsp_url(cam["url"])
                    print(f"[{datetime.now():%H:%M:%S}] Worker "
                          f"'{cam['name']}' berhenti (kode "
                          f"{proc.returncode}); restart "
                          f"{w['restarts']}/{self.MAX_RESTARTS}...")
                    try:
                        self._start_worker(cam)
                    except Exception as e:
                        print(f"PERINGATAN: restart worker "
                              f"'{cam['name']}' gagal ({e}).")

    def start_monitor(self):
        self._monitor = threading.Thread(target=self._monitor_loop,
                                         daemon=True)
        self._monitor.start()

    def shutdown(self):
        self._stop.set()
        with self.lock:
            for cid in list(self.workers):
                self._stop_worker_locked(cid)
            self.workers.clear()

    # --- snapshot untuk dashboard ---
    def cameras_snapshot(self):
        from cameras import read_json, state_path
        day = CustomerDB.today()
        out = []
        for cam in self.store.list(masked=True):
            cid = cam["id"]
            state = read_json(state_path(self.runtime_dir, cid),
                              {}) or {}
            w = self.workers.get(cid)
            running = bool(w and w["proc"].poll() is None)
            age = time.time() - float(state.get("ts", 0) or 0)
            if not cam["enabled"]:
                status, text = "nonaktif", "Nonaktif"
            elif running and state.get("connected") and age < 15:
                status, text = "terhubung", "Terhubung"
            elif running and age < 15 and state:
                status, text = "terputus", "Terputus — reconnect..."
            elif running:
                status, text = "memulai", "Memulai / memuat model..."
            elif w and w.get("restarts", 0) >= self.MAX_RESTARTS:
                status = "gagal"
                text = ("Gagal jalan berulang kali — cek URL/jaringan, "
                        "lalu matikan-nyalakan kamera ini")
            else:
                status, text = "memulai", "Menunggu worker..."
            item = dict(cam)
            item.update({
                "status": status, "status_text": text,
                "in_zone": state.get("in_zone", 0) if running else 0,
                "fps": state.get("fps", 0.0) if running else 0.0,
                "perf": state.get("perf", {}) if running else {},
                "preview_enabled": self.preview_enabled(cid),
                "customers_today_camera":
                    self.db.total_camera(day, cid),
            })
            out.append(item)
        return out

    def preview_jpeg(self, camera_id=None):
        from cameras import preview_path
        if not camera_id:
            cams = self.store.list(masked=True)
            first = next((c for c in cams if c["enabled"]), None)
            camera_id = first["id"] if first else None
        if not camera_id:
            return None, None
        path = preview_path(self.runtime_dir, camera_id)
        try:
            marker = os.path.getmtime(path)
            with open(path, "rb") as fh:
                return fh.read(), marker
        except OSError:
            return None, None


def run_supervisor(args, preview_enabled):
    """Mode --multi: dashboard + worker per kamera (tanpa model di
    proses ini, jadi supervisornya sendiri ringan)."""
    from cameras import CameraStore
    store = CameraStore(args.cameras_file)
    imported = store.import_legacy_config(args.config_kamera,
                                          default_name=args.cam_name)
    if imported:
        print(f"Kamera pertama diimpor dari {args.config_kamera}: "
              f"'{imported['name']}' ({imported['url_masked']}).")
    if not store.list() and args.url:
        cam, err = store.add(args.cam_name, args.url, enabled=True,
                             roi=args.roi)
        if err:
            print(f"ERROR: {err}")
            sys.exit(2)
    if not store.list():
        print("ERROR: belum ada kamera. Isi URL kamera lewat launcher "
              "satu klik (klik pertama), atau tambah dari dashboard "
              "setelah ada kamera pertama.")
        sys.exit(2)

    cust_db = CustomerDB(args.db)
    os.makedirs(args.faces_dir, exist_ok=True)
    known_db = None
    if not args.no_known:
        try:
            from known_faces import KnownFaceDB, enrolled_fingerprint
            known_db = KnownFaceDB(args.known_db)
            os.makedirs(args.enrolled_dir, exist_ok=True)
            fingerprint = enrolled_fingerprint(args.enrolled_dir)
            stored_fp = known_db.get_meta("enrolled_fingerprint")
            if fingerprint != (stored_fp or "") and \
                    (fingerprint or stored_fp):
                print("Folder enrolled/ berubah — membangun ulang "
                      "database wajah dikenal (sekali, di supervisor)...")
                from enroll_faces import build_from_enrolled
                build_from_enrolled(make_cpu_face_app(args),
                                    args.enrolled_dir, known_db)
        except Exception as e:
            print(f"PERINGATAN: fitur wajah dikenal gagal dimuat ({e}). "
                  f"Multi-kamera tetap jalan tanpa itu.")
            known_db = None

    supervisor = Supervisor(args, store, cust_db,
                            preview_default=preview_enabled)
    dash_state = {"jpeg": None, "in_zone": 0, "fps": 0.0,
                  "preview_enabled": preview_enabled}
    dashboard = Dashboard(
        cust_db, args.faces_dir, args.cam_name, args.face_threshold,
        dash_state, known_db=known_db, enrolled_dir=args.enrolled_dir,
        face_app=None, perf_tracker=None, camera_store=store,
        supervisor=supervisor, preview_enabled=preview_enabled,
        face_app_loader=lambda: make_cpu_face_app(args))
    supervisor.dashboard = dashboard
    try:
        dashboard.start(args.port)
    except OSError as e:
        print(f"PERINGATAN: dashboard gagal dibuka di port "
              f"{args.port} ({e}). Tutup aplikasi pemilik port itu "
              f"lalu jalankan lagi.")
        sys.exit(1)
    print("Mode MULTI-KAMERA: tiap kamera worker proses terpisah; "
          "database customer + wajah dikenal bersama (orang yang sama "
          "di dua kamera tidak dihitung dobel).")
    print("Stream RTSP tiap kamera tetap terhubung selama menghitung "
          "(frame harus didecode untuk dideteksi); mode background/"
          "preview mati hanya mematikan tampilan + encode JPEG.")
    if args.background:
        print("Mode BACKGROUND hemat: tanpa jendela video, preview "
              "mati secara default. Dashboard tetap bisa dibuka "
              "untuk angka/performa/karyawan/kamera.")
    if args.profile == "hemat":
        print(f"Profil HEMAT: deteksi tiap {args.process_every} "
              f"frame, imgsz {args.imgsz}, face-det-size "
              f"{args.face_det_size}. Trade-off: orang lewat sangat "
              f"cepat / wajah kecil lebih mungkin terlewat.")
    print("Tambah kamera tambahan dari dashboard bagian Kamera. "
          "Tiap kamera menambah beban GPU/CPU — di GTX 1060 "
          "realistisnya hanya sedikit kamera.")
    supervisor.sync_workers()
    supervisor.start_monitor()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna; menghentikan worker...")
    finally:
        supervisor.shutdown()
        dashboard.stop()
        cust_db.close()
        if known_db is not None:
            known_db.close()
    print("Selesai.")


def draw_overlay(frame, lines, color=(0, 255, 0)):
    y = 30
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2, cv2.LINE_AA)
        y += 32
    return frame


def blur_score(crop):
    """Skor ketajaman potongan wajah (varians Laplacian, crop dinormalkan
    ke 112x112). Makin besar makin tajam. Dipakai sebagai bobot kualitas
    sampel, bukan penolakan keras — wajah CCTV memang sering agak buram.
    """
    if crop is None or crop.size == 0:
        return 0.0
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112))
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return 0.0


def crop_with_margin(frame, x1, y1, x2, y2, margin=0.35):
    """Potong area (x1,y1,x2,y2) dari frame dengan margin fraksi di sekeliling."""
    h, w = frame.shape[:2]
    mw = int((x2 - x1) * margin)
    mh = int((y2 - y1) * margin)
    cx1 = max(0, x1 - mw)
    cy1 = max(0, y1 - mh)
    cx2 = min(w, x2 + mw)
    cy2 = min(h, y2 + mh)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2].copy()


def main():
    args = parse_args()
    preview_enabled = apply_profile(args)
    if args.multi:
        if args.mode != "customers":
            print("Catatan: mode multi-kamera selalu mode customers.")
            args.mode = "customers"
        run_supervisor(args, preview_enabled)
        return
    if args.background:
        print("Mode BACKGROUND hemat: tanpa jendela video, preview "
              "dashboard mati secara default (tanpa encode JPEG).")
        print("Stream RTSP tetap terhubung selama menghitung — frame "
              "harus didecode untuk dideteksi; yang dimatikan hanya "
              "tampilan. Dashboard tetap bisa dibuka untuk angka, "
              "performa, dan karyawan; preview bisa dinyalakan dari "
              "dashboard.")
    if args.profile == "hemat":
        print(f"Profil HEMAT: deteksi tiap {args.process_every} "
              f"frame, imgsz {args.imgsz}, face-det-size "
              f"{args.face_det_size}. Trade-off: orang lewat sangat "
              f"cepat / wajah kecil lebih mungkin terlewat.")
    if not args.url:
        print("ERROR: URL RTSP kosong. Isi lewat --url atau env CCTV_RTSP_URL.")
        print('Contoh: python people_counter.py --url "rtsp://user:pass@172.16.1.66:554/..."')
        sys.exit(2)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics belum terpasang. Jalankan: pip install -r requirements.txt")
        sys.exit(2)

    # --- pilih device: GPU NVIDIA bila tersedia (dan tidak dipaksa CPU) ---
    device = "cpu"
    gpu_name = None
    try:
        import torch
        if args.device == "auto":
            device = 0 if torch.cuda.is_available() else "cpu"
        elif args.device.lower() == "cpu":
            device = "cpu"
        else:
            device = int(args.device)
        if device != "cpu" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(device)
        elif device != "cpu":
            print("PERINGATAN: GPU diminta tapi CUDA tidak terbaca — "
                  "beralih ke CPU. Cek driver NVIDIA + PyTorch versi CUDA.")
            device = "cpu"
        print(f"PyTorch {torch.__version__} / build CUDA {torch.version.cuda}")
        if device == "cpu" and args.device == "auto":
            print("GPU tidak terbaca. Jalankan lewat run_counter.bat versi "
                  "terbaru (otomatis memasang PyTorch CUDA 12.1 untuk "
                  "GTX 1060) dan pastikan driver NVIDIA sudah yang terbaru.")
    except Exception:
        device = "cpu"
    use_half = bool(args.half and device != "cpu")
    print("Device pemrosesan: " +
          (f"GPU — {gpu_name}" if gpu_name else "CPU") +
          (" (FP16)" if use_half else ""))

    # Kwargs bersama untuk model.track(). Parameter presisi HANYA disertakan
    # bila FP16 aktif — ultralytics baru memperingatkan 'half' sebagai
    # deprecated (digantikan 'quantize') walau nilainya False.
    track_kw = dict(classes=[0], conf=args.conf, imgsz=args.imgsz,
                    persist=True, tracker="bytetrack.yaml", device=device,
                    verbose=False)
    if use_half:
        track_kw["quantize"] = 16

    print(f"Memuat model {args.model} (unduh otomatis saat pertama kali)...")
    model = YOLO(args.model)

    # --- wajah InsightFace: mode visible (--faces) = deteksi saja;
    #     mode customers = deteksi + recognition (embedding untuk pencocokan) ---
    face_app = None
    want_faces = args.faces or args.mode == "customers"
    if want_faces:
        if args.mode == "occupancy":
            print("PERINGATAN: --faces hanya berlaku di mode visible/customers; "
                  "diabaikan.")
        else:
            try:
                from insightface.app import FaceAnalysis
            except ImportError:
                print("ERROR: insightface belum terpasang. Jalankan: "
                      "pip install -r requirements-face.txt")
                sys.exit(2)
            modules = (["detection", "recognition"]
                       if args.mode == "customers" else ["detection"])
            print(f"Memuat InsightFace ({args.face_model}, modul: "
                  f"{', '.join(modules)}; unduh otomatis saat pertama kali)...")
            providers = ["CPUExecutionProvider"]
            ctx_id = -1
            if device != "cpu":
                try:
                    import onnxruntime as ort
                    if "CUDAExecutionProvider" in ort.get_available_providers():
                        providers = ["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]
                        ctx_id = device
                        print("Wajah: GPU (CUDAExecutionProvider)")
                    else:
                        print("Catatan: onnxruntime-gpu tidak terdeteksi — "
                              "wajah jalan di CPU. Untuk GPU pasang: "
                              "pip install onnxruntime-gpu==1.20.2")
                except Exception:
                    pass
            face_app = FaceAnalysis(name=args.face_model,
                                    providers=providers,
                                    allowed_modules=modules)
            face_app.prepare(ctx_id=ctx_id,
                             det_size=(args.face_det_size, args.face_det_size),
                             det_thresh=args.face_conf)

    if args.snapshot:
        os.makedirs("snapshots", exist_ok=True)
    logger = CsvLogger(args.csv, args.mode)

    # --- mode customers: database + dashboard ---
    cust_db = None
    known_db = None
    dashboard = None
    dash_state = {"jpeg": None, "in_zone": 0, "fps": 0.0,
                  "preview_enabled": preview_enabled}
    camera_store = None
    if args.mode == "customers":
        try:
            from cameras import CameraStore
            camera_store = CameraStore(args.cameras_file)
            camera_store.import_legacy_config(
                args.config_kamera, default_name=args.cam_name)
            for _cam in camera_store.list(masked=False):
                if _cam["url"] == args.url:
                    dash_state["camera_id"] = _cam["id"]
                    break
        except Exception:
            camera_store = None
    # v6: statistik performa dashboard + lock detektor wajah yang
    # dipakai bersama loop utama dan thread dashboard (upload foto).
    from perf_stats import PerfTracker
    perf_tracker = PerfTracker()
    face_lock = threading.Lock()
    if args.mode == "customers":
        cust_db = CustomerDB(args.db)
        os.makedirs(args.faces_dir, exist_ok=True)
        day = CustomerDB.today()
        print(f"Mode CUSTOMERS: database {args.db} — customer terdaftar "
              f"hari ini ({day}): {cust_db.total(day)}")
        print(f"Ambang kemiripan wajah: {args.face_threshold} | "
              f"jendela identifikasi: {args.id_window} detik | "
              f"ENTRY ZONE = --roi" + ("" if args.roi else
                                       " (belum diatur: seluruh frame)"))
        if not args.no_known:
            try:
                from known_faces import (KnownFaceDB,
                                         enrolled_fingerprint)
                known_db = KnownFaceDB(args.known_db)
                os.makedirs(args.enrolled_dir, exist_ok=True)
                fingerprint = enrolled_fingerprint(args.enrolled_dir)
                stored_fp = known_db.get_meta("enrolled_fingerprint")
                if not args.worker_camera_id and \
                        fingerprint != (stored_fp or "") and (
                        fingerprint or stored_fp):
                    print(f"Folder {args.enrolled_dir}/ berubah — "
                          f"membangun ulang database wajah dikenal...")
                    from enroll_faces import build_from_enrolled
                    build_from_enrolled(face_app, args.enrolled_dir,
                                        known_db)
                people = known_db.list_people()
                if people:
                    print(f"Wajah dikenal manual ({len(people)} orang, "
                          f"ambang {args.known_threshold}) — TIDAK "
                          f"dihitung sebagai customer: " +
                          ", ".join(p["name"] for p in people))
                else:
                    print("Belum ada wajah dikenal manual. Taruh foto "
                          f"karyawan di folder {args.enrolled_dir}/ "
                          "(nama file = nama orang) lalu jalankan "
                          "enroll_faces.bat, atau pakai tombol "
                          "'Simpan dikenal' di dashboard.")
            except Exception as e:
                print(f"PERINGATAN: fitur wajah dikenal gagal dimuat "
                      f"({e}). Mode customers tetap jalan tanpa itu.")
                known_db = None
        if not args.no_dashboard:
            dashboard = Dashboard(cust_db, args.faces_dir, args.cam_name,
                                  args.face_threshold, dash_state,
                                  known_db=known_db,
                                  enrolled_dir=args.enrolled_dir,
                                  face_app=face_app,
                                  face_lock=face_lock,
                                  perf_tracker=perf_tracker,
                                  camera_store=camera_store,
                                  preview_enabled=preview_enabled)
            try:
                dashboard.start(args.port)
            except OSError as e:
                print(f"PERINGATAN: dashboard gagal dibuka di port "
                      f"{args.port} ({e}). Mode customers tetap jalan "
                      f"tanpa dashboard.")
                dashboard = None

    # v7 worker multi-kamera: kontrol preview/stop + heartbeat state
    # untuk supervisor. Tanpa worker id, watcher tidak aktif.
    from cameras import ControlWatcher
    control = ControlWatcher(
        args.runtime_dir if args.worker_camera_id else None,
        args.worker_camera_id, preview_default=preview_enabled)
    worker_state = {"connected": False, "in_zone": 0, "fps": 0.0}

    def write_worker_state():
        if not args.worker_camera_id:
            return
        try:
            from cameras import state_path, write_json_atomic
            write_json_atomic(
                state_path(args.runtime_dir, args.worker_camera_id),
                {"ts": time.time(), "camera_id": args.worker_camera_id,
                 "name": args.cam_name,
                 "connected": worker_state["connected"],
                 "in_zone": worker_state["in_zone"],
                 "fps": worker_state["fps"],
                 "preview_enabled": control.preview_enabled,
                 "perf": perf_tracker.snapshot()})
        except Exception:
            pass

    cap = open_stream(args.url)
    if not cap.isOpened():
        worker_state["connected"] = False
        write_worker_state()
        print("Gagal membuka stream. Cek URL, jaringan, dan kredensial kamera.")
        print("Tips: tes URL yang sama di VLC (Media > Open Network Stream).")
        sys.exit(1)
    worker_state["connected"] = True
    write_worker_state()
    print("Terhubung ke stream. Tekan q untuk keluar" +
          (" (atau Ctrl+C)" if args.no_window else "") + ".")
    if args.no_window:
        print("Tanpa jendela video (background). Berhenti dengan "
              "Ctrl+C di console ini.")

    roi_px = None          # dihitung dari frame pertama (perlu ukuran frame)
    roi_frac = args.roi

    # --- state mode visible ---
    recent = deque(maxlen=7)          # smoothing: median 7 pembacaan terakhir
    last_draw = []                    # (x1,y1,x2,y2,tid,counted)
    last_faces = []                   # (x1,y1,x2,y2,extra) kotak wajah terakhir
    last_body = 0                     # jumlah dari deteksi tubuh saja
    last_extra = 0                    # wajah ekstra (tanpa kotak tubuh)
    last_raw = 0
    last_smooth = 0
    last_logged_count = None

    # --- state mode occupancy ---
    side_of = {}                      # track_id -> sisi terakhir (-1 / +1)
    count_in = 0
    count_out = 0

    # --- state mode customers ---
    # tid -> {cust, known, sim, done, zone_since,
    #         samples:[(quality, emb, crop), ...] frame wajah terbaik,
    #         body_crop, box}
    cust_state = {}
    cust_draw = []  # (x1,y1,x2,y2,tid,in_zone,cust,known,sim,done)
    in_zone_now = 0

    frame_no = 0
    last_log = 0.0
    fail_streak = 0
    fps_ema = 0.0
    last_frame_t = time.time()

    def decide_customer(st):
        # Serialisasi antar-worker: cek dikenal -> dedup -> daftar
        # harus atomik supaya orang yang sama di dua kamera tidak
        # terdaftar dobel dan nomor customer tidak tabrakan.
        from cameras import InterProcessLock
        lock_path = (os.path.abspath(args.db) + ".decide.lock")
        with InterProcessLock(lock_path):
            _decide_customer_body(st)

    def _decide_customer_body(st):
        """Putuskan identitas satu track.

        Urutan: (1) cocok wajah DIKENAL manual -> tidak dihitung,
        dicatat sebagai known; (2) cocok customer hari ini -> datang
        lagi, tidak dihitung ulang; (3) wajah baru -> customer baru;
        (4) wajah tidak tertangkap -> customer 'tanpa wajah'.
        Embedding yang dicocokkan adalah rata-rata berbobot kualitas
        dari beberapa frame terbaik track ini (lebih akurat daripada
        satu frame tunggal).
        """
        day = CustomerDB.today()
        samples = st["samples"]
        if samples:
            from known_faces import weighted_average
            emb = weighted_average([s[1] for s in samples],
                                   weights=[s[0] for s in samples])
            crop = max(samples, key=lambda s: s[0])[2]
            if known_db is not None and emb is not None:
                khit = known_db.match(emb, args.known_threshold)
                if khit is not None:
                    name, sim = khit
                    known_db.record_seen(day, name)
                    st.update(cust=None, known=name, sim=sim, done=True)
                    print(f"[{datetime.now():%H:%M:%S}] DIKENAL: {name} "
                          f"(kemiripan {sim:.2f}, dari {len(samples)} "
                          f"frame) — tidak dihitung sebagai customer.")
                    return
            hit = cust_db.match(day, emb, args.face_threshold)
            if hit is not None:
                no, sim = hit
                cust_db.touch(day, no,
                                  camera=args.worker_camera_id or None)
                st.update(cust=no, sim=sim, done=True)
                print(f"[{datetime.now():%H:%M:%S}] Customer {no} datang "
                      f"lagi (kemiripan {sim:.2f}) — tidak dihitung ulang.")
                return
            no = cust_db.next_no(day)
            day_dir = os.path.join(args.faces_dir, day)
            os.makedirs(day_dir, exist_ok=True)
            fname = f"customer_{no:03d}.jpg"
            cv2.imwrite(os.path.join(day_dir, fname), crop)
            photo_rel = f"faces/{day}/{fname}"
            cust_db.register(day, no, photo_rel, emb, no_face=False,
                             camera=args.worker_camera_id or None)
            st.update(cust=no, sim=None, done=True)
            print(f"[{datetime.now():%H:%M:%S}] Customer {no} BARU "
                  f"terdaftar (foto: {photo_rel})")
        else:
            no = cust_db.next_no(day)
            day_dir = os.path.join(args.faces_dir, day)
            os.makedirs(day_dir, exist_ok=True)
            fname = f"customer_{no:03d}.jpg"
            if st["body_crop"] is not None:
                cv2.imwrite(os.path.join(day_dir, fname), st["body_crop"])
                photo_rel = f"faces/{day}/{fname}"
            else:
                photo_rel = None
            cust_db.register(day, no, photo_rel, None, no_face=True,
                             camera=args.worker_camera_id or None)
            st.update(cust=no, sim=None, done=True)
            print(f"[{datetime.now():%H:%M:%S}] Customer {no} BARU "
                  f"terdaftar TANPA wajah tertangkap (foto tubuh).")

    last_state_write = 0.0
    try:
        while True:
            control.refresh()
            if control.stop:
                print("Worker dihentikan oleh supervisor "
                      "(kamera dimatikan/dihapus).")
                break
            ok, frame = cap.read()
            if not ok:
                worker_state["connected"] = False
                write_worker_state()
                fail_streak += 1
                print(f"[{datetime.now():%H:%M:%S}] Frame gagal dibaca "
                      f"({fail_streak}x) — mencoba reconnect...")
                cap.release()
                time.sleep(min(2 * fail_streak, 15))
                cap = open_stream(args.url)
                if cap.isOpened():
                    worker_state["connected"] = True
                if fail_streak >= 10:
                    print("Stream tidak bisa dijangkau setelah 10x percobaan. Keluar.")
                    break
                continue
            fail_streak = 0
            worker_state["connected"] = True
            frame_no += 1
            now_t = time.time()
            dt = now_t - last_frame_t
            last_frame_t = now_t
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            h, w = frame.shape[:2]
            if roi_frac and roi_px is None:
                roi_px = parse_roi(roi_frac, w, h)
            do_detect = (frame_no % max(1, args.process_every) == 0)
            # v6: latensi pemrosesan frame yang benar-benar dideteksi
            # (untuk panel performa dashboard).
            proc_start = time.perf_counter() if do_detect else None

            preview_on = (control.preview_enabled
                          if args.worker_camera_id
                          else (dashboard.preview_enabled
                                if dashboard is not None
                                else preview_enabled))
            need_draw = (not args.no_window) or preview_on or args.snapshot
            if roi_px is not None and need_draw:
                if args.mode == "customers":
                    # zona pintu ala dashboard absensi: kotak putih + label
                    cv2.rectangle(frame, (roi_px[0], roi_px[1]),
                                  (roi_px[2], roi_px[3]), (255, 255, 255), 2)
                    tag = "ENTRY ZONE"
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                                  0.55, 2)
                    cv2.rectangle(frame, (roi_px[0], roi_px[1] - th - 10),
                                  (roi_px[0] + tw + 10, roi_px[1]),
                                  (0, 0, 0), -1)
                    cv2.putText(frame, tag, (roi_px[0] + 5, roi_px[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    cv2.rectangle(frame, (roi_px[0], roi_px[1]),
                                  (roi_px[2], roi_px[3]), (0, 255, 255), 2)
                    cv2.putText(frame, "AREA HITUNG",
                                (roi_px[0] + 6, roi_px[1] + 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255),
                                2, cv2.LINE_AA)

            if args.mode == "visible":
                if do_detect:
                    res = model.track(frame, **track_kw)[0]
                    boxes = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        ids = (res.boxes.id.int().cpu().tolist()
                               if res.boxes.id is not None
                               else [None] * len(xyxy))
                        for tid, box in zip(ids, xyxy):
                            x1, y1, x2, y2 = map(int, box)
                            # titik kaki = tengah-bawah kotak; orang "di area"
                            # jika kakinya di dalam ROI
                            fx, fy = (x1 + x2) // 2, y2
                            counted = True
                            if roi_px is not None:
                                counted = (roi_px[0] <= fx <= roi_px[2] and
                                           roi_px[1] <= fy <= roi_px[3])
                            boxes.append((x1, y1, x2, y2, tid, counted))
                    last_draw = boxes
                    # hitung ID unik yang terhitung; tanpa ID, hitung kotaknya
                    uniq = {b[4] for b in boxes if b[5] and b[4] is not None}
                    noid = sum(1 for b in boxes if b[5] and b[4] is None)
                    last_body = len(uniq) + noid
                    last_extra = 0
                    last_faces = []
                    if face_app is not None:
                        counted_boxes = [b for b in boxes if b[5]]
                        with face_lock:
                            detected_faces = face_app.get(frame)
                        for f in detected_faces:
                            fx1, fy1, fx2, fy2 = (int(v) for v in f.bbox)
                            cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
                            if roi_px is not None and not (
                                    roi_px[0] <= cx <= roi_px[2]
                                    and roi_px[1] <= cy <= roi_px[3]):
                                continue  # wajah di luar area hitung
                            # wajah "punya badan" jika titik tengahnya masuk
                            # ke salah satu kotak tubuh yang terhitung
                            matched = any(b[0] <= cx <= b[2]
                                          and b[1] <= cy <= b[3]
                                          for b in counted_boxes)
                            last_faces.append((fx1, fy1, fx2, fy2, not matched))
                            if not matched:
                                last_extra += 1
                    last_raw = last_body + last_extra
                    recent.append(last_raw)
                    srt = sorted(recent)
                    last_smooth = srt[len(srt) // 2]

                for (x1, y1, x2, y2, tid, counted) in (last_draw if need_draw else []):
                    color = (0, 255, 0) if counted else (140, 140, 140)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if tid is not None:
                        cv2.putText(frame, f"ID {tid}", (x1, max(0, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                                    cv2.LINE_AA)
                for (fx1, fy1, fx2, fy2, extra) in (last_faces if need_draw else []):
                    fcolor = (255, 255, 0) if extra else (180, 180, 0)
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), fcolor, 1)
                    if extra:
                        cv2.putText(frame, "WAJAH", (fx1, max(0, fy1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, fcolor, 1,
                                    cv2.LINE_AA)
                if face_app is not None:
                    lines = [
                        f"Orang terlihat: {last_smooth}  (mentah: {last_raw})",
                        f"tubuh: {last_body} + wajah ekstra: {last_extra}",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ]
                else:
                    lines = [
                        f"Orang terlihat: {last_smooth}  (mentah: {last_raw})",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ]
                if need_draw:
                    draw_overlay(frame, lines)

                if args.snapshot and last_smooth != last_logged_count:
                    fn = f"snapshots/{datetime.now():%Y%m%d_%H%M%S}_n{last_smooth}.jpg"
                    cv2.imwrite(fn, frame)
                last_logged_count = last_smooth

                if time.time() - last_log >= args.log_interval:
                    logger.log_visible(last_raw, last_smooth)
                    extra_txt = (f" [tubuh {last_body} + wajah {last_extra}]"
                                 if face_app is not None else "")
                    print(f"[{datetime.now():%H:%M:%S}] orang terlihat: "
                          f"{last_smooth} (mentah {last_raw}){extra_txt}")
                    last_log = time.time()

            elif args.mode == "customers":
                if do_detect:
                    res = model.track(frame, **track_kw)[0]
                    persons = []  # (tid, box, in_zone)
                    if res.boxes is not None and len(res.boxes) > 0:
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        ids = (res.boxes.id.int().cpu().tolist()
                               if res.boxes.id is not None
                               else [None] * len(xyxy))
                        for tid, box in zip(ids, xyxy):
                            if tid is None:
                                continue
                            x1, y1, x2, y2 = map(int, box)
                            fx, fy = (x1 + x2) // 2, y2
                            in_zone = True
                            if roi_px is not None:
                                in_zone = (roi_px[0] <= fx <= roi_px[2] and
                                           roi_px[1] <= fy <= roi_px[3])
                            persons.append((tid, (x1, y1, x2, y2), in_zone))
                    # wajah frame ini: (bbox, embedding, det_score, kps)
                    faces_now = []
                    if face_app is not None:
                        with face_lock:
                            detected_faces = face_app.get(frame)
                        for f in detected_faces:
                            emb = getattr(f, "normed_embedding", None)
                            if emb is None:
                                emb = getattr(f, "embedding", None)
                            faces_now.append((f.bbox, emb,
                                              float(f.det_score),
                                              getattr(f, "kps", None)))
                    seen_tids = set()
                    draw_now = []
                    zone_count = 0
                    for tid, box, in_zone in persons:
                        seen_tids.add(tid)
                        x1, y1, x2, y2 = box
                        st = cust_state.get(tid)
                        if st is None:
                            st = {"cust": None, "known": None, "sim": None,
                                  "done": False, "zone_since": None,
                                  "samples": [], "body_crop": None,
                                  "box": box}
                            cust_state[tid] = st
                        st["box"] = box
                        if in_zone:
                            zone_count += 1
                            if st["zone_since"] is None:
                                st["zone_since"] = now_t
                            # potongan tubuh terbaru (untuk foto cadangan)
                            st["body_crop"] = crop_with_margin(
                                frame, x1, y1, x2, y1 + int((y2 - y1) * 0.62),
                                margin=0.08)
                            if not st["done"]:
                                # Kumpulkan sampel wajah terbaik di dalam
                                # kotak tubuh ini (maks 8, yang terburuk
                                # diganti). Embedding keputusan adalah
                                # rata-rata berbobot kualitasnya — jauh
                                # lebih stabil daripada satu frame.
                                from known_faces import pose_offset
                                pad_x = int((x2 - x1) * 0.1)
                                pad_y = int((y2 - y1) * 0.1)
                                for fbbox, emb, score, kps in faces_now:
                                    if emb is None:
                                        continue
                                    fx1, fy1, fx2, fy2 = (int(v) for v in fbbox)
                                    cx = (fx1 + fx2) // 2
                                    cy = (fy1 + fy2) // 2
                                    if not (x1 - pad_x <= cx <= x2 + pad_x
                                            and y1 - pad_y <= cy <= y2 + pad_y):
                                        continue
                                    fw_ = fx2 - fx1
                                    if fw_ < args.face_min_size:
                                        continue
                                    # Wajah profil samping: embedding-nya
                                    # tidak bisa dipercaya, lewati frame
                                    # ini (frame berikutnya mungkin lurus).
                                    pose = pose_offset(kps)
                                    if (pose is not None
                                            and pose > args.face_max_pose):
                                        continue
                                    crop = crop_with_margin(
                                        frame, fx1, fy1, fx2, fy2)
                                    if crop is None:
                                        continue
                                    # Kualitas = keyakinan deteksi x ukuran
                                    # wajah x ketajaman (faktor 0..1).
                                    blur = blur_score(crop)
                                    quality = (score * fw_
                                               * blur / (blur + 80.0))
                                    sample = (quality,
                                              np.asarray(emb,
                                                         dtype=np.float32),
                                              crop)
                                    if len(st["samples"]) < 8:
                                        st["samples"].append(sample)
                                    else:
                                        worst = min(
                                            range(len(st["samples"])),
                                            key=lambda i:
                                            st["samples"][i][0])
                                        if quality > st["samples"][worst][0]:
                                            st["samples"][worst] = sample
                                # Putuskan bila sampel sudah cukup banyak
                                # dan bagus, atau jendela identifikasi
                                # habis. Tanpa wajah sama sekali: beri
                                # waktu 2x jendela (orangnya mungkin baru
                                # menoleh) sebelum dicatat 'tanpa wajah'
                                # — ini juga mengurangi karyawan yang
                                # membelakangi kamera ikut terhitung.
                                elapsed = now_t - st["zone_since"]
                                if st["samples"]:
                                    best_q = max(s[0]
                                                 for s in st["samples"])
                                    if (len(st["samples"]) >= 5
                                            or (len(st["samples"]) >= 3
                                                and best_q >= 0.6 * max(
                                                    args.face_min_size, 60))
                                            or elapsed >= args.id_window):
                                        decide_customer(st)
                                elif elapsed >= 2 * args.id_window:
                                    decide_customer(st)
                        draw_now.append((x1, y1, x2, y2, tid, in_zone,
                                         st["cust"], st["known"],
                                         st["sim"], st["done"]))
                    # track yang hilang dari frame: putuskan sekarang juga
                    # (orangnya sudah lewat pintu), lalu buang state-nya
                    for tid in list(cust_state):
                        if tid not in seen_tids:
                            st = cust_state.pop(tid)
                            if (not st["done"]
                                    and st["zone_since"] is not None
                                    and now_t - st["zone_since"] >= 1.0):
                                decide_customer(st)
                    if len(cust_state) > 500:
                        for tid in list(cust_state):
                            if cust_state[tid]["done"]:
                                del cust_state[tid]
                    cust_draw = draw_now
                    in_zone_now = zone_count
                    dash_state["in_zone"] = in_zone_now
                    dash_state["fps"] = fps_ema

                for (x1, y1, x2, y2, tid, in_zone, cust, known,
                     sim, done) in (cust_draw if need_draw else []):
                    if not in_zone:
                        color = (140, 140, 140)
                        label = f"ID {tid}"
                    elif done and known is not None:
                        color = (255, 200, 0)  # biru muda (BGR)
                        label = f"DIKENAL: {known}"
                        if sim is not None:
                            label += f" {sim * 100:.0f}%"
                    elif done and cust is not None:
                        color = (0, 255, 0)
                        label = f"Customer {cust}"
                        if sim is not None:
                            label += f" {sim * 100:.0f}%"
                    elif done:
                        color = (0, 255, 0)
                        label = "Customer"
                    else:
                        color = (0, 255, 255)
                        label = "mengidentifikasi..."
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4,
                                cv2.LINE_AA)
                    cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                                cv2.LINE_AA)
                day = CustomerDB.today()
                known_today = (len(known_db.seen_day(day))
                               if known_db is not None else 0)
                if need_draw:
                    draw_overlay(frame, [
                        f"Customer hari ini: {cust_db.total(day)}   "
                        f"dikenal (tidak dihitung): {known_today}   "
                        f"di zona: {in_zone_now}",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ])

                if dashboard is not None and frame_no % 2 == 0:
                    # push_frame sendiri menolak encode bila preview mati
                    dashboard.push_frame(frame)
                elif (args.worker_camera_id and preview_on
                        and frame_no % 2 == 0):
                    # Preview worker -> file untuk supervisor. Saat
                    # preview mati cabang ini tidak pernah encode JPEG.
                    ok_jpg, buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if ok_jpg:
                        try:
                            from cameras import preview_path
                            ppath = preview_path(args.runtime_dir,
                                                 args.worker_camera_id)
                            tmp = f"{ppath}.{os.getpid()}.tmp"
                            with open(tmp, "wb") as fh:
                                fh.write(buf.tobytes())
                            os.replace(tmp, ppath)
                        except OSError:
                            pass
                worker_state["in_zone"] = in_zone_now
                worker_state["fps"] = fps_ema

                if time.time() - last_log >= args.log_interval:
                    logger.log_customers(cust_db.total(day), in_zone_now,
                                         known_today)
                    print(f"[{datetime.now():%H:%M:%S}] customer hari ini: "
                          f"{cust_db.total(day)}, dikenal tidak dihitung: "
                          f"{known_today}, di zona: {in_zone_now}")
                    last_log = time.time()

            else:  # occupancy
                if args.line_orientation == "horizontal":
                    line_at = int(h * args.line_pos)
                    cv2.line(frame, (0, line_at), (w, line_at), (0, 200, 255), 2)
                else:
                    line_at = int(w * args.line_pos)
                    cv2.line(frame, (line_at, 0), (line_at, h), (0, 200, 255), 2)

                if do_detect:
                    res = model.track(frame, **track_kw)[0]
                    if res.boxes is not None and res.boxes.id is not None:
                        ids = res.boxes.id.int().cpu().tolist()
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        for tid, box in zip(ids, xyxy):
                            x1, y1, x2, y2 = map(int, box)
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, f"ID {tid}", (x1, max(0, y1 - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (0, 255, 0), 1, cv2.LINE_AA)
                            pos = cy if args.line_orientation == "horizontal" else cx
                            side = 1 if pos > line_at else -1
                            prev = side_of.get(tid)
                            if prev is not None and prev != side:
                                entered = (prev == -1 and side == 1)
                                if args.invert:
                                    entered = not entered
                                if entered:
                                    count_in += 1
                                else:
                                    count_out += 1
                            side_of[tid] = side
                        if len(side_of) > 500:
                            alive = set(ids)
                            for tid in list(side_of):
                                if tid not in alive:
                                    del side_of[tid]

                inside = max(0, count_in - count_out)
                draw_overlay(frame, [
                    f"MASUK: {count_in}   KELUAR: {count_out}   DI DALAM: {inside}",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ], color=(0, 200, 255))

                if time.time() - last_log >= args.log_interval:
                    logger.log_occupancy(count_in, count_out)
                    print(f"[{datetime.now():%H:%M:%S}] masuk {count_in}, "
                          f"keluar {count_out}, di dalam {inside}")
                    last_log = time.time()

            if proc_start is not None:
                perf_tracker.record_frame(
                    latency_ms=(time.perf_counter() - proc_start) * 1000.0)
            if args.worker_camera_id and \
                    time.time() - last_state_write >= 2.0:
                last_state_write = time.time()
                write_worker_state()

            if not args.no_window:
                cv2.imshow("CCTV People Counter (q=keluar, s=snapshot, r=reset)",
                           frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    fn = f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(fn, frame)
                    print(f"Snapshot disimpan: {fn}")
                elif key == ord("r") and args.mode == "occupancy":
                    count_in = count_out = 0
                    side_of.clear()
                    print("Counter direset.")
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna.")
    finally:
        worker_state["connected"] = False
        write_worker_state()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        logger.close()
        if dashboard is not None:
            dashboard.stop()
        if cust_db is not None:
            cust_db.close()
        if known_db is not None:
            known_db.close()
        print(f"Selesai. Log tersimpan di {args.csv}")


if __name__ == "__main__":
    main()
