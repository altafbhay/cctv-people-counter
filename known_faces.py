#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database wajah DIKENAL (known faces) untuk CCTV People Counter.

Wajah yang disimpan manual di sini (karyawan, pemilik, keluarga, dll.)
TIDAK dihitung sebagai customer oleh mode customers. Database ini
PERSISTEN (tidak direset harian seperti customers.db) dan disimpan di
file SQLite terpisah, default known_faces.db.

Cara mengisi:
  1. Taruh foto wajah di folder enrolled/ (nama file = nama orang,
     mis. Budi.jpg, Budi_2.jpg, Sari.png; atau subfolder per orang:
     enrolled/Budi/foto1.jpg), lalu jalankan enroll_faces.bat, ATAU
  2. Dari dashboard web mode customers: tombol "Simpan dikenal" pada
     baris customer (memakai embedding yang sudah tertangkap kamera).

Modul ini sengaja hanya memakai numpy + sqlite3 (tanpa OpenCV /
InsightFace) supaya logika pencocokannya bisa diuji terpisah.
Deteksi wajah dari foto enrollment ada di enroll_faces.py.
"""

import os
import re
import sqlite3
import threading
from datetime import datetime

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------
# Fungsi murni (mudah diuji): normalisasi, cosine, rata-rata, pencocokan
# ----------------------------------------------------------------------

def normalize(embedding):
    """Embedding -> vektor satuan float32, atau None bila tidak valid."""
    if embedding is None:
        return None
    emb = np.asarray(embedding, dtype=np.float32).ravel()
    if emb.size == 0 or not np.all(np.isfinite(emb)):
        return None
    n = float(np.linalg.norm(emb))
    if n == 0:
        return None
    return emb / n


def cosine(a, b):
    """Cosine similarity dua embedding (-1..1), 0.0 bila tidak valid."""
    na, nb = normalize(a), normalize(b)
    if na is None or nb is None or na.shape != nb.shape:
        return 0.0
    return float(np.dot(na, nb))


def weighted_average(embeddings, weights=None):
    """Rata-rata embedding (opsional berbobot kualitas) -> vektor satuan.

    Merata-ratakan beberapa foto/frame orang yang sama membuat embedding
    acuan lebih stabil dan akurat daripada satu foto tunggal.
    """
    vecs = []
    ws = []
    for i, emb in enumerate(embeddings):
        v = normalize(emb)
        if v is None:
            continue
        w = 1.0
        if weights is not None and i < len(weights):
            w = float(weights[i])
        if w <= 0:
            continue
        vecs.append(v * w)
        ws.append(w)
    if not vecs:
        return None
    return normalize(np.sum(vecs, axis=0) / sum(ws))


def match_entries(embedding, entries, threshold):
    """Cari entri paling mirip. entries: [(nama, embedding), ...].

    Mengembalikan (nama, similarity) bila similarity >= threshold,
    selain itu None.
    """
    emb = normalize(embedding)
    if emb is None:
        return None
    best_name, best_sim = None, -1.0
    for name, other in entries:
        o = normalize(other)
        if o is None or o.shape != emb.shape:
            continue
        sim = float(np.dot(emb, o))
        if sim > best_sim:
            best_name, best_sim = name, sim
    if best_name is not None and best_sim >= threshold:
        return best_name, best_sim
    return None


def person_name_from_filename(filename):
    """'Budi_2.jpg' -> 'Budi'; 'Sari Dewi-3.png' -> 'Sari Dewi'.

    Akhiran _<angka> / -<angka> / spasi<angka> dianggap nomor foto,
    bukan bagian nama, supaya beberapa foto satu orang tergabung.
    """
    stem = os.path.splitext(os.path.basename(filename))[0].strip()
    stem = re.sub(r"[\s_\-]+\d+$", "", stem).strip()
    return stem


def scan_enrolled_dir(enrolled_dir):
    """Petakan folder enrolled/ -> {nama: [path foto, ...]}.

    Mendukung dua tata letak sekaligus:
      enrolled/Budi.jpg, enrolled/Budi_2.jpg   (nama file = nama orang)
      enrolled/Budi/foto1.jpg, ...             (subfolder = nama orang)
    """
    people = {}
    if not os.path.isdir(enrolled_dir):
        return people
    for entry in sorted(os.listdir(enrolled_dir)):
        full = os.path.join(enrolled_dir, entry)
        if os.path.isdir(full):
            name = entry.strip()
            for fn in sorted(os.listdir(full)):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    people.setdefault(name, []).append(
                        os.path.join(full, fn))
        elif os.path.splitext(entry)[1].lower() in IMAGE_EXTS:
            name = person_name_from_filename(entry)
            if name:
                people.setdefault(name, []).append(full)
    return people


def enrolled_fingerprint(enrolled_dir):
    """Sidik jari isi folder enrolled/ (nama+ukuran+mtime tiap foto).

    Dipakai mode customers untuk tahu apakah database perlu dibangun
    ulang saat start, tanpa memproses foto yang tidak berubah.
    """
    parts = []
    for name, paths in sorted(scan_enrolled_dir(enrolled_dir).items()):
        for path in paths:
            try:
                st = os.stat(path)
                parts.append(f"{name}|{os.path.basename(path)}|"
                             f"{st.st_size}|{int(st.st_mtime)}")
            except OSError:
                continue
    return ";".join(parts)


def pose_offset(kps):
    """Seberapa miring wajah dari 5 titik landmark InsightFace.

    kps: [[x,y] mata kiri, mata kanan, hidung, mulut kiri, mulut kanan].
    Mengembalikan offset hidung terhadap titik tengah mata, dinormalkan
    jarak antar-mata. 0 = menghadap lurus ke kamera; >0.6 kira-kira
    profil samping (embedding-nya kurang bisa dipercaya). None bila
    landmark tidak tersedia.
    """
    if kps is None:
        return None
    try:
        pts = np.asarray(kps, dtype=np.float32)
        if pts.shape != (5, 2):
            return None
        eye_mid = (pts[0] + pts[1]) / 2.0
        eye_dist = float(np.linalg.norm(pts[1] - pts[0]))
        if eye_dist < 1.0:
            return None
        return abs(float(pts[2][0] - eye_mid[0])) / eye_dist
    except Exception:
        return None


# ----------------------------------------------------------------------
# Kelola file foto enrolled/ dari dashboard (v6): nama aman, penamaan
# unik, daftar foto, hapus foto/orang. Semua path divalidasi supaya
# tidak bisa keluar dari folder enrolled/ (path traversal).
# ----------------------------------------------------------------------

# Ekstensi yang diterima untuk upload dari dashboard (lebih sempit dari
# IMAGE_EXTS folder: bmp tidak diterima sebagai upload).
UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}


def sanitize_person_name(name):
    """Bersihkan nama karyawan untuk dipakai sebagai nama file.

    Membuang pemisah path dan karakter terlarang Windows, merapikan
    spasi, membuang akhiran nomor foto (_2, -3, " 4") supaya nama
    hasil upload tetap tergabung sebagai satu orang, dan menolak nama
    kosong / nama device Windows (CON, NUL, ...). Mengembalikan nama
    bersih atau None bila tidak valid.
    """
    if name is None:
        return None
    cleaned = str(name).strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', " ", cleaned)
    # Buang token titik murni (sisa "../" dsb.) supaya tidak ada
    # segmen ".." yang menyamar jadi bagian nama.
    cleaned = " ".join(tok for tok in cleaned.split()
                       if tok.strip("."))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = re.sub(r"[\s_\-]+\d+$", "", cleaned).strip(" .")
    if not cleaned or cleaned.upper() in _WINDOWS_RESERVED:
        return None
    return cleaned[:60].strip(" .") or None


def next_enrolled_filename(enrolled_dir, name, ext):
    """Nama file berikutnya untuk satu orang, mengikuti konvensi v5:
    Budi.jpg, lalu Budi_2.jpg, Budi_3.jpg, ... (tidak menimpa file
    yang sudah ada, termasuk di subfolder orang itu)."""
    ext = ext.lower()
    if ext not in UPLOAD_EXTS:
        raise ValueError(f"ekstensi tidak didukung: {ext}")
    person_files = [os.path.basename(p)
                    for p in scan_enrolled_dir(enrolled_dir).get(name, [])]
    existing = {fn.lower() for fn in person_files}
    # Juga hindari tabrakan dengan file orang lain di folder utama.
    if os.path.isdir(enrolled_dir):
        existing |= {fn.lower() for fn in os.listdir(enrolled_dir)
                     if os.path.isfile(os.path.join(enrolled_dir, fn))}
    if not person_files:
        candidate = f"{name}{ext}"
        if candidate.lower() not in existing:
            return candidate
    # Sudah punya foto: nomor berikutnya dari nomor terbesar yang ada
    # (file tanpa nomor = foto ke-1), apa pun ekstensinya, supaya
    # urutan Budi.jpg, Budi_2.png, Budi_3.jpg tetap rapi.
    numbers = [1]
    for fn in person_files:
        m = re.search(r"[\s_\-](\d+)$",
                      os.path.splitext(fn)[0])
        if m:
            numbers.append(int(m.group(1)))
    n = max(numbers) + 1
    while f"{name}_{n}{ext}".lower() in existing:
        n += 1
    return f"{name}_{n}{ext}"


def list_enrolled_photos(enrolled_dir):
    """[{name, file, path}, ...] semua foto enrolled/ untuk dashboard.

    `path` adalah path relatif POSIX terhadap enrolled_dir (mis.
    "Budi.jpg" atau "Budi/foto1.jpg") — aman dipakai di URL dan
    dikembalikan lagi ke endpoint hapus.
    """
    root = os.path.abspath(enrolled_dir)
    photos = []
    for name, paths in sorted(scan_enrolled_dir(enrolled_dir).items()):
        for path in paths:
            rel = os.path.relpath(os.path.abspath(path), root)
            photos.append({"name": name,
                           "file": os.path.basename(path),
                           "path": rel.replace(os.sep, "/")})
    return photos


def safe_enrolled_path(enrolled_dir, relpath):
    """Path absolut file foto di dalam enrolled/, atau None bila
    relpath mencurigakan (absolut, mengandung .., drive letter,
    ekstensi bukan gambar, atau keluar dari folder)."""
    if not relpath or not isinstance(relpath, str):
        return None
    rel = relpath.replace("\\", "/").strip()
    if (not rel or rel.startswith("/") or ":" in rel
            or any(part in ("", ".", "..") for part in rel.split("/"))):
        return None
    if os.path.splitext(rel)[1].lower() not in IMAGE_EXTS:
        return None
    root = os.path.abspath(enrolled_dir)
    full = os.path.abspath(os.path.join(root, *rel.split("/")))
    if os.path.commonpath([root, full]) != root or full == root:
        return None
    return full


def _person_of_relpath(relpath):
    """Nama orang dari path relatif foto enrolled/."""
    parts = relpath.replace("\\", "/").strip("/").split("/")
    if len(parts) > 1:
        return parts[0]
    return person_name_from_filename(parts[0])


def delete_enrolled_photo(enrolled_dir, relpath):
    """Hapus satu foto enrolled/. Mengembalikan (nama, sisa_foto)
    atau None bila path tidak aman / file tidak ada. Subfolder orang
    yang jadi kosong ikut dibersihkan."""
    full = safe_enrolled_path(enrolled_dir, relpath)
    if full is None or not os.path.isfile(full):
        return None
    name = _person_of_relpath(relpath)
    os.remove(full)
    parent = os.path.dirname(full)
    if parent != os.path.abspath(enrolled_dir):
        try:
            os.rmdir(parent)  # hanya berhasil bila kosong
        except OSError:
            pass
    remaining = len(scan_enrolled_dir(enrolled_dir).get(name, []))
    return name, remaining


def delete_enrolled_person(enrolled_dir, name):
    """Hapus semua foto satu orang dari enrolled/. Mengembalikan
    jumlah foto yang terhapus (0 bila tidak ada)."""
    paths = scan_enrolled_dir(enrolled_dir).get(name, [])
    removed = 0
    for path in paths:
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    sub = os.path.join(enrolled_dir, name)
    if os.path.isdir(sub):
        try:
            os.rmdir(sub)
        except OSError:
            pass
    return removed


# ----------------------------------------------------------------------
# Database SQLite wajah dikenal + catatan kemunculan hari ini
# ----------------------------------------------------------------------

class KnownFaceDB:
    """Wajah dikenal (persisten) + log kemunculan per hari.

    Tabel known_faces : satu baris per orang, embedding rata-rata.
    Tabel known_seen  : kemunculan orang dikenal per hari (untuk
                        dashboard/verifikasi — mereka tidak dihitung
                        sebagai customer, tapi tetap tercatat).
    Tabel meta        : sidik jari folder enrolled/ terakhir dibangun.
    """

    def __init__(self, path):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False,
                                    timeout=10.0)
        self.lock = threading.Lock()
        with self.lock:
            # WAL + busy_timeout: worker multi-kamera (v7) + dashboard
            # supervisor menulis database bersama dari proses terpisah.
            try:
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA busy_timeout=10000")
                self.conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass
        with self.lock, self.conn:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS known_faces (
                       name       TEXT PRIMARY KEY,
                       embedding  BLOB NOT NULL,
                       n_photos   INTEGER NOT NULL DEFAULT 1,
                       source     TEXT,
                       updated_at TEXT
                   )""")
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS known_seen (
                       day        TEXT NOT NULL,
                       name       TEXT NOT NULL,
                       first_seen TEXT NOT NULL,
                       last_seen  TEXT NOT NULL,
                       sightings  INTEGER NOT NULL DEFAULT 1,
                       PRIMARY KEY (day, name)
                   )""")
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS meta (
                       key   TEXT PRIMARY KEY,
                       value TEXT
                   )""")

    # --- CRUD wajah dikenal ---
    def upsert(self, name, embedding, n_photos=1, source="manual",
               merge=True):
        """Simpan/perbarui satu orang.

        merge=True: embedding baru dirata-ratakan dengan yang lama
        (berbobot jumlah foto) — makin banyak foto, makin akurat.
        merge=False: ganti total (dipakai saat membangun ulang dari
        folder enrolled/, supaya foto yang dihapus ikut hilang).
        """
        emb = normalize(embedding)
        if emb is None or not name:
            return False
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            row = self.conn.execute(
                "SELECT embedding, n_photos FROM known_faces "
                "WHERE name = ?", (name,)).fetchone()
            if row is not None and merge:
                old = np.frombuffer(row[0], dtype=np.float32)
                total = int(row[1]) + int(n_photos)
                merged = weighted_average(
                    [old, emb], weights=[int(row[1]), int(n_photos)])
                if merged is not None:
                    emb, n_photos = merged, total
            with self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO known_faces "
                    "(name, embedding, n_photos, source, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (name, emb.astype(np.float32).tobytes(),
                     int(n_photos), source, now))
        return True

    def remove(self, name):
        with self.lock, self.conn:
            cur = self.conn.execute(
                "DELETE FROM known_faces WHERE name = ?", (name,))
        return cur.rowcount > 0

    def clear_source(self, source):
        """Hapus semua entri dari satu sumber (mis. 'enrolled')."""
        with self.lock, self.conn:
            self.conn.execute(
                "DELETE FROM known_faces WHERE source = ?", (source,))

    def entries(self):
        """[(nama, embedding), ...] semua wajah dikenal."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT name, embedding FROM known_faces "
                "ORDER BY name").fetchall()
        return [(r[0], np.frombuffer(r[1], dtype=np.float32))
                for r in rows]

    def list_people(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT name, n_photos, source, updated_at "
                "FROM known_faces ORDER BY name").fetchall()
        return [{"name": r[0], "n_photos": r[1], "source": r[2],
                 "updated_at": r[3]} for r in rows]

    def match(self, embedding, threshold):
        """(nama, similarity) wajah dikenal terdekat, atau None."""
        return match_entries(embedding, self.entries(), threshold)

    # --- catatan kemunculan (tidak dihitung, tapi tercatat) ---
    def record_seen(self, day, name):
        now = datetime.now().strftime("%H:%M:%S")
        with self.lock, self.conn:
            self.conn.execute(
                """INSERT INTO known_seen
                       (day, name, first_seen, last_seen, sightings)
                   VALUES (?, ?, ?, ?, 1)
                   ON CONFLICT(day, name) DO UPDATE SET
                       last_seen = excluded.last_seen,
                       sightings = sightings + 1""",
                (day, name, now, now))

    def seen_day(self, day):
        with self.lock:
            rows = self.conn.execute(
                "SELECT name, first_seen, last_seen, sightings "
                "FROM known_seen WHERE day = ? ORDER BY first_seen",
                (day,)).fetchall()
        return [{"name": r[0], "first_seen": r[1], "last_seen": r[2],
                 "sightings": r[3]} for r in rows]

    # --- meta (sidik jari folder enrolled) ---
    def get_meta(self, key, default=None):
        with self.lock:
            row = self.conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key, value):
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (key, value))

    def close(self):
        with self.lock:
            self.conn.close()
