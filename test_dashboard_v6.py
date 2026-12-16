#!/usr/bin/env python3
"""Unit test fitur v6: panel performa + kelola foto karyawan dashboard.

Tanpa GPU/kamera/InsightFace: cv2 di-stub, face_app palsu mengenali
"wajah" dari penanda bytes. Jalankan: python test_dashboard_v6.py
"""
import json
import os
import sys
import tempfile
import types
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# --- stub cv2 sebelum people_counter / enroll_faces diimpor ---
class _FakeImg:
    """Gambar palsu: membawa penanda apakah ada wajahnya."""

    def __init__(self, has_face):
        self.has_face = has_face
        self.shape = (200, 200, 3)
        self.size = 200 * 200 * 3


def _imdecode(data, flags):
    raw = bytes(np.asarray(data, dtype=np.uint8).tobytes())
    if raw[:3] != b"\xff\xd8\xff" and raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return _FakeImg(b"FACE" in raw)


def _imread(path, flags=None):
    with open(path, "rb") as fh:
        raw = fh.read()
    return _FakeImg(b"FACE" in raw)


cv2_stub = types.ModuleType("cv2")
cv2_stub.IMREAD_COLOR = 1
cv2_stub.IMWRITE_JPEG_QUALITY = 1
cv2_stub.imdecode = _imdecode
cv2_stub.imread = _imread
sys.modules.setdefault("cv2", cv2_stub)
# Paksa stub walau cv2 asli terpasang, supaya tes deterministik.
sys.modules["cv2"] = cv2_stub

from known_faces import (KnownFaceDB, delete_enrolled_person,  # noqa: E402
                         delete_enrolled_photo, list_enrolled_photos,
                         next_enrolled_filename, safe_enrolled_path,
                         sanitize_person_name, scan_enrolled_dir)
from perf_stats import (PerfTracker, SystemMonitor,  # noqa: E402
                        parse_nvidia_smi_csv, percentile)
import people_counter as pc  # noqa: E402

rng = np.random.default_rng(7)
BUDI_VEC = rng.normal(size=512).astype(np.float32)
BUDI_VEC /= np.linalg.norm(BUDI_VEC)


class FakeFace:
    bbox = (50.0, 50.0, 150.0, 150.0)
    det_score = 0.95
    normed_embedding = BUDI_VEC
    embedding = BUDI_VEC
    kps = None


class FakeFaceApp:
    """Wajah terdeteksi hanya bila gambar berpenanda FACE."""

    def get(self, img):
        return [FakeFace()] if getattr(img, "has_face", False) else []


JPEG_FACE = b"\xff\xd8\xff\xe0" + b"FACE" + b"\x00" * 64
JPEG_NO_FACE = b"\xff\xd8\xff\xe0" + b"XXXX" + b"\x00" * 64
PNG_FACE = b"\x89PNG\r\n\x1a\n" + b"FACE" + b"\x00" * 64


def test_sanitize_name():
    assert sanitize_person_name("Budi") == "Budi"
    assert sanitize_person_name("  Sari   Dewi ") == "Sari Dewi"
    assert sanitize_person_name("../../etc/passwd") == "etc passwd"
    assert sanitize_person_name("Budi/../../x") == "Budi x"
    assert sanitize_person_name('a<b>c:d"e/f\\g|h?i*j') == "a b c d e f g h i j"
    assert sanitize_person_name("Budi_2") == "Budi"
    assert sanitize_person_name("Budi 3") == "Budi"
    assert sanitize_person_name("") is None
    assert sanitize_person_name("   ") is None
    assert sanitize_person_name("...") is None
    assert sanitize_person_name("CON") is None
    assert sanitize_person_name(None) is None
    print("OK sanitasi nama")


def test_next_filename_and_listing():
    with tempfile.TemporaryDirectory() as d:
        assert next_enrolled_filename(d, "Budi", ".jpg") == "Budi.jpg"
        open(os.path.join(d, "Budi.jpg"), "wb").write(JPEG_FACE)
        assert next_enrolled_filename(d, "Budi", ".jpg") == "Budi_2.jpg"
        open(os.path.join(d, "Budi_2.jpg"), "wb").write(JPEG_FACE)
        open(os.path.join(d, "Budi_4.png"), "wb").write(PNG_FACE)
        # Nomor berikutnya sesudah nomor terbesar (4), apa pun ekstensi
        nxt = next_enrolled_filename(d, "Budi", ".jpg")
        assert nxt == "Budi_5.jpg", nxt
        assert next_enrolled_filename(d, "Budi", ".png") == "Budi_5.png"
        os.makedirs(os.path.join(d, "Sari"))
        open(os.path.join(d, "Sari", "foto1.jpg"), "wb").write(JPEG_FACE)
        photos = list_enrolled_photos(d)
        assert [p["path"] for p in photos] == [
            "Budi.jpg", "Budi_2.jpg", "Budi_4.png", "Sari/foto1.jpg"]
        assert photos[-1]["name"] == "Sari"
    print("OK penamaan unik + daftar foto")


def test_safe_path_and_delete():
    with tempfile.TemporaryDirectory() as d:
        enrolled = os.path.join(d, "enrolled")
        os.makedirs(os.path.join(enrolled, "Sari"))
        open(os.path.join(enrolled, "Budi.jpg"), "wb").write(JPEG_FACE)
        open(os.path.join(enrolled, "Budi_2.jpg"), "wb").write(JPEG_FACE)
        open(os.path.join(enrolled, "Sari", "foto1.jpg"),
             "wb").write(JPEG_FACE)
        secret = os.path.join(d, "secret.jpg")
        open(secret, "wb").write(b"rahasia")

        assert safe_enrolled_path(enrolled, "Budi.jpg")
        assert safe_enrolled_path(enrolled, "Sari/foto1.jpg")
        for bad in ["../secret.jpg", "Sari/../../secret.jpg",
                    "/etc/passwd.jpg", "C:\\secret.jpg", "..\\secret.jpg",
                    "Budi.txt", "", ".", "Sari//foto1.jpg"]:
            assert safe_enrolled_path(enrolled, bad) is None, bad

        # Hapus satu foto: sisa terhitung, file lain utuh
        assert delete_enrolled_photo(enrolled, "Budi.jpg") == ("Budi", 1)
        assert delete_enrolled_photo(enrolled, "../secret.jpg") is None
        assert os.path.exists(secret)
        # Hapus foto subfolder: subfolder kosong dibersihkan
        assert delete_enrolled_photo(
            enrolled, "Sari/foto1.jpg") == ("Sari", 0)
        assert not os.path.isdir(os.path.join(enrolled, "Sari"))
        # Hapus per orang
        assert delete_enrolled_person(enrolled, "Budi") == 1
        assert scan_enrolled_dir(enrolled) == {}
        assert delete_enrolled_person(enrolled, "Budi") == 0
    print("OK path aman + hapus foto/orang")


def test_parse_nvidia_smi():
    gpu = parse_nvidia_smi_csv(
        "NVIDIA GeForce GTX 1060 6GB, 37, 1234, 6144, 55\n")
    assert gpu == {"name": "NVIDIA GeForce GTX 1060 6GB",
                   "util_percent": 37.0, "vram_used_mb": 1234.0,
                   "vram_total_mb": 6144.0, "temp_c": 55.0}, gpu
    gpu = parse_nvidia_smi_csv("Some GPU, [N/A], 100, 2048, [N/A]")
    assert gpu["util_percent"] is None and gpu["temp_c"] is None
    assert parse_nvidia_smi_csv("") is None
    assert parse_nvidia_smi_csv("bukan csv gpu") is None
    print("OK parsing nvidia-smi")


def test_percentile_and_tracker():
    assert percentile([], 50) is None
    assert percentile([10], 95) == 10.0
    vals = list(range(1, 101))  # 1..100
    assert abs(percentile(vals, 50) - 50.5) < 1e-9
    assert abs(percentile(vals, 95) - 95.05) < 1e-9

    tracker = PerfTracker(window_s=10.0)
    for i in range(101):
        tracker.record_frame(latency_ms=float(i + 1), now=1000.0 + i * 0.1)
    snap = tracker.snapshot(now=1010.0)
    assert abs(snap["process_fps"] - 10.0) < 0.2, snap
    assert abs(snap["latency_p50_ms"] - 51.0) < 1e-9, snap
    assert abs(snap["latency_p95_ms"] - 96.0) < 1e-9, snap
    # Frame lama di luar jendela tidak dihitung FPS-nya
    assert tracker.snapshot(now=2000.0)["process_fps"] == 0.0
    print("OK persentil + FPS/latensi tracker")


def test_system_monitor_degrades():
    mon = SystemMonitor(cache_s=60.0)
    data = mon.sample()
    assert set(data) == {"cpu_percent", "ram_used_mb",
                         "ram_total_mb", "gpu"}
    # Di VM Linux RAM terbaca; GPU boleh None (tidak crash).
    assert data["ram_total_mb"] is None or data["ram_total_mb"] > 0
    assert data["gpu"] is None or "name" in data["gpu"]
    # Cache: sampel kedua objek yang sama
    assert mon.sample() is data
    print("OK system monitor degradasi anggun")


def test_multipart_and_magic():
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="name"\r\n\r\n'
        "Budi\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="photo"; '
        'filename="budi.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + JPEG_FACE + f"\r\n--{boundary}--\r\n".encode()
    fields = pc.parse_multipart(
        body, f"multipart/form-data; boundary={boundary}")
    assert fields["name"]["data"] == b"Budi"
    assert fields["photo"]["filename"] == "budi.jpg"
    assert fields["photo"]["data"] == JPEG_FACE
    assert pc.parse_multipart(b"", "text/plain") == {}

    assert pc.image_ext_from_magic(JPEG_FACE) == ".jpg"
    assert pc.image_ext_from_magic(PNG_FACE) == ".png"
    assert pc.image_ext_from_magic(
        b"RIFF\x00\x00\x00\x00WEBPxxxx") == ".webp"
    assert pc.image_ext_from_magic(b"GIF89a....") is None
    assert pc.image_ext_from_magic(b"") is None
    print("OK multipart + magic bytes")


def _make_dashboard(tmp):
    cust_db = pc.CustomerDB(os.path.join(tmp, "customers.db"))
    known_db = KnownFaceDB(os.path.join(tmp, "known.db"))
    enrolled = os.path.join(tmp, "enrolled")
    os.makedirs(enrolled, exist_ok=True)
    dash = pc.Dashboard(cust_db, os.path.join(tmp, "faces"), "Pintu",
                        0.5, {"jpeg": None, "in_zone": 0, "fps": 0.0},
                        known_db=known_db, enrolled_dir=enrolled,
                        face_app=FakeFaceApp(),
                        perf_tracker=PerfTracker())
    return dash, cust_db, known_db, enrolled


def test_dashboard_upload_delete_logic():
    with tempfile.TemporaryDirectory() as tmp:
        dash, cust_db, known_db, enrolled = _make_dashboard(tmp)
        day = pc.CustomerDB.today()
        # Hitungan hari ini yang tidak boleh disentuh hapus karyawan
        cust_db.register(day, 1, None, BUDI_VEC, no_face=False)
        known_db.record_seen(day, "Budi")

        # Upload tanpa wajah ditolak, tidak ada file tersimpan
        code, res = dash.handle_upload_photo("Budi", JPEG_NO_FACE)
        assert code == 400 and not res["ok"], res
        assert "wajah" in res["error"]
        assert os.listdir(enrolled) == []
        assert known_db.list_people() == []

        # Bukan gambar / nama traversal / terlalu besar
        code, res = dash.handle_upload_photo("Budi", b"bukan gambar")
        assert code == 400 and not res["ok"]
        code, res = dash.handle_upload_photo(
            "../../jahat", JPEG_FACE)
        assert code == 200 and res["name"] == "jahat", res
        assert os.path.isfile(os.path.join(enrolled, "jahat.jpg"))
        dash.handle_delete_person("jahat")

        # Upload valid: tersimpan + langsung dikenali (DB terisi)
        code, res = dash.handle_upload_photo("Budi", JPEG_FACE)
        assert code == 200 and res["file"] == "Budi.jpg", res
        assert res["n_photos"] == 1
        hit = known_db.match(BUDI_VEC, 0.45)
        assert hit is not None and hit[0] == "Budi", hit

        # Upload kedua: penamaan _2, rata-rata 2 foto
        code, res = dash.handle_upload_photo("Budi", PNG_FACE)
        assert code == 200 and res["file"] == "Budi_2.png", res
        assert res["n_photos"] == 2
        people = known_db.list_people()
        assert people[0]["n_photos"] == 2, people

        # Hapus satu foto: DB dibangun ulang dari sisa
        code, res = dash.handle_delete_photo("Budi_2.png")
        assert code == 200 and res["remaining"] == 1, res
        assert known_db.list_people()[0]["n_photos"] == 1
        assert known_db.match(BUDI_VEC, 0.45) is not None

        # Path traversal pada hapus ditolak
        code, res = dash.handle_delete_photo("../known.db")
        assert code == 404 and not res["ok"]

        # Hapus karyawan: foto + DB hilang, tidak lagi dikenali,
        # hitungan hari ini & catatan kemunculan tetap ada
        code, res = dash.handle_delete_person("Budi")
        assert code == 200 and res["removed_files"] == 1, res
        assert os.listdir(enrolled) == []
        assert known_db.list_people() == []
        assert known_db.match(BUDI_VEC, 0.45) is None
        assert cust_db.total(day) == 1
        assert known_db.seen_day(day)[0]["name"] == "Budi"

        code, res = dash.handle_delete_person("TidakAda")
        assert code == 404 and not res["ok"]
        cust_db.close()
        known_db.close()
    print("OK logika upload/hapus dashboard")


def test_dashboard_http_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        dash, cust_db, known_db, enrolled = _make_dashboard(tmp)
        dash.perf_tracker.record_frame(latency_ms=42.0)
        dash.start(0)  # port ephemeral
        port = dash.httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            # Halaman utama memuat panel performa + form upload
            html = urllib.request.urlopen(base + "/").read().decode()
            assert "Performa komputer" in html
            assert "Tambah foto wajah" in html

            # Upload multipart valid lewat HTTP
            boundary = "----testboundary"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="name"\r\n\r\n'
                "Budi\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="photo"; '
                'filename="x.jpg"\r\n\r\n'
            ).encode() + JPEG_FACE + f"\r\n--{boundary}--\r\n".encode()
            req = urllib.request.Request(
                base + "/api/known/upload", data=body, method="POST",
                headers={"Content-Type":
                         f"multipart/form-data; boundary={boundary}"})
            res = json.loads(urllib.request.urlopen(req).read())
            assert res["ok"] and res["file"] == "Budi.jpg", res

            # Upload tanpa wajah -> 400 dengan pesan jelas
            body2 = body.replace(b"FACE", b"XXXX")
            req = urllib.request.Request(
                base + "/api/known/upload", data=body2, method="POST",
                headers={"Content-Type":
                         f"multipart/form-data; boundary={boundary}"})
            try:
                urllib.request.urlopen(req)
                raise AssertionError("seharusnya 400")
            except urllib.error.HTTPError as e:
                res = json.loads(e.read())
                assert e.code == 400 and "wajah" in res["error"], res
            assert sorted(os.listdir(enrolled)) == ["Budi.jpg"]

            # /api/customers membawa perf + daftar foto
            data = json.loads(
                urllib.request.urlopen(base + "/api/customers").read())
            assert data["perf"]["latency_p50_ms"] == 42.0, data["perf"]
            assert "cpu_percent" in data["perf"]
            assert "gpu" in data["perf"]
            assert data["known_photos"][0]["path"] == "Budi.jpg"
            assert data["known_people"][0]["name"] == "Budi"

            # Thumbnail bisa diambil; traversal tidak
            thumb = urllib.request.urlopen(
                base + "/enrolled/Budi.jpg").read()
            assert thumb == JPEG_FACE
            try:
                urllib.request.urlopen(base + "/enrolled/../known.db")
                raise AssertionError("seharusnya 404")
            except urllib.error.HTTPError as e:
                assert e.code == 404

            # Hapus foto lewat POST JSON
            req = urllib.request.Request(
                base + "/api/known/photo/delete",
                data=json.dumps({"path": "Budi.jpg"}).encode(),
                method="POST",
                headers={"Content-Type": "application/json"})
            res = json.loads(urllib.request.urlopen(req).read())
            assert res["ok"] and res["remaining"] == 0, res
            assert known_db.list_people() == []
        finally:
            dash.stop()
            cust_db.close()
            known_db.close()
    print("OK endpoint HTTP dashboard")


if __name__ == "__main__":
    test_sanitize_name()
    test_next_filename_and_listing()
    test_safe_path_and_delete()
    test_parse_nvidia_smi()
    test_percentile_and_tracker()
    test_system_monitor_degrades()
    test_multipart_and_magic()
    test_dashboard_upload_delete_logic()
    test_dashboard_http_endpoints()
    print("\nSemua test v6 lulus.")
