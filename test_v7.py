#!/usr/bin/env python3
"""Unit test v7: background hemat (preview tanpa encode) +
multi-kamera (config, masking, endpoint, supervisor worker palsu).

Tanpa GPU/kamera/InsightFace: cv2 di-stub dengan penghitung imencode.
Jalankan: python test_v7.py
"""
import json
import os
import sys
import tempfile
import types
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ENCODE_CALLS = {"n": 0}


def _imencode(ext, frame, params=None):
    ENCODE_CALLS["n"] += 1
    return True, np.frombuffer(b"\xff\xd8\xffFAKEJPEG", dtype=np.uint8)


cv2_stub = types.ModuleType("cv2")
cv2_stub.IMREAD_COLOR = 1
cv2_stub.IMWRITE_JPEG_QUALITY = 1
cv2_stub.imencode = _imencode
cv2_stub.imdecode = lambda data, flags: None
cv2_stub.imread = lambda path, flags=None: None
sys.modules["cv2"] = cv2_stub

from cameras import (CameraStore, ControlWatcher, InterProcessLock,  # noqa: E402
                     mask_rtsp_url, parse_legacy_config,
                     sanitize_camera_name, state_path,
                     validate_rtsp_url, write_json_atomic)
import people_counter as pc  # noqa: E402

PASS = []


def check(name, cond):
    assert cond, f"GAGAL: {name}"
    PASS.append(name)
    print(f"  ok: {name}")


URL1 = "rtsp://admin:password-contoh@192.168.1.10:554/cam/realmonitor?channel=1"
URL2 = "rtsp://user:password-contoh2@192.168.1.11:554/stream1"


def test_camera_store(tmp):
    print("== CameraStore ==")
    path = os.path.join(tmp, "cameras.json")
    store = CameraStore(path)
    cam, err = store.add("Pintu Masuk", URL1)
    check("tambah kamera", err is None and cam["id"] == "pintu-masuk")
    check("masked tidak bocor password",
          "password-contoh" not in json.dumps(cam)
          and cam["url_masked"] == "rtsp://192.168.1.10:554/•••")
    cam2, err = store.add("Pintu Belakang", URL2, roi="0.1,0.2,0.9,1.0")
    check("tambah kamera kedua + roi",
          err is None and cam2["roi"] == "0.1,0.2,0.9,1.0")
    _c, err = store.add("Duplikat", URL1)
    check("URL duplikat ditolak", err is not None)
    _c, err = store.add("Jahat", "http://192.168.1.12/stream")
    check("skema non-rtsp ditolak", err is not None)
    _c, err = store.add("Placeholder",
                         "rtsp://USERNAME:PASSWORD@IP_KAMERA:554/x")
    check("placeholder ditolak", err is not None)
    _c, err = store.add("../..", URL2.replace("11", "13"))
    check("nama traversal ditolak", err is not None)
    check("validate ok", validate_rtsp_url(URL1)[0])
    check("mask host saja", mask_rtsp_url(URL1)
          == "rtsp://192.168.1.10:554/•••")
    check("sanitize nama", sanitize_camera_name("  Pintu  Samping ")
          == "Pintu Samping")
    check("toggle off", store.set_enabled("pintu-belakang", False)
          and store.get("pintu-belakang")["enabled"] is False)
    check("toggle on", store.set_enabled("pintu-belakang", True)
          and store.get("pintu-belakang")["enabled"] is True)
    # persisten: store baru membaca file yang sama
    store2 = CameraStore(path)
    check("persisten di cameras.json", len(store2.list()) == 2)
    check("list masked tanpa password",
          "password-contoh" not in json.dumps(store2.list())
          and "password-contoh2" not in json.dumps(store2.list()))
    check("hapus kamera", store2.remove("pintu-belakang")
          and len(store2.list()) == 1)
    check("hapus lagi gagal", store2.remove("pintu-belakang") is False)


def test_legacy_import(tmp):
    print("== Impor config-kamera.txt lama ==")
    cfg = os.path.join(tmp, "config-kamera.txt")
    with open(cfg, "w", encoding="utf-8") as fh:
        fh.write("# URL RTSP kamera\n# jangan dibagikan\n"
                  + URL1 + "\n")
    check("parse legacy", parse_legacy_config(open(cfg).read()) == URL1)
    store = CameraStore(os.path.join(tmp, "cameras2.json"))
    cam = store.import_legacy_config(cfg, default_name="Pintu Masuk")
    check("impor jadi kamera pertama",
          cam is not None and cam["id"] == "pintu-masuk"
          and "password-contoh" not in json.dumps(cam))
    check("impor kedua tidak dobel",
          store.import_legacy_config(cfg) is None
          and len(store.list()) == 1)


def test_preview_gate(tmp):
    print("== Preview mati = tanpa encode JPEG ==")
    db = pc.CustomerDB(os.path.join(tmp, "customers.db"))
    state = {"jpeg": None, "in_zone": 0, "fps": 0.0}
    dash = pc.Dashboard(db, os.path.join(tmp, "faces"), "Pintu", 0.5,
                        state, preview_enabled=False)
    ENCODE_CALLS["n"] = 0
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    check("push_frame ditolak saat preview mati",
          dash.push_frame(frame) is False)
    check("tidak ada encode JPEG", ENCODE_CALLS["n"] == 0)
    dash.set_preview(True)
    check("push_frame jalan saat preview nyala",
          dash.push_frame(frame) is True and ENCODE_CALLS["n"] == 1)
    dash.set_preview(False)
    check("jpeg dibersihkan saat preview dimatikan",
          state["jpeg"] is None)
    db.close()


def test_profile():
    print("== Profil hemat / background ==")
    old_argv = sys.argv
    try:
        sys.argv = ["people_counter.py", "--background",
                    "--profile", "hemat"]
        args = pc.parse_args()
        preview = pc.apply_profile(args)
        check("background: tanpa jendela", args.no_window is True)
        check("background: preview mati default", preview is False)
        check("hemat: process-every 4", args.process_every == 4)
        check("hemat: imgsz 640", args.imgsz == 640)
        check("hemat: face-det-size 640", args.face_det_size == 640)
        sys.argv = ["people_counter.py", "--profile", "hemat",
                    "--imgsz", "960", "--preview"]
        args = pc.parse_args()
        preview = pc.apply_profile(args)
        check("nilai eksplisit tidak ditimpa hemat", args.imgsz == 960)
        check("--preview eksplisit menang", preview is True)
        sys.argv = ["people_counter.py"]
        args = pc.parse_args()
        check("normal: preview nyala default",
              pc.apply_profile(args) is True)
    finally:
        sys.argv = old_argv


def test_customer_db_camera(tmp):
    print("== CustomerDB bersama + kamera asal ==")
    db = pc.CustomerDB(os.path.join(tmp, "shared.db"))
    day = pc.CustomerDB.today()
    emb = np.ones(512, dtype=np.float32)
    db.register(day, 1, None, emb, no_face=False, camera="pintu-masuk")
    db.register(day, 2, None, emb, no_face=False,
                camera="pintu-belakang")
    check("total outlet bersama", db.total(day) == 2)
    check("total per kamera",
          db.total_camera(day, "pintu-masuk") == 1
          and db.total_camera(day, "pintu-belakang") == 1)
    db.touch(day, 1, camera="pintu-belakang")
    row = db.list_day(day)[0]
    check("last_camera tercatat", row["last_camera"] == "pintu-belakang")
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    check("WAL aktif", str(mode).lower() == "wal")
    db.close()
    with InterProcessLock(os.path.join(tmp, "x.lock")) as lock:
        check("lock antar-proses didapat", lock.acquired)


def test_dashboard_endpoints(tmp):
    print("== Endpoint dashboard kamera/preview ==")
    db = pc.CustomerDB(os.path.join(tmp, "dash.db"))
    store = CameraStore(os.path.join(tmp, "dash-cameras.json"))
    store.add("Pintu Masuk", URL1)
    state = {"jpeg": None, "in_zone": 2, "fps": 10.0,
             "camera_id": "pintu-masuk"}
    dash = pc.Dashboard(db, os.path.join(tmp, "faces"), "Pintu Masuk",
                        0.5, state, camera_store=store,
                        preview_enabled=False)
    dash.start(0)
    port = dash.httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        def post(path, payload):
            req = urllib.request.Request(
                base + path, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST")
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        code, data = post("/api/cameras/add",
                          {"name": "Gudang", "url": URL2})
        check("POST tambah kamera", code == 200 and data["ok"])
        check("respons tanpa password",
              "password-contoh2" not in json.dumps(data))
        code, data = post("/api/cameras/add",
                          {"name": "X", "url": "http://evil/x"})
        check("POST URL non-rtsp ditolak", code == 400)
        code, data = post("/api/cameras/toggle",
                          {"id": "gudang", "enabled": False})
        check("POST toggle kamera",
              code == 200 and data["camera"]["enabled"] is False)
        code, data = post("/api/preview", {"enabled": True})
        check("POST preview nyala",
              code == 200 and data["preview_enabled"] is True
              and dash.preview_enabled is True)
        with urllib.request.urlopen(base + "/api/cameras") as resp:
            data = json.loads(resp.read())
        check("GET /api/cameras masked",
              len(data["cameras"]) == 2
              and "password-contoh" not in json.dumps(data))
        with urllib.request.urlopen(base + "/api/customers") as resp:
            data = json.loads(resp.read())
        check("/api/customers membawa cameras",
              len(data["cameras"]) == 2 and "preview_enabled" in data)
        code, data = post("/api/cameras/delete", {"id": "gudang"})
        check("POST hapus kamera", code == 200 and data["ok"])
        code, _data = post("/api/cameras/delete", {"id": "gudang"})
        check("hapus kamera tidak ada = 404", code == 404)
        # stream preview mati -> 404, bukan MJPEG kosong
        post("/api/preview", {"enabled": False})
        try:
            urllib.request.urlopen(base + "/stream.mjpg?cam=pintu-masuk")
            check("stream preview mati 404", False)
        except urllib.error.HTTPError as e:
            check("stream preview mati 404", e.code == 404)
    finally:
        dash.stop()
        db.close()


class FakeProc:
    def __init__(self, cmd, env=None, **kw):
        self.cmd = cmd
        self.env = env or {}
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def test_supervisor_fake_worker(tmp):
    print("== Supervisor + worker palsu ==")
    import time as _time
    store = CameraStore(os.path.join(tmp, "sup-cameras.json"))
    store.add("Pintu Masuk", URL1)
    store.add("Gudang", URL2)
    db = pc.CustomerDB(os.path.join(tmp, "sup.db"))
    sys.argv = ["people_counter.py", "--multi", "--background",
                "--profile", "hemat", "--runtime-dir",
                os.path.join(tmp, "runtime"), "--cameras-file",
                os.path.join(tmp, "sup-cameras.json"), "--db",
                os.path.join(tmp, "sup.db")]
    args = pc.parse_args()
    preview = pc.apply_profile(args)
    sup = pc.Supervisor(args, store, db, preview_default=preview)
    spawned = []
    orig_popen = pc.subprocess.Popen

    def fake_popen(cmd, env=None, **kw):
        proc = FakeProc(cmd, env=env, **kw)
        spawned.append(proc)
        return proc

    pc.subprocess.Popen = fake_popen
    try:
        sup.sync_workers()
        check("worker per kamera aktif dijalankan", len(spawned) == 2)
        check("URL lewat env, bukan argv",
              all("password-contoh" not in " ".join(p.cmd)
                  and "password-contoh2" not in " ".join(p.cmd)
                  for p in spawned)
              and {p.env.get("CCTV_RTSP_URL") for p in spawned}
              == {URL1, URL2})
        check("worker background hemat tanpa preview",
              all("--no-window" in p.cmd and "--no-preview" in p.cmd
                  for p in spawned))
        # heartbeat worker -> status terhubung
        write_json_atomic(
            state_path(args.runtime_dir, "pintu-masuk"),
            {"ts": _time.time(), "connected": True, "in_zone": 3,
             "fps": 12.0, "perf": {"process_fps": 6.0}})
        snap = {c["id"]: c for c in sup.cameras_snapshot()}
        check("status terhubung dari heartbeat",
              snap["pintu-masuk"]["status"] == "terhubung"
              and snap["pintu-masuk"]["in_zone"] == 3)
        check("preview mati default background",
              snap["pintu-masuk"]["preview_enabled"] is False)
        # nyalakan preview satu kamera -> file kontrol berubah
        sup.set_preview(True, "pintu-masuk")
        watcher = ControlWatcher(args.runtime_dir, "pintu-masuk",
                                 preview_default=False)
        check("kontrol preview sampai ke worker",
              watcher.preview_enabled is True)
        # preview jpeg dari file worker
        from cameras import preview_path
        ppath = preview_path(args.runtime_dir, "pintu-masuk")
        os.makedirs(os.path.dirname(ppath), exist_ok=True)
        with open(ppath, "wb") as fh:
            fh.write(b"\xff\xd8\xffPREVIEW")
        jpeg, _marker = sup.preview_jpeg("pintu-masuk")
        check("preview jpeg dibaca supervisor",
              jpeg == b"\xff\xd8\xffPREVIEW")
        # matikan kamera -> worker stop
        sup.stop_worker("gudang")
        check("worker kamera dimatikan",
              "gudang" not in sup.workers)
        sup.shutdown()
        check("shutdown menghentikan semua worker",
              len(sup.workers) == 0)
    finally:
        pc.subprocess.Popen = orig_popen
        db.close()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_camera_store(tmp)
        test_legacy_import(tmp)
        test_preview_gate(tmp)
        test_profile()
        test_customer_db_camera(tmp)
        test_dashboard_endpoints(tmp)
        test_supervisor_fake_worker(tmp)
    print(f"\nSEMUA LULUS ({len(PASS)} pemeriksaan)")


if __name__ == "__main__":
    main()
