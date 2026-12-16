#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simpan wajah manual (enrollment) untuk CCTV People Counter.

Wajah yang tersimpan di sini TIDAK dihitung sebagai customer oleh mode
customers — cocok untuk karyawan, pemilik, dan orang dalam lainnya.

Cara pakai (Windows, paling praktis):
  1. Taruh foto wajah di folder enrolled\\ di sebelah file ini.
     Nama file = nama orang. Beberapa foto per orang lebih akurat:
         enrolled\\Budi.jpg
         enrolled\\Budi_2.jpg
         enrolled\\Budi_3.jpg
         enrolled\\Sari Dewi.png
     Atau subfolder per orang:
         enrolled\\Budi\\foto1.jpg
         enrolled\\Budi\\foto2.jpg
     Tips foto: wajah menghadap kamera, terang, tidak buram, satu wajah
     per foto, idealnya 3-5 foto dari sudut/jarak berbeda (termasuk
     foto dari kamera CCTV itu sendiri bila ada).
  2. Klik dua kali enroll_faces.bat (atau: python enroll_faces.py).
     Script membaca semua foto, mengambil embedding wajah terbesar di
     tiap foto, merata-ratakannya per orang, dan menyimpannya ke
     known_faces.db.
  3. Jalankan run_customers.bat seperti biasa. Orang yang dikenal akan
     berlabel "DIKENAL: <nama>" dan tidak menambah hitungan customer;
     kemunculannya tetap tercatat di dashboard.

Catatan:
  - Mode customers juga otomatis membangun ulang database ini saat
    start bila isi folder enrolled\\ berubah, jadi langkah 2 sebenarnya
    opsional — tapi menjalankannya manual berguna untuk memeriksa foto
    mana yang berhasil/gagal terbaca wajahnya.
  - Menghapus orang: hapus fotonya dari enrolled\\ lalu jalankan ulang
    script ini, atau: python enroll_faces.py --remove "Budi"
  - Melihat daftar tersimpan: python enroll_faces.py --list
  - Wajah yang disimpan lewat tombol dashboard TIDAK ikut terhapus saat
    script ini dijalankan ulang.
"""

import argparse
import os
import sys

import numpy as np

from known_faces import (KnownFaceDB, enrolled_fingerprint,
                         scan_enrolled_dir, weighted_average)


def load_face_app(face_model="buffalo_l", det_size=1280, device="auto"):
    """Muat InsightFace (deteksi + recognition), GPU bila tersedia.

    det_size besar (1280) dipakai di enrollment karena ini proses
    sekali jalan dari foto diam — akurasi maksimal, kecepatan tidak
    penting. Di mode customers live dipakai det_size lebih kecil.
    """
    try:
        from insightface.app import FaceAnalysis
    except ImportError:
        print("ERROR: insightface belum terpasang. Jalankan "
              "run_customers.bat sekali, atau: "
              "pip install -r requirements-face.txt")
        sys.exit(2)
    providers = ["CPUExecutionProvider"]
    ctx_id = -1
    if device != "cpu":
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                ctx_id = 0
        except Exception:
            pass
    app = FaceAnalysis(name=face_model, providers=providers,
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size),
                det_thresh=0.5)
    return app


def read_image(path):
    """Baca gambar; aman untuk path berkarakter non-ASCII di Windows."""
    import cv2
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        img = None
    return img


def embedding_from_image_bytes(face_app, data):
    """Embedding wajah TERBESAR dari bytes gambar (upload dashboard).

    Mengembalikan (embedding, info) atau (None, alasan_gagal).
    """
    import cv2
    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        return None, "file tidak terbaca sebagai gambar"
    return _embedding_from_img(face_app, img)


def embedding_from_photo(face_app, path):
    """Embedding wajah TERBESAR di satu foto.

    Mengembalikan (embedding, info) atau (None, alasan_gagal).
    """
    img = read_image(path)
    if img is None:
        return None, "file tidak terbaca sebagai gambar"
    return _embedding_from_img(face_app, img)


def _embedding_from_img(face_app, img):
    faces = face_app.get(img)
    if not faces:
        return None, "wajah tidak terdeteksi (coba foto lebih terang/dekat)"
    # Wajah terbesar + paling yakin = subjek foto.
    def rank(f):
        x1, y1, x2, y2 = f.bbox
        return float(f.det_score) * max(0.0, (x2 - x1) * (y2 - y1))
    best = max(faces, key=rank)
    emb = getattr(best, "normed_embedding", None)
    if emb is None:
        emb = getattr(best, "embedding", None)
    if emb is None:
        return None, "embedding gagal dibuat"
    x1, y1, x2, y2 = (int(v) for v in best.bbox)
    info = f"wajah {x2 - x1}x{y2 - y1}px, skor {float(best.det_score):.2f}"
    if len(faces) > 1:
        info += f" (ada {len(faces)} wajah, diambil yang terbesar)"
    return np.asarray(emb, dtype=np.float32), info


def build_from_enrolled(face_app, enrolled_dir, db, verbose=True):
    """Bangun ulang entri sumber 'enrolled' dari folder foto.

    Entri dari dashboard (source='dashboard') tidak disentuh.
    Mengembalikan dict ringkasan {nama: jumlah_foto_ok}.
    """
    people = scan_enrolled_dir(enrolled_dir)
    db.clear_source("enrolled")
    summary = {}
    for name in sorted(people):
        embs = []
        for path in people[name]:
            emb, info = embedding_from_photo(face_app, path)
            if verbose:
                mark = "OK  " if emb is not None else "GAGAL"
                print(f"  [{mark}] {name}: {os.path.basename(path)} "
                      f"— {info}")
            if emb is not None:
                embs.append(emb)
        if embs:
            avg = weighted_average(embs)
            db.upsert(name, avg, n_photos=len(embs), source="enrolled",
                      merge=False)
            summary[name] = len(embs)
        elif verbose:
            print(f"  PERINGATAN: {name} tidak punya foto yang berhasil "
                  f"— orang ini BELUM tersimpan.")
    db.set_meta("enrolled_fingerprint",
                enrolled_fingerprint(enrolled_dir))
    return summary


def rebuild_person_from_enrolled(face_app, enrolled_dir, db, name,
                                 verbose=False):
    """Bangun ulang entri SATU orang dari foto-fotonya di enrolled/.

    Dipakai dashboard (v6) setelah upload/hapus foto supaya perubahan
    langsung berlaku tanpa restart dan tanpa memproses ulang semua
    orang. Foto tersisa dirata-ratakan; bila tidak ada foto (atau
    tidak ada yang terbaca wajahnya) entri orang itu dihapus dari
    database sehingga frame berikutnya tidak lagi mengenalinya.
    Catatan kemunculan hari ini (known_seen) dan hitungan customer
    TIDAK disentuh. Mengembalikan jumlah foto yang berhasil dipakai.
    """
    paths = scan_enrolled_dir(enrolled_dir).get(name, [])
    embs = []
    for path in paths:
        emb, info = embedding_from_photo(face_app, path)
        if verbose:
            mark = "OK  " if emb is not None else "GAGAL"
            print(f"  [{mark}] {name}: {os.path.basename(path)} "
                  f"— {info}")
        if emb is not None:
            embs.append(emb)
    if embs:
        db.upsert(name, weighted_average(embs), n_photos=len(embs),
                  source="enrolled", merge=False)
    else:
        db.remove(name)
    db.set_meta("enrolled_fingerprint",
                enrolled_fingerprint(enrolled_dir))
    return len(embs)


def main():
    p = argparse.ArgumentParser(
        description="Simpan wajah manual dari folder enrolled/ "
                    "(tidak dihitung sebagai customer)")
    p.add_argument("--enrolled-dir", default="enrolled",
                   help="Folder foto wajah. Default enrolled/")
    p.add_argument("--db", default="known_faces.db",
                   help="File database wajah dikenal. "
                        "Default known_faces.db")
    p.add_argument("--face-model", default="buffalo_l",
                   help="Paket model InsightFace. Default buffalo_l "
                        "(harus sama dengan mode customers).")
    p.add_argument("--det-size", type=int, default=1280,
                   help="Resolusi deteksi foto enrollment. Default 1280 "
                        "(akurasi maksimal, sekali jalan).")
    p.add_argument("--device", default="auto",
                   help="auto (GPU bila ada) atau cpu.")
    p.add_argument("--list", action="store_true",
                   help="Tampilkan daftar wajah tersimpan lalu keluar.")
    p.add_argument("--remove", default="",
                   help='Hapus satu orang, mis. --remove "Budi".')
    args = p.parse_args()

    db = KnownFaceDB(args.db)
    try:
        if args.list:
            people = db.list_people()
            if not people:
                print("Belum ada wajah tersimpan.")
            for person in people:
                print(f"- {person['name']} "
                      f"({person['n_photos']} foto, "
                      f"sumber: {person['source']}, "
                      f"diperbarui: {person['updated_at']})")
            return
        if args.remove:
            if db.remove(args.remove):
                print(f"{args.remove} dihapus dari database wajah "
                      f"dikenal. Catatan: bila fotonya masih ada di "
                      f"{args.enrolled_dir}\\, ia akan tersimpan lagi "
                      f"saat enrollment berikutnya — hapus juga fotonya.")
            else:
                print(f"Nama '{args.remove}' tidak ditemukan. "
                      f"Cek daftar dengan --list.")
            return

        os.makedirs(args.enrolled_dir, exist_ok=True)
        people = scan_enrolled_dir(args.enrolled_dir)
        if not people:
            print(f"Folder {args.enrolled_dir}\\ masih kosong.")
            print("Taruh foto wajah di sana dengan nama file = nama "
                  "orang, mis. Budi.jpg, Budi_2.jpg, lalu jalankan "
                  "lagi script ini.")
            return
        total = sum(len(v) for v in people.values())
        print(f"Menemukan {total} foto untuk {len(people)} orang di "
              f"{args.enrolled_dir}\\")
        print(f"Memuat InsightFace ({args.face_model}, "
              f"det_size {args.det_size})...")
        face_app = load_face_app(args.face_model, args.det_size,
                                 args.device)
        summary = build_from_enrolled(face_app, args.enrolled_dir, db)
        print()
        if summary:
            print("Tersimpan (tidak akan dihitung sebagai customer):")
            for name, n in sorted(summary.items()):
                print(f"  - {name}: rata-rata {n} foto")
        else:
            print("Tidak ada wajah yang berhasil disimpan. "
                  "Periksa foto-foto di atas.")
        print(f"Database: {args.db}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
