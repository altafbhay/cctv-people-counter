#!/usr/bin/env python3
"""Unit test logika wajah dikenal (embedding sintetis, tanpa GPU/kamera).

Jalankan: python test_known_faces.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from known_faces import (KnownFaceDB, cosine, enrolled_fingerprint,
                         match_entries, normalize,
                         person_name_from_filename, pose_offset,
                         scan_enrolled_dir, weighted_average)

rng = np.random.default_rng(42)


def person_vec():
    return normalize(rng.normal(size=512).astype(np.float32))


def noisy(vec, amount):
    """Versi 'foto lain' dari orang yang sama: vektor + derau.

    amount ~0.5 -> cosine ~0.89; amount ~1.0 -> cosine ~0.71;
    amount ~1.5 -> cosine ~0.55 (kira-kira rentang wajah sama
    foto-vs-CCTV pada ArcFace).
    """
    noise = rng.normal(size=512).astype(np.float32) / np.sqrt(512)
    return normalize(vec + amount * noise)


def test_normalize_cosine():
    a = person_vec()
    assert abs(np.linalg.norm(a) - 1.0) < 1e-5
    assert abs(cosine(a, a) - 1.0) < 1e-5
    assert normalize(None) is None
    assert normalize(np.zeros(512)) is None
    assert cosine(a, None) == 0.0
    print("OK normalize/cosine")


def test_match_threshold():
    budi, sari = person_vec(), person_vec()
    entries = [("Budi", budi), ("Sari", sari)]
    # Foto lain Budi dengan derau sedang -> tetap cocok di 0.45
    hit = match_entries(noisy(budi, 0.9), entries, 0.45)
    assert hit is not None and hit[0] == "Budi", hit
    # Orang asing -> tidak cocok
    assert match_entries(person_vec(), entries, 0.45) is None
    # Ambang terlalu tinggi -> tidak cocok
    assert match_entries(noisy(budi, 0.9), entries, 0.99) is None
    print("OK match threshold")


def test_weighted_average_improves():
    base = person_vec()
    photos = [noisy(base, 1.0) for _ in range(5)]
    avg = weighted_average(photos)
    single = np.mean([cosine(p, base) for p in photos])
    assert cosine(avg, base) > single, (cosine(avg, base), single)
    # Bobot: sampel berkualitas tinggi mendominasi
    good, bad = noisy(base, 0.3), person_vec()
    wavg = weighted_average([good, bad], weights=[10.0, 0.1])
    assert cosine(wavg, base) > 0.8
    assert weighted_average([]) is None
    print("OK weighted average")


def test_filename_grouping():
    assert person_name_from_filename("Budi.jpg") == "Budi"
    assert person_name_from_filename("Budi_2.jpg") == "Budi"
    assert person_name_from_filename("Sari Dewi-3.png") == "Sari Dewi"
    assert person_name_from_filename("Andi 4.jpeg") == "Andi"
    print("OK filename grouping")


def test_scan_and_fingerprint():
    with tempfile.TemporaryDirectory() as d:
        for fn in ["Budi.jpg", "Budi_2.jpg", "Sari.png", "catatan.txt"]:
            open(os.path.join(d, fn), "wb").write(b"x")
        os.makedirs(os.path.join(d, "Dedi"))
        open(os.path.join(d, "Dedi", "foto1.jpg"), "wb").write(b"y")
        people = scan_enrolled_dir(d)
        assert sorted(people) == ["Budi", "Dedi", "Sari"], people
        assert len(people["Budi"]) == 2
        fp1 = enrolled_fingerprint(d)
        assert fp1 == enrolled_fingerprint(d)
        open(os.path.join(d, "Budi_3.jpg"), "wb").write(b"z")
        assert enrolled_fingerprint(d) != fp1
    assert scan_enrolled_dir("/tidak/ada") == {}
    print("OK scan/fingerprint")


def test_pose_offset():
    frontal = [[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]]
    profile = [[40, 50], [80, 50], [95, 70], [60, 90], [90, 90]]
    assert pose_offset(frontal) < 0.1
    assert pose_offset(profile) > 0.65
    assert pose_offset(None) is None
    assert pose_offset([[1, 2]]) is None
    print("OK pose offset")


def test_db_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        db = KnownFaceDB(os.path.join(d, "known.db"))
        budi = person_vec()
        db.upsert("Budi", noisy(budi, 0.5), n_photos=3,
                  source="enrolled", merge=False)
        db.upsert("Sari", person_vec(), n_photos=1,
                  source="dashboard", merge=True)
        hit = db.match(noisy(budi, 0.8), 0.45)
        assert hit is not None and hit[0] == "Budi", hit
        assert db.match(person_vec(), 0.45) is None
        # Rebuild dari folder tidak menghapus entri dashboard
        db.clear_source("enrolled")
        names = [p["name"] for p in db.list_people()]
        assert names == ["Sari"], names
        # Merge menambah jumlah foto
        db.upsert("Sari", person_vec(), n_photos=2,
                  source="dashboard", merge=True)
        sari = [p for p in db.list_people() if p["name"] == "Sari"][0]
        assert sari["n_photos"] == 3, sari
        # Catatan kemunculan
        db.record_seen("2026-12-15", "Sari")
        db.record_seen("2026-12-15", "Sari")
        seen = db.seen_day("2026-12-15")
        assert seen[0]["sightings"] == 2
        # Hapus
        assert db.remove("Sari") is True
        assert db.remove("Sari") is False
        db.close()
    print("OK db roundtrip")


if __name__ == "__main__":
    test_normalize_cosine()
    test_match_threshold()
    test_weighted_average_improves()
    test_filename_grouping()
    test_scan_and_fingerprint()
    test_pose_offset()
    test_db_roundtrip()
    print("\nSemua test lulus.")
