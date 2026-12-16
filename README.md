# CCTV People Counter (RTSP) — untuk Windows

Script Python untuk menghitung jumlah orang dari stream RTSP kamera CCTV,
berjalan di PC Windows yang **satu jaringan** dengan kameranya.

## Isi paket

| File | Fungsi |
|---|---|
| `people_counter.py` | Script utama |
| `requirements.txt` | Daftar dependensi Python |
| `requirements-face.txt` | Dependensi opsional mode wajah InsightFace (`--faces`) |
| `run_counter.bat` | Launcher: buat venv + install dependensi + jalankan (klik dua kali) |
| `JALANKAN-SEMUA.bat` | **Launcher satu klik utama**: mode `customers` multi-kamera + dashboard 8080 + semua fitur v7; menu normal/background hemat; browser dibuka otomatis setelah dashboard siap |
| `config-kamera.contoh.txt` | Contoh format URL kamera (placeholder saja, bukan kredensial asli) |
| `run_customers.bat` | Launcher khusus mode `customers` (selalu memasang dependensi wajah); dipanggil oleh `JALANKAN-SEMUA.bat` |
| `enroll_faces.bat` / `enroll_faces.py` | Simpan wajah manual karyawan/pemilik supaya tidak dihitung sebagai customer |
| `enrolled\` | Folder foto wajah dikenal (nama file = nama orang) |
| `known_faces.py` | Database wajah dikenal (`known_faces.db`, persisten) |
| `perf_stats.py` | Statistik performa dashboard: FPS/latensi, CPU/RAM, GPU via nvidia-smi (stdlib saja) |
| `test_known_faces.py` | Unit test logika wajah dikenal (opsional, untuk memeriksa) |
| `cameras.py` | Daftar multi-kamera `cameras.json`, masking URL, lock antar-worker, state runtime (v7) |
| `test_dashboard_v6.py` | Unit test panel performa + upload/hapus foto karyawan (opsional) |
| `test_v7.py` | Unit test background hemat + multi-kamera (opsional) |

## Prasyarat

- Windows 10/11, satu LAN dengan kamera
- Python **64-bit versi 3.10–3.13** (disarankan **3.12**; Python 3.14 belum
  bisa dipakai untuk build GPU GTX 1060). Cara termudah memasang 3.12:
  jalankan `py install 3.12`, atau unduh dari
  [python.org](https://www.python.org/downloads/) dan centang
  "Add python.exe to PATH" saat instalasi
- Koneksi internet saat instalasi pertama (mengunduh PyTorch CUDA ±2,5 GB
  dan model `yolov8s.pt` ±22 MB)

## Cara menjalankan

### Cara utama: satu klik, semua fitur langsung jalan

1. Ekstrak seluruh isi zip ke satu folder di PC Windows. Jangan hanya
   mengambil file `.bat`-nya saja.
2. Klik dua kali **`JALANKAN-SEMUA.bat`**.
3. **Klik pertama saja:** jendela console meminta URL RTSP kamera.
   Paste URL-nya lalu tekan Enter. Launcher menyimpannya ke
   `config-kamera.txt` di folder yang sama, jadi klik berikutnya URL
   tidak diminta lagi.
4. Pilih mode jalan di menu launcher (otomatis pilihan 1 dalam
   15 detik bila tidak ditekan):
   - **1 = Normal + preview nyala** — seperti sebelumnya, preview
     dashboard tampil.
   - **2 = Background hemat** — tanpa jendela video, preview mati,
     deteksi lebih jarang + resolusi lebih rendah. Penghitungan
     tetap jalan; dashboard tetap bisa dibuka untuk angka/performa/
     karyawan/kamera, dan preview bisa dinyalakan lagi dari
     dashboard kapan pun.
5. Tunggu tahap persiapan selesai. Launcher menyiapkan Python/venv
   dan dependensi, lalu menjalankan mode `customers` **multi-kamera**
   dengan dashboard di port **8080** dan semua fitur v7: dedup
   customer, wajah dikenal/karyawan, panel performa komputer,
   tambah/hapus foto karyawan, dan tambah kamera lain dari
   dashboard. Kamera dari `config-kamera.txt` lama diimpor otomatis
   sebagai kamera pertama — tidak perlu migrasi manual.
6. Browser **dibuka otomatis** ke `http://127.0.0.1:8080`, tetapi hanya
   setelah dashboard benar-benar menjawab. Ini penting: dashboard baru
   start setelah model wajah selesai dimuat, jadi membuka browser
   terlalu awal menghasilkan `127.0.0.1 refused to connect`.
   Penunggu dashboard memeriksa tiap 2 detik sampai sekitar 3 menit;
   bila belum siap, ia menampilkan peringatan di console dan tidak
   membuka browser. Dashboard supervisor start lebih dulu; worker
   tiap kamera memuat modelnya di latar belakang, jadi status kamera
   bisa sebentar "Memulai / memuat model..." sebelum "Terhubung".
7. Jangan tutup jendela console selama program berjalan. Untuk
   berhenti, tekan **Ctrl+C** di console (worker semua kamera ikut
   dihentikan).

`config-kamera.txt` berisi URL RTSP lengkap termasuk password kamera.
File itu **tidak termasuk di zip**, tidak ditampilkan ke console oleh
launcher, dan tidak boleh dibagikan. Sejak v7 daftar kamera aktif ada
di **`cameras.json`** di folder yang sama (juga berisi kredensial,
juga tidak termasuk zip, jangan dibagikan): kamera pertama diimpor
otomatis dari `config-kamera.txt`, kamera berikutnya ditambah dari
dashboard. URL utuh tidak pernah ditampilkan di dashboard/console —
yang tampil hanya host tersamar, mis. `rtsp://192.168.1.10:554/•••`.
Bila URL kamera pertama berubah sebelum `cameras.json` terbentuk, edit
`config-kamera.txt`; sesudah terbentuk, hapus kamera itu dari
dashboard lalu tambah lagi dengan URL baru. `config-kamera.contoh.txt`
hanya berisi placeholder dan format contoh; file contoh itu tidak
dibaca sebagai konfigurasi aktif.

Bila sebelum start port 8080 sudah dipakai proses lain, launcher memberi
peringatan dan tetap melanjutkan program tanpa mematikan proses apa pun.
Periksa pemilik port dengan:

```bat
netstat -ano | findstr :8080
```

Pengguna lanjut dapat meneruskan opsi tambahan lewat Command Prompt,
misalnya `JALANKAN-SEMUA.bat --roi 0.25,0.05,0.75,1.0` (zona itu jadi zona default kamera yang belum punya zona sendiri). Jangan tambahkan
`--url`, `--port`, atau `--no-dashboard` pada launcher satu klik: URL
diambil dari `config-kamera.txt`, port dikunci 8080, dan dashboard memang
selalu dinyalakan.

### Cara manual / mode lain

1. Ekstrak folder ini di PC Windows.
2. Buka Command Prompt di folder tersebut, lalu jalankan:

```bat
run_counter.bat --url "rtsp://USERNAME:PASSWORD@172.16.1.66:554/PATH_STREAM"
```

atau tanpa `.bat` (setelah dependensi terpasang):

```bat
python people_counter.py --url "rtsp://USERNAME:PASSWORD@172.16.1.66:554/PATH_STREAM"
```

3. Jendela live muncul dengan kotak deteksi dan jumlah orang.
   Tombol: **q** keluar, **s** simpan snapshot, **r** reset counter (mode occupancy).
4. Hasil log ada di `counts.csv` (ditulis tiap 5 detik secara default).

> **Keamanan:** URL RTSP mengandung password kamera. Jangan bagikan file/folder
> yang berisi URL tersebut. Alternatif: set environment variable `CCTV_RTSP_URL`
> lalu jalankan tanpa `--url`.

## Format URL RTSP per merek (ganti user/pass/IP)

| Merek | Main stream | Sub stream (lebih ringan) |
|---|---|---|
| Ezviz | `rtsp://admin:KODEVERIFIKASI@IP:554/h264/ch1/main/av_stream` | `rtsp://admin:KODEVERIFIKASI@IP:554/h264/ch1/sub/av_stream` |
| Hikvision | `rtsp://user:pass@IP:554/Streaming/Channels/101` | `.../Streaming/Channels/102` |
| Dahua / Imou (DVR) | `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0` | `subtype=1` |
| TP-Link Tapo | `rtsp://user:pass@IP:554/stream1` | `rtsp://user:pass@IP:554/stream2` |

### EZVIZ — langkah cepat (kamera di 172.16.1.66)

1. **Aktifkan RTSP dulu** — di kebanyakan model EZVIZ RTSP mati secara default
   sejak firmware ~2023. Di aplikasi EZVIZ: ikon profil kiri atas →
   **Settings → LAN Live View → Start Scanning** → pilih kamera → masukkan
   kode verifikasi → ikon gear kanan atas → **Local Service Settings** →
   aktifkan **RTSP**. Tanpa langkah ini URL apa pun akan ditolak.
2. **Login RTSP EZVIZ:** username selalu `admin`, password = **kode verifikasi
   6 huruf kapital** di stiker bawah kamera — *bukan* password akun EZVIZ.
3. **URL yang dicoba pertama (sub stream, paling ringan untuk counting):**
   ```bat
   run_counter.bat --url "rtsp://admin:KODEVERIFIKASI@172.16.1.66:554/h264/ch1/sub/av_stream"
   ```
   Untuk kualitas penuh ganti `sub` dengan `main`.
4. **Kalau URL di atas ditolak, coba varian Hikvision** (beberapa model EZVIZ
   menjawab di jalur ini): `rtsp://admin:KODEVERIFIKASI@172.16.1.66:554/Streaming/Channels/102`
   (101 = main stream). Kalau keduanya gagal, matikan dulu **enkripsi video**
   di aplikasi EZVIZ, lalu tes lagi di VLC.
5. **Catatan model:** kamera EZVIZ bertenaga baterai (seri BC) dan bel pintu
   video (seri DB) umumnya **tidak mendukung RTSP** sama sekali; beberapa model
   dan firmware terbaru juga sudah menghapusnya — kalau menu RTSP tidak ada di
   aplikasi, kemungkinan modelnya memang tidak menyediakannya.

Untuk kamera di `172.16.1.66`, gunakan IP itu. **Disarankan sub stream** —
resolusi lebih kecil, deteksi jauh lebih ringan di CPU, akurasi hitung
untuk ruangan umumnya tetap cukup.

Tes URL dulu di **VLC** (Media → Open Network Stream). Kalau di VLC tidak
jalan, script juga tidak akan jalan — perbaiki URL/kredensialnya dulu di sana.

## GPU NVIDIA GTX 1060 — disiapkan otomatis oleh launcher

Jalankan lewat **`run_counter.bat`** dan semua disiapkan sendiri:

1. Launcher mengecek apakah PyTorch bisa membaca GPU. Kalau belum, ia
   memasang **PyTorch 2.5.1 build CUDA 12.1** — build yang masih mendukung
   GTX 1060 (Pascal). Build PyTorch terbaru dari pip biasa bisa gagal
   membaca GPU ini, karena itu versinya dikunci (unduhan ±2,5 GB, sekali
   saja; run berikutnya langsung jalan).
2. Kalau argumen `--faces` ikut diberikan, launcher juga memasang
   InsightFace + `onnxruntime-gpu` supaya deteksi wajah ikut di GPU.
3. Sebelum script jalan, launcher mencetak nama GPU yang terbaca.

Syaratnya cuma satu: **driver NVIDIA versi terbaru** dari nvidia.com.
Kalau setelah semua ini GPU tetap "TIDAK TERBACA", hampir pasti driver-nya
yang terlalu tua.

Script-nya sendiri juga mendeteksi GPU otomatis (`--device cpu` untuk
memaksa CPU), dan saat start mencetak device + versi PyTorch/CUDA yang
terpakai. Cek manual bila perlu:

```bat
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Target hasil cek: build CUDA `12.1` dan `True`. Pasang manual (tanpa
launcher) dengan:

```bat
.venv\Scripts\pip uninstall -y torch torchvision
.venv\Scripts\pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Catatan GTX 1060:

- VRAM 6 GB cukup untuk `yolov8s` + deteksi 960 + wajah sekaligus. Versi
  3 GB lebih sempit — turunkan `--imgsz 640` dan pakai
  `--face-model buffalo_s`.
- **Jangan pakai `--half`** di GTX 1060: FP16 di GPU Pascal versi konsumen
  justru jauh lebih lambat dari FP32. Biarkan default.
- Dengan GPU, `--process-every 1` biasanya aman dan tracking lebih mulus.

## Tiga mode hitung

### 1. `visible` (default) — orang yang terlihat di frame
```bat
python people_counter.py --url "..." --mode visible
```
Setiap orang dilacak dengan ID (ByteTrack) dan yang dihitung adalah ID unik
yang sedang aktif — jadi angka tidak berkedip saat deteksi hilang sesaat —
lalu dihaluskan dengan median 7 pembacaan. Cocok untuk "sekarang ada berapa
orang di ruangan/area ini".

Batasi area hitung dengan `--roi "x1,y1,x2,y2"` (fraksi 0–1 dari lebar/tinggi
frame). Hanya orang yang **titik kakinya** berada di dalam kotak ROI yang
dihitung — cara ampuh mengabaikan layar TV yang menampilkan orang, poster,
atau pantulan. Contoh: `--roi 0.1,0.25,0.95,1.0` menghitung hanya area lantai
utama dan membuang 25% bagian atas frame.

### Mode wajah InsightFace (`--faces`) — pelengkap deteksi tubuh

```bat
pip install -r requirements-face.txt
python people_counter.py --url "..." --faces
```

Detektor wajah SCRFD (paket model `buffalo_l`, diunduh otomatis ±300 MB saat
pertama jalan) berjalan bersama deteksi tubuh. Logikanya: wajah yang titik
tengahnya **tidak masuk kotak tubuh mana pun** dihitung sebagai orang
tambahan — ini menangkap orang yang badannya terhalang meja/orang lain tapi
wajahnya terlihat. Di layar, wajah ekstra digambar kuning berlabel "WAJAH",
dan overlay menampilkan rincian `tubuh: N + wajah ekstra: M`.

Batasan jujurnya:

- Orang yang **membelakangi kamera** tidak terdeteksi wajahnya — mode ini
  menambah tangkapan, bukan menggantikan deteksi tubuh.
- Foto/poster wajah di dalam area hitung bisa ikut terhitung sebagai wajah
  ekstra — kombinasikan dengan `--roi` untuk membuang zona itu.
- Lebih berat di CPU. Kalau berat: `--face-model buffalo_s` (model lebih
  kecil) atau `--process-every 3`.
- `--face-det-size 960` membantu wajah kecil/jauh; `--face-conf` mengatur
  ambang keyakinan deteksi wajah (default 0.5).

### 2. `occupancy` — masuk/keluar lewat garis virtual
```bat
python people_counter.py --url "..." --mode occupancy --line-pos 0.55
```
Setiap orang dilacak (ByteTrack). Garis horizontal digambar di posisi
`--line-pos` (0–1 dari atas; 0.55 = 55% tinggi frame). Melintasi garis ke
bawah = MASUK, ke atas = KELUAR, dan **DI DALAM = masuk − keluar**.
Pasang garis tepat di pintu/gerbang. Opsi terkait:

- `--line-orientation vertical` — garis vertikal (lintasan kiri↔kanan)
- `--invert` — balik definisi masuk/keluar
- Tombol **r** mereset hitungan ke nol

Catatan: mode ini mengestimasi — orang yang sudah di dalam sebelum script
dijalankan tidak terhitung, dan ID yang hilang di tengah kerumunan bisa
menggeser angka. Untuk angka pasti saat ini juga, pakai mode `visible`.

### 3. `customers` — customer di pintu masuk, dikenali dari wajah (v4)

Terinspirasi sistem absensi wajah: orang yang masuk zona pintu
diidentifikasi dari wajahnya, diberi nomor urut hari itu, dan wajah yang
sama **tidak dihitung dua kali di hari yang sama**.

Cara termudah adalah klik dua kali **`JALANKAN-SEMUA.bat`** (lihat
"Cara utama" di atas). Launcher khusus di bawah ini tetap tersedia untuk
penggunaan manual/lanjut, misalnya mengatur ENTRY ZONE:

```
run_customers.bat --url "rtsp://user:pass@IP:554/..." --roi 0.25,0.05,0.75,1.0
```

- `--roi` = **ENTRY ZONE**: kotak zona pintu di frame. Atur supaya pas di
  area pintu tempat orang masuk dan wajahnya menghadap kamera.
- Orang yang masuk zona ditahan maksimal `--id-window` detik (default 5)
  untuk menangkap wajah terbaiknya (paling besar + paling yakin).
- Wajah dicocokkan ke database hari itu (cosine similarity embedding
  ArcFace, ambang `--face-threshold`, default 0.5):
  - **Cocok** → orang lama: label `Customer N` + persen kemiripan,
    kunjungan dicatat, nomor TIDAK bertambah.
  - **Tidak cocok** → customer baru: nomor berikutnya, foto wajah
    disimpan di `faces\<tanggal>\customer_XXX.jpg`, embedding disimpan
    di `customers.db` (SQLite).
- Wajah tidak tertangkap sama sekali (membelakangi kamera, topi, masker)
  → tetap dihitung sekali sebagai customer **tanpa wajah** dengan foto
  potongan tubuh, supaya hitungan pintu tidak hilang. Customer jenis ini
  tidak bisa dikenali saat datang lagi — itu batas jujurnya.
- **Dashboard web**: buka `http://127.0.0.1:8080` — stream live dengan
  label Customer, counter hari ini, daftar customer + foto wajah,
  panel **performa komputer**, dan pengelolaan foto karyawan dikenal
  (lihat v6 di bawah), mirip contoh absensi. Ganti port dengan
  `--port`, nama kamera dengan `--cam-name "Pintu Kaca Lobi"`.
  Matikan dengan `--no-dashboard`. Sejak v6 dashboard **hanya bisa
  dibuka dari PC itu sendiri** (localhost), karena sekarang ada
  tombol upload/hapus foto dan tidak ada login — jangan diekspos ke
  jaringan lain/internet.
- Nomor & database direset otomatis tiap hari (baris per tanggal).
- Kalibrasi: orang yang sama terdaftar dua kali → naikkan
  `--face-threshold` ke 0.55. Orang berbeda tertukar → naikkan juga.
  Wajah sering tidak tertangkap → naikkan `--face-det-size` ke 1280 dan
  perbesar zona / dekatkan ke arah hadap orang masuk.

#### Wajah dikenal manual — karyawan/pemilik tidak dihitung (v5)

Supaya karyawan dan pemilik yang bolak-balik lewat pintu tidak ikut
terhitung sebagai customer, simpan wajah mereka secara manual.
Ada dua cara:

**Cara 1 — folder foto (paling akurat, dianjurkan):**

1. Taruh foto wajah di folder `enrolled\`, nama file = nama orang.
   Beberapa foto per orang (3–5) jauh lebih akurat karena embedding-nya
   dirata-ratakan:

   ```
   enrolled\Budi.jpg
   enrolled\Budi_2.jpg
   enrolled\Budi_3.jpg
   enrolled\Sari Dewi.png
   ```

   Atau subfolder per orang: `enrolled\Budi\foto1.jpg`, dst.
   Tips foto: menghadap kamera, terang, tidak buram, satu wajah per
   foto, campur sudut/jarak — paling bagus sertakan 1–2 screenshot
   dari kamera CCTV itu sendiri saat orangnya lewat pintu. Bila kadang
   memakai topi/kacamata/masker, sertakan foto dengan dan tanpa.
2. Klik dua kali **`enroll_faces.bat`**. Script melaporkan foto mana
   yang berhasil/gagal terbaca wajahnya dan menyimpan hasilnya ke
   `known_faces.db`. (Langkah ini sebenarnya opsional: mode customers
   otomatis membangun ulang dari folder `enrolled\` saat start bila
   isinya berubah — tapi enroll manual berguna untuk memeriksa foto.)
3. Jalankan `run_customers.bat` seperti biasa.

**Cara 2 — dari dashboard:** pada baris customer di dashboard ada
tombol **"Simpan dikenal"**. Klik, isi nama — wajah itu tersimpan
sebagai dikenal dan **dihapus dari hitungan customer hari ini**.
Cara ini hanya memakai satu tangkapan kamera, jadi kurang akurat
daripada Cara 1; untuk karyawan tetap, lengkapi dengan foto di
`enrolled\`.

**Cara 3 — upload foto dari dashboard (v6):** di dashboard bagian
**"Karyawan dikenal — tidak dihitung"** ada form tambah foto: isi
nama karyawan, pilih file foto (JPG/PNG/WebP, maks 8 MB), klik
**"Tambah foto wajah"**. Foto diperiksa dulu — kalau wajah tidak
terdeteksi, foto **ditolak** dengan pesan jelas dan tidak disimpan.
Foto valid disimpan ke `enrolled\` dengan penamaan yang sama seperti
Cara 1 (`Budi.jpg`, `Budi_2.jpg`, ...) dan **langsung berlaku tanpa
restart**. Upload 3–5 foto per orang (satu per satu) supaya akurat,
dengan tips foto yang sama seperti Cara 1. Di bawah form ada daftar
karyawan dikenal lengkap dengan thumbnail fotonya:

- Tombol **×** di pojok thumbnail = hapus foto itu saja (ada
  konfirmasi); karyawan tetap dikenal dari foto lainnya.
- Tombol **"Hapus karyawan"** = hapus semua fotonya + entri
  databasenya (ada konfirmasi); mulai frame berikutnya ia dihitung
  sebagai customer lagi. Hitungan customer dan catatan kemunculan
  hari ini yang sudah tercatat **tidak** ikut terhapus.

**Cara memverifikasi:** orang yang dikenal berlabel biru
`DIKENAL: <nama> <persen>` di video/dashboard, counter
"Dikenal (tidak dihitung)" bertambah, dan namanya muncul di bagian
**"Dikenal hari ini — tidak dihitung"** di dashboard lengkap dengan
jam pertama/terakhir lewat dan berapa kali lewat. Jadi mereka tidak
hilang diam-diam — kalau ada customer asli yang salah dikenali,
kelihatan di situ. Di jendela console juga tercetak baris
`DIKENAL: <nama> (kemiripan ...) — tidak dihitung sebagai customer.`

**Menghapus orang dari database dikenal:**

- Dari dashboard (v6): tombol **"Hapus karyawan"** di daftar karyawan
  dikenal — langsung berlaku tanpa restart (lihat Cara 3 di atas).
- Dari folder: hapus foto-fotonya dari `enrolled\`, lalu jalankan lagi
  `enroll_faces.bat` (atau restart mode customers).
- Dari Command Prompt: `enroll_faces.bat --remove "Budi"`
  (sekalian hapus fotonya, kalau tidak ia tersimpan lagi saat
  enrollment berikutnya). Lihat daftar tersimpan:
  `enroll_faces.bat --list`.

**Kalibrasi ambang dikenal (`--known-threshold`, default 0.45):**
embedding acuan adalah rata-rata beberapa foto dan embedding live
rata-rata beberapa frame terbaik, jadi ambang ini sengaja sedikit di
bawah ambang dedup customer (0.5). Karyawan masih sering terhitung →
turunkan ke 0.4 dan/atau tambah foto enrollment yang lebih mirip
kondisi CCTV. Customer asli ikut terabaikan (cek bagian "Dikenal hari
ini" di dashboard) → naikkan ke 0.5–0.55. Matikan fitur ini sama
sekali dengan `--no-known`.

**Batas jujurnya:** pengenalan butuh wajah tertangkap kamera. Karyawan
yang lewat membelakangi kamera/topi menutup wajah tetap bisa tercatat
sekali sebagai customer "tanpa wajah" — sistem memberi waktu tunggu
2× jendela identifikasi sebelum memutuskan itu, tapi tidak bisa
mengenali orang yang wajahnya tidak pernah terlihat.

**Akurasi & performa di GTX 1060 (v5):** model `buffalo_l`
(deteksi SCRFD `det_10g` + recognition ArcFace `w600k_r50`),
`--face-det-size` default naik ke **960** (dari 640) — bersama YOLO
960 dan pemrosesan tiap 2 frame ini masih nyaman di 1060; turunkan ke
640 bila FPS drop, naikkan ke 1280 untuk wajah sangat kecil/jauh
(paling berat, FPS turun). Foto enrollment diproses di det_size 1280
(sekali jalan, akurasi maksimal). Sampel wajah per orang difilter:
lebar minimum 50px (`--face-min-size`), wajah profil samping dilewati
(`--face-max-pose`), dan kualitas sampel dibobot dari skor deteksi ×
ukuran × ketajaman (blur). Keputusan memakai rata-rata berbobot dari
hingga 8 frame terbaik, bukan satu frame. (Upload foto dari
dashboard memakai detektor live yang sedang jalan, det_size sesuai
`--face-det-size`; enrollment manual `enroll_faces.bat` tetap 1280.)

#### Panel performa komputer di dashboard (v6)

Di bawah stream dashboard ada panel **"Performa komputer"** yang
diperbarui tiap 2 detik bersama data lain:

- **FPS pemrosesan** — frame per detik yang benar-benar diproses
  deteksi (dengan `--process-every 2` kira-kira separuh FPS stream;
  FPS stream ditampilkan kecil di bawahnya).
- **Latensi frame P50/P95** — waktu memproses satu frame terdeteksi;
  P95 adalah patokan "frame lambat" (mis. P95 jauh di atas P50 =
  kadang tersendat, biasanya saat banyak wajah).
- **CPU %** dan **RAM terpakai/total**.
- **GPU %**, **VRAM terpakai/total**, dan **suhu GPU** — dibaca dari
  `nvidia-smi` (sudah ada bersama driver NVIDIA, tanpa install
  apa-apa; di-cache beberapa detik supaya tidak membebani loop).
  Bila `nvidia-smi` tidak terbaca, kartu GPU/VRAM menampilkan
  **"tidak tersedia"** dan program tetap jalan normal.

Panel ini berguna saat kalibrasi: kalau FPS pemrosesan jatuh atau
latensi P95 membengkak setelah menaikkan `--face-det-size` /
`--imgsz`, turunkan lagi salah satunya. Tidak ada dependensi baru
(tanpa psutil) dan pin GPU tidak berubah.

#### Background hemat + multi-kamera (v7)

**Apakah stream harus menyala terus?** Ya — selama menghitung,
stream RTSP tiap kamera harus tetap terhubung dan frame-nya
didecode, karena deteksi bekerja pada frame itu. Yang **tidak**
wajib menyala adalah tampilannya: jendela video dan preview
dashboard. Di situlah penghematannya:

- **Mode background** (menu 2 di launcher, atau `--background`):
  tanpa jendela OpenCV, preview dashboard mati secara default —
  saat preview mati **tidak ada encode JPEG sama sekali**, dan
  kotak/overlay tidak digambar. Dashboard tetap bisa dibuka untuk
  melihat angka customer, performa, karyawan dikenal, dan daftar
  kamera. Tombol **Preview** di dashboard menyalakan/mematikan
  preview kamera terpilih kapan pun; encode hanya jalan untuk
  kamera yang sedang ditampilkan.
- **Profil hemat** (`--profile hemat`, ikut di menu 2): deteksi
  tiap 4 frame (dari tiap 2), resolusi deteksi tubuh dan wajah
  640 (dari 960), kecuali kamu mengatur `--process-every` /
  `--imgsz` / `--face-det-size` sendiri secara eksplisit.
  Trade-off jujurnya: orang yang lewat **sangat cepat** atau wajah
  kecil/jauh lebih mungkin terlewat atau gagal dikenali. Untuk
  pintu masuk utama yang ramai, mode normal lebih aman; profil
  hemat cocok untuk kamera tambahan / jam sepi / PC yang juga
  dipakai kerja.
- Yang dikorbankan mode background murni (tanpa profil hemat)
  hanya tampilan — hitungan, dedup, dan wajah dikenal berjalan
  persis sama seperti normal. PC tetap tidak bisa dimatikan/sleep:
  programnya berjalan di PC itu. Matikan sleep otomatis Windows
  bila mau menghitung seharian.

**Tambah CCTV lain dari dashboard:** di bagian **Kamera** ada
daftar kamera (status terhubung/terputus/nonaktif, jumlah di zona,
customer yang pertama masuk lewat kamera itu hari ini, FPS +
latensi per kamera), tombol **Lihat** (preview kamera itu),
**Matikan/Nyalakan**, **Hapus**, dan form tambah kamera (nama +
URL RTSP + zona pintu opsional `x1,y1,x2,y2`). Kamera baru langsung
dijalankan tanpa restart program. Satu dashboard/port 8080 untuk
semua kamera.

Arsitekturnya: satu proses **supervisor** memegang dashboard
(tanpa model, jadi ringan), dan tiap kamera dijalankan **worker
proses terpisah** — stream yang crash/reconnect tidak menjatuhkan
kamera lain, dan worker yang berhenti direstart terbatas
(maks 5 kali; sesudah itu statusnya "Gagal" dan perlu
dimatikan-dinyalakan dari dashboard setelah URL/jaringan
diperbaiki). Komunikasi supervisor-worker lewat file kecil di
folder `runtime\` (heartbeat status, kontrol preview/stop, preview
JPEG hanya bila preview nyala).

Database customer dan wajah dikenal **bersama** untuk semua
kamera: orang yang sama yang lewat dua kamera outlet yang sama
tidak dihitung dobel, dan karyawan dikenal di semua kamera.
Angka "customer dari kamera ini" di daftar kamera adalah customer
yang **pertama** terdaftar lewat kamera itu; total outlet tetap
angka "Customer hari ini" di header. Keputusan identitas
disserialisasi lock antar-proses dan SQLite berjalan mode WAL,
supaya dua worker tidak mendaftarkan orang/nomor yang sama
bersamaan. Batasnya: dua kamera yang melihat orang yang sama
**persis bersamaan** sebelum salah satu selesai mengidentifikasi
tetap bisa menghasilkan satu pendaftaran + satu "datang lagi"
(dedup wajah menangkapnya), bukan dua customer — selama wajahnya
tertangkap di salah satu kamera.

**Batas resource jujur:** tiap kamera tambahan memuat model tubuh
+ wajahnya sendiri di worker-nya, jadi beban GPU/CPU/VRAM naik
kurang lebih per kamera. Di GTX 1060 6 GB realistisnya hanya
**sedikit kamera** — jangan berharap belasan kamera di resolusi
normal. Untuk kamera tambahan pakai **sub stream** dan profil
hemat, matikan preview-nya, lalu pantau panel performa + FPS per
kamera: kalau FPS pemrosesan jatuh jauh atau latensi P95
membengkak, itu tanda GPU sudah jenuh dan hitungan mulai
terlewat. Tidak ada janji jumlah kamera pasti; tergantung
resolusi stream, keramaian, dan beban lain di PC.

Keamanan: dashboard tetap hanya bind `127.0.0.1`; tambah/hapus/
nyala-matikan kamera dan toggle preview lewat POST; URL hanya
diterima skema `rtsp://`/`rtsps://`; nama kamera disanitasi;
`cameras.json` dan `config-kamera.txt` tidak ikut zip dan tidak
boleh dibagikan.

## Opsi penting

| Opsi | Default | Keterangan |
|---|---|---|
| `--conf 0.45` | 0.45 | Naikkan (0.55–0.65) jika poster/manekin ikut terdeteksi; turunkan jika orang sering terlewat |
| `--model yolov8m.pt` | `yolov8s.pt` | Model lebih besar = lebih akurat, lebih berat (`yolov8n.pt` = paling ringan) |
| `--imgsz 1280` | 960 | Resolusi deteksi — naikkan untuk orang kecil/jauh, turunkan ke 640 jika CPU berat |
| `--roi 0.1,0.25,0.95,1.0` | — (semua frame) | Batasi area hitung (mode visible), format `x1,y1,x2,y2` fraksi 0–1 |
| `--device cpu` | `auto` | Device pemrosesan: `auto` (GPU bila ada), `cpu`, atau nomor GPU |
| `--faces` | mati | Aktifkan deteksi wajah InsightFace (mode visible; butuh `requirements-face.txt`) |
| `--face-model buffalo_s` | `buffalo_l` | Paket model wajah — `buffalo_s` lebih ringan, `buffalo_l` lebih akurat |
| `--face-det-size 1280` | 960 | Resolusi deteksi wajah — naikkan untuk wajah kecil/jauh (berat), turunkan ke 640 bila FPS drop |
| `--face-threshold 0.55` | 0.5 | Ambang kemiripan dedup customer hari yang sama |
| `--known-threshold 0.5` | 0.45 | Ambang kemiripan wajah dikenal manual (tidak dihitung) |
| `--enrolled-dir enrolled` | `enrolled` | Folder foto wajah dikenal |
| `--no-known` | mati | Matikan fitur wajah dikenal manual |
| `--process-every 3` | 2 | Proses tiap N frame — naikkan jika CPU berat |
| `--log-interval 10` | 5 | Log CSV tiap N detik |
| `--snapshot` | mati | Simpan foto beranotasi tiap jumlah berubah (folder `snapshots/`) |
| `--no-window` | mati | Tanpa jendela (untuk jalan di background / server) |
| `--background` | mati | Background hemat: tanpa jendela + preview dashboard mati default (tanpa encode JPEG); stream tetap dihitung |
| `--profile hemat` | `normal` | Deteksi tiap 4 frame + resolusi 640; lebih ringan, orang lewat sangat cepat bisa terlewat |
| `--no-preview` / `--preview` | ikut mode | Matikan/nyalakan preview MJPEG sejak start; bisa diubah dari dashboard |
| `--multi` | mati | Supervisor multi-kamera dari `cameras.json` + dashboard 8080 (dipakai launcher satu klik) |
| `--cameras-file` | `cameras.json` | File daftar kamera lokal (berisi kredensial, jangan dibagikan) |

## Troubleshooting

- **`127.0.0.1 refused to connect` saat membuka dashboard** — artinya
  belum ada program yang mendengarkan di port 8080. Penyebab tersering:
  browser dibuka sebelum model wajah selesai dimuat (dashboard start
  setelah itu), program yang dijalankan bukan mode `customers`, program
  berhenti karena error sebelum dashboard start, atau port 8080 sudah
  dipakai aplikasi lain. Gunakan **`JALANKAN-SEMUA.bat`**: ia menjalankan
  mode `customers` + dashboard sekaligus dan membuka browser hanya
  setelah dashboard menjawab. Bila setelah sekitar 3 menit muncul
  peringatan dashboard belum terdeteksi, baca baris terakhir di jendela
  console: bila masih install/memuat model, tunggu sampai muncul baris
  `Dashboard web: http://localhost:8080`; bila muncul
  `PERINGATAN: dashboard gagal dibuka di port 8080`, periksa pemilik port
  dengan `netstat -ano | findstr :8080`, tutup dashboard lama/aplikasi
  pemilik port itu, lalu jalankan launcher lagi. Dashboard hanya bisa
  dibuka dari PC yang menjalankan program, bukan dari HP/PC lain.
- **"Gagal membuka stream"** — URL salah, PC tidak satu jaringan dengan
  kamera, atau RTSP belum diaktifkan di pengaturan kamera. Tes di VLC dulu.
- **Video patah-patah / delay menumpuk** — pakai sub stream, naikkan
  `--process-every`, tutup aplikasi berat lain.
- **Orang jauh/kecil tidak terdeteksi** — pakai main stream, naikkan
  `--imgsz 1280` atau `--model yolov8m.pt`, turunkan `--conf` ke 0.35.
- **Orang di layar TV / poster ikut terhitung** — batasi area dengan
  `--roi` agar zona itu di luar kotak hitung.
- **Angka berubah-ubah** — itu normal untuk mode `visible`; yang ditampilkan
  sudah nilai median. Cek kolom `count_smooth` di CSV untuk tren yang stabil.
- **pip install lama/gagal** — PyTorch memang besar; pastikan internet stabil
  dan ruang disk kosong ≥ 2 GB.

## Output

`counts.csv`:
- mode visible: `timestamp, count_raw, count_smooth`
- mode occupancy: `timestamp, in, out, inside`
- mode customers: `timestamp, customers_today, in_zone, known_seen_today`
  (multi-kamera: satu file `counts-<id-kamera>.csv` per kamera),
  plus database bersama `customers.db` (SQLite WAL, harian, dengan
  kolom kamera asal), foto wajah di `faces\<tanggal>\`, database
  wajah dikenal persisten `known_faces.db` (dari folder `enrolled\`
  / tombol dashboard), daftar kamera `cameras.json`, dan state
  worker di `runtime\`

File ini bisa dibuka di Excel untuk rekap harian/jam sibuk.
