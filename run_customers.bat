@echo off
REM ============================================================
REM  CCTV Customer Counter (mode customers) - launcher Windows
REM  Klik dua kali file ini, atau jalankan dari Command Prompt:
REM    run_customers.bat --url "rtsp://user:pass@IP:554/..."
REM  Semua argumen diteruskan ke people_counter.py --mode customers
REM
REM  Fitur: orang yang masuk ENTRY ZONE (atur dengan --roi)
REM  diidentifikasi dari wajahnya. Customer baru dapat nomor
REM  (Customer 1, 2, 3, ...), foto wajah disimpan di faces\,
REM  embedding disimpan di customers.db. Wajah yang sama pada
REM  hari yang sama TIDAK dihitung dua kali.
REM  Wajah karyawan/pemilik yang disimpan manual (foto di folder
REM  enrolled\ + enroll_faces.bat, atau tombol "Simpan dikenal"
REM  di dashboard) TIDAK dihitung sebagai customer.
REM  Dashboard web: http://localhost:8080
REM
REM  Launcher ini sama seperti run_counter.bat: menyiapkan
REM  PyTorch CUDA 12.1 (torch 2.5.1) untuk GTX 1060 dan selalu
REM  memasang dependensi wajah (InsightFace + onnxruntime-gpu
REM  1.20.2, build CUDA 12).
REM ============================================================
setlocal
cd /d "%~dp0"

REM --- Cari Python yang cocok: 3.12 > 3.11 > 3.13 > python bawaan ---
set PYCMD=
call :probe "py -3.12" && set PYCMD=py -3.12
if not defined PYCMD call :probe "py -3.11" && set PYCMD=py -3.11
if not defined PYCMD call :probe "py -3.13" && set PYCMD=py -3.13
if not defined PYCMD call :probe "python" && set PYCMD=python
if not defined PYCMD (
    echo [ERROR] Tidak ada Python 64-bit versi 3.10-3.13 yang cocok.
    echo Python 3.14 TIDAK bisa dipakai untuk build GPU GTX 1060.
    echo.
    echo Cara termudah - pasang Python 3.12 lewat py launcher:
    echo     py install 3.12
    echo atau unduh Python 3.12 64-bit dari https://www.python.org/downloads/
    echo Setelah itu jalankan ulang file ini.
    pause
    exit /b 1
)
echo Python yang dipakai: %PYCMD%

REM --- venv: buat baru, atau buat ulang bila Python-nya tidak cocok ---
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python -c "import sys,struct; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,14) and struct.calcsize('P') == 8 else 1)" >nul 2>nul
    if errorlevel 1 (
        echo .venv lama memakai versi Python yang tidak cocok - membuat ulang...
        rmdir /s /q ".venv"
    )
)
if not exist ".venv" (
    echo Membuat virtual environment dengan %PYCMD%...
    %PYCMD% -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment gagal dibuat.
    echo Hapus folder .venv secara manual lalu jalankan ulang file ini.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip >nul

REM --- Langkah 1: pastikan PyTorch bisa membaca GPU GTX 1060 ---
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
    echo GPU belum terbaca - memasang PyTorch CUDA 12.1 untuk GTX 1060...
    echo ^(Unduhan besar ~2,5 GB, hanya sekali. Jangan tutup jendela ini.^)
    python -m pip uninstall -y torch torchvision >nul 2>nul
    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    if errorlevel 1 (
        echo [ERROR] Gagal memasang PyTorch CUDA.
        echo Penyebab tersering: versi Python tidak cocok atau koneksi
        echo ke download.pytorch.org terputus. Cek README bagian GPU.
        pause
        exit /b 1
    )
) else (
    echo PyTorch CUDA sudah siap.
)

REM --- Langkah 2: dependensi utama + wajah (mode customers wajib wajah) ---
echo Memeriksa / memasang dependensi utama...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Gagal memasang dependensi. Cek koneksi internet lalu coba lagi.
    pause
    exit /b 1
)
echo Memasang InsightFace + onnxruntime-gpu (mode customers)...
python -m pip install -r requirements-face.txt
REM Cek kesehatan onnxruntime: instalasi campuran bisa rusak (error:
REM module 'onnxruntime' has no attribute 'InferenceSession').
REM Versi dipin ke 1.20.2 (build CUDA 12) - lihat run_counter.bat.
python -c "import onnxruntime as o; o.InferenceSession" 2>nul
if errorlevel 1 (
    echo onnxruntime terdeteksi rusak - memasang ulang bersih...
    python -m pip uninstall -y onnxruntime onnxruntime-gpu
    python -m pip install "onnxruntime-gpu==1.20.2"
)

REM --- Langkah 3: lapor status GPU sebelum jalan ---
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'TIDAK TERBACA - script jalan di CPU, perbarui driver NVIDIA')"
echo.
echo Menjalankan customer counter...
echo Dashboard web: http://127.0.0.1:8080 (mode multi: supervisor start duluan, worker kamera memuat model di latar belakang).
python people_counter.py --mode customers %*
set "RUN_EXIT=%ERRORLEVEL%"

echo.
if not defined CCTV_ONE_CLICK pause
exit /b %RUN_EXIT%

REM ============================================================
REM  :probe "perintah python"
REM  Sukses (errorlevel 0) hanya bila perintah itu benar-benar
REM  menjalankan Python 64-bit 3.10-3.13 dan mencetak PYOK.
REM ============================================================
:probe
set PROBE_OK=
for /f "delims=" %%O in ('%~1 -c "import sys,struct; print('PYOK' if (3,10) <= sys.version_info[:2] < (3,14) and struct.calcsize('P') == 8 else 'NO')" 2^>nul') do set PROBE_OK=%%O
if "%PROBE_OK%"=="PYOK" exit /b 0
exit /b 1
