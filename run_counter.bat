@echo off
REM ============================================================
REM  CCTV People Counter - launcher Windows, SIAP GPU GTX 1060
REM  Klik dua kali file ini, atau jalankan dari Command Prompt:
REM    run_counter.bat --url "rtsp://user:pass@IP:554/..."
REM  Semua argumen diteruskan ke people_counter.py
REM
REM  Launcher ini menyiapkan sendiri PyTorch build CUDA 12.1
REM  (torch 2.5.1) yang masih mendukung GTX 1060 / Pascal.
REM  Build itu butuh Python 64-bit 3.10-3.13 (disarankan 3.12).
REM  Python yang cocok dicari dengan MENJALANKAN kode probe
REM  (bukan cek --version: exit code py launcher tidak andal),
REM  dan .venv dibuat ulang bila versi Python-nya tidak cocok.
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

REM --- Langkah 2: dependensi utama ---
echo Memeriksa / memasang dependensi utama...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Gagal memasang dependensi. Cek koneksi internet lalu coba lagi.
    pause
    exit /b 1
)

REM --- Langkah 3: mode wajah (--faces) -> InsightFace di GPU ---
echo %*| findstr /C:"--faces" /C:"customers" >nul
if not errorlevel 1 (
    echo Mode wajah aktif - memasang InsightFace + onnxruntime-gpu...
    python -m pip install -r requirements-face.txt
    REM Cek kesehatan onnxruntime: downgrade/upgrade silang bisa meninggalkan
    REM instalasi campuran (error: module 'onnxruntime' has no attribute
    REM 'InferenceSession'). Jika rusak, pasang ulang bersih.
    REM Versi dipin ke 1.20.2 (build CUDA 12): onnxruntime-gpu terbaru memakai
    REM CUDA 13 yang gagal load di samping PyTorch cu121, dan CUDA 13 sudah
    REM tidak mendukung GTX 1060 (Pascal).
    python -c "import onnxruntime as o; o.InferenceSession" 2>nul
    if errorlevel 1 (
        echo onnxruntime terdeteksi rusak - memasang ulang bersih...
        python -m pip uninstall -y onnxruntime onnxruntime-gpu
        python -m pip install "onnxruntime-gpu==1.20.2"
    )
)

REM --- Langkah 4: lapor status GPU sebelum jalan ---
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'TIDAK TERBACA - script jalan di CPU, perbarui driver NVIDIA')"
echo.
echo Menjalankan people counter...
python people_counter.py %*

echo.
pause
endlocal
exit /b 0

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
