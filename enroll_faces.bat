@echo off
REM ============================================================
REM  Simpan wajah manual (enrollment) - CCTV People Counter
REM
REM  1. Taruh foto wajah di folder enrolled\ (nama file = nama
REM     orang, mis. Budi.jpg, Budi_2.jpg, Sari Dewi.png).
REM     Beberapa foto per orang = lebih akurat.
REM  2. Klik dua kali file ini.
REM  3. Wajah tersimpan TIDAK dihitung sebagai customer oleh
REM     run_customers.bat (label "DIKENAL: nama" di dashboard).
REM
REM  Opsi lain (dari Command Prompt):
REM    enroll_faces.bat --list
REM    enroll_faces.bat --remove "Budi"
REM ============================================================
setlocal
cd /d "%~dp0"

if not exist "enrolled" mkdir "enrolled"

REM --- Pakai .venv yang sama dengan run_customers.bat bila ada ---
if exist ".venv\Scripts\python.exe" (
    call ".venv\Scripts\activate.bat"
    goto :run
)

REM --- Belum ada venv: buat dan pasang dependensi wajah saja ---
REM (tanpa PyTorch; enrollment dari foto diam cukup jalan di CPU,
REM  dan otomatis memakai GPU bila onnxruntime-gpu terbaca)
set PYCMD=
call :probe "py -3.12" && set PYCMD=py -3.12
if not defined PYCMD call :probe "py -3.11" && set PYCMD=py -3.11
if not defined PYCMD call :probe "py -3.13" && set PYCMD=py -3.13
if not defined PYCMD call :probe "python" && set PYCMD=python
if not defined PYCMD (
    echo [ERROR] Tidak ada Python 64-bit versi 3.10-3.13 yang cocok.
    echo Pasang Python 3.12 dari https://www.python.org/downloads/
    echo lalu jalankan ulang file ini.
    pause
    exit /b 1
)
echo Membuat virtual environment dengan %PYCMD%...
%PYCMD% -m venv .venv
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip >nul
echo Memasang dependensi wajah (InsightFace + onnxruntime-gpu 1.20.2)...
python -m pip install "opencv-python>=4.8" "numpy>=1.24"
python -m pip install -r requirements-face.txt
python -c "import onnxruntime as o; o.InferenceSession" 2>nul
if errorlevel 1 (
    echo onnxruntime terdeteksi rusak - memasang ulang bersih...
    python -m pip uninstall -y onnxruntime onnxruntime-gpu
    python -m pip install "onnxruntime-gpu==1.20.2"
)

:run
python enroll_faces.py %*
echo.
pause
endlocal
exit /b 0

:probe
set PROBE_OK=
for /f "delims=" %%O in ('%~1 -c "import sys,struct; print('PYOK' if (3,10) <= sys.version_info[:2] < (3,14) and struct.calcsize('P') == 8 else 'NO')" 2^>nul') do set PROBE_OK=%%O
if "%PROBE_OK%"=="PYOK" exit /b 0
exit /b 1
