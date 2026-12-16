@echo off
REM ============================================================
REM  Perbaikan onnxruntime untuk mode wajah (--faces)
REM  Pasang ulang BERSIH onnxruntime-gpu 1.20.2 (build CUDA 12).
REM  Memperbaiki error campuran versi, misalnya:
REM    module 'onnxruntime' has no attribute 'InferenceSession'
REM    Failed to load cublasLt64_13.dll (build CUDA 13)
REM ============================================================
cd /d %~dp0
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

echo Menghapus onnxruntime lama (CPU + GPU)...
python -m pip uninstall -y onnxruntime onnxruntime-gpu

echo Memasang onnxruntime-gpu==1.20.2 (CUDA 12)...
python -m pip install "onnxruntime-gpu==1.20.2"
if errorlevel 1 (
    echo [ERROR] Gagal memasang onnxruntime-gpu. Cek koneksi internet lalu coba lagi.
    pause
    exit /b 1
)

echo.
echo Verifikasi:
python -c "import onnxruntime as ort; print('onnxruntime', ort.__version__); print('providers:', ort.get_available_providers())"
echo.
echo Selesai. Jika versi 1.20.2 dan ada CUDAExecutionProvider di daftar,
echo mode wajah siap jalan di GPU lewat run_counter.bat --faces.
pause
