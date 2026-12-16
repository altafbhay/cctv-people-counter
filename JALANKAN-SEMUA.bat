@echo off
setlocal EnableExtensions DisableDelayedExpansion
title CCTV Customer Counter + Dashboard
cd /d "%~dp0"

REM ============================================================
REM  JALANKAN-SEMUA.bat - satu klik untuk mode customers +
REM  dashboard web port 8080 + semua fitur v7 (background
REM  hemat + multi-kamera lewat dashboard).
REM
REM  URL RTSP dibaca dari config-kamera.txt di folder ini.
REM  Bila file itu belum ada / belum berisi URL valid, launcher
REM  meminta URL sekali lalu menyimpannya untuk klik berikutnya.
REM
REM  URL diteruskan lewat environment variable CCTV_RTSP_URL,
REM  BUKAN argumen command line. Cara ini menghindari kerusakan
REM  quoting pada URL yang mengandung ampersand atau persen.
REM  URL lengkap tidak pernah ditampilkan ke console.
REM ============================================================

set "CONFIG_FILE=%~dp0config-kamera.txt"
set "CCTV_CONFIG_PATH=%CONFIG_FILE%"
set "CCTV_RTSP_URL="
set "PORT_SUDAH_DIPAKAI="

echo ============================================================
echo   CCTV CUSTOMER COUNTER + DASHBOARD
echo ============================================================
echo Mode customers multi-kamera, dashboard, performa komputer,
echo wajah dikenal, dedup customer, kelola foto karyawan, dan
echo tambah kamera lain dari dashboard akan dijalankan.
echo Stream RTSP tetap terhubung selama menghitung; mode
echo background hanya mematikan jendela + preview supaya hemat.
echo.

if not exist "%~dp0run_customers.bat" goto file_tidak_lengkap
if not exist "%~dp0people_counter.py" goto file_tidak_lengkap

echo [Tahap 1/4] Membaca URL kamera...
if exist "%~dp0cameras.json" goto kamera_dari_json
if not exist "%CONFIG_FILE%" goto minta_url

REM Ambil baris pertama yang bukan kosong/komentar (#, ;, //).
REM PowerShell dipakai supaya parsing aman dan URL tidak perlu
REM di-echo. Hasilnya masuk ke environment variable saja.
for /f "usebackq delims=" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$p=$env:CCTV_CONFIG_PATH; if (Test-Path -LiteralPath $p) { foreach ($raw in [IO.File]::ReadAllLines($p)) { $line=$raw.Trim(); if ($line -and -not $line.StartsWith('#') -and -not $line.StartsWith(';') -and -not $line.StartsWith('//')) { if ($line -match '^(?i)rtsps?://\S+$' -and $line -notmatch 'USERNAME:PASSWORD|IP_KAMERA') { Write-Output $line }; break } } }"`) do set "CCTV_RTSP_URL=%%A"

if defined CCTV_RTSP_URL goto url_dari_config
echo config-kamera.txt belum berisi URL RTSP yang valid.
goto minta_url

:url_dari_config
echo URL kamera dibaca dari config-kamera.txt ^(tidak ditampilkan^).
echo Kamera itu diimpor otomatis sebagai kamera pertama;
echo kamera lain ditambah dari dashboard.
goto pilih_mode

:kamera_dari_json
echo Daftar kamera dibaca dari cameras.json ^(URL tidak ditampilkan^).
goto pilih_mode

:minta_url
echo.
echo Paste URL RTSP kamera di bawah ini, lalu tekan Enter.
echo Contoh format: rtsp://USERNAME:PASSWORD@IP_KAMERA:554/PATH_STREAM
echo URL hanya diminta sekali dan akan disimpan ke config-kamera.txt.
echo.
set "CCTV_RTSP_URL="
set /p "CCTV_RTSP_URL=URL RTSP: "
if not defined CCTV_RTSP_URL goto url_kosong

:trim_kiri
if not "%CCTV_RTSP_URL:~0,1%"==" " goto trim_kanan
set "CCTV_RTSP_URL=%CCTV_RTSP_URL:~1%"
if defined CCTV_RTSP_URL goto trim_kiri
goto url_kosong

:trim_kanan
if not "%CCTV_RTSP_URL:~-1%"==" " goto validasi_url
set "CCTV_RTSP_URL=%CCTV_RTSP_URL:~0,-1%"
if defined CCTV_RTSP_URL goto trim_kanan
goto url_kosong

:validasi_url
powershell -NoProfile -ExecutionPolicy Bypass -Command "if ($env:CCTV_RTSP_URL -match '^(?i)rtsps?://\S+$' -and $env:CCTV_RTSP_URL -notmatch 'USERNAME:PASSWORD|IP_KAMERA') { exit 0 } else { exit 1 }" >nul 2>nul
if errorlevel 1 goto url_tidak_valid

REM Simpan lewat PowerShell + environment variable agar karakter
REM khusus pada URL tidak ditafsirkan ulang oleh cmd.exe.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$lines=@('# URL RTSP kamera untuk JALANKAN-SEMUA.bat','# File ini berisi kredensial kamera. Jangan dibagikan.',$env:CCTV_RTSP_URL); [IO.File]::WriteAllLines($env:CCTV_CONFIG_PATH,$lines,[Text.UTF8Encoding]::new($false))" >nul 2>nul
if errorlevel 1 goto simpan_config_gagal
echo URL tersimpan di config-kamera.txt untuk klik berikutnya.
echo PENTING: file itu berisi kredensial kamera, jangan dibagikan.
goto pilih_mode

:simpan_config_gagal
echo [PERINGATAN] URL tidak bisa disimpan ke config-kamera.txt.
echo Program tetap dilanjutkan, tetapi klik berikutnya URL akan
echo diminta lagi. Periksa izin tulis folder ini.
goto cek_port

:url_kosong
echo.
echo [ERROR] URL RTSP kosong. Program tidak dijalankan.
echo Jalankan lagi file ini lalu paste URL kamera.
pause
exit /b 1

:url_tidak_valid
echo.
echo [ERROR] URL harus diawali rtsp:// atau rtsps:// dan tidak
echo boleh masih memakai placeholder contoh.
echo Coba paste ulang URL yang benar.
goto minta_url

:pilih_mode
echo.
echo [Tahap 2/4] Pilih mode jalan:
echo   1 = Normal + preview dashboard nyala
echo   2 = Background hemat ^(tanpa jendela, preview mati,
echo       deteksi lebih jarang + resolusi lebih rendah^)
echo       Penghitungan tetap jalan sama; dashboard tetap bisa
echo       dibuka untuk angka/performa/karyawan/kamera, dan
echo       preview bisa dinyalakan lagi dari dashboard.
echo Pilihan otomatis 1 dalam 15 detik bila tidak ditekan.
choice /C 12 /N /T 15 /D 1 /M "Pilih mode [1/2]: "
if errorlevel 2 goto mode_hemat
set "MODE_ARGS="
echo Mode: normal + preview.
goto cek_port

:mode_hemat
set "MODE_ARGS=--background --profile hemat"
echo Mode: background hemat. Orang yang lewat sangat cepat /
echo wajah kecil lebih mungkin terlewat dibanding mode normal.
goto cek_port

:cek_port
echo.
echo [Tahap 3/4] Memeriksa port dashboard 8080...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Remove-Item Env:CCTV_RTSP_URL -ErrorAction SilentlyContinue; $c=[Net.Sockets.TcpClient]::new(); try { $t=$c.ConnectAsync('127.0.0.1',8080); if ($t.Wait(700) -and $c.Connected) { exit 0 } else { exit 1 } } catch { exit 1 } finally { $c.Dispose() }" >nul 2>nul
if not errorlevel 1 goto port_dipakai
echo Port 8080 bebas.
goto jalankan

:port_dipakai
set "PORT_SUDAH_DIPAKAI=1"
echo [PERINGATAN] Port 8080 sudah dipakai proses lain sebelum start.
echo Itu bisa dashboard lama atau aplikasi lain. Program tetap
echo dilanjutkan dan tidak ada proses yang dimatikan otomatis.
echo Untuk memeriksa pemilik port, buka Command Prompt lalu jalankan:
echo     netstat -ano ^| findstr :8080
echo Bila dashboard baru gagal dibuka, tutup aplikasi pemilik port
echo itu atau tutup dashboard lama, lalu jalankan file ini lagi.

:jalankan
echo.
echo [Tahap 4/4] Menyiapkan Python, dependensi, GPU, dan model...
echo Tahap ini bisa agak lama, terutama klik pertama.
echo Dashboard supervisor start lebih dulu; worker tiap kamera
echo memuat modelnya sendiri di latar belakang.
echo Browser akan dibuka otomatis hanya setelah dashboard benar-
echo benar menjawab di http://127.0.0.1:8080
echo.
echo Jangan tutup jendela console ini selama program berjalan.
echo Cara berhenti: tekan Ctrl+C di jendela console ini
echo ^(worker semua kamera ikut dihentikan^).
echo.

REM Penunggu dashboard berjalan di latar belakang. Ia memeriksa
REM halaman dashboard tiap 2 detik, maksimal sekitar 3 menit.
REM Pemeriksaan isi halaman mencegah browser dibuka ke aplikasi
REM lain yang kebetulan memakai port 8080.
start "Menunggu dashboard CCTV" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "Remove-Item Env:CCTV_RTSP_URL -ErrorAction SilentlyContinue; $deadline=(Get-Date).AddSeconds(180); $ok=$false; while ((Get-Date) -lt $deadline) { try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8080/' -TimeoutSec 2; if ($r.StatusCode -eq 200 -and $r.Content -match 'Customer Counter -') { $ok=$true; break } } catch { }; Start-Sleep -Seconds 2 }; if ($ok) { Write-Host ''; Write-Host '[DASHBOARD SIAP] Membuka http://127.0.0.1:8080 di browser...'; Start-Process 'http://127.0.0.1:8080' } else { Write-Host ''; Write-Host '[PERINGATAN] Dashboard belum terdeteksi di http://127.0.0.1:8080 setelah 3 menit.'; Write-Host 'Browser tidak dibuka otomatis supaya tidak muncul refused to connect.'; Write-Host 'Cek jendela console ini: bila masih install atau memuat model, tunggu sampai muncul baris Dashboard web.'; Write-Host 'Bila muncul PERINGATAN dashboard gagal dibuka di port 8080, port itu sedang dipakai proses lain.'; Write-Host 'Setelah baris Dashboard web muncul, buka manual http://127.0.0.1:8080' }"

set "CCTV_ONE_CLICK=1"
call "%~dp0run_customers.bat" %* --port 8080 --multi %MODE_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" goto program_selesai
echo [SELESAI] Program berhenti dengan kode %EXIT_CODE%.
echo Bila dashboard tadi refused to connect, baca baris error atau
echo PERINGATAN terakhir di jendela ini sebelum menutupnya.
goto akhir

:program_selesai
echo [SELESAI] Program berhenti.

:akhir
set "CCTV_RTSP_URL="
set "CCTV_CONFIG_PATH="
pause
exit /b %EXIT_CODE%

:file_tidak_lengkap
echo [ERROR] run_customers.bat atau people_counter.py tidak ditemukan.
echo Ekstrak seluruh isi zip ke satu folder, lalu klik dua kali
echo JALANKAN-SEMUA.bat dari folder hasil ekstrak itu.
pause
exit /b 1
