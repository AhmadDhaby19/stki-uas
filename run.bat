@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set TOKENIZERS_PARALLELISM=false

echo ========================================
echo  Two-Stage Retrieval - STKI UAS
echo ========================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv tidak ditemukan.
  echo Jalankan sekali:
  echo   uv venv --python 3.11 .venv
  echo   uv pip install --python .venv/Scripts/python.exe -r requirements.txt
  echo.
  pause
  exit /b 1
)

if not exist "data\corpus.jsonl" (
  echo [INFO] Korpus belum ada, membangun 3000 dokumen...
  ".venv\Scripts\python.exe" build_real_corpus.py
  if errorlevel 1 (
    echo [ERROR] Gagal membangun korpus.
    pause
    exit /b 1
  )
)

netstat -ano | findstr ":8000 " | findstr LISTENING >nul
if not errorlevel 1 (
  echo [ERROR] Port 8000 sudah dipakai. Tutup proses lain dulu.
  pause
  exit /b 1
)

echo Server: http://127.0.0.1:8000
echo Browser terbuka otomatis setelah server siap.
echo Tutup jendela ini (atau Ctrl+C) untuk berhenti.
echo.

start "" powershell -WindowStyle Hidden -Command ^
  "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 2|Out-Null;Start-Process http://127.0.0.1:8000;break}catch{Start-Sleep 1}}"

".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8000
echo.
echo Server berhenti.
pause
