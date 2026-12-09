@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"

set "PY_EXE=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0..\.venv_cohere_eval\Scripts\python.exe" set "PY_EXE=%~dp0..\.venv_cohere_eval\Scripts\python.exe"

echo [Cohere Transcribe 2.0 Nano + Whisper-VAD] Mode: mix (SRT)
"%PY_EXE%" "%~dp0infer.py" --model CohereLabs/cohere-transcribe-2.0-nano --channel_mode mix --output_format srt %*

if errorlevel 1 (
  echo [ERROR] Process exited with code %errorlevel%.
  if not defined NO_PAUSE pause
  exit /b %errorlevel%
)
if not defined NO_PAUSE pause
