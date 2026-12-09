@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"

set "PY_EXE=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0..\.venv_cohere_eval\Scripts\python.exe" set "PY_EXE=%~dp0..\.venv_cohere_eval\Scripts\python.exe"

echo [Cohere Transcribe 2.0 + Whisper-VAD] Cloud: Modal GPU (L4, binaural, SRT + LRC)
if "%~1"=="" goto :interactive
"%PY_EXE%" -m modal run "%~dp0modal_infer.py" --gpu L4 --channel-mode binaural --output-format srt,lrc --input-path "%~1"
goto :after_run
:interactive
"%PY_EXE%" -m modal run "%~dp0modal_infer.py" --gpu L4 --channel-mode binaural --output-format srt,lrc
:after_run

if errorlevel 1 (
  echo [ERROR] Process exited with code %errorlevel%.
  if not defined NO_PAUSE pause
  exit /b %errorlevel%
)
if not defined NO_PAUSE pause
