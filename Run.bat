@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo  The Python environment is missing. Run setup first:
  echo    powershell -ExecutionPolicy Bypass -File setup.ps1
  echo.
  pause
  exit /b 1
)

if "%~1"=="" (
  ".venv\Scripts\python.exe" pipeline.py menu
) else (
  ".venv\Scripts\python.exe" pipeline.py %*
)

if errorlevel 1 (
  echo.
  echo  The pipeline exited with an error. See logs\pipeline.log
  pause
  exit /b 1
)
