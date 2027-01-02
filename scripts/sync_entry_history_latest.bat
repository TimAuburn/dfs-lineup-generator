@echo off
REM Import the newest DraftKings entry history CSV from Downloads.
REM Does not download, delete, or rewrite the browser file. Does not print secrets.
setlocal
cd /d "%~dp0.."

set "PYTHON="
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if not defined PYTHON if exist "venv\Scripts\python.exe" set "PYTHON=venv\Scripts\python.exe"
if not defined PYTHON (
  echo Could not find .venv\Scripts\python.exe or venv\Scripts\python.exe
  exit /b 1
)

"%PYTHON%" scripts\sync_entry_history.py --latest-download %*
exit /b %ERRORLEVEL%
