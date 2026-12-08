@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Run setup.cmd first.
    exit /b 1
)
".venv\Scripts\python.exe" controller.py %*
exit /b %errorlevel%
