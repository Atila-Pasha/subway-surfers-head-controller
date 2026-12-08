@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if exist ".venv\Scripts\python.exe" goto install
set "SUBWAY_PYTHON=python"
python -c "import sys; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize.bit_length() > 32))" >nul 2>&1
if not errorlevel 1 goto create
set "SUBWAY_PYTHON=py -3"
%SUBWAY_PYTHON% -c "import sys; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize.bit_length() > 32))"
if errorlevel 1 goto python_error

:create
%SUBWAY_PYTHON% -m venv .venv || exit /b 1

:install
".venv\Scripts\python.exe" -c "import sys; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize.bit_length() > 32))"
if errorlevel 1 goto python_error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" setup_model.py
exit /b %errorlevel%

:python_error
echo Install 64-bit Python 3.12 or newer with Tcl/Tk support, then run setup.cmd again.
exit /b 1
