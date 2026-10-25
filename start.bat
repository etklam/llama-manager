@echo off
cd /d "%~dp0"
echo ========================================
echo   llama.cpp Manager
echo ========================================
echo.

REM Prefer the project's .venv; fall back to python on PATH
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

"%PYTHON%" --version >nul 2>&1
if errorlevel 1 goto no_python

echo [INFO] Using Python: %PYTHON%
echo [INFO] Checking dependencies...
"%PYTHON%" -c "import psutil, tkinterdnd2, openai, httpx, yt_dlp, yt_dlp_ejs" >nul 2>&1
if not errorlevel 1 goto launch

echo [INFO] Missing dependencies, trying to install...
where uv >nul 2>&1
if errorlevel 1 goto install_with_pip

uv pip install --python "%PYTHON%" -r requirements.txt
if errorlevel 1 goto install_failed
goto launch

:install_with_pip
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto install_failed
goto launch

:no_python
echo [ERROR] No usable Python found.
echo         Install it first (see README), recommended:
echo           uv python install 3.12
echo           uv venv --python 3.12
echo           uv pip install -r requirements.txt
pause
exit /b 1

:install_failed
echo [ERROR] Dependency installation failed. See README.
pause
exit /b 1

:launch
echo.
echo [INFO] Starting llama.cpp Manager...
"%PYTHON%" llama_manager.py

pause
