@echo off
setlocal
title doppel (keep this window open)
cd /d "%~dp0"
echo.
echo   doppel
echo   ------
echo.

rem Everything is kept inside this folder: Python, packages and models. Delete the folder to remove it all.
set "UV_CACHE_DIR=%~dp0tools\cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0tools\python"
set "PYTHONUTF8=1"

rem ---------- 1. uv, a small tool that installs Python and the packages ----------
set "UV=%~dp0tools\uv.exe"
if exist "%UV%" goto have_uv
echo   Getting the installer (one time)...
set "UV_INSTALL_DIR=%~dp0tools"
set "UV_NO_MODIFY_PATH=1"
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" >nul 2>&1
if not exist "%UV%" goto no_uv

:have_uv
rem ---------- 2. Python and the packages ----------
if not exist ".venv" echo   Installing (one time, a few minutes)...
"%UV%" sync --frozen --quiet || goto setup_failed

rem ---------- 3. Start ----------
echo.
echo   Starting... the page opens in your browser: http://127.0.0.1:7871
echo   Keep this window open (you can minimise it). Close it to stop doppel.
echo.
".venv\Scripts\python.exe" -m doppel %*
if errorlevel 1 pause
exit /b

:no_uv
echo.
echo   Couldn't get the installer. Check your internet connection, then double-click start.bat again.
echo   Still stuck? Install uv yourself: https://docs.astral.sh/uv/getting-started/installation/
pause
exit /b 1

:setup_failed
echo.
echo   Setup didn't finish (usually the internet dropped, or the disk is full).
echo   Double-click start.bat to continue where it stopped.
pause
exit /b 1
