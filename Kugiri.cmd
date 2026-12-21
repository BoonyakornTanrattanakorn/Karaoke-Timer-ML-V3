@echo off
rem Kugiri launcher: double-click this file.
rem   1. finds uv (installs it for the current user if missing; no administrator rights)
rem   2. installs the program's parts from the lock file (uv sync --frozen, no dev tools)
rem   3. opens the Kugiri window without leaving a console window behind
rem Anything that goes wrong stays on screen until a key is pressed.
setlocal EnableExtensions
cd /d "%~dp0"
title Kugiri
echo.
echo   Kugiri
echo   ------
echo.

rem ---------------------------------------------------------------- 1. uv
if defined KUGIRI_APP_HOME (set "KHOME=%KUGIRI_APP_HOME%") else (set "KHOME=%LOCALAPPDATA%\Kugiri")
set "UVDIR=%KHOME%\uv"
set "UV="
where uv >nul 2>nul
if not errorlevel 1 set "UV=uv"
if not defined UV if exist "%UVDIR%\uv.exe" set "UV=%UVDIR%\uv.exe"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if defined UV goto have_uv

echo   Step 1 of 3: installing uv, the tool that sets up Python for Kugiri.
echo   This happens once, for your Windows account only (no administrator rights).
echo.
set "UV_INSTALL_DIR=%UVDIR%"
set "UV_NO_MODIFY_PATH=1"
rem A PowerShell 7 terminal passes on a module path that breaks Windows PowerShell; empty = its own default.
set "PSModulePath="
call powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 goto fail_uv
if exist "%UVDIR%\uv.exe" set "UV=%UVDIR%\uv.exe"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV goto fail_uv
echo.
goto sync

:have_uv
echo   Step 1 of 3: uv found.

rem ---------------------------------------------------------------- 2. packages
:sync
echo   Step 2 of 3: checking the program's parts.
echo   The first time this downloads several gigabytes (mostly PyTorch) and can take
echo   a while. Later starts take a few seconds. Please leave this window open.
echo.
rem --inexact: only add what is missing, so a developer's checkout keeps its other tools
call "%UV%" sync --frozen --inexact --no-dev --extra app
if errorlevel 1 goto sync_failed
if not exist ".venv" goto fail_sync
echo ok> ".venv\kugiri-sync-ok"
goto start_app

:sync_failed
rem No internet is fine when everything was installed by an earlier run.
if exist ".venv\kugiri-sync-ok" if exist ".venv\Scripts\pythonw.exe" (
  echo.
  echo   Could not check for updates ^(no internet?^). Starting what is already installed.
  goto start_app
)
goto fail_sync

rem ---------------------------------------------------------------- 3. window
:start_app
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" goto fail_start
echo.
echo   Step 3 of 3: opening Kugiri. This window closes by itself.
start "" "%PYW%" -m kugiri.app
if errorlevel 1 goto fail_start
timeout /t 2 /nobreak >nul
exit /b 0

rem ---------------------------------------------------------------- errors
:fail_uv
echo.
echo   Could not install uv. Please check your internet connection and try again.
echo   If it keeps failing, install uv yourself from https://docs.astral.sh/uv/ and run this file again.
goto end_fail

:fail_sync
echo.
echo   Could not install the program's parts. The messages above say why. Common causes:
echo     - no internet connection, or a firewall / antivirus blocking downloads
echo     - not enough free disk space ^(10 GB free is a safe amount^)
echo   Fix that and run this file again; it continues where it stopped.
goto end_fail

:fail_start
echo.
echo   The program is installed but did not start ^(%PYW% is missing or failed^).
echo   Delete the folder "%~dp0.venv" and run this file again.
goto end_fail

:end_fail
echo.
pause
exit /b 1
