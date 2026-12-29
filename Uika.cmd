@echo off
rem Uika launcher: double-click this file.
rem   1. finds uv (installs it for the current user if missing; no administrator rights)
rem   2. installs the program's parts from the lock file (uv sync --frozen, no dev tools). PyTorch comes in two builds,
rem      for NVIDIA cards (cuda) or for the processor only (cpu); the choice is kept in uika-build.txt.
rem   3. opens the Uika window without leaving a console window behind
rem With --setup-only it installs everything, downloads the models and opens no window.
rem Uika's setup writes uika-build.txt and uika-home.txt (the folder for the models and caches).
rem Anything that goes wrong stays on screen until a key is pressed.
setlocal EnableExtensions
cd /d "%~dp0"
title Uika
echo.
echo   Uika
echo   ----
echo.

rem ---------------------------------------------------------------- 1. uv
set "KHOME=%UIKA_APP_HOME%"
set "OWNCACHE="
if not defined KHOME if exist "uika-home.txt" call :read_home
if not defined KHOME set "KHOME=%LOCALAPPDATA%\Uika"
set "UVDIR=%KHOME%\uv"
set "UV="
where uv >nul 2>nul
if not errorlevel 1 set "UV=uv"
if not defined UV if exist "%UVDIR%\uv.exe" set "UV=%UVDIR%\uv.exe"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if defined UV goto have_uv

echo   Step 1 of 3: installing uv, the tool that sets up Python for Uika.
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
set "BUILD="
set "ASKED="
if exist "uika-build.txt" set /p BUILD=<"uika-build.txt"
if "%BUILD%"=="cpu" goto build_known
if "%BUILD%"=="cuda" goto build_known
call :find_card
set "BUILD=cpu"
if not defined CARD goto build_known
if "%~1"=="--setup-only" set "BUILD=cuda" & goto build_known
echo.
echo   This PC has an NVIDIA graphics card. Which version of Uika do you want?
echo.
echo     1 = Graphics card    2.9 GB to download, 4.5 GB on disk, about 20 seconds per song
echo     2 = Processor only   0.8 GB to download, 1.7 GB on disk, 1 to 2 minutes or more per song
echo.
:ask_build
set "ANSWER=1"
set /p "ANSWER=  Type 1 or 2 and press Enter (only Enter = 1): "
if "%ANSWER%"=="1" set "BUILD=cuda" & goto build_asked
if "%ANSWER%"=="2" goto build_asked
goto ask_build
:build_asked
set "ASKED=1"
echo.

:build_known
echo   Step 2 of 3: checking the program's parts.
if "%BUILD%"=="cuda" (
  echo   The first time this downloads about 2.3 GB ^(PyTorch for NVIDIA cards^) and can take
) else (
  echo   The first time this downloads about 0.3 GB ^(PyTorch for the processor^) and can take
)
echo   a while. Later starts take a few seconds. Please leave this window open.
echo.
rem --inexact: only add what is missing, so a developer's checkout keeps its other tools
call "%UV%" sync --frozen --inexact --no-dev --extra app --extra %BUILD%
if errorlevel 1 goto sync_failed
if not exist ".venv" goto fail_sync
echo ok> ".venv\uika-sync-ok"
if defined ASKED (echo %BUILD%)> "uika-build.txt"
goto start_app

:sync_failed
rem No internet is fine when everything was installed by an earlier run.
if exist ".venv\uika-sync-ok" if exist ".venv\Scripts\pythonw.exe" (
  echo.
  echo   Could not check for updates ^(no internet?^). Starting what is already installed.
  goto start_app
)
goto fail_sync

rem ---------------------------------------------------------------- 3. window
:start_app
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" goto fail_start
if not "%~1"=="--setup-only" goto open_window
"%~dp0.venv\Scripts\python.exe" -m uika.app --setup-only
if errorlevel 1 exit /b 1
call :clean_cache
exit /b 0

:open_window
echo.
echo   Step 3 of 3: opening Uika. This window closes by itself.
start "" "%PYW%" -m uika.app
if errorlevel 1 goto fail_start
call :clean_cache
timeout /t 2 /nobreak >nul
exit /b 0

rem ---------------------------------------------------------------- helpers
rem The folder chosen in the setup (UTF-8). uv then keeps its cache and Python there too, not on the system drive.
:read_home
set "CP="
for /f "tokens=2 delims=:." %%c in ('chcp') do set /a "CP=%%c"
chcp 65001 >nul
for /f "usebackq delims=" %%h in ("uika-home.txt") do set "KHOME=%%h"
if defined CP chcp %CP% >nul
if not defined KHOME exit /b 0
if /i not "%KHOME%"=="%LOCALAPPDATA%\Uika" set "UIKA_APP_HOME=%KHOME%"
set "UV_CACHE_DIR=%KHOME%\cache"
set "UV_PYTHON_INSTALL_DIR=%KHOME%\python"
set "OWNCACHE=1"
exit /b 0

rem The downloaded packages are installed now; a cache on another drive would keep a second copy of everything.
rem On a hard disk this can take a minute, so it is done when Uika is already open.
:clean_cache
if defined OWNCACHE if exist "%UV_CACHE_DIR%" call "%UV%" cache clean >nul 2>nul
exit /b 0

rem CARD=1 if there is an NVIDIA card this PyTorch can use (RTX 20 / GTX 16 series or newer, as in gpu.py)
:find_card
set "CARD="
for /f "tokens=1,2 delims=. " %%a in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul ^| findstr /r "^[0-9][0-9]*\.[0-9]"') do (
  if %%a GEQ 8 set "CARD=1"
  if %%a==7 if %%b GEQ 5 set "CARD=1"
)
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
