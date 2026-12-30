@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Preparing...

rem --- Find uv.exe (PATH, user install, or winget install location) ---
set "UV="
call :find_uv
if defined UV goto have_uv

rem --- uv not found: try installing it with winget, then search again ---
where winget >nul 2>nul
if not errorlevel 1 (
  echo Installing uv with winget...
  winget install --id=astral-sh.uv -e --accept-source-agreements --accept-package-agreements
  call :find_uv
)
if defined UV goto have_uv

rem --- Fallback: no uv, use system Python instead ---
set "PY="
py -3.12 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3.12"
if defined PY goto have_py
py -3 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY goto have_py
python --version >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto have_py

rem --- Neither uv nor Python: install Python 3.12 with winget ---
echo uv and Python were not found on this computer.
where winget >nul 2>nul
if errorlevel 1 (
  echo winget is also unavailable, so nothing could be installed automatically.
  echo Please install Python 3.12 from https://www.python.org/downloads/ then double-click run.bat again.
  pause
  exit /b 1
)
echo Installing Python 3.12 with winget...
winget install --id=Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
  echo Installing Python 3.12 failed. Check your internet connection and try again.
  pause
  exit /b 1
)
echo Python 3.12 was installed. Please close this window and double-click run.bat again.
pause
exit /b 0

:have_uv
echo Using uv: %UV%
if exist .venv if not exist .venv\Scripts\python.exe rmdir /s /q .venv
if not exist .venv "%UV%" venv --python 3.12
if errorlevel 1 (
  echo Step failed: creating the virtual environment with uv.
  pause
  exit /b 1
)
"%UV%" pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 (
  echo Step failed: installing requirements. Check your internet connection.
  pause
  exit /b 1
)
goto render

:have_py
echo uv not found, using Python: %PY%
if exist .venv if not exist .venv\Scripts\python.exe rmdir /s /q .venv
if not exist .venv %PY% -m venv .venv
if errorlevel 1 (
  echo Step failed: creating the virtual environment with Python.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Step failed: installing requirements. Check your internet connection.
  pause
  exit /b 1
)
goto render

:render
echo Rendering, please wait...
.venv\Scripts\python.exe render.py tamsui_vertical
if errorlevel 1 (
  echo Step failed: rendering the video.
  pause
  exit /b 1
)
echo Done. Video saved to:
echo %CD%\out\formflux_tamsui_vertical.mp4
start "" "out\formflux_tamsui_vertical.mp4"
pause
exit /b 0

:find_uv
for %%P in ("%USERPROFILE%\.local\bin\uv.exe" "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe") do if not defined UV if exist %%P set "UV=%%~P"
if not defined UV for /f "delims=" %%P in ('where uv 2^>nul') do if not defined UV set "UV=%%P"
goto :eof
