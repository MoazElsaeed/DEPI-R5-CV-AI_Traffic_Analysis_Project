@echo off
title Traffic Intelligence - Setup
cd /d "%~dp0"
set "PY="
for %%D in (venv .venv env) do call :try "%~dp0%%D\Scripts\python.exe"
call :try python
call :try py
for %%B in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%" "C:") do (
    call :try "%%~B\anaconda3\python.exe"
    call :try "%%~B\miniconda3\python.exe"
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do call :try "%%~D\python.exe"

if not defined PY (
    echo Python was not found. Install it from python.org
    echo and tick "Add Python to PATH", then run Setup.bat again.
    pause
    exit /b 1
)

echo Installing libraries. This needs internet and may take several minutes...
"%PY%" -m pip install "streamlit>=1.52" pandas numpy altair opencv-python ultralytics lap imageio-ffmpeg
if errorlevel 1 (
    echo.
    echo Setup FAILED. Take a screenshot of the error above.
) else (
    echo.
    echo Setup finished. Now open Start_Project.bat
)
pause
exit /b

:try
if defined PY exit /b
"%~1" -c "import sys" >nul 2>&1 && set "PY=%~1"
exit /b
