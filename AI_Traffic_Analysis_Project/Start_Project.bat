@echo off
title AI Traffic Intelligence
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
    echo Could not find a Python installation that has Streamlit.
    echo Open the terminal you normally use and run:
    echo     python -c "import sys; print(sys.executable)"
    pause
    exit /b 1
)
"%PY%" -m streamlit run app.py
pause
exit /b

:try
if defined PY exit /b
"%~1" -c "import streamlit" >nul 2>&1 && set "PY=%~1"
exit /b
