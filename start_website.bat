@echo off
title Smart Expense Analyzer
cd /d "%~dp0"
set "LOG=%~dp0run_log.txt"
echo ==== %date% %time% ==== > "%LOG%"

rem ---- find Python (Anaconda first) ----
set "PY="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%ProgramData%\anaconda3\python.exe" set "PY=%ProgramData%\anaconda3\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\anaconda3\python.exe" set "PY=%LOCALAPPDATA%\anaconda3\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py")
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (
  echo Python was not found on this computer.>> "%LOG%"
  echo Python was not found on this computer. Tell Claude.
  pause
  exit /b
)
echo Using Python: %PY%
echo Python: %PY%>> "%LOG%"
"%PY%" --version >> "%LOG%" 2>&1

echo.
echo Step 1 of 2: Installing libraries. The first time this can take a few minutes...
"%PY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 echo PIP FAILED>> "%LOG%"

echo Step 2 of 2: Starting the website...
echo Your browser will open in about 10 seconds at http://localhost:8502
echo Keep this window open while you use the website. Close it to stop.
start "" cmd /c "timeout /t 10 >nul & start http://localhost:8502"
"%PY%" -m streamlit run app.py --server.headless true --server.port 8502 >> "%LOG%" 2>&1

echo.
echo The website has stopped. If this happened straight away, there was an error.
echo Tell Claude and it will read run_log.txt to fix it.
pause
