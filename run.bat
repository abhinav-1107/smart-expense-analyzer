@echo off
title Smart Expense Analyzer
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
echo Using Python: %PY%
echo.
echo Installing required libraries (only slow the first time)...
"%PY%" -m pip install -r requirements.txt
echo.
echo Starting the website... your browser will open at http://localhost:8501
echo Keep this window open. Close it to stop the website.
echo.
"%PY%" -m streamlit run app.py
pause
