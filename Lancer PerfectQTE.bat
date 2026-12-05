@echo off
rem Double-click to start PerfectQTE
cd /d "%~dp0"
python app.py
if errorlevel 1 pause
