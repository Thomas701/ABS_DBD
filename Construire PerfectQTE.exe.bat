@echo off
rem Builds dist\PerfectQTE\PerfectQTE.exe (about 5 to 15 minutes)
cd /d "%~dp0"
python -m pip install pyinstaller
python -m PyInstaller PerfectQTE.spec --noconfirm
if errorlevel 1 (pause & exit /b 1)
echo.
echo Termine : dist\PerfectQTE\PerfectQTE.exe
pause
