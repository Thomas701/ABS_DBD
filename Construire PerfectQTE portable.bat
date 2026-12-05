@echo off
rem Builds dist\portable\PerfectQTE.exe: a single file for other PCs (graphics card through DirectML, or processor)
cd /d "%~dp0"
if not exist .venv-portable\Scripts\python.exe (
    python -m venv .venv-portable
    .venv-portable\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
    .venv-portable\Scripts\python.exe -m pip install numpy Pillow mss keyboard dxcam pyinstaller
)
rem ONNX Runtime with DirectML runs the model in the exe; onnx exports model.onnx from model.pt
.venv-portable\Scripts\python.exe -m pip install -q onnxruntime-directml==1.23.0 onnx
.venv-portable\Scripts\python.exe -m PyInstaller PerfectQTE_portable.spec --noconfirm --distpath dist\portable --workpath build\portable
if errorlevel 1 (pause & exit /b 1)
echo.
echo Termine : dist\portable\PerfectQTE.exe
pause
