# Single-file PerfectQTE.exe for other PCs, nothing to install: the network runs with ONNX Runtime
# on the graphics card through DirectML (NVIDIA, AMD...) or on the processor, whichever answers
# first (timed at start-up). No PyTorch inside, so the exe is small and starts quickly.
# Build it from the separate environment (see "Construire PerfectQTE portable.bat"):
#     .venv-portable\Scripts\python.exe -m PyInstaller PerfectQTE_portable.spec --noconfirm
# Result: dist/portable/PerfectQTE.exe, model.onnx embedded (a model.onnx placed next to the exe wins).
# model.onnx is exported again here from model.pt when it does not match it.
import sys

from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

if sys.version_info[:3] == (3, 10, 0):
    # Python 3.10.0 bug (bpo-45757, fixed in 3.10.1): dis keeps a stale EXTENDED_ARG and
    # PyInstaller crashes with "IndexError: tuple index out of range" while scanning torch.
    import dis

    def _unpack_opargs(code):
        extended_arg = 0
        for i in range(0, len(code), 2):
            op = code[i]
            if op >= dis.HAVE_ARGUMENT:
                arg = code[i + 1] | extended_arg
                extended_arg = (arg << 8) if op == dis.EXTENDED_ARG else 0
            else:
                arg = None
                extended_arg = 0
            yield (i, op, arg)

    dis._unpack_opargs = _unpack_opargs

sys.path.insert(0, SPECPATH)
from qte_onnx import onnx_model_for                  # noqa: E402  (PyTorch of this environment)

model_onnx = onnx_model_for(Path(SPECPATH) / "model.pt")

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=collect_dynamic_libs("onnxruntime"),    # onnxruntime + DirectML.dll
    datas=[(str(model_onnx), ".")],
    hiddenimports=collect_submodules("dxcam") + collect_submodules("onnxruntime.capi")
    + ["live", "qte_onnx", "comtypes.stream"],
    excludes=["torch", "torchvision", "qte_common", "qte_torch", "qte_trt", "train", "tensorrt",
              "onnx", "matplotlib", "IPython", "pandas", "scipy", "cv2", "tensorboard", "pytest",
              "sympy", "networkx", "jinja2"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="PerfectQTE",
    console=True,          # shows loading and any error message
    upx=False,
    # Always unpack in the user's own temp folder: when TEMP points to C:\Windows\Temp (some
    # terminals), Tcl/Tk cannot read its files there and the settings window fails to open.
    runtime_tmpdir="%LOCALAPPDATA%\\Temp",
)
