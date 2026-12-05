# PyInstaller recipe for PerfectQTE.exe:   python -m PyInstaller PerfectQTE.spec --noconfirm
# Result: dist/PerfectQTE/PerfectQTE.exe, with model.pt, model.onnx and engines/ copied next to it
# (TensorRT on NVIDIA; DirectML through ONNX Runtime on other graphics cards)
# (kept outside the bundle so a retrained model.pt can simply replace the file).
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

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

datas, binaries, hiddenimports = [], [], []
# TensorRT: tensorrt_libs loads every DLL of its own folder, tensorrt_bindings holds the .pyd
for package in ("tensorrt", "tensorrt_bindings", "tensorrt_libs"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("dxcam") + collect_submodules("onnxruntime.capi") + [
    "live", "qte_trt", "qte_torch", "qte_onnx", "comtypes.stream"]
binaries += collect_dynamic_libs("onnxruntime")      # onnxruntime + DirectML.dll
sys.path.insert(0, SPECPATH)
from qte_onnx import onnx_model_for                  # noqa: E402
model_onnx = onnx_model_for(Path(SPECPATH) / "model.pt")

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    # Pulled in by the torch hooks when installed alongside, never used by PerfectQTE
    excludes=["matplotlib", "IPython", "jupyter", "notebook", "pandas", "scipy", "sklearn",
              "cv2", "tensorboard", "tensorflow", "keras", "pyarrow", "googleapiclient",
              "h5py", "grpc", "hf_xet", "huggingface_hub", "transformers", "lxml",
              "pydantic", "pydantic_core", "jax", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PerfectQTE",
    console=True,          # shows model loading and the one-time TensorRT build (about 40 s)
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="PerfectQTE", upx=False)

# ---- files kept next to the exe ---------------------------------------------------------
root = Path(SPECPATH)
out = Path(DISTPATH) / "PerfectQTE"
shutil.copy2(root / "model.pt", out / "model.pt")
shutil.copy2(model_onnx, out / "model.onnx")
(out / "engines").mkdir(exist_ok=True)
for engine in (root / "engines").glob("*.engine"):
    shutil.copy2(engine, out / "engines" / engine.name)
