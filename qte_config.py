"""Settings shared by training and live inference that need no PyTorch (the single-file exe
runs the network with ONNX Runtime and does not include PyTorch)."""
import sys
from pathlib import Path

# Folder holding model.pt and engines/: next to PerfectQTE.exe once packaged, else this folder.
APP_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))   # files embedded in the single-file exe

CLASSES = ["bad", "standard", "good"]          # index 0, 1, 2
LABELS = {"bad": "NON", "standard": "NEUTRE", "good": "OUI"}
COLORS = {"bad": "#d01818", "standard": "#000000", "good": "#18c018"}

# The skill-check circle sits at the centre of the screen. On a 1080p screen a
# 200x200 square around the centre contains the whole circle + needle.
REF_HEIGHT = 1080
CROP_AT_REF = 200
INPUT_SIZE = 192  # 128 before 2026-12-02: 192 keeps the thin zone outlines visible

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def default_model_path() -> Path:
    """model.pt next to the app first (replaceable after a retraining), else the copy embedded
    in the exe; without any model.pt (single-file exe), model.onnx in the same order."""
    for name in ("model.pt", "model.onnx"):
        for folder in (APP_DIR, BUNDLE_DIR):
            if (folder / name).exists():
                return folder / name
    return APP_DIR / "model.pt"


def crop_size_for(height: int) -> int:
    """Crop side (pixels) for a screen/image of the given height."""
    return int(round(CROP_AT_REF * height / REF_HEIGHT))
