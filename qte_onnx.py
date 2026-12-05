"""ONNX Runtime classifier: the graphics card through DirectML (NVIDIA, AMD or any DirectX 12
card), or the processor. Needs no PyTorch, so the single-file exe stays small.

model.onnx holds the whole frame-to-verdict computation in one graph: BGRA crop (uint8) ->
RGB -> resize to the network input (same antialiased bilinear resize as in training, written
as two matrix products) -> normalisation -> ResNet-18 -> softmax. It is exported from model.pt
by export_onnx (train.py does it after each training; live.py re-exports when model.pt changed
and PyTorch is installed).

At start-up, every usable graphics card and the processor are timed on a sample frame and the
fastest is kept: the card is used only when it really answers sooner.
"""
import hashlib
import io
import time
from pathlib import Path

import numpy as np

from qte_config import BUNDLE_DIR, CLASSES, INPUT_SIZE, MEAN, STD

ONNX_BACKENDS = ("auto", "directml", "onnx-cpu")
SOURCE_KEY = "model_pt_sha256"                  # metadata: hash of the model.pt it was exported from
MIN_DEDICATED_MB = 512                          # below: integrated graphics, slower than the processor
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel"}


# --------------------------------------------------------------------------- resize
def resize_matrix(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) float32 matrix M such that M @ v is PyTorch's
    F.interpolate(v, n_out, mode="bilinear", antialias=True, align_corners=False) along one axis
    (same weights as ATen's _compute_indices_weights_aa: triangle filter widened when shrinking)."""
    scale = n_in / n_out
    support = scale if scale >= 1.0 else 1.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    m = np.zeros((n_out, n_in), np.float64)
    for i in range(n_out):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), n_in)
        j = np.arange(xmin, xmax)
        w = np.clip(1.0 - np.abs((j - center + 0.5) * invscale), 0.0, None)
        total = w.sum()
        m[i, xmin:xmax] = w / total if total > 0 else w
    return m.astype(np.float32)


# --------------------------------------------------------------------------- export (PyTorch)
def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_onnx(model_pt, out_path):
    """Write the full pipeline of model.pt to out_path (needs PyTorch and the onnx package)."""
    import onnx
    import torch
    from qte_common import build_model

    ckpt = torch.load(model_pt, map_location="cpu")
    assert ckpt["classes"] == CLASSES, "model.pt was trained with other classes"
    net = build_model(pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    size = ckpt.get("input_size", 128)

    class Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer("rgb", torch.tensor([2, 1, 0]))
            self.register_buffer("mean", torch.tensor(MEAN).view(3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(3, 1, 1))

        def forward(self, crop, ry, rx):            # (H,W,4) uint8 BGRA, (S,H), (S,W)
            x = torch.index_select(crop, 2, self.rgb).permute(2, 0, 1).float() / 255.0
            x = torch.matmul(torch.matmul(ry, x), rx.transpose(0, 1))       # (3,S,S)
            x = (x - self.mean) / self.std
            return torch.softmax(self.net(x.unsqueeze(0)), 1)[0]

    pipeline = Pipeline().eval()
    side = 200
    example = (torch.zeros(side, side, 4, dtype=torch.uint8),
               torch.from_numpy(resize_matrix(side, size)), torch.from_numpy(resize_matrix(side, size)))
    buffer = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(pipeline, example, buffer, input_names=["crop", "ry", "rx"],
                          output_names=["probs"], opset_version=17, dynamo=False,
                          dynamic_axes={"crop": {0: "h", 1: "w"}, "ry": {1: "h"}, "rx": {1: "w"}})
    data = buffer.getvalue()
    for attempt in range(2):     # one unexplained "Failed to serialize proto" was seen once
        try:
            model = onnx.load_from_string(data)
            for key, value in ((SOURCE_KEY, file_sha256(model_pt)), ("input_size", str(size)),
                               ("classes", ",".join(CLASSES))):
                entry = model.metadata_props.add()
                entry.key, entry.value = key, value
            data = model.SerializeToString()
            break
        except Exception as exc:
            print(f"ONNX metadata not written ({exc!r})" + (", retrying" if attempt == 0 else ""))
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out_path)
    return out_path


def _source_hash(onnx_path):
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return session.get_modelmeta().custom_metadata_map.get(SOURCE_KEY)


def onnx_model_for(model_path) -> Path:
    """The model.onnx to run for model_path (.pt or .onnx). A .pt gets the .onnx next to it,
    exported again when it does not come from this exact .pt and PyTorch is available."""
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        return path
    out = path.with_suffix(".onnx")
    try:
        import torch  # noqa: F401                  # only to know whether an export is possible
        can_export = True
    except ImportError:
        can_export = False
    if can_export and path.exists():
        if not out.exists() or _source_hash(out) != file_sha256(path):
            print(f"Exporting {out.name} from {path.name}...")
            try:
                export_onnx(path, out)
            except Exception as exc:                 # e.g. onnx package missing in a packaged app
                if not out.exists():
                    raise
                print(f"ONNX export failed ({exc!r}), using the existing {out.name}")
        return out
    if out.exists():
        return out
    bundled = BUNDLE_DIR / "model.onnx"
    if bundled.exists():
        print(f"{path.name} needs PyTorch: using the embedded model.onnx (place a model.onnx "
              f"next to the exe to replace it)")
        return bundled
    raise FileNotFoundError(f"No model.onnx for {path}")


# --------------------------------------------------------------------------- graphics cards
def gpu_adapters():
    """[(DirectML device id, name)] of the graphics cards with dedicated memory (NVIDIA, AMD...),
    most memory first. Device ids follow DXGI's adapter order, as DirectML does."""
    try:
        import ctypes
        from dxcam._libs.dxgi import DXGI_ADAPTER_DESC1
        from dxcam.util.io import enum_dxgi_adapters
        found, seen = [], set()
        for index, adapter in enumerate(enum_dxgi_adapters()):
            desc = DXGI_ADAPTER_DESC1()
            adapter.GetDesc1(ctypes.byref(desc))
            memory_mb = desc.DedicatedVideoMemory // (1 << 20)
            if desc.Flags & 0x2 or memory_mb < MIN_DEDICATED_MB:     # software renderer / integrated
                continue
            # Windows may list one card twice (with the integrated GPU active): keep the first.
            card = (desc.VendorId, desc.DeviceId, desc.SubSysId, memory_mb)
            if card in seen:
                continue
            seen.add(card)
            name = desc.Description.strip() or VENDORS.get(desc.VendorId, "GPU")
            found.append((memory_mb, index, name))
        return [(index, name) for _, index, name in sorted(found, key=lambda f: -f[0])]
    except Exception as exc:                         # dxcam missing or other version: try device 0
        print(f"Graphics card list unavailable ({exc!r})")
        return [(0, "carte graphique")]


# --------------------------------------------------------------------------- classifier
class OnnxClassifier:
    """backend: "auto" = fastest of DirectML (each graphics card) and the processor,
    "directml" = graphics card only, "onnx-cpu" = processor only.
    Call with an (H,W,4) BGRA uint8 crop; returns the class probabilities."""

    def __init__(self, onnx_path, backend="auto", sample_side=200, verbose=True):
        if backend not in ONNX_BACKENDS:
            raise ValueError(f"unknown backend {backend}")
        import onnxruntime as ort
        self.ort = ort
        self.path = str(onnx_path)
        self.matrices = {}                           # (h, w) -> (ry, rx) numpy
        self.size = INPUT_SIZE
        sample = np.random.default_rng(0).integers(0, 256, (sample_side, sample_side, 4), dtype=np.uint8)
        candidates = []                              # (label, backend, device id or None)
        if backend in ("auto", "directml"):
            if "DmlExecutionProvider" in ort.get_available_providers():
                candidates += [(name, "directml", device_id) for device_id, name in gpu_adapters()]
            elif backend == "directml":
                raise RuntimeError("DirectML indisponible dans cette installation d'ONNX Runtime")
        if backend in ("auto", "onnx-cpu"):
            candidates.append(("processeur", "onnx-cpu", None))
        # One engine at a time: a session kept alive would steal processor time from the next timing.
        self.timings = []                            # (median ms, label, backend)
        best = None
        for label, name, device_id in candidates:
            try:
                session = self._session(device_id)
                if best is None:
                    self._read_metadata(session)
                run = self._runner(session, device_id)
                ms = self._time(run, sample)
            except Exception as exc:
                print(f"{label} unusable: {exc!r}")
                continue
            self.timings.append((ms, label, name))
            if best is None or ms < best[0]:
                best = (ms, label, name, session, run)
            else:
                del session, run
        if best is None:
            raise RuntimeError("Aucun moteur ONNX Runtime utilisable" +
                               (" sur la carte graphique" if backend == "directml" else ""))
        self.latency_ms, self.device_name, self.backend, self.session, self._run = best
        if verbose:
            print("Timing: " + ", ".join(f"{label} {ms:.2f} ms" for ms, label, _ in self.timings)
                  + f" -> {self.device_name}")

    def _read_metadata(self, session):
        meta = session.get_modelmeta().custom_metadata_map
        self.size = int(meta.get("input_size", INPUT_SIZE))
        if meta.get("classes", ",".join(CLASSES)) != ",".join(CLASSES):
            raise ValueError("model.onnx was trained with other classes")

    def _session(self, device_id):
        ort = self.ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if device_id is None:
            return ort.InferenceSession(self.path, options, providers=["CPUExecutionProvider"])
        options.enable_mem_pattern = False            # required by DirectML
        options.intra_op_num_threads = 1              # the card does the work: no spinning CPU threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(self.path, options,
                                    providers=[("DmlExecutionProvider", {"device_id": device_id})])

    def _mats(self, bgra):
        h, w = bgra.shape[:2]
        mats = self.matrices.get((h, w))
        if mats is None:
            mats = self.matrices[(h, w)] = (resize_matrix(h, self.size), resize_matrix(w, self.size))
        return mats

    def _runner(self, session, device_id):
        """bgra -> probabilities for one session. On the graphics card the resize matrices stay
        in its memory (sent once per crop size): only the crop travels each frame."""
        if device_id is None:
            def run(bgra):
                ry, rx = self._mats(bgra)
                return session.run(None, {"crop": np.ascontiguousarray(bgra), "ry": ry, "rx": rx})[0]
            return run
        ort = self.ort
        binding = session.io_binding()
        binding.bind_output("probs", "cpu")
        bound = {}                                   # current crop shape -> device matrices

        def run(bgra):
            shape = bgra.shape[:2]
            if shape not in bound:
                ry, rx = self._mats(bgra)
                bound.clear()
                bound[shape] = (ort.OrtValue.ortvalue_from_numpy(ry, "dml", device_id),
                                ort.OrtValue.ortvalue_from_numpy(rx, "dml", device_id))
                binding.bind_ortvalue_input("ry", bound[shape][0])
                binding.bind_ortvalue_input("rx", bound[shape][1])
            binding.bind_cpu_input("crop", np.ascontiguousarray(bgra))
            session.run_with_iobinding(binding)
            return binding.copy_outputs_to_cpu()[0]
        return run

    @staticmethod
    def _time(run, sample, warmup=10, runs=40, gap_s=0.004):
        for _ in range(warmup):                      # first runs compile shaders / allocate
            run(sample)
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            run(sample)
            times.append(1000 * (time.perf_counter() - t))
            time.sleep(gap_s)                        # frames arrive every few ms, not back to back
        return float(np.median(times))

    def __call__(self, bgra: np.ndarray) -> np.ndarray:
        return self._run(bgra)
