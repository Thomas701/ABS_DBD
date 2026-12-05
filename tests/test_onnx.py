import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import live
import qte_config
import qte_onnx

MODEL = live.ROOT / "model.pt"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None


def has_directml():
    if not HAS_ORT:
        return False
    import onnxruntime
    return "DmlExecutionProvider" in onnxruntime.get_available_providers()


@unittest.skipUnless(HAS_TORCH, "needs PyTorch")
class ResizeMatrixTests(unittest.TestCase):
    def test_matches_pytorch_antialiased_bilinear(self):
        import torch
        import torch.nn.functional as F
        for n in (100, 133, 192, 200, 267, 400, 533):
            with self.subTest(n=n):
                x = torch.rand(1, 3, n, n + 7)
                ref = F.interpolate(x, size=(192, 192), mode="bilinear", antialias=True,
                                    align_corners=False)[0].numpy()
                got = qte_onnx.resize_matrix(n, 192) @ x[0].numpy() @ qte_onnx.resize_matrix(n + 7, 192).T
                np.testing.assert_allclose(got, ref, atol=3e-5)


@unittest.skipUnless(HAS_TORCH and HAS_ORT and MODEL.exists(), "needs PyTorch, ONNX Runtime and model.pt")
class OnnxClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qte_torch import Classifier
        cls.path = qte_onnx.onnx_model_for(MODEL)
        cls.torch = Classifier(MODEL, "cpu", "torch")
        cls.cpu = qte_onnx.OnnxClassifier(cls.path, "onnx-cpu", verbose=False)

    def crops(self):
        rng = np.random.default_rng(2)
        for shape in ((200, 200, 4), (267, 267, 4), (133, 133, 4), (200, 200, 4)):
            yield rng.integers(0, 256, shape, dtype=np.uint8)

    def test_export_records_its_source_and_is_reused(self):
        self.assertEqual(qte_onnx._source_hash(self.path), qte_onnx.file_sha256(MODEL))
        with patch("qte_onnx.export_onnx") as export:
            self.assertEqual(qte_onnx.onnx_model_for(MODEL), self.path)
            export.assert_not_called()
        self.assertEqual(qte_onnx.onnx_model_for(self.path), self.path)

    def test_processor_matches_pytorch(self):
        self.assertEqual(self.cpu.backend, "onnx-cpu")
        for img in self.crops():
            np.testing.assert_allclose(self.cpu(img), self.torch(img), atol=1e-4)

    def test_non_contiguous_crop_is_accepted(self):
        big = np.random.default_rng(3).integers(0, 256, (300, 300, 4), dtype=np.uint8)
        view = big[10:210, 20:220]
        np.testing.assert_allclose(self.cpu(view), self.cpu(view.copy()), atol=1e-6)

    @unittest.skipUnless(has_directml(), "needs ONNX Runtime DirectML")
    def test_graphics_card_matches_pytorch_for_each_crop_size(self):
        gpu = qte_onnx.OnnxClassifier(self.path, "directml", verbose=False)
        self.assertEqual(gpu.backend, "directml")
        for img in self.crops():
            np.testing.assert_allclose(gpu(img), self.torch(img), atol=1e-3)

    def test_auto_keeps_the_fastest_engine(self):
        clf = qte_onnx.OnnxClassifier(self.path, "auto", verbose=False)
        best = min(clf.timings)
        self.assertEqual((clf.latency_ms, clf.backend), (best[0], best[2]))
        self.assertEqual(len(clf.timings), 1 + (len(qte_onnx.gpu_adapters()) if has_directml() else 0))

    def test_changed_model_is_exported_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            pt, onnx_file = Path(tmp) / "model.pt", Path(tmp) / "model.onnx"
            shutil.copy2(MODEL, pt)
            shutil.copy2(self.path, onnx_file)
            with patch("qte_onnx.export_onnx") as export:
                qte_onnx.onnx_model_for(pt)
                export.assert_not_called()
                with open(pt, "ab") as f:                # other model.pt, same name
                    f.write(b"\0")
                qte_onnx.onnx_model_for(pt)
                export.assert_called_once_with(pt, onnx_file)

    def test_load_classifier_selects_onnx_runtime(self):
        args = SimpleNamespace(backend="onnx-cpu", model=str(MODEL), cpu=False)
        clf = live.load_classifier(args)
        self.assertIsInstance(clf, qte_onnx.OnnxClassifier)
        self.assertEqual(clf.backend, "onnx-cpu")
        args = SimpleNamespace(backend="auto", model=str(MODEL), cpu=True)
        self.assertEqual(live.load_classifier(args).backend, "onnx-cpu")


class ModelPathTests(unittest.TestCase):
    def test_model_pt_first_then_embedded_onnx(self):
        with tempfile.TemporaryDirectory() as app, tempfile.TemporaryDirectory() as bundle:
            app, bundle = Path(app), Path(bundle)
            with patch("qte_config.APP_DIR", app), patch("qte_config.BUNDLE_DIR", bundle):
                (bundle / "model.onnx").write_bytes(b"x")
                self.assertEqual(qte_config.default_model_path(), bundle / "model.onnx")
                (app / "model.onnx").write_bytes(b"x")
                self.assertEqual(qte_config.default_model_path(), app / "model.onnx")
                (bundle / "model.pt").write_bytes(b"x")
                self.assertEqual(qte_config.default_model_path(), bundle / "model.pt")
                (app / "model.pt").write_bytes(b"x")
                self.assertEqual(qte_config.default_model_path(), app / "model.pt")

    def test_without_pytorch_a_model_pt_falls_back_to_embedded_onnx(self):
        with tempfile.TemporaryDirectory() as app, tempfile.TemporaryDirectory() as bundle:
            app, bundle = Path(app), Path(bundle)
            (app / "model.pt").write_bytes(b"x")
            (bundle / "model.onnx").write_bytes(b"x")
            with patch("qte_onnx.BUNDLE_DIR", bundle), patch.dict("sys.modules", {"torch": None}):
                self.assertEqual(qte_onnx.onnx_model_for(app / "model.pt"), bundle / "model.onnx")


class AdapterTests(unittest.TestCase):
    def test_duplicates_software_and_integrated_cards_are_skipped(self):
        def desc(name, vendor, memory_mb, flags=0, device=1):
            return SimpleNamespace(Description=name, VendorId=vendor, DeviceId=device, SubSysId=0,
                                   DedicatedVideoMemory=memory_mb << 20, Flags=flags)
        cards = [desc("NVIDIA A", 0x10DE, 8000), desc("Intel UHD", 0x8086, 128, device=2),
                 desc("NVIDIA A", 0x10DE, 8000), desc("AMD Radeon", 0x1002, 16000, device=3),
                 desc("Microsoft Basic Render Driver", 0x1414, 0, flags=2, device=4)]

        class Adapter:
            def __init__(self, d):
                self.d = d

            def GetDesc1(self, ref):
                ref._obj.__dict__.update(self.d.__dict__)

        class Desc:
            pass

        with patch("dxcam.util.io.enum_dxgi_adapters", return_value=[Adapter(c) for c in cards]), \
             patch("dxcam._libs.dxgi.DXGI_ADAPTER_DESC1", Desc), \
             patch("ctypes.byref", lambda obj: SimpleNamespace(_obj=obj)):
            self.assertEqual(qte_onnx.gpu_adapters(), [(3, "AMD Radeon"), (0, "NVIDIA A")])


if __name__ == "__main__":
    unittest.main()
