import importlib.util
import unittest

import numpy as np
import torch

import live
from qte_torch import Classifier

MODEL = live.ROOT / "model.pt"
HAS_GPU_MODEL = torch.cuda.is_available() and MODEL.exists()


def eager(clf, img):
    with torch.inference_mode():
        return clf._forward(torch.from_numpy(img).cuda()).cpu().numpy()


@unittest.skipUnless(HAS_GPU_MODEL, "needs CUDA and model.pt")
class ClassifierGraphTests(unittest.TestCase):
    def test_cuda_graph_matches_eager_inference_for_each_crop_size(self):
        clf = Classifier(MODEL, "cuda", "torch")
        rng = np.random.default_rng(0)
        for shape in ((267, 267, 4), (200, 200, 4), (267, 267, 4)):
            with self.subTest(shape=shape):
                img = rng.integers(0, 256, shape, dtype=np.uint8)
                np.testing.assert_allclose(clf(img), eager(clf, img), atol=1e-6)
                self.assertIsNotNone(clf.graphs[shape])
        self.assertEqual(len(clf.graphs), 2)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            Classifier(MODEL, "cuda", "onnx")


@unittest.skipUnless(HAS_GPU_MODEL and importlib.util.find_spec("tensorrt"), "needs CUDA, model.pt and TensorRT")
class TensorRTTests(unittest.TestCase):
    """The first run builds the engine for model.pt (a few minutes); later runs load it from engines/."""

    @classmethod
    def setUpClass(cls):
        cls.trt = Classifier(MODEL, "cuda", "tensorrt")
        cls.torch = Classifier(MODEL, "cuda", "torch")

    def test_tensorrt_backend_is_used_and_cached(self):
        self.assertEqual(self.trt.backend, "tensorrt")
        self.assertTrue(self.trt.trt.path.exists())

    def test_tensorrt_graph_matches_pytorch(self):
        rng = np.random.default_rng(1)
        for shape in ((267, 267, 4), (200, 200, 4)):
            for _ in range(5):
                img = rng.integers(0, 256, shape, dtype=np.uint8)
                fast = self.trt(img)
                np.testing.assert_allclose(fast, eager(self.trt, img), atol=1e-6)   # graph == eager
                np.testing.assert_allclose(fast, self.torch(img), atol=2e-2)       # TRT ~= PyTorch
                self.assertIsNotNone(self.trt.graphs[shape])


if __name__ == "__main__":
    unittest.main()
