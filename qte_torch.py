"""PyTorch classifier (TensorRT on NVIDIA when installed): used when PyTorch is available.
The single-file exe has no PyTorch and uses qte_onnx instead."""
import numpy as np
import torch

from qte_common import CLASSES, build_model, preprocess

TORCH_BACKENDS = ("auto", "tensorrt", "torch")


def fuse_conv_bn(model):
    """Fold each BatchNorm into the preceding convolution (same maths in eval mode, about
    20 fewer GPU kernels per frame). Done in float32, before any half conversion."""
    try:
        from torch.fx.experimental.optimization import fuse
        return fuse(model.float()).eval()
    except Exception as exc:                         # tracing problem: keep the plain model
        print(f"Conv/BN fusion unavailable: {exc!r}")
        return model


class Classifier:
    """backend: "auto" = TensorRT on GPU when installed, else PyTorch; "tensorrt" requires it;
    "torch" = PyTorch only. Preprocessing stays in PyTorch (same resize as in training)."""

    def __init__(self, model_path, device, backend="auto"):
        if backend not in TORCH_BACKENDS:
            raise ValueError(f"unknown backend {backend}")
        ckpt = torch.load(model_path, map_location="cpu")
        assert ckpt["classes"] == CLASSES, "model.pt was trained with other classes"
        self.device = device
        self.size = ckpt.get("input_size", 128)
        model = build_model(pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.trt = None
        if device == "cuda" and backend != "torch":
            try:
                from qte_trt import TrtNetwork
                self.trt = TrtNetwork(model, self.size, model_path)
            except Exception as exc:                 # not installed, driver, build failure...
                if backend == "tensorrt":
                    raise
                print(f"TensorRT unavailable ({exc!r}), using PyTorch")
        self.backend = "tensorrt" if self.trt is not None else "torch"
        self.half = device == "cuda"
        self.model = None
        if self.trt is None:
            self.model = fuse_conv_bn(model).to(device).to(memory_format=torch.channels_last)
            if self.half:
                self.model.half()
                torch.backends.cudnn.benchmark = True  # fastest convolution algorithms for the fixed size
        self.graphs = {}  # crop shape -> (graph, pinned input, gpu input, gpu output, pinned output) or None

    def _forward(self, bgra: torch.Tensor) -> torch.Tensor:
        t = bgra[..., :3].flip(-1).permute(2, 0, 1)[None]                      # 1,3,H,W RGB
        x = preprocess(t, self.size)
        if self.trt is not None:
            return self.trt(x).float().softmax(1)[0]
        x = x.contiguous(memory_format=torch.channels_last)
        if self.half:
            x = x.half()
        return self.model(x).float().softmax(1)[0]

    def _capture_graph(self, shape):
        """Record preprocessing + network as one CUDA graph: one launch per frame instead of
        ~60 kernel launches, which dominate the latency of such a small network on Windows."""
        try:
            host_in = torch.zeros(shape, dtype=torch.uint8).pin_memory()
            dev_in = torch.zeros(shape, dtype=torch.uint8, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):                                             # warm-up outside the graph
                    self._forward(dev_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dev_out = self._forward(dev_in)
            return graph, host_in, dev_in, dev_out, torch.zeros(dev_out.shape).pin_memory()
        except RuntimeError as exc:
            print(f"CUDA graph unavailable, using the slower path: {exc}")
            return None

    @torch.inference_mode()
    def __call__(self, bgra: np.ndarray) -> np.ndarray:
        if self.device != "cuda":
            return self._forward(torch.from_numpy(bgra)).numpy()
        if bgra.shape not in self.graphs:                                      # new screen size
            self.graphs[bgra.shape] = self._capture_graph(bgra.shape)
        captured = self.graphs[bgra.shape]
        if captured is None:
            return self._forward(torch.from_numpy(bgra).to(self.device)).cpu().numpy()
        graph, host_in, dev_in, dev_out, host_out = captured
        host_in.numpy()[...] = bgra
        dev_in.copy_(host_in, non_blocking=True)
        graph.replay()
        host_out.copy_(dev_out, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return host_out.numpy().copy()                                         # buffers are reused
