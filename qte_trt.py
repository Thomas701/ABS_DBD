"""TensorRT engine for the ResNet-18 classifier, built straight from the PyTorch weights.

The network is described layer by layer with the TensorRT API (no ONNX export, so no `onnx`
package), in float16, with every BatchNorm folded into its convolution. Building takes about
a minute; the engine is then cached in engines/ and rebuilt automatically when the model file,
the TensorRT version or the GPU changes.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from qte_config import APP_DIR

ENGINE_DIR = APP_DIR / "engines"


def _fold(conv, bn):
    """Convolution weights and bias with the eval-mode BatchNorm folded in (float32)."""
    w = conv.weight.detach().float().cpu()
    scale = bn.weight.detach().float().cpu() / torch.sqrt(bn.running_var.float().cpu() + bn.eps)
    bias = bn.bias.detach().float().cpu() - bn.running_mean.float().cpu() * scale
    return (w * scale[:, None, None, None]).numpy(), bias.numpy()


def _half(array):
    return np.ascontiguousarray(array, dtype=np.float16)


def _define_network(trt, network, model, size):
    """Input "x" (1,3,size,size) float16, normalised RGB -> output "logits" (1,classes) float16."""
    keep = []                                       # weights must outlive the build

    def weights(array):
        array = _half(array)
        keep.append(array)
        return trt.Weights(array)

    def conv_bn(x, conv, bn, relu):
        w, b = _fold(conv, bn)
        layer = network.add_convolution_nd(x, w.shape[0], tuple(conv.kernel_size), weights(w), weights(b))
        layer.stride_nd = tuple(conv.stride)
        layer.padding_nd = tuple(conv.padding)
        out = layer.get_output(0)
        return network.add_activation(out, trt.ActivationType.RELU).get_output(0) if relu else out

    x = network.add_input("x", trt.float16, (1, 3, size, size))
    y = conv_bn(x, model.conv1, model.bn1, relu=True)
    pool = network.add_pooling_nd(y, trt.PoolingType.MAX, (3, 3))
    pool.stride_nd, pool.padding_nd = (2, 2), (1, 1)
    y = pool.get_output(0)
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in stage:
            out = conv_bn(y, block.conv1, block.bn1, relu=True)
            out = conv_bn(out, block.conv2, block.bn2, relu=False)
            skip = y if block.downsample is None else conv_bn(y, block.downsample[0], block.downsample[1],
                                                              relu=False)
            y = network.add_elementwise(out, skip, trt.ElementWiseOperation.SUM).get_output(0)
            y = network.add_activation(y, trt.ActivationType.RELU).get_output(0)
    y = network.add_reduce(y, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), False).get_output(0)  # 1,512
    fc_w = network.add_constant(tuple(model.fc.weight.shape), weights(model.fc.weight.detach().cpu().numpy()))
    y = network.add_matrix_multiply(y, trt.MatrixOperation.NONE, fc_w.get_output(0),
                                    trt.MatrixOperation.TRANSPOSE).get_output(0)
    fc_b = network.add_constant((1, model.fc.out_features), weights(model.fc.bias.detach().cpu().numpy()[None]))
    y = network.add_elementwise(y, fc_b.get_output(0), trt.ElementWiseOperation.SUM).get_output(0)
    y.name = "logits"
    network.mark_output(y)
    return keep


def engine_path(model_file, size):
    import tensorrt as trt
    digest = hashlib.sha256(Path(model_file).read_bytes()).hexdigest()[:16]
    props = torch.cuda.get_device_properties(0)
    gpu = "".join(ch if ch.isalnum() else "-" for ch in props.name)
    return ENGINE_DIR / f"{Path(model_file).stem}-{digest}-{size}px-trt{trt.__version__}-{gpu}-sm{props.major}{props.minor}.engine"


def build_engine(model, size):
    """Serialized engine (bytes) for `model` (a torchvision ResNet-18 in eval mode)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    keep = _define_network(trt, network, model, size)
    config = builder.create_builder_config()
    config.builder_optimization_level = 5            # longest search, fastest engine
    plan = builder.build_serialized_network(network, config)
    del keep
    if plan is None:
        raise RuntimeError("TensorRT could not build the engine")
    return bytes(plan)


class TrtNetwork:
    """Callable like the PyTorch network: (1,3,S,S) normalised tensor on CUDA -> (1,classes) logits.
    Input and output live in fixed buffers, so calls can be recorded in a CUDA graph."""

    def __init__(self, model, size, model_file):
        import tensorrt as trt
        path = engine_path(model_file, size)
        if path.exists():
            plan = path.read_bytes()
        else:
            print("Building the TensorRT engine (once per model, about a minute)...")
            plan = build_engine(model, size)
            ENGINE_DIR.mkdir(exist_ok=True)
            for old in ENGINE_DIR.glob(f"{Path(model_file).stem}-*.engine"):
                old.unlink()                         # engines of previous trainings of this file
            path.write_bytes(plan)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError(f"cannot load {path.name}")
        self.context = self.engine.create_execution_context()
        self.input = torch.zeros((1, 3, size, size), dtype=torch.float16, device="cuda")
        self.output = torch.zeros((1, model.fc.out_features), dtype=torch.float16, device="cuda")
        self.context.set_tensor_address("x", self.input.data_ptr())
        self.context.set_tensor_address("logits", self.output.data_ptr())
        self.path = path

    def __call__(self, x):
        self.input.copy_(x)
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        return self.output
