"""Export to a single ONNX file, and optionally quantize the CNN to INT8."""

import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def _set_metadata(model, values: dict):
    known = {p.key: p for p in model.metadata_props}
    for key, value in values.items():
        prop = known.get(key) or model.metadata_props.add()
        prop.key, prop.value = key, str(value)


def export_onnx(model, path, category="") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, model.image_size, model.image_size)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["image"],
            output_names=["score", "map"],
            dynamo=True,
            external_data=False,
            verbose=False,
        )
    proto = onnx.load(str(path))
    _set_metadata(
        proto,
        {"threshold": model.threshold, "category": category, "image_size": model.image_size},
    )
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    return path


def quantize_int8(source, target, tensors) -> Path:
    """Static INT8 for the CNN's convolutions. Distances and the blur stay in float32."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter([{"image": t[None]} for t in tensors])

        def get_next(self):
            return next(self.items, None)

    metadata = {p.key: p.value for p in onnx.load(str(source)).metadata_props}
    with tempfile.TemporaryDirectory() as folder:
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)  # static shapes
        graph = onnx.load(str(prepared)).graph
        weights = {i.name: numpy_helper.to_array(i).shape for i in graph.initializer}
        blur = [
            n.name
            for n in graph.node
            if n.op_type == "Conv" and np.prod(weights.get(n.input[1], (0,))[:2]) == 1
        ]
        quantize_static(
            str(prepared),
            str(target),
            Reader(),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=blur,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    proto = onnx.load(str(target))
    _set_metadata(proto, metadata)
    onnx.save(proto, str(target))
    return Path(target)
