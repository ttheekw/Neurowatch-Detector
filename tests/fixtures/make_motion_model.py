"""Regenerate motion.onnx with Python's onnx package.

The 32×32 model has one fixed box, with objectness equal to the brightest
pixel divided by 8, capped at 1. The remaining 20 YOLOX anchors are empty.
This lets the tests exercise real inference with precisely controlled changes
in the picture, including ones too small for the motion check.
"""

import math
from pathlib import Path

import onnx
from onnx import TensorProto, helper as h


initializers = [
    h.make_tensor("scale", TensorProto.FLOAT, [], [8]),
    h.make_tensor("one", TensorProto.FLOAT, [], [1]),
    h.make_tensor("shape", TensorProto.INT64, [3], [1, 1, 1]),
    h.make_tensor("box", TensorProto.FLOAT, [1, 1, 4], [2, 2, math.log(2), math.log(2)]),
    h.make_tensor("class", TensorProto.FLOAT, [1, 1, 1], [1]),
    h.make_tensor("empty", TensorProto.FLOAT, [1, 20, 6], [0] * 120),
]
nodes = [
    h.make_node("ReduceMax", ["picture"], ["maximum"], keepdims=0),
    h.make_node("Div", ["maximum", "scale"], ["scaled"]),
    h.make_node("Min", ["scaled", "one"], ["score"]),
    h.make_node("Reshape", ["score", "shape"], ["objectness"]),
    h.make_node("Concat", ["box", "objectness", "class"], ["object"], axis=2),
    h.make_node("Concat", ["object", "empty"], ["detections"], axis=1),
]
graph = h.make_graph(
    nodes,
    "motion test",
    [h.make_tensor_value_info("picture", TensorProto.FLOAT, [1, 3, 32, 32])],
    [h.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 21, 6])],
    initializer=initializers,
)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("motion.onnx"))
