from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(num: int, val: int) -> bytes:
    return _varint((num << 3) | 0) + _varint(val)


def _field_bytes(num: int, data: bytes) -> bytes:
    return _varint((num << 3) | 2) + _varint(len(data)) + data


def _field_str(num: int, text: str) -> bytes:
    return _field_bytes(num, text.encode("utf-8"))


def _dim(val: int | str) -> bytes:
    return _field_varint(1, val) if isinstance(val, int) else _field_str(2, val)


def _tensor_type(elem_type: int, dims: list[int | str]) -> bytes:
    shape = b"".join(_field_bytes(1, _dim(d)) for d in dims)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape)
    return _field_bytes(1, tensor_type)


def _value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    return _field_str(1, name) + _field_bytes(2, _tensor_type(elem_type, dims))


def _attr_ints(name: str, vals: list[int]) -> bytes:
    return _field_str(1, name) + b"".join(_field_varint(8, v) for v in vals) + _field_varint(20, 7)


def _attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def _node(op_type: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> bytes:
    return (
        b"".join(_field_str(1, x) for x in inputs)
        + b"".join(_field_str(2, x) for x in outputs)
        + _field_str(4, op_type)
        + b"".join(_field_bytes(5, a) for a in attrs)
    )


def _tensor_f32(name: str, dims: list[int], vals: list[float]) -> bytes:
    raw = struct.pack(f"<{len(vals)}f", *vals)
    return (
        b"".join(_field_varint(1, d) for d in dims)
        + _field_varint(2, 1)
        + _field_str(8, name)
        + _field_bytes(9, raw)
    )


def build_dummy_vtt_onnx_bytes(num_frames: int = 16, image_size: int = 224) -> bytes:
    """
    Build a minimal ONNX opset-12 graph matching DualStreamVTT I/O without requiring torch or onnx.
    Used strictly in explicit local_dev mode when no trained/exported ONNX file exists yet.
    """
    nodes = [
        _node("ReduceMean", ["appearance"], ["appearance_logits"], [_attr_ints("axes", [1, 2, 3, 4]), _attr_int("keepdims", 0)]),
        _node("ReduceMean", ["residual"], ["motion_logits"], [_attr_ints("axes", [1, 2, 3, 4]), _attr_int("keepdims", 0)]),
        _node("Add", ["appearance_logits", "motion_logits"], ["sum_logits"]),
        _node("Mul", ["sum_logits", "half"], ["logits"]),
        _node("Unsqueeze", ["appearance_logits"], ["app_col"], [_attr_ints("axes", [1])]),
        _node("Unsqueeze", ["motion_logits"], ["mot_col"], [_attr_ints("axes", [1])]),
        _node("Concat", ["app_col", "mot_col"], ["fusion_raw"], [_attr_int("axis", 1)]),
        _node("Softmax", ["fusion_raw"], ["fusion_weights"], [_attr_int("axis", 1)]),
    ]
    inits = [_tensor_f32("half", [1], [0.5])]
    inputs = [
        _value_info("appearance", 1, ["batch_size", num_frames, 3, image_size, image_size]),
        _value_info("residual", 1, ["batch_size", num_frames, 3, image_size, image_size]),
    ]
    outputs = [
        _value_info("logits", 1, ["batch_size"]),
        _value_info("appearance_logits", 1, ["batch_size"]),
        _value_info("motion_logits", 1, ["batch_size"]),
        _value_info("fusion_weights", 1, ["batch_size", 2]),
    ]
    graph = (
        b"".join(_field_bytes(1, n) for n in nodes)
        + _field_str(2, "local_dev_dummy_vtt")
        + b"".join(_field_bytes(5, t) for t in inits)
        + b"".join(_field_bytes(11, i) for i in inputs)
        + b"".join(_field_bytes(12, o) for o in outputs)
    )
    opset = _field_str(1, "") + _field_varint(2, 12)
    return _field_varint(1, 7) + _field_bytes(7, graph) + _field_bytes(8, opset)


def ensure_dummy_onnx_model(onnx_path: Path, num_frames: int = 16, image_size: int = 224) -> Path:
    """Create a tiny dummy ONNX model atomically if onnx_path does not exist yet."""
    if onnx_path.exists():
        return onnx_path
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_dummy_vtt_onnx_bytes(num_frames=num_frames, image_size=image_size)
    fd, tmp_name = tempfile.mkstemp(prefix=".dummy_onnx_", suffix=".tmp", dir=str(onnx_path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, onnx_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return onnx_path
