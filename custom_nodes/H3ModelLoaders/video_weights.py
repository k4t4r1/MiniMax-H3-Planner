# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded safetensors inspection for the H3 video loaders, without torch."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
import re

MANUAL = "manual"
_PREFIXES = ("", "model.diffusion_model.", "model.model.", "net.", "model.")
_PROJECTIONS = {
    "attn.qkv_proj": [21504, 5376], "attn.out_proj": [5376, 7168],
    "mlp.fc1": [28672, 5376], "mlp.fc2": [5376, 14336],
}
# The two Comfy-Org pruned models have identical headers. Read 256 bytes
# from each of these tensors in order. This hints at lineage only. A miss
# never vetoes a compatible manual selection or certifies the checkpoint.
_SAMPLES = {
    "audio_patch_proj.weight": [5376, 32],
    "condition_proj.weight": [5376, 5120],
    "final_layer.video_out.weight": [96, 5376],
    "video_patch_proj.weight": [5376, 96],
}
_FAMILY = {
    "afecf917e6e970811d36efe12f6c1d82": "model",
    "83f9b4904e4c72c1235368bf699521ff": "reference",
}
_BYTES = {"F16": 2, "BF16": 2, "F32": 4, "I8": 1, "U8": 1}


def _object(raw):
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _declared(meta):
    # Only structured identifiers, never file paths, prompts or free text.
    roles = set()
    for key in ("h3_variant", "minimax_h3_variant", "model_type", "modelspec.architecture"):
        value = meta.get(key, "")
        if isinstance(value, str):
            for word in re.split(r"[^a-z0-9]+", value.lower()):
                if word in ("fl2va", "ref2va"):
                    roles.add("model" if word == "fl2va" else "reference")
    return roles


def _check_quant(conf, layer):
    if not isinstance(conf, dict):
        raise ValueError(f"{layer}: invalid quantization descriptor")
    params = conf.get("params")
    params = params if isinstance(params, dict) else {}
    if (conf.get("format") != "int8_tensorwise"
            or conf.get("convrot", params.get("convrot")) is not True
            or conf.get("convrot_groupsize", params.get("convrot_groupsize", 256)) != 256):
        raise ValueError(f"{layer}: expected ConvRot INT8, group size 256")


def inspect_stream(stream, size):
    def read_at(start, count):
        stream.seek(start)
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated safetensors file")
        return data

    length = int.from_bytes(read_at(0, 8), "little")
    if not 2 <= length <= min(16 << 20, size - 8):
        raise ValueError("Invalid or oversized safetensors header")
    base = length + 8
    header = _object(read_at(8, length))
    prefixes = [p for p in _PREFIXES if p + "video_patch_proj.weight" in header]
    if len(prefixes) != 1:
        raise ValueError("No unique H3 video model")
    prefix = prefixes[0]
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict):
        raise ValueError("Invalid metadata")
    # Reject truncated or overlapping storage before trusting a range.
    spans = []
    for entry in header.values():
        start, end = entry["data_offsets"]
        if type(start) is not int or type(end) is not int or end < start:
            raise ValueError("Invalid tensor offsets")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Non-contiguous safetensors data")
        cursor = end
    if base + cursor != size:
        raise ValueError("Safetensors file size mismatch")

    def tensor(key, shape, types):
        entry = header[prefix + key]
        start, end = entry["data_offsets"]
        dtype = entry["dtype"]
        if (dtype not in types or entry["shape"] != shape
                or end - start != math.prod(shape) * _BYTES[dtype]):
            raise ValueError(f"{key}: incompatible shape or dtype {dtype}, expected {types} {shape}")
        return base + start

    floating = ("BF16", "F16", "F32")
    table = header[prefix + "adaln_t_table"]["shape"]
    if len(table) != 2 or any(type(d) is not int or d < 1 for d in table) or math.prod(table) < 128:
        raise ValueError("Invalid H3 time embedding table")
    samples = [tensor("adaln_t_table", table, floating)]
    samples.extend(tensor(k, shape, floating) for k, shape in _SAMPLES.items())
    tensor("final_layer.audio_out.weight", [32, 5376], floating)
    layers = {}
    if "_quantization_metadata" in meta:
        layers = _object(meta["_quantization_metadata"])["layers"]
        if not isinstance(layers, dict):
            raise ValueError("Invalid quantization layers")

    # ComfyUI applies metadata both before and after stripping a model
    # prefix. Without overrides the descriptors are small U8 JSON tensors.
    pending = []
    for i in range(50):
        for suffix, shape in _PROJECTIONS.items():
            layer = f"blocks.{i}.{suffix}"
            tensor(layer + ".weight", shape, ("I8",))
            tensor(layer + ".weight_scale", [shape[0], 1], floating)
            if layer in layers or prefix + layer in layers:
                _check_quant(layers.get(layer, layers.get(prefix + layer)), layer)
                continue
            key = layer + ".comfy_quant"
            count, = header[prefix + key]["shape"]
            if type(count) is not int or not 1 <= count <= 4096:
                raise ValueError(f"{key}: invalid descriptor size")
            pending.append((tensor(key, [count], ("U8",)), count, layer))
    for start, count, layer in sorted(pending):
        _check_quant(_object(read_at(start, count)), layer)

    roles = _declared(meta)
    sample = b"".join(read_at(pos, 256) for pos in samples)
    family = _FAMILY.get(hashlib.blake2b(sample, digest_size=16).hexdigest())
    if family:
        roles.add(family)
    return roles.pop() if len(roles) == 1 else MANUAL


@lru_cache(maxsize=256)
def inspect_file(identity):
    path, size, *_ = identity
    try:
        with open(path, "rb") as stream:
            return inspect_stream(stream, size), ""
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        return None, str(exc)[:180]
