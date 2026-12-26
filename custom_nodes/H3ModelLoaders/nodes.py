# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""H3 model loaders and a validated ten-slot model LoRA stack for ComfyUI."""
from __future__ import annotations

import json
import math
import os

import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths

from .core import normalize_lora_state_dict
from .model_loaders import MODEL_LOADERS, MODEL_LOADER_NAMES


def _file_key(path: str) -> tuple:
    stat = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns,
            stat.st_ctime_ns, stat.st_dev, stat.st_ino)




ADDITIONAL_LORA_SLOTS = 10
NO_ADDITIONAL_LORA = "(なし)"


def _additional_lora_slots(values):
    """Validate controls before touching files or making a model clone."""
    known = {name for index in range(1, ADDITIONAL_LORA_SLOTS + 1)
             for name in (f"lora_{index:02}", f"strength_{index:02}")}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown additional LoRA controls: {sorted(unknown)}")
    active = []
    for index in range(1, ADDITIONAL_LORA_SLOTS + 1):
        name = values.get(f"lora_{index:02}", NO_ADDITIONAL_LORA)
        raw_strength = values.get(f"strength_{index:02}", 1.0)
        if isinstance(raw_strength, bool):
            raise ValueError(f"Additional LoRA slot {index:02}: strength must be a finite number")
        try:
            strength = float(raw_strength)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Additional LoRA slot {index:02}: strength must be a finite number") from error
        if not math.isfinite(strength) or not -4.0 <= strength <= 4.0:
            raise ValueError(f"Additional LoRA slot {index:02}: strength must be finite and between -4 and 4")
        if name is not None and not isinstance(name, str):
            raise ValueError(f"Additional LoRA slot {index:02}: filename must be a string")
        if name in (None, "", NO_ADDITIONAL_LORA) or strength == 0.0:
            continue
        active.append((index, name, strength))
    return active


def _additional_shape_errors(patches, model_shapes):
    """Catch ordinary LoRA/diff shape mismatches without materializing weights.

    ComfyUI can log an incompatible LoRA and keep the original weight at apply
    time. Reject those predictable failures before sampling. Other native
    adapter formats keep ComfyUI's own application semantics.
    """
    errors = []
    for key, adapter in patches.items():
        target_key = key if isinstance(key, str) else key[0]
        shape = model_shapes.get(target_key)
        if shape is None:
            continue  # add_patches performs the authoritative key check.
        if not isinstance(key, str) and key[1] is not None:
            offset = key[1]
            shape = tuple(offset[2] if dim == offset[0] else size for dim, size in enumerate(shape))
        if getattr(adapter, "name", None) == "lora":
            up, down, alpha, mid, dora, reshape = adapter.weights
            if reshape is not None:
                proposed = tuple(reshape)
                if len(proposed) != len(shape) or any(a < b for a, b in zip(proposed, shape)):
                    errors.append(f"{target_key}: invalid reshape {proposed} for {shape}")
                    continue
                shape = proposed
            if up.ndim < 2 or down.ndim < 2 or any(size <= 0 for size in (*up.shape, *down.shape)):
                errors.append(f"{target_key}: LoRA matrices must have at least two nonempty dimensions")
                continue
            up_rank = math.prod(up.shape[1:])
            down_rank = down.shape[0]
            columns = math.prod(down.shape[1:])
            if mid is not None:
                if mid.ndim != 4 or mid.shape[:2] != (down_rank, down_rank * math.prod(down.shape[2:])):
                    errors.append(f"{target_key}: incompatible LoCon middle tensor")
                    continue
                columns = down.shape[1] * math.prod(mid.shape[2:])
            if up_rank != down_rank or up.shape[0] != shape[0] or up.shape[0] * columns != math.prod(shape):
                errors.append(f"{target_key}: up{tuple(up.shape)} down{tuple(down.shape)} do not match {shape}")
            if alpha is not None and not math.isfinite(float(alpha)):
                errors.append(f"{target_key}: alpha must be finite")
            if dora is not None:
                dora_shape = tuple(dora.shape)
                padded = (1,) * (len(shape) - len(dora_shape)) + dora_shape
                if not dora_shape or len(dora_shape) > len(shape) or any(a not in (1, b) for a, b in zip(padded, shape)):
                    errors.append(f"{target_key}: DoRA scale {dora_shape} cannot broadcast to {shape}")
        elif isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] in ("diff", "set"):
            data = adapter[1]
            can_pad = adapter[0] == "diff" and len(data) > 1 and data[1].get("pad_weight", False)
            data_shape = tuple(data[0].shape)
            valid_padding = can_pad and len(data_shape) == len(shape) and all(a >= b for a, b in zip(data_shape, shape))
            if data_shape != shape and not valid_padding:
                errors.append(f"{target_key}: {adapter[0]} shape {tuple(data[0].shape)} does not match {shape}")
    return errors


class H3AdditionalLoRAStack:
    """Apply up to ten model LoRAs in slot order with per-slot strengths."""

    @classmethod
    def INPUT_TYPES(cls):
        names = [NO_ADDITIONAL_LORA, *[name for name in folder_paths.get_filename_list("loras")
                                     if name != NO_ADDITIONAL_LORA]]
        required = {"model": ("MODEL",)}
        for index in range(1, ADDITIONAL_LORA_SLOTS + 1):
            required[f"lora_{index:02}"] = (names, {
                "default": NO_ADDITIONAL_LORA,
            })
            required[f"strength_{index:02}"] = ("FLOAT", {
                "default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01,
            })
        return {"required": required}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "diagnostics_json")
    FUNCTION = "apply_stack"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = ("Apply up to 10 additional model LoRAs in slot order with individual strengths. "
                   "Model patches only; empty or zero-strength slots do not load files. "
                   "Distilled LoRAs are selectable; settings are manual, and compatibility must be assessed separately.")

    @classmethod
    def IS_CHANGED(cls, model=None, **values):
        # Comfy's normal cache already tracks MODEL and the control values.
        # Include cheap file identity so replacing a selected file invalidates
        # this node without reading or hashing large weights every queue.
        return tuple((index, name, strength, _file_key(folder_paths.get_full_path_or_raise("loras", name)))
                     for index, name, strength in _additional_lora_slots(values))

    def apply_stack(self, model, **values):
        active = _additional_lora_slots(values)
        report = {"node": "H3AdditionalLoRAStack", "order": "slot_01_to_10", "applied": [],
                  "inactive_slots": ADDITIONAL_LORA_SLOTS - len(active), "model_only": True}
        if not active:
            return model, json.dumps(report, ensure_ascii=False, indent=2)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        # Keep shape metadata only, not an extra reference to the model tensors.
        model_shapes = {
            key: tuple(comfy.lora.calculate_shape(model.patches[key], value, key)) if key in model.patches else tuple(value.shape)
            for key, value in model.model.state_dict().items()
        }
        result = None
        # Per-execution reuse contains parsed patches only. Their tensors are
        # already needed by the output MODEL; no raw state or cross-run cache is
        # retained. Repeating a file keeps separate applications in slot order.
        parsed_by_path = {}
        for index, name, strength in active:
            try:
                path = folder_paths.get_full_path_or_raise("loras", name)
                before = _file_key(path)
                cached = parsed_by_path.get(before[0])
                if cached is not None:
                    if cached[0] != before:
                        raise RuntimeError("LoRA changed between slots; retry with a stable file")
                    patches = cached[1]
                else:
                    state = comfy.utils.load_torch_file(path, safe_load=True)
                    state = normalize_lora_state_dict(state)
                    converted = comfy.lora_convert.convert_lora(state)
                    del state
                    patches = comfy.lora.load_lora(converted, key_map)
                    del converted
                    if _file_key(path) != before:
                        raise RuntimeError("LoRA changed during loading; retry with a stable file")
                    if not patches:
                        raise ValueError("no compatible model patches found (check model family / LoRA format)")
                    parsed_by_path[before[0]] = (before, patches)
                errors = _additional_shape_errors(patches, model_shapes)
                if errors:
                    raise ValueError("; ".join(errors[:12]))
                if result is None:
                    result = model.clone()
                accepted = set(result.add_patches(patches, strength_patch=strength))
                if accepted != set(patches):
                    rejected = sorted(str(key) for key in set(patches) - accepted)
                    raise RuntimeError(f"ComfyUI rejected model patches: {rejected[:12]}")
                # A native adapter can pad a weight. Validate later slots
                # against the effective shape, including upstream adapters,
                # while leaving actual weight materialization to ComfyUI.
                for key, adapter in patches.items():
                    if not isinstance(key, str):
                        continue  # Offset patches restore the whole shape.
                    shape_fn = getattr(adapter, "calculate_shape", None)
                    if callable(shape_fn):
                        shape = shape_fn(key)
                        if shape is not None:
                            model_shapes[key] = tuple(shape)
                    elif isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "diff":
                        data = adapter[1]
                        if len(data) > 1 and data[1].get("pad_weight", False):
                            model_shapes[key] = tuple(data[0].shape)
                report["applied"].append({"slot": index, "file": name, "strength": strength,
                                          "patches": len(accepted), "size_bytes": before[1],
                                          "mtime_ns": before[2],
                                          "reused_within_stack": cached is not None,
                                          "adapter_types": sorted({getattr(patch, "name", patch[0] if isinstance(patch, tuple) else type(patch).__name__)
                                                                   for patch in patches.values()})})
                # The clone retains the required patch tensors; the node owns
                # no raw-state cache across slots or executions.
                del patches
            except Exception as error:
                raise RuntimeError(f"Additional LoRA slot {index:02} ({name}): {error}") from error
        return result, json.dumps(report, ensure_ascii=False, indent=2)




NODE_CLASS_MAPPINGS = {
    "H3AdditionalLoRAStack": H3AdditionalLoRAStack,
    **MODEL_LOADERS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AdditionalLoRAStack": "H3 Additional LoRA Stack (10 slots)",
    **MODEL_LOADER_NAMES,
}
