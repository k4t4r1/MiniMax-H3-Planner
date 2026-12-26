# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""LoRA key normalization shared by the model-only LoRA stack."""
from __future__ import annotations

# Some H3 adapters store bare lowercase matrix names. Keep the native
# tensor values and layout, and present the pair using ComfyUI's key names.
LORA_KEY_SUFFIXES = {
    ".lora_a": ".lora_A.weight",
    ".lora_b": ".lora_B.weight",
}


def normalize_lora_key(key: str) -> str:
    """Map bare H3 matrix names without changing standard LoRA keys."""
    for source_suffix, target_suffix in LORA_KEY_SUFFIXES.items():
        if key.endswith(source_suffix):
            stem = key[: -len(source_suffix)]
            if not stem.startswith("diffusion_model."):
                stem = f"diffusion_model.{stem}"
            return stem + target_suffix
    return key


def normalize_lora_state_dict(state_dict: dict) -> dict:
    normalized = {}
    collisions = []
    for key, value in state_dict.items():
        new_key = normalize_lora_key(key)
        if new_key in normalized:
            collisions.append(new_key)
        normalized[new_key] = value
    if collisions:
        raise ValueError(f"LoRA key normalization collision: {collisions[:8]}")
    return normalized
