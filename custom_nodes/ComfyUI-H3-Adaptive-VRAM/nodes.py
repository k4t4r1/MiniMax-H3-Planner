# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Phase release and Qwen VBAR W2 nodes used by the MiniMax H3 workflows."""
from __future__ import annotations

import json
import logging
from typing import Any

from .qwen_range_w2 import H3QwenVBARRangeW2


class H3QwenPhaseVBARRelease:
    """Release only the MiniMax H3 Qwen text encoder's resident VBAR pages."""

    PAGE_MIB = 32

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "clip": ("CLIP",),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "release_report")
    FUNCTION = "release_qwen_vbar"
    CATEGORY = "H3/Adaptive VRAM"

    @staticmethod
    def _residency(vbar: Any) -> tuple[int, int, int]:
        pages = vbar.get_residency()
        resident = sum(bool(flags & 1) for flags in pages)
        pinned = sum(bool(flags & 2) for flags in pages)
        return len(pages), resident, pinned

    def release_qwen_vbar(self, conditioning: Any, clip: Any):
        model = getattr(clip, "cond_stage_model", None)
        patcher = getattr(clip, "patcher", None)
        model_type = type(model)
        if (
            model is None
            or model_type.__name__ != "MiniMaxH3TEModel_"
            or model_type.__module__ != "comfy.text_encoders.minimax"
            or patcher is None
            or getattr(patcher, "model", None) is not model
            or not getattr(patcher, "is_clip", False)
            or not callable(getattr(patcher, "is_dynamic", None))
            or not patcher.is_dynamic()
        ):
            raise RuntimeError(
                "Qwen phase release requires the exact dynamic MiniMaxH3TEModel_ CLIP patcher"
            )

        vbar = patcher._vbar_get()
        if vbar is None or not callable(getattr(vbar, "free_memory", None)):
            raise RuntimeError("The Qwen CLIP patcher has no releasable model VBAR")

        total_before, resident_before, pinned_before = self._residency(vbar)
        before_mib = resident_before * self.PAGE_MIB
        if pinned_before:
            raise RuntimeError(
                f"Refusing Qwen VBAR release while {pinned_before} page(s) are pinned"
            )
        if resident_before == 0:
            raise RuntimeError("Qwen VBAR has no resident pages to release")

        # This call is scoped to the one VBAR object above. Do not call global
        # ComfyUI free_all or ModelPatcher partially_unload (which may free backups).
        api_freed_bytes = int(vbar.free_memory(before_mib * 1024 * 1024))
        total_after, resident_after, pinned_after = self._residency(vbar)
        after_mib = resident_after * self.PAGE_MIB
        released_mib = before_mib - after_mib
        if total_after != total_before or released_mib <= 0 or pinned_after:
            raise RuntimeError(
                "Qwen VBAR release did not produce a clean resident-page reduction: "
                f"pages={total_before}->{total_after}, resident={before_mib}->{after_mib} MiB, "
                f"pinned_after={pinned_after}"
            )

        report = (
            f"qwen_vbar_released model_id={id(model):#x} patcher_id={id(patcher):#x} "
            f"pages={total_before} resident_mib={before_mib}->{after_mib} "
            f"released_mib={released_mib} pinned={pinned_before}->{pinned_after}"
        )
        logging.warning(
            "[H3 Qwen phase release] target=%s model_id=%#x patcher_id=%#x "
            "vbar_ptr=%#x pages=%d resident=%d->%d (%d->%d MiB) "
            "pinned=%d->%d api_freed=%d MiB",
            model_type.__name__, id(model), id(patcher), int(vbar._ptr),
            total_before, resident_before, resident_after, before_mib, after_mib,
            pinned_before, pinned_after, api_freed_bytes // (1024 * 1024),
        )
        return conditioning, report


class H3QwenVBARWatermarkLimit:
    """Set a model-scoped AIMDO VBAR watermark ceiling before Qwen conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "limit_mib": ("INT", {"default": 8192, "min": 1024, "max": 32768, "step": 1024}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "limit_qwen_vbar_watermark"
    CATEGORY = "H3/Adaptive VRAM/Experimental"
    CALLBACK_KEY = "h3_qwen_vbar_watermark_limit"

    def limit_qwen_vbar_watermark(self, clip: Any, limit_mib: int):
        model = getattr(clip, "cond_stage_model", None)
        patcher = getattr(clip, "patcher", None)
        model_type = type(model)
        if (
            model is None
            or model_type.__name__ != "MiniMaxH3TEModel_"
            or model_type.__module__ != "comfy.text_encoders.minimax"
            or patcher is None
            or getattr(patcher, "model", None) is not model
            or not getattr(patcher, "is_clip", False)
            or not callable(getattr(patcher, "is_dynamic", None))
            or not patcher.is_dynamic()
            or not callable(getattr(patcher, "add_callback_with_key", None))
            or not callable(getattr(patcher, "remove_callbacks_with_key", None))
        ):
            raise RuntimeError(
                "Qwen VBAR watermark limit requires the exact dynamic MiniMaxH3TEModel_ CLIP patcher"
            )

        limit_mib = int(limit_mib)
        if limit_mib < 1024 or limit_mib > 32768 or limit_mib % 1024:
            raise ValueError("Qwen VBAR watermark limit must be a 1-GiB multiple from 1024 to 32768 MiB")
        limit_bytes = limit_mib * 1024 * 1024

        def apply_limit(loaded_patcher: Any, device: Any, *_args: Any):
            if loaded_patcher is not patcher or getattr(loaded_patcher, "model", None) is not model:
                raise RuntimeError("Refusing to set Qwen VBAR limit on a different patcher/model")
            vbar_get = getattr(loaded_patcher, "_vbar_get", None)
            vbar = vbar_get() if callable(vbar_get) else None
            setter = getattr(vbar, "set_watermark_limit", None)
            if vbar is None or not callable(setter):
                raise RuntimeError("The loaded Qwen patcher has no model-scoped VBAR watermark-limit API")
            before_pages = int(vbar.get_watermark())
            setter(limit_bytes)
            after_pages = int(vbar.get_watermark())
            resident = sum(bool(flags & 1) for flags in vbar.get_residency())
            report = (
                f"qwen_vbar_watermark_limit model_id={id(model):#x} patcher_id={id(patcher):#x} "
                f"device={device} limit_mib={limit_mib} watermark_pages={before_pages}->{after_pages} "
                f"resident_pages_at_load={resident}"
            )
            setattr(model, "_h3_qwen_vbar_watermark_limit_mib", limit_mib)
            logging.warning("[H3 Qwen VBAR watermark limit] %s", report)

        from comfy.patcher_extension import CallbacksMP

        patcher.remove_callbacks_with_key(CallbacksMP.ON_LOAD, self.CALLBACK_KEY)
        patcher.add_callback_with_key(CallbacksMP.ON_LOAD, self.CALLBACK_KEY, apply_limit)
        logging.warning(
            "[H3 Qwen VBAR watermark limit] registered model_id=%#x patcher_id=%#x "
            "limit_mib=%d callback=%s",
            id(model), id(patcher), limit_mib, CallbacksMP.ON_LOAD,
        )
        return (clip,)


class H3ModelAfterPhaseRelease:
    """Lazy model barrier: wait for the explicit release token before resolving H3 MODEL."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "release_report": ("STRING",),
                "model": ("MODEL", {"lazy": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "pass_model"
    CATEGORY = "H3/Adaptive VRAM"

    @classmethod
    def check_lazy_status(cls, release_report: str, model: Any = None):
        if not release_report:
            raise RuntimeError("H3 model barrier requires a completed Qwen phase-release report")
        return ["model"] if model is None else []

    def pass_model(self, release_report: str, model: Any):
        if not release_report:
            raise RuntimeError("H3 model barrier received an empty Qwen phase-release report")
        return (model,)


def _strict_device_snapshot() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_mib": None, "reserved_mib": None, "free_mib": None}
        torch.cuda.synchronize()
        free, _total = torch.cuda.mem_get_info()
        return {
            "allocated_mib": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            "free_mib": round(free / (1024 * 1024), 2),
        }
    except Exception as exc:  # diagnostics must not mask an otherwise safe release
        return {"snapshot_error": repr(exc)}


def _strict_vbar_snapshot(patcher: Any) -> dict[str, Any]:
    vbar_get = getattr(patcher, "_vbar_get", None)
    if not callable(vbar_get):
        return {"present": False}
    vbar = vbar_get()
    if vbar is None or not callable(getattr(vbar, "get_residency", None)):
        return {"present": False}
    pages = vbar.get_residency()
    resident = sum(bool(flags & 1) for flags in pages)
    pinned = sum(bool(flags & 2) for flags in pages)
    return {"present": True, "pages": len(pages), "resident_pages": resident,
            "pinned_pages": pinned, "resident_mib": resident * 32}


def _strict_release_patcher(role: str, patcher: Any) -> dict[str, Any]:
    """Unload only one explicitly supplied ModelPatcher and its same-model clones."""
    import comfy.model_management as model_management

    model = getattr(patcher, "model", None)
    if model is None or not callable(getattr(patcher, "is_dynamic", None)):
        raise RuntimeError(f"{role} release requires an explicit Comfy ModelPatcher")
    if not patcher.is_dynamic():
        raise RuntimeError(f"{role} release target is not a dynamic ModelPatcher")

    before_device = _strict_device_snapshot()
    before_vbar = _strict_vbar_snapshot(patcher)
    before_loaded = model_management.loaded_models()
    target_uuid = getattr(patcher, "clone_base_uuid", None)
    if target_uuid is None:
        raise RuntimeError(f"{role} release target has no clone identity; refusing broad unload")
    target_group_before = [
        candidate for candidate in before_loaded
        if candidate is patcher or getattr(candidate, "clone_base_uuid", None) == target_uuid
    ]
    unrelated_before = [candidate for candidate in before_loaded if candidate not in target_group_before]

    # This is ComfyUI's model-scoped cache API; disabling nested-model expansion
    # prevents the release from traversing unrelated dependencies.
    model_management.unload_model_and_clones(patcher, unload_additional_models=False)

    after_loaded = model_management.loaded_models()
    target_group_after = [
        candidate for candidate in after_loaded
        if candidate is patcher or getattr(candidate, "clone_base_uuid", None) == target_uuid
    ]
    if target_group_after:
        raise RuntimeError(f"{role} release left {len(target_group_after)} target/clone cache entry(ies) loaded")
    unrelated_after = [candidate for candidate in after_loaded if candidate not in target_group_before]
    if {id(item) for item in unrelated_before} != {id(item) for item in unrelated_after}:
        raise RuntimeError(f"{role} release changed the unrelated Comfy model cache")

    after_device = _strict_device_snapshot()
    after_vbar = _strict_vbar_snapshot(patcher)
    if (before_vbar.get("present") and before_vbar.get("resident_pages", 0) > 0
            and after_vbar.get("resident_pages", 0) > 0):
        raise RuntimeError(f"{role} release left {after_vbar['resident_pages']} VBAR page(s) resident")
    return {
        "role": role,
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "model_id": hex(id(model)),
        "patcher_id": hex(id(patcher)),
        "target_clone_group_before": len(target_group_before),
        "target_clone_group_after": len(target_group_after),
        "unrelated_loaded_count_before": len(unrelated_before),
        "unrelated_loaded_count_after": len(unrelated_after),
        "vbar_before": before_vbar,
        "vbar_after": after_vbar,
        "device_before": before_device,
        "device_after": after_device,
    }


def _strict_vae_patcher(vae: Any, role: str) -> Any:
    patcher = getattr(vae, "patcher", None)
    model = getattr(vae, "first_stage_model", None)
    if patcher is None or model is None or getattr(patcher, "model", None) is not model:
        raise RuntimeError(f"{role} release requires the explicitly connected VAE patcher/model pair")
    if not callable(getattr(patcher, "is_dynamic", None)) or not patcher.is_dynamic():
        raise RuntimeError(f"{role} release VAE patcher is not dynamic; refusing to unload it")
    return patcher


class H3StrictConditioningPhaseRelease:
    """After conditioning, unload only Qwen and the explicit video VAE before H3 staging."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "latent": ("LATENT",),
            "qwen_release_report": ("STRING",),
            "clip": ("CLIP",),
            "video_vae": ("VAE",),
        }}

    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("conditioning", "latent", "release_report")
    FUNCTION = "release_conditioning_phase"
    CATEGORY = "H3/Adaptive VRAM/Experimental"

    def release_conditioning_phase(self, conditioning: Any, latent: Any, qwen_release_report: str,
                                   clip: Any, video_vae: Any):
        if not qwen_release_report.startswith("qwen_vbar_released "):
            raise RuntimeError("Strict conditioning release requires the completed Qwen VBAR release token")
        qwen_model = getattr(clip, "cond_stage_model", None)
        qwen_patcher = getattr(clip, "patcher", None)
        if (qwen_model is None or type(qwen_model).__name__ != "MiniMaxH3TEModel_"
                or type(qwen_model).__module__ != "comfy.text_encoders.minimax"
                or qwen_patcher is None or getattr(qwen_patcher, "model", None) is not qwen_model
                or not getattr(qwen_patcher, "is_clip", False)):
            raise RuntimeError("Strict conditioning release accepts only the connected MiniMax H3 Qwen CLIP")
        qwen_record = _strict_release_patcher("qwen_clip", qwen_patcher)
        vae_patcher = _strict_vae_patcher(video_vae, "video VAE")
        vae_record = _strict_release_patcher("video_vae_encode_to_denoise", vae_patcher)
        report = json.dumps({"strict_phase": "conditioning_to_denoise", "released": [qwen_record, vae_record]},
                            ensure_ascii=False, sort_keys=True)
        logging.warning("[H3 strict phase release] %s", report)
        return conditioning, latent, report


class H3StrictDenoisePhaseRelease:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "model": ("MODEL",)}}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "release_report")
    FUNCTION = "release_denoise_phase"
    CATEGORY = "H3/Adaptive VRAM/Experimental"

    def release_denoise_phase(self, samples: Any, model: Any):
        record = _strict_release_patcher("h3_dit_denoise_to_vae", model)
        report = json.dumps({"strict_phase": "denoise_to_audio_vae", "released": [record]},
                            ensure_ascii=False, sort_keys=True)
        logging.warning("[H3 strict phase release] %s", report)
        return samples, report


class H3StrictAudioVAEPhaseRelease:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",), "latent": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("AUDIO", "LATENT", "STRING")
    RETURN_NAMES = ("audio", "latent", "release_report")
    FUNCTION = "release_audio_vae_phase"
    CATEGORY = "H3/Adaptive VRAM/Experimental"

    def release_audio_vae_phase(self, audio: Any, latent: Any, vae: Any):
        patcher = _strict_vae_patcher(vae, "audio VAE")
        record = _strict_release_patcher("audio_vae_decode_to_video_vae", patcher)
        report = json.dumps({"strict_phase": "audio_vae_to_video_vae", "released": [record]},
                            ensure_ascii=False, sort_keys=True)
        logging.warning("[H3 strict phase release] %s", report)
        return audio, latent, report

NODE_CLASS_MAPPINGS = {
    "H3QwenPhaseVBARRelease": H3QwenPhaseVBARRelease,
    "H3QwenVBARWatermarkLimit": H3QwenVBARWatermarkLimit,
    "H3QwenVBARRangeW2": H3QwenVBARRangeW2,
    "H3ModelAfterPhaseRelease": H3ModelAfterPhaseRelease,
    "H3StrictConditioningPhaseRelease": H3StrictConditioningPhaseRelease,
    "H3StrictDenoisePhaseRelease": H3StrictDenoisePhaseRelease,
    "H3StrictAudioVAEPhaseRelease": H3StrictAudioVAEPhaseRelease,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3QwenPhaseVBARRelease": "H3 Qwen Phase VBAR Release",
    "H3QwenVBARWatermarkLimit": "H3 Qwen VBAR Watermark Limit (Experimental)",
    "H3QwenVBARRangeW2": "H3 Qwen VBAR Window W2 (Experimental)",
    "H3ModelAfterPhaseRelease": "H3 Model After Phase Release",
    "H3StrictConditioningPhaseRelease": "H3 Strict Conditioning Phase Release (Experimental)",
    "H3StrictDenoisePhaseRelease": "H3 Strict Denoise Phase Release (Experimental)",
    "H3StrictAudioVAEPhaseRelease": "H3 Strict Audio VAE Phase Release (Experimental)",
}
