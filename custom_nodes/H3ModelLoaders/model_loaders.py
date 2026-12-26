# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin, role-aware wrappers over ComfyUI's own model loaders."""
from __future__ import annotations

import folder_paths
from . import model_choices as choices


def _validate(role, value):
    if value is None:  # Linked input: resolve at execution instead.
        return True
    try:
        choices.resolve(folder_paths, role, value, announce=False)
        return True
    except (ValueError, OSError, RuntimeError) as exc:
        return str(exc)


class H3RuntimeModelLoader:
    ROLE = "model"
    CATEGORY = "model/loaders/minimax"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    DESCRIPTION = "MiniMax H3 FL2VA · ConvRot INT8. Auto skips weights of unknown family. Select them manually only if you know the family."

    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        base = nodes.UNETLoader.INPUT_TYPES()["required"]
        return {"required": {"unet_name": choices.combo(folder_paths, cls.ROLE), "weight_dtype": base["weight_dtype"]}}

    @classmethod
    def VALIDATE_INPUTS(cls, unet_name=None):
        return _validate(cls.ROLE, unet_name)

    @classmethod
    def IS_CHANGED(cls, unet_name=None, **kwargs):
        return choices.change_key(folder_paths, cls.ROLE, unet_name)

    @classmethod
    def check_video_file(cls, name):
        return choices.check_video(folder_paths, cls.ROLE, name)

    def load_unet(self, unet_name, weight_dtype):
        import nodes
        return nodes.UNETLoader().load_unet(choices.resolve(folder_paths, self.ROLE, unet_name), weight_dtype)


class H3RuntimeReferenceModelLoader(H3RuntimeModelLoader):
    ROLE = "reference"
    DESCRIPTION = "MiniMax H3 Ref2VA · ConvRot INT8. Select explicitly. Weights of unknown family appear in both loaders."


class H3RuntimeTextEncoderLoader:
    CATEGORY = "model/loaders/minimax"
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    DESCRIPTION = "MiniMax H3 Qwen text encoder, not a generic CLIP. Auto uses the recommended file or a unique candidate."

    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        base = nodes.CLIPLoader.INPUT_TYPES()
        result = {"required": {"clip_name": choices.combo(folder_paths, "text"), "type": (["minimax"], {"default": "minimax"})}}
        if "device" in base.get("required", {}):
            result["required"]["device"] = base["required"]["device"]
        elif "device" in base.get("optional", {}):
            result["optional"] = {"device": base["optional"]["device"]}
        return result

    @classmethod
    def VALIDATE_INPUTS(cls, clip_name=None):
        return _validate("text", clip_name)

    @classmethod
    def IS_CHANGED(cls, clip_name=None, **kwargs):
        return choices.change_key(folder_paths, "text", clip_name)

    def load_clip(self, clip_name, type="minimax", device="default"):
        import nodes
        return nodes.CLIPLoader().load_clip(choices.resolve(folder_paths, "text", clip_name), type="minimax", device=device)


def _actual_vae_role(vae):
    model = getattr(vae, "first_stage_model", None)
    name = type(model).__name__.lower()
    if "audio" in name:
        return "audio"
    if "video" in name:
        return "video"
    if getattr(vae, "latent_dim", None) == 3 and getattr(vae, "latent_channels", None) == 24:
        return "video"
    if getattr(vae, "latent_dim", None) == 2 and getattr(vae, "latent_channels", None) == 32:
        return "audio"
    return None


class _H3RuntimeVAE:
    CATEGORY = "model/loaders/minimax"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": choices.combo(folder_paths, cls.ROLE)}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae_name=None):
        return _validate(cls.ROLE, vae_name)

    @classmethod
    def IS_CHANGED(cls, vae_name=None, **kwargs):
        return choices.change_key(folder_paths, cls.ROLE, vae_name)

    def load_vae(self, vae_name):
        import nodes
        selected = choices.resolve(folder_paths, self.ROLE, vae_name)
        result = nodes.VAELoader().load_vae(selected)
        vae = result[0]
        actual = _actual_vae_role(vae)
        # Stop only a concrete incompatible object, not a novel source/version.
        dim = getattr(vae, "latent_dim", None)
        incompatible_dim = isinstance(dim, int) and dim != (3 if self.ROLE == "video" else 2)
        if (actual is not None and actual != self.ROLE) or (actual is None and incompatible_dim):
            raise ValueError(f"{choices.ROLES[self.ROLE][1]}: {selected} loaded as {type(getattr(vae, 'first_stage_model', None)).__name__} (latent_dim={dim}); モデルファイル欄から正しい H3 {self.ROLE} VAE を選択してください。")
        return result


class H3RuntimeVideoVAELoader(_H3RuntimeVAE):
    ROLE = "video"
    DESCRIPTION = "H3 video VAE only. Reads safetensors headers to distinguish video and audio files."


class H3RuntimeAudioVAELoader(_H3RuntimeVAE):
    ROLE = "audio"
    DESCRIPTION = "H3 audio VAE only. Reads safetensors headers to distinguish audio and video files."


MODEL_LOADERS = {cls.__name__: cls for cls in (H3RuntimeModelLoader, H3RuntimeTextEncoderLoader, H3RuntimeVideoVAELoader, H3RuntimeAudioVAELoader)}
MODEL_LOADER_NAMES = dict(zip(MODEL_LOADERS, ("H3 Model (FL2VA)", "H3 Text Encoder", "H3 Video VAE", "H3 Audio VAE")))
MODEL_LOADERS["H3RuntimeReferenceModelLoader"] = H3RuntimeReferenceModelLoader
MODEL_LOADER_NAMES["H3RuntimeReferenceModelLoader"] = "H3 Model (Ref2VA)"
