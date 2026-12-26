# SPDX-License-Identifier: GPL-3.0-or-later
"""Role-specific file selection. No model tensors, source fingerprints or version gates."""
from __future__ import annotations

from functools import lru_cache
import json
import os
import re
from .video_weights import MANUAL, inspect_file

AUTO = "(Auto)"
SELECT_REFERENCE = "(Select Ref2VA weights)"
ROLES = {
    "reference": ("diffusion_models", "動画モデル (MiniMax H3 Ref2VA)", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
    "model": ("diffusion_models", "動画モデル (MiniMax H3 FL2VA)", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    "text": ("text_encoders", "テキストエンコーダ (MiniMax H3 Qwen)", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    "video": ("vae", "動画VAE (Video VAE)", "minimax_h3_video_vae_int8_convrot.safetensors"),
    "audio": ("vae", "音声VAE (Audio VAE)", "minimax_h3_audio_vae_fp32.safetensors"),
}
LEGACY_AUTO = {
    "reference": SELECT_REFERENCE,
    "model": "SELECT_VIDEO_MODEL.safetensors", "text": "SELECT_TEXT_ENCODER.safetensors",
    "video": "SELECT_VIDEO_VAE.safetensors", "audio": "SELECT_AUDIO_VAE.safetensors",
}


def normalized(name):
    return str(name).replace("\\", "/").casefold()


def file_identity(path):
    s = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino)


@lru_cache(maxsize=256)
def _vae_header_role(identity):
    # Read only the bounded JSON header, never tensor data. Same distinctive
    # state-dict keys as ComfyUI's MiniMax H3 VAE detection. Future layouts
    # can fall back to a descriptive filename and the actual loaded VAE type.
    path, size, *_ = identity
    try:
        with open(path, "rb") as f:
            count = int.from_bytes(f.read(8), "little")
            if not 2 <= count <= min(16 * 1024 * 1024, size - 8):
                return None
            data = json.loads(f.read(count))
        if not isinstance(data, dict):
            return None
        audio = "pre_block.attn.zero_k_bias" in data
        video = "decoder.transformer_blocks.0.scale1" in data and "encoder.down.5.block.0.conv1.weight" in data
        if audio and video:
            return "ambiguous"
        return "audio" if audio else "video" if video else None
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None


def video_info(fp, name):
    if not normalized(name).endswith(".safetensors"):
        return None, "Expected a .safetensors file"
    try:
        return inspect_file(file_identity(fp.get_full_path_or_raise("diffusion_models", name)))
    except (OSError, ValueError, RuntimeError):
        return None, "File not found or unreadable"


def check_video(fp, role, name, *, announce=False):
    family, reason = video_info(fp, name)
    if family is None:
        raise ValueError(f"{name!r}: H3 ConvRot INT8 (group 256) required. {reason}")
    if family not in (role, MANUAL):
        raise ValueError(f"{name!r}: {ROLES[family][1]} is incompatible with {ROLES[role][1]}.")
    if announce and family == MANUAL:
        print(f"[H3 model selection] Unknown FL2VA/Ref2VA family. Using {name!r} as {ROLES[role][1]} by explicit selection.")
    return name


def classify(fp, category, name):
    n = normalized(name)
    base = n.rsplit("/", 1)[-1]
    if category == "diffusion_models":
        return video_info(fp, name)[0]
    if category == "text_encoders":
        return "text" if "qwen" in base and re.search(r"minimax[-_]h3(?:[_.-]|$)", base) else None
    if category == "vae":
        if base.endswith(".safetensors"):
            try:
                actual = _vae_header_role(file_identity(fp.get_full_path_or_raise(category, name)))
            except (OSError, ValueError, RuntimeError):
                actual = None
            if actual is not None:
                return actual
        # Name-based fallback is only for H3 files; not a version whitelist.
        if re.search(r"minimax[-_]h3(?:[_.-]|$)", base):
            if re.search(r"(?:audio[-_]vae|vae[-_]audio)", base):
                return "audio"
            if re.search(r"(?:video[-_]vae|vae[-_]video)", base):
                return "video"
    return None


def candidates(fp, role, names=None, *, automatic=False):
    category = ROLES[role][0]
    if names is None:
        names = fp.get_filename_list(category)
    allowed = (role, MANUAL) if category == "diffusion_models" and not automatic else (role,)
    return sorted({name for name in names if classify(fp, category, name) in allowed}, key=lambda x: (normalized(x), x))


def combo(fp, role, names=None):
    if role == "reference":
        return ([SELECT_REFERENCE, *candidates(fp, role, names)], {"default": SELECT_REFERENCE})
    return ([AUTO, *candidates(fp, role, names)], {"default": AUTO})


def _is_auto(value, role):
    return value in (None, "", AUTO, LEGACY_AUTO[role])


def resolve(fp, role, value, *, announce=True):
    category, label, recommended = ROLES[role]
    if role == "reference" and _is_auto(value, role):
        raise ValueError("Ref2VA: explicitly select a MiniMax H3 Ref2VA file in models/diffusion_models.")
    if category == "diffusion_models" and not _is_auto(value, role):
        # A file already at the selected path wins, even if it must be rejected.
        try:
            fp.get_full_path_or_raise(category, value)
        except (OSError, ValueError, RuntimeError):
            pass  # Allow the normal cross-platform separator/case repair below.
        else:
            return check_video(fp, role, value, announce=announce)
    elif not _is_auto(value, role):
        try:
            if classify(fp, category, value) == role and os.path.isfile(fp.get_full_path_or_raise(category, value)):
                return value  # Exact valid selection: never substitute or scan unrelated files.
        except (OSError, ValueError, RuntimeError):
            pass
    all_names = fp.get_filename_list(category)
    names = candidates(fp, role, all_names, automatic=_is_auto(value, role))
    # Never conflate distinct case-sensitive files on Linux. Exact matches win.
    def match(items, wanted):
        if wanted in items:
            return [wanted]
        return [n for n in items if normalized(n) == normalized(wanted)]
    explicit = not _is_auto(value, role)
    if explicit:
        matches = match(names, value)
        if len(matches) == 1:
            chosen = matches[0]
        elif len(matches) > 1:
            raise ValueError(f"{label}: multiple files match {value!r}; 同名候補が複数あります。正確なパスを選択してください。")
        else:
            wrong = match(all_names, value)
            # Repair only a known wrong role with a unique correct candidate.
            # Do not silently substitute a missing intentionally chosen model.
            wrong_role = classify(fp, category, wrong[0]) if len(wrong) == 1 else None
            if category == "diffusion_models":
                raise ValueError(f"{label}: {value!r} is unavailable or belongs to a different model family. Select the intended weights explicitly.")
            if wrong_role is not None and wrong_role != role and len(names) == 1:
                chosen = names[0]
                if announce:
                    print(f"[H3 model selection] {label}: {value} -> {chosen} (wrong role corrected)")
            else:
                raise ValueError(f"{label}: {value!r} is not an available file for this role. 用途が違うかファイルがありません。{AUTO} または次の候補を選択してください: {', '.join(names) or '(none)'}. models/{category}/")
    else:
        if category == "diffusion_models" and not names and candidates(fp, role, all_names):
            raise ValueError("Auto: FL2VA family could not be verified. Select compatible weights manually.")
        # Prefer the documented exact relative path, then a unique exact basename.
        matches = match(names, recommended)
        if not matches:
            matches = [n for n in names if normalized(n).rsplit("/", 1)[-1] == normalized(recommended)]
        if len(matches) == 1:
            chosen = matches[0]
        elif len(names) == 1:
            chosen = names[0]
        else:
            reason = "not installed (ファイルがありません)" if not names else "multiple candidates (候補が複数あるため、手動で選択してください)"
            raise ValueError(f"{label}: {reason}. models/{category}/ に対応ファイルを配置してください (推奨: {recommended})。候補: {', '.join(names) or '(none)'}.")
    if category == "diffusion_models" and explicit:
        return check_video(fp, role, chosen, announce=announce)
    path = fp.get_full_path_or_raise(category, chosen)
    if not os.path.isfile(path):
        raise ValueError(f"{label}: file not found: {chosen}")
    return chosen


def change_key(fp, role, value):
    """Inventory/stat token for Auto or stale controls, without resolving an inactive role."""
    category = ROLES[role][0]
    try:
        if not _is_auto(value, role) and classify(fp, category, value) in (role, MANUAL):
            try:
                return ((value, file_identity(fp.get_full_path_or_raise(category, value))),)
            except (OSError, RuntimeError, ValueError):
                pass
        names = candidates(fp, role, automatic=_is_auto(value, role))
        if value not in (None, "", AUTO, LEGACY_AUTO[role]):
            names = sorted(set(names) | {value})
        records = []
        for name in names:
            try:
                records.append((name, file_identity(fp.get_full_path_or_raise(category, name))))
            except (OSError, RuntimeError, ValueError):
                records.append((name, None))
        return tuple(records)
    except (OSError, RuntimeError, ValueError):
        return ()
