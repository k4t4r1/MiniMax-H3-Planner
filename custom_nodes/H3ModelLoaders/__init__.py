# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
from .nodes import NODE_CLASS_MAPPINGS as _classes, NODE_DISPLAY_NAME_MAPPINGS as _names

_EXPOSED = ("H3RuntimeModelLoader", "H3RuntimeReferenceModelLoader", "H3RuntimeTextEncoderLoader", "H3RuntimeVideoVAELoader",
            "H3RuntimeAudioVAELoader", "H3AdditionalLoRAStack")
NODE_CLASS_MAPPINGS = {key: _classes[key] for key in _EXPOSED}
NODE_DISPLAY_NAME_MAPPINGS = {key: _names.get(key, key) for key in _EXPOSED}
