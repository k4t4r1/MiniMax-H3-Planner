# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Stock-Kitchen attention selection for *only* MiniMax H3's token refiner.

The parity experiment showed that launching ComfyUI without --use-ck-attention
left token_refiner on PyTorch attention while H3-Optimizations used Kitchen for
the denoising blocks.  Selecting Kitchen on each refiner Attention's
``ComfyAttention.function`` reproduces the stock Kitchen dispatcher WITHOUT
changing ``comfy.ldm.minimax.model.optimized_attention`` (a module global).

Install via ModelPatcher object patches on an already cloned MODEL.  ComfyUI
applies these patches when loading that MODEL and restores the previous values
when unloading it. The sampler block routing is independent of this patch.

Target: ComfyUI v0.42.1.  Fail closed if a refiner has an unexpected backend,
if the per-module dispatch API is unavailable, or if another patch owns a key.
"""

import logging

from . import upstream

LOG_PREFIX = '[H3 Sampling Planner]'
PREFIX = 'diffusion_model.token_refiner.blocks.'
SUFFIX = '.attn.comfy_attention.function'
BACKEND = 'comfy_kitchen_int8'


class TokenRefinerKitchenError(RuntimeError):
    pass


def _resolve():
    """Delay ComfyUI/Kitchen imports until the MODEL is configured."""
    from comfy.ldm.minimax import model as minimax
    from comfy.ldm.modules import attention as comfy_attention

    kitchen = getattr(comfy_attention, 'attention_comfy_kitchen_int8', None)
    available = getattr(comfy_attention, 'COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE', False)
    if not available or not callable(kitchen) or not callable(getattr(kitchen, 'container_function', None)):
        raise TokenRefinerKitchenError(
            '%s stock Kitchen token-refiner attention is unavailable; requires Comfy Kitchen INT8 '
            'with the AttentionTensorContainer producer API (no silent PyTorch fallback)' % LOG_PREFIX)
    cls = getattr(comfy_attention, 'ComfyAttention', None)
    model_cls = getattr(minimax, 'Attention', None)
    if not isinstance(cls, type) or not isinstance(model_cls, type):
        raise TokenRefinerKitchenError('%s ComfyUI per-module attention contract is unavailable' % LOG_PREFIX)
    return kitchen, cls, model_cls


def install(patcher):
    """Stage refiner-only object patches on a *clone* of ModelPatcher.

    No actual module attribute is modified at this stage.  All requirements
    and conflicts are checked before the first patch is added.  Any failure
    during patch registration rolls the patch dictionary back exactly.
    """
    kitchen, preferred_cls, model_attn_cls = _resolve()
    model = upstream.mod('model').get_minimax_h3_model(patcher)
    refiner = getattr(model, 'token_refiner', None) if model is not None else None
    blocks = getattr(refiner, 'blocks', None)
    if blocks is None or not (1 <= len(blocks) <= 32):
        raise TokenRefinerKitchenError('%s cannot identify the MiniMax H3 token_refiner blocks' % LOG_PREFIX)
    patches = getattr(patcher, 'object_patches', None)
    if not isinstance(patches, dict) or not callable(getattr(patcher, 'add_object_patch', None)):
        raise TokenRefinerKitchenError('%s requires a ModelPatcher with object patch and restoration support' % LOG_PREFIX)

    targets = []
    for index, block in enumerate(blocks):
        attn = getattr(block, 'attn', None)
        preferred = getattr(attn, 'comfy_attention', None)
        if not isinstance(attn, model_attn_cls) or not isinstance(preferred, preferred_cls) or not hasattr(preferred, 'function'):
            raise TokenRefinerKitchenError('%s token_refiner.blocks.%d does not use the expected ComfyAttention API' % (LOG_PREFIX, index))
        current = preferred.function
        if current is not None and current is not kitchen:
            raise TokenRefinerKitchenError('%s token_refiner.blocks.%d has another explicit attention backend; refusing to override it' % (LOG_PREFIX, index))
        key = '%s%d%s' % (PREFIX, index, SUFFIX)
        other = patches.get(key)
        if other is not None and other is not kitchen:
            raise TokenRefinerKitchenError('%s conflicting MODEL object patch %s' % (LOG_PREFIX, key))
        targets.append(key)

    previous = {key: patches.get(key) for key in targets}
    try:
        for key in targets:
            if patches.get(key) is not kitchen:
                patcher.add_object_patch(key, kitchen)
    except BaseException:
        # No half-installed patchset can escape after an interrupted install.
        for key, value in previous.items():
            if value is None:
                patches.pop(key, None)
            else:
                patches[key] = value
        raise

    logging.info('%s token refiner: %d Attention modules use stock Comfy Kitchen INT8 via per-model object patches', LOG_PREFIX, len(targets))
    return {'backend': BACKEND, 'scope': 'token_refiner_only', 'modules': len(targets), 'patch_keys': targets}


def require_live(model):
    """Guard at a model call: a registered patch must also be active on the live model.

    A successful add_object_patch is not proof that another patcher has loaded
    it.  In particular, do not silently use PyTorch for the token refiner.
    """
    kitchen, preferred_cls, model_attn_cls = _resolve()
    refiner = getattr(model, 'token_refiner', None)
    blocks = getattr(refiner, 'blocks', None)
    if blocks is None or not (1 <= len(blocks) <= 32):
        raise TokenRefinerKitchenError('%s live model has no MiniMax H3 token refiner' % LOG_PREFIX)
    for index, block in enumerate(blocks):
        attn = getattr(block, 'attn', None)
        preferred = getattr(attn, 'comfy_attention', None)
        if not isinstance(attn, model_attn_cls) or not isinstance(preferred, preferred_cls) or preferred.function is not kitchen:
            raise TokenRefinerKitchenError(
                '%s token_refiner.blocks.%d did not receive the Kitchen INT8 object patch; aborting rather than using another attention backend'
                % (LOG_PREFIX, index))
    return True
