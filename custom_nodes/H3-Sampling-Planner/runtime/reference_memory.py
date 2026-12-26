# SPDX-License-Identifier: GPL-3.0-or-later
"""Call-local Ref2VA memory reductions. No edits to ComfyUI or global torch operators."""
import contextlib
import copy
import json
import logging
import sys

import torch

# Independent switches for isolated comparison tests, not workflow settings.
ENABLE_VAE_RELEASE = True
ENABLE_EMBED_RELEASE = True
# W1 requests one layer per Qwen group during reference encoding. The shared node ID retains W2.
ENABLE_W1 = True
ENABLE_VIDEO_TRIM = True

_LAST = None


def get_last_record():
    """Last completed call's diagnostics. Never retain models, exceptions or tensors."""
    return copy.deepcopy(_LAST)


def _registered_module(name):
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get(name)
    module = sys.modules.get(getattr(cls, '__module__', ''))
    if cls is not None and getattr(module, name, None) is cls:
        return module
    return None


def _release_video_vae(vae):
    """The stock Ref2VA node tokenizes once, after all reference VAE operations."""
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    if type(getattr(vae, 'first_stage_model', None)) is not MiniMaxH3VideoVAE:
        return dict(status='stock', reason='unrecognized video VAE')
    api = _registered_module('H3StrictConditioningPhaseRelease')
    required = ('_strict_vae_patcher', '_strict_release_patcher', '_strict_vbar_snapshot')
    if not all(callable(getattr(api, key, None)) for key in required):
        return dict(status='stock', reason='no model-scoped release API')
    patcher = getattr(vae, 'patcher', None)
    device = getattr(vae, 'device', None)
    if (getattr(device, 'type', None) != 'cuda' or getattr(patcher, 'load_device', None) != device
            or not callable(getattr(patcher, 'is_dynamic', None)) or not patcher.is_dynamic()):
        return dict(status='stock', reason='not a dynamic CUDA video VAE')
    target = api._strict_vae_patcher(vae, 'Ref2VA video VAE')
    # A synchronization error must propagate. Do not evict a busy allocation or
    # retry a partial unload. The normal post-conditioning gate remains active.
    torch.cuda.synchronize(device)
    before = api._strict_vbar_snapshot(target)
    if not before.get('present') or not before.get('resident_pages'):
        return dict(status='stock', reason='no resident VBAR pages')
    if before.get('pinned_pages'):
        raise RuntimeError('Ref2VA: video VAE still has pinned pages before Qwen.')
    record = api._strict_release_patcher('reference_video_vae_to_qwen', target)
    if record['vbar_after'].get('pinned_pages') or record['vbar_after'].get('resident_pages'):
        raise RuntimeError('Ref2VA: video VAE pages remain after release.')
    return dict(status='released', **record)


class _ConditioningClip:
    """The only two CLIP calls made by stock MiniMaxH3ReferenceToVideo."""
    def __init__(self, clip, vae, record):
        self.clip = clip
        self.vae = vae
        self.record = record

    def tokenize(self, prompt, **kwargs):
        if self.record['vae_enabled'] and kwargs.get('minimax_ref_items'):
            self.record['vae'] = _release_video_vae(self.vae)
        return self.clip.tokenize(prompt, **kwargs)

    def encode_from_tokens_scheduled(self, tokens):
        from . import text_vision_boundary as boundary
        api = _registered_module('H3QwenVBARRangeW2') if self.record['w1_enabled'] else None
        scope = getattr(api, 'reference_window', None)
        window = scope(self.clip, self.record['w1']) if callable(scope) else contextlib.nullcontext()
        release = (boundary.reference_scope(self.clip, self.record['embedding'])
                   if self.record['embedding_enabled'] else contextlib.nullcontext())
        scratch = contextlib.nullcontext()
        if self.record.get('streamed') and self.record['w1_enabled'] and callable(scope):
            from . import ref_mlp
            transformer = boundary.find_transformer(self.clip)
            scratch = ref_mlp.scope(transformer.model, self.record.setdefault('scratch', {}))
        required = self.record['require_scratch']
        if required and ('scratch' not in self.record or self.record['vae']['status'] != 'released'):
            raise RuntimeError('Ref2VA: The single-layer Qwen window (W1) or VAE release is unavailable. Re-plan before Qwen.')
        if required:
            self.record['scratch']['required'] = True
        with window, release, scratch:
            result = self.clip.encode_from_tokens_scheduled(tokens)
        if required and (self.record['scratch']['reused'] != 50 or not self.record['scratch']['restored']
                         or self.record['w1']['completed_layers'] != 50):
            raise RuntimeError('Ref2VA: unexpected Qwen path. Re-plan before sampling.')
        return result


def _trim_videos(videos, length, record):
    """Slice off only discarded suffixes. Stock Lanczos resizes frames independently."""
    if not videos or not ENABLE_VIDEO_TRIM:
        return videos
    from comfy_extras import nodes_minimax_h3 as h3
    # _empty_av_latent uses this same temporal_shape, including non-grid lengths.
    count, _, _ = h3.temporal_shape(length)
    result = videos
    for key, batch in videos.items():
        if not torch.is_tensor(batch) or batch.ndim != 4 or batch.shape[0] < 5:
            continue  # leave malformed/short batches to the stock node
        frames, h, w = map(int, batch.shape[:3])
        used = min(frames, count)
        used -= (used - 5) % 17
        if used == frames:
            continue
        if result is videos:
            result = videos.copy()
        result[key] = batch[:used]
        cw, ch = h3.adapt_canvas(w, h)
        if w * h < cw * ch:
            m = h3.CANVAS_MULTIPLE
            cw, ch = (max(m, round(v / m) * m) for v in (w, h))
        # comfy.utils.lanczos creates a CPU float32 list then stacks to CPU
        # float32 before converting to the input device/dtype. Both exist during
        # stack. This is the local tensor delta, not a process peak or an RSS sum.
        elements = (frames - used) * cw * ch * 3
        record['video_trim'].append(dict(slot=key, frames=frames, used=used, width=cw, height=ch,
                                         resize_output_bytes_avoided=elements * batch.element_size(),
                                         lanczos_stack_cpu_bytes_avoided=elements * 4 * 2))
    return result


@contextlib.contextmanager
def conditioning_clip(clip, vae, videos, length, *, require_scratch=False):
    global _LAST
    record = dict(require_scratch=require_scratch, vae_enabled=ENABLE_VAE_RELEASE, w1_enabled=ENABLE_W1, video_trim=[],
                  embedding_enabled=ENABLE_EMBED_RELEASE, embedding=[],
                  vae=dict(status='inactive'), w1=dict(status='inactive', started=0, completed_layers=0, group_size=None))
    record['streamed'] = bool(videos) and all(
        type(v).__name__ == 'FileVideo' and type(v).__module__ == __package__ + '.reference_stream'
        for v in videos.values())
    try:
        if require_scratch and not (record['streamed'] and ENABLE_W1 and ENABLE_EMBED_RELEASE and ENABLE_VAE_RELEASE):
            raise RuntimeError('Ref2VA: the planned reference optimizations are not active.')
        proxy = (_ConditioningClip(clip, vae, record)
                 if ENABLE_VAE_RELEASE or ENABLE_W1 or ENABLE_EMBED_RELEASE else clip)
        yield proxy, _trim_videos(videos, length, record)
    except BaseException as exc:
        record['error'] = type(exc).__name__
        raise
    finally:
        _LAST = record
        logging.warning('[H3 Ref2VA memory] %s', json.dumps(record, sort_keys=True))
