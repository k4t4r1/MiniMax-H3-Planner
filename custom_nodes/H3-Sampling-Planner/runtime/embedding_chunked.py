# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
#
# Provenance and licence of this file.
#   Derived from : Comfy-Org/ComfyUI (GPL-3.0), comfy/ldm/minimax/model.py, MiniMaxH3Model._embed_and_pack, ComfyUI 0.42.1
#                  (source digest 91a2d425d08d8a25f7de7acb67c030a3593d22ff186abf307af3f2dfc011a022).
#   Changes      : the patch projections are computed per row chunk, cast to the compute dtype and written straight into the packed hidden tensor
#                  (no full-length video_embed / audio_embed); the helper-output and layout contract checks. Designed to preserve the stock output; bit equality was measured on the tested configurations only.
#   Changed on   : 2026-11-18.
#   Licence      : GPL-3.0-or-later, as the whole kit (see LICENSE and NOTICE.md).
'''Row-chunked patch projection for MiniMax H3 embedding assembly (opt-in).

ComfyUI's ``MiniMaxH3Model._embed_and_pack`` projects every video row with a float32
``Linear(96 -> hidden)`` in one call and then casts the result to the compute dtype, so the
float32 output (rows x hidden x 4 bytes) and its bf16 copy are alive together before block 0.
At 1920x1088 / 362 frames that is 6.8 GiB, at 2560x1440 / 362 frames 12.1 GiB, and it sets the
VRAM high-water mark of the whole sampler.

The sampling backend sets ``h3_optimizations_embed_chunk_rows`` to bound the
projection workspace. Each chunk is cast and written directly into the
packed hidden tensor. Chunk sizes from 4,096 to 100,003 rows produced the
same BF16 output in tests on ComfyUI 0.42.1 with an RTX 4070 Ti SUPER.

The replacement does not compare the loaded source against a fixed digest. The helper-output and layout contracts still apply.
'''

import contextlib
import contextvars
import logging

import torch

from comfy.ldm.minimax import model as minimax


OPTION = 'h3_optimizations_embed_chunk_rows'         # transformer option set by the sampling backend; the prefix is what upstream's prepare step copies to the live options
MARKER = '_h3_optimizations_embedding_chunked'
_logger = logging.getLogger(__name__)


class H3EmbeddingChunkError(RuntimeError):
    pass


_STOCK = []

# The stock helpers are used as-is. Their outputs and layout are checked on every call.
VIDEO_KINDS = ('cond', 'ref_img', 'video')
TEXT_KINDS = ('text',)
KNOWN_KINDS = ('text', 'cond', 'cond_audio', 'ref_img', 'ref_audio', 'audio', 'video')       # every other kind takes the stock else branch (audio rows)


class RunCollector:
    '''What the contract check sees during ONE run (one sampler request): owned by the request, never by the process. The sampling backend's outer wrapper binds
    one per request with run_scope(); the contract check records into the collector bound in its own context, so a kind met in one run is not in the
    next run and two requests (two contexts) do not share a list.
    A segment kind the kit does not know is recorded and logged once; its rows are taken from the audio rows, as the stock assembly does.'''

    def __init__(self):
        self.unknown_kinds = []

    def note_unknown_kind(self, kind):
        '''True when this is the first time this run sees the kind.'''
        if kind in self.unknown_kinds:
            return False
        self.unknown_kinds.append(kind)
        return True


CURRENT_RUN = contextvars.ContextVar('h3_overlay_embedding_run', default=None)


@contextlib.contextmanager
def run_scope(collector):
    '''Bind the collector of the current run for the contract checks inside it.'''
    token = CURRENT_RUN.set(collector)
    try:
        yield collector
    finally:
        CURRENT_RUN.reset(token)



def _fail(contract, detail):
    raise H3EmbeddingChunkError('embedding contract violated (%s): %s; H3 Sampling Planner stops here and does not fall back to another assembly' % (contract, detail))


def _check_rows(name, t, device, width, width_name, allow_column_major=False):
    '''One packed-rows tensor: a plain torch.Tensor, rank 2, float32, on the video device, the width of its projection, contiguous. Metadata only.
    allow_column_major: also accept the (1, rows) strided view that the stock pack_audio returns (a transpose of a contiguous [channels, rows] block).'''
    if type(t) is not torch.Tensor:
        _fail(name + ' type', 'got %s, expected a plain torch.Tensor' % type(t).__name__)
    if t.dim() != 2:
        _fail(name + ' rank', 'rank %d (shape %s), expected 2' % (t.dim(), tuple(t.shape)))
    if t.dtype != torch.float32:
        _fail(name + ' dtype', '%s, expected torch.float32' % (t.dtype,))
    if t.device != device:
        _fail(name + ' device', '%s, expected %s (the device of video_x)' % (t.device, device))
    if t.shape[1] != width:
        _fail(name + ' width', 'last dimension %d, expected %d (%s)' % (t.shape[1], width, width_name))
    if not t.is_contiguous():
        if not (allow_column_major and t.stride() == (1, t.shape[0])):
            _fail(name + ' contiguity', 'strides %s for shape %s, expected contiguous' % (t.stride(), tuple(t.shape)))


def _check_segments(layout, video_rows_total, audio_rows_total, text_rows_total, collector=None):
    collector = CURRENT_RUN.get() if collector is None else collector
    segments = getattr(layout, 'segments', None)
    seq_len = getattr(layout, 'seq_len', None)
    if not isinstance(segments, (list, tuple)) or not segments:
        _fail('layout.segments', 'missing or empty (%r)' % (type(segments).__name__,))
    if type(seq_len) is not int:
        _fail('layout.seq_len', 'is %s, expected a python int' % type(seq_len).__name__)
    expected_start = 0
    video = audio = text = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, (list, tuple)) or len(segment) != 3:
            _fail('layout.segments[%d]' % index, 'is %r, expected (start, stop, kind)' % (segment,))
        a, b, kind = segment
        if type(a) is not int or type(b) is not int:
            _fail('layout.segments[%d]' % index, 'bounds %r, %r are not python ints' % (a, b))
        if a != expected_start:
            _fail('layout.segments continuity', 'segment %d (%s) starts at %d, expected %d (%s)' % (
                index, kind, a, expected_start, 'the first segment must start at 0' if index == 0 else 'a gap or an overlap with the previous one'))
        if b <= a:
            _fail('layout.segments order', 'segment %d (%s) is [%d, %d): empty or reversed' % (index, kind, a, b))
        expected_start = b
        if kind in VIDEO_KINDS:
            video += b - a
        elif kind in TEXT_KINDS:
            text += b - a
        else:
            audio += b - a
            if kind not in KNOWN_KINDS:
                first = collector is None or collector.note_unknown_kind(kind)
                if first:
                    _logger.warning('[H3 Sampling Planner] segment kind %r is not a recognized segment kind; its rows are taken from the audio rows, as the stock assembly does', kind)
    if expected_start != seq_len:
        _fail('layout.segments end', 'the last segment ends at %d, layout.seq_len is %d' % (expected_start, seq_len))
    if video != video_rows_total:
        _fail('video segment rows', 'cond/ref_img/video segments total %d rows, all_video_rows has %d' % (video, video_rows_total))
    if audio != audio_rows_total:
        _fail('audio segment rows', 'audio-kind segments total %d rows, all_audio_rows has %d' % (audio, audio_rows_total))
    if text != text_rows_total:
        _fail('text segment rows', 'text segments total %d rows, text_states has %d' % (text, text_rows_total))


def _check_contract(self, device, layout, video_rows, audio_rows, cond_video_rows, cond_audio_rows, all_video_rows, all_audio_rows, text_states, collector=None):
    '''The run-time contract of the helpers' outputs and the layout, checked before any projection. Only shapes, dtypes, devices, strides and python
    integers are read: nothing here synchronizes with the GPU (no .item / .tolist / .cpu / bool(tensor)). Not checked, because it would need the values:
    that the rows are finite, that the img_update / audio_update masks select exactly the video / audio rows, and that the cond rows' values are the
    augmented latents (a mask-count check would need a device-to-host read of the mask sum).'''
    video_width = getattr(self.video_patch_proj, 'in_features', None)
    audio_width = getattr(self.audio_patch_proj, 'in_features', None)
    if type(video_width) is not int or type(audio_width) is not int:
        _fail('projection in_features', 'video_patch_proj / audio_patch_proj have no integer in_features (%r, %r)' % (video_width, audio_width))
    _check_rows('video_rows', video_rows, device, video_width, 'video_patch_proj.in_features')
    _check_rows('audio_rows', audio_rows, device, audio_width, 'audio_patch_proj.in_features', allow_column_major=True)
    if cond_video_rows is not None:
        _check_rows('cond_video_rows', cond_video_rows, device, video_width, 'video_patch_proj.in_features')
    if cond_audio_rows is not None:
        _check_rows('cond_audio_rows', cond_audio_rows, device, audio_width, 'audio_patch_proj.in_features')
    _check_rows('all_video_rows', all_video_rows, device, video_width, 'video_patch_proj.in_features')
    _check_rows('all_audio_rows', all_audio_rows, device, audio_width, 'audio_patch_proj.in_features', allow_column_major=True)
    if type(text_states) is not torch.Tensor or text_states.dim() != 2 or text_states.shape[1] != self.hidden_size:
        _fail('text_states', 'is %s of shape %s, expected a rank-2 torch.Tensor of width hidden_size=%s' % (
            type(text_states).__name__, tuple(getattr(text_states, 'shape', ())), self.hidden_size))
    _check_segments(layout, all_video_rows.shape[0], all_audio_rows.shape[0], text_states.shape[0], collector)


def chunk_rows(transformer_options=None):
    '''The option (kept by every clone); 0 = the stock assembly. No environment variable is read.'''
    options = transformer_options or {}
    if OPTION in options:
        try:
            return int(options[OPTION] or 0)
        except (TypeError, ValueError):
            return 0
    return 0


# Derived from Comfy-Org/ComfyUI (GPL-3.0) comfy/ldm/minimax/model.py MiniMaxH3Model._embed_and_pack, ComfyUI 0.42.1 (digest 91a2d425...).
# Changed 2026-11-18 by this project: the projections run per row chunk into the packed tensor `h` (designed to preserve the stock output; bit equality measured on the tested configurations), and the helper outputs and
# the layout are checked (_check_contract) before the first projection. Licence: GPL-3.0-or-later.
def _chunked_embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
    chunk = chunk_rows(transformer_options)
    if chunk <= 0:
        return _STOCK[0](self, video_x, audio_x, context, layout, payload, transformer_options)
    device = video_x.device
    dtype = context.dtype
    img_update = layout.img_update.to(device)
    audio_update = layout.audio_update.to(device)
    video_rows = minimax.patchify_video(video_x.to(torch.float32), self.patch_size)
    audio_rows = minimax.pack_audio(audio_x.to(torch.float32))
    cond_video_rows = self._cond_video_rows(payload, device)
    cond_audio_rows = self._cond_audio_rows(payload, device)

    all_video_rows = video_rows
    if cond_video_rows is not None:
        all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
        all_video_rows[~img_update] = cond_video_rows
        all_video_rows[img_update] = video_rows
    all_audio_rows = audio_rows
    if cond_audio_rows is not None:
        all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
        all_audio_rows[~audio_update] = cond_audio_rows
        all_audio_rows[audio_update] = audio_rows

    text_states = context[0]
    if text_states.shape[-1] != self.hidden_size:
        text_states = self.token_refiner(self.condition_proj(text_states),
                                         transformer_options=transformer_options)

    _check_contract(self, device, layout, video_rows, audio_rows, cond_video_rows, cond_audio_rows, all_video_rows, all_audio_rows, text_states)

    h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
    voff = aoff = 0
    for a, b, kind in layout.segments:
        n = b - a
        if kind == 'text':
            h[a:b] = text_states
        elif kind in ('cond', 'ref_img', 'video'):
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                h[a + start:a + end] = self.video_patch_proj(all_video_rows[voff + start:voff + end]).to(dtype)
            voff += n
        else:
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                h[a + start:a + end] = self.audio_patch_proj(all_audio_rows[aoff + start:aoff + end]).to(dtype)
            aoff += n
    return h


def is_installed():
    cls = minimax.MiniMaxH3Model
    return bool(getattr(getattr(cls, '_embed_and_pack', None), MARKER, False))


def install(force=False):
    '''Install the chunked method (the kit adapter asks with force=True); returns True when active. Installed, the method does the stock
    assembly itself unless the model's options ask for chunks. The original callable is saved for the unchunked path and uninstall.'''
    if not force:
        return False
    cls = minimax.MiniMaxH3Model
    current = getattr(cls, '_embed_and_pack', None)
    if not callable(current):
        raise H3EmbeddingChunkError('MiniMaxH3Model has no callable _embed_and_pack; the chunked embedding cannot apply')
    if getattr(current, MARKER, False):
        return True
    _STOCK[:] = [current]
    setattr(_chunked_embed_and_pack, MARKER, True)
    cls._embed_and_pack = _chunked_embed_and_pack
    _logger.info('[H3 Sampling Planner] embedding projection can run in row chunks (option %s)', OPTION)
    return True


def uninstall():
    '''Put the stock method back; returns True when it was installed.'''
    cls = minimax.MiniMaxH3Model
    if not is_installed() or not _STOCK:
        return False
    cls._embed_and_pack = _STOCK[0]
    _STOCK.clear()
    return True
