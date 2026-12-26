# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Grouped Kitchen INT8 attention, ordered host transfers and pinned buffer lifetime."""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import os
import sys

import torch

from . import upstream as up

HEAD_GROUPS_OPTION = 'h3_optimizations_head_groups'   # transformer option set by the sampling backend; the prefix is what upstream's prepare step copies to the live options
EXACT_HOST_BUFFER_ENV = 'H3_HG_EXACT_HOST_BUFFER'
_HOST_ATTENTION = {}
_EXACT_FALLBACK_WARNED = []
_REQUIRE_EXACT = []
_QKV_COLUMN_INDEX = {'q': 0, 'k': 1, 'v': 2}

# the projector whose try_project call is running (set by the adapter's try_project wrapper, read by the run_streamed_kitchen_qkv wrapper)
CURRENT_PROJECTOR = contextvars.ContextVar('h3_overlay_current_projector', default=None)


class HeadGroupError(RuntimeError):
    pass


FusedQKVError = HeadGroupError


def _stage(name):
    return up.mod('diagnostics').stage(name)


def _no_fused_residual(*_args):
    '''Decline the fused out-projection+residual kernel: NormalizedRows.write_attention_residual then runs the out projection and the same addcmul_
    the block's own gate-add runs, so the result is designed to equal the output-buffer path (confirmed only for the validated configurations) while the full-size buffer goes.'''
    return False


# --- the request

def head_groups_requested(transformer_options=None):
    '''The head-group count the kit node put in the model's transformer options (kept by every clone); 0 when there is none. No environment
    variable is read: an option that is not there means the stock path.'''
    options = transformer_options or {}
    if HEAD_GROUPS_OPTION in options:
        try:
            return int(options[HEAD_GROUPS_OPTION] or 0)
        except (TypeError, ValueError):
            return 0
    return 0


_head_groups_requested = head_groups_requested


def head_groups_for(module, fmt, use_streamed_q, projector, x, transformer_options=None):
    '''Group count for the head-grouped path, 0 when it is off. When it is requested and the block cannot honour it the request fails loudly: a
    silent fallback would report numbers for a path that never ran.'''
    requested = head_groups_requested(transformer_options)
    if requested <= 1:
        return 0
    describe_linear = up.mod('qkv.formats').describe_linear
    heads = int(module.heads)
    reasons = []
    if not use_streamed_q:
        reasons.append('streamed Q is not active')
    if not projector.stream_output:
        reasons.append('streamed output is not active')
    if projector.force_weights_bf16 or projector.fp8_projection:
        reasons.append('the QKV projection is forced to BF16/FP8')
    if not getattr(fmt, 'convrot_int8_256', False):
        reasons.append('QKV is not a ConvRot INT8 weight')
    if heads % requested:
        reasons.append('%d heads do not divide into %d groups' % (heads, requested))
    if not getattr(x, 'attention_residual_pending', False):
        reasons.append('the block did not offer the in-place residual')
    if not getattr(describe_linear(module.out_proj), 'convrot_int8_256', False):
        reasons.append('out_proj is not a ConvRot INT8 weight')
    if reasons:
        raise HeadGroupError('head groups (%d) requested but unavailable: %s' % (requested, '; '.join(reasons)))
    return requested


_head_groups_for = head_groups_for


# --- the pinned host buffer

def require_exact_host_buffer(required):
    '''While set (the sampling engine, for one sampler request), the host buffer is exact-size or the run stops.'''
    if required:
        _require_host_buffer_reusable()
    _REQUIRE_EXACT.clear()
    if required:
        _REQUIRE_EXACT.append(True)


def host_buffer_is_exact():
    return (not _HOST_ATTENTION.get('release_state')
            and _HOST_ATTENTION.get('registered_ptr') is not None and 'exact_flat' in _HOST_ATTENTION)


def _require_host_buffer_reusable():
    state = _HOST_ATTENTION.get('release_state')
    if state == 'unregister_uncertain':
        raise HeadGroupError('head-group host unregister outcome is uncertain; storage is retained and cannot be reused. Restart ComfyUI before generating again.')
    if state == 'sync_unknown':
        raise HeadGroupError('head-group host cleanup could not establish its producer stream; storage is retained and cannot be released or reused. Restart ComfyUI before generating again.')
    if state:
        raise HeadGroupError('head-group host cleanup has not completed; storage cannot be reused until release_head_group_host_buffer() succeeds.')


def defer_host_buffer_release(stream=None):
    '''An outer synchronization failed. Retain its known producer stream; an unknown target cannot be retried safely.'''
    if _HOST_ATTENTION and not _HOST_ATTENTION.get('release_state'):
        _HOST_ATTENTION['release_state'] = 'sync_unknown'
        if stream is not None:
            _HOST_ATTENTION['release_stream'] = stream
            _HOST_ATTENTION['release_state'] = 'sync_pending'


def _exact_host_mode():
    ''''auto' (default): exact-size page-locked storage, stock allocator if that is impossible;
    '1': exact-size storage or fail loudly; '0': stock allocator (power-of-two rounding).'''
    import os
    if _REQUIRE_EXACT:
        return '1'
    value = (os.environ.get(EXACT_HOST_BUFFER_ENV) or 'auto').strip().lower()
    return value if value in ('0', '1') else 'auto'


def _register_exact_storage(nbytes):
    '''A uint8 page-locked tensor of exactly `nbytes`, or (None, reason).

    `torch.empty(..., pin_memory=True)` goes through PyTorch's caching host allocator, which rounds the request up to a power of two (a 5.26 GiB buffer
    becomes 8 GiB, all of it resident). An ordinary allocation registered with cudaHostRegister keeps the exact size; the values written into it are
    unchanged.'''
    try:
        flat = torch.empty(nbytes, dtype=torch.uint8, device='cpu')
        status = torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), nbytes, 1)
    except Exception as error:  # noqa: BLE001 - no CUDA runtime binding, no device, ...
        return None, repr(error)
    if status != 0:
        return None, 'cudaHostRegister status %s' % (status,)
    return flat, None


def _clear_host_attention():
    state = _HOST_ATTENTION.get('release_state')
    if state in ('unregister_uncertain', 'sync_unknown'):
        # An exception or error status may describe an earlier asynchronous
        # failure. It does not prove that unregister itself did nothing.
        # Retain storage; never blindly unregister the same address again.
        _require_host_buffer_reusable()
    if state == 'unregistered':
        _HOST_ATTENTION.clear()
        return
    ptr = _HOST_ATTENTION.get('registered_ptr')
    if ptr is not None or state == 'sync_pending':
        if state == 'sync_pending':
            stream = _HOST_ATTENTION.get('release_stream')
        else:
            # Capture once, before the first synchronization. A retry may run
            # with a different current stream/device, which proves nothing
            # about copies queued by this buffer's original producer.
            _HOST_ATTENTION['release_state'] = 'sync_unknown'
            stream = torch.cuda.current_stream()
        if stream is None:
            _HOST_ATTENTION['release_state'] = 'sync_unknown'
            _require_host_buffer_reusable()
        _HOST_ATTENTION['release_stream'] = stream
        _HOST_ATTENTION['release_state'] = 'sync_pending'
        # Retain the stream, pointer and backing storage when this fails.
        stream.synchronize()
    if ptr is not None:
        runtime = torch.cuda.cudart()
        unregister, success = runtime.cudaHostUnregister, runtime.cudaError.success
        _HOST_ATTENTION['release_state'] = 'unregister_uncertain'
        status = unregister(ptr)
        # PyTorch's cudart binding returns cudaError_t; absence of a Python
        # exception is not a successful CUDA unregister acknowledgement.
        if status != success:
            raise HeadGroupError('cudaHostUnregister returned %s; storage is retained because the unregister outcome is uncertain. Restart ComfyUI before generating again.' % (status,))
        _HOST_ATTENTION['release_state'] = 'unregistered'
    _HOST_ATTENTION.clear()


def _host_attention_buffer(groups, rows, width, dtype):
    '''One pinned [groups, rows, width] buffer, reused by every block of a run. The exact-size storage only ever grows: a call with fewer rows gets a
    prefix view of it instead of a reallocation, so alternating shapes never thrash.'''
    _require_host_buffer_reusable()
    shape = (int(groups), int(rows), int(width))
    mode = _exact_host_mode()
    use_exact = mode != '0' and not (mode == 'auto' and _EXACT_FALLBACK_WARNED)
    buffer = _HOST_ATTENTION.get('buffer')
    # Most blocks reuse the same rows and dtype. Reuse the existing view too;
    # a policy change must still take the original allocation/registration path.
    if buffer is not None and tuple(buffer.shape) == shape and buffer.dtype == dtype:
        if use_exact == ('exact_flat' in _HOST_ATTENTION):
            return buffer
    nbytes = shape[0] * shape[1] * shape[2] * torch.empty((), dtype=dtype).element_size()
    if use_exact:  # a failed auto attempt is not retried
        flat = _HOST_ATTENTION.get('exact_flat')
        if flat is None or flat.numel() < nbytes:
            _clear_host_attention()
            flat, reason = _register_exact_storage(nbytes)
            if flat is not None:
                _HOST_ATTENTION['exact_flat'] = flat
                _HOST_ATTENTION['registered_ptr'] = flat.data_ptr()
            elif mode == '1':
                raise HeadGroupError('exact-size page-locked host storage is required but unavailable (%s) for %.2f GiB' % (reason, nbytes / 2 ** 30))
            elif not _EXACT_FALLBACK_WARNED:
                _EXACT_FALLBACK_WARNED.append(reason)
                logging.warning('H3 head-group host buffer: exact-size page-locked storage unavailable (%s); using the stock pinned allocator.', reason)
        if flat is not None:
            buffer = flat[:nbytes].view(dtype).view(shape)
            _HOST_ATTENTION['buffer'] = buffer
            return buffer
    buffer = _HOST_ATTENTION.get('buffer')
    if buffer is None or tuple(buffer.shape) != shape or buffer.dtype != dtype or 'exact_flat' in _HOST_ATTENTION:
        _clear_host_attention()
        buffer = torch.empty(shape, dtype=dtype, device='cpu', pin_memory=True)
        _HOST_ATTENTION['buffer'] = buffer
    return buffer


def release_head_group_host_buffer():
    _clear_host_attention()


# --- head-group projection (group of heads of one block, rows [start, end))

def _group_columns(module, which, h0, h1):
    head_dim = int(module.head_dim)
    inner = int(module.heads) * head_dim
    base = _QKV_COLUMN_INDEX[which] * inner
    return base + h0 * head_dim, base + h1 * head_dim


def _rope_for_rows(freqs, begin, finish):
    return None if freqs is None else freqs[:, begin:finish]


def _project_group_columns(held, x, start, end, columns, carrier):
    '''Keep the original column, row-slice and projection call order.'''
    outputs = []
    for a, b in columns:
        outputs.append(
            held.binding.linear_range(x[start:end], a, b)
            if carrier is None
            else held.binding.linear_range_prequantized(*carrier, a, b, x.dtype)
        )
    return outputs


def _group_linear(held, x, start, end, columns):
    '''Project rows [start, end) onto the given output column ranges (one carrier).'''
    carrier = held._carrier(x, start, end)
    return _project_group_columns(held, x, start, end, columns, carrier)


def finish_qk(held, projected, rope, norm, group_heads):
    '''RMSNorm + split-half RoPE of the projected Q or K rows of `group_heads` heads, in the fused Comfy Kitchen kernel the stock H3 attention uses
    (ck.rms_rope_split_half_). The kernel handles a (Q, K) pair, so the unused slot gets a zero partner of the same shape; rows are independent, so
    the used slot equals the stock result for the same rows.'''
    import comfy.model_management
    import comfy.quant_ops
    attention = held.attention
    seq = int(projected.shape[0])
    projected = projected.view(1, seq, group_heads, attention.head_dim)
    if rope is None:
        return norm(projected[0])
    scale = comfy.model_management.cast_to(norm.weight, device=projected.device)
    rot_dim = int(rope.shape[-3]) * 2
    partner = torch.zeros_like(projected, memory_format=torch.contiguous_format)
    if norm is attention.k_norm:
        comfy.quant_ops.ck.rms_rope_split_half_(partner, projected, rope, scale, scale, epsilon=norm.eps, rot_dim=rot_dim)
    else:
        comfy.quant_ops.ck.rms_rope_split_half_(projected, partner, rope, scale, scale, epsilon=norm.eps, rot_dim=rot_dim)
    del partner
    return projected[0]


_finish_group_qk = finish_qk


def _group_kv(held, module, x, rope_freqs, start, end, h0, h1):
    rope = _rope_for_rows(rope_freqs, start, end)
    group_heads = h1 - h0
    with _stage('qkv_linear'):
        k, v = _group_linear(held, x, start, end, (_group_columns(module, 'k', h0, h1), _group_columns(module, 'v', h0, h1)))
    with _stage('qk_norm_rope'):
        k = finish_qk(held, k, rope, held.attention.k_norm, group_heads)
    v = v.view(end - start, group_heads, held.attention.head_dim)
    return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)


def _restore_host_rows(host, start, stop, device, groups):
    """Restore each contiguous group in column order."""
    pieces = [host[group, start:stop].to(device, non_blocking=True) for group in range(groups)]
    return pieces[0] if groups == 1 else torch.cat(pieces, dim=1)


def _group_v(held, module, x, start, end, h0, h1):
    with _stage('qkv_linear'):
        (v,) = _group_linear(held, x, start, end, (_group_columns(module, 'v', h0, h1),))
    v = v.view(end - start, h1 - h0, held.attention.head_dim)
    return v.transpose(0, 1).unsqueeze(0)


def _group_q(held, module, x, rope_freqs, start, end, h0, h1):
    rope = _rope_for_rows(rope_freqs, start, end)
    with _stage('qkv_linear'):
        (q,) = _group_linear(held, x, start, end, (_group_columns(module, 'q', h0, h1),))
    with _stage('qk_norm_rope'):
        q = finish_qk(held, q, rope, held.attention.q_norm, h1 - h0)
    return q.transpose(0, 1).unsqueeze(0)


# --- the prepared QKV of a head-grouped block (built once, on first use, so that importing this module needs no upstream)

_PREPARED = []


def prepared_class():
    '''PreparedHeadGroupedKitchenQKV: the upstream PreparedStreamedKitchenQKV with the group fields. QKV for one block, produced and consumed one head
    group at a time: no carrier exists yet; execute_head_grouped builds the K/V carrier of one group, runs that group's Q slabs against it and parks the
    attention rows in `host_buffer` ([groups, rows, group_heads * head_dim], pinned). The out projection then runs once per Q slab over the rows of
    all groups, in the original column order, and adds the result to the block residual in place.'''
    if not _PREPARED:
        base = up.mod('kitchen_qkv').PreparedStreamedKitchenQKV
        default_chunk_rows = up.mod('kitchen_qkv').CHUNK_ROWS
        default_v_mode = up.mod('kitchen_qkv').V_MODE_RETAIN

        @dataclasses.dataclass
        class PreparedHeadGroupedKitchenQKV(base):
            groups: int = 0
            group_heads: int = 0
            chunk_rows: int = default_chunk_rows
            v_mode: str = default_v_mode
            strided_qk_input: bool = False
            spec_kwargs: dict | None = None
            host_buffer: torch.Tensor | None = None

            def release(self):
                super().release()
                self.spec_kwargs = None
                self.host_buffer = None

        _PREPARED.append(PreparedHeadGroupedKitchenQKV)
    return _PREPARED[0]


def is_prepared(obj):
    return bool(_PREPARED) and isinstance(obj, _PREPARED[0])


def prepare_head_grouped(projector, kitchen, module, x, rope_freqs, groups):
    '''The head-grouped QKV of one block (no carrier yet). `projector` is the ChunkedKitchenQKVProjector whose try_project call is running.'''
    kq = up.mod('kitchen_qkv')
    heads = int(module.heads)
    head_dim = int(module.head_dim)
    group_heads = heads // groups
    spec_kwargs = {}
    if projector.kv_tile is not None:
        spec_kwargs['cta_k'] = kq.carrier_kv_tile(projector.kv_tile)
    try:
        spec = kitchen.int8_attention_producer_spec(
            (1, group_heads, 1, head_dim), (1, group_heads, int(x.shape[0]), head_dim), dtype=x.dtype, device=x.device, **spec_kwargs)
    except kitchen.Int8AttentionProducerUnavailableError as error:
        raise HeadGroupError('head-group producer spec is unavailable: %s' % error)
    if getattr(spec, 'abi_version', None) != kq.PRODUCER_ABI_VERSION or projector.chunk_rows % int(spec.sequence_alignment):
        raise HeadGroupError('head-group producer spec has an unsupported ABI or alignment')
    projection_mode = kq.PROJECTION_NATIVE
    if projector.convrot_int8_projection:
        projection_mode = kq.PROJECTION_FORCE_INT8
    with _stage('qkv_producer_total'):
        record = STOCK_KITCHEN_RECORD.get()
        mode = (record or {}).get('mode', 'host')
        host_buffer = None
        if mode == 'host':
            host_buffer = _host_attention_buffer(groups, int(x.shape[0]), group_heads * head_dim, x.dtype)
        elif mode not in ('stock', 'rows_gpu'):
            raise HeadGroupError('Unknown Kitchen storage mode')
        if record is not None:
            record['host_buffer_bytes'] = host_buffer.numel() * host_buffer.element_size() if host_buffer is not None else 0
        return prepared_class()(
            module=module, x=x, rope_freqs=rope_freqs, carrier=None, projection_mode=projection_mode, output_buffer=x, groups=groups,
            group_heads=group_heads, chunk_rows=projector.chunk_rows, v_mode=projector.v_mode, strided_qk_input=projector.strided_qk_input,
            spec_kwargs=spec_kwargs, host_buffer=host_buffer)


ADAPTER_OWNER_ATTR = '_h3_overlay_adapter'      # the marker adapters.py puts on every wrapper (adapters.OWNER)
LENDER_ADAPTER = 'create_held_qkv'

# the QKV view the create_held_qkv wrapper hands to the stock run_streamed_kitchen_qkv instead of a new acquisition (set only by _build_group_carrier)
BORROWED_HELD = contextvars.ContextVar('h3_overlay_borrowed_held', default=None)


class GroupModuleView:
    '''The attention module as the producer of one head group sees it: `heads` is the group's head count, every other attribute is the real module's.'''

    def __init__(self, module, h0, h1):
        self._module = module
        self.h0 = int(h0)
        self.h1 = int(h1)
        self.heads = self.h1 - self.h0

    def __getattr__(self, name):         # only reached when the normal lookup fails
        if name == '_module':
            raise AttributeError(name)
        return getattr(self._module, name)


class BorrowedGroupQKV:
    '''A held QKV of one head group, borrowed from the block's single acquisition (execute_head_grouped holds `held` across every group).

    It is what the stock `run_streamed_kitchen_qkv` receives from `create_held_qkv`: entering and leaving it acquires and releases nothing, and the
    projections compute the columns of heads [h0, h1) only, through the same helpers the step-1 cuDNN path uses (_group_kv / _group_v). `heads` of its
    `attention` is the group's.'''

    def __init__(self, held, module, h0, h1, projection_mode):
        self.held = held
        self.real_module = module
        self.h0, self.h1 = int(h0), int(h1)
        self.attention = GroupModuleView(module, h0, h1)
        self.projection_mode = projection_mode
        self.lent = self.entered = self.exited = 0

    def lend(self, module, sample, projection_mode):
        '''Called by the create_held_qkv wrapper in place of an acquisition: the stock function must be asking for this group's module, once.'''
        del sample
        if module is not self.attention:
            raise HeadGroupError('the stock producer asked for the QKV of a module other than the head group it was handed')
        if projection_mode != self.projection_mode:
            raise HeadGroupError('the stock producer asked for projection mode %r, the block holds %r' % (projection_mode, self.projection_mode))
        if self.lent:
            raise HeadGroupError('the stock producer asked for the held QKV of one head group twice')
        self.lent += 1
        return self

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited += 1
        return False

    def project_rows(self, x, rope_freqs, rows):
        '''The anchor rows: Q, K, V of all heads are projected as the stock call does; the group's K (contiguous) is all that is returned.'''
        _q, k_all, _v = self.held.project_rows(x, rope_freqs, rows)
        k = k_all[:, self.h0:self.h1].contiguous()
        del _q, k_all, _v
        return None, k, None

    def project_kv_hnd(self, x, rope_freqs, start, end):
        return _group_kv(self.held, self.real_module, x, rope_freqs, start, end, self.h0, self.h1)

    def project_v_hnd(self, x, rope_freqs, start, end):
        del rope_freqs
        return _group_v(self.held, self.real_module, x, start, end, self.h0, self.h1)

    def check_complete(self):
        if (self.lent, self.entered, self.exited) != (1, 1, 1):
            raise HeadGroupError('the stock producer did not use the borrowed QKV exactly once (lent %d, entered %d, left %d)' % (self.lent, self.entered, self.exited))


def lender_installed():
    return getattr(up.mod('kitchen_qkv').create_held_qkv, ADAPTER_OWNER_ATTR, None) == LENDER_ADAPTER


def _build_group_carrier(kitchen, held, module, x, rope_freqs, prepared, h0, h1):
    '''The K/V carrier of the heads [h0, h1) only, made by the stock `run_streamed_kitchen_qkv` itself: it is called with the group's module view and
    the group's producer spec, and its `create_held_qkv` (adapters.py, create_held_qkv wrapper) hands it the block's already-held QKV as a group view
    instead of acquiring the weight again. The producer sequence (anchor, K chunks, V retain or two-pass, finalize) is the stock one.'''
    kq = up.mod('kitchen_qkv')
    group_heads = h1 - h0
    head_dim = int(module.head_dim)
    sequence = int(x.shape[0])
    spec = kitchen.int8_attention_producer_spec(
        (1, group_heads, 1, head_dim), (1, group_heads, sequence, head_dim), dtype=x.dtype, device=x.device, **(prepared.spec_kwargs or {}))
    if kq.resolve_kitchen(x.device) is not kitchen:
        raise HeadGroupError('the stock producer would resolve a different Kitchen module than the one that consumes the carrier')
    if not lender_installed():
        raise HeadGroupError('the create_held_qkv adapter is not installed: the stock producer would acquire the QKV weight again for the head group')
    if BORROWED_HELD.get() is not None:
        raise HeadGroupError('a head-group carrier is already being built')
    view = BorrowedGroupQKV(held, module, h0, h1, prepared.projection_mode)
    token = BORROWED_HELD.set(view)
    try:
        group_prepared = kq.run_streamed_kitchen_qkv(
            view.attention, x, rope_freqs, layer_index=None, transformer_options={}, spec=spec, chunk_rows=int(prepared.chunk_rows),
            projection_mode=prepared.projection_mode, strided_qk_input=prepared.strided_qk_input, v_mode=prepared.v_mode)
    finally:
        BORROWED_HELD.reset(token)
    view.check_complete()
    carrier = group_prepared.carrier
    group_prepared.release()
    return carrier


STOCK_KITCHEN_RECORD = contextvars.ContextVar('h3_stock_kitchen_consumer', default=None)


def _stock_attention(carrier, record):
    """Borrow the packed tensors. The bundled consumer can round differently on identical inputs."""
    from comfy_kitchen import sage_attention as ck
    if getattr(carrier, 'attn_mask', None) is not None:
        raise HeadGroupError('Grouped Kitchen attention requires a dense unmasked carrier')
    q = ck.PrequantizedInt8Attention(
        q=carrier.q, k=carrier.k, v=carrier.v,
        q_scale=carrier.q_scale, k_scale=carrier.k_scale, v_scale=carrier.v_scale,
        original_head_dim=carrier.original_head_dim, input_dtype=carrier.input_dtype,
        attention_scale=carrier.attention_scale, cta_k=carrier.cta_k, attn_mask=None)
    raw = ck.int8_attention_from_prequantized(q)
    if tuple(raw.shape) != (*q.q.shape[:3], q.original_head_dim):
        raise HeadGroupError('unexpected stock Kitchen attention output shape')
    record['calls'] += 1
    return raw


def _dense_attention(module, x, rope, residual, record):
    """Run the installed MiniMax attention on all heads, inside the existing residual owner."""
    from comfy.ldm.minimax.model import Attention
    from comfy.ldm.modules.attention import attention_comfy_kitchen_int8
    consumer = getattr(attention_comfy_kitchen_int8, 'container_function', None)
    if not callable(consumer):
        raise HeadGroupError('This ComfyUI build has no Kitchen container consumer')

    def kitchen_only(*args, **kwargs):
        raise HeadGroupError('Expected MiniMax attention tensor containers')

    def consume(*args, **kwargs):
        result = consumer(*args, **kwargs)
        record['calls'] += 1
        return result

    kitchen_only.container_function = consume
    start_calls = record['calls']
    length = int(x.shape[0])
    projected = Attention.forward(module, x[:length], rope_freqs=rope,
                                  transformer_options={'optimized_attention_override': kitchen_only})
    if record['calls'] != start_calls + 1:
        raise HeadGroupError('Dense Kitchen dispatch was not confirmed')
    residual.write_attention_residual(projected, 0, length, lambda y: y, _no_fused_residual)
    return residual.finish_attention_residual()


def _drain_host_copies(stream, stage, primary):
    """Keep the original stream and staging storage alive if cleanup has to retry."""
    try:
        stream.synchronize()
    except BaseException as error:
        defer_host_buffer_release(stream)
        _HOST_ATTENTION['pending_stage'] = stage
        if primary is None:
            raise
        logging.error('Kitchen host transfer cleanup failed after %s', type(primary).__name__, exc_info=True)


def execute_head_grouped(backend, kitchen, module, prepared, output_layout):
    '''The head-grouped attention of one block on the Kitchen INT8 path: per group a K/V carrier, the Q slabs against it, the rows parked in the host
    buffer; then every Q slab through the out projection into the block residual in place. `backend` is the ChunkedKitchenAttentionBackend.'''
    kq = up.mod('kitchen_qkv')
    residual_source = prepared.output_buffer
    if not getattr(residual_source, 'attention_residual_pending', False):
        raise HeadGroupError('head-grouped attention needs the in-place residual')
    x = prepared.x
    rope_freqs = prepared.rope_freqs
    sequence = int(x.shape[0])
    groups = int(prepared.groups)
    group_heads = int(prepared.group_heads)
    head_dim = int(module.head_dim)
    record = STOCK_KITCHEN_RECORD.get()
    mode = (record or {}).get('mode', 'host')
    if mode == 'stock':
        return _dense_attention(module, x, rope_freqs, residual_source, record)
    host = prepared.host_buffer
    gpu = None
    if mode == 'rows_gpu':
        gpu = torch.empty((sequence, groups * group_heads * head_dim), dtype=x.dtype, device=x.device)
        record['gpu_buffer_bytes'] = gpu.numel() * gpu.element_size()
    rows_per_slab = backend.query_chunk_rows
    # Keep the original K/V layout and projection slabs. Halving Q leaves room
    # for one in-flight copy while the next attention result is computed.
    overlap = (mode == 'host' and record is not None and host is not None
               and rows_per_slab == 4096 and (groups, group_heads, head_dim) == (2, 28, 128)
               and x.device.type == 'cuda' and x.dtype == torch.bfloat16 and host.is_pinned())
    q_rows = rows_per_slab // 2 if overlap else rows_per_slab
    if record is not None and mode == 'host':
        record.update(overlap_host_copy=overlap, query_rows=q_rows, restore_rows=rows_per_slab)
    if overlap:
        compute = torch.cuda.current_stream(x.device)
        dma = torch.cuda.Stream(device=x.device)
        ready, done = torch.cuda.Event(), torch.cuda.Event()
        stage = None
    # Share the QKV weight across head groups in this block. Reacquiring it
    # per group would repeat LoRA dequantization, addition and requantization.
    held = kq.create_held_qkv(prepared.module, x[:1], prepared.projection_mode)
    held.__enter__()
    try:
        if not isinstance(held, up.mod('qkv.int8').HeldConvRotINT8QKV):
            raise HeadGroupError('head-grouped attention needs a ConvRot INT8 QKV binding')
        for group in range(groups):
            h0, h1 = group * group_heads, (group + 1) * group_heads
            with _stage('hg_group_carrier'):
                carrier = _build_group_carrier(kitchen, held, prepared.module, x, rope_freqs, prepared, h0, h1)
            for start in range(0, sequence, q_rows):
                stop = min(start + q_rows, sequence)
                q = _group_q(held, prepared.module, x, rope_freqs, start, stop, h0, h1)
                chunk_carrier = kq._quantize_q_chunk(kitchen, carrier, q)
                if overlap:
                    del q
                with _stage('hg_group_attention'):
                    if record is None:
                        raw = kitchen.int8_attention_from_prequantized(chunk_carrier, output_layout=output_layout)
                    else:
                        raw = _stock_attention(chunk_carrier, record)
                if overlap:
                    del chunk_carrier
                    if stage is None:
                        stage = torch.empty((stop - start, group_heads, head_dim), device=x.device, dtype=x.dtype)
                    else:
                        # Wait only at reuse, so the preceding Q and attention can overlap DMA.
                        compute.wait_event(done)
                    view = stage[:stop - start]
                    view.copy_(raw[0].transpose(0, 1))
                    flat = view.view(stop - start, -1)
                    with _stage('hg_d2h'):
                        ready.record(compute)
                        with torch.cuda.stream(dma):
                            dma.wait_event(ready)
                            host[group, start:stop].copy_(flat, non_blocking=True)
                            done.record(dma)
                    del raw, flat, view
                    continue
                flat = raw.transpose(1, 2).reshape(raw.shape[0], raw.shape[2], group_heads * head_dim).squeeze(0)
                if gpu is not None:
                    gpu[start:stop, h0 * head_dim:h1 * head_dim].copy_(flat)
                else:
                    with _stage('hg_d2h'):
                        host[group, start:stop].copy_(flat, non_blocking=True)
                del q, chunk_carrier, raw, flat
            if overlap and stage is not None:
                compute.wait_event(done)
                stage = None
            del carrier
    finally:
        try:
            if overlap:
                _drain_host_copies(dma, stage, sys.exc_info()[1])
        finally:
            held.__exit__(None, None, None)
    # Reassemble each output slab in projection order, copying from host only for offload.
    restore_rows = _restore_host_rows
    for start in range(0, sequence, rows_per_slab):
        stop = min(start + rows_per_slab, sequence)
        if gpu is not None:
            rows = gpu[start:stop]
        else:
            with _stage('hg_h2d'):
                rows = restore_rows(host, start, stop, x.device, groups)
        with _stage('attention_out'):
            residual_source.write_attention_residual(rows, start, stop, module.out_proj, _no_fused_residual)
        del rows
    result = residual_source.finish_attention_residual()
    return result
