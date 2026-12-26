# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Validated sampling, low-memory patches and request-scoped cleanup."""

from dataclasses import asdict, dataclass
import json
import logging
import os
import threading
import time

import torch

import comfy.patcher_extension
from comfy_api.latest import io, ui

from . import adapters
from . import final_layer_pinned as pinned_final_layer
from . import final_layer_pregate
from . import head_group
from . import sampling_profile
from . import text_vision_boundary
from . import token_refiner_kitchen
from . import upstream
from . import vram_headroom
from . import vram_plan as whole_plan
from . import vram_planner_node
from .adapters import EXACT_MLP_OPTION

# upstream pieces, resolved when used (importing the kit needs neither upstream nor a GPU)
memory_patch = upstream.lazy('memory.patch')
memory_config = upstream.lazy('memory.config')


def get_h3_blocks(patcher):
    return upstream.mod('model').get_h3_blocks(patcher)


def resolve_layout(*args, **kwargs):
    return upstream.mod('runtime.layout').resolve_layout(*args, **kwargs)


WRAPPER_KEY = 'h3_optimizations_sampling_engine'
LOG_PREFIX = '[H3 Sampling Planner]'
CHUNK_ROWS = 4096
MIB = 1 << 20
GIB = 1 << 30
ROUTE_ALL_KITCHEN = whole_plan.ROUTE_ALL_KITCHEN
ROUTES = (ROUTE_ALL_KITCHEN,)
GROUP_OPTIONS = ('auto', '4', '8')
NOCOPY_OPTIONS = ('auto', 'on', 'off')
KITCHEN_GROUP_OPTIONS = ('2', 'off')             # 2 is the only count the pure-identical runs used
EMBED_CHUNK_ROWS_DEFAULT = 16384
FINAL_LAYER_OPTIONS = ('pinned',)
DEBUG_MANIFEST_ENV = 'H3_PLANNER_DEBUG_MANIFEST'      # 1: write the run record (h3_planner_manifest_*.json) into the output folder and log it whole; off by default

class SamplingEngineError(RuntimeError):
    pass


_CAL = whole_plan.load_calibration()


@dataclass(frozen=True)
class SamplingPolicy:
    groups: str = 'auto'
    nocopy: str = 'auto'
    final_layer: str = 'pinned'            # the default; the video head in 4096-row chunks with the cuBLASLt algorithm of the whole call, after a self test of this size
    exact_mlp: bool = True                 # every block's MLP runs without the fused norm-quantize producer (the configuration the pure-identical runs were made in)
    release_cache: bool = True             # torch.cuda.empty_cache() once, before the first cuDNN attention of the request: the temporaries of the input assembly sit in segments of their own (up to 1.2 GB at 2K) that the head-group tensors cannot reuse
    kitchen_head_groups: int = 2           # head groups of the Kitchen path at step 2 onward (the pure-identical runs used 2); 0 = off. Set as a model option, not by H3_HEAD_GROUPS
    step_boundary_release: bool = True     # after steps 2 .. N-1, synchronize and give the allocator's unused cache back once (no tensor, no value changes)
    embed_chunk_rows: int = 16384          # rows per chunk of the embedding patch projection (designed to preserve the stock assembly output; the runs used 16384); 0 = the stock assembly
    route: str = ROUTE_ALL_KITCHEN
    vram_profile: str = 'interactive'      # interactive (the user headroom below) / dedicated (0) / custom (the planner's user_headroom_mib)
    user_headroom_mib: int = _CAL['profiles']['interactive']['user_headroom_mib']   # what the generation leaves free for the OS, the screen and light work (2,048 for interactive)
    estimation_margin_mib: int = _CAL['estimation_margin_mib']                      # the estimation margin, fixed at 512 MiB; always recorded in the manifest, not a UI setting

# The legacy reference envelope records image and guide-clip measurements up to
# 271,180 total rows. A silent reference video can also pack as ref_img, so inspect
# the payload kind and check each axis separately. The shared Ref2VA pack uses
# this envelope for diagnostics only.
R2V_FL2VA_COND_ROWS = 7200        # the cond rows of FL2VA at 2K (2 latent frames): up to this, the keyframe term is the one calibrated on FL2VA
R2V_REF_KINDS = ('image',)        # the payload kinds measured; video, video_audio and audio are not
R2V_MAX_REF_SEGMENTS = 2
R2V_MAX_REF_SEGMENT_ROWS = 7360   # one reference at the 'max' size
R2V_MAX_REF_IMG_ROWS = 14720      # two references at the 'max' size (2 x 7,360 rows)
R2V_MAX_COND_ROWS = 133200        # the guide clip of 2K 124f (37 x 3,600 rows); the largest guide measured
R2V_MAX_ROWS = 271180             # 2K 124f, a 124f guide clip and two references
# The original total includes an unknown number of conditioning tokens. Keep it for the
# legacy reference check only. It cannot be used as a structural-row limit for FL2VA.
R2V_MAX_ROWS_STATUS = 'LEGACY_UNCONVERTED / OUTSIDE_CURRENT_SCOPE'


def r2v_envelope(reference_ranges, rows, payload_refs=None):
    '''Whether a request with reference images or a guide clip is inside the measured envelope of the VRAM gate. Returns the record for the manifest.
    payload_refs: minimax_payload['refs'] (the reference blocks in request order, each with its 'kind').'''
    refs = [r for r in reference_ranges if r[0] == 'ref_img']
    sizes = [int(r[2]) - int(r[1]) for r in refs]
    ref_rows = sum(sizes)
    cond_rows = sum(int(r[2]) - int(r[1]) for r in reference_ranges if r[0] == 'cond')
    kinds = [(b.get('kind') if isinstance(b, dict) else None) for b in (payload_refs or [])]
    applies = bool(refs) or bool(kinds) or cond_rows > R2V_FL2VA_COND_ROWS
    outside = []
    if applies:
        other = [k for k in kinds if k not in R2V_REF_KINDS]
        if other:
            outside.append('reference kind(s) %s (measured: %s only)' % (other, ', '.join(R2V_REF_KINDS)))
        if len(refs) > R2V_MAX_REF_SEGMENTS:
            outside.append('%d reference segments (measured: %d at most)' % (len(refs), R2V_MAX_REF_SEGMENTS))
        if sizes and max(sizes) > R2V_MAX_REF_SEGMENT_ROWS:
            outside.append('a reference of %d rows (measured: %d at most each)' % (max(sizes), R2V_MAX_REF_SEGMENT_ROWS))
        if ref_rows > R2V_MAX_REF_IMG_ROWS:
            outside.append('%d reference rows (measured: %d at most)' % (ref_rows, R2V_MAX_REF_IMG_ROWS))
        if cond_rows > R2V_MAX_COND_ROWS:
            outside.append('%d guide / keyframe rows (measured: %d at most)' % (cond_rows, R2V_MAX_COND_ROWS))
        if int(rows) > R2V_MAX_ROWS:
            outside.append('%d rows (measured with references or a guide clip: %d at most)' % (int(rows), R2V_MAX_ROWS))
    return {'applies': applies, 'inside': not outside, 'outside': outside, 'ref_kinds': kinds, 'ref_segments': len(refs), 'ref_segment_rows': sizes,
            'cond_rows': cond_rows, 'ref_img_rows': ref_rows,
            'limits': {'ref_kinds': list(R2V_REF_KINDS), 'ref_segments': R2V_MAX_REF_SEGMENTS, 'ref_segment_rows': R2V_MAX_REF_SEGMENT_ROWS,
                       'ref_img_rows': R2V_MAX_REF_IMG_ROWS, 'cond_rows': R2V_MAX_COND_ROWS, 'rows': R2V_MAX_ROWS, 'rows_status': R2V_MAX_ROWS_STATUS, 'fl2va_cond_rows': R2V_FL2VA_COND_ROWS}}


def required_ram_bytes(host_bytes):
    '''Available RAM to ask for: the measured drop was 10.7-11.8 GB at 1376 (host 1.5 GiB) and 20.4 GB at 2K
    (host 5.2 GiB), so a base of 10 GiB, 2.5 x the host buffer and 2 GiB of margin.'''
    return 10 * GIB + int(2.5 * host_bytes) + 2 * GIB


def _available_ram():
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def _device_name():
    try:
        return torch.cuda.get_device_name()
    except Exception:  # noqa: BLE001 - the name only decides which constants apply; unreadable counts as another GPU
        return None


BACKEND_VERIFIED = 'nvidia_cuda'   # the one backend this node has run on (NVIDIA, CUDA); ROCm, MPS, XPU and CPU are not verified


def _backend():
    '''The backend ComfyUI runs on as the package detects it (nvidia_cuda, rocm, mps, xpu, cpu, ...), or 'unknown'.'''
    try:
        return upstream.mod('environment').RuntimeEnvironment.detect().backend
    except Exception:  # noqa: BLE001 - a backend that cannot be read counts as not verified
        return 'unknown'


def _require_verified_backend(manifest=None):
    '''Stop on any backend but the verified one, instead of guessing: the step-1 path, its VRAM figures and the output
    identity with the pure run were measured on NVIDIA CUDA only. The other H3 optimizations are not touched by this.'''
    backend = _backend()
    if manifest is not None:
        manifest.update({'backend': backend, 'backend_verified': backend == BACKEND_VERIFIED})
    if backend != BACKEND_VERIFIED:
        raise SamplingEngineError(
            '%s sampling engine: the backend is %s; this node has run only on NVIDIA CUDA (not on ROCm, MPS, XPU or CPU), '
            'so it stops instead of guessing. The other H3 optimizations are not affected' % (LOG_PREFIX, backend))
    return backend


def _memory_patches(patcher):
    '''{object-patch key: signature} of the H3 memory patches (bounded MLP) the patcher holds for the blocks.'''
    found = {}
    for key, forward in (getattr(patcher, 'object_patches', None) or {}).items():
        if getattr(forward, memory_patch.OWNER_MARKER, False) and str(key).startswith(memory_patch.BLOCKS_ATTR + '.'):
            found[str(key)] = tuple(getattr(forward, memory_patch.SIGNATURE_MARKER))
    return found


def make_mlp_exact(patcher):
    '''Disable fused norm-quantization to preserve the reference MLP calculation.

    H3-Optimizations rebuilds block patches when the model is cloned. Store the
    choice in EXACT_MLP_OPTION so clones also use the unfused path. Reinstall
    the current patches using their existing signatures and return the new
    signatures. Reject missing patches or inconsistent block settings.
    '''
    found = _memory_patches(patcher)
    blocks = get_h3_blocks(patcher)
    if not found or len(found) != len(blocks):
        raise SamplingEngineError(
            '%s sampling engine: exact_mlp needs the H3 Memory Optimization patch on all %d blocks before this node (found %d); '
            'set exact_mlp to false to use the node without it' % (LOG_PREFIX, len(blocks), len(found)))
    signatures = set(found.values())
    if len(signatures) != 1 or len(next(iter(signatures))) != 6:
        raise SamplingEngineError('%s sampling engine: the block memory patches are not of one setting: %s' % (LOG_PREFIX, sorted(map(str, signatures))))
    options = patcher.model_options['transformer_options'] = dict(patcher.model_options.get('transformer_options', {}))
    options[EXACT_MLP_OPTION] = True
    signature = next(iter(signatures))
    if signature[5] is not False:
        mode, chunk_rows, alignment, strict, held = signature[:5]
        memory_patch.install(patcher, memory_config.ActivationMemoryConfig(mode=mode, chunk_rows=chunk_rows, alignment=alignment, strict=strict,
                                                             prefer_held_weights=held, fused_norm_quantize=False))
        found = _memory_patches(patcher)
    if len(found) != len(blocks) or any(len(s) != 6 or s[5] is not False for s in found.values()):
        raise SamplingEngineError('%s sampling engine: exact_mlp could not turn the fused norm-quantize producer off on all %d blocks' % (LOG_PREFIX, len(blocks)))
    return found


ROUTE_DESCRIPTIONS = {ROUTE_ALL_KITCHEN: 'Kitchen base with planned attention backend'}


class _Request:
    def __init__(self, serial, policy):
        self.serial = serial
        self.policy = policy
        self.stream = torch.cuda.current_stream()
        self.started = time.time()
        self.first_calls = 0
        self.later_calls = 0
        self.cudnn_calls = 0
        self.final_stats = None
        self.mlp_routes = {'fused_producer_calls': 0, 'gated_calls': 0}
        self.step = 0
        self.total_steps = 0
        self.headroom = None       # the vram_headroom.Recorder of THIS run (warning and record only; set after the head-group choice)
        self.manifest = {'request': serial, 'policy': asdict(policy), 'route': policy.route, 'route_description': ROUTE_DESCRIPTIONS.get(policy.route), 'stream': str(self.stream)}
        self.manifest['low_vram_speed_contract'] = {
            'residency_policy': '0 blocks required by packaged workflows',
            'residency_runtime_verified': False,  # external H3-Optimizations owns this node
            'weight_cache_increase': 'not implemented',
            'head_group_restore': 'existing_group_h2d_then_cat',
            'streaming_decode_save': 'unchanged',
            'attention_arithmetic': 'unchanged',
        }
        self._host_noted = False
        self._cache_released = False
        from . import embedding_chunked
        # what the embedding contract check meets in THIS request only (an unknown segment kind is logged and recorded)
        self.embedding_run = embedding_chunked.RunCollector()

    def release_cache_once(self):
        '''The cached segments the input assembly left behind, given back before the first attention (the memory they hold is free, not used).'''
        if self._cache_released or not self.policy.release_cache:
            return
        self._cache_released = True
        before, t0 = torch.cuda.memory_reserved(), time.perf_counter()
        torch.cuda.empty_cache()
        self.manifest['cache_release'] = {'reserved_before_mib': before // MIB, 'reserved_after_mib': torch.cuda.memory_reserved() // MIB, 'seconds': round(time.perf_counter() - t0, 4)}

    def note_host(self, host, groups, rows, width, dtype, seconds):
        if tuple(host.shape) != (groups, rows, width) or host.dtype != dtype or host.is_cuda:
            raise SamplingEngineError('host buffer %s %s does not match [%d, %d, %d] %s' % (tuple(host.shape), host.dtype, groups, rows, width, dtype))
        if not head_group.host_buffer_is_exact():
            raise SamplingEngineError('the head-group host buffer is not the exact-size registered storage')
        if not self._host_noted:
            self._host_noted = True
            self.manifest['host_buffer'] = {'shape': [groups, rows, width], 'dtype': str(dtype), 'mib': host.numel() * host.element_size() / MIB, 'exact_registered': True, 'first_acquire_s': round(seconds, 4)}


class _EngineState:
    def __init__(self, policy):
        self.policy = policy
        self.lock = threading.Lock()
        self.request = None
        self.serial = 0
        self.last_manifest = None
        self.patch_config = None   # set by install_sampling_engine (patch_config)
        self.overlay = None        # the kit section of the run record (versions, adapters, embedding check), set by the node
        self.at_node_headroom = None   # the NVML read at the node (vram_headroom.read_at_node); a record, copied into each run's vram_headroom
        self.plan_record = None        # the whole-run plan the node got (resolve_plan): {'status': 'PLAN', 'plan': ..., 'node_check': ...}, or {'status': 'NOT_EVALUATED', 'reason': ...}
        self.audio_order = None            # Decode order from the request graph, when available.
        self.text_vision_boundary = None   # Graph-derived vision cleanup mode, when available.
        self.graph_sampling = None     # what the graph says about the sampling (sampling_profile.graph_sampling_of of the hidden prompt); None: no graph was given
        self.model_sampling = None     # the model's model_sampling object the expected 4 / 8 step sequences are calculated with (None: not readable, see model_sampling_error)
        self.model_sampling_error = None


def debug_manifest():
    '''The run record is written (and logged whole) only when H3_PLANNER_DEBUG_MANIFEST is 1: it is a troubleshooting record, not something a run needs.'''
    return os.environ.get(DEBUG_MANIFEST_ENV, '').strip() == '1'


def overlay_section(state, request):
    '''The overlay part of the run record: the versions, the adapters installed, the embedding check and the segment kinds this request met that the kit does not know.'''
    section = dict(state.overlay or {})
    section['unknown_segment_kinds'] = list(getattr(request.embedding_run, 'unknown_kinds', []))
    plan_verification = getattr(request, 'plan_verification', None)
    if plan_verification:
        section['vram_plan_verification'] = plan_verification['status']
        section['vram_plan_verification_reasons'] = list(plan_verification['reasons'])
    return section


def _write_manifest(manifest):
    if not debug_manifest():
        return
    try:
        import folder_paths
        path = os.path.join(folder_paths.get_output_directory(), 'h3_planner_manifest_%d_%d.json' % (int(manifest.get('started', 0)), manifest['request']))
        with open(path, 'w', encoding='utf8') as f:
            json.dump(manifest, f, indent=1)
        manifest['path'] = path
    except Exception as error:  # noqa: BLE001 - the manifest never decides the run
        logging.warning('%s planner manifest not written: %r', LOG_PREFIX, error)


def count_mlp_routes(request):
    '''Counts, for one sampler request, the calls of the fused norm-quantize producer and of the held gated MLP in memory.forward (the two the
    pure-identical runs were told apart by), and returns the function that puts the module back. With exact_mlp the producer must never run:
    the first call stops the request, instead of showing up as a number after the fact.'''
    memory_forward = upstream.mod('memory.forward')
    counts = request.mlp_routes
    real_quantize, real_gated = memory_forward._quantize_norm_modulation, memory_forward._run_held_native_gated

    def quantize(*args, **kwargs):
        counts['fused_producer_calls'] += 1
        if request.policy.exact_mlp:
            raise SamplingEngineError('%s sampling engine: the fused norm-quantize producer ran although exact_mlp is on' % LOG_PREFIX)
        return real_quantize(*args, **kwargs)

    def gated(*args, **kwargs):
        counts['gated_calls'] += 1
        return real_gated(*args, **kwargs)
    memory_forward._quantize_norm_modulation, memory_forward._run_held_native_gated = quantize, gated

    def restore():
        if memory_forward._quantize_norm_modulation is quantize:
            memory_forward._quantize_norm_modulation = real_quantize
        if memory_forward._run_held_native_gated is gated:
            memory_forward._run_held_native_gated = real_gated
    return restore


def _step_boundary_release_policy(policy):
    '''The record of the step-boundary release of one request: what the node asked for and what runs (off without CUDA). The counts are filled in as the boundaries pass.'''
    requested = 'on' if policy.step_boundary_release else 'off'
    effective, reason = requested, None
    if requested == 'on' and not torch.cuda.is_available():
        effective, reason = 'off', 'CUDA is not available'
    return {'requested': requested, 'effective': effective, 'reason': reason, 'source': 'SamplingEngine.step_boundary_release',
            'boundaries': [], 'count': 0, 'synchronize_calls': 0, 'empty_cache_calls': 0, 'seconds_total': 0.0}


def _step_boundary_release(request, done, total):
    '''Release unused allocator blocks before steps 3 through N.

    Synchronize first so pending work completes before the release. This
    limits fragmentation across steps while preserving live tensors.
    The denoise release handles the last step. Record each release and its
    duration in the request manifest.
    '''
    record = request.manifest.get('step_boundary_release_policy')
    if record is None or record['effective'] != 'on':
        return
    if not (2 <= int(done) <= int(total) - 1):
        return
    t0 = time.perf_counter()
    rec = {'after_step': int(done), 'before_step': int(done) + 1, 'wall': time.time(),
           'allocated_before_mib': torch.cuda.memory_allocated() // MIB, 'reserved_before_mib': torch.cuda.memory_reserved() // MIB,
           'free_before_mib': torch.cuda.mem_get_info()[0] // MIB}
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    rec.update({'allocated_after_mib': torch.cuda.memory_allocated() // MIB, 'reserved_after_mib': torch.cuda.memory_reserved() // MIB,
                'free_after_mib': torch.cuda.mem_get_info()[0] // MIB, 'seconds': round(time.perf_counter() - t0, 4), 'synchronize_calls': 1, 'empty_cache_calls': 1})
    request.manifest.setdefault('step_boundary_release', []).append(rec)
    record['boundaries'].append([rec['after_step'], rec['before_step']])
    record['count'] += 1
    record['synchronize_calls'] += 1
    record['empty_cache_calls'] += 1
    record['seconds_total'] = round(record['seconds_total'] + rec['seconds'], 4)


def _cleanup_error_text(error):
    # Keep diagnostic strings, never an exception/traceback in the saved manifest.
    try:
        return repr(error)
    except BaseException:
        return type(error).__name__


def _finish_outer_request(state, request, restore_routes, primary_error):
    """Finish every cleanup stage; preserve an already active sampler exception."""
    cleanup_error = None

    def failed(stage, error):
        nonlocal cleanup_error
        if cleanup_error is None:
            cleanup_error = error
        message = _cleanup_error_text(error)
        request.manifest.setdefault('cleanup_errors', []).append({'stage': stage, 'error': message})
        if primary_error is not None:
            # Python 3.10 has no add_note; the manifest still records the failure.
            try:
                add_note = getattr(primary_error, 'add_note', None)
                if callable(add_note):
                    add_note('H3 cleanup (%s) also failed: %s' % (stage, message))
            except BaseException:
                pass  # diagnostic failure must not replace the primary exception

    try:
        try:
            if restore_routes is not None:
                restore_routes()
            request.manifest['mlp_routes'] = dict(request.mlp_routes)
            request.manifest['overlay'] = overlay_section(state, request)
        except BaseException as exc:
            failed('routes_and_metadata', exc)
        try:
            try:
                torch.cuda.synchronize()
            except BaseException:
                head_group.defer_host_buffer_release(getattr(request, 'stream', None))
                raise
            head_group.release_head_group_host_buffer()
            request.manifest['host_buffer_released'] = True
        except BaseException as exc:
            request.manifest['host_buffer_released'] = False
            failed('host_buffer', exc)
        try:
            head_group.require_exact_host_buffer(False)
            error = primary_error if primary_error is not None else cleanup_error
            request.manifest.update({'first_step_calls': request.first_calls, 'later_calls': request.later_calls, 'cudnn_calls': request.cudnn_calls, 'seconds': round(time.time() - request.started, 2), 'error': None if error is None else _cleanup_error_text(error)})
            if request.final_stats is not None:
                request.manifest['final_layer_calls'] = request.final_stats.summary()
            _finish_plan_record(state, request)
        except BaseException as exc:
            failed('manifest_finalize', exc)
    finally:
        # A failed summary/restore must never leave the next request locked out
        # by stale ownership. Host storage has its own explicit release state.
        with state.lock:
            state.request = None
            state.last_manifest = request.manifest
    error = primary_error if primary_error is not None else cleanup_error
    request.manifest['error'] = None if error is None else _cleanup_error_text(error)
    try:
        _write_manifest(request.manifest)
        if debug_manifest():
            logging.info('%s sampling engine: %s', LOG_PREFIX, json.dumps({k: v for k, v in request.manifest.items() if k != 'choice'}))
        else:
            logging.info('%s sampling engine: %s', LOG_PREFIX, run_summary(request.manifest))
    except BaseException as exc:
        failed('manifest_log', exc)
    error = primary_error if primary_error is not None else cleanup_error
    request.manifest['error'] = None if error is None else _cleanup_error_text(error)
    if primary_error is None and cleanup_error is not None:
        raise cleanup_error


def make_outer_wrapper(state):
    def wrapper(executor, *args, **kwargs):
        from . import embedding_chunked
        with state.lock:
            if state.request is not None:
                raise SamplingEngineError('concurrent sampler requests share one sampling engine')
            state.serial += 1
            request = state.request = _Request(state.serial, state.policy)
        error = None
        restore_routes = None
        try:
            request.manifest['started'] = request.started
            request.manifest['patch_config'] = state.patch_config
            request.manifest['whole_run_plan'] = json.loads(json.dumps(state.plan_record)) if state.plan_record is not None else {'status': 'NOT_EVALUATED', 'reason': 'no planner node'}
            request.manifest['overlay'] = overlay_section(state, request)
            # the step is owned here, as the runtime session does it: the sampler callback marks each step done.
            # The session itself is not used, since H3 Memory Optimization installs it for sparse execution only.
            sigmas = args[3] if len(args) > 3 else kwargs.get('sigmas')
            request.total_steps = max(0, int(sigmas.numel()) - 1) if torch.is_tensor(sigmas) else 0
            release_policy = request.manifest['step_boundary_release_policy'] = _step_boundary_release_policy(request.policy)
            release_policy['expected_count'] = max(0, request.total_steps - 2) if release_policy['effective'] == 'on' else 0
            # Validate the scheduler's full sigma sequence against the planner.
            request.manifest['sampling_profile'] = sampling_profile.build(sigmas, state.graph_sampling, state.model_sampling, state.model_sampling_error)
            callback = args[5] if len(args) > 5 else kwargs.get('callback')

            def step_callback(step, x0, x, total_steps):
                result = None if callback is None else callback(step, x0, x, total_steps)
                if int(step) != request.step:
                    raise SamplingEngineError('the sampler reported step %d while step %d ran' % (int(step), request.step))
                request.step = int(step) + 1
                _step_boundary_release(request, done=int(step) + 1, total=request.total_steps)
                if request.headroom is not None:
                    request.headroom.note_step(step)      # one NVML read per step: a record, it never stops the run
                return result
            if len(args) > 5:
                args = args[:5] + (step_callback,) + args[6:]
            else:
                kwargs = dict(kwargs)
                kwargs['callback'] = step_callback
            head_group.require_exact_host_buffer(True)
            adapters.verify()      # every adapter the request relies on is still the live one: otherwise stop before step 1
            restore_routes = count_mlp_routes(request)
            with adapters.request(), embedding_chunked.run_scope(request.embedding_run):
                plan = (state.plan_record or {}).get('plan') or {}
                est = plan.get('spark_estimate') or {}
                if plan.get('backend') == 'Spark':
                    mode = est['active']
                    record = request.manifest['spark_execution'] = {'mode': mode, 'rows': est['rows']}
                    if mode != 'stock':
                        from . import spark_hg4
                        with spark_hg4.run(est, record, plan.get('spark_device_check')):
                            return executor(*args, **kwargs)
                if plan.get('backend', 'Kitchen') == 'Kitchen':
                    # Both model families need the same stock consumer. Keep the Ref2VA
                    # manifest key for existing readers and leave Spark dispatch alone.
                    key = 'ref2va_kitchen' if (plan.get('inputs') or {}).get('reference') else 'kitchen_attention'
                    record = request.manifest[key] = {'consumer': 'comfy_kitchen.sage_attention', 'calls': 0}
                    if plan.get('kitchen_estimate'):
                        record['mode'] = plan['kitchen_estimate']['active']
                        if record['mode'] == 'stock':
                            record['consumer'] = 'comfy.ldm.minimax.model.Attention.forward + attention_comfy_kitchen_int8'
                    token = head_group.STOCK_KITCHEN_RECORD.set(record)
                    try:
                        return executor(*args, **kwargs)
                    finally:
                        head_group.STOCK_KITCHEN_RECORD.reset(token)
                return executor(*args, **kwargs)
        except BaseException as exc:
            error = exc
            raise
        finally:
            _finish_outer_request(state, request, restore_routes, error)
    return wrapper


def _check_attention_path(plan, rebuilt):
    if plan.get('backend') == rebuilt.get('backend') == 'Kitchen':
        est = plan.get('kitchen_estimate') or {}
        mode = est.get('active')
        if (mode not in ('stock', 'rows_gpu', 'host') or est != rebuilt.get('kitchen_estimate')
                or any((p.get('selected') or {}).get('kitchen_path') != mode for p in (plan, rebuilt))
                or plan.get('workflow_peak_mib') != rebuilt.get('workflow_peak_mib')
                or plan.get('phases') != rebuilt.get('phases')):
            raise SamplingEngineError('Kitchen execution path or phase estimate changed. Run the planner again.')
        return
    if plan.get('backend') != 'Spark' and rebuilt.get('backend') != 'Spark':
        return
    est = plan.get('spark_estimate') or {}
    other = rebuilt.get('spark_estimate') or {}
    mode = est.get('active')
    if (plan.get('backend') != rebuilt.get('backend') or mode not in ('stock','rows_gpu','host')
            or mode != other.get('active') or mode != (plan.get('selected') or {}).get('spark_path')
            or mode != (rebuilt.get('selected') or {}).get('spark_path')
            or est.get('tile_version') != other.get('tile_version') or est.get('rows') != other.get('rows')
            or plan.get('workflow_peak_mib') != rebuilt.get('workflow_peak_mib')
            or plan.get('phases') != rebuilt.get('phases')
            or any(est[mode].get(k) != other[mode].get(k) for k in
                   ('step1','step2_n','host_pinned_bytes','required_mib','workflow_peak_mib'))):
        raise SamplingEngineError('Spark execution path or phase estimate changed. Run the planner again.')


def resolve_plan(vram_plan):
    """Validate the supplied plan against the active device and calibration."""
    if not isinstance(vram_plan, dict) or vram_plan.get('schema') != whole_plan.SCHEMA or not isinstance(vram_plan.get('inputs'), dict) or not isinstance(vram_plan.get('signature'), str):
        raise SamplingEngineError('%s sampling engine: the vram_plan input is not an H3_VRAM_PLAN of schema %d' % (LOG_PREFIX, whole_plan.SCHEMA))
    total, source = vram_planner_node.read_total_vram_mib()
    try:
        rebuilt = whole_plan.rebuild(vram_plan, total)
    except (KeyError, TypeError, ValueError) as exc:
        raise SamplingEngineError('%s sampling engine: the plan cannot be built again from its inputs: %s: %s' % (LOG_PREFIX, type(exc).__name__, exc)) from exc
    if rebuilt['signature'] != vram_plan['signature']:
        raise SamplingEngineError('%s sampling engine: the signature of the plan (%s) differs from the one built again here (%s): the planner and this node do not agree on the inputs '
                                   'or the calibration (%s / %s); run the planner again' % (LOG_PREFIX, vram_plan['signature'], rebuilt['signature'], vram_plan.get('calibration_id'), rebuilt['calibration_id']))
    if rebuilt['fit_status'] in whole_plan.BLOCKING_STATUSES:
        raise SamplingEngineError('%s sampling engine: BLOCK. %s' % (LOG_PREFIX, rebuilt['block_reason']))
    _check_attention_path(vram_plan, rebuilt)
    if rebuilt['fit_status'] == whole_plan.INCOMPLETE:
        for warning in rebuilt['incomplete_reasons']:
            logging.warning('%s sampling engine: whole-run plan INCOMPLETE: %s', LOG_PREFIX, warning)
    record = {'status': 'PLAN', 'plan_source': 'planner_node', 'plan': vram_plan,
              'node_check': {'signature_match': True, 'total_vram_mib_at_node': total, 'total_vram_source': source, 'fit_status_at_node': rebuilt['fit_status'],
                             'selected_at_node': rebuilt['selected'] and rebuilt['selected']['id']}}
    return ({'route': vram_plan['route'], 'vram_profile': vram_plan['vram_profile'], 'user_headroom_mib': int(vram_plan['user_headroom_mib']),
             'estimation_margin_mib': int(vram_plan['estimation_margin_mib'])}, record)


def widget_conflicts(policy, selected):
    '''The fixed widgets (head_groups, nocopy, kitchen_head_groups) that differ from the plan's selection, as texts. A widget on auto follows the plan.'''
    problems = []
    if policy.groups != 'auto' and (selected.get('groups') is None or int(policy.groups) != int(selected['groups'])):
        problems.append('head_groups is fixed to %s, the plan selected %s' % (policy.groups, selected.get('groups')))
    if policy.nocopy != 'auto' and (selected.get('nocopy') is None or (policy.nocopy == 'on') != bool(selected['nocopy'])):
        problems.append('nocopy is fixed to %s, the plan selected %s' % (policy.nocopy, 'on' if selected.get('nocopy') else ('off' if selected.get('nocopy') is not None else None)))
    if selected.get('kitchen_head_groups') is not None and int(policy.kitchen_head_groups) != int(selected['kitchen_head_groups']):
        problems.append('kitchen_head_groups is %s, the plan selected %s' % (policy.kitchen_head_groups, selected['kitchen_head_groups']))
    if selected.get('route') is not None and selected['route'] != policy.route:
        problems.append('the route of the policy is %s, the plan selected %s' % (policy.route, selected['route']))
    return problems


def _raise_widget_conflicts(policy, selected, where):
    problems = widget_conflicts(policy, selected)
    if problems:
        raise SamplingEngineError('%s sampling engine: %s: a fixed widget differs from the configuration the plan selected (%s; %s). Set the widget to auto, or change the planner\'s '
                                   'settings; the run does not pick another configuration by itself' % (LOG_PREFIX, where, selected.get('id'), '; '.join(problems)))


def actual_layout_rows(layout):
    '''The rows of the real layout, by part: text, video, audio and the keyframe (cond) rows.'''
    def span(r):
        return int(r[1]) - int(r[0])

    def of_kind(kind, attribute):
        value = getattr(layout, attribute, None)
        if value is not None:
            return span(value)
        return sum(int(s[1]) - int(s[0]) for s in layout.segments if s[2] == kind)       # a layout without the named range: by its segments
    result = {'text_rows': of_kind('text', 'text_range'), 'video_rows': of_kind('video', 'video_range'), 'audio_rows': of_kind('audio', 'audio_range'),
              'keyframe_rows': sum(int(r[2]) - int(r[1]) for r in layout.reference_ranges if r[0] == 'cond'), **({'cond_audio_rows': guide} if (guide := cond_audio_rows_of(layout)) else {})}
    segments = [int(b) - int(a) for a, b, kind in layout.segments if kind == 'ref_img']
    if segments:
        result.update(ref_img_rows=sum(segments), ref_segment_rows=segments, rows=int(layout.seq_len),
                      video_shape=list(layout.video_shape))
    return result


def cond_audio_rows_of(layout):
    '''Count audio guide rows directly because reference_ranges excludes cond_audio.'''
    return sum(int(seg[1]) - int(seg[0]) for seg in getattr(layout, 'segments', None) or () if seg[2] == 'cond_audio')


def plan_layout_problems(planned, actual):
    '''Why the plan's layout and the real one differ (texts; empty when they agree). The video, keyframe and audio rows are exact in the plan: any difference is a problem. The text rows
    are exact only when the plan counted the tokens with the tokenizer (then any difference is a problem); a plan that estimated them is a conservative bound, and only a real count
    above it is a problem.'''
    problems = []
    for key in ('video_rows', 'keyframe_rows', 'audio_rows'):
        if int(planned[key]) != int(actual[key]):
            problems.append('%s: the plan %d, the run %d' % (key, planned[key], actual[key]))
    if 'ref_img_rows' in planned or 'ref_img_rows' in actual:
        for key in ('ref_img_rows', 'ref_segment_rows'):
            if planned.get(key) != actual.get(key):
                problems.append('%s: the plan %r, the run %r' % (key, planned.get(key), actual.get(key)))
        if actual.get('rows') != planned['rows_estimate']:
            problems.append('rows: the plan %s, the run %s' % (planned['rows_estimate'], actual.get('rows')))
        expected = [planned[k] for k in ('latent_t', 'latent_h', 'latent_w')]
        if actual.get('video_shape') != expected:
            problems.append('video_shape: the plan %r, the run %r' % (expected, actual.get('video_shape')))
    # The guide row count must match exactly, including zero for an absent guide.
    planned_guide, actual_guide = int(planned.get('cond_audio_rows') or 0), int(actual.get('cond_audio_rows') or 0)
    if planned_guide != actual_guide:
        problems.append('cond_audio_rows (the audio guide): the plan %d, the run %d%s' % (planned_guide, actual_guide,
                        ' - connect the audio to the planner\'s audio_guide and use H3 Audio Guide, so that the plan counts it' if planned_guide == 0 else ''))
    if planned.get('text_tok_exact'):
        if int(planned['text_rows_estimate']) != int(actual['text_rows']):
            problems.append('text_rows: the plan counted %d with the tokenizer, the run has %d' % (planned['text_rows_estimate'], actual['text_rows']))
    elif int(actual['text_rows']) > int(planned['text_rows_estimate']):
        problems.append('text_rows: the plan estimated at most %d from the characters of the prompt (no tokenizer), the run has %d' % (planned['text_rows_estimate'], actual['text_rows']))
    return problems


def resolve_selection(state, request, layout, total_mib):
    '''Validate the linked planner output before step 1. Compare the actual layout,
    rebuild the plan to check its signature, then verify the selected settings.
    Return the selection and its source or raise SamplingEngineError.'''
    record = request.manifest.get('whole_run_plan') or {}
    policy = request.policy
    actual = actual_layout_rows(layout)
    if record.get('status') == 'PLAN':
        plan = record['plan']
        problems = plan_layout_problems(plan['layout'], actual)
        record['layout_check'] = {'planned': {k: plan['layout'].get(k) for k in ('video_rows', 'keyframe_rows', 'audio_rows', 'cond_audio_rows', 'text_rows_estimate', 'text_tok_exact', 'rows_estimate', 'layout_rows_for_coverage')},
                                  'actual': dict(actual, rows=int(layout.seq_len)), 'problems': problems}
        if 'ref_img_rows' in plan['layout']:
            record['layout_check']['planned'].update({k: plan['layout'][k] for k in ('ref_img_rows', 'ref_segment_rows', 'ref_kinds')})
            record['layout_check']['planned']['video_shape'] = [plan['layout'][k] for k in ('latent_t', 'latent_h', 'latent_w')]
        if problems:
            raise SamplingEngineError('%s sampling engine: the layout of the run is not the one the plan was made for (%s); the planner is not wired to the node that sets the size, '
                                       'or the prompt is not the one it counted' % (LOG_PREFIX, '; '.join(problems)))
        rebuilt = whole_plan.rebuild(plan, total_mib)
        record['run_check'] = {'total_vram_mib_at_run': total_mib, 'signature_match': rebuilt['signature'] == plan['signature'], 'fit_status_at_run': rebuilt['fit_status'],
                               'selected_at_run': rebuilt['selected'] and rebuilt['selected']['id']}
        if not record['run_check']['signature_match']:
            raise SamplingEngineError('%s sampling engine: the plan built again at step 1 has signature %s, the plan %s' % (LOG_PREFIX, rebuilt['signature'], plan['signature']))
        if plan['inputs'].get('reference') and rebuilt['fit_status'] in whole_plan.BLOCKING_STATUSES:
            raise SamplingEngineError('%s sampling engine: BLOCK. %s' % (LOG_PREFIX, rebuilt['block_reason']))
        _check_attention_path(plan, rebuilt)
        selected, used, how = plan['selected'], plan, 'the plan of the planner node'
        if selected is None:
            if rebuilt['fit_status'] in whole_plan.BLOCKING_STATUSES or rebuilt['selected'] is None:
                raise SamplingEngineError('%s sampling engine: BLOCK. %s' % (LOG_PREFIX, rebuilt['block_reason'] or 'the plan has no selected configuration'))
            selected, used, how = rebuilt['selected'], rebuilt, 'the plan built again at step 1 (the planner node did not know the total VRAM)'
        record['run_check']['selected_agrees_with_rebuilt'] = bool(rebuilt['selected']) and rebuilt['selected']['id'] == selected['id']
        source = 'planner_node'
    else:
        raise SamplingEngineError('An execution plan from H3 Sampling Planner is required')
    _raise_widget_conflicts(policy, selected, 'step 1')
    record['selected'] = dict(selected)
    record['selection_from'] = how
    _mark_vram_plan_verification(request, record, used, source)
    request.manifest['plan_source'] = source
    request.manifest['plan_selected'] = dict(selected)
    # the tokens by kind (never one mixed number), the text / image encode line the plan used, and the layout rows the ranges were judged with
    request.manifest['conditioning_tokens'] = json.loads(json.dumps(used.get('tokens'))) if used.get('tokens') is not None else None
    request.manifest['vram_text_vision_formula'] = {'formula': used.get('text_vision_formula'), 'boundary': json.loads(json.dumps(used.get('text_vision_boundary')))}
    request.manifest['vram_rows_judgement'] = {'rows_estimate': (used.get('layout') or {}).get('rows_estimate'), 'layout_rows_for_coverage': (used.get('layout') or {}).get('layout_rows_for_coverage'),
                                               'coverage_structural_rows_max': _CAL['outside_calibration']['coverage_structural_rows_max']}
    request.manifest['vram_formulas'] = json.loads(json.dumps(used.get('formulas')))       # the route-specific formula ids, the formula version, S_cal, audio_order / audio_rule, the video frame term, auto_selectable per candidate
    request.manifest['vram_formulas_selected'] = {'id': selected.get('id'), 'auto_selectable': (used.get('formulas') or {}).get('candidates', {}).get(selected.get('id'), {}).get('auto_selectable'),
                                                  'unmeasured_reason': (used.get('formulas') or {}).get('candidates', {}).get(selected.get('id'), {}).get('unmeasured_reason')}
    inputs = used.get('inputs') or {}
    if inputs.get('aspect_ratio') is not None:       # The planner derived the dimensions from the aspect ratio and scale.
        request.manifest['resolution_planner'] = {k: inputs.get(k) for k in ('aspect_ratio', 'resolution_scale', 'portrait_mode', 'width', 'height', 'frames')}
    return {'selected': selected, 'plan': used, 'source': source}


def _mark_vram_plan_verification(request, record, plan, source):
    '''Record estimate coverage separately from run eligibility. Extrapolated, clamped,
    unmeasured and reference plans carry diagnostic reasons. The frame-range field uses
    the workflow's tested duration as its reference. The source argument is retained for callers.'''
    request.manifest['model_range'] = dict(plan['model_range']) if plan.get('model_range') else None
    outside = bool(plan.get('outside_calibration'))
    clamped = dict(plan.get('clamped_phases') or {})
    unmeasured = dict(plan.get('unmeasured_phases') or {})
    reference = plan.get('inputs', {}).get('reference')
    if not outside and not clamped and not unmeasured and not reference:
        return
    reasons = []
    if reference:
        reasons.append('Ref2VA uses separate VAE, vision and language-model peak estimates. The full reference configuration is not independently verified.')
        record['vram_calibration_status'] = 'PROVISIONAL_UNMEASURED'
        request.manifest['reference_plan'] = dict(reference, calibrated=False)
    if outside:
        phases = list(plan.get('extrapolated_phases') or [])
        reasons.append('Exceeding the measured range alone does not block execution. VRAM and execution limits still apply.')
        reasons.append('the VRAM prediction is an extrapolation: %s' % ('; '.join('%s: %s' % (name, ', '.join('%s requested %s, measured up to %s' % (i['variable'], i['requested'], i['measured_max'])
                                                                                                     for i in items)) for name, items in (plan.get('extrapolated_detail') or {}).items())
                                                                      or 'more rows than the largest layout run'))
        record['vram_calibration_status'] = 'OUTSIDE_PHASE_CALIBRATION' if phases else 'OUTSIDE_CALIBRATION'
        record['outside_phases'] = phases
        record['outside_detail'] = plan.get('extrapolated_detail') or {}
    if unmeasured:
        reasons.append('the candidate %s was selected for a phase that is not measured for it (PROVISIONAL_UNMEASURED): %s' % ((plan.get('selected') or {}).get('id'), '; '.join('%s: %s' % (name, reason) for name, reason in unmeasured.items())))
        if not outside:
            record['vram_calibration_status'] = 'PROVISIONAL_UNMEASURED'
        record['unmeasured_phases'] = unmeasured
    if clamped:
        reasons.append('the VRAM prediction was evaluated at the minimum of the measured range for a variable below it (PROVISIONAL_CLAMPED): %s' % '; '.join(
            '%s: %s' % (name, ', '.join('%s requested %s, evaluated at %s' % (c['variable'], c['requested'], c['evaluated_at']) for c in items)) for name, items in clamped.items()))
        if not outside and not unmeasured:
            record['vram_calibration_status'] = 'PROVISIONAL_CLAMPED'
        record['clamped_phases'] = clamped
    request.plan_verification = {'status': 'UNVERIFIED', 'reasons': reasons}
    request.manifest['vram_plan_verification'] = 'UNVERIFIED'
    request.manifest['vram_plan_verification_reasons'] = list(reasons)


def run_step1_pre_run_check(request, plan):
    '''The second stage of the judgement at step 1 (phases from step 1 on): the selected configuration's prediction against NVML's free VRAM. Records both checks of the run
    (the planner node's, when there was one, and this one) in the manifest; stops the run (never changes the configuration) when it does not fit or NVML cannot be read and the
    profile says stop.'''
    check = vram_planner_node.run_pre_run_check(plan, whole_plan.STAGE_STEP1)
    ref = (plan.get('inputs') or {}).get('reference') or {}
    if (check['verdict'] == whole_plan.PRE_RUN_STOP
            and check.get('verdict_reason') == whole_plan.PRE_RUN_REASON_SHORT
            and (ref.get('buffers') or {}).get('stream_input_bytes_avoided')):
        # Qwen / reference preprocessing can leave releasable pages behind.
        # Retry only the measurement, never a failed model call. Do not infer
        # available bytes from reserved memory or assume pages were released.
        record = dict(first=check, allocated_before=torch.cuda.memory_allocated(),
                      reserved_before=torch.cuda.memory_reserved())
        request.manifest['reference_cache_recheck'] = record
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        record.update(allocated_after=torch.cuda.memory_allocated(),
                      reserved_after=torch.cuda.memory_reserved())
        check = vram_planner_node.run_pre_run_check(plan, whole_plan.STAGE_STEP1)
        if check.get('nvml_free_mib') is None:
            raise SamplingEngineError('Cannot confirm VRAM after freeing the reference cache.')
    check['process_now_mib_reference'] = vram_headroom.torch_process_now_mib()
    request.manifest['pre_run_check'] = {'planner_node': (plan.get('pre_run_check') if request.manifest.get('plan_source') == 'planner_node' else None), 'step1': check}
    text = whole_plan.pre_run_text(check)
    if check['verdict'] in (whole_plan.PRE_RUN_STOP, whole_plan.PRE_RUN_UNAVAILABLE_STOP):
        if ref.get('auto_size'):
            try:
                from . import step1_reference_advice
                advice = step1_reference_advice.for_failure(plan, check)
                if advice:
                    request.manifest['reference_retry_suggestion'] = advice
                    text += step1_reference_advice.message(advice)
            except Exception:
                logging.warning('Reference width advice unavailable.', exc_info=True)
        raise SamplingEngineError('%s sampling engine: %s' % (LOG_PREFIX, text))
    if check['verdict'] != whole_plan.PRE_RUN_OK:
        logging.warning('%s sampling engine: %s', LOG_PREFIX, text)
    return check


def _record_plan_run_match(request, selection, groups, nocopy):
    '''The plan's selection against what this run executes. They are the same by construction (the run takes the selection); a difference stops the run, so a run whose values are not the
    plan's is never recorded as covered.'''
    selected = selection['selected']
    run = {'route': request.policy.route, 'groups': groups, 'nocopy': nocopy, 'kitchen_head_groups': request.policy.kitchen_head_groups}
    planned = {k: selected.get(k) for k in ('route', 'groups', 'nocopy', 'kitchen_head_groups')}
    if 'kitchen_path' in selected:
        planned['kitchen_path'] = selected['kitchen_path']
        run['kitchen_path'] = (head_group.STOCK_KITCHEN_RECORD.get() or {}).get('mode')
    if 'spark_path' in selected:
        planned['spark_path'] = selected['spark_path']
        run['spark_path'] = request.manifest.get('spark_execution', {}).get('mode')
    match = planned == run
    request.manifest['plan_run_match'] = {'plan_selected': planned, 'run': run, 'match': match}
    _record_sampling_route(request, groups, nocopy)
    if not match:
        raise SamplingEngineError('%s sampling engine: the configuration to run %s is not the plan\'s selection %s' % (LOG_PREFIX, run, planned))


def _finish_plan_record(state, request):
    '''At the end of the request: the terms of the whole-run plan with what this run measured (a record; never raises).'''
    try:
        record = request.manifest.get('whole_run_plan') or {}
        if record.get('status') != 'PLAN':
            return
        plan = record['plan']
        headroom = request.manifest.get('vram_headroom') or {}
        at_node = state.at_node_headroom or {}
        external = headroom.get('external_estimate_mib')
        remaining = plan.get('predicted_remaining_before_external_mib')
        record['terms'] = {
            'total_vram_mib': request.manifest.get('total_vram_mib'),
            'process_dedicated_at_preflight_mib': at_node.get('nvml_used_mib'),
            'predicted_generation_growth_mib': plan.get('predicted_generation_growth_mib'),
            'predicted_remaining_before_external_mib': remaining,
            'external_estimate_mib': external,
            'predicted_effective_remaining_mib': None if remaining is None else remaining - (external or 0),
            'user_headroom_mib': request.policy.user_headroom_mib, 'estimation_margin_mib': request.policy.estimation_margin_mib,
            'selected_route': request.manifest.get('chosen_route'),
            'phase_predictions': plan.get('phases'),
            'phase_measured': {'step1': {k: (request.manifest.get('first_step') or {}).get(k) for k in ('peak_allocated_mib', 'peak_reserved_mib')},
                               'final_layer_self_test': ((request.manifest.get('final_layer') or {}).get('self_test') or {}).get('measurements')},
            'whole_run_min_nvml_free_mib': headroom.get('min_nvml_free_mib'),
            'note': 'the phases without a prediction are not measured here; process_dedicated_at_preflight_mib is the NVML used at the node (null when unreadable)'}
    except Exception as exc:  # noqa: BLE001 - a record only
        request.manifest.setdefault('whole_run_plan', {})['terms_error'] = '%s: %s' % (type(exc).__name__, exc)


def _record_pregate(request):
    '''what H3FinalLayerPreGate did in this process (its last record; the self test cache is the process') next to this request's own final layer mode and plan. A mode that differs from
    this node's is written as ``pregate_mode_mismatch`` (the run is not stopped: the gate of this node decides, with its own mode). A plan made for a PreGate (inputs.final_layer_pregate) whose
    self test was nevertheless computed at step 1 is written as ``pregate_plan_assumption_broken`` (the self test's own free-VRAM judgement still ran; only the plan's phase did not describe it).'''
    last = final_layer_pregate.last_record()
    mode = request.policy.final_layer
    request.manifest['pregate'] = None if last is None else dict(last, age_seconds=round(time.time() - last['time'], 1))
    if last is not None and last.get('final_layer') != mode:
        # Preserve the legacy manifest key for the sampling gate, independent of the workflow node ID.
        request.manifest['pregate_mode_mismatch'] = {'pregate': last.get('final_layer'), 'node30': mode, 'note': 'The sampling gate uses its own final-layer setting when it differs from PreGate.'}
        logging.warning('%s sampling engine: H3FinalLayerPreGate was set to %s, this node to %s (pregate_mode_mismatch); the gate of this node follows its own setting', LOG_PREFIX, last.get('final_layer'), mode)
    plan = (getattr(request, 'selection', None) or {}).get('plan') or {}
    if (plan.get('inputs') or {}).get('final_layer_pregate'):
        fresh = int(request.manifest.get('fresh_self_tests_at_step1') or 0)
        request.manifest['pregate_plan_assumption'] = {'plan_assumed_pregate': True, 'fresh_self_tests_at_step1': fresh, 'holds': fresh == 0 and last is not None and last.get('status') == 'ran'}
        if fresh:
            request.manifest['pregate_plan_assumption_broken'] = True
            logging.warning('%s sampling engine: the plan assumed the self test ran before step 1 (H3FinalLayerPreGate), but %d self test(s) were computed at step 1', LOG_PREFIX, fresh)


def _record_text_vision_boundary(request):
    '''what H3TextVisionBoundary did in this process (its last record: mode, the A1 / A2 / A3 records of every encode it wrapped, the stage times), written like the PreGate's.
    No node in the graph: None (the encode ran as stock).'''
    last = text_vision_boundary.last_record()
    if last is None:
        request.manifest['text_vision_boundary'] = None
        return
    request.manifest['text_vision_boundary'] = json.loads(json.dumps(dict(last, age_seconds=round(time.time() - last['time'], 1)), default=str))


def chosen_route_record(route, groups=None, nocopy=None, kitchen_head_groups=None):
    '''Which step-1 path the run took: {route, groups, nocopy, kitchen_head_groups} (a record of the run).'''
    return {'route': route, 'groups': groups, 'nocopy': nocopy, 'kitchen_head_groups': kitchen_head_groups}


def run_summary(manifest):
    '''One log line of the run for the user (the whole record is logged only with H3_PLANNER_DEBUG_MANIFEST=1).'''
    first = manifest.get('first_step') or {}
    route = manifest.get('chosen_route') or {}
    return ('route %s, head groups %s, nocopy %s, final layer %s, steps %s, step-1 peak reserved %s MiB, %s s%s'
            % (route.get('route'), route.get('groups'), route.get('nocopy'), (manifest.get('final_layer') or {}).get('mode'), manifest.get('total_steps'),
               first.get('peak_reserved_mib'), manifest.get('seconds'), '' if not manifest.get('error') else ', stopped: %s' % manifest.get('error')))




def _actual_sampling(profile):
    '''What the sampler really used, from the profile of the request (sampling_profile.build): steps, sampler, scheduler, denoise, the shifts and every sigma (float32 hex, decimal, sha256).'''
    return {'steps': profile.get('steps'), 'sampler': profile.get('sampler_name'), 'scheduler': profile.get('scheduler'), 'denoise': profile.get('denoise'),
            'shift_video_graph': profile.get('shift_video'), 'shift_audio_graph': profile.get('shift_audio'),
            'shift_video_model_sampling': profile.get('model_sampling_shift'), 'shift_audio_model_sampling': profile.get('model_sampling_audio_shift'),
            'sigmas_float32_hex': (profile.get('sigmas') or {}).get('float32_hex'), 'sigmas_decimal': (profile.get('sigmas') or {}).get('decimal'), 'sigmas_sha256': profile.get('sigmas_sha256'),
            'profile': profile.get('name'), 'fixture': profile.get('fixture')}


def _check_plan_against_sampler(state, request):
    """Check the planner step count and the actual sampler schedule before step one."""
    record = request.manifest.get('whole_run_plan') or {}
    profile = request.manifest.get('sampling_profile') or {}
    actual = _actual_sampling(profile)
    if record.get('status') != 'PLAN':
        request.manifest['sampling_plan_check'] = {'status': 'NO_PLAN', 'ok': None, 'note': 'no planner node: the sampler is recorded, not compared with a plan', 'actual_steps': actual['steps'], 'actual_profile': actual['profile']}
        request.manifest['sampling_run_record'] = {'requested': None, 'actual': actual, 'route': None}
        return
    plan = record['plan']
    planned = plan.get('sampling_profile')
    planned_steps = plan.get('expected_steps')
    problems = []
    if planned == whole_plan.SAMPLING_NORMAL:
        expected_sampler = plan.get('expected_sampler')
        # The sampler node reads its sampler name directly from this plan.
        # Report that selected name rather than a fixed sampler name.
        if profile.get('sampler_from_plan'):
            actual['sampler'] = expected_sampler
        if actual['steps'] != planned_steps:
            problems.append('the normal plan says %d steps, the sampler received %s' % (planned_steps, actual['steps']))
        if actual['profile'] != sampling_profile.NORMAL_STEPS:
            problems.append('the normal sampler sigma sequence is not verified (%s): %s' % (actual['profile'], '; '.join(profile.get('reasons') or [])))
        if not profile.get('sampler_from_plan'):
            problems.append('normal sampler must come from H3PlanSamplerSelect linked to the planner')
        if expected_sampler not in ('euler', 'res_multistep') and not isinstance(expected_sampler, str):
            problems.append('missing expected sampler in normal plan')
        if not profile.get('sampler_from_plan') or profile.get('scheduler') != 'simple' or profile.get('denoise') != 1.0:
            problems.append('normal sampler must use the planner selector / simple scheduler / denoise 1')
    else:
        problems.append('unrecognized sampling profile')
    effective_step_input = 'normal_steps'
    request.manifest['sampling_plan_check'] = {'status': 'CHECKED', 'ok': not problems, 'planned_profile': planned, 'planned_steps': planned_steps, 'effective_step_input': effective_step_input,
                                               'expected_profile_name': sampling_profile.NORMAL_STEPS,
                                               'actual_steps': actual['steps'], 'actual_profile': actual['profile'], 'problems': problems}
    request.manifest['sampling_run_record'] = {'requested': {'sampling_profile': planned, 'steps': planned_steps, 'effective_step_input': effective_step_input, 'signature': plan.get('signature'), 'selected': dict(plan['selected']) if plan.get('selected') else None},
                                               'actual': actual, 'route': None}
    if problems:
        raise SamplingEngineError('%s sampling engine: the sampler is not the one the planner chose, so the run stops before step 1 is computed: %s' % (LOG_PREFIX, '; '.join(problems)))


def _record_sampling_route(request, groups, nocopy):
    '''The route this run takes next to the plan's request and the sampler's values (manifest['sampling_run_record']['route']).'''
    record = request.manifest.get('sampling_run_record')
    if record is not None:
        record['route'] = {'route': request.policy.route, 'groups': groups, 'nocopy': nocopy, 'kitchen_head_groups': request.policy.kitchen_head_groups}


def check_reference_payload(request, layout, payload_refs):
    """The original reference envelope is advisory only for an explicit, matched Ref2VA plan."""
    envelope = r2v_envelope(layout.reference_ranges, int(layout.seq_len), payload_refs)
    request.manifest['r2v_envelope'] = envelope
    plan = (request.manifest.get('whole_run_plan') or {}).get('plan') or {}
    reference = (plan.get('inputs') or {}).get('reference')
    if not reference:
        if not envelope['inside']:
            raise SamplingEngineError('the VRAM gate has no measurement for this request with reference images or a guide clip: %s; '
                                      'use H3 Reference Pack for Ref2VA' % '; '.join(envelope['outside']))
        return
    envelope.update(advisory=True, calibrated=False)
    expected = [[item['kind'], item['latent_t'], item['height'] // 16, item['width'] // 16]
                for item in reference['items']]
    actual = [[b.get('kind'), b.get('latent_t', 1), b.get('latent_h'), b.get('latent_w')]
              for b in (payload_refs or []) if isinstance(b, dict)]
    check = {'planned': expected, 'actual': actual, 'match': expected == actual and len(actual) == len(payload_refs or [])}
    request.manifest['reference_payload_check'] = check
    if not check['match'] or any(b.get('ref_audio_t') or b.get('audio_latent') is not None for b in payload_refs):
        raise SamplingEngineError('Ref2VA reference payload differs from the plan or has a soundtrack: %s' % check)
    if not envelope['inside']:
        logging.warning('%s Ref2VA outside historical measurement range (advisory): %s',
                        LOG_PREFIX, '; '.join(envelope['outside']))


def make_diffusion_wrapper(state):
    def wrapper(executor, *args, **kwargs):
        request = state.request
        if request is None:
            raise SamplingEngineError('the model was called outside a sampler request')
        # Check the *live* MODEL on every step, not merely the ModelPatcher
        # registration.  For both Kitchen and Spark the text refiner
        # must use the same stock Kitchen INT8 backend.
        try:
            token_refiner_kitchen.require_live(executor.class_obj)
        except token_refiner_kitchen.TokenRefinerKitchenError as exc:
            raise SamplingEngineError(str(exc)) from exc
        step, total = request.step, request.total_steps
        if step != 0:
            if request.first_calls != 1:
                raise SamplingEngineError('step %d reached before the step-1 call' % step)
            request.later_calls += 1
            return executor(*args, **kwargs)
        if request.first_calls:
            raise SamplingEngineError('the sampler calls the model more than once at step 1; only one call per step is supported')
        request.first_calls += 1
        _check_plan_against_sampler(state, request)       # the planner's sampling choice against the sampler, before anything else is computed
        _record_text_vision_boundary(request)
        _require_verified_backend(request.manifest)
        # resolved here, not read from the runtime snapshot: a clone puts the runtime's own wrapper back after this one
        x = args[0] if args else kwargs.get('x')
        context = args[2] if len(args) > 2 else kwargs.get('context')
        try:
            layout = resolve_layout(x, context, kwargs.get('minimax_payload') or {})
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise SamplingEngineError('no packed layout for the step-1 call: %s: %s' % (type(exc).__name__, exc)) from exc
        # All packed rows share attention. Only the video segment reaches the video head.
        # Silent reference clips use ref_img, just like reference images. Audio guides
        # use cond_audio segments outside reference_ranges. Reject ref_audio inputs.
        unsupported = [r for r in layout.reference_ranges if r[0] not in ('cond', 'ref_img')] + [s for s in layout.segments if s[2] not in ('text', 'cond', 'cond_audio', 'ref_img', 'audio', 'video')]
        if unsupported:
            raise SamplingEngineError('only text, video keyframes, reference images, an audio guide, audio and video rows are supported (T2V, FL2VA, R2V); this one has %s' % (unsupported,))
        # Check reference kinds and geometry before step 1. Budget and live checks remain mandatory.
        rows = int(layout.seq_len)
        request.manifest.update({'rows': rows, 'keyframe_rows': sum(int(r[2]) - int(r[1]) for r in layout.reference_ranges if r[0] == 'cond'),
                                 'cond_rows': sum(int(r[2]) - int(r[1]) for r in layout.reference_ranges if r[0] == 'cond'),
                                 'ref_img_rows': sum(int(r[2]) - int(r[1]) for r in layout.reference_ranges if r[0] == 'ref_img'),
                                 'cond_audio_rows': cond_audio_rows_of(layout), 'layout': layout.describe()})
        check_reference_payload(request, layout, (kwargs.get('minimax_payload') or {}).get('refs'))
        # Validate the selected route before comparing its additional memory requirement
        # with live free VRAM. This check cannot change the route.
        selection = resolve_selection(state, request, layout, torch.cuda.mem_get_info()[1] // MIB)
        request.selection = selection
        run_step1_pre_run_check(request, selection['plan'])
        model = executor.class_obj
        blocks = list(getattr(model, 'blocks', []) or [])
        if not blocks:
            raise SamplingEngineError('the diffusion model has no blocks')
        if request.policy.exact_mlp:
            # A clone can replace block patches after planning. Check the live model here.
            signatures = [getattr(b.forward, memory_patch.SIGNATURE_MARKER, None) for b in blocks]
            bad = [i for i, s in enumerate(signatures) if s is None or len(s) != 6 or s[5] is not False]
            request.manifest['exact_mlp'] = not bad
            if bad:
                raise SamplingEngineError('exact_mlp: the MLP of block(s) %s is not the exact H3 memory patch (fused norm-quantize producer on, or no H3 memory patch): %r'
                                           % (bad[:8], signatures[bad[0]]))
            request.manifest['memory_signature'] = list(signatures[0])
        else:
            request.manifest['exact_mlp'] = False
        if request.policy.final_layer == 'pinned':
            # Validate the live FinalLayer, cuBLASLt settings and whole-call parity.
            fresh_before = pinned_final_layer.fresh_count()
            try:
                request.manifest['final_layer'] = pinned_final_layer.require(model, int(layout.video_range[1]) - int(layout.video_range[0]),
                                                                              margin_mib=request.policy.estimation_margin_mib, user_headroom_mib=request.policy.user_headroom_mib)
            except pinned_final_layer.PinnedFinalLayerError as exc:
                raise SamplingEngineError(str(exc)) from exc
            finally:
                request.manifest['fresh_self_tests_at_step1'] = pinned_final_layer.fresh_count() - fresh_before
                if pinned_final_layer.fresh_count() != fresh_before:
                    # Fresh tests can leave gigabytes reserved. Release their scratch space
                    # even on failure, independently of the input assembly cache policy.
                    t0 = time.perf_counter()
                    before = torch.cuda.memory_reserved()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    request.manifest['self_test_release'] = {'reserved_before_mib': before // MIB, 'reserved_after_mib': torch.cuda.memory_reserved() // MIB,
                                                             'free_after_mib': torch.cuda.mem_get_info()[0] // MIB, 'seconds': round(time.perf_counter() - t0, 3)}
            request.final_stats = model.final_layer.forward.stats
        else:
            request.manifest['final_layer'] = {'mode': 'legacy'}
        if 'self_test_release' not in request.manifest and torch.cuda.is_available():
            # A cached or precomputed test leaves earlier allocations in the cache.
            # Start input assembly with the same release policy as a fresh test.
            t0 = time.perf_counter()
            before = torch.cuda.memory_reserved()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            request.manifest['self_test_release'] = {'reserved_before_mib': before // MIB, 'reserved_after_mib': torch.cuda.memory_reserved() // MIB,
                                                     'free_after_mib': torch.cuda.mem_get_info()[0] // MIB, 'seconds': round(time.perf_counter() - t0, 3),
                                                     'reason': 'gate_alignment (no fresh self test at step 1)'}
        _record_pregate(request)
        attn0 = blocks[0].attn
        width = int(attn0.heads) * int(attn0.head_dim)
        kitchen_mode = (head_group.STOCK_KITCHEN_RECORD.get() or {}).get('mode')
        host_bytes = 0 if kitchen_mode in ('stock', 'rows_gpu') else rows * width * 2
        ram = _available_ram()
        need_ram = required_ram_bytes(host_bytes)
        if ram is not None and ram < need_ram:
            raise SamplingEngineError('available RAM %.1f GiB is below the %.1f GiB the sampling engine needs' % (ram / GIB, need_ram / GIB))
        free, total_vram = torch.cuda.mem_get_info()
        reserved, allocated = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
        if request.policy.route == ROUTE_ALL_KITCHEN:
            return _all_kitchen_step1(state, request, executor, args, kwargs, free, total_vram, reserved, allocated, total, ram, need_ram)
        raise SamplingEngineError('The execution plan uses an unsupported base route')
    return wrapper


def _all_kitchen_step1(state, request, executor, args, kwargs, free, total_vram, reserved, allocated, total_steps, ram, need_ram):
    """Execute the planned first step with the same backend as later steps."""
    request.manifest.update({'total_steps': total_steps, 'gate_headroom_mib': request.policy.user_headroom_mib, 'gate_estimation_margin_mib': request.policy.estimation_margin_mib,
                             'vram_profile': request.policy.vram_profile, 'gate_formula_applied': False,
                             'free_vram_mib': free // MIB, 'reserved_mib': reserved // MIB, 'allocated_mib': allocated // MIB, 'cached_mib': (reserved - allocated) // MIB,
                             'total_vram_mib': total_vram // MIB, 'outside_torch_mib': (total_vram - free - reserved) // MIB,
                             'available_ram_gib': None if ram is None else round(ram / GIB, 2), 'required_ram_gib': round(need_ram / GIB, 2),
                             'groups': None, 'nocopy': None, 'choice': None, 'choice_note': 'all_kitchen: no head-group choice (the cuDNN step is not used)'})
    request.manifest['chosen_route'] = chosen_route_record(ROUTE_ALL_KITCHEN, None, None, request.policy.kitchen_head_groups)
    _record_plan_run_match(request, request.selection, None, None)
    request.headroom = vram_headroom.begin(request.manifest, free, total_vram, None, None, None, state.at_node_headroom, headroom_mib=request.policy.user_headroom_mib)
    torch.cuda.reset_peak_memory_stats()
    try:
        return executor(*args, **kwargs)
    finally:
        request.manifest['first_step'] = {'path': 'kitchen', 'set_aside': 0, 'peak_allocated_mib': torch.cuda.max_memory_allocated() // MIB, 'peak_reserved_mib': torch.cuda.max_memory_reserved() // MIB}


def set_runtime_options(patcher, kitchen_head_groups, embed_chunk_rows):
    '''What the pure-identical runs got from environment variables of the modified package, given by the node as model options instead (they live in
    the patcher's transformer options, so every clone keeps them): the head groups of the Kitchen path at step 2 onward (head_group.HEAD_GROUPS_OPTION)
    and the row chunk of the embedding projection (embedding_chunked.OPTION; the adapter has installed the chunked method, checked against the stock
    source, and it does the stock assembly when the option is 0). No environment variable is read by the kit.'''
    from . import embedding_chunked
    if int(embed_chunk_rows) < 0 or int(kitchen_head_groups) < 0:
        raise SamplingEngineError('%s sampling engine: kitchen_head_groups and embed_chunk_rows cannot be negative' % LOG_PREFIX)
    options = patcher.model_options['transformer_options'] = dict(patcher.model_options.get('transformer_options', {}))
    options[head_group.HEAD_GROUPS_OPTION] = int(kitchen_head_groups)
    options[embedding_chunked.OPTION] = int(embed_chunk_rows)
    return {'kitchen_head_groups': int(kitchen_head_groups), 'embed_chunk_rows': int(embed_chunk_rows)}



def patch_config(model_patcher):
    """What weight patches (LoRA and others) the model carries at the node: counts, kinds, ranks, strengths, the patched block weights, and a fingerprint
    of all of it. The weight-patch phase of the VRAM gate was measured with one such configuration; another one is recorded, not refused."""
    import collections
    import hashlib
    patches = getattr(model_patcher, 'patches', None) or {}
    kinds, ranks, strengths, suffixes, rows = collections.Counter(), set(), set(), collections.Counter(), []
    for key in sorted(patches):
        entries = []
        for entry in patches[key]:
            try:
                strength_patch, adapter, strength_model, offset, function = entry
            except (TypeError, ValueError):
                entries.append(('unreadable',)); kinds['unreadable'] += 1
                continue
            kind = getattr(adapter, 'name', None) or type(adapter).__name__
            rank = None
            weights = getattr(adapter, 'weights', None)
            try:
                if kind == 'lora' and weights is not None:
                    rank = int(weights[1].shape[0])
            except Exception:
                rank = None
            kinds[kind] += 1
            if rank is not None:
                ranks.add(rank)
            strengths.add(round(float(strength_patch), 6))
            entries.append((kind, rank, round(float(strength_patch), 6), round(float(strength_model), 6), offset is not None, function is not None))
        parts = key.split('.')
        suffixes['.'.join(parts[3:]) if len(parts) > 3 and parts[0] == 'diffusion_model' and parts[1] == 'blocks' else '.'.join(parts[:2]) + '...'] += 1
        rows.append((key, entries))
    fingerprint = hashlib.sha256(repr(rows).encode('utf8')).hexdigest()[:16]
    return {'patched_weights': len(patches), 'patches': sum(len(v) for v in patches.values()), 'kinds': dict(kinds), 'ranks': sorted(ranks),
            'strengths': sorted(strengths), 'max_per_weight': max((len(v) for v in patches.values()), default=0),
            'block_weights': dict(sorted(suffixes.items())), 'fingerprint': fingerprint,
            'calibration_match_basis': 'patch_structure_only', 'lora_weight_identity_verified': False}


def install_sampling_engine(model_patcher, policy):
    options = model_patcher.model_options['transformer_options'] = model_patcher.model_options.get('transformer_options', {}).copy()
    wrappers = options['wrappers'] = {k: dict(v) for k, v in options.get('wrappers', {}).items()}
    state = _EngineState(policy)
    try:
        state.patch_config = patch_config(model_patcher)
    except Exception as exc:       # a record only
        state.patch_config = {'error': '%s: %s' % (type(exc).__name__, exc)}
    wrappers.setdefault(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, {})[WRAPPER_KEY] = [make_outer_wrapper(state)]
    wrappers.setdefault(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {})[WRAPPER_KEY] = [make_diffusion_wrapper(state)]
    return state


class SamplingEngine:
    """Called by H3SamplingBackendApply with its original ComfyUI context."""
    @classmethod
    def execute(cls, model, head_groups='auto', nocopy='auto', exact_mlp=True, final_layer='pinned', kitchen_head_groups='2',
                embed_chunk_rows=EMBED_CHUNK_ROWS_DEFAULT, release_cache=True, step_boundary_release=True, vram_plan=None):
        if (head_groups not in GROUP_OPTIONS or nocopy not in NOCOPY_OPTIONS or final_layer not in FINAL_LAYER_OPTIONS
                or str(kitchen_head_groups) not in KITCHEN_GROUP_OPTIONS):
            raise ValueError('unknown sampling engine setting %r / %r / %r / %r' % (head_groups, nocopy, final_layer, kitchen_head_groups))
        if str(kitchen_head_groups) == 'off':
            # This low-level switch is separate from the planner's standard Kitchen
            # route. Reject unsupported settings before installing adapters.
            raise SamplingEngineError('%s sampling engine: kitchen_head_groups=off is not supported by H3 Sampling Planner (the stock Kitchen path would run with the '
                                       'whole output buffer, more VRAM than the verified runs); use 2' % LOG_PREFIX)
        if int(embed_chunk_rows) == 0:
            logging.warning('%s Standard embedding selected: additional VRAM is not included in the planner estimate; the actual peak may be higher.', LOG_PREFIX)
        kitchen_groups = int(kitchen_head_groups)
        route_fields, plan_record = resolve_plan(vram_plan)
        _require_verified_backend()
        policy = SamplingPolicy(groups=head_groups, nocopy=nocopy, exact_mlp=bool(exact_mlp), final_layer=final_layer, kitchen_head_groups=kitchen_groups,
                              embed_chunk_rows=int(embed_chunk_rows), release_cache=bool(release_cache), step_boundary_release=bool(step_boundary_release), **route_fields)
        if plan_record.get('status') == 'PLAN' and plan_record['plan'].get('selected'):
            _raise_widget_conflicts(policy, plan_record['plan']['selected'], 'at the node')
        node_headroom = vram_headroom.read_at_node(route_fields['user_headroom_mib'])  # Advisory only. This read never changes the selected route.
        # Check the required upstream and ComfyUI interfaces, not a fixed source or version.
        compatibility = upstream.check(require_embedding=int(embed_chunk_rows) > 0)
        try:
            installed = adapters.install(embed_chunk_rows=int(embed_chunk_rows) > 0)
        except adapters.AdapterError as exc:
            raise SamplingEngineError('%s sampling engine: %s' % (LOG_PREFIX, exc)) from exc
        patched = model.clone()
        if exact_mlp:
            make_mlp_exact(patched)
        if final_layer == 'pinned':
            try:
                pinned_final_layer.install(patched)
            except pinned_final_layer.PinnedFinalLayerError as exc:
                raise SamplingEngineError(str(exc)) from exc
        # Stock Kitchen parity: text refiner also needs Kitchen INT8.  The
        # denoiser's backend choice is unchanged.
        try:
            refiner_attention = token_refiner_kitchen.install(patched)
        except token_refiner_kitchen.TokenRefinerKitchenError as exc:
            raise SamplingEngineError(str(exc)) from exc
        set_runtime_options(patched, kitchen_groups, int(embed_chunk_rows))
        state = install_sampling_engine(patched, policy)
        state.at_node_headroom = node_headroom
        state.plan_record = plan_record
        prompt = getattr(getattr(cls, 'hidden', None), 'prompt', None)
        state.audio_order = whole_plan.audio_order_of(prompt)
        state.text_vision_boundary = whole_plan.text_vision_boundary_of(prompt)
        state.graph_sampling = sampling_profile.graph_sampling_of(prompt)
        try:
            state.model_sampling = patched.get_model_object('model_sampling')
        except Exception as exc:  # noqa: BLE001 - the profile is then UNCLASSIFIED with this reason
            state.model_sampling, state.model_sampling_error = None, '%s: %s' % (type(exc).__name__, exc)
        from . import __version__
        state.overlay = {'overlay_version': __version__, 'upstream_version': compatibility['version'],
                         'interfaces_recorded': compatibility['recorded'],
                         'adapters_installed_now': list(installed or ()),
                         'text_refiner_attention': {k: v for k, v in refiner_attention.items() if k != 'patch_keys'}}
        return io.NodeOutput(patched, ui=ui.PreviewText('Sampling engine armed: route %s, profile %s (user headroom %d MiB), head groups %s, nocopy %s, exact MLP %s, final layer %s, kitchen head groups %s, embed chunk rows %d, step boundary release %s'
                                                         % (route_fields['route'], route_fields['vram_profile'], route_fields['user_headroom_mib'], head_groups, nocopy, 'on' if exact_mlp else 'off', final_layer,
                                                            kitchen_head_groups, int(embed_chunk_rows), 'on' if step_boundary_release else 'off')))
