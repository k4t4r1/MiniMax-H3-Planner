# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''H3 Text Vision Boundary: three optional memory actions at ONE point, the end of ``MiniMaxQwen3VL.build_image_inputs`` (after the vision tower has run, before the first LM layer).

  A1  drop the per-image DeepStack tensors that ``build_image_inputs`` has just concatenated into new tensors (2 or more images): every image's ``extra`` dict is replaced by a NEW dict with
      ``deepstack=None`` (the old dict is not modified). Nothing downstream reads them.
  A2  free the VBAR pages that hold only vision-tower weights (the guarded watermark sweep of the W2 window, as an independent function; no W2 class or state is touched). Mixed pages (vision and
      other weights) are kept. Fail-closed: any surprise (a page pinned beforehand, two VBARs, a mismatch of what was freed) raises and the run stops.
  A3  ``torch.cuda.empty_cache()`` once.

Order inside the wrapper: original call -> A1 -> cuda synchronize -> A2 -> optional Ref2VA input embedding release -> A3. Exceptions are never swallowed. The wrapper is an INSTANCE attribute of the transformer (the class is not
changed); an instance attribute that is not this module's own is never touched. Installing twice on one instance replaces the wrapper.

The node ``H3TextVisionBoundary`` (clip, mode off | a1_a2_a3) passes the CLIP through. The workflow wires  H3QwenVBARWatermarkLimit -> this node -> H3FinalLayerPreGate ->
MiniMaxH3ImageToVideo  so that the wrapper is installed before the text encode (a data dependence). The record of the run (A1 bytes, A2 pages / mixed / evicted / guard / thread, the reserved VRAM
around A3, the time of every stage) stays in this process, one record per execution of the node, and the Apply Planned H3 Backend writes it into the manifest of the sampler
request as ``text_vision_boundary`` (the way it writes the PreGate's).

No CUDA in the process (a CPU run): nothing is installed, ``status: not_run`` with the reason is recorded and the node passes.

No source fingerprint or reviewed-version gate is used. The target and live VBAR checks still apply.
'''

import contextlib
import contextvars
import logging
import threading
import time

import torch

from comfy_api.latest import io

LOG_PREFIX = '[H3 Sampling Planner]'
NODE_ID = 'H3TextVisionBoundary'
# Saved workflow value shared with the frontend and calibration rules.
MODE_OFF, MODE_ON = 'off', 'a1_a2_a3'
MODES = (MODE_ON, MODE_OFF)
FLAGS_OF_MODE = {MODE_OFF: (), MODE_ON: ('a1', 'a2', 'a3')}
PAGE_SIZE = 32 * 1024 ** 2
ALL_FLAGS = ('a1', 'a2', 'a3')
MIB = 1 << 20
MARKER = '_h3_text_vision_boundary'
ORIGINAL = '_h3_text_vision_original'

_LAST = []                   # the record of the last execution of the node in this process
_LOCK = threading.Lock()
_REF = contextvars.ContextVar('h3_ref_embedding_release', default=None)


class TextVisionBoundaryError(RuntimeError):
    pass


def last_record():
    '''The record of the last execution of the node in this process (a copy of the top level; the calls list is shared with the live wrapper), or None.'''
    with _LOCK:
        return dict(_LAST[0]) if _LAST else None


def reset():
    '''Forget the record (tests).'''
    with _LOCK:
        del _LAST[:]


def _set_last(record):
    with _LOCK:
        _LAST[:] = [record]


# Target model
def find_transformer(clip):
    '''The MiniMaxQwen3VL of the MiniMax H3 text encoder (the conditions of qwen_range_w2.find_qwen), or TextVisionBoundaryError.'''
    model = getattr(clip, 'cond_stage_model', None)
    model_type = type(model)
    if model is None or model_type.__name__ != 'MiniMaxH3TEModel_' or model_type.__module__ != 'comfy.text_encoders.minimax':
        raise TextVisionBoundaryError('%s text vision boundary requires the MiniMaxH3TEModel_ CLIP of comfy.text_encoders.minimax' % LOG_PREFIX)
    patcher = getattr(clip, 'patcher', None)
    if (patcher is None or getattr(patcher, 'model', None) is not model or not getattr(patcher, 'is_clip', False)
            or not callable(getattr(patcher, 'is_dynamic', None)) or not patcher.is_dynamic()):
        raise TextVisionBoundaryError('%s text vision boundary requires the dynamic CLIP patcher (DynamicVRAM)' % LOG_PREFIX)
    name = getattr(model, 'clip', None)
    inner = getattr(model, name, None) if isinstance(name, str) else None
    transformer = getattr(inner, 'transformer', None)
    if type(transformer).__name__ != 'MiniMaxQwen3VL':
        raise TextVisionBoundaryError('%s text vision boundary requires the MiniMaxH3TEModel_ -> MiniMaxQwen3VL path' % LOG_PREFIX)
    qwen = getattr(transformer, 'model', None)
    if type(qwen).__name__ != 'Llama2_':
        raise TextVisionBoundaryError('%s text vision boundary could not identify the inner Llama2_' % LOG_PREFIX)
    return transformer


# Memory measurements
def _aimdo_mib():
    try:
        import comfy_aimdo.control as ctl
        return int(ctl.get_total_vram_usage()) / MIB
    except Exception:  # noqa: BLE001 - a reading, not a control; a missing value is recorded as None
        return None


def _snap(clock):
    aimdo = _aimdo_mib()
    return {'t': clock(), 'allocated_mib': round(torch.cuda.memory_allocated() / MIB, 3), 'reserved_mib': round(torch.cuda.memory_reserved() / MIB, 3),
            'aimdo_mib': None if aimdo is None else round(aimdo, 3)}


def _stage(call, name, clock, fn):
    rec = {'name': name, 'before': _snap(clock)}
    call['stages'].append(rec)
    t0 = time.perf_counter()
    try:
        return fn()
    finally:
        rec['s'] = round(time.perf_counter() - t0, 6)
        rec['after'] = _snap(clock)


# A1: Release per-image DeepStack tensors
def _tensor_bytes(t):
    return int(t.numel()) * int(t.element_size())


def a1_drop_deepstack(embeds_info, deepstack, rec):
    '''Replace every image's ``extra`` by a new dict without its DeepStack tensors. Nothing is changed unless there are 2 or more images and every
    per-image tensor is a different object from the ones ``build_image_inputs`` returned (the concatenation made copies).'''
    images = [e for e in embeds_info if e.get('type') == 'image']
    rec['n_images'] = len(images)
    if len(images) < 2:
        rec['applied'] = False
        rec['reason'] = 'fewer than 2 images'
        return False
    if deepstack is None:
        rec['applied'] = False
        rec['reason'] = 'build_image_inputs returned no deepstack'
        return False
    returned = {id(t) for t in deepstack}
    dropped = {}
    for e in images:
        extra = e.get('extra')
        if not isinstance(extra, dict) or 'deepstack' not in extra:
            raise TextVisionBoundaryError('%s text vision boundary A1: an image embeds_info entry has no extra dict with a deepstack key (%s)' % (LOG_PREFIX, type(extra).__name__))
        ds = extra['deepstack']
        if ds is None:
            raise TextVisionBoundaryError('%s text vision boundary A1: an image already has deepstack=None' % LOG_PREFIX)
        for t in ds:
            if id(t) in returned:
                rec['applied'] = False
                rec['reason'] = 'a per-image deepstack tensor is the same object as a returned one (no duplicate to free)'
                return False
            dropped[id(t)] = t
    rec['dropped_tensors'] = len(dropped)
    rec['dropped_bytes'] = sum(_tensor_bytes(t) for t in dropped.values())
    del dropped, ds
    for e in images:
        e['extra'] = {**e['extra'], 'deepstack': None}
    rec['applied'] = True
    return True


# A2: Evict vision-only VBAR pages
def allocation_range(allocation):
    '''(vbar, address, size) -> page range dict; None when it is not a valid allocation (the copy of qwen_range_w2.allocation_range).'''
    if allocation is None or not isinstance(allocation, (tuple, list)) or len(allocation) != 3:
        return None
    vbar, address, size = allocation
    if vbar is None or address is None or size is None:
        return None
    offset = int(address - vbar.base_addr)
    size = int(size)
    if offset < 0 or size <= 0:
        return None
    return {'offset_bytes': offset, 'size_bytes': size, 'first_page': offset // PAGE_SIZE, 'last_page': (offset + size - 1) // PAGE_SIZE}


def page_set(allocation):
    info = allocation_range(allocation)
    return set() if info is None else set(range(info['first_page'], info['last_page'] + 1))


def page_runs(pages):
    '''Sorted [first, last] runs of consecutive pages.'''
    merged = []
    for page in sorted(pages):
        if merged and page == merged[-1][1] + 1:
            merged[-1][1] = page
        else:
            merged.append([page, page])
    return merged


def is_vision_name(name):
    return name == 'visual' or name.startswith('visual.')


def collect_pages(transformer):
    '''Walk every module's ``_v`` and ``_v_block``; return (vbar, vision_pages, other_pages, n_allocations). Raises when none, malformed, or in 2 VBARs.'''
    vbar = None
    vision, other = set(), set()
    n = 0
    for name, module in transformer.named_modules():
        for attr in ('_v', '_v_block'):
            allocation = getattr(module, attr, None)
            if allocation is None:
                continue
            if allocation_range(allocation) is None:
                raise TextVisionBoundaryError('%s text vision boundary A2: module %r has a malformed %s allocation' % (LOG_PREFIX, name, attr))
            if vbar is None:
                vbar = allocation[0]
            elif allocation[0] is not vbar:
                raise TextVisionBoundaryError('%s text vision boundary A2 requires all allocations in one ModelVBAR (module %r %s is in another)' % (LOG_PREFIX, name, attr))
            (vision if is_vision_name(name) else other).update(page_set(allocation))
            n += 1
    if vbar is None:
        raise TextVisionBoundaryError('%s text vision boundary A2: no VBAR allocation found on the transformer' % LOG_PREFIX)
    return vbar, vision, other, n


REQUIRED_VBAR_API = ('fault', 'unpin', 'get_residency', 'set_watermark', 'get_watermark', 'loaded_size', 'get_nr_pages')


def _snapshot(vbar):
    flags = vbar.get_residency()
    return flags, {i for i, v in enumerate(flags) if v & 1}, {i for i, v in enumerate(flags) if v & 2}


def _unpin_all(vbar, refs):
    first_error = None
    for address, size in reversed(refs):
        try:
            vbar.unpin(address, size)
        except BaseException as exc:  # noqa: BLE001 - every pin is attempted; the first error is returned
            if first_error is None:
                first_error = exc
    return first_error


def guarded_sweep(vbar, freeable, rec):
    '''The guarded sweep of qwen_range_w2.StockGuardedSweepWindow._evict for ``freeable`` (resident, unpinned pages), as one function.
    The caller has checked that nothing is pinned. Raises TextVisionBoundaryError on any mismatch; the watermark is restored and the guards released first.'''
    _, resident_before, pinned_before = _snapshot(vbar)
    if freeable - (resident_before - pinned_before):
        raise TextVisionBoundaryError('%s text vision boundary A2: freeable pages are not all resident and unpinned' % LOG_PREFIX)
    loaded_before = int(vbar.loaded_size())
    watermark = int(vbar.get_watermark())            # pages; set_watermark takes bytes
    if max(freeable) >= watermark:
        raise TextVisionBoundaryError('%s text vision boundary A2: a freeable page (%d) is at or above the watermark %d' % (LOG_PREFIX, max(freeable), watermark))
    low = min(freeable)
    protect = {p for p in resident_before if low <= p < watermark and p not in pinned_before} - freeable
    rec['guard_pages'] = len(protect)
    rec['watermark_pages'] = watermark
    guards, failure = [], None
    try:
        for first, last in page_runs(protect):
            address = vbar.base_addr + first * PAGE_SIZE
            size = (last - first + 1) * PAGE_SIZE
            if vbar.fault(address, size) is None:
                raise TextVisionBoundaryError('%s text vision boundary A2: could not pin the pages to keep (%d..%d): the VBAR is under memory pressure' % (LOG_PREFIX, first, last))
            guards.append((address, size))
        _, resident_guarded, pinned_guarded = _snapshot(vbar)
        sweep = {p for p in resident_guarded if low <= p < watermark} - pinned_guarded
        if (resident_guarded != resident_before or pinned_guarded != (pinned_before | protect)
                or int(vbar.get_watermark()) != watermark or sweep != freeable):
            raise TextVisionBoundaryError('%s text vision boundary A2: guard mismatch before the sweep: would free %s, expected %s' % (LOG_PREFIX, sorted(sweep)[:16], sorted(freeable)[:16]))
        # Nothing between the two calls.
        try:
            vbar.set_watermark(low * PAGE_SIZE)
        finally:
            vbar.set_watermark(watermark * PAGE_SIZE)
    except BaseException as exc:  # noqa: BLE001 - guards and watermark are put right whatever happened, then it is raised again
        failure = exc
    unpin_error = _unpin_all(vbar, guards)           # after the watermark is back, so releasing a guard frees nothing
    try:
        restored = int(vbar.get_watermark()) == watermark
    except BaseException:  # noqa: BLE001
        restored = False
    problem = None
    if not restored:
        problem = 'the watermark was not restored to %d pages after the sweep' % watermark
    elif unpin_error is not None:
        problem = 'a guard pin could not be released after the sweep: %r' % (unpin_error,)
    rec['watermark_restored'] = restored
    if failure is not None:
        raise failure
    if problem:
        raise TextVisionBoundaryError('%s text vision boundary A2: %s' % (LOG_PREFIX, problem))
    torch.cuda.synchronize()                         # a CUDA error left by the unmap surfaces here
    _, resident_after, pinned_after = _snapshot(vbar)
    freed = resident_before - resident_after
    loaded_after = int(vbar.loaded_size())
    watermark_after = int(vbar.get_watermark())
    rec['freed_pages'] = len(freed)
    if (freed != freeable or resident_after - resident_before or pinned_after != pinned_before
            or loaded_before - loaded_after != len(freeable) * PAGE_SIZE or watermark_after != watermark):
        raise TextVisionBoundaryError('%s text vision boundary A2: eviction mismatch: freed=%s expected=%s appeared=%s pins_changed=%s loaded_delta=%d watermark=%d (was %d)' % (
            LOG_PREFIX, sorted(freed)[:16], sorted(freeable)[:16], sorted(resident_after - resident_before)[:16], sorted(pinned_after ^ pinned_before)[:16],
            loaded_before - loaded_after, watermark_after, watermark))
    return freed


def evict_vision_only(transformer, rec):
    '''Free the VBAR pages that hold only vision-tower weights. Mixed pages (vision and other weights) are kept.'''
    t0 = time.perf_counter()
    rec['thread'] = threading.get_ident()
    rec['thread_name'] = threading.current_thread().name
    vbar, vision, other, n_alloc = collect_pages(transformer)
    for name in REQUIRED_VBAR_API:
        if not callable(getattr(vbar, name, None)):
            raise TextVisionBoundaryError('%s text vision boundary A2 requires the model-scoped ModelVBAR.%s API' % (LOG_PREFIX, name))
    if getattr(vbar, 'base_addr', None) is None:
        raise TextVisionBoundaryError('%s text vision boundary A2 requires ModelVBAR.base_addr' % LOG_PREFIX)
    mixed = vision & other
    vision_only = vision - other
    rec.update({'n_allocations': n_alloc, 'vision_pages': len(vision), 'other_pages': len(other), 'mixed_pages': len(mixed),
                'vision_only_pages': len(vision_only), 'vision_only_runs': page_runs(vision_only), 'mixed_runs': page_runs(mixed),
                'vision_runs': page_runs(vision), 'other_runs_count': len(page_runs(other))})
    flags, resident, pinned = _snapshot(vbar)
    rec['vbar_nr_pages'] = len(flags)
    rec['resident_pages_before'] = len(resident)
    if pinned:
        raise TextVisionBoundaryError('%s text vision boundary A2: %d pages are pinned before the sweep (owner unknown, not touched): %s' % (LOG_PREFIX, len(pinned), sorted(pinned)[:8]))
    freeable = vision_only & (resident - pinned)
    rec['freeable_pages'] = len(freeable)
    rec['freeable_runs'] = page_runs(freeable)
    rec['watermark_pages'] = int(vbar.get_watermark())
    if not freeable:
        rec.update({'evicted_pages': 0, 'evicted_mib': 0, 'guard_pages': 0, 's': round(time.perf_counter() - t0, 6)})
        return set()
    freed = guarded_sweep(vbar, freeable, rec)
    rec['evicted_pages'] = len(freed)
    rec['evicted_mib'] = len(freed) * PAGE_SIZE / MIB
    rec['loaded_size_after'] = int(vbar.loaded_size())
    rec['s'] = round(time.perf_counter() - t0, 6)
    return freed


@contextlib.contextmanager
def reference_scope(clip, records):
    """Only the Ref2VA call that already has our A2 wrapper may release input embeddings."""
    try:
        transformer = find_transformer(clip)
    except TextVisionBoundaryError:
        transformer = None
    if (not getattr(getattr(transformer, 'build_image_inputs', None), MARKER, False)
            or getattr(clip.cond_stage_model, 'comfy_writable', False)):
        yield
        return
    request = dict(thread=threading.get_ident(), transformer=transformer, clip=clip, records=records)
    token = _REF.set(request)
    try:
        yield
    finally:
        request.clear()
        _REF.reset(token)


def _embedding_pages(clip, transformer, embeds):
    """Derive ownership from every allocation in the CLIP, including aliases outside Qwen."""
    model = clip.cond_stage_model
    target = transformer.model.embed_tokens
    if (not torch.is_tensor(embeds) or embeds.ndim != 3 or embeds.shape[1] <= 1
            or embeds.shape[-1] != target.embedding_dim or embeds.device != clip.patcher.load_device
            or transformer.get_input_embeddings() is not target):
        return None
    vbar = clip.patcher._vbar_get()
    if vbar is None or getattr(target, '_v', None) is None:
        return None
    name_expected = model.clip + '.transformer.model.embed_tokens'
    own, other = set(), set()
    for name, module in model.named_modules(remove_duplicate=False):
        for attr in ('_v', '_v_block'):
            allocation = getattr(module, attr, None)
            if allocation is None:
                continue
            if allocation_range(allocation) is None or allocation[0] is not vbar:
                return None
            pages = page_set(allocation)
            if name == name_expected and module is target:
                if attr == '_v':  # a larger grouping range alone does not prove ownership
                    own.update(pages)
            else:
                other.update(pages)
    return vbar, own, other


def _release_embedding(clip, transformer, embeds, rec):
    # Qwen3VL.forward passes these same embeds to Llama2_.forward, bypassing
    # embed_tokens. A2 has already synchronized. Keep mixed or uncertain pages.
    rec.update(status='unknown', evicted_pages=0, evicted_mib=0)
    try:
        found = _embedding_pages(clip, transformer, embeds)
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return
    if found is None:
        return
    vbar, own, other = found
    flags, resident, pinned = _snapshot(vbar)
    if not own or max(own | other) >= len(flags):
        return
    freeable = (own - other) & resident
    rec.update(embedding_pages=len(own), mixed_pages=len(own & other),
               freeable_runs=page_runs(freeable), resident_pages_before=len(resident))
    if pinned or (freeable and max(freeable) >= int(vbar.get_watermark())):
        rec['status'] = 'protected'
        return
    if not freeable:
        rec['status'] = 'nothing_resident'
        return
    # From the first possible pin onwards a failure must abort the call.
    rec['status'] = 'error'
    freed = guarded_sweep(vbar, freeable, rec)
    rec.update(status='released', evicted_pages=len(freed), evicted_mib=len(freed) * PAGE_SIZE / MIB)


# Install the instance wrapper
def _normalize_flags(flags):
    flags = set(flags or ())
    unknown = flags - set(ALL_FLAGS)
    if unknown:
        raise TextVisionBoundaryError('%s text vision boundary: unknown flags %s' % (LOG_PREFIX, sorted(unknown)))
    return flags


def install_on_transformer(transformer, flags, record, clock=None):
    '''Put the wrapper on ``transformer.__dict__['build_image_inputs']`` (replacing an earlier wrapper of this module; a foreign instance override is refused).'''
    clock = clock or time.perf_counter
    flags = _normalize_flags(flags)
    current = transformer.__dict__.get('build_image_inputs')
    if current is None:
        original = type(transformer).build_image_inputs.__get__(transformer)
    elif getattr(current, MARKER, False):
        original = getattr(current, ORIGINAL)
        record['reinstalled'] = True
    else:
        raise TextVisionBoundaryError('%s text vision boundary: build_image_inputs already has a foreign instance override; refusing to wrap it' % LOG_PREFIX)
    record['flags'] = sorted(flags)
    record.setdefault('calls', [])

    def build_image_inputs(embeds, embeds_info):
        call = {'n': len(record['calls']) + 1, 'thread': threading.get_ident(), 'stages': [], 't_start': clock()}
        record['calls'].append(call)
        try:
            result = _stage(call, 'orig', clock, lambda: original(embeds, embeds_info))
            deepstack = result[2]
            if 'a1' in flags:
                call['a1'] = {}
                _stage(call, 'a1', clock, lambda: a1_drop_deepstack(embeds_info, deepstack, call['a1']))
            if flags & {'a2', 'a3'}:
                _stage(call, 'sync', clock, lambda: torch.cuda.synchronize())
            if 'a2' in flags:
                call['a2'] = {}
                _stage(call, 'a2', clock, lambda: evict_vision_only(transformer, call['a2']))
                request = _REF.get()
                if (request and request.get('transformer') is transformer
                        and request.get('thread') == threading.get_ident() and deepstack is not None):
                    entry = call['ref_embedding'] = {}
                    request['records'].append(entry)
                    _stage(call, 'ref_embedding', clock,
                           lambda: _release_embedding(request['clip'], transformer, embeds, entry))
            if 'a3' in flags:
                _stage(call, 'a3', clock, lambda: torch.cuda.empty_cache())
            return result
        except BaseException as exc:  # noqa: BLE001 - recorded, then raised again
            call['error'] = repr(exc)
            raise
        finally:
            call['t_end'] = clock()

    setattr(build_image_inputs, MARKER, True)
    setattr(build_image_inputs, ORIGINAL, original)
    transformer.__dict__['build_image_inputs'] = build_image_inputs
    return build_image_inputs


def uninstall_from_transformer(transformer):
    '''Take this module's wrapper off the instance (True), or leave it alone (False): an instance attribute that is not ours is never touched, and no attribute is not an error.'''
    current = transformer.__dict__.get('build_image_inputs')
    if current is not None and getattr(current, MARKER, False):
        del transformer.__dict__['build_image_inputs']
        return True
    return False


def _cuda_available():
    return bool(torch.cuda.is_available())


def apply(clip, mode, clock=None):
    '''The work of the node for one execution: returns its record (also kept as last_record()). mode on: the target is checked and the wrapper is installed. mode off: our wrapper is taken off when there is one (no target found: nothing to take off). No CUDA: nothing is installed, status not_run. Raises TextVisionBoundaryError.'''
    if mode not in MODES:
        raise TextVisionBoundaryError('%s text vision boundary: mode must be one of %s, got %r' % (LOG_PREFIX, ', '.join(MODES), mode))
    flags = FLAGS_OF_MODE[mode]
    record = {'node': NODE_ID, 'mode': mode, 'flags': list(flags), 'time': time.time(), 'status': 'failed', 'calls': [], 'cuda': None}
    _set_last(record)
    if mode == MODE_OFF:
        try:
            removed = uninstall_from_transformer(find_transformer(clip))
            record.update({'status': 'off', 'removed_wrapper': removed})
        except TextVisionBoundaryError as exc:
            record.update({'status': 'off', 'removed_wrapper': False, 'note': 'no H3 text encoder target: nothing to take off (%s)' % exc})
        return record
    record['cuda'] = _cuda_available()
    if not record['cuda']:
        record.update({'status': 'not_run', 'reason': 'CUDA is unavailable. Skipping DeepStack cleanup, vision page release and cache release.'})
        logging.warning('%s H3 Text Vision Boundary: %s', LOG_PREFIX, record['reason'])
        return record
    transformer = find_transformer(clip)
    record['transformer_id'] = hex(id(transformer))
    install_on_transformer(transformer, flags, record, clock)
    record['status'] = 'installed'
    logging.info('%s H3 Text Vision Boundary: DeepStack cleanup, vision page release and cache release installed on build_image_inputs', LOG_PREFIX)
    return record


class H3TextVisionBoundary(io.ComfyNode):
    '''Release temporary vision memory before the language layers and pass CLIP through.'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name='H3 Text Vision Boundary',
            category='MiniMax H3/Planner',
            description=('Release vision memory before Qwen processes text. The saved mode a1_a2_a3 drops duplicate DeepStack tensors, '
                         'frees pages used only by the vision tower and releases unused GPU cache once. Mixed pages stay resident. '
                         'Choose off to disable this cleanup. Unexpected model or VBAR state stops the run.'),
            inputs=[
                io.Clip.Input('clip'),
                io.Combo.Input('mode', options=list(MODES), default=MODE_ON),
            ],
            outputs=[io.Clip.Output()],
            not_idempotent=True,       # the record belongs to one queue: a cached node would leave the record (and the wrapper) of an earlier one
        )

    @classmethod
    def execute(cls, clip, mode=MODE_ON):
        try:
            apply(clip, mode)
        except TextVisionBoundaryError:
            logging.error('%s H3 Text Vision Boundary: stopped', LOG_PREFIX)
            raise
        return io.NodeOutput(clip)
