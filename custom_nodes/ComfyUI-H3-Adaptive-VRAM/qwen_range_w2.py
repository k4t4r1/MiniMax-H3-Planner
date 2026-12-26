# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Qwen VBAR two-layer window (W2) for the MiniMax H3 conditioning prefill, as a custom-node feature.

ComfyUI itself is not changed. The node ``H3QwenVBARRangeW2`` puts wrappers on the instances:

  * ``Llama2_.forward``   : try/finally around the call; pins are released after successful synchronization, or retained in a
                            quarantined window if their safe release cannot be proved.
  * ``layers[i].forward`` : layer 0 starts the window (after checking the call is the KV-less prefill), every layer completes it
                            once its own forward has returned.

Nothing global is replaced. The wrappers act only while the node has enabled them and a ``Llama2_.forward`` call is running.
The window runs on the KV-less prefill, where ``make_prefetch_queue`` returns None, so ``prefetch_queue_pop`` only calls the layer's
core and ComfyUI keeps no pin of its own.

A completed group is freed with the official comfy-aimdo wheel only (``stock_guarded_sweep``). The pages that must stay are pinned for
a moment, the watermark is lowered to the first page of the completed group and put back at once, so ``vbar_set_watermark`` frees exactly
the pages of the group that no other pin holds. A comfy-aimdo that is not the wheel as shipped is refused; there is no other way to free a group and no fallback.
"""

import base64
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import threading

import torch

LOG_TAG = 'H3_QWEN_VBAR_W2'
PAGE_SIZE = 32 * 1024 ** 2
STATE_ATTR = '_h3_qwen_range_w2_state'
LAYERS = 50
_REFERENCE_WINDOW = contextvars.ContextVar('h3_qwen_reference_window', default=None)
BACKEND_STOCK = 'stock_guarded_sweep'
BACKENDS = (BACKEND_STOCK,)             # the node keeps the input so that a workflow naming another backend stops at validation


class QwenRangeW2Error(RuntimeError):
    pass


class QwenRangeW2Poisoned(QwenRangeW2Error):
    """The VBAR was left in a state the window could not verify (synchronization, watermark, or pin release)."""


def _error_summary(error):
    """Diagnostics cannot replace the exception they describe."""
    try:
        return f'{type(error).__name__}: {error}'
    except BaseException:  # noqa: BLE001 - even a broken exception formatter is only diagnostic
        return type(error).__name__


def _note_cleanup_error(primary, cleanup_error):
    try:
        primary.add_note('Qwen VBAR W2 cleanup also failed: ' + _error_summary(cleanup_error))
    except BaseException:  # noqa: BLE001 - preserve the primary exception even if add_note fails
        pass



def _allocation_bounds(allocation):
    """Validate the current allocation without constructing an unused log record."""
    if allocation is None or not isinstance(allocation, (tuple, list)) or len(allocation) != 3:
        return None
    vbar, address, size = allocation
    if vbar is None or address is None or size is None:
        return None
    offset = int(address - vbar.base_addr)
    size = int(size)
    if offset < 0 or size <= 0:
        return None
    return offset, size, offset // PAGE_SIZE, (offset + size - 1) // PAGE_SIZE


def allocation_range(allocation):
    info = _allocation_bounds(allocation)
    if info is None:
        return None
    offset, size, first_page, last_page = info
    return {
        'vbar_id': hex(id(allocation[0])),
        'offset_bytes': offset,
        'size_bytes': size,
        'end_bytes': offset + size,
        'first_page': first_page,
        'last_page': last_page,
    }


def page_set(allocation):
    info = _allocation_bounds(allocation)
    if info is None:
        return set()
    return set(range(info[2], info[3] + 1))


def page_runs(pages):
    """Sorted [first, last] runs of consecutive pages."""
    merged = []
    for page in sorted(pages):
        if merged and page == merged[-1][1] + 1:
            merged[-1][1] = page
        else:
            merged.append([page, page])
    return merged


class StockGuardedSweepWindow:
    """One current group and one prefetched group on the official comfy-aimdo wheel.

    Groups are two layers by default, one for a scoped H3 reference prefill.

    A completed group is freed by a guarded lowering of the watermark. ``vbar_set_watermark`` frees the unpinned resident pages of
    [new watermark, old watermark) and nothing else, and raising it only moves the bound (model-vbar.c of 0.5.6 and 0.6.0). So every
    resident page of that interval that must stay is pinned first (a fault of a resident page allocates nothing and keeps its serial),
    the watermark goes down to the first page to free and straight back up, and the guards are released. The freed pages are the pages
    of the group no other pin holds.
    """

    group_size = 2
    reference_stats = None
    backend = BACKEND_STOCK
    required_api = ('fault', 'unpin', 'get_residency', 'set_watermark', 'get_watermark', 'loaded_size', 'get_nr_pages')

    def __init__(self, layers, device):
        if len(layers) != LAYERS:
            raise QwenRangeW2Error(f'Qwen VBAR W2 expected {LAYERS} layers, got {len(layers)}')
        self.layers = list(layers)
        self.device = device
        self.vbar = None
        self.allocations = []
        self.layer_pages = []
        self.active = {}
        self.uncertain_unpins = []  # attempted releases that raised; never retry an ambiguously consumed pin
        self.cleanup_blocked = None  # a failed cleanup sync retains active ownership until process restart
        self.enabled = True
        self.poisoned = None
        self.thread = threading.get_ident()

        for layer_index, layer in enumerate(self.layers):
            ranges = {}
            pages = set()
            for module in layer.modules():
                allocation = getattr(module, '_v', None)
                info = _allocation_bounds(allocation)
                if info is None:
                    continue
                current_vbar = allocation[0]
                if self.vbar is None:
                    self.vbar = current_vbar
                if current_vbar is not self.vbar:
                    raise QwenRangeW2Error('Qwen VBAR W2 requires all layer allocations in one ModelVBAR')
                key = (int(allocation[1]), int(allocation[2]))
                ranges[key] = allocation
                pages.update(range(info[2], info[3] + 1))
            block_pages = page_set(getattr(layer, '_v_block', None))
            if not ranges or not block_pages or pages != block_pages:
                raise QwenRangeW2Error(f'Qwen VBAR W2 could not prove complete layer range coverage at layer {layer_index}')
            self.allocations.append(list(ranges.values()))
            self.layer_pages.append(pages)

        for name in self.required_api:
            if self.vbar is None or not callable(getattr(self.vbar, name, None)):
                raise QwenRangeW2Error(f'Qwen VBAR W2 ({self.backend}) requires the model-scoped ModelVBAR.{name} API')

    def _page_set(self, start, end):
        pages = set()
        for index in range(start, min(end, len(self.layers))):
            pages.update(self.layer_pages[index])
        return pages

    def _snapshot(self):
        flags = self.vbar.get_residency()
        return flags, {i for i, value in enumerate(flags) if value & 1}, {i for i, value in enumerate(flags) if value & 2}

    def _emit(self, event, *, snapshot=None, **data):
        flags, resident, pinned = self._snapshot() if snapshot is None else snapshot
        record = {
            'event': event,
            'model_vbar_id': hex(id(self.vbar)),
            'vbar_nr_pages': len(flags),
            'resident_pages': len(resident),
            'pinned_pages': len(pinned),
            **data,
        }
        logging.info('%s %s', LOG_TAG, json.dumps(record, separators=(',', ':')))
        return resident, pinned

    def _unpin_all(self, references):
        """Attempt every (address, size) once in reverse order; return the first error.

        An unpin can consume its pin before raising (for example on writeback).
        Retain an uncertainty record rather than trying that reference again:
        retrying would double-unpin an already consumed, possibly shared page.
        The caller poisons the window and retains it; only successful releases
        are treated as known complete. No exception traceback is stored here.
        """
        first_error = None
        for address, size in reversed(references):
            try:
                self.vbar.unpin(address, size)
            except BaseException as exc:  # noqa: BLE001 - every pin must be attempted, the error is raised by the caller
                self.uncertain_unpins.append((address, size))
                if first_error is None:
                    first_error = exc
        return first_error

    def _check_thread(self):
        """The VBAR has no lock: only the thread that built the window may touch it. Called before any call to the VBAR."""
        if threading.get_ident() != self.thread:
            raise QwenRangeW2Error('Qwen VBAR W2 (stock_guarded_sweep) was entered from another thread; the VBAR has no lock')

    def _pin_group(self, start):
        if start >= len(self.layers) or start in self.active:
            return
        self._check_thread()
        refs = []
        try:
            for index in range(start, min(start + self.group_size, len(self.layers))):
                for allocation in self.allocations[index]:
                    signature = self.vbar.fault(allocation[1], allocation[2])
                    if signature is None:
                        raise MemoryError(f'Qwen VBAR W2 prefetch fault failed for layer {index}')
                    refs.append(allocation)
            expected = self._page_set(start, start + self.group_size)
            snapshot = self._snapshot()
            _, _, pinned = snapshot
            if not expected.issubset(pinned):
                raise QwenRangeW2Error(f'Qwen VBAR W2 prefetch did not pin every expected page in group {start}')
        except BaseException:  # noqa: BLE001 - an interrupt must not leave the pins already taken
            error = self._unpin_all([(allocation[1], allocation[2]) for allocation in refs])
            if error is not None:
                self.poisoned = f'a pin of group {start} could not be released after a failed prefetch: {_error_summary(error)}'
            raise
        self.active[start] = refs
        self._emit('group_pinned', snapshot=snapshot, group_start=start,
                   group_end=min(start + self.group_size, len(self.layers)) - 1,
                   expected_pages=sorted(expected))

    def start(self):
        try:
            self._before_start()
            self._pin_group(0)
            self._pin_group(self.group_size)
        except BaseException as primary:  # noqa: BLE001 - preserve interrupts as well as model errors
            try:
                self.cleanup()
            except BaseException as cleanup_error:  # noqa: BLE001
                _note_cleanup_error(primary, cleanup_error)
            raise

    def complete_layer(self, layer_index):
        if layer_index % self.group_size != self.group_size - 1:
            return
        start = layer_index - self.group_size + 1
        self._check_thread()
        refs = self.active.get(start)
        if refs is None:
            raise QwenRangeW2Error(f'Qwen VBAR W2 missing pinned current group {start}')

        if getattr(self.device, 'type', None) == 'cuda':
            torch.cuda.synchronize(self.device)
        error = self._unpin_all([(allocation[1], allocation[2]) for allocation in refs])
        # Synchronization succeeded and every reference was either released or
        # moved to uncertain_unpins. A failed sync leaves this group in active
        # so the outer cleanup can still account for all outstanding pins.
        del self.active[start]
        if error is not None:
            self.poisoned = f'a pin of group {start} could not be released: {_error_summary(error)}'
            raise QwenRangeW2Poisoned(f'Qwen VBAR W2 {self.poisoned}') from error
        self._evict(start, self._page_set(start, start + self.group_size))
        self._pin_group(start + 2 * self.group_size)
        if self.reference_stats is not None:
            self.reference_stats['completed_layers'] += self.group_size

    def cleanup(self):
        if not self.active:
            return
        self._check_thread()
        if self.cleanup_blocked is not None:
            raise QwenRangeW2Poisoned(f'Qwen VBAR W2 cleanup is quarantined: {self.cleanup_blocked}. Restart ComfyUI.')
        try:
            if getattr(self.device, 'type', None) == 'cuda':
                torch.cuda.synchronize(self.device)
        except BaseException as error:  # noqa: BLE001 - ownership stays intact until a safe release is possible
            self.cleanup_blocked = 'cleanup synchronization failed; active pins retained: ' + _error_summary(error)
            self.poisoned = self.poisoned or self.cleanup_blocked
            raise
        error = None
        for start in sorted(self.active, reverse=True):
            failed = self._unpin_all([(allocation[1], allocation[2]) for allocation in self.active[start]])
            del self.active[start]
            if error is None:
                error = failed
        if error is not None:
            self.poisoned = f'a pin of the window could not be released: {_error_summary(error)}'
            raise QwenRangeW2Poisoned(f'Qwen VBAR W2 {self.poisoned}') from error
        self._emit('cleanup_unpinned')

    def _before_start(self):
        """Checks before the first pin: nothing pinned yet, and every layer page below the watermark."""
        _, _, pinned = self._snapshot()
        if pinned:
            raise QwenRangeW2Error(f'Qwen VBAR W2 (stock_guarded_sweep) found pages pinned before the window started: {sorted(pinned)[:8]}')
        watermark = int(self.vbar.get_watermark())      # pages
        last_page = max(max(pages) for pages in self.layer_pages)
        if watermark <= last_page:
            raise QwenRangeW2Error(
                f'Qwen VBAR W2 (stock_guarded_sweep) needs every layer page below the watermark: watermark {watermark} pages, last layer page {last_page}')

    def _evict(self, start, current_pages):
        """Free the pages of the completed (already unpinned) group that no other pin holds; stop on any mismatch."""
        vbar = self.vbar
        self._check_thread()
        _, resident_before, pinned_before = self._snapshot()
        freeable = current_pages & (resident_before - pinned_before)
        retained = current_pages & pinned_before
        loaded_before = int(vbar.loaded_size())
        watermark = int(vbar.get_watermark())            # pages; set_watermark takes bytes
        protect = set()

        if freeable:
            if max(freeable) >= watermark:
                raise QwenRangeW2Error(
                    f'Qwen VBAR W2 (stock_guarded_sweep) found a resident page of group {start} at or above the watermark {watermark}')
            low = min(freeable)
            protect = {page for page in resident_before if low <= page < watermark and page not in pinned_before} - freeable
            guards = []
            failure = None
            try:
                for first_page, last_page in page_runs(protect):
                    address = vbar.base_addr + first_page * PAGE_SIZE
                    size = (last_page - first_page + 1) * PAGE_SIZE
                    if vbar.fault(address, size) is None:
                        raise QwenRangeW2Error(
                            f'Qwen VBAR W2 (stock_guarded_sweep) could not pin the pages to keep ({first_page}..{last_page}): the VBAR is under memory pressure')
                    guards.append((address, size))
                _, resident_guarded, pinned_guarded = self._snapshot()
                sweep = {page for page in resident_guarded if low <= page < watermark} - pinned_guarded
                if (resident_guarded != resident_before or pinned_guarded != (pinned_before | protect)
                        or int(vbar.get_watermark()) != watermark or sweep != freeable):
                    raise QwenRangeW2Error(
                        f'Qwen VBAR W2 (stock_guarded_sweep) guard mismatch before the sweep of group {start}: would free {sorted(sweep)}, expected {sorted(freeable)}')
                # Nothing between the two calls: no allocation, no CUDA call, no logging.
                try:
                    vbar.set_watermark(low * PAGE_SIZE)
                finally:
                    vbar.set_watermark(watermark * PAGE_SIZE)
            except BaseException as exc:  # noqa: BLE001 - the guards are released and the watermark is checked whatever happened, then it is raised again
                failure = exc
            unpin_error = self._unpin_all(guards)       # after the watermark is back, so releasing a guard frees nothing
            try:
                restored = int(vbar.get_watermark()) == watermark
            except BaseException:  # noqa: BLE001
                restored = False
            if not restored:
                self.poisoned = f'the watermark was not restored to {watermark} pages after the sweep of group {start}'
            elif unpin_error is not None:
                self.poisoned = f'a guard pin could not be released after the sweep of group {start}: {_error_summary(unpin_error)}'
            if failure is not None:
                raise failure
            if self.poisoned:
                raise QwenRangeW2Poisoned(f'Qwen VBAR W2 (stock_guarded_sweep) {self.poisoned}')

        if getattr(self.device, 'type', None) == 'cuda':
            torch.cuda.synchronize(self.device)          # a CUDA error left by the unmap surfaces here
        snapshot = self._snapshot()
        _, resident_after, pinned_after = snapshot
        freed = resident_before - resident_after
        still_resident = current_pages & resident_after
        loaded_after = int(vbar.loaded_size())
        watermark_after = int(vbar.get_watermark())
        self._emit('group_evicted', snapshot=snapshot, group_start=start,
                   group_end=start + self.group_size - 1,
                   expected_layer_pages=sorted(current_pages),
                   retained_for_pinned_overlap=sorted(retained),
                   evicted_bytes=len(freed) * PAGE_SIZE,
                   still_resident_layer_pages=sorted(still_resident),
                   backend=self.backend,
                   watermark_pages=watermark_after,
                   guard_pages=len(protect))
        if (freed != freeable or resident_after - resident_before or pinned_after != pinned_before or still_resident != retained
                or loaded_before - loaded_after != len(freeable) * PAGE_SIZE or watermark_after != watermark):
            raise QwenRangeW2Error(
                f'Qwen VBAR W2 (stock_guarded_sweep) eviction mismatch in group {start}: freed={sorted(freed)}, expected={sorted(freeable)}, '
                f'appeared={sorted(resident_after - resident_before)}, pins_changed={sorted(pinned_after ^ pinned_before)}, '
                f'loaded_size_delta={loaded_before - loaded_after}, watermark={watermark_after} (was {watermark})'
            )


def _record_hashes(distribution):
    """{relative path: sha256 hex} of the RECORD of an installed wheel."""
    hashes = {}
    for entry in distribution.files or ():
        digest = getattr(entry, 'hash', None)
        if digest is not None and digest.mode == 'sha256':
            padded = digest.value + '=' * (-len(digest.value) % 4)
            hashes[str(entry).replace('\\', '/')] = base64.urlsafe_b64decode(padded).hex()
    return hashes


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stock_identity():
    """What comfy-aimdo is loaded, checked against the RECORD of its own wheel; QwenRangeW2Error when it is not the wheel as shipped.

    No version is pinned: the files must be the ones the installed wheel recorded, and the native library must not export the local
    range-eviction extension. Returns the identity for the log and the manifest.
    """
    import importlib.metadata
    import comfy_aimdo.control
    import comfy_aimdo.model_vbar

    try:
        distribution = importlib.metadata.distribution('comfy-aimdo')
    except importlib.metadata.PackageNotFoundError as exc:
        raise QwenRangeW2Error('Qwen VBAR W2 (stock_guarded_sweep) could not find the installed comfy-aimdo distribution') from exc
    recorded = _record_hashes(distribution)
    package_dir = os.path.dirname(os.path.abspath(comfy_aimdo.model_vbar.__file__))
    lib = comfy_aimdo.control.lib
    lib_path = getattr(lib, '_name', None)
    if lib is None or not lib_path:
        raise QwenRangeW2Error('Qwen VBAR W2 (stock_guarded_sweep) found no loaded comfy-aimdo native library')
    lib_path = os.path.abspath(lib_path)
    checked = {}
    for path in (os.path.join(package_dir, 'model_vbar.py'), lib_path):
        # samefile, not a string comparison: the library path is resolved (real case, links followed), __file__ keeps the sys.path spelling
        if not os.path.isfile(path) or not os.path.samefile(os.path.dirname(path), package_dir):
            raise QwenRangeW2Error(f'Qwen VBAR W2 (stock_guarded_sweep) expected {os.path.basename(path)} in {package_dir}, loaded from {os.path.dirname(path)}')
        key = 'comfy_aimdo/' + os.path.basename(path)
        actual = _sha256(path)
        if recorded.get(key) != actual:
            raise QwenRangeW2Error(
                f'Qwen VBAR W2 (stock_guarded_sweep) requires the official comfy-aimdo wheel: {key} is {actual}, its RECORD says {recorded.get(key)}')
        checked[key] = actual
    if hasattr(lib, 'vbar_evict_range'):
        raise QwenRangeW2Error('Qwen VBAR W2 (stock_guarded_sweep) requires the official comfy-aimdo wheel: the loaded library exports vbar_evict_range')
    version = distribution.version
    return {'version': version, 'package_dir': package_dir, 'sha256': checked}


class _State:
    def __init__(self):
        self.enabled = False
        self.backend = BACKEND_STOCK
        self.armed = False          # inside a Llama2_.forward call of an enabled instance
        self.session = None         # the window of that call
        self.quarantined_session = None  # retains uncertain ownership after failure; never reused or blindly released
        self.poisoned = None        # why this instance refuses further windows (restart ComfyUI)
        self.call_lock = threading.Lock()  # a live VBAR session belongs to exactly one forward call


def find_qwen(clip, backend=BACKEND_STOCK):
    """The inner Llama2_ of the MiniMax H3 text encoder, or QwenRangeW2Error naming what is not as expected."""
    model = getattr(clip, 'cond_stage_model', None)
    model_type = type(model)
    if model is None or model_type.__name__ != 'MiniMaxH3TEModel_' or model_type.__module__ != 'comfy.text_encoders.minimax':
        raise QwenRangeW2Error('Qwen VBAR W2 requires the MiniMaxH3TEModel_ CLIP of comfy.text_encoders.minimax')
    patcher = getattr(clip, 'patcher', None)
    if (patcher is None or getattr(patcher, 'model', None) is not model or not getattr(patcher, 'is_clip', False)
            or not callable(getattr(patcher, 'is_dynamic', None)) or not patcher.is_dynamic()):
        raise QwenRangeW2Error('Qwen VBAR W2 requires the dynamic CLIP patcher (DynamicVRAM)')
    if getattr(model, 'comfy_writable', False):
        # comfy-aimdo 0.6.0: a writable model's VBAR writes its pages back on eviction and drops the signatures; not a case of this window
        raise QwenRangeW2Error('Qwen VBAR W2 (stock_guarded_sweep) does not run on a writable model (VBAR with a pageout callback)')
    name = getattr(model, 'clip', None)
    inner = getattr(model, name, None) if isinstance(name, str) else None
    transformer = getattr(inner, 'transformer', None)
    if type(transformer).__name__ != 'MiniMaxQwen3VL':
        raise QwenRangeW2Error('Qwen VBAR W2 requires the MiniMaxH3TEModel_ -> MiniMaxQwen3VL path')
    qwen = getattr(transformer, 'model', None)
    if type(qwen).__name__ != 'Llama2_':
        raise QwenRangeW2Error('Qwen VBAR W2 could not identify the inner Llama2_ layer model')
    layers = getattr(qwen, 'layers', None)
    if layers is None or len(layers) != LAYERS:
        raise QwenRangeW2Error(f'Qwen VBAR W2 expected {LAYERS} layers, got {None if layers is None else len(layers)}')
    return qwen


@contextlib.contextmanager
def reference_window(clip, stats):
    """Request 1+1 only for this call's existing, enabled W2 instance."""
    try:
        state = vars(find_qwen(clip)).get(STATE_ATTR)
    except QwenRangeW2Error:
        state = None
    if not isinstance(state, _State) or not state.enabled:
        stats['status'] = 'unavailable'
        yield
        return
    stats['status'] = 'not_started'
    request = dict(state=state, thread=threading.get_ident(), stats=stats)
    token = _REFERENCE_WINDOW.set(request)
    try:
        yield
        if stats['started'] and stats['completed_layers'] == LAYERS * stats['started']:
            stats['status'] = 'completed'
    except BaseException:
        stats['status'] = 'error'
        raise
    finally:
        request.clear()  # copied contexts cannot outlive this request
        _REFERENCE_WINDOW.reset(token)


def install(qwen, enabled=True, backend=BACKEND_STOCK):
    """Put the wrappers on a Llama2_ instance once; later calls only switch ``enabled``. Returns the state."""
    if backend not in BACKENDS:
        raise QwenRangeW2Error(f'Qwen VBAR W2 unknown backend {backend!r}')
    state = qwen.__dict__.get(STATE_ATTR)
    if state is not None:
        if not state.call_lock.acquire(blocking=False):
            raise QwenRangeW2Error('Qwen VBAR W2 cannot change its settings during an active forward call')
        try:
            state.enabled = bool(enabled)
            state.backend = backend
        finally:
            state.call_lock.release()
        return state
    state = _State()
    state.enabled = bool(enabled)
    state.backend = backend
    qwen.__dict__[STATE_ATTR] = state
    original_forward = qwen.forward

    def forward(*args, **kwargs):
        # Recursive/concurrent entry used to overwrite session/armed, losing
        # the outer call's pins and cleanup. Fail before touching either field.
        # A disabled call also holds the lock: enabling W2 halfway through it
        # must not let its remaining layers join another call's live session.
        if not state.call_lock.acquire(blocking=False):
            raise QwenRangeW2Error('Qwen VBAR W2 refuses concurrent or recursive use of the same Qwen instance')
        try:
            if state.poisoned or state.quarantined_session is not None:
                reason = state.poisoned or 'a previous window still owns quarantined resources'
                raise QwenRangeW2Poisoned(f'Qwen VBAR W2 refuses to run: {reason}. Restart ComfyUI.')
            if not state.enabled:
                return original_forward(*args, **kwargs)
            state.armed = True
            state.session = None
            primary_error = None
            try:
                return original_forward(*args, **kwargs)
            except BaseException as error:  # noqa: BLE001 - the original model/interrupt error has priority over cleanup
                primary_error = error
                raise
            finally:
                session, state.session, state.armed = state.session, None, False
                if session is not None:
                    try:
                        session.cleanup()
                    except BaseException as cleanup_error:  # noqa: BLE001
                        if not session.poisoned:
                            session.poisoned = 'window cleanup did not complete: ' + _error_summary(cleanup_error)
                        if primary_error is None:
                            raise
                        _note_cleanup_error(primary_error, cleanup_error)
                    finally:
                        if session.poisoned:
                            state.poisoned = session.poisoned
                            state.quarantined_session = session
        finally:
            state.call_lock.release()

    qwen.__dict__['forward'] = forward

    def wrap(index, layer):
        original = layer.forward

        def layer_forward(*args, **kwargs):
            if not (state.enabled and state.armed):
                return original(*args, **kwargs)
            if index == 0:
                x = kwargs.get('x', args[0] if args else None)
                if kwargs.get('past_key_value') is not None or not torch.is_tensor(x) or x.dim() < 2 or int(x.shape[1]) <= 1:
                    raise QwenRangeW2Error('Qwen VBAR W2 is restricted to the KV-less conditioning prefill')
                state.session = StockGuardedSweepWindow(qwen.layers, x.device)
                request = _REFERENCE_WINDOW.get()
                if (request and request.get('state') is state
                        and request.get('thread') == threading.get_ident()):
                    state.session.group_size = 1
                    state.session.reference_stats = request['stats']
                state.session.start()
                if getattr(state.session, 'reference_stats', None) is not None:
                    stats = state.session.reference_stats
                    stats['group_size'] = state.session.group_size
                    stats['started'] += 1
                    stats['status'] = 'active'
            output = original(*args, **kwargs)
            if state.session is not None:
                state.session.complete_layer(index)
            return output
        layer.__dict__['forward'] = layer_forward

    for index, layer in enumerate(qwen.layers):
        wrap(index, layer)
    return state


class H3QwenVBARRangeW2:
    """Run the Qwen conditioning prefill with a two-layer VBAR window (current + prefetch), freeing each group after use."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "enabled": ("BOOLEAN", {"default": True}),
        }, "optional": {
            # One choice. The input stays so that a workflow or API graph that names a backend is validated instead of ignored.
            "backend": (list(BACKENDS), {"default": BACKEND_STOCK}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "apply"
    CATEGORY = "H3/Adaptive VRAM/Experimental"

    def apply(self, clip, enabled=True, backend=BACKEND_STOCK):
        if backend not in BACKENDS:
            raise QwenRangeW2Error(f'Qwen VBAR W2 unknown backend {backend!r}')
        qwen = find_qwen(clip, backend)
        identity = stock_identity() if enabled else None
        install(qwen, enabled, backend)
        logging.warning('[H3 Qwen VBAR W2] %s on Llama2_ id=%#x backend=%s%s', 'enabled' if enabled else 'disabled', id(qwen), backend,
                        '' if identity is None else ' aimdo=' + json.dumps(identity, separators=(',', ':')))
        return (clip,)
