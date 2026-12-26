# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Run each video head chunk with the cuBLASLt algorithm selected for the full row count.

Why: the pure reference runs the video head as one GEMM over all R rows, and PyTorch takes the first answer of the cuBLASLt heuristic for R rows. One output
element is the dot product of one input row with one head row; how its K terms are added (split-K, the reduction scheme, the K tile) is decided by the algorithm,
not by the number of rows. The chunks of the H3 memory node ask the heuristic again for their own row count and can get another algorithm (R=9,768: split-K 5
for the whole call, 2 for 4096 rows), which changes the sums. Here cublasLtMatmul uses the algorithm selected for the full R rows
on each chunk. Random-input tests matched F.linear for seven row counts from 9,768 to 218,280 and three near 2K resolution.

cuBLASLt does not guarantee equality across row counts. The gate therefore checks the requested row count directly:
  * the live final layer is this one (not replaced after the node);
  * the settings that decide which algorithm PyTorch asks for are the ones of the question asked here: TF32 off, matmul precision 'highest', no
    CUBLASLT_WORKSPACE_SIZE override, the head, bias, input and output pointers aligned to 256;
  * cublasLtMatmulAlgoCheck says the algorithm of the R-row question applies to every chunk row count, within the 1 MiB workspace;
  * the self test runs F.linear over the request's own R rows and the pinned chunks and finds them equal in every element (once per process, environment,
    device and row count). It must fit (need + estimation margin <= free VRAM - user headroom, free = torch's free without counting the cache; see
    self_tests), or the run stops. SELF_TEST_ROWS (three answer families) run beside it as a diagnostic.
The self-test covers the GEMM. Chunked RMSNorm and modulation are row-wise
and are checked separately during output comparisons.

Only recognized FinalLayer patches can be replaced. Reject foreign patches
and incompatible cube-order state before changing the model.
'''

import ctypes as C
import logging
import os
import threading
import time

import torch
import torch.nn.functional as F

from . import cublaslt_common as lt
from . import vram_plan
from .cublaslt_common import legacy_final_layer, get_minimax_h3_model

LOG_PREFIX = '[H3 Sampling Planner]'
KEY = lt.KEY
PINNED_MARKER = '_h3_optimizations_final_layer_pinned'
M = 4096                     # rows per chunk, as the H3 memory node and plan C
WORKSPACE = 1 << 20          # the 1 MiB of the heuristic question (as PyTorch asks it)
R_TEST = 9768                # the self test: 704x384 124f, whose whole-call answer (split-K 5) differs from the one for 4096 rows (split-K 2)
# Exercise three split-K choices observed on the reference GPU. The request
# shape takes priority. The memory check cannot skip R_TEST.
SELF_TEST_ROWS = (R_TEST, 28248, 110424)
FLOOR_MIB = 2048  # Default headroom for calls without an explicit setting.
DEVICE = 'cuda'


class PinnedFinalLayerError(RuntimeError):
    pass


# --- cuBLASLt: the question of PyTorch, and the call with its answer

_MATMUL_READY = []
_READY_LOCK = threading.Lock()
_HANDLE_DEVICE = []  # Bind the process handle to the first CUDA device used.


def _lib():
    lib, handle = lt._library()
    with _READY_LOCK:
        if not _MATMUL_READY:
            lib.cublasLtMatmul.argtypes = [C.c_void_p] * 12 + [C.POINTER(lt._Algo), C.c_void_p, C.c_size_t, C.c_void_p]
            lib.cublasLtMatmulPreferenceCreate.argtypes = [C.POINTER(C.c_void_p)]
            lib.cublasLtMatmulAlgoCheck.argtypes = [C.c_void_p] * 6 + [C.POINTER(lt._Algo), C.POINTER(lt._Result)]
            _MATMUL_READY.append(True)
    return lib, handle


def _device():
    '''The current CUDA device; the one handle of the process is used on the device it was first used on, nowhere else.'''
    device = torch.cuda.current_device()
    with _READY_LOCK:
        if not _HANDLE_DEVICE:
            _HANDLE_DEVICE.append(device)
    if device != _HANDLE_DEVICE[0]:
        raise PinnedFinalLayerError('%s pinned FinalLayer: the current CUDA device is %d, the cuBLASLt handle is of device %d' % (LOG_PREFIX, device, _HANDLE_DEVICE[0]))
    return device


def _ok(status, what):
    if status != 0:
        raise PinnedFinalLayerError('%s pinned FinalLayer: cuBLASLt %s: status %s' % (LOG_PREFIX, what, status))


class _Call:
    '''The descriptors of one head GEMM (TRANSA=T, TRANSB=N, bias epilogue, fp32), destroyed on exit.'''

    def __init__(self, bias):
        self.lib, self.handle = _lib()
        self.made = []
        self.layouts = {}  # Reuse layouts across chunks of the same shape.
        self.destroy_status = []
        try:
            self.desc = C.c_void_p()
            _ok(self.lib.cublasLtMatmulDescCreate(C.byref(self.desc), 68, 0), 'desc')  # CUBLAS_COMPUTE_32F, CUDA_R_32F
            self.made.append(('cublasLtMatmulDescDestroy', self.desc))
            for attr, val in ((3, 1), (4, 0), (7, 4)):  # TRANSA=T, TRANSB=N, EPILOGUE=BIAS
                v = C.c_int(val)
                _ok(self.lib.cublasLtMatmulDescSetAttribute(self.desc, attr, C.byref(v), C.sizeof(v)), 'desc attr')
            p = C.c_void_p(bias.data_ptr())
            _ok(self.lib.cublasLtMatmulDescSetAttribute(self.desc, 8, C.byref(p), C.sizeof(p)), 'bias')
        except BaseException:
            self.close()
            raise

    def layout(self, a, b, ld):
        key = (int(a), int(b), int(ld))
        if key not in self.layouts:
            p = C.c_void_p()
            _ok(self.lib.cublasLtMatrixLayoutCreate(C.byref(p), 0, a, b, ld), 'layout')  # CUDA_R_32F
            self.made.append(('cublasLtMatrixLayoutDestroy', p))
            self.layouts[key] = p
        return self.layouts[key]

    def check(self, algo, rows, K, N):
        '''cublasLtMatmulAlgoCheck of `algo` for `rows` rows: the algorithm can run this shape, and the workspace it needs; its answer, or a stop.
        It says the algorithm applies, not that its values equal the whole call (the self test decides that).'''
        res = lt._Result()
        _ok(self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.layout(K, N, K), self.layout(K, rows, K), self.layout(N, rows, N),
                                             self.layout(N, rows, N), C.byref(algo), C.byref(res)), 'algo check for %d rows' % rows)
        if res.state != 0:
            raise PinnedFinalLayerError('%s pinned FinalLayer: the algorithm of the whole call does not apply to %d rows (state %s)' % (LOG_PREFIX, rows, res.state))
        if res.workspaceSize > WORKSPACE:
            raise PinnedFinalLayerError('%s pinned FinalLayer: the algorithm needs %d bytes of workspace for %d rows, more than %d'
                                        % (LOG_PREFIX, res.workspaceSize, rows, WORKSPACE))
        return res

    def heuristic(self, rows, K, N):
        '''The first answer for `rows` rows, asked as PyTorch asks it.'''
        pref = C.c_void_p()
        _ok(self.lib.cublasLtMatmulPreferenceCreate(C.byref(pref)), 'pref')
        self.made.append(('cublasLtMatmulPreferenceDestroy', pref))
        w = C.c_size_t(WORKSPACE)
        _ok(self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, C.byref(w), C.sizeof(w)), 'workspace')
        for attr in (5, 6, 7, 8):
            v = C.c_uint32(256)
            _ok(self.lib.cublasLtMatmulPreferenceSetAttribute(pref, attr, C.byref(v), C.sizeof(v)), 'alignment')
        res, got = lt._Result(), C.c_int()
        _ok(self.lib.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.layout(K, N, K), self.layout(K, rows, K), self.layout(N, rows, N),
                                                    self.layout(N, rows, N), pref, 1, C.byref(res), C.byref(got)), 'heuristic')
        if got.value < 1 or res.state != 0:
            raise PinnedFinalLayerError('%s pinned FinalLayer: cuBLASLt returned no algorithm for %d rows' % (LOG_PREFIX, rows))
        return res

    def matmul(self, algo, v, W, out, workspace):
        rows, K = v.shape
        N = W.shape[0]
        alpha, beta = C.c_float(1.0), C.c_float(0.0)
        d = C.c_void_p(out.data_ptr())
        _ok(self.lib.cublasLtMatmul(self.handle, self.desc, C.byref(alpha), C.c_void_p(W.data_ptr()), self.layout(K, N, K), C.c_void_p(v.data_ptr()),
                                    self.layout(K, rows, K), C.byref(beta), d, self.layout(N, rows, N), d, self.layout(N, rows, N), C.byref(algo),
                                    C.c_void_p(workspace.data_ptr()), WORKSPACE, C.c_void_p(torch.cuda.current_stream().cuda_stream)), 'matmul')

    def close(self):
        '''Destroys what was made, in reverse; a second call does nothing. A destroy status other than 0 is kept, not raised (the work is enqueued).'''
        made, self.made, self.layouts = self.made, [], {}
        for destroy, h in reversed(made):
            status = getattr(self.lib, destroy)(h)
            if status:
                self.destroy_status.append((destroy, status))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def answer_fields(res):
    '''The fields of an answer that decide the sums (algoId, split-K, ...).'''
    lib, _ = _lib()
    rec = {'state': res.state, 'workspaceSize': res.workspaceSize}
    for name, attr in lt.ATTRS.items():
        v, wr = C.c_int(), C.c_size_t()
        s = lib.cublasLtMatmulAlgoConfigGetAttribute(C.byref(res.algo), attr, C.byref(v), C.sizeof(v), C.byref(wr))
        rec[name] = v.value if s == 0 else 'status %s' % s
    return rec


def chunk_rows(R):
    '''The row counts of the chunks of R rows: M (or R when R < M) and the short tail.'''
    R = int(R)
    return sorted({min(M, R)} | ({R % M} if R > M and R % M else set()))


class PinnedGemm:
    '''The chunks of one head call: the algorithm of the R-row question, asked once, used for every chunk.'''

    def __init__(self, W, B, R):
        if W.dtype != torch.float32 or B.dtype != torch.float32 or not W.is_contiguous() or not B.is_contiguous():
            raise PinnedFinalLayerError('%s pinned FinalLayer: the head must be contiguous float32' % LOG_PREFIX)
        for name, t in (('bias', B), ('head', W)):   # the alignment the question is asked with (A, B, C and D at 256), as PyTorch's tensors of the whole call
            if t.data_ptr() % 256:
                raise PinnedFinalLayerError('%s pinned FinalLayer: the %s pointer %s is not aligned to 256' % (LOG_PREFIX, name, hex(t.data_ptr())))
        self.W, self.B, self.R = W, B, int(R)
        self.device, self.stream = _device(), torch.cuda.current_stream().cuda_stream
        self.call = None
        try:
            self.call = _Call(B)
            K, N = W.shape[1], W.shape[0]
            self.answer = self.call.heuristic(self.R, K, N)
            # every row count the chunks have (M, or R when it is smaller, and the tail), checked before any chunk writes its output
            self.checked = {rows: self.call.check(self.answer.algo, rows, K, N).workspaceSize for rows in chunk_rows(self.R)}
            self.workspace = torch.empty(WORKSPACE, dtype=torch.uint8, device=W.device)
        except BaseException:
            if self.call is not None:
                self.call.close()
            raise

    def __call__(self, v, out):
        if not v.is_contiguous() or not out.is_contiguous() or v.dtype != torch.float32:
            raise PinnedFinalLayerError('%s pinned FinalLayer: a chunk must be contiguous float32' % LOG_PREFIX)
        if int(v.shape[0]) not in self.checked:
            raise PinnedFinalLayerError('%s pinned FinalLayer: a chunk of %d rows, not one of the checked %s' % (LOG_PREFIX, int(v.shape[0]), sorted(self.checked)))
        for name, t in (('input', v), ('output', out)):
            if t.data_ptr() % 256:
                raise PinnedFinalLayerError('%s pinned FinalLayer: the %s pointer %s is not aligned to 256' % (LOG_PREFIX, name, hex(t.data_ptr())))
        if torch.cuda.current_device() != self.device or torch.cuda.current_stream().cuda_stream != self.stream:
            raise PinnedFinalLayerError('%s pinned FinalLayer: the device or stream changed between the chunks' % LOG_PREFIX)
        self.call.matmul(self.answer.algo, v, self.W, out, self.workspace)

    def close(self):
        self.call.close()


# --- the self test

_SELF_TEST = {}
_FRESH = [0]                 # self tests started (not taken from the cache) in this process; the sampling backend gives their cached VRAM back after its gate
_TEST_LOCK = threading.RLock()   # the process cache of the self tests, for node instances that would test at the same time
_RAN_AT = {}                 # test_key -> where the cached record was computed ('pregate' | 'step1'); a record only
RAN_AT_PREGATE, RAN_AT_STEP1 = 'pregate', 'step1'
PROTOCOL = 2  # Cache protocol for chunk AlgoCheck and per-shape layouts.


def fresh_count():
    '''Self tests started in this process: the sampling backend compares it before and after its gate, whether the gate passes or fails.'''
    return _FRESH[0]


def test_key(rows):
    '''What decides a self test's answer: the cuBLASLt environment (cublaslt_common.environment), the current device and its compute capability, the shapes and the protocol.'''
    env = lt.environment()
    device = torch.cuda.current_device()
    env.update({'device_index': device, 'device_name': torch.cuda.get_device_name(device), 'capability': tuple(torch.cuda.get_device_capability(device)),
                'protocol': (PROTOCOL, M, 5376, 96, WORKSPACE)})
    return tuple(sorted((k, str(v)) for k, v in env.items())) + (('rows', int(rows)),)


def self_test(rows=R_TEST):
    '''F.linear over `rows` rows against the pinned chunks, random data of the head's shape, compared in every element; once per process and environment.'''
    with _TEST_LOCK:
        key = test_key(rows)
        if key in _SELF_TEST:
            return _SELF_TEST[key]
        _FRESH[0] += 1           # counted before anything is allocated, so that a test that fails part way still has its cache given back
        K, N = 5376, 96
        gemm = A = W = B = whole = chunks = None
        try:
            g = torch.Generator(device=DEVICE).manual_seed(20261111)
            A = torch.randn(rows, K, device=DEVICE, generator=g)
            W = torch.randn(N, K, device=DEVICE, generator=g) * 0.02
            B = torch.randn(N, device=DEVICE, generator=g) * 0.1
            whole = F.linear(A, W, B)
            chunks = torch.empty_like(whole)
            gemm = PinnedGemm(W, B, rows)
            for s in range(0, rows, M):
                e = min(s + M, rows)
                gemm(A[s:e], chunks[s:e])
            naive = torch.cat([F.linear(A[s:s + M], W, B) for s in range(0, rows, M)])
            rec = {'rows': rows, 'equal': bool(torch.equal(whole, chunks)), 'unpinned_chunks_equal': bool(torch.equal(whole, naive)),
                   'answer': answer_fields(gemm.answer), 'checked_rows': {str(r): w for r, w in gemm.checked.items()}, 'protocol': PROTOCOL}
        finally:
            if gemm is not None:
                gemm.close()
            del A, W, B, whole, chunks   # cached by the allocator: the sampling backend returns it to the driver right after this gate (fresh_count)
        _SELF_TEST[key] = rec
        return rec


def test_bytes(rows, K=5376, N=96):
    '''VRAM of one self test: the fp32 input, the head, and three outputs (whole, pinned chunks, unpinned chunks).'''
    return rows * K * 4 + N * K * 4 + 3 * rows * N * 4


def _room_mib():
    '''The VRAM a self test can count on: torch's free (MiB), NOT counting the cached blocks (the cache the earlier tests left is not credited).'''
    free, _ = torch.cuda.mem_get_info()
    return free / (1 << 20)


def _reserved_probe():
    '''The peak-reserved counter restarted at the current reserved: (value, or None when the counters cannot be read, as on a CPU-only process).'''
    try:
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.max_memory_reserved()
    except Exception:  # noqa: BLE001 - a record only
        return None


def _reserved_peak():
    try:
        return torch.cuda.max_memory_reserved()
    except Exception:  # noqa: BLE001
        return None


def _cached_record(rows):
    '''(key, the cached self test record or None, why the key could not be made or None). A process without CUDA cannot make the key: that is a miss, written into the measurement
    (the test then runs as it always did, and a process without CUDA cannot run it, which stops there).'''
    try:
        key = test_key(rows)
    except Exception as exc:  # noqa: BLE001 - a miss, recorded
        return None, None, '%s: %s' % (type(exc).__name__, exc)
    return key, _SELF_TEST.get(key), None


def self_tests(video_rows, run=None, room=None, margin_mib=None, user_headroom_mib=None, ran_at=RAN_AT_STEP1):
    '''The self tests of one request: SELF_TEST_ROWS and the request's own row count, each when it fits (R_TEST always runs).
    need = test_bytes + rows x 96 x 4 + 64 MiB (vram_plan.self_test_need_mib) and a test runs when  need + margin <= free - user headroom,  free being torch's free
    VRAM without the cached blocks (room). margin_mib: the estimation margin (default: the calibration's 512); user_headroom_mib: the profile's headroom (default FLOOR_MIB).
    a row count whose record is already in the process cache (test_key in _SELF_TEST) uses it BEFORE any free-VRAM judgement (it needs no VRAM); a row count without a record
    is judged as before. ran_at: where a record computed now is said to have been computed ('pregate' for H3FinalLayerPreGate, 'step1' for the gate of the request).
    {'equal': all ran tests equal, 'tests': [...], 'skipped': [(rows, reason)], 'actual_rows_tested': bool, 'measurements': [per test: the predicted need and the growth of max reserved,
    cache_hit, ran_at], 'ran_at': {rows: ran_at}}.'''
    run, room = run or self_test, room or _room_mib
    margin = vram_plan.load_calibration()['estimation_margin_mib'] if margin_mib is None else int(margin_mib)
    headroom = FLOOR_MIB if user_headroom_mib is None else int(user_headroom_mib)
    # Check the requested row count first, then the remaining diagnostic sizes.
    rows_list = [int(video_rows)] + [r for r in SELF_TEST_ROWS if r != int(video_rows)]
    tests, skipped, measurements = [], [], []
    with _TEST_LOCK:
        fresh_before = _FRESH[0]
        for rows in rows_list:
            need = vram_plan.self_test_need_mib(rows)
            key, cached, key_error = _cached_record(rows)
            if cached is not None:
                tests.append(cached)
                measurements.append({'rows': rows, 'predicted_need_mib': round(need, 1), 'free_mib_before': None, 'estimation_margin_mib': margin, 'user_headroom_mib': headroom,
                                     'fresh': False, 'cache_hit': True, 'ran_at': _RAN_AT.get(key, 'unknown'), 'max_reserved_growth_mib': None})
                continue
            free = room()
            if rows != R_TEST and need + margin > free - headroom:
                skipped.append((rows, 'needs %.0f MiB + the %d MiB estimation margin, %.0f MiB free above the %d MiB user headroom' % (need, margin, free - headroom, headroom)))
                continue
            fresh_one, before = _FRESH[0], _reserved_probe()
            tests.append(run(rows))
            after = _reserved_peak()
            fresh_now = _FRESH[0] != fresh_one
            if fresh_now and key is not None:
                _RAN_AT[key] = ran_at
            measurement = {'rows': rows, 'predicted_need_mib': round(need, 1), 'free_mib_before': round(free, 1), 'estimation_margin_mib': margin, 'user_headroom_mib': headroom,
                           'fresh': fresh_now, 'cache_hit': False, 'ran_at': ran_at, 'max_reserved_growth_mib': None if before is None or after is None else round((after - before) / (1 << 20), 1)}
            if key_error is not None:
                measurement['cache_key_error'] = key_error
            measurements.append(measurement)
        fresh = _FRESH[0] - fresh_before
    return {'equal': bool(tests) and all(t.get('equal') for t in tests), 'tests': tests, 'skipped': skipped,
            'actual_rows_tested': any(int(t.get('rows', -1)) == int(video_rows) for t in tests), 'fresh_tests': fresh, 'measurements': measurements,
            'ran_at': {str(m['rows']): m['ran_at'] for m in measurements}}


def untested_advice():
    '''words only, appended to the stop of a request whose own rows were skipped (require, H3FinalLayerPreGate). The judgement of self_tests is unchanged.
    the actions of the current planner node (user_headroom_mib, use_user_headroom; vram_profile is hidden), and lowering the headroom is not said to be enough.'''
    return ('. This is the FinalLayer self test\'s own check, not the planner\'s pre-run warning (which can say "going on" for the same free VRAM): a test runs only when '
            'need + estimation margin <= torch\'s free VRAM - user headroom. What can let it run: a lower user_headroom_mib on the H3 Sampling Planner, or use_user_headroom off '
            '(the self test then needs less free VRAM, but even with no headroom its need + the estimation margin must still fit; the plan is made again and can choose another '
            'configuration); more free VRAM on this GPU (on Windows torch\'s free may not count other applications, so closing them may not change it); a smaller video (another '
            'input: the output changes). A passed test of these rows from earlier in this ComfyUI process is used without judging again')


def check_answer(gemm, rows):
    '''The cuBLASLt answer the production PinnedGemm got for ``rows`` rows against the answer the self test of the same rows recorded (_SELF_TEST[test_key(rows)]['answer']): no record, or a
    different answer, stops before the first chunk. Raises PinnedFinalLayerError.'''
    try:
        record = _SELF_TEST.get(test_key(rows))
    except Exception as exc:  # noqa: BLE001 - no key, no record
        raise PinnedFinalLayerError('%s pinned FinalLayer: the self test record of %d rows cannot be looked up (%s: %s); stopped before any chunk' % (LOG_PREFIX, rows, type(exc).__name__, exc)) from exc
    if record is None or record.get('answer') is None:
        raise PinnedFinalLayerError('%s pinned FinalLayer: there is no self test record of %d rows to compare the cuBLASLt answer with; stopped before any chunk' % (LOG_PREFIX, rows))
    got = answer_fields(gemm.answer)
    if got != record['answer']:
        raise PinnedFinalLayerError('%s pinned FinalLayer: the cuBLASLt answer of this call %r differs from the one the self test of %d rows recorded %r; stopped before any chunk'
                                    % (LOG_PREFIX, got, rows, record['answer']))


# --- the forward

class Stats:
    '''What the pinned forward did, for the manifest; the gate of every request arms it.'''

    def __init__(self):
        self.begin_request()

    def begin_request(self):
        '''Reset per-request counters when reusing the patched model.'''
        self.armed = None
        self.calls = 0
        self.video_chunks = 0
        self.tail_rows = None
        self.audio_rows = 0
        self.seconds = 0.0
        self.answer = None

    def summary(self):
        return {'mode': 'pinned', 'R': (self.armed or {}).get('R'), 'M': M, 'calls': self.calls, 'video_chunks_per_call': self.video_chunks,
                'tail_rows': self.tail_rows, 'audio_rows': self.audio_rows, 'answer': self.answer, 'seconds': round(self.seconds, 3)}


def make_forward(layer, stats, gemm_factory=None):
    '''The pinned video head in place of FinalLayer.forward of this layer; the formula of comfy/ldm/minimax/model.py FinalLayer.forward.
    gemm_factory(W, B, R) -> callable(v, out) with .close() and .answer; the default is PinnedGemm (the tests give a CPU one).'''
    import comfy.ops
    import comfy.ldm.minimax.model as mm
    factory = gemm_factory or PinnedGemm

    def forward(x, t_emb, video_seg, audio_seg, sigma=None, sample_sigmas=None, grids=None):
        armed = stats.armed
        if armed is None:
            raise PinnedFinalLayerError('%s pinned FinalLayer: it ran before its gate' % LOG_PREFIX)
        t0 = time.perf_counter()
        shift, scale = layer.adaln_proj(t_emb)
        a, b, row = video_seg
        rows = int(b - a)
        if rows != int(armed['R']):
            raise PinnedFinalLayerError('%s pinned FinalLayer: the video has %d rows, the gate saw %d; stopped before any chunk' % (LOG_PREFIX, rows, int(armed['R'])))

        def mod(seg_a, seg_b, r):
            return (layer.norm(x[seg_a:seg_b]) * (1.0 + mm._mod_row(scale, r, scale.dtype)) + mm._mod_row(shift, r, shift.dtype)).to(torch.float32)

        def video_row(s, e):
            return row[s:e] if torch.is_tensor(row) and row.ndim else row

        n = layer.video_out.weight.shape[0] // layer.video_dim
        pdd = None
        if n > 1:
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            # ComfyUI 0.48 supplies the per-stream PDD grids directly.
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)
            pdd = (start, stop)
        sample = mod(a, a + 1, video_row(0, 1))
        with comfy.ops.CastBiasWeightContext(layer.video_out, sample, offloadable=True) as (weight, bias):
            if pdd is None:
                W, B = weight.clone(), bias.clone()
            else:
                start, stop = pdd
                grid = grids[0]
                dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
                w = torch.tensor(dt, dtype=sample.dtype, device=sample.device) / sum(dt)
                rw, rb = weight.reshape(n, -1, weight.shape[1]), bias.reshape(n, -1)
                first = max(start, 1)
                W = rw[0] + torch.einsum('n,noi->oi', w[first - start:], rw[first:stop])
                B = rb[0] + torch.einsum('n,no->o', w[first - start:], rb[first:stop])
        del sample
        W, B = W.contiguous(), B.contiguous()
        if W.dtype != torch.float32 or W.shape[0] != layer.video_dim:
            raise PinnedFinalLayerError('%s pinned FinalLayer: the head is %s %s' % (LOG_PREFIX, tuple(W.shape), W.dtype))
        video = torch.empty(rows, W.shape[0], dtype=torch.float32, device=x.device)
        gemm = factory(W, B, rows)
        chunks, tail = 0, None
        try:
            if isinstance(gemm, PinnedGemm):
                check_answer(gemm, rows)         # the answer of THIS call equals the one the self test of these rows recorded, before any chunk is computed
            for s in range(0, rows, M):
                e = min(s + M, rows)
                v = mod(a + s, a + e, video_row(s, e)).contiguous()
                if e - s < M:
                    tail = e - s
                gemm(v, video[s:e])
                del v
                chunks += 1
            stats.answer = answer_fields(gemm.answer) if isinstance(gemm, PinnedGemm) else getattr(gemm, 'answer', None)
        finally:
            gemm.close()
        del W, B
        aa, ab, ar = audio_seg
        h = mod(aa, ab, ar)
        audio = layer.audio_out(h) if pdd is None else mm._pdd_head(layer.audio_out, h, grids[1], *pdd)
        stats.calls += 1
        stats.video_chunks, stats.tail_rows, stats.audio_rows = chunks, tail, int(ab - aa)
        stats.seconds += time.perf_counter() - t0
        return video, audio

    setattr(forward, PINNED_MARKER, True)
    from . import vram_headroom
    forward._h3_planner_read_device_memory = vram_headroom.read_device_memory
    forward.stats = stats
    return forward


# --- installing it, and the gate of a request

def install(patcher, gemm_factory=None):
    '''Put the pinned forward on the final layer of a clone of the model; returns its Stats. The H3 memory node's chunked patch and the patch of earlier versions of this kit
    are replaced, a patch of anyone else stops.'''
    model = get_minimax_h3_model(patcher)
    layer = None if model is None else getattr(model, 'final_layer', None)
    if layer is None:
        raise PinnedFinalLayerError('%s pinned FinalLayer: the model has no H3 final layer' % LOG_PREFIX)
    existing = getattr(patcher, 'object_patches', {}).get(KEY)
    if existing is not None:
        if getattr(existing, PINNED_MARKER, False):
            return existing.stats
        ours = getattr(existing, legacy_final_layer.OWNER_MARKER, False) or getattr(existing, lt.CERTIFIED_MARKER, False)
        if not ours:
            raise PinnedFinalLayerError('%s pinned FinalLayer: another patch holds %s; it is not replaced' % (LOG_PREFIX, KEY))
        if getattr(existing, legacy_final_layer.CUBE_STATE_MARKER, None) is not None:
            raise PinnedFinalLayerError('%s pinned FinalLayer: the final layer carries the cube-order state; the pinned head does not reorder rows' % LOG_PREFIX)
    stats = Stats()
    patcher.add_object_patch(KEY, make_forward(layer, stats, gemm_factory))
    return stats


def check_environment():
    '''What differs from the settings the question is asked under; an empty list when the gate passes.'''
    problems = []
    if torch.backends.cuda.matmul.allow_tf32:
        problems.append('TF32 matmul is allowed')
    if torch.get_float32_matmul_precision() != 'highest':
        problems.append('float32 matmul precision is %r, not highest' % torch.get_float32_matmul_precision())
    if os.environ.get('CUBLASLT_WORKSPACE_SIZE') is not None:
        problems.append('CUBLASLT_WORKSPACE_SIZE is set (%s)' % os.environ.get('CUBLASLT_WORKSPACE_SIZE'))
    return problems


def require(model, video_rows, self_test_fn=None, margin_mib=None, user_headroom_mib=None):
    '''The gate of one request, at the first model call: the live final layer is the pinned one, the settings are the ones of the question, and the self
    test found the pinned chunks equal to the whole call. Arms the forward; returns the record for the manifest.
    margin_mib / user_headroom_mib: the estimation margin and the profile's headroom the self tests are judged with (see self_tests).'''
    forward = getattr(getattr(model, 'final_layer', None), 'forward', None)
    if not getattr(forward, PINNED_MARKER, False):
        raise PinnedFinalLayerError('%s pinned FinalLayer: the final layer of the live model is not the pinned one (replaced after the node, or the node was bypassed)' % LOG_PREFIX)
    stats = forward.stats
    stats.begin_request()
    problems = check_environment()
    if problems:
        raise PinnedFinalLayerError('%s pinned FinalLayer: %s' % (LOG_PREFIX, '; '.join(problems)))
    try:
        test = self_test_fn(int(video_rows)) if self_test_fn is not None else self_tests(int(video_rows), margin_mib=margin_mib, user_headroom_mib=user_headroom_mib)
    except PinnedFinalLayerError:
        raise
    except Exception as exc:  # noqa: BLE001 - a self test that cannot run is a failed gate
        raise PinnedFinalLayerError('%s pinned FinalLayer: the self test could not run: %s: %s' % (LOG_PREFIX, type(exc).__name__, exc)) from exc
    if not test.get('equal'):
        bad = [int(t.get('rows', 0)) for t in test.get('tests', []) if not t.get('equal')]
        raise PinnedFinalLayerError('%s pinned FinalLayer: the self test found the pinned chunks unequal to the whole call (rows %s)' % (LOG_PREFIX, bad or 'none ran'))
    if not test.get('actual_rows_tested'):
        # Each row count needs its own equality check. Diagnostic cases cannot substitute for it.
        why = [s[1] for s in test.get('skipped', []) if int(s[0]) == int(video_rows)]
        raise PinnedFinalLayerError('%s pinned FinalLayer: the self test of this request\'s own %d video rows did not run (%s); the pinned head passes only the row '
                                    'count it has tested%s' % (LOG_PREFIX, int(video_rows), why[0] if why else 'not in the tests', untested_advice() if why else ''))
    stats.armed = {'R': int(video_rows)}
    logging.info('%s pinned FinalLayer: gate passed for %d video rows (self tests equal: %s; the request rows tested: %s)', LOG_PREFIX, int(video_rows),
                 [int(t.get('rows', 0)) for t in test.get('tests', [])], test.get('actual_rows_tested'))
    return {'mode': 'pinned', 'R': int(video_rows), 'M': M, 'self_test': test, 'gate': 'passed'}
