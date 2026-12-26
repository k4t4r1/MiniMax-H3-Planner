# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''The cuBLASLt access and the run environment record used by the pinned FinalLayer (final_layer_pinned.py).

The pinned final layer shares these resources across calls:
  * the cuBLASLt library of PyTorch, loaded once per process, and the ctypes structures of an algorithm and of a heuristic result;
  * environment(): the values that decide which algorithm cuBLASLt answers (PyTorch, CUDA, GPU, driver, the sha256 of the cuBLASLt library, TF32, the workspace variable,
    the matmul precision). The pinned FinalLayer uses it as part of the key of its self-test cache, so that a test made under another library or setting is not reused.
    The device name and driver come from live NVML queries with a UUID-checked nvidia-smi fallback.

The pinned FinalLayer requires cublasLt64_13.dll from a Windows CUDA 13 build of PyTorch.
'''

import ctypes as C
import csv
import hashlib
import logging
import os
import subprocess
import threading

import torch

from . import upstream
from . import vram_headroom

legacy_final_layer = upstream.lazy('memory.final_layer')   # FINAL_LAYER_KEY, OWNER_MARKER, CUBE_STATE_MARKER of H3-Optimizations: resolved when used, probed by upstream.probe()


def get_minimax_h3_model(patcher):
    return upstream.mod('model').get_minimax_h3_model(patcher)


LOG_PREFIX = '[H3 Sampling Planner]'
KEY = 'diffusion_model.final_layer.forward'   # the ComfyUI object-patch key; upstream.probe() checks memory.final_layer.FINAL_LAYER_KEY is the same
# Identify patches on older model clones before replacing them. Keep the original marker for compatibility.
CERTIFIED_MARKER = '_h3_optimizations_final_layer_certified'
ATTRS = {'algoId': 0, 'tile': 1, 'numSplitsK': 2, 'reductionScheme': 3, 'ctaSwizzling': 4, 'customOption': 5, 'stages': 6, 'innerShape': 7, 'clusterShape': 8}
DLL_NAME = 'cublasLt64_13.dll'


class CublasLtError(RuntimeError):
    pass


_DLL_HASH = {}


def dll_path():
    return os.path.join(os.path.dirname(torch.__file__), 'lib', DLL_NAME)


def _dll_sha256():
    path = dll_path()
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino)
    value = _DLL_HASH.get(key)
    if value is None:
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                digest.update(chunk)
        after = os.stat(path)
        if key != (path, after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_dev, after.st_ino):
            raise CublasLtError('cuBLASLt library changed during hashing; restart with a stable library')
        value = digest.hexdigest()
        _DLL_HASH.clear()  # discard superseded identities; concurrent readers keep their local digest
        _DLL_HASH[key] = value
    return value


_NVML_BIND_LOCK = threading.Lock()
_IDENTITY_NOTICE = set()


def _nvml_identity():
    '''Read the current CUDA device's name and driver, without a child process.

    The existing reader resolves its handle by the current device's UUID. Only
    the library handle is reused; neither the driver nor device name is cached.
    '''
    reader = vram_headroom.open_reader()
    if reader.error is not None:
        raise CublasLtError('NVML identity unavailable: %s' % reader.error)
    with _NVML_BIND_LOCK:
        name_fn = reader.lib.nvmlDeviceGetName
        driver_fn = reader.lib.nvmlSystemGetDriverVersion
        name_fn.argtypes = [C.c_void_p, C.POINTER(C.c_char), C.c_uint]
        driver_fn.argtypes = [C.POINTER(C.c_char), C.c_uint]
        name_fn.restype = driver_fn.restype = C.c_int
    name, driver = C.create_string_buffer(256), C.create_string_buffer(256)
    name_code = name_fn(reader.handle, name, C.c_uint(len(name)))
    driver_code = driver_fn(driver, C.c_uint(len(driver)))
    if name_code or driver_code:
        raise CublasLtError('NVML identity failed (name=%s, driver=%s)' % (name_code, driver_code))
    result = name.value.decode('utf-8').strip(), driver.value.decode('ascii').strip()
    if not all(result):
        raise CublasLtError('NVML returned an empty device name or driver')
    return result


def _smi_identity():
    # The fallback must identify the same GPU even if CUDA visibility reorders
    # the devices. An unidentifiable device is not accepted as GPU zero.
    uuid = vram_headroom._device_uuid()
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'],
                            capture_output=True, text=True, timeout=30, check=True)
    matches = [row for row in csv.reader(result.stdout.splitlines())
               if len(row) == 3 and row[0].strip().lower() == uuid.lower()]
    if len(matches) != 1:
        raise CublasLtError('nvidia-smi did not identify exactly one current CUDA device')
    name, driver = (part.strip() for part in matches[0][1:])
    if not name or not driver:
        raise CublasLtError('nvidia-smi returned an empty device name or driver')
    return name, driver


def _live_gpu_identity():
    try:
        result = _nvml_identity()
        backend = 'NVML'
    except Exception:
        result = _smi_identity()  # both unavailable: propagate, never reuse a stale identity
        backend = 'nvidia-smi fallback'
    with _NVML_BIND_LOCK:
        first = backend not in _IDENTITY_NOTICE
        _IDENTITY_NOTICE.add(backend)
    if first:
        logging.info('%s pinned FinalLayer environment: %s (live device/driver reads)', LOG_PREFIX, backend)
    return result


def environment():
    '''Live values deciding the cuBLASLt answer; part of every pinned self-test key.

    NVML avoids repeatedly launching nvidia-smi for the PreGate, row-family
    cache lookups and each production head. A checked CLI fallback remains.
    Precision/workspace settings and library identity are still read each time.
    '''
    name, driver = _live_gpu_identity()
    return {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': name, 'driver': driver, 'dll_sha256': _dll_sha256(),
            'allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'workspace_env': os.environ.get('CUBLASLT_WORKSPACE_SIZE'),
            'matmul_precision': torch.get_float32_matmul_precision()}


class _Algo(C.Structure):
    _fields_ = [('data', C.c_uint64 * 8)]


class _Result(C.Structure):
    _fields_ = [('algo', _Algo), ('workspaceSize', C.c_size_t), ('state', C.c_int), ('wavesCount', C.c_float), ('reserved', C.c_int * 4)]


_LT = {}
_LOCK = threading.Lock()


def _library():
    with _LOCK:
        if not _LT:
            path = dll_path()
            if not os.path.isfile(path):
                raise CublasLtError('%s pinned FinalLayer: PyTorch\'s cuBLASLt library %s was not found (the pinned FinalLayer needs a Windows CUDA 13 build of PyTorch); '
                                    'check the PyTorch installation in the Python environment running ComfyUI' % (LOG_PREFIX, path))
            lib = C.WinDLL(path)
            lib.cublasLtMatrixLayoutCreate.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_uint64, C.c_uint64, C.c_int64]
            lib.cublasLtMatmulDescCreate.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_int]
            lib.cublasLtMatmulDescSetAttribute.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t]
            lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t]
            lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [C.c_void_p] * 7 + [C.c_int, C.POINTER(_Result), C.POINTER(C.c_int)]
            lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [C.POINTER(_Algo), C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            for name in ('cublasLtMatrixLayoutDestroy', 'cublasLtMatmulDescDestroy', 'cublasLtMatmulPreferenceDestroy'):
                getattr(lib, name).argtypes = [C.c_void_p]
            handle = C.c_void_p()
            status = lib.cublasLtCreate(C.byref(handle))
            if status != 0:
                raise CublasLtError('cuBLASLt create: status %s' % status)
            _LT['lib'], _LT['handle'] = lib, handle
        return _LT['lib'], _LT['handle']
