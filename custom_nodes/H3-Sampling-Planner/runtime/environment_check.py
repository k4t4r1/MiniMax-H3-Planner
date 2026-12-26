# SPDX-License-Identifier: GPL-3.0-or-later
"""Local, lazy per-device Spark test results. No preapproved external versions."""
import contextlib
import datetime
import functools
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import secrets
import sys
import tempfile
import threading
import time

_LOCK = threading.RLock()
_MEMORY = {}
_LOCAL = threading.local()
_EPOCH = 0
_IGNORE_OLD = False
_SCHEMA = 1


def epoch():
    return _EPOCH


def _root():
    import folder_paths
    return Path(folder_paths.get_system_user_directory('h3_planner'))


def _save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as f:
            tmp = f.name
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)


def invalidate():
    # The UI only invalidates proofs. Never do CUDA work on the server thread.
    global _EPOCH, _IGNORE_OLD
    with _LOCK:
        _EPOCH += 1
        _MEMORY.clear()
        _inventory.cache_clear()
        _platform_info.cache_clear()
        try:
            _save(_root()/'revision.json', secrets.token_hex(16))
            _IGNORE_OLD = False
        except (OSError, AttributeError, ImportError):
            _IGNORE_OLD = True
    return not _IGNORE_OLD


def _revision():
    try:
        path = _root()/'revision.json'
        if not path.exists():
            return 'initial'
        value = json.loads(path.read_text('utf8'))
        if isinstance(value, str) and len(value) == 32:
            return value
    except (OSError, ValueError, AttributeError, ImportError):
        pass
    return None


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _file_digest(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    after = path.stat()
    if (before.st_mtime_ns, before.st_size, before.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
        raise OSError('Dependency changed while inspecting it')
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _platform_info():
    import torch
    import comfyui_version
    versions = {'ComfyUI': comfyui_version.__version__, 'PyTorch': str(torch.__version__),
                'CUDA': str(torch.version.cuda), 'Python': platform.python_version()}
    for dist in ('comfy-kitchen', 'comfy-aimdo'):
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = '?'
    from . import upstream
    versions['H3-Optimizations'] = str(upstream.version() or '?')
    for name, folder in (('Spectrum', _spectrum_dir()), ('Planner', Path(__file__).resolve().parent.parent)):
        if folder is not None:
            try:
                match = re.search(r'(?m)^version\s*=\s*["\x27]([^"\x27]+)', (folder/'pyproject.toml').read_text('utf8'))
                if match:
                    versions[name] = match.group(1)
            except OSError:
                pass
    return versions


def _spectrum_dir():
    import nodes
    node = nodes.NODE_CLASS_MAPPINGS.get('SpectrumApplyMiniMaxH3')
    if node is not None:
        folder = Path(sys.modules[node.__module__].__file__).resolve().parent
        if folder.name == 'comfyui_spectrum_h3':
            folder = folder.parent
        return folder


@functools.lru_cache(maxsize=1)
def _inventory():
    # Once on first split, not on registration, stock requests or steps.
    from . import upstream
    import comfy_kitchen.backends.cuda as cu
    from comfy_extras import nodes_sparse_attention as sp
    import comfy.ops
    import comfy.ldm.minimax.model
    import comfy.ldm.modules.attention
    versions = dict(_platform_info())
    files = {'sparse': Path(sp.__file__), 'kitchen_cuda': Path(cu.__file__),
             'kitchen_native': Path(cu._C.__file__), 'ops': Path(comfy.ops.__file__),
             'minimax': Path(comfy.ldm.minimax.model.__file__),
             'attention': Path(comfy.ldm.modules.attention.__file__)}
    pkg = Path(__file__).resolve().parent.parent
    spectrum = _spectrum_dir()
    for label, root in [('planner', pkg), ('optimizations', Path(upstream.package_dir())), ('spectrum', spectrum)]:
        if root is None:
            continue
        for path in sorted(root.rglob('*.py')):
            files[label+'/'+path.relative_to(root).as_posix()] = path
        meta = root/'pyproject.toml'
        if meta.is_file():
            files[label+'/metadata'] = meta
    from comfy_aimdo import model_vbar
    files['aimdo'] = Path(model_vbar.__file__)
    for lib in files['aimdo'].parent.glob('*.dll'):
        files['aimdo/'+lib.name] = lib
    files['dll'] = Path(__file__).with_name('spark_tiles_multi.dll')
    revision = _revision()
    # Reuse unchanged dependency digests across cold launches. Re-read critical
    # Python sources even on preserved timestamps. Force a full scan on reset.
    critical = {'sparse','kitchen_cuda','ops','attention','minimax','planner/runtime/spark_hg4.py',
                'planner/runtime/environment_check.py','planner/runtime/spark_estimate.py'}
    cache = {}
    try:
        prior = json.loads((_root()/'inventory.json').read_text('utf8'))
        if (isinstance(prior, dict) and prior.get('revision') == revision and revision
                and not _IGNORE_OLD and isinstance(prior.get('files'), dict)):
            cache = prior['files']
    except (ValueError, OSError, RecursionError):
        pass
    current = {}
    pending = {}
    for name, path in files.items():
        stat = path.stat()
        stamp = [stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_dev,stat.st_ino]
        saved = cache.get(name)
        if (name not in critical and isinstance(saved, list) and len(saved) == 2
                and stamp == saved[0] and isinstance(saved[1],str) and len(saved[1]) == 64):
            digest = saved[1]
        else:
            pending[name] = path
            digest = None
        current[name] = [stamp, digest]
    # The usual restart only needs a handful of short files. Start workers
    # only on a cold install or after a wider dependency change.
    if len(pending) > 12:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix='H3Digest') as pool:
            for name, digest in zip(pending, pool.map(_file_digest, pending.values())):
                current[name][1] = digest
    else:
        for name, path in pending.items():
            current[name][1] = _file_digest(path)
    if current != cache:
        with contextlib.suppress(OSError):
            _save(_root()/'inventory.json', {'revision':revision, 'files':current})
    return _digest([versions, {k:v[1] for k,v in current.items()},revision]), versions


@functools.lru_cache(maxsize=16)
def _device_info(index, epoch):
    from . import vram_headroom, cublaslt_common
    uuid = vram_headroom._device_uuid(index)
    _, driver = cublaslt_common._nvml_identity()
    if not uuid or uuid in ('GPU-', 'GPU-None') or not driver:
        raise ValueError('GPU identity unavailable')
    files, versions = _inventory()
    return dict(driver=driver, gpu=_digest(uuid), files=files), (
        not _IGNORE_OLD and _revision() is not None and '?' not in versions.values())


def _identity(index, cc, mode, precision):
    import torch
    device = torch.cuda.get_device_properties(index)
    identity = dict(schema=_SCHEMA, device=device.name, sm=list(cc), mode=mode,
                    precision=precision, deterministic=torch.are_deterministic_algorithms_enabled(),
                    precision_flags=[str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                                     str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)],
                    overrides=[os.getenv(k) for k in ('NVIDIA_TF32_OVERRIDE','CUBLAS_WORKSPACE_CONFIG',
                                                      'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')])
    try:
        info,reusable = _device_info(index, _EPOCH)
        identity.update(info)
    except Exception as exc:
        # A missing identity never admits a disk hit.
        logging.info('H3 Planner: using a process-local check (%s)', type(exc).__name__)
        identity.update(index=index)
        reusable = False
    return identity, reusable


def _load(path, key, identity):
    try:
        if path.stat().st_size > 16384:
            return None
        payload = json.loads(path.read_text('utf8'))
        if not isinstance(payload, dict):
            return None
        digest = payload.pop('digest')
        if not (digest == _digest(payload) and payload['identity'] == identity
                and payload['passed'] is True and payload['check_id'] == key
                and payload['tested_rows'] == 2241 and payload['passes'] == 2
                and 0 <= payload['cold_seconds'] < 86400
                and math.isfinite(payload['cold_seconds'])
                and 0 < payload['time'] <= time.time()+10):
            return None
        return payload
    except (OSError, TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return None


def probe(mode, index, cc, precision, run):
    """Only the two numerical checks are reusable. Always verify live contracts."""
    with _LOCK:
        started = time.perf_counter()
        identity, reusable = _identity(index, cc, mode, precision)
        key = _digest(identity)
        item = _MEMORY.get(key)
        source = 'memory'
        path = None
        if item is None and reusable:
            try:
                path = _root()/(mode+'-'+identity['gpu'][:24]+'.json')
                item = _load(path, key, identity)
                source = 'disk'
            except (ImportError, AttributeError, OSError):
                path = None
        if item is None:
            rows, seconds = run()
            if rows != 2241 or not math.isfinite(seconds) or seconds < 0:
                raise RuntimeError('Incomplete Spark HG4 test')
            item = dict(identity=identity, check_id=key, tested_rows=rows, passes=2,
                        cold_seconds=seconds, passed=True, time=time.time())
            source = 'fresh'
            if path is not None:
                try:
                    _save(path, dict(item, digest=_digest(item)))
                except OSError:
                    logging.warning('H3 Planner: memory-only check result (cache is not writable)')
        _MEMORY[key] = item
        _LOCAL.last = dict(source=source, checked_at=datetime.datetime.fromtimestamp(item['time']).isoformat(timespec='seconds'),
                           seconds=round(time.perf_counter()-started, 6), driver=identity.get('driver'))
        # The proof stays identical through revalidation in the backend and sampler.
        return {k: item[k] for k in ('tested_rows','cold_seconds','check_id')}


def last_check():
    return getattr(_LOCAL, 'last', {}).copy()
