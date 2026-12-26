# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Read live GPU memory and report how much headroom other applications consume.

The planner selects a route from total VRAM, the configured reserve and the predicted peak.
Callers use live free VRAM for separate pre-run checks. The headroom report itself is advisory.

Why NVML: on Windows (WDDM) ``torch.cuda.mem_get_info`` does not see other processes' allocations (calibration 2026-11-18, RTX 4070 Ti SUPER: external 0 / 4 / 8 GiB
gave a free of 15,113 / 15,077 / 15,077 MiB at the start), and drops to the real free only when the GPU is nearly full. NVML ``used`` follows the physical use
(nvidia-smi + about 312 MiB). The estimate of the external use is  ``nvml_used - (torch_total - torch_free)``  (the screen's share included). When the GPU is already
nearly full (``torch_free_collapsed``) torch's free is the real free, so the estimate comes out small, and the record says so.

NVML is also read by the planner node (the total VRAM when CUDA is not initialized, and the free VRAM for the pre-run check): NVML allocates no VRAM and creates no
CUDA context, so that is allowed (the planner of did not use it). The read is still a record and a check that never changes the configuration.

Nothing here raises into the run: a library that cannot be loaded, an init that fails, a UUID NVML does not know, a failing read all give ``None`` and a reason, and
the reason is written to the manifest and the log (``nvml_error``), never dropped silently. CUDA is not initialized here (it is initialized when this is called).
'''

import ctypes
import logging
import os
import sys
import threading
import time

MIB = 1 << 20
HEADROOM_MIB = 2048            # the headroom of the interactive profile (SamplingPolicy.user_headroom_mib); a run with another profile passes its own
COLLAPSE_NEAR_MIB = 512        # torch free - NVML free below this, with NVML free below the headroom: torch's free has dropped to the real free
LOG_PREFIX = '[H3 Sampling Planner]'

_lock = threading.Lock()
_library = None                # the loaded NVML library after a successful nvmlInit_v2 (one init per process; the OS releases it at exit)


class NvmlUnavailable(Exception):
    '''NVML cannot be used; the message is the reason that goes into the manifest.'''


class _MemoryInfo(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


def _library_candidates():
    if sys.platform == 'win32':
        system = os.path.join(os.environ.get('SystemRoot') or r'C:\Windows', 'System32', 'nvml.dll')
        program = os.path.join(os.environ.get('ProgramFiles') or r'C:\Program Files', 'NVIDIA Corporation', 'NVSMI', 'nvml.dll')
        return [system, program]
    return ['libnvidia-ml.so.1']


def _load_library():
    '''The NVML library, initialized. Raises NvmlUnavailable with the reason.'''
    global _library
    with _lock:
        if _library is not None:
            return _library
        errors = []
        lib = None
        for name in _library_candidates():
            if os.path.isabs(name) and not os.path.exists(name):
                errors.append('%s: not found' % name)
                continue
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                errors.append('%s: %s' % (name, exc))
        if lib is None:
            raise NvmlUnavailable('the NVML library could not be loaded (%s)' % '; '.join(errors))
        code = lib.nvmlInit_v2()
        if code != 0:
            raise NvmlUnavailable('nvmlInit_v2 failed (code %s)' % code)
        _library = lib
        return lib


def reset():
    '''Forget the loaded library (tests).'''
    global _library
    with _lock:
        _library = None


def _device_uuid(device=None):
    '''"GPU-<uuid>" of the torch device. CUDA must already be initialized.'''
    import torch
    index = torch.cuda.current_device() if device is None else device
    text = str(torch.cuda.get_device_properties(index).uuid).strip()
    return text if text.upper().startswith('GPU-') else 'GPU-' + text


class NvmlReader:
    '''One GPU's NVML handle. ``error`` is None while it is usable; ``read()`` gives {'total', 'free', 'used', 'ms'} (bytes, milliseconds) or None.'''

    def __init__(self, lib=None, handle=None, error=None):
        self.lib = lib
        self.handle = handle
        self.error = error
        self.last_error = error

    def read(self):
        if self.error is not None or self.lib is None:
            return None
        try:
            start = time.perf_counter()
            info = _MemoryInfo()
            code = self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info))
            ms = (time.perf_counter() - start) * 1000.0
            if code != 0:
                self.last_error = 'nvmlDeviceGetMemoryInfo failed (code %s)' % code
                return None
            return {'total': int(info.total), 'free': int(info.free), 'used': int(info.used), 'ms': ms}
        except Exception as exc:  # noqa: BLE001 - a record only; never the reason a run stops
            self.last_error = 'nvmlDeviceGetMemoryInfo: %s: %s' % (type(exc).__name__, exc)
            return None


def open_reader(device=None):
    '''A reader for the torch device (never raises; a failure is the reader's ``error``).'''
    try:
        lib = _load_library()
        uuid = _device_uuid(device)
        handle = ctypes.c_void_p()
        code = lib.nvmlDeviceGetHandleByUUID(uuid.encode('ascii'), ctypes.byref(handle))
        if code != 0:
            raise NvmlUnavailable('nvmlDeviceGetHandleByUUID(%s) failed (code %s): the UUID is not known to NVML' % (uuid, code))
        return NvmlReader(lib, handle)
    except NvmlUnavailable as exc:
        return NvmlReader(error=str(exc))
    except Exception as exc:  # noqa: BLE001 - torch / ctypes / the library in any state
        return NvmlReader(error='%s: %s' % (type(exc).__name__, exc))


def mib(value):
    return int(value) // MIB


def external_estimate_mib(nvml_used, torch_total, torch_free):
    '''nvml_used - (torch_total - torch_free), bytes in, MiB out (floored after the subtraction), never below 0.'''
    return max(0, (int(nvml_used) - (int(torch_total) - int(torch_free))) // MIB)


def is_collapsed(torch_free_mib, nvml_free_mib, headroom_mib=HEADROOM_MIB):
    '''The GPU is nearly full and torch's free has dropped to the real free.'''
    return nvml_free_mib < headroom_mib and (torch_free_mib - nvml_free_mib) < COLLAPSE_NEAR_MIB


def sample_numbers(sample, torch_free, torch_total):
    '''The NVML + torch numbers of one read, MiB (bytes in).'''
    return {'torch_free_mib': mib(torch_free), 'torch_total_mib': mib(torch_total), 'nvml_used_mib': mib(sample['used']), 'nvml_free_mib': mib(sample['free']),
            'nvml_total_mib': mib(sample['total']), 'external_estimate_mib': external_estimate_mib(sample['used'], torch_total, torch_free)}


def _setting(groups, nocopy):
    if groups is None:
        return 'All Kitchen'
    return 'HG%s / nocopy %s' % (groups, 'on' if nocopy else 'off')


def _headroom_text(headroom_mib):
    return '2 GiB' if int(headroom_mib) == 2048 else '%d MiB' % int(headroom_mib)


def warning_text(kind, groups=None, nocopy=None, external_mib=None, nvml_free_mib=None, error=None, headroom_mib=HEADROOM_MIB):
    '''The log text. kind: 'external' (the headroom is not kept if the external use stays), 'collapsed', 'unreadable', 'node'.'''
    if kind == 'unreadable':
        return ('NVML から GPU の使用量を読めませんでした(%s)。ほかのプロセスの使用量は記録できません。構成の選択には影響しません(使用量では構成を変えません)。' % error)
    if kind == 'collapsed':
        return ('この GPU では %s で %s を残せる設計ですが、GPU の空きがすでに %d MiB まで減っており(NVML)、torch の空きも実際の空きまで落ちています。'
                'このときの外部使用量の推定は小さく出ます。他の GPU アプリを閉じて再実行するか、承知のうえで続行してください(構成は変えません)。'
                % (_setting(groups, nocopy), _headroom_text(headroom_mib), nvml_free_mib))
    if kind == 'node':
        return ('現在ほかのプロセスが約 %d MiB 使用しています。この GPU の生成処理は %s の余白を残す設計ですが、外部の使用量が多いとその余白は保証できません。'
                '他の GPU アプリを閉じて再実行するか、承知のうえで続行してください(構成は使用量では変えません)。' % (external_mib, _headroom_text(headroom_mib)))
    return ('この GPU では %s で %s を残せる設計ですが、現在ほかのプロセスが約 %d MiB 使用しているため、その余白は保証できません。'
            '他の GPU アプリを閉じて再実行するか、承知のうえで続行してください(構成は変えません)。' % (_setting(groups, nocopy), _headroom_text(headroom_mib), external_mib))


def build_section(sample, torch_free, torch_total, groups, nocopy, predicted_min_free_mib, error=None, headroom_mib=HEADROOM_MIB):
    '''The manifest section ``vram_headroom`` at step 1 (sample None: NVML was not read, ``error`` says why). Pure: no I/O.
    predicted_min_free_mib None: the route has no prediction of its own (all_kitchen); the fields that need it stay None.'''
    section = {'headroom_mib': int(headroom_mib), 'chosen': {'groups': groups, 'nocopy': nocopy}, 'predicted_min_free_mib': None if predicted_min_free_mib is None else int(predicted_min_free_mib),
               'torch_free_mib': mib(torch_free), 'torch_total_mib': mib(torch_total), 'nvml_error': error, 'nvml_used_mib': None, 'nvml_free_mib': None, 'nvml_total_mib': None,
               'external_estimate_mib': None, 'predicted_min_free_with_external_mib': None, 'headroom_kept_if_external_stays': None, 'torch_free_collapsed': None,
               'min_nvml_free_mib': None, 'min_at_step': None, 'below_headroom_steps': [], 'step_numbering': 'one-based (the sampler step 0 is step 1)',
               'nvml_read_ms_max': None, 'step_read_failures': 0, 'at_node': None,
               'used_for': 'warning and record only; the head-group setting and nocopy are decided without it'}
    if sample is None:
        return section
    numbers = sample_numbers(sample, torch_free, torch_total)
    section.update(numbers)
    if predicted_min_free_mib is not None:
        with_external = int(predicted_min_free_mib) - numbers['external_estimate_mib']
        section['predicted_min_free_with_external_mib'] = with_external
        section['headroom_kept_if_external_stays'] = with_external >= int(headroom_mib)
    section['torch_free_collapsed'] = is_collapsed(numbers['torch_free_mib'], numbers['nvml_free_mib'], headroom_mib)
    if section['torch_free_collapsed']:
        section['external_estimate_note'] = ('torch free has dropped to the real free (the GPU is nearly full), so the estimate of the external use is small; '
                                             'the NVML free is the number to read')
    section['nvml_read_ms_max'] = round(sample['ms'], 4)
    return section


class Recorder:
    '''What one request keeps: its manifest section and the reader. Never raises into the run.'''

    def __init__(self, section, reader, headroom_mib=HEADROOM_MIB):
        self.section = section
        self.reader = reader
        self.headroom_mib = int(headroom_mib)

    def note_step(self, step):
        '''At the end of sampler step ``step`` (0-based, as the callback reports it): one NVML read; the lowest free and the steps below the headroom. Stops nothing.'''
        try:
            if self.reader is None or self.reader.error is not None:
                return
            sample = self.reader.read()
            section = self.section
            if sample is None:
                section['step_read_failures'] += 1
                section['last_step_read_error'] = self.reader.last_error
                return
            ms = round(sample['ms'], 4)
            if section['nvml_read_ms_max'] is None or ms > section['nvml_read_ms_max']:
                section['nvml_read_ms_max'] = ms
            free = mib(sample['free'])
            number = int(step) + 1
            if section['min_nvml_free_mib'] is None or free < section['min_nvml_free_mib']:
                section['min_nvml_free_mib'] = free
                section['min_at_step'] = number
            if free < self.headroom_mib:
                section['below_headroom_steps'].append(number)
        except Exception as exc:  # noqa: BLE001 - a record only
            self.section['step_read_failures'] = self.section.get('step_read_failures', 0) + 1
            self.section['last_step_read_error'] = '%s: %s' % (type(exc).__name__, exc)


def begin(manifest, torch_free, torch_total, groups, nocopy, table, at_node=None, reader=None, headroom_mib=HEADROOM_MIB):
    '''Right after ``choose`` (all_kitchen: right after the final layer's gate, table None): read NVML once, write ``manifest['vram_headroom']``, log the warning when it applies,
    return the Recorder. Never raises. The arguments are what choose() already used (bytes) and its result; nothing returned here is read back by the choice.'''
    try:
        predicted = None if table is None else [t['predicted_min_free_mib'] for t in table if (t.get('groups'), t.get('nocopy')) == (groups, nocopy)][0]
        reader = open_reader() if reader is None else reader
        sample = reader.read() if reader.error is None else None
        error = None if sample is not None else (reader.error or reader.last_error or 'NVML returned no reading')
        section = build_section(sample, torch_free, torch_total, groups, nocopy, predicted, error, headroom_mib)
        section['at_node'] = None if at_node is None else dict(at_node)
        manifest['vram_headroom'] = section
        if sample is None:
            logging.warning('%s %s', LOG_PREFIX, warning_text('unreadable', error=error))
            if reader.error is None:
                reader.error = error      # a failed read at step 1: the later steps do not try again (the reason stays in the manifest)
        elif section['torch_free_collapsed']:
            logging.warning('%s %s', LOG_PREFIX, warning_text('collapsed', groups, nocopy, nvml_free_mib=section['nvml_free_mib'], headroom_mib=headroom_mib))
        elif section['headroom_kept_if_external_stays'] is False:
            logging.warning('%s %s', LOG_PREFIX, warning_text('external', groups, nocopy, external_mib=section['external_estimate_mib'], headroom_mib=headroom_mib))
        return Recorder(section, reader, headroom_mib)
    except Exception as exc:  # noqa: BLE001 - the warning and the record are not a reason to stop a run; the failure itself is recorded
        error = 'internal error in the headroom record: %s: %s' % (type(exc).__name__, exc)
        section = {'nvml_error': error, 'headroom_mib': int(headroom_mib), 'below_headroom_steps': [], 'step_read_failures': 0}
        manifest['vram_headroom'] = section
        logging.warning('%s %s', LOG_PREFIX, warning_text('unreadable', error=error))
        return Recorder(section, None, headroom_mib)


def read_at_node(headroom_mib=HEADROOM_MIB):
    '''At the node, before sampling: one NVML read next to torch's free, as a dict for the manifest; a warning once when the external use is above the headroom.
    Does not initialize CUDA (a process whose CUDA is not initialized gets a recorded reason). Never raises.'''
    try:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return {'nvml_error': 'CUDA is not initialized at the node; not read'}
        torch_free, torch_total = torch.cuda.mem_get_info()
        reader = open_reader()
        sample = reader.read() if reader.error is None else None
        if sample is None:
            error = reader.error or reader.last_error or 'NVML returned no reading'
            logging.info('%s vram headroom at the node: not read (%s)', LOG_PREFIX, error)
            return {'nvml_error': error}
        numbers = sample_numbers(sample, torch_free, torch_total)
        record = {'nvml_used_mib': numbers['nvml_used_mib'], 'nvml_free_mib': numbers['nvml_free_mib'], 'external_estimate_mib': numbers['external_estimate_mib'],
                  'torch_free_mib': numbers['torch_free_mib'], 'torch_free_collapsed': is_collapsed(numbers['torch_free_mib'], numbers['nvml_free_mib'], headroom_mib),
                  'nvml_read_ms': round(sample['ms'], 4), 'nvml_error': None}
        if record['external_estimate_mib'] > HEADROOM_MIB:      # a fixed threshold: the dedicated profile (0 headroom) must not warn about the screen's own share
            logging.warning('%s %s', LOG_PREFIX, warning_text('node', external_mib=record['external_estimate_mib'], headroom_mib=headroom_mib))
        return record
    except Exception as exc:  # noqa: BLE001
        return {'nvml_error': 'internal error in the headroom read: %s: %s' % (type(exc).__name__, exc)}


# --- NVML reads for the planner and the pre-run check. NVML allocates no VRAM and creates no CUDA context, so these may run before CUDA is initialized.

def _visible_device_selector(environ=None):
    '''(how NVML finds the device CUDA would use as device 0, a reason when no device is visible). ('index', n) | ('uuid', text) | (None, reason).
    CUDA_VISIBLE_DEVICES unset: NVML index 0. Empty or a negative first entry: no device is visible. A number is read as an NVML index (it is the CUDA index only when
    CUDA_DEVICE_ORDER=PCI_BUS_ID or there is one GPU; the source text says so); GPU-... / MIG-... is a UUID.'''
    env = os.environ if environ is None else environ
    value = env.get('CUDA_VISIBLE_DEVICES')
    if value is None:
        return ('index', 0), None
    first = value.split(',')[0].strip()
    if first == '':
        return None, 'CUDA_VISIBLE_DEVICES is empty: no CUDA device is visible'
    if first.startswith(('GPU-', 'MIG-')):
        return ('uuid', first), None
    try:
        index = int(first)
    except ValueError:
        return None, 'CUDA_VISIBLE_DEVICES=%r cannot be read as an NVML device' % value
    if index < 0:
        return None, 'CUDA_VISIBLE_DEVICES=%s: no CUDA device is visible' % value
    return ('index', index), None


def open_reader_without_cuda(environ=None):
    '''(NvmlReader, source text) for the device CUDA would use as device 0, found without initializing CUDA (the UUID path of open_reader needs CUDA). Never raises: a failure is the
    reader's ``error`` and the source text says why.'''
    selector, reason = _visible_device_selector(environ)
    if selector is None:
        return NvmlReader(error=reason), reason
    kind, value = selector
    try:
        lib = _load_library()
        handle = ctypes.c_void_p()
        if kind == 'index':
            #  (CUDA vs NVML device ordering): a number is CUDA's order; NVML numbers by PCI bus. They agree only with CUDA_DEVICE_ORDER=PCI_BUS_ID or one GPU: otherwise the device
            # cannot be matched without CUDA, and no other GPU's value is taken as this one's (the reader is "not readable": the existing policy of an unreadable NVML applies)
            env = os.environ if environ is None else environ
            count = ctypes.c_uint()
            if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
                raise NvmlUnavailable('nvmlDeviceGetCount_v2 failed: the CUDA device cannot be matched to an NVML device')
            if int(count.value) > 1 and env.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
                raise NvmlUnavailable('%d GPUs and CUDA_DEVICE_ORDER is not PCI_BUS_ID: without CUDA initialized, CUDA device %d cannot be matched to an NVML device (not determinable)'
                                      % (int(count.value), value))
            code = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(value), ctypes.byref(handle))
            what = 'NVML device index %d (CUDA is not initialized, so the CUDA device is taken to be this one; with CUDA_DEVICE_ORDER unset the CUDA and NVML order can differ on a machine with several GPUs)' % value
        else:
            code = lib.nvmlDeviceGetHandleByUUID(value.encode('ascii'), ctypes.byref(handle))
            what = 'NVML device %s (CUDA is not initialized; the device of CUDA_VISIBLE_DEVICES)' % value
        if code != 0:
            raise NvmlUnavailable('%s failed (code %s)' % ('nvmlDeviceGetHandleByIndex_v2' if kind == 'index' else 'nvmlDeviceGetHandleByUUID', code))
        return NvmlReader(lib, handle), what
    except NvmlUnavailable as exc:
        return NvmlReader(error=str(exc)), str(exc)
    except Exception as exc:  # noqa: BLE001 - ctypes / the library in any state
        return NvmlReader(error='%s: %s' % (type(exc).__name__, exc)), '%s: %s' % (type(exc).__name__, exc)


def _cuda_initialized():
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001 - torch in any state: counts as not initialized
        return False


def read_device_memory(environ=None):
    '''One NVML read of this process' GPU: ({'total_mib', 'free_mib', 'used_mib', 'source'}, None) or (None, reason). With CUDA initialized the device is found by its UUID (open_reader);
    without it by index 0 or CUDA_VISIBLE_DEVICES (open_reader_without_cuda). Never raises, never allocates VRAM, never initializes CUDA.'''
    try:
        if _cuda_initialized():
            reader, source = open_reader(), 'NVML (the UUID of the torch device)'
        else:
            reader, source = open_reader_without_cuda(environ)
        if reader.error is not None:
            return None, reader.error
        sample = reader.read()
        if sample is None:
            return None, reader.last_error or 'NVML returned no reading'
        return {'total_mib': mib(sample['total']), 'free_mib': mib(sample['free']), 'used_mib': mib(sample['used']), 'source': source}, None
    except Exception as exc:  # noqa: BLE001 - a record only
        return None, 'internal error in the NVML read: %s: %s' % (type(exc).__name__, exc)


def device_identity():
    '''which GPU this ComfyUI uses, in the numbers people see in nvidia-smi: ({'nvml_index', 'device_count', 'name', 'pci_bus_id', 'total_mib', 'torch_index'}, None)
    or (None, reason). Only when CUDA is already initialized (ComfyUI on a GPU initializes it at start): the device is found by the UUID of torch's current device, so the
    answer holds with several GPUs, --cuda-device, --default-device and any CUDA_DEVICE_ORDER. Never initializes CUDA, never allocates VRAM, never raises.'''
    try:
        if not _cuda_initialized():
            return None, 'CUDA is not initialized in this process'
        import torch
        torch_index = int(torch.cuda.current_device())      # ComfyUI's device
        props = torch.cuda.get_device_properties(torch_index)
        reader = open_reader(torch_index)
        if reader.error is not None:
            return None, reader.error
        lib = reader.lib
        nvml_index, count = ctypes.c_uint(), ctypes.c_uint()
        if lib.nvmlDeviceGetIndex(reader.handle, ctypes.byref(nvml_index)) != 0 or lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return None, 'nvmlDeviceGetIndex / nvmlDeviceGetCount_v2 failed'
        bus = '%04x:%02x:%02x.0' % (int(getattr(props, 'pci_domain_id', 0)), int(getattr(props, 'pci_bus_id', 0)), int(getattr(props, 'pci_device_id', 0)))
        return {'nvml_index': int(nvml_index.value), 'device_count': int(count.value), 'name': str(props.name), 'pci_bus_id': bus,
                'total_mib': int(props.total_memory) // MIB, 'torch_index': torch_index}, None
    except Exception as exc:  # noqa: BLE001 - a display only
        return None, 'device identity not readable (%s: %s)' % (type(exc).__name__, exc)


def torch_process_now_mib():
    '''(torch_total - torch_free) in MiB when CUDA is initialized, else 0 (the process holds nothing torch knows of). On WDDM this does not see other processes.'''
    try:
        import torch
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return 0
        free, total = torch.cuda.mem_get_info()
        return max(0, (int(total) - int(free)) // MIB)
    except Exception:  # noqa: BLE001
        return 0
