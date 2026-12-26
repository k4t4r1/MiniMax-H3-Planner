# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Access to the separately installed H3-Optimizations package, and the interface check.

The overlay never writes to that package. It reads it through ``sys.modules`` (ComfyUI has loaded it as ``h3_optimizations``) and checks, before sampling, that every
symbol the kit touches exists with the signature the kit was written against (probe). Importing this module does not import the upstream package and does not
touch the GPU.

check() is what the Apply Planned H3 Backend calls at the node:
  * a missing package, module, class, function, constant or a different parameter list stops the run with the list of what is missing (the kit would call into code
    that is not there or means something else);
  * no source digest or reviewed-version comparison is performed. The actual required interfaces are checked.
'''

import importlib
import inspect
import sys
from pathlib import Path

PACKAGE = 'h3_optimizations'
LOG_PREFIX = '[H3 Sampling Planner]'


class UpstreamError(RuntimeError):
    pass


class IncompatibleUpstream(UpstreamError):
    pass


def package():
    '''The loaded H3-Optimizations package, or None.'''
    return sys.modules.get(PACKAGE)


def require_package():
    pkg = package()
    if pkg is None:
        raise IncompatibleUpstream('H3-Optimizations is not loaded (no %r module); install it separately alongside H3 Sampling Planner' % PACKAGE)
    return pkg


def mod(name):
    '''A submodule of the upstream package (importing it if needed); raises IncompatibleUpstream when it does not exist.'''
    require_package()
    full_name = '%s.%s' % (PACKAGE, name)
    loaded = sys.modules.get(full_name)
    # Read Python's live registry on every call: a replacement/removal must be
    # observed. An import in progress still needs importlib's module lock.
    if loaded is not None and not getattr(getattr(loaded, '__spec__', None), '_initializing', False):
        return loaded
    try:
        return importlib.import_module(full_name)
    except ImportError as exc:
        raise IncompatibleUpstream('upstream module %s.%s cannot be imported: %s' % (PACKAGE, name, exc)) from exc


class lazy:
    '''Attribute access on an upstream submodule, resolved at use (not at import of the kit).'''

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        return getattr(mod(self._name), attr)


def package_dir():
    pkg = require_package()
    return Path(pkg.__file__).resolve().parent


def version():
    pkg = package()
    return None if pkg is None else getattr(pkg, '__version__', None)


# --- the probe: every interface the kit uses, and the signature it expects

def _params(fn):
    try:
        return list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return None


class _Probe:
    def __init__(self):
        self.found = {}
        self.missing = []
        self.recorded = []       # interfaces that are absent or different but that the run does not need (recorded only, never a stop)

    def check(self, name, condition, detail='', required=True):
        ok = bool(condition)
        self.found[name] = ok
        if not ok:
            (self.missing if required else self.recorded).append('%s%s' % (name, (': ' + detail) if detail else ''))
        return ok

    def attr(self, name, owner, attr, params=None, required=True):
        '''owner.attr exists and, when params is given, its parameter names are exactly those. required=False: a failure is only recorded.'''
        got = getattr(owner, attr, None) if owner is not None else None
        if got is None:
            return self.check(name, False, 'missing', required)
        if params is not None:
            have = _params(got)
            return self.check(name, have == list(params), 'parameters %s, expected %s' % (have, list(params)), required)
        return self.check(name, True)


def probe(include_comfy=True, require_embedding=True):
    '''{'found': {interface: bool}, 'missing': [...], 'recorded': [...]}. Imports upstream submodules (CPU only).
    require_embedding: the chunked embedding is used (embed_chunk_rows > 0). Only then is the signature of ComfyUI's MiniMaxH3Model._embed_and_pack an
    interface the run needs (a difference is in 'missing' and stops the run); otherwise it is only listed in 'recorded'.'''
    p = _Probe()
    if package() is None:
        p.check('h3_optimizations package', False, 'not loaded')
        return {'found': p.found, 'missing': p.missing, 'recorded': p.recorded}

    def get(name):
        try:
            return mod(name)
        except IncompatibleUpstream as exc:
            p.check('module %s' % name, False, str(exc))
            return None

    kq = get('kitchen_qkv')
    ap = get('apply')
    mp = get('memory.patch')
    mc = get('memory.config')
    mf = get('memory.forward')
    mfl = get('memory.final_layer')
    nr = get('normalized_rows')
    md = get('model')
    i8 = get('qkv.int8')
    qs = get('qkv.streamed')
    qf = get('qkv.formats')
    rl = get('runtime.layout')
    env = get('environment')
    ni = get('native.int8_attention')
    af = get('attention_forward')

    if kq is not None:
        p.attr('kitchen_qkv.ChunkedKitchenQKVProjector.try_project', getattr(kq, 'ChunkedKitchenQKVProjector', None), 'try_project',
               ['self', 'module', 'x', 'rope_freqs', 'layer_index', 'transformer_options'])
        p.attr('kitchen_qkv.run_streamed_kitchen_qkv', kq, 'run_streamed_kitchen_qkv',
               ['module', 'x', 'rope_freqs', 'layer_index', 'transformer_options', 'spec', 'chunk_rows', 'projection_mode', 'strided_qk_input', 'v_mode'])
        p.attr('kitchen_qkv.ChunkedKitchenAttentionBackend.execute_projected', getattr(kq, 'ChunkedKitchenAttentionBackend', None), 'execute_projected',
               ['self', 'module', 'prepared'])
        p.attr('kitchen_qkv.resolve_kitchen', kq, 'resolve_kitchen', ['device'])
        p.attr('kitchen_qkv._quantize_q_chunk', kq, '_quantize_q_chunk', ['kitchen', 'global_carrier', 'q'])
        p.attr('kitchen_qkv._qk_chunk_kwargs', kq, '_qk_chunk_kwargs')
        p.attr('kitchen_qkv.PreparedStreamedKitchenQKV', kq, 'PreparedStreamedKitchenQKV')
        for const in ('PRODUCER_ABI_VERSION', 'V_MODE_RETAIN', 'V_MODE_TWO_PASS', 'CHUNK_ROWS', 'PROJECTION_NATIVE', 'PROJECTION_FORCE_INT8'):
            p.attr('kitchen_qkv.%s' % const, kq, const)
        p.attr('kitchen_qkv.create_held_qkv', kq, 'create_held_qkv', ['module', 'sample', 'projection_mode'])
        p.attr('kitchen_qkv.carrier_kv_tile', kq, 'carrier_kv_tile')
        # instances, not __init__ signatures: upstream's own sparse install replaces ChunkedKitchenQKVProjector.__init__ with an (*args, **kwargs) wrapper
        try:
            backend = kq.ChunkedKitchenAttentionBackend(stream_output=True, query_chunk_rows=kq.CHUNK_ROWS)
            for name in ('stream_output', 'query_chunk_rows'):
                p.check('ChunkedKitchenAttentionBackend has %s' % name, hasattr(backend, name))
        except Exception as exc:  # noqa: BLE001
            p.check('ChunkedKitchenAttentionBackend(stream_output, query_chunk_rows)', False, '%s: %s' % (type(exc).__name__, exc))
        try:
            proj = kq.ChunkedKitchenQKVProjector(convrot_int8_projection=True, stream_output=True, streamed_q=True)
            for name in ('chunk_rows', 'stream_output', 'force_weights_bf16', 'fp8_projection', 'convrot_int8_projection', 'kv_tile', 'strided_qk_input', 'v_mode'):
                p.check('ChunkedKitchenQKVProjector has %s' % name, hasattr(proj, name))
        except Exception as exc:  # noqa: BLE001
            p.check('ChunkedKitchenQKVProjector(convrot_int8_projection, stream_output, streamed_q)', False, '%s: %s' % (type(exc).__name__, exc))
    if i8 is not None:
        qkv = getattr(i8, 'HeldConvRotINT8QKV', None)
        p.attr('qkv.int8.HeldConvRotINT8QKV._finish_single_qk', qkv, '_finish_single_qk', ['self', 'projected', 'rope', 'norm'])
        p.attr('qkv.int8.HeldConvRotINT8QKV._carrier', qkv, '_carrier')
        p.attr('qkv.int8.HeldConvRotINT8QKV.project_rows', qkv, 'project_rows', ['self', 'x', 'rope_freqs', 'rows'])
        lin = getattr(i8, 'HeldConvRotINT8Linear', None)
        p.attr('qkv.int8.HeldConvRotINT8Linear.linear_range', lin, 'linear_range', ['self', 'x', 'start', 'end'])
        p.attr('qkv.int8.HeldConvRotINT8Linear.linear_range_prequantized', lin, 'linear_range_prequantized',
               ['self', 'qdata', 'scale', 'start', 'end', 'out_dtype'])
        p.attr('qkv.int8.LazyConvRotINT8Linear', i8, 'LazyConvRotINT8Linear')
    if qs is not None:
        p.attr('qkv.streamed.create_held_qkv', qs, 'create_held_qkv')
    if qf is not None:
        p.attr('qkv.formats.describe_linear', qf, 'describe_linear')
    if ap is not None:
        p.attr('apply.install_memory_patch', ap, 'install_memory_patch', ['model_patcher', 'config', 'force_rebuild'])
    if mp is not None:
        p.attr('memory.patch.install', mp, 'install', ['model_patcher', 'config', 'force_rebuild'])
        for const in ('OWNER_MARKER', 'SIGNATURE_MARKER', 'BLOCKS_ATTR'):
            p.attr('memory.patch.%s' % const, mp, const)
    if mc is not None:
        cfg = getattr(mc, 'ActivationMemoryConfig', None)
        fields = getattr(cfg, '__dataclass_fields__', {}) if cfg is not None else {}
        for name in ('mode', 'chunk_rows', 'alignment', 'strict', 'prefer_held_weights', 'fused_norm_quantize'):
            p.check('memory.config.ActivationMemoryConfig.%s' % name, name in fields)
    if mf is not None:
        p.attr('memory.forward._quantize_norm_modulation', mf, '_quantize_norm_modulation')
        p.attr('memory.forward._run_held_native_gated', mf, '_run_held_native_gated')
    if mfl is not None:
        for const in ('FINAL_LAYER_KEY', 'OWNER_MARKER', 'CUBE_STATE_MARKER'):
            p.attr('memory.final_layer.%s' % const, mfl, const)
    if nr is not None:
        p.attr('normalized_rows.NORM1_SOURCE_KEY', nr, 'NORM1_SOURCE_KEY')
        rows = getattr(nr, 'NormalizedRows', None)
        p.attr('NormalizedRows.write_attention_residual', rows, 'write_attention_residual', ['self', 'rows', 'start', 'stop', 'project', 'project_residual'])
        p.attr('NormalizedRows.finish_attention_residual', rows, 'finish_attention_residual', ['self'])
        p.check('NormalizedRows.attention_residual_pending', rows is not None and isinstance(inspect.getattr_static(rows, 'attention_residual_pending', None), property))
    if md is not None:
        p.attr('model.get_minimax_h3_model', md, 'get_minimax_h3_model')
        p.attr('model.get_h3_blocks', md, 'get_h3_blocks')
    if rl is not None:
        p.attr('runtime.layout.resolve_layout', rl, 'resolve_layout')
    if env is not None:
        p.attr('environment.RuntimeEnvironment', env, 'RuntimeEnvironment')
    if ni is not None:
        p.attr('native.int8_attention.OUTPUT_NHD', ni, 'OUTPUT_NHD')
    if af is not None:
        p.attr('attention_forward.make_forward', af, 'make_forward')
    diag = get('diagnostics')
    if diag is not None:
        p.attr('diagnostics.stage', diag, 'stage', ['name'])
    staging = get('native.v_staging')
    if staging is not None:
        p.attr('native.v_staging.TwoPassVCarrier', staging, 'TwoPassVCarrier')
    if include_comfy:
        try:
            import comfy.quant_ops
            import comfy.ldm.minimax.model as minimax
            p.check('comfy_kitchen.rms_rope_split_half_', hasattr(comfy.quant_ops.ck, 'rms_rope_split_half_'))
            p.check('comfy.ldm.minimax.model.Attention', isinstance(getattr(minimax, 'Attention', None), type))
            p.attr('comfy.ldm.minimax.model.MiniMaxH3Model._embed_and_pack', getattr(minimax, 'MiniMaxH3Model', None), '_embed_and_pack',
                   ['self', 'video_x', 'audio_x', 'context', 'layout', 'payload', 'transformer_options'], required=bool(require_embedding))
            for name in ('optimized_attention', 'AttentionTensorContainer'):
                p.attr('comfy.ldm.minimax.model.%s' % name, minimax, name)
        except Exception as exc:  # noqa: BLE001 - a missing ComfyUI part is an incompatibility, not a crash
            p.check('comfy minimax model', False, '%s: %s' % (type(exc).__name__, exc))
    return {'found': p.found, 'missing': p.missing, 'recorded': p.recorded}


def check(require_embedding=True, result=None):
    """Return the installed version and interface probe results, or raise for a missing required interface.
    require_embedding: the chunked embedding is used by the run (embed_chunk_rows > 0).
    """
    result = probe(require_embedding=bool(require_embedding)) if result is None else result
    record = {'version': version(), 'missing': list(result['missing']), 'recorded': list(result.get('recorded', ()))}
    if record['missing']:
        raise IncompatibleUpstream('%s the installed H3-Optimizations (%s) or ComfyUI does not provide the required interface: %s'
                                   % (LOG_PREFIX, record['version'], '; '.join(record['missing'])))
    return record
