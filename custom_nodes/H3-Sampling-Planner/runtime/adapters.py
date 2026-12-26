# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Runtime adapter: the narrow wrappers the kit puts on upstream and ComfyUI callables, installed once, idempotently, and removable.

Nothing here edits a file. Every wrapper is a new function that calls the original it replaced; it is inert (calls straight through) unless the kit own option is in the transformer options or a planner request is running. The adapters:

  try_project         kitchen_qkv.ChunkedKitchenQKVProjector.try_project       remember the projector for the call; with head groups requested, a result
                                                                              that is not the head-grouped one stops the run (no silent fallback)
  run_streamed        kitchen_qkv.run_streamed_kitchen_qkv                      head groups requested: the head-grouped QKV instead of the full carrier
  create_held_qkv     kitchen_qkv.create_held_qkv                              while a head-group carrier is being built (head_group.BORROWED_HELD is set):
                                                                              hand the stock producer the block's held QKV as a group view, no new acquisition
  execute_projected   kitchen_qkv.ChunkedKitchenAttentionBackend.execute_projected   head-grouped QKV: the head-group attention
  finish_single_qk    qkv.int8.HeldConvRotINT8QKV._finish_single_qk              inside a planner request: RMSNorm + RoPE in the fused Comfy Kitchen kernel
  memory_patch        apply.install_memory_patch                               exact_mlp option: the bounded MLP config is built with fused_norm_quantize off
  attention_call      comfy.ldm.minimax.model.Attention.__call__                inside a planner request: drop the lazy row source from the options dict
                                                                              after the attention call, so it does not live through the MLP
  embedding_chunk     comfy.ldm.minimax.model.MiniMaxH3Model._embed_and_pack     row-chunked patch projection (embedding_chunked.py)

install() checks before it changes anything that each target is still the plain function it was written against (a function of upstream, or of
torch for Module.__call__): a wrapper another package has put there stops the install. A failure part way puts back every wrapper this call had
installed, in reverse. A second install() with the same wrappers in place does nothing; verify() tells whether they are all still the current ones.
'''

import contextlib
import dataclasses
import functools
import threading
import types

from . import head_group
from . import upstream as up

OWNER = head_group.ADAPTER_OWNER_ATTR
EXACT_MLP_OPTION = 'h3_optimizations_exact_mlp'   # the prefix is what upstream's prepare step copies to the live options
ADAPTERS = ('try_project', 'run_streamed', 'create_held_qkv', 'execute_projected', 'finish_single_qk', 'memory_patch', 'attention_call', 'embedding_chunk')


class AdapterError(RuntimeError):
    pass


class ForeignPatchError(AdapterError):
    pass


_LOCK = threading.RLock()
_RECORDS = []        # installed adapters, in install order: {'name', 'container', 'attr', 'original', 'wrapper', 'own', 'undo'}
_ACTIVE = [0]        # planner sampler requests in progress


def request_active():
    return _ACTIVE[0] > 0


@contextlib.contextmanager
def request():
    '''Marks a planner sampler request: finish_single_qk and attention_call act only inside one.'''
    with _LOCK:
        _ACTIVE[0] += 1
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE[0] -= 1


# --- the wrappers

def _wrap_try_project(original):
    def try_project(self, module, x, rope_freqs, *, layer_index, transformer_options):
        if head_group.head_groups_requested(transformer_options) <= 1:
            return original(self, module, x, rope_freqs, layer_index=layer_index, transformer_options=transformer_options)
        token = head_group.CURRENT_PROJECTOR.set(self)
        try:
            result = original(self, module, x, rope_freqs, layer_index=layer_index, transformer_options=transformer_options)
        finally:
            head_group.CURRENT_PROJECTOR.reset(token)
        if not head_group.is_prepared(result):
            raise head_group.HeadGroupError(
                'head groups were requested but the Kitchen projector did not take the head-grouped route (it returned %s); stopping instead of '
                'running the full-head path' % (type(result).__name__,))
        return result
    return try_project


def _wrap_run_streamed(original):
    def run_streamed_kitchen_qkv(module, x, rope_freqs, *, layer_index, transformer_options, spec, chunk_rows, projection_mode,
                                 strided_qk_input=False, v_mode='retain'):
        if head_group.BORROWED_HELD.get() is not None or head_group.head_groups_requested(transformer_options) <= 1:   # a group's own call is the stock one
            return original(module, x, rope_freqs, layer_index=layer_index, transformer_options=transformer_options, spec=spec,
                            chunk_rows=chunk_rows, projection_mode=projection_mode, strided_qk_input=strided_qk_input, v_mode=v_mode)
        projector = head_group.CURRENT_PROJECTOR.get()
        if projector is None:
            raise head_group.HeadGroupError('head groups were requested outside a Kitchen projector call')
        describe_linear = up.mod('qkv.formats').describe_linear
        groups = head_group.head_groups_for(module, describe_linear(module.qkv_proj), True, projector, x, transformer_options)
        kitchen = up.mod('kitchen_qkv').resolve_kitchen(x.device)
        if kitchen is None:
            raise head_group.HeadGroupError('no INT8 attention producer is available for the head groups')
        return head_group.prepare_head_grouped(projector, kitchen, module, x, rope_freqs, groups)
    return run_streamed_kitchen_qkv


def _wrap_create_held_qkv(original):
    native = up.mod('qkv.streamed').PROJECTION_NATIVE

    def create_held_qkv(module, sample, projection_mode=native):
        borrowed = head_group.BORROWED_HELD.get()
        if borrowed is None:
            return original(module, sample, projection_mode)
        return borrowed.lend(module, sample, projection_mode)
    return create_held_qkv


def _wrap_execute_projected(original):
    def execute_projected(self, module, prepared):
        if not head_group.is_prepared(prepared):
            return original(self, module, prepared)
        if not self.stream_output or prepared.output_buffer is None:
            raise head_group.HeadGroupError('head-grouped attention needs streamed output')
        kitchen = up.mod('kitchen_qkv').resolve_kitchen()
        if kitchen is None:
            raise head_group.HeadGroupError('no INT8 attention producer is available')
        output_layout = up.mod('native.int8_attention').OUTPUT_NHD
        try:
            return head_group.execute_head_grouped(self, kitchen, module, prepared, output_layout)
        finally:
            prepared.release()
    return execute_projected


def _wrap_finish_single_qk(original):
    def _finish_single_qk(self, projected, rope, norm):
        if not request_active():
            return original(self, projected, rope, norm)
        return head_group.finish_qk(self, projected, rope, norm, int(self.attention.heads))
    return _finish_single_qk


def _wrap_memory_patch(original):
    def install(model_patcher, config=None, *, force_rebuild=False):
        options = model_patcher.model_options.get('transformer_options', {})
        if options.get(EXACT_MLP_OPTION):
            memory_config = up.mod('memory.config')
            config = config or memory_config.ActivationMemoryConfig()
            if config.fused_norm_quantize:
                config = dataclasses.replace(config, fused_norm_quantize=False)
        return original(model_patcher, config, force_rebuild=force_rebuild)
    return install


def _wrap_attention_call(original):
    key = up.mod('normalized_rows').NORM1_SOURCE_KEY

    def __call__(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            if request_active():
                options = kwargs.get('transformer_options')
                if isinstance(options, dict):
                    options.pop(key, None)
    return __call__


# --- install / verify / uninstall

def _container_attr(container, attr):
    '''(current value without descriptor binding, whether the container defines it itself).'''
    namespace = vars(container)
    if attr in namespace:
        return namespace[attr], True
    return getattr(container, attr), False


def _check_plain(name, current, roots):
    if not isinstance(current, types.FunctionType):
        raise ForeignPatchError('%s: the target is %r, not a plain function' % (name, type(current).__name__))
    root = str(getattr(current, '__module__', '')).split('.')[0]
    if root not in roots or hasattr(current, '__wrapped__'):
        raise ForeignPatchError('%s: the target %s.%s is not the plain function it was written against (another package has wrapped it); stopping instead of '
                                'stacking on an unknown patch' % (name, getattr(current, '__module__', '?'), getattr(current, '__qualname__', '?')))


def _targets():
    '''(name, container, attribute, wrapper factory, allowed module roots of the original)'''
    kq = up.mod('kitchen_qkv')
    import comfy.ldm.minimax.model as minimax
    return [
        ('try_project', kq.ChunkedKitchenQKVProjector, 'try_project', _wrap_try_project, (up.PACKAGE,)),
        ('run_streamed', kq, 'run_streamed_kitchen_qkv', _wrap_run_streamed, (up.PACKAGE,)),
        ('create_held_qkv', kq, 'create_held_qkv', _wrap_create_held_qkv, (up.PACKAGE,)),
        ('execute_projected', kq.ChunkedKitchenAttentionBackend, 'execute_projected', _wrap_execute_projected, (up.PACKAGE,)),
        ('finish_single_qk', up.mod('qkv.int8').HeldConvRotINT8QKV, '_finish_single_qk', _wrap_finish_single_qk, (up.PACKAGE,)),
        ('memory_patch', up.mod('apply'), 'install_memory_patch', _wrap_memory_patch, (up.PACKAGE,)),
        ('attention_call', minimax.Attention, '__call__', _wrap_attention_call, ('torch',)),
    ]


def _find(name):
    for record in _RECORDS:
        if record['name'] == name:
            return record
    return None


def _restore(record):
    if record.get('undo') is not None:
        record['undo']()
    else:
        container, attr = record['container'], record['attr']
        if record['own']:
            setattr(container, attr, record['original'])
        else:
            delattr(container, attr)


def install(embed_chunk_rows=True):
    '''Install every adapter that is not installed yet. Returns the names newly installed (empty when everything was in place).
    Raises ForeignPatchError / AdapterError, with this call's installs already undone, when a target is not as expected.'''
    from . import embedding_chunked
    done = []
    with _LOCK:
        try:
            for name, container, attr, factory, roots in _targets():
                existing = _find(name)
                current, own = _container_attr(container, attr)
                if existing is not None:
                    if current is not existing['wrapper']:
                        raise ForeignPatchError('%s: installed by H3 Sampling Planner earlier, but the target has been replaced since' % name)
                    continue
                if getattr(current, OWNER, None) is not None:
                    raise ForeignPatchError('%s: the target carries an adapter marker (%s) this process has no record of' % (name, getattr(current, OWNER)))
                _check_plain(name, current, roots)
                wrapper = functools.wraps(current)(factory(current))
                setattr(wrapper, OWNER, name)
                setattr(container, attr, wrapper)
                record = {'name': name, 'container': container, 'attr': attr, 'original': current, 'wrapper': wrapper, 'own': own, 'undo': None}
                _RECORDS.append(record)
                done.append(name)
            if embed_chunk_rows and _find('embedding_chunk') is None:
                try:
                    installed_now = embedding_chunked.install(force=True)
                except embedding_chunked.H3EmbeddingChunkError as exc:
                    raise AdapterError('embedding_chunk: %s' % exc) from exc
                _RECORDS.append({'name': 'embedding_chunk', 'container': None, 'attr': None, 'original': None, 'wrapper': None, 'own': False,
                                 'undo': embedding_chunked.uninstall})
                done.append('embedding_chunk')
                del installed_now
        except BaseException:
            for name in reversed(done):
                record = _find(name)
                try:
                    _restore(record)
                finally:
                    _RECORDS.remove(record)
            raise
    return done


def verify():
    '''Raises AdapterError unless every installed adapter is still the live one. Returns {name: True}.'''
    with _LOCK:
        problems = []
        status = {}
        for record in _RECORDS:
            if record['wrapper'] is None:
                from . import embedding_chunked
                ok = embedding_chunked.is_installed()
            else:
                current, _own = _container_attr(record['container'], record['attr'])
                ok = current is record['wrapper']
            status[record['name']] = ok
            if not ok:
                problems.append(record['name'])
        missing = [n for n in ADAPTERS if n not in status]
        if missing:
            problems += ['%s (not installed)' % n for n in missing]
        if problems:
            raise AdapterError('runtime adapters are not all in place: %s' % ', '.join(problems))
        return status


def status():
    with _LOCK:
        return {'installed': [r['name'] for r in _RECORDS], 'owner_marker': OWNER}


def uninstall():
    '''Put every original back, in reverse order. Returns the names restored.'''
    restored = []
    with _LOCK:
        while _RECORDS:
            record = _RECORDS[-1]
            try:
                _restore(record)
            finally:
                _RECORDS.pop()
            restored.append(record['name'])
    return restored
