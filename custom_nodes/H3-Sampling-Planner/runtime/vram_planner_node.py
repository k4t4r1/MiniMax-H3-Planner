# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Prepare the VRAM plan and pass it to Apply Planned H3 Backend via H3_VRAM_PLAN.

The user chooses Spark or Kitchen. Route selection uses the GPU's total capacity,
the configured reserve and the estimation margin. The planner reads the total from
the active CUDA device or NVML. The live free-memory check does not choose a new route.
The CPU tokenizer counts the prompt when available. Otherwise the planner estimates
the count from the text length and labels the estimate.

The planner blocks requests that exceed the audio input limit, hit a hard constraint, exceed the VRAM budget or fail the live memory check.
Incomplete estimates and extrapolation do not, on their own, block a request.
The model context limit and tokenizer rejection are hard constraints. The report separates text, image and total conditioning tokens.
'''

import json
import logging
import sys
import threading
import time

from comfy_execution.graph_utils import ExecutionBlocker
from comfy_api.latest import io

from . import audio_guide as audio_guide_mod
from . import request_plans
from . import environment_check, environment_sheet
from . import sampling_profile
from . import vram_headroom
from . import vram_plan
from . import references
from . import reference_profile, reference_fit

LOG_PREFIX = '[H3 Sampling Planner]'
NODE_ID = 'H3SamplingPlanner'
PLAN_TYPE = 'H3_VRAM_PLAN'
VramPlan = io.Custom(PLAN_TYPE)
CONSUMER_CLASS = 'MiniMaxH3ImageToVideo'          # the node whose ``length`` takes the FRAMES output: its prompt gives the text
FRAMES_OUTPUT_INDEX = 2  # Keep FRAMES at output 2 for saved workflow links.
STREAM_DECODE_CLASS = 'H3StreamDecodeSave'         # the video decode the video phase line was measured with
OUTPUT_COUNT = 9  # Keep AUDIO_GUIDE at output 8 for saved workflow links.
REPORT_OUTPUT_INDEX = 6
STEPS_OUTPUT_INDEX = 7
SPECTRUM_OUTPUT_INDEX = 9
assert STEPS_OUTPUT_INDEX == sampling_profile.PLANNER_STEPS_OUTPUT_INDEX and NODE_ID == sampling_profile.PLANNER_CLASS      # the graph reader (sampling_profile.graph_sampling_of) and this node name the same output
UI_KEY = 'h3_vram_plan'                             # the key of the ui message the display script reads after the run
MIB = 1 << 20
STRING_INPUTS = ('value', 'text', 'string', 'prompt')   # the inputs of a string node that hold its text when the prompt is linked to one
TOKENIZER_KEY = 'qwen3vl_32b'


NO_CUDA_DEVICE = 'NO CUDA DEVICE: ComfyUI runs on the CPU'


def _available_samplers():
    import comfy.samplers
    names = list(comfy.samplers.KSampler.SAMPLERS)
    if 'euler' not in names or 'res_multistep' not in names:
        raise RuntimeError('the required H3 samplers (euler, res_multistep) are not registered')
    return names


def comfy_runs_on_cpu():
    '''Whether ComfyUI uses the CPU as its device (--cpu, or comfy.model_management already in CPU state). Reads flags only: get_torch_device() would initialize CUDA, so it is not called.'''
    try:
        mm = sys.modules.get('comfy.model_management')
        if mm is not None and getattr(mm, 'cpu_state', None) == getattr(getattr(mm, 'CPUState', None), 'CPU', object()):
            return True
        from comfy.cli_args import args
        return bool(getattr(args, 'cpu', False))
    except Exception:  # noqa: BLE001 - not readable: not CPU (the GPU readings below decide)
        return False


def read_total_vram_mib():
    '''(total VRAM in MiB, source) of device 0, or (None, reason). ComfyUI on the CPU: (None, NO_CUDA_DEVICE), NVML is not read either (it reads a GPU ComfyUI does not use). CUDA
    initialized: torch's device property. Not initialized: NVML's total (vram_headroom; the source text says it). Neither readable: (None, reason). Never initializes CUDA, never
    allocates VRAM.'''
    if comfy_runs_on_cpu():
        return None, NO_CUDA_DEVICE
    reasons = []
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            # Query the device selected by ComfyUI, which may differ from physical GPU 0.
            comfy_index = int(torch.cuda.current_device())
            return (int(torch.cuda.get_device_properties(comfy_index).total_memory) // MIB,
                    'torch.cuda.get_device_properties(%d).total_memory, %s (CUDA already initialized; the device ComfyUI uses)' % (comfy_index, torch.cuda.get_device_name(comfy_index)))
        reasons.append('CUDA is not initialized in this process')
    except Exception as exc:  # noqa: BLE001 - an unreadable total is "unknown", not a reason to stop
        reasons.append('torch: %s: %s' % (type(exc).__name__, exc))
    sample, error = vram_headroom.read_device_memory()
    if sample is not None:
        return int(sample['total_mib']), 'NVML total (CUDA is not initialized): %s' % sample['source']
    reasons.append('NVML: %s' % error)
    return None, 'not readable: %s' % '; '.join(reasons)


def display_summary(plan):
    '''the numbers the node shows after the run (web/vram_plan_display.js renderBackend): the size, the needed VRAM (the predicted peak of the run), what the GPU
    leaves for it (total - user headroom - estimation margin), the phase of the peak, and the lengths of the audio guide. The details stay in PLAN_REPORT.'''
    phases = {name: p['peak_mib'] for name, p in plan['phases'].items() if p.get('peak_mib') is not None}
    audio = None
    guide = (plan.get('inputs') or {}).get('audio_guide')
    if guide and 'input_seconds' in guide:
        limit = plan.get('audio_guide_input_limit') or {}
        support = (plan.get('audio_guide_vram') or {}).get('support') or {}
        rate = limit.get('input_sample_rate')
        audio = {'limit': limit.get('status'), 'support': support.get('status'), 'encoded_seconds': support.get('encoded_seconds'), 'used_seconds': guide.get('seconds_used'),
                 'input_seconds_text': audio_guide_mod.exact_seconds_text(limit['input_samples'], rate) if limit else '%.3f' % guide['input_seconds'],
                 'max_seconds_text': audio_guide_mod.exact_seconds_text(limit['max_samples'], rate) if limit else None,
                 'input_samples': limit.get('input_samples'), 'max_samples': limit.get('max_samples'), 'rate': rate}
    first, last = bool(plan['inputs'].get('first_frame')), bool(plan['inputs'].get('last_frame'))
    step_input = 'normal_steps'
    return {'width': plan['inputs']['width'], 'height': plan['inputs']['height'], 'frames': plan['inputs']['frames'], 'steps': plan['expected_steps'],
            'step_input': step_input, 'effective_sampler': plan['expected_sampler'],
            'mode': 'Ref2VA' if plan['inputs'].get('reference') else (('FL2V' if last else 'F2V') if first else ('L2V' if last else 'T2V')),
            'total_vram_mib': plan['total_vram_mib'], 'user_headroom_mib': plan['user_headroom_mib'], 'margin_mib': plan['estimation_margin_mib'],
            'use_user_headroom': plan['inputs'].get('use_user_headroom', True) is not False,
            'headroom_rule': 'profile (a request without the switch)' if plan['inputs'].get('use_user_headroom', True) is None else 'switch',
            'peak_mib': plan['workflow_peak_mib'], 'peak_is_lower_bound': plan['workflow_peak_is_lower_bound'], 'peak_phase': max(phases, key=phases.get) if phases else None,
            'model_outside': plan['model_range']['status'] == vram_plan.MODEL_OUTSIDE, 'audio': audio,
            'cpu_mode': plan.get('total_vram_source') == NO_CUDA_DEVICE,
            'backend': plan.get('backend', 'Kitchen'), 'spectrum_enabled': plan.get('spectrum_enabled', False),
            'spark_estimate': plan.get('spark_estimate'), 'kitchen_estimate': plan.get('kitchen_estimate'),
            'ram_estimate': plan.get('ram_estimate'),
            'ref_size': reference_fit.label(plan['inputs']['reference']['auto_size'])
                        if (plan['inputs'].get('reference') or {}).get('auto_size') else None,
            **({'reference_w2': plan['phases'][vram_plan.TEXT_VISION_KEY]['detail']['w2']} if plan['inputs'].get('reference') else {}),
            'uncounted': ([{'phase': 'video_decode_save', 'decode': plan['inputs']['video_decode']['kind'], 'other': plan['inputs']['video_decode']['other']}]
                          if plan['inputs'].get('video_decode') else [])}      # the decode without a formula (recorded in the inputs only when it is not the stream decode)  # Report unmodelled video decoders separately.


# --- the tokenizer: one per process, CPU only

_tokenizer = {'object': None, 'error': None, 'tried': False}
_tokenizer_lock = threading.Lock()


def _make_tokenizer():
    '''ComfyUI's MiniMaxH3Tokenizer (no CLIP, no model weights; it reads the tokenizer files shipped with ComfyUI). Raises when it cannot be made.'''
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
    return MiniMaxH3Tokenizer()


def get_tokenizer():
    '''(tokenizer, None) or (None, reason); made once per process (a failure is remembered, not retried at every queue).'''
    with _tokenizer_lock:
        if not _tokenizer['tried']:
            _tokenizer['tried'] = True
            try:
                _tokenizer['object'] = _make_tokenizer()
            except Exception as exc:  # noqa: BLE001 - the plan falls back to an estimate
                _tokenizer['error'] = '%s: %s' % (type(exc).__name__, exc)
        return _tokenizer['object'], _tokenizer['error']


def reset_tokenizer():
    '''Forget the tokenizer (tests).'''
    with _tokenizer_lock:
        _tokenizer.update({'object': None, 'error': None, 'tried': False})


HARD_LIMIT_PREFIX = 'HARD_LIMIT: '       # the reason of a count that failed because the tokenizer REFUSES the prompt (a limit that exists), not because it could not be made
TOKENIZER_REFUSAL = 'exceeds the supported prompt length'  # MiniMaxH3Tokenizer.add_text


def count_text_tokens(text):
    '''(token count of the prompt text, source text) by the tokenizer, or (None, the reason it fell back). No image is passed (the image tokens are given by the plan's formula);
    the count is len(tokenize_with_weights(prompt)['qwen3vl_32b'][0]). when the tokenizer itself refuses the prompt (MiniMaxH3Tokenizer: "text segment exceeds the supported prompt length", or more than one
    batch) the reason starts with HARD_LIMIT_PREFIX: the stock encode would stop there too, so the planner blocks (every other failure still falls back to an estimate from the characters, with a warning).'''
    if text is None:
        return None, 'the prompt was not found'
    tokenizer, error = get_tokenizer()
    if tokenizer is None:
        return None, 'the tokenizer could not be made (%s)' % error
    try:
        result = tokenizer.tokenize_with_weights(text)
        batches = result[TOKENIZER_KEY]
        if len(batches) != 1:
            raise ValueError('MiniMax H3 text %s: %d token batches (the prompt is longer than one batch)' % (TOKENIZER_REFUSAL, len(batches)))
        return int(len(batches[0])), 'MiniMaxH3Tokenizer on the CPU'
    except Exception as exc:  # noqa: BLE001 - the plan falls back to an estimate, except for the tokenizer's own refusal
        refused = TOKENIZER_REFUSAL in str(exc)
        return None, '%sthe tokenizer could not count (%s: %s)' % (HARD_LIMIT_PREFIX if refused else '', type(exc).__name__, exc)


def _is_link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int)


def _text_of(graph, value):
    '''The text of a prompt input: a string, or a link to a node that has a string among STRING_INPUTS (one level). (None, None) when not readable.'''
    if isinstance(value, str):
        return value, 'literal'
    if _is_link(value):
        origin = graph.get(str(value[0])) or {}
        for name in STRING_INPUTS:
            text = (origin.get('inputs') or {}).get(name)
            if isinstance(text, str):
                return text, 'a string node (node %s, input %s)' % (value[0], name)
    return None, None


def find_prompt_text(graph, unique_id):
    '''(prompt text, source text) from the PROMPT of the request: the MiniMaxH3ImageToVideo nodes whose ``length`` input takes this planner's FRAMES output; the longest prompt
    when several do. (None, None) when none is found (the plan then uses its default and says so).'''
    if not isinstance(graph, dict) or unique_id is None:
        return None, None
    best = None
    for node_id, node in graph.items():
        if not isinstance(node, dict) or node.get('class_type') not in vram_plan.CONSUMER_CLASSES:
            continue
        inputs = node.get('inputs') or {}
        link = inputs.get('length')
        if not _is_link(link) or str(link[0]) != str(unique_id) or link[1] != FRAMES_OUTPUT_INDEX:
            continue
        text, how = _text_of(graph, inputs.get('prompt'))
        if text is not None and (best is None or len(text) > len(best[0])):
            best = (text, '%s (node %s), prompt: %s' % (node['class_type'], node_id, how))
    return best if best is not None else (None, None)


def find_prompt_chars(graph, unique_id):
    '''(prompt characters, source text); (None, None) when not found.'''
    text, source = find_prompt_text(graph, unique_id)
    return (None, None) if text is None else (len(text), source)


_FINGERPRINT_FALLBACK_LOGGED = set()


def running_requests_with(unique_id):
    '''the prompts (API format) of the requests ComfyUI is running now that have this planner node. ComfyUI runs one request at a time (PromptQueue.currently_running holds it
    from get() to task_done()). [] when the queue cannot be read (another ComfyUI version, a test without a server).'''
    try:
        import server as comfy_server
        queue = comfy_server.PromptServer.instance.prompt_queue
        with queue.mutex:
            items = list(queue.currently_running.values())
    except Exception:
        return []
    found = []
    for item in items:
        prompt = item[2] if isinstance(item, (tuple, list)) and len(item) > 2 else None
        node = prompt.get(str(unique_id)) if isinstance(prompt, dict) else None
        if isinstance(node, dict) and node.get('class_type') == NODE_ID:
            found.append(prompt)
    return found


def _ancestors(graph, start_ids):
    '''The node ids the given nodes take a link from, directly or not (the nodes themselves included).'''
    seen, todo = set(), [str(i) for i in start_ids]
    while todo:
        nid = todo.pop()
        if nid in seen or not isinstance(graph.get(nid), dict):
            continue
        seen.add(nid)
        for value in (graph[nid].get('inputs') or {}).values():
            if _is_link(value):
                todo.append(str(value[0]))
    return seen


def _reference_graph(graph, unique_id, pack, first, last, checkpoint_sizes=None):
    """Require a common source. Equal dimensions alone do not prove the references match."""
    uid = str(unique_id)
    graph = graph if isinstance(graph, dict) else {}
    def linked(value, index):
        return _is_link(value) and str(value[0]) == uid and value[1] == index
    targets = [node for node in graph.values() if isinstance(node, dict)
               and node.get('class_type') in (*vram_plan.CONSUMER_CLASSES, 'MiniMaxH3ReferenceToVideo')
               and linked((node.get('inputs') or {}).get('length'), FRAMES_OUTPUT_INDEX)]
    refs = [node for node in targets if node['class_type'] != CONSUMER_CLASS]
    if pack is None and not refs:
        return
    if any(node['class_type'] == 'MiniMaxH3ReferenceToVideo' for node in refs):
        raise ValueError('Ref2VA planning requires H3 Reference to Video and H3 Reference Pack. '
                         'The stock node does not share its reference tensors with the planner.')
    if pack is None or len(targets) != 1 or len(refs) != 1:
        raise ValueError('Ref2VA: connect one H3 Reference Pack to the planner and H3 Reference to Video, '
                         'then connect WIDTH / HEIGHT / FRAMES directly to width / height / length.')
    if first is not None or last is not None:
        raise ValueError('Ref2VA: disconnect first_frame and last_frame. Put each reference in H3 Reference Pack.')
    target = refs[0]['inputs']
    if (pack.get('auto_reference_width') or target.get('vram_plan') is not None) and not linked(
            target.get('vram_plan'), vram_plan.VRAM_PLAN_OUTPUT_INDEX):
        raise ValueError('Ref2VA: connect EXECUTION_PLAN from this planner to H3 Reference to Video (vram_plan).')
    if not linked(target.get('width'), 0) or not linked(target.get('height'), 1):
        raise ValueError('Ref2VA: width and height must come from this planner.')
    source = (graph.get(uid, {}).get('inputs') or {}).get('reference_pack')
    if not _is_link(source) or source != target.get('reference_pack'):
        raise ValueError('Ref2VA: connect the same H3 Reference Pack output to both reference_pack inputs.')
    for node in graph.values():
        if not isinstance(node, dict) or node.get('class_type') != vram_plan.BACKEND_CLASS:
            continue
        inputs = node.get('inputs') or {}
        if not linked(inputs.get('execution_plan'), vram_plan.VRAM_PLAN_OUTPUT_INDEX):
            continue
        source = inputs.get('model')
        seen = set()
        while _is_link(source) and str(source[0]) not in seen:
            seen.add(str(source[0]))
            upstream = graph.get(str(source[0])) or {}
            opts = upstream.get('inputs') or {}
            if checkpoint_sizes is not None and upstream.get('class_type') == 'H3RuntimeReferenceModelLoader':
                # An optional Windows RAM hint. Never resolve an auto choice,
                # load a model, or consult an unrelated branch of the graph.
                name = opts.get('unet_name')
                size = None
                if isinstance(name, str) and name.lower().endswith('.safetensors'):
                    try:
                        import folder_paths
                        from os.path import getsize
                        path = folder_paths.get_full_path('diffusion_models', name)
                        if path:
                            size = getsize(path)
                    except (ImportError, AttributeError, OSError, ValueError, KeyError):
                        pass
                checkpoint_sizes.append(size)
            if upstream.get('class_type') == 'H3RuntimeModelLoader':
                raise ValueError('Ref2VA: FL2VA weights are connected. Use H3 Model (Ref2VA) and select Ref2VA weights.')
            if upstream.get('class_type') == 'UNETLoader' and isinstance(opts.get('unet_name'), str):
                import nodes as comfy_nodes
                loader = comfy_nodes.NODE_CLASS_MAPPINGS.get('H3RuntimeReferenceModelLoader')
                check = getattr(loader, 'check_video_file', None)
                if check is None:
                    raise ValueError('Ref2VA: install the matching H3ModelLoaders to verify the selected weights.')
                check(opts['unet_name'])
            source = opts.get('model')
    return linked(target.get('vram_plan'), vram_plan.VRAM_PLAN_OUTPUT_INDEX)


def planner_graph_fingerprint(graph, unique_id):
    '''a hash of what the planner reads from the request besides its own inputs (ComfyUI keys those already): the prompt text it counts, the decodes the run uses, the audio
    order, the pre-gate, the Text/Vision line, and every input of the consumer (MiniMaxH3ImageToVideo) and of the nodes before it. So the planner runs again when anything that
    makes the Text/Vision encode run again changes, and not for a seed or another node after the encode. Pure (the JSON of the values, sorted).'''
    uid = str(unique_id)
    consumers = [nid for nid, node in graph.items() if isinstance(node, dict) and node.get('class_type') in (*vram_plan.CONSUMER_CLASSES, 'MiniMaxH3ReferenceToVideo')
                 and _is_link((node.get('inputs') or {}).get('length')) and str(node['inputs']['length'][0]) == uid]
    upstream = _ancestors(graph, consumers)
    planner = graph.get(uid) if isinstance(graph, dict) else None
    own = (planner or {}).get('inputs') or {}
    if _is_link(own.get('reference_pack')):
        # A changed model branch must also rerun the FL2VA/Ref2VA wiring check.
        backends = [nid for nid, node in graph.items() if isinstance(node, dict)
                    and node.get('class_type') == vram_plan.BACKEND_CLASS
                    and _is_link((node.get('inputs') or {}).get('execution_plan'))
                    and str(node['inputs']['execution_plan'][0]) == uid]
        upstream.update(_ancestors(graph, backends))
    planner_spectrum = bool(own.get('spectrum_enabled', False))
    spectrum_history = {}
    if planner_spectrum:
        for nid, node in graph.items():
            if not isinstance(node, dict) or node.get('class_type') != 'SpectrumApplyMiniMaxH3':
                continue
            inputs = node.get('inputs') or {}
            enabled = inputs.get('enabled')
            if _is_link(enabled) and str(enabled[0]) == uid and enabled[1] == 9:
                # Retain the bundled default, invalidate changes to RAM history too.
                if inputs.get('history_storage', 'system_ram') == 'system_ram' and inputs.get('max_history', 8) == 4:
                    continue
                spectrum_history[str(nid)] = {
                    'history_storage': inputs.get('history_storage', 'system_ram'),
                    'max_history': inputs.get('max_history', 8),
                    'enabled': enabled,
                }
    record = {
        'prompt_text': find_prompt_text(graph, unique_id)[0],
        'video_decode': vram_plan.video_decode_of(graph, comfy_output_class),
        'audio_order': vram_plan.audio_order_of(graph),
        'pregate': vram_plan.pregate_of(graph, unique_id),
        'text_vision_boundary': vram_plan.text_vision_boundary_of(graph),
        'consumer_upstream': {nid: {'class_type': graph[nid].get('class_type'), 'inputs': graph[nid].get('inputs')} for nid in sorted(upstream)},
    }
    if _is_link(own.get('reference_pack')):
        record['reference_memory_policy'] = reference_profile.memory_policy(graph, unique_id)
    # The Spectrum history widgets are downstream of the planner but change
    # the VRAM estimate while Spectrum is enabled; preserve the legacy Kitchen
    # fingerprint when the feature is off.
    if spectrum_history:
        record['spectrum_history'] = spectrum_history
    import hashlib
    return 'h3p:' + hashlib.sha256(json.dumps(record, sort_keys=True, default=str, ensure_ascii=False).encode('utf-8')).hexdigest()


def ram_history_slots_of(graph, planner_id, enabled, steps):
    """Append before eviction can leave an additional feature live temporarily."""
    if not enabled:
        return 0
    counts = []
    for node in (graph.values() if isinstance(graph, dict) else ()):
        if not isinstance(node, dict) or node.get('class_type') != 'SpectrumApplyMiniMaxH3':
            continue
        inp = node.get('inputs') or {}
        link = inp.get('enabled')
        if not (_is_link(link) and str(link[0]) == str(planner_id) and link[1] == SPECTRUM_OUTPUT_INDEX):
            continue
        raw = inp.get('max_history', 8)
        size = max(0, min(64, raw)) if type(raw) is int else 8
        counts.append(0 if inp.get('history_storage') == 'vram' else size + 1)
    return min(int(steps), max(counts, default=5))


def spectrum_history_slots_of(graph, planner_id, enabled, steps):
    """Resolve VRAM Spectrum history only from literal links and widget values."""
    if not enabled:
        return 0, 'Spectrum OFF; no history buffers'
    if not isinstance(graph, dict):
        return 0, 'Spectrum history graph unavailable; assumed system RAM'
    matches = []
    unresolved = False
    for node in graph.values():
        if not isinstance(node, dict) or node.get('class_type') != 'SpectrumApplyMiniMaxH3':
            continue
        inp = node.get('inputs') or {}
        link = inp.get('enabled')
        if not (_is_link(link) and str(link[0]) == str(planner_id) and int(link[1]) == SPECTRUM_OUTPUT_INDEX):
            continue
        storage = inp.get('history_storage', 'system_ram')
        count = inp.get('max_history', 8)
        if not isinstance(storage, str) or isinstance(count, (dict, list, tuple)) or not str(count).lstrip('-').isdigit():
            unresolved = True
            continue
        if storage == 'vram':
            matches.append(min(max(int(count), 0), 64, max(int(steps) - 1, 0)))
    slots = max(matches, default=0)
    note = ('Spectrum VRAM history: %d slots (max_history capped at 64 and steps-1)' % slots if slots else
            'Spectrum history assumed in system RAM (no connected literal vram setting)')
    if unresolved:
        note += '; unresolved/dynamic settings treated as system RAM'
    return slots, note


def graph_fingerprint_for(unique_id):
    '''the fingerprint of the request now running for this planner; NaN (run again) when there is not exactly one such request or it cannot be read.'''
    try:
        prints = {planner_graph_fingerprint(g, unique_id) for g in running_requests_with(unique_id)} if unique_id is not None else set()
    except Exception as exc:
        prints = set()
        logging.warning('%s H3 Sampling Planner: the request could not be fingerprinted (%s); the planner runs at every queue', LOG_PREFIX, exc)
    if len(prints) == 1:
        return prints.pop()
    if 'fallback' not in _FINGERPRINT_FALLBACK_LOGGED:
        _FINGERPRINT_FALLBACK_LOGGED.add('fallback')
        logging.warning('%s H3 Sampling Planner: the running request was not found in the prompt queue (%d found); the planner runs at every queue (shown once)', LOG_PREFIX, len(prints))
    return float('nan')


def comfy_output_class(class_type):
    '''whether ComfyUI treats the class as an output node (OUTPUT_NODE, as comfy_execution.graph does); the registry not readable: the list of vram_plan.'''
    try:
        import nodes as comfy_nodes
        cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if cls is not None:
            return getattr(cls, 'OUTPUT_NODE', False) is True
    except Exception:  # noqa: BLE001
        pass
    return class_type in vram_plan.KNOWN_OUTPUT_CLASSES


def graph_has_stream_decode(graph):
    '''Whether the request's graph has an H3StreamDecodeSave node (the decode the video phase line was measured with). A graph that cannot be read counts as having it (nothing to say).'''
    if not isinstance(graph, dict):
        return True
    return any(isinstance(node, dict) and node.get('class_type') == STREAM_DECODE_CLASS for node in graph.values())


def sampling_report_lines(plan):
    """Describe the requested sampler and its memory estimate."""
    record = plan.get('sampling')
    if not record:
        return []
    if record['profile'] == vram_plan.SAMPLING_NORMAL:
        return ['effective step control: normal_steps => %d steps' % record['steps'], record['line'],
                'Normal H3: %d steps / sampler %s / BasicScheduler simple, shift 12 / 3. '
                'The actual sigma sequence and sampler are checked before the first step.' % (record['steps'], record['sampler']),
                ('Spark VRAM: packed rows and aligned CUDA buffers plus measured residuals. Maximum across phases, including shared H3 phases. Calibration GPU: RTX 4070 Ti SUPER.' if plan.get('backend')=='Spark' else
                 'VRAM formula: the existing 8-step peak model (not multiplied by steps); this particular normal sampler/step combination has not been peak-calibrated.')]
    raise ValueError("Unsupported sampling profile")

def token_report_lines(plan):
    '''the lines of PLAN_REPORT about the tokens: text, image and total conditioning tokens apart (and where each comes from), the text / image encode line the plan used, the hard limits.'''
    t = plan.get('tokens')
    if not t:
        return []
    formula = plan.get('text_vision_formula')
    boundary = plan.get('text_vision_boundary') or {}
    lines = ['Text tokens: %d (%s)' % (t['text_tokens'], t['text_tokens_source'] if t['text_tokens_exact'] else 'estimated from characters: %s' % t['text_tokens_source']),
             'Image tokens: %d (%d images)' % (t['image_tokens'], t['image_count']),
             'Total conditioning tokens: %d' % t['total_conditioning_tokens'],
             'text / image encode line: %s (%s)' % (formula, 'H3 Text Vision Boundary enabled (DeepStack cleanup, vision page release, cache release)' if boundary.get('active') else 'baseline formula: %s' % boundary.get('reason'))]
    hard = plan.get('hard_limit') or {}
    if 'vision_blocks' in t:
        detail = plan['phases'][vram_plan.TEXT_VISION_KEY]['detail']
        lines[3] = 'Ref2VA encode: %s (Qwen window node W2: %s)' % (formula, detail['w2'])
        lines[1] = ('Ref2VA Qwen: %d tokens (%d visual patches in %d blocks + %d labels, wrappers and timestamps)'
                    % (t['image_tokens'], t['vision_patch_tokens'], t['vision_blocks'], t['ref_label_and_wrapper_tokens']))
    if hard.get('reasons'):
        lines.append('hard limit: %s' % '; '.join(hard['reasons']))
    return lines


def report_text(plan, block=None):
    '''The PLAN_REPORT string (plain text). block: the reason this run is blocked (a plan that blocks, or a pre-run check that stops); the report is still returned then.'''
    lines = ['H3 Whole VRAM Plan %s' % plan['calibration_id'], 'status: %s' % plan['fit_status'],
             'VRAM estimate basis: %s / profile: %s / user headroom %d MiB / estimation margin %d MiB / total VRAM %s (%s)' % (
                 ('Spark (%s)' % (plan.get('spark_estimate') or {}).get('basis','unknown') if plan.get('backend') == 'Spark' else 'Kitchen (%s)' % plan['kitchen_estimate']['basis']), plan['vram_profile'], plan['user_headroom_mib'], plan['estimation_margin_mib'],
                 'unknown' if plan['total_vram_mib'] is None else '%d MiB' % plan['total_vram_mib'], plan['total_vram_source']),
             'layout rows: %s' % ', '.join('%s %s' % (k, v) for k, v in plan['layout'].items() if k in ('rows_estimate', 'layout_rows_for_coverage', 'video_rows', 'keyframe_rows', 'ref_img_rows', 'audio_rows', 'cond_audio_rows', 'text_rows_estimate')),
             ('dense fallback configuration: ' if plan.get('backend') == 'Spark' else 'selected: ') + (plan['selected'].get('kitchen_path', plan['selected']['id']) if plan['selected'] else 'none')]
    # Keyframe VAE encoding is included in Text/Vision, so it needs no separate peak.
    missing = sorted(name for name, p in (plan.get('phases') or {}).items() if p.get('peak_mib') is None and p.get('status') != vram_plan.COVERED_BY_OTHER_PHASE)
    lines.insert(2, 'generation: %s (first frame %s, last frame %s: the images in use)' % (
        display_summary(plan)['mode'], 'yes' if plan['inputs'].get('first_frame') else 'no', 'yes' if plan['inputs'].get('last_frame') else 'no'))
    lines.insert(3, 'VRAM: every number below is an ESTIMATE (a prediction from the measured runs), not a guarantee that the VRAM can be obtained; %s. Right before the run the free VRAM '
                    'of the moment is compared with what the run still needs from that point (the estimate less what was held at that point in the measured runs, S_cal): it stops only when that '
                    'estimate itself does not fit, and warns when the estimation margin or the user headroom does not (the same rule applies to video phases and the audio guide)'
                 % ('the predicted peak covers the computed phases only: %s %s NOT included (no formula)' % (', '.join(missing), 'is' if len(missing) == 1 else 'are') if missing
                    else 'every phase of the run has a formula'))
    if plan['inputs'].get('reference'):
        ref = plan['inputs']['reference']
        lines.insert(4, 'Ref2VA ｜画像 %d ／ 無音の参照動画 %d（24 fps）｜画像サイズ %s ｜未較正' %
                     (plan['layout']['reference_images'], plan['layout']['reference_videos'], ref['ref_image_size']))
        if ref.get('auto_size'):
            lines.insert(5, reference_fit.label(ref['auto_size']))
            lines.append('  参照動画の幅候補 %d 通りを確認' % ref['auto_size']['checked'])
            if reference_fit.fits(plan):
                from . import step1_reference_advice
                need = step1_reference_advice.required(plan)
                if need is not None:
                    lines.append('  step 1 直前の必要空き VRAM 概算 %d MiB（実行時に再確認）' % need)
        if ref.get('cpu_inputs'):
            cpu = ref['cpu_inputs']
            lines.append('  CPU参照入力 %.2f MiB（共有分を除く%s、使用前の全入力。WS予測に算入、プロセス実測値ではありません）' %
                         (cpu['unique_bytes'] / 1048576, '概算' if cpu['approximate'] else ''))
        ram = plan['ram_estimate']
        if ram.get('reference_profile'):
            lines.append('  参照整形の一時領域 約 %d MiB（準備時の概算に反映済み。全体のピークに加算しません）'
                         % ram['reference_staging_mib'])
        buf = ref.get('buffers', {})
        if buf.get('stream_input_bytes_avoided'):
            lines.append('  参照動画を1本ずつ処理 ｜全動画の一括展開 %.1f MiB を回避 ｜整形後の最大1本 %.1f MiB（VAE等の作業領域は別）' %
                         (buf['stream_input_bytes_avoided'] / 1048576, buf['largest_stream_clip_bytes'] / 1048576))
        if ref.get('memory_policy'):
            policy = ref['memory_policy']
            lines.append('  Ref2VA memory profile %s (%s)' %
                         (policy['version'], policy['reason'] or 'eligible'))
        for entry in ref['items']:
            lines.append('  %(slot)s　%(input_width)d×%(input_height)d × %(input_frames)df → %(width)d×%(height)d × %(frames)df　'
                         'Qwen %(samples)d枚 / %(blocks)dブロック / %(patches)dトークン　DiT %(rows)d行' % entry)
    if plan.get('backend') == 'Spark':
        est = plan.get('spark_estimate') or {}
        stock = est.get('stock') or {}
        lines.insert(5, 'Backend: Spark / Spectrum %s; history %s slots (%s MiB). Spark stock estimate %s for %s rows: step1 %s MiB, step2_n %s MiB. Priority: stock, GPU HG4, RAM HG4.%s' % (
            'ON' if plan.get('spectrum_enabled') else 'OFF', plan.get('spectrum_history_slots', 0), est.get('history_mib', 0), est.get('version', 'unknown'), est.get('rows', 'unknown'),
            stock.get('step1', 'unknown'), stock.get('step2_n', 'unknown'),
            ' Dense fallback applies at this shape.' if est.get('eligible') is False else ''))
        if est.get('eligible'):
            names = {'stock':'純正', 'rows_gpu':'GPU内完結 HG4', 'host':'RAM退避 HG4'}
            selected = names.get(est.get('active'), 'なし') if plan.get('selected') else 'なし'
            detail = ['Spark 自動選択 ｜%s ｜純正 → GPU内完結 → RAM退避 ｜%s' % (selected, est['tile_version']),
                      '純正 ｜全体 %s MiB ｜余白込み %s MiB' % (stock['workflow_peak_mib'], stock['required_mib'])]
            r = est['row_parts']
            ref_part = ' + 参照画像・動画 %d' % r['ref_img'] if r.get('ref_img') else ''
            detail.append('Spark 入力 ｜テキスト %d + 画像 %d + 映像 %d + 参照フレーム %d%s + 音声 %d + 音声ガイド %d = %d 行（64行ブロック %d）' %
                          (r['text'],r['image'],r['video'],r['keyframes'],ref_part,r['audio'],r['guide'],est['rows'],est['blocks_64']))
            detail.append('領域概算 MiB ｜純正 workspace %.1f + staging %.1f ／ HG4 workspace %.1f ｜Spectrum補正 %d・VRAM履歴 %d' %
                          (est['workspace_bytes']/1048576,est['staging_bytes']/1048576,est['compact_bytes']/1048576,est['spectrum_mib'],est['history_mib']))
            detail.append('サンプリング概算 MiB ｜純正 %d ／ GPU内完結 %d ／ RAM退避 %d ｜HG4 自己試験（別工程） %d' %
                          (stock['sampling_peak_mib'],est['rows_gpu']['sampling_peak_mib'],est['host']['sampling_peak_mib'],est['probe_mib']))
            proof=plan.get('spark_device_check')
            if proof:
                detail.append('CUDA:%d SM%d ｜純正との部分照合 PASS（%d行×2回）｜概算の較正機は4070 Ti SUPER' %
                              (proof['device'],proof['sm'],proof['tested_rows']))
            if est['host']['budget_status'] == 'UNSUPPORTED':
                detail.append('HG4 対象外（CUDA 行数制限）')
            elif est['host']['uncounted_phases']:
                detail.append('未計算の工程があるため分割を自動選択できません。')
            for key, label in (('rows_gpu', 'GPU内完結'), ('host', 'RAM退避')):
                row = est[key]
                left = row['budget_left_mib']
                budget = ('総VRAM不明' if left is None else ('不足 %d MiB' % -left if left < 0 else '残り %d MiB' % left))
                partial = (' 未計算あり（下限）' if row['uncounted_phases'] else '')
                detail.append('%s HG4 ｜初回 %d / 以降 %s / sampling最大 %d MiB ｜全体 %d MiB%s (%s) ｜余白込み %d MiB・%s ｜退避用固定RAM %d MiB' % (
                    label, row['step1'], row['step2_n'] if plan['expected_steps'] > 1 else '—',
                    row['sampling_peak_mib'], row['workflow_peak_mib'], partial, row['peak_phase'],
                    row['required_mib'], budget, row['host_pinned_mib']))
            detail.append('候補ごとの固定RAMを表示。選択経路のバッファはプロセス概算に含みます。')
            lines.insert(6, '\n'.join(detail))
        if plan.get('spectrum_history_note'):
            lines.insert(7, 'Spectrum history: %s' % plan['spectrum_history_note'])
    else:
        lines.insert(5, 'Backend: Kitchen / Spectrum %s' % ('ON' if plan.get('spectrum_enabled') else 'OFF'))
        est = plan.get('kitchen_estimate')
        if est:
            names = {'stock': '純正', 'rows_gpu': 'GPU内分割', 'host': 'RAM退避'}
            selected = names.get(est.get('active'), 'なし') if plan.get('selected') else 'なし'
            detail = ['Kitchen 自動選択 ｜%s ｜純正 → GPU内分割 → RAM退避' % selected]
            for path, label in names.items():
                info = est[path]
                detail.append('%s ｜全体 %d MiB ｜余白込み %d MiB ｜退避用RAM %.1f MiB' %
                              (label, info['workflow_peak_mib'], info['required_mib'], info['host_pinned_bytes'] / 1048576))
            if est['history_mib']:
                detail.append('Spectrum 履歴のVRAM %d MiB（step 2 以降の概算に含む）' % est['history_mib'])
            lines.insert(6, '\n'.join(detail))
    ram = plan.get('ram_estimate')
    if ram:
        if 'reference_overhead_mib' in ram:
            lines.append('  Ref2VA 物理RAM・Private Bytes 算入分 ｜参照入力 %d MiB ／ 参照処理 %d MiB ／ モデル容量補正 %+d MiB'
                         % (ram['reference_input_mib'], ram['reference_overhead_mib'], ram['checkpoint_delta_mib']))
        if ram.get('stream_calibration'):
            lines.append('  Ref2VA 逐次動画・0.49 実測補正（上記に算入済）｜物理RAM +%d MiB ／ Private Bytes +%d MiB・別々の推定値' %
                         (ram['stream_ws_mib'], ram['stream_private_mib']))
        if ram.get('phases'):
            lines.append('  RAM工程別概算（MiB・物理RAM / Private Bytes）｜' + ' ／ '.join(
                '%s %d / %d' % (label, ram['phases'][key]['working_set_mib'], ram['phases'][key]['private_mib'])
                for key, label in (('prepare', '生成準備'), ('step1', 'ステップ1'), ('step2_n', 'ステップ2以降'))))
            if 'audio_guide_encode' in ram['phases']:
                phase = ram['phases']['audio_guide_encode']
                lines.append('  音声ガイドの処理（物理RAM / Private Bytes）｜%d / %d MiB（全長を処理、ピークに算入済み）'
                             % (phase['working_set_mib'], phase['private_mib']))
            if ram['storage'] == 'auto':
                lines.append('  モデルの読み込み方式は自動判定。生成準備はRAM優先時の参考値です。')
        lines.insert(5, ('RAM概算 %s（%s）｜物理RAM使用量のピーク %d MiB ／ Private Bytes %s MiB（別指標・加算不要）\n'
                         'サンプリング時の物理RAM（MiB） ｜基礎（参照分込み）%d ＋ Kitchen %d ＋ Spectrum履歴 %d（最大%d枠）＋ Spark退避 %d（登録 %d bytes・ページ換算 %d bytes）\n'
                         'Windows・20step単独起動基準。Spark退避分は物理RAM使用量とシステムコミットに含まれ、Private Bytesからは除外。以前のキャッシュ、追加モデル、他アプリは別。'
                         'step 1の既存の空きRAM確認は約%d MiB。概算自体は停止条件に使いません。') %
                     ('選択経路' if plan.get('selected') else '参考候補', ram['mode'], ram['working_set_mib'],
                      ram['private_mib'] if ram['private_mib'] is not None else '不明', ram['base_mib'],
                      ram['kitchen_buffer_mib'], ram['spectrum_mib'], ram['spectrum_slots'], ram['spill_allocator_mib'],
                      ram['spill_bytes'],ram['spill_page_bytes'],ram['step1_free_check_mib']))
    guide = (plan.get('inputs') or {}).get('audio_guide')
    if guide:
        lines.insert(6, audio_guide_mod.guide_summary(guide) + ' [audio guide encode uses empirical prediction]')
        agv = plan.get('audio_guide_vram')
        extra = audio_guide_mod.encode_length_lines(guide)
        if agv:
            sup = agv['support']
            rng = {'inside': 'between the measured lengths (1-120 s): a prediction, measured only at 10 lengths',
                   'below': 'below the measured 1 s: not measured (evaluated at 1 s)', 'above': 'above the measured 120 s: EXTRAPOLATED'}[agv['prediction_range']]
            limit = plan.get('audio_guide_input_limit')
            extra.append('  length: %s' % audio_guide_mod.length_text(guide['input_seconds'], sup['encoded_seconds'], guide.get('seconds_used'), limit))
            extra.append('  two limits, two bases: the supported 15 s is judged on the ENCODED length (32 kHz, whole 25 ms frames); the 30 s cap on the INPUT file (its samples / its sample rate, '
                         'before any resampling); an input of 15.02 s can encode to 15.000 s and be inside the 15 s. Both are limits of the AUDIO, checked when the workflow is queued '
                         '(the planner reads the file then; the display before the run does not)')
            if limit and limit['status'] == 'over':
                extra.append('  audio support: the input file is over the 30 s cap: BLOCK (AUDIO_GUIDE_TOO_LONG), before the Text/Vision encode, the audio encode and the sampling')
            else:
                extra.append('  audio support: %s' % ('inside the supported %.0f s of audio (%.2f s encoded; %s); not a proof that every length or environment is safe' % (sup['max_seconds'], sup['encoded_seconds'], sup['basis'])
                                                if sup['status'] == 'inside' else
                                                'OUTSIDE the supported %.0f s of audio (%.2f s encoded; %s) and inside the 30 s input cap: not blocked for its length, a warning (the run can still stop '
                                                'for another reason, such as the VRAM checks) - the whole audio is encoded (%s) and the VRAM prediction counts all of it; not guaranteed'
                                                % (sup['max_seconds'], sup['encoded_seconds'], sup['basis'],
                                                   '%.2f s of it does not go into the video' % guide['seconds_cut'] if guide.get('cut_to_video') else 'all of it goes into the video')))
            mr = plan['model_range']
            extra.append('  video length (judged on its own, by the frames, not by the audio): %d frames = %.2f s at %d fps; the official generation length is 15 s at most; this workflow '
                         'treats %d frames (%.2f s) as about 15 s and has verified up to it: %s' % (mr['frames'], mr['frames'] / audio_guide_mod.FPS, audio_guide_mod.FPS, mr['trained_max_frames'],
                                                            mr['trained_max_frames'] / audio_guide_mod.FPS,
                                                            'inside' if mr['status'] != vram_plan.MODEL_OUTSIDE else 'ABOVE - not verified with this workflow (OUTSIDE_MODEL_TRAINED_RANGE warning)'))
            if agv.get('peak_phase'):
                others = agv.get('largest_other_phase')
                extra.append('  predicted peak of the run: %s, %d MiB; the audio guide encode %d MiB, the largest other phase %s %s MiB: the encode %s the predicted peak '
                             '(every phase is predicted and judged on its own)'
                             % (agv['peak_phase'], max(agv['prediction_mib'], agv['largest_other_phase_mib'] or 0), agv['prediction_mib'], others, agv['largest_other_phase_mib'],
                                'IS' if agv.get('encode_is_workflow_peak') else 'is not'))
            extra.append('  encode VRAM: prediction %d MiB (%s; no margin in it) + margin %d MiB (added once, below); leave-one-out under by up to %d MiB (1 s end), over by up to %d MiB; '
                         'ComfyUI workspace estimate for comparison only (%d MiB)'
                         % (agv['prediction_mib'], rng, agv['margin_mib'], -agv['loo_max_under_mib'] if agv['loo_max_under_mib'] < 0 else agv['loo_max_under_mib'], agv['loo_max_over_mib'], agv['reference_estimate_mib']))
            extra.append('  1. budget (total %s - margin %d - headroom %d = %s MiB): prediction %d MiB, remaining %s MiB (%s)'
                         % (agv['total_vram_mib'], agv['margin_mib'], agv['headroom_mib'], agv['budget_mib'], agv['prediction_mib'], agv['remaining_mib'],
                            'fits' if agv['fits_budget'] else ('SHORT - by an uncalibrated prediction' if agv['fits_budget'] is False else 'not evaluated')))
            check = (plan.get('pre_run_check') or {}).get('audio_guide_encode')
            extra.append('  2. free VRAM now (NVML, at the planner): %s' % (vram_plan.pre_run_numbers_text(check, 'the audio guide encode', check['prediction_mib'], check['s_cal_mib'])
                                                                           if check else 'see the pre-run check line'))
            extra.append('  3. H3 Audio Guide checks free VRAM via NVML again before encoding. '
                         'It stops if additional demand exceeds free VRAM and warns if the %d MiB margin or user headroom is at risk. '
                         'The estimate uses a 274 MiB starting footprint and gives no credit for cached PyTorch blocks. '
                         'If NVML is unavailable, the VRAM profile and allow_without_live_check apply.' % agv['margin_mib'])
            extra.append('  conditions: %s; %s' % (agv['scope'], agv['conditions']))
            extra.append('  Encoding can still run out of VRAM. The tiled fallback cannot process the 3-D input of this audio VAE.')
        lay = plan['layout']
        if 'structural_rows_with_audio_guide' in lay:
            extra.append('  rows: structural %d (video / frames; the coverage) + guide %d = %d with the guide; the formulas and the run\'s layout check use all %d rows'
                         % (lay['layout_rows_for_coverage'], lay.get('cond_audio_rows', 0), lay['structural_rows_with_audio_guide'], lay['rows_estimate']))
        lines[5:5] = extra
    sampling_lines = sampling_report_lines(plan)
    lines[3:3] = sampling_lines
    lines[3 + len(sampling_lines):3 + len(sampling_lines)] = token_report_lines(plan)  # Keep text and image counts separate.
    for name, phase in plan['phases'].items():
        lines.append('  %-22s %-24s %s' % (name, phase['status'], 'no prediction' if phase['peak_mib'] is None else '%d MiB' % phase['peak_mib']))
    lines.append('candidates:')
    for c in plan['candidates']:
        lines.append('  %-20s peak %s  fits %s  %s' % (c['id'], c['workflow_peak_mib'], c['fits'], c['display_status']))
        if not c.get('auto_selectable', True):
            lines.append('    not auto-selectable: %s' % c['unmeasured_reason'])
    formulas = plan.get('formulas')
    if formulas:
        lines.append('formulas (%s): %s' % (formulas['formula_version'], ', '.join('%s=%s' % (k, v) for k, v in formulas['phase_formulas'].items())))
        order = formulas['audio_order']
        pregate = plan.get('final_layer_pregate')
        if pregate and (pregate['active'] or not pregate['reason'].startswith('the graph has 0 ')):      # no PreGate in the graph at all: nothing to say
            lines.append('final layer self test: %s' % ('before the text encode (H3FinalLayerPreGate; phase %s)' % vram_plan.PREGATE_PHASE if pregate['active'] else 'at step 1 (%s)' % pregate['reason']))
        lines.append('audio order: %s%s; S_cal before step 1: %s MiB%s' % ('calibrated' if order['calibrated'] else 'NOT calibrated', '' if order['calibrated'] else ' (%s)' % order['reason'],
                                                                      formulas['s_cal_step1']['mib'], ' (capped at %s MiB)' % formulas['s_cal_step1']['cap_mib'] if formulas['s_cal_step1']['cap_applied'] else ''))
    if plan['block_reason']:
        lines.append('BLOCK: %s' % plan['block_reason'])
    elif block:
        lines.append('BLOCK: %s' % block)
    check = plan.get('pre_run_check')
    if check:
        reused = check.get('reused_from_first_run')
        lines.append((REUSED_TEXT % reused['planner_run'] + ': ' if reused else '') + vram_plan.pre_run_text(check))
    repeat = plan.get('request_repeat')
    if repeat:
        lines.append('same request, planner run %d: the plan made again equals the first one in %s; not compared: %s' % (
            repeat['planner_run'], ', '.join(repeat['compared']), '; '.join(repeat['not_compared'])))
    lines += ['warning: %s' % w for w in plan['warnings']]
    lines.append('signature: %s' % plan['signature'])
    return '\n'.join(lines)


def run_pre_run_check(plan, stage, cal=None):
    '''The pre-run check of ``stage`` against NVML now (vram_plan.pre_run_check). Returns the record; never raises. Reads NVML (no VRAM, no CUDA context).'''
    if plan.get('selected') is None:
        return vram_plan.pre_run_skipped(stage, 'there is no selected configuration to check (the total VRAM is not known, or the plan is blocked)')
    sample, error = vram_headroom.read_device_memory()
    if sample is None:
        return vram_plan.nvml_unavailable_decision(plan, stage, error, cal)
    record = vram_plan.pre_run_check(plan, stage, sample['free_mib'], sample['total_mib'], vram_headroom.torch_process_now_mib(), cal)
    record['nvml_source'] = sample['source']
    record['checked_at'] = time.time()      # each check (planner, step 1) says when the free VRAM was read
    return record


# a second run of the planner in the same request does not read the free VRAM again; its record and report say so
REUSED_TEXT = ('the start check of this request (planner run 1), reused at planner run %d: the free VRAM was NOT read again (the numbers are those of the start; the checks right before '
               'the audio guide encode and before step 1 read it at their own time; nothing checks it while the model is being loaded and prepared before step 1)')
_NO_IDENTITY_LOGGED = set()


class PlannerRuntime:
    """Shared calculations for the public H3SamplingPlanner."""
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        '''Include upstream prompt and decode choices in the planner cache key.

        The hidden prompt can be empty during cache lookup. Read the running
        queue item and return NaN to force recomputation if it is ambiguous.
        '''
        value = graph_fingerprint_for(getattr(getattr(cls, 'hidden', None), 'unique_id', None))
        epoch = environment_check.epoch()
        return (value, epoch) if epoch else value

    @classmethod
    def execute(cls, aspect_ratio, resolution_scale, portrait_mode, frames, route, vram_profile, user_headroom_mib, first_frame=None, last_frame=None, allow_uncalibrated=False,
                allow_without_live_check=False, audio_guide=None, audio_guide_frame_idx=0, use_user_headroom=None, normal_sampler='res_multistep', normal_steps=20,
                backend='Kitchen', spectrum_enabled=False, reference_pack=None):
        cal = vram_plan.load_calibration()
        profile, steps, sampler = vram_plan.mode_sampling(normal_steps, normal_sampler)
        if profile == vram_plan.SAMPLING_NORMAL and sampler not in _available_samplers():
            raise ValueError('normal_sampler %r is not a registered sampler' % sampler)

        frames = vram_plan.check_frames(cal, frames)                       # ValueError for a frames that is not 17k+5: an input error, not a BLOCK
        width, height = vram_plan.nearest_dimensions(cal, aspect_ratio, resolution_scale, portrait_mode)
        guide_record = None if audio_guide is None else audio_guide_mod.guide_record(audio_guide, audio_guide_frame_idx, frames)      # AudioGuideError (ValueError): an input ComfyUI would refuse
        hidden = getattr(cls, 'hidden', None)
        graph = getattr(hidden, 'prompt', None)
        spectrum_history_slots, spectrum_history_note = spectrum_history_slots_of(
            graph, getattr(hidden, 'unique_id', None), bool(spectrum_enabled), steps)
        text, source = find_prompt_text(graph, getattr(hidden, 'unique_id', None))
        if first_frame is not None or last_frame is not None:
            # The canvas size need not equal the input. Only RAM reporting uses this hint.
            cal = dict(cal, frame_input_bytes=vram_plan.frame_input_storage(first_frame, last_frame))
        checkpoint_sizes = []
        linked_plan = _reference_graph(graph, getattr(hidden, 'unique_id', None), reference_pack, first_frame, last_frame, checkpoint_sizes)
        reference = None
        if reference_pack is not None:
            policy = reference_profile.memory_policy(graph, getattr(hidden, 'unique_id', None))
            cpu_inputs = reference_profile.cpu_inputs(reference_pack)
            if len(checkpoint_sizes) == 1 and checkpoint_sizes[0]:
                if backend == 'Kitchen':
                    cpu_inputs = dict(cpu_inputs, checkpoint_bytes=checkpoint_sizes[0])
                else:
                    # Hint local to this calculation. Keep Spark's signed inputs unchanged.
                    cal = dict(cal, ram_reference_bytes=checkpoint_sizes[0])
            if linked_plan and reference_pack.get('streamed'):
                policy = dict(policy, mlp_guard='stream-mlp-v2')
            def describe_pack(pack, w, h, f):
                ref = references.describe(pack, w, h, f, text)
                return dict(ref, memory_policy=policy, cpu_inputs=cpu_inputs,
                            buffers=reference_profile.buffer_sizes(pack, ref, policy['trim']))
            def reference_for_size(w, h, f):
                return describe_pack(reference_pack, w, h, f)
            reference = reference_for_size(width, height, frames)
            tokens, token_source = reference['prompt_tokens'], 'MiniMaxH3Tokenizer on the CPU (Ref2VA)'
        else:
            tokens, token_source = count_text_tokens(text)
        total, total_source = read_total_vram_mib()
        pregate = vram_plan.pregate_of(graph, getattr(hidden, 'unique_id', None))      # does the graph run the FinalLayer self test before the text encode (H3FinalLayerPreGate)?
        hard_limit_reasons = [token_source] if (token_source or '').startswith(HARD_LIMIT_PREFIX) else []      # the tokenizer refuses the prompt: a limit that exists, the plan blocks
        plan_inputs = {
            'aspect_ratio': aspect_ratio, 'resolution_scale': resolution_scale, 'portrait_mode': bool(portrait_mode),
            'width': width, 'height': height, 'frames': frames, 'first_frame': first_frame is not None, 'last_frame': last_frame is not None,
            'prompt_chars': None if text is None else len(text), 'prompt_chars_source': source, 'text_tokens': tokens, 'text_tokens_source': token_source,
            'allow_uncalibrated': bool(allow_uncalibrated), 'allow_without_live_check': bool(allow_without_live_check),
            'video_decode': vram_plan.video_decode_of(graph, comfy_output_class),      # the decode the run really uses
            'audio_order': vram_plan.audio_order_of(graph),       # a graph that cannot be read is NOT calibrated (the safe reading; the video flag above counts it as a stream decode)
            'final_layer_pregate': pregate['active'],              # not readable / not wired as the rule says: False (the self test is counted at step 1, the safe reading)
            'sampling_profile': profile, 'normal_steps': steps, 'normal_sampler': sampler,
            'text_vision_boundary': (vram_plan.guide_boundary_of(
                graph, getattr(hidden, 'unique_id', None), first_frame is not None or last_frame is not None)
                if guide_record else vram_plan.text_vision_boundary_of(graph, first_frame is not None or last_frame is not None)),
            'hard_limit_reasons': hard_limit_reasons, 'audio_guide': guide_record,
            'route': route, 'vram_profile': vram_profile, 'user_headroom_mib': user_headroom_mib, 'use_user_headroom': None if use_user_headroom is None else bool(use_user_headroom),      # None = a request without the switch (the profile rule)
            'backend': backend, 'spectrum_enabled': bool(spectrum_enabled), 'spectrum_history_slots': spectrum_history_slots,
            'ram_history_slots': ram_history_slots_of(graph, getattr(hidden, 'unique_id', None), bool(spectrum_enabled), steps),
            'spectrum_history_note': spectrum_history_note,
            'total_vram_mib': total, 'total_vram_source': total_source}
        if reference:
            plan_inputs['reference'] = reference
            if reference_pack.get('auto_reference_width'):
                plan_inputs['reference'] = reference_fit.select(plan_inputs, reference_pack, cal, describe_pack)
        plan = vram_plan.build_plan(plan_inputs, cal)
        plan['final_layer_pregate'] = pregate
        if tokens is None and text is not None:
            logging.warning('%s H3 Sampling Planner: the tokens of the prompt are estimated from its characters (%s)', LOG_PREFIX, token_source)
        for warning in plan['warnings']:
            logging.warning('%s H3 Sampling Planner (%s): %s', LOG_PREFIX, plan['fit_status'], warning)
        # Lazy inputs can execute this node twice. Reuse the start check only
        # for the same request and plan. Unknown identities require a fresh check.
        key, first, no_identity, _swept, api_number = request_plans.lookup_or_start(getattr(hidden, 'unique_id', None))
        if key is None and no_identity not in _NO_IDENTITY_LOGGED:
            _NO_IDENTITY_LOGGED.add(no_identity)
            logging.info('%s H3 Sampling Planner: the request cannot be identified (%s); a run of this planner again in the same request makes the full start check again (shown once)',
                         LOG_PREFIX, no_identity)
        block, check, reused = None, None, None
        if first is not None:
            if first.get('disabled_spark_paths'):
                plan_inputs['disabled_spark_paths'] = first['disabled_spark_paths']
                plan = vram_plan.build_plan(plan_inputs, cal)
                plan['final_layer_pregate'] = pregate
            different = request_plans.differences(first['facts'], request_plans.facts(plan))
            if different:
                raise request_plans.PlannerRequestMismatch(
                    '%s H3 Sampling Planner: this planner ran again in the same request (prompt_id %s, run index %s = the key of the running item in ComfyUI\'s prompt queue, planner run %d) and '
                    'the plan it made differs from the '
                    'first one: %s. The first half of this run (the PreGate, the text encode, the audio guide) used the first plan, so the run is stopped rather than finished with '
                    'another plan. Compared: %s; not compared: %s' % (
                        LOG_PREFIX, key[0], key[1], first['calls'], '; '.join('%s %r -> %r' % d for d in different), ', '.join(request_plans.COMPARED),
                        '; '.join(request_plans.NOT_COMPARED)))
            # The queue assigns run_index. The client controls api_number and can reuse it.
            reused = {'planner_run': first['calls'], 'first_checked_at': (first.get('check') or {}).get('checked_at'), 'first_created': first['created'],
                      'prompt_id': key[0], 'run_index': key[1], 'api_number': api_number}
            plan['request_repeat'] = {'planner_run': first['calls'], 'compared': list(request_plans.COMPARED), 'not_compared': list(request_plans.NOT_COMPARED),
                                      'prompt_id': key[0], 'run_index': key[1], 'api_number': api_number}
            if first.get('check'):
                check = dict(first['check'], reused_from_first_run=reused)
                plan['pre_run_check'] = check
            if plan['fit_status'] in vram_plan.BLOCKING_STATUSES:
                block = plan['block_reason']
            logging.info('%s H3 Sampling Planner: %s', LOG_PREFIX, REUSED_TEXT % reused['planner_run'])
        elif plan['fit_status'] in vram_plan.BLOCKING_STATUSES:
            block = plan['block_reason']
        else:
            check = run_pre_run_check(plan, vram_plan.STAGE_PLANNER)
            plan['pre_run_check'] = check
            message = vram_plan.pre_run_text(check)
            if check['verdict'] in (vram_plan.PRE_RUN_STOP, vram_plan.PRE_RUN_UNAVAILABLE_STOP):
                block = message
            elif check['verdict'] != vram_plan.PRE_RUN_OK:
                logging.warning('%s H3 Sampling Planner: %s', LOG_PREFIX, message)
        plan, block, check, environment = environment_sheet.inspect_plan(
            plan, plan_inputs, cal, block, check, comfy_runs_on_cpu(),
            lambda p: run_pre_run_check(p, vram_plan.STAGE_PLANNER), repeated=first is not None)
        if first is None:
            request_plans.remember(key, plan, check, api_number)
        report = report_text(plan, block)
        report += '\n環境チェック　' + ' ／ '.join(
            '%s [%s] %s' % (x['label'], x['status'], x['detail']) for x in environment['checks'])
        suggestions = vram_plan.budget_suggestions(
            cal, plan_inputs, plan,
            reference_for_size=reference_for_size if reference is not None else None,
            guide_for_frames=lambda f: audio_guide_mod.guide_record(audio_guide, audio_guide_frame_idx, f))
        if suggestions is not None:
            report += '\n予算内に収める変更例（概算・どちらか一方を手動で変更）'
            for key, label in (('keep_resolution', '解像度を維持'), ('keep_duration', '尺を維持')):
                item = suggestions[key]
                if item is None:
                    report += '\n  %s　提案できる設定なし' % label
                    continue
                report += ('\n  %s　%d×%d（倍率 %.2f） / %d f（%.2f 秒）　VRAM %d MiB　予算残り %d MiB%s'
                           % (label, item['width'], item['height'], item['resolution_scale'], item['frames'],
                              item['frames'] / 24, item['peak_mib'], item['remaining_mib'],
                              '（余裕少）' if item['remaining_mib'] < 1024 else ''))
            if guide_record and suggestions['keep_resolution']:
                report += '\n  尺を短くすると音声ガイドの適用区間も変わる場合があります。'
        # what the node shows after the run (JavaScript onExecuted): the backend's own result, level included
        level = vram_plan.LEVEL_BLOCK if block else vram_plan.result_level(plan, check)
        ui = {UI_KEY: [json.dumps({'environment': environment, 'level': level, 'fit_status': plan['fit_status'], 'selected': plan['selected'] and plan['selected']['id'], 'block': block, 'tokens': plan.get('tokens'),
                                   'sampling_profile': plan['sampling_profile'], 'steps': plan['expected_steps'],
                                   'pre_run_verdict': (check or {}).get('verdict'), 'report': report, 'summary': dict(display_summary(plan), suggestions=suggestions),
                                   'self_test_separate': vram_plan.self_test_separate(check),      # the display's self test line follows the same condition as the log
                                   'pre_run_reused': reused,      # a second run of the planner in the request: the numbers are those of the start check, not read again

                                   # Expose the components of the live VRAM verdict separately.
                                   'pre_run': {k: (check or {}).get(k) for k in ('verdict', 'verdict_reason', 'nvml_free_mib', 'additional_mib', 'after_prediction_mib',
                                                                                 'estimation_margin_mib', 'after_margin_mib', 'headroom_mib', 'target_phase', 'verdict_from')} if check else None})]}
        if block is not None:
            reason = '%s H3 Sampling Planner: BLOCK. %s' % (LOG_PREFIX, block)
            logging.error(reason)
            # every output but PLAN_REPORT is blocked: the nodes downstream do not run, and a PreviewAny on PLAN_REPORT still shows why
            outputs = [ExecutionBlocker(reason) for _ in range(OUTPUT_COUNT)]
            outputs[REPORT_OUTPUT_INDEX] = report
            return io.NodeOutput(*outputs, ui=ui)
        # The audio node rechecks free VRAM using the same plan immediately
        # before encoding. An empty guide passes conditioning through unchanged.
        guide = {'audio': audio_guide, 'frame_idx': int(audio_guide_frame_idx), 'record': guide_record, 'plan': plan}
        return io.NodeOutput(width, height, frames, first_frame, last_frame, plan, report, int(plan['expected_steps']), guide, ui=ui)
