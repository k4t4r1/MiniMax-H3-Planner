# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Read the linked sampler and validate its complete schedule."""
import hashlib
import struct

import torch

NORMAL_STEPS = 'NORMAL_STEPS'
UNCLASSIFIED = 'UNCLASSIFIED'
SAMPLER_CLASS, SCHEDULER_CLASS, SAMPLER_SELECT_CLASS, SHIFT_CLASS = 'SamplerCustomAdvanced', 'BasicScheduler', 'KSamplerSelect', 'MiniMaxH3SigmaShift'
PLAN_SAMPLER_CLASS = 'H3PlanSamplerSelect'
PLANNER_CLASS, PLANNER_STEPS_OUTPUT_INDEX = 'H3SamplingPlanner', 7
REQUIRED_SCHEDULER = 'simple'


def _is_link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[1], bool)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_str(value):
    return isinstance(value, str)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def graph_sampling_of(graph):
    '''What the graph (an API-format prompt: {node id: {class_type, inputs}}) says about the sampling: {scheduler, steps, denoise, sampler_name, shift_video, shift_audio, reasons, nodes}. The
    SamplerCustomAdvanced node must be the only one; its ``sigmas`` input must come from a BasicScheduler and its ``sampler`` input from a KSamplerSelect; the MiniMaxH3SigmaShift must be the only
    one. A value that is a link (not a literal), a missing node or a second candidate is null and the reason says which. Never raises.'''
    out = {'scheduler': None, 'steps': None, 'denoise': None, 'sampler_name': None, 'shift_video': None, 'shift_audio': None, 'steps_from_planner': None, 'sampler_from_plan': False, 'sampler_plan_node': None, 'reasons': [], 'nodes': {}}
    reasons = out['reasons']
    if not isinstance(graph, dict):
        reasons.append('the graph (the hidden prompt) cannot be read')
        return out
    try:
        nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}

        def of_class(name):
            return [k for k, v in nodes.items() if v.get('class_type') == name]

        def literal(node_id, name, check, what):
            value = (nodes[node_id].get('inputs') or {}).get(name)
            if name == 'steps' and _is_link(value) and str(value[0]) in nodes and nodes[str(value[0])].get('class_type') == PLANNER_CLASS and value[1] == PLANNER_STEPS_OUTPUT_INDEX:
                out['steps_from_planner'] = str(value[0])       # BasicScheduler.steps taken from the STEPS output of the planner: the value is the plan's own; the run checks it against the sigmas at step 1
                return None
            if _is_link(value):
                reasons.append('%s of node %s is a link, not a value' % (name, node_id))
                return None
            if not check(value):
                reasons.append('%s of node %s is %r, not %s' % (name, node_id, value, what))
                return None
            return value

        samplers = of_class(SAMPLER_CLASS)
        if len(samplers) != 1:
            reasons.append('the graph has %d %s nodes (one is expected)' % (len(samplers), SAMPLER_CLASS))
        else:
            inputs = nodes[samplers[0]].get('inputs') or {}
            plan = (('sigmas', SCHEDULER_CLASS, (('scheduler', _is_str, 'a string', False), ('steps', _is_int, 'an integer', False), ('denoise', _number, 'a number', True))),
                    ('sampler', SAMPLER_SELECT_CLASS, (('sampler_name', _is_str, 'a string', False),)))
            for input_name, class_name, targets in plan:
                link = inputs.get(input_name)
                if input_name == 'sampler' and _is_link(link) and str(link[0]) in nodes and nodes[str(link[0])].get('class_type') == PLAN_SAMPLER_CLASS:
                    selector = nodes[str(link[0])].get('inputs') or {}
                    source = selector.get('vram_plan')
                    if _is_link(source) and str(source[0]) in nodes and nodes[str(source[0])].get('class_type') == PLANNER_CLASS and source[1] == 5:
                        out['sampler_from_plan'] = True
                        out['sampler_plan_node'] = str(source[0])
                        planner_inputs = nodes[str(source[0])].get('inputs') or {}
                        out['sampler_name'] = planner_inputs.get('normal_sampler', 'res_multistep')
                        out['nodes'][PLAN_SAMPLER_CLASS] = str(link[0])
                        continue
                    reasons.append('the planner sampler is not connected to H3SamplingPlanner.EXECUTION_PLAN')
                    continue
                if not _is_link(link) or str(link[0]) not in nodes or nodes[str(link[0])].get('class_type') != class_name:
                    reasons.append('the %s input of %s is not linked to a %s' % (input_name, SAMPLER_CLASS, class_name))
                    continue
                node_id = str(link[0])
                out['nodes'][class_name] = node_id
                for field, check, what, as_float in targets:
                    value = literal(node_id, field, check, what)
                    out[field] = float(value) if (as_float and value is not None) else value
        shifts = of_class(SHIFT_CLASS)
        if len(shifts) != 1:
            reasons.append('the graph has %d %s nodes (one is expected)' % (len(shifts), SHIFT_CLASS))
        else:
            out['nodes'][SHIFT_CLASS] = shifts[0]
            for key in ('shift_video', 'shift_audio'):
                value = literal(shifts[0], key, _number, 'a number')
                out[key] = None if value is None else float(value)
    except Exception as exc:  # noqa: BLE001 - a graph that cannot be read is null values with a reason
        reasons.append('the graph could not be read: %s: %s' % (type(exc).__name__, exc))
    return out


def _float32_cpu(sigmas):
    return sigmas.detach().to('cpu', torch.float32).contiguous().reshape(-1)


def sigmas_record(sigmas):
    '''{steps, float32_hex, decimal, sha256}: every value of the sequence. The hex is the IEEE 754 float32 bit pattern (8 hex digits); the sha256 is over the little-endian float32 bytes.'''
    values = _float32_cpu(sigmas).tolist()
    raw = struct.pack('<%df' % len(values), *values)
    return {'steps': max(0, len(values) - 1), 'float32_hex': ['%08x' % struct.unpack('<I', struct.pack('<f', v))[0] for v in values], 'decimal': [float(v) for v in values],
            'sha256': hashlib.sha256(raw).hexdigest()}


def _calculate(model_sampling, scheduler, steps):
    import comfy.samplers
    return comfy.samplers.calculate_sigmas(model_sampling, scheduler, steps)


def build(sigmas, graph_sampling, model_sampling=None, model_sampling_error=None, calculate=None):
    '''The sampling profile of a run (see the module docstring). sigmas: what the sampler received; graph_sampling: graph_sampling_of of the request; model_sampling: the model's
    ``model_sampling`` object the expected sequences are calculated with (None: they cannot be, the run is UNCLASSIFIED). Never raises.'''
    gs = graph_sampling or {'scheduler': None, 'steps': None, 'denoise': None, 'sampler_name': None, 'shift_video': None, 'shift_audio': None, 'steps_from_planner': None, 'reasons': ['no graph was given'], 'nodes': {}}
    out = {'name': UNCLASSIFIED, 'diagnostic': None, 'steps': None, 'sigmas': None, 'sigmas_sha256': None, 'scheduler': gs.get('scheduler'), 'graph_steps': gs.get('steps'), 'denoise': gs.get('denoise'),
           'sampler_name': gs.get('sampler_name'), 'shift_video': gs.get('shift_video'), 'shift_audio': gs.get('shift_audio'), 'graph_nodes': dict(gs.get('nodes') or {}),
           'steps_from_planner': gs.get('steps_from_planner'), 'sampler_from_plan': bool(gs.get('sampler_from_plan')),
           'model_sampling_shift': None, 'model_sampling_audio_shift': None, 'expected': {}, 'reasons': list(gs.get('reasons') or [])}
    try:
        if not torch.is_tensor(sigmas):
            out['reasons'].append('the sampler received no sigmas tensor')
            return out
        actual = _float32_cpu(sigmas)
        record = sigmas_record(actual)
        out.update({'steps': record['steps'], 'sigmas': {'float32_hex': record['float32_hex'], 'decimal': record['decimal']}, 'sigmas_sha256': record['sha256']})
        if model_sampling is None:
            out['reasons'].append('the model_sampling of the model is not available%s' % ('' if not model_sampling_error else ' (%s)' % model_sampling_error))
            return out
        shift, audio_shift = getattr(model_sampling, 'shift', None), getattr(model_sampling, 'audio_shift', None)
        out['model_sampling_shift'] = float(shift) if _number(shift) else None
        out['model_sampling_audio_shift'] = float(audio_shift) if _number(audio_shift) else None
        if out['model_sampling_shift'] is not None and _number(gs.get('shift_video')) and out['model_sampling_shift'] != float(gs['shift_video']):
            out['reasons'].append('the shift of the model_sampling (%s) is not the shift_video of the graph (%s)' % (out['model_sampling_shift'], gs['shift_video']))
        scheduler = gs.get('scheduler')
        if scheduler is None:
            out['reasons'].append('the scheduler could not be read from the graph: the expected sequences are not calculated')
            return out
        calc = calculate or _calculate
        one = _number(gs.get('denoise')) and float(gs['denoise']) == 1.0
        if gs.get('sampler_from_plan') and gs.get('sampler_plan_node') != gs.get('steps_from_planner'):
            out['reasons'].append('the sampler and steps were linked to different planners')
        if gs.get('sampler_from_plan') and 1 <= record['steps'] <= 100 and gs.get('scheduler') == REQUIRED_SCHEDULER and one and gs.get('steps_from_planner') and not out.get('reasons'):
            try:
                normal = _float32_cpu(calc(model_sampling, scheduler, record['steps']))
                out['expected'][str(record['steps'])] = {'sigmas_sha256': sigmas_record(normal)['sha256'], 'equal': bool(torch.equal(normal, actual))}
                if torch.equal(normal, actual) and out['model_sampling_shift'] == 12.0 and out['model_sampling_audio_shift'] == 3.0 and all(gs.get(key) in (None, value) for key, value in (('shift_video', 12.0), ('shift_audio', 3.0))):
                    out['name'] = NORMAL_STEPS
                    return out
                out['reasons'].append('the normal sampling sigmas or model shifts differ from the expected simple schedule')
            except Exception as exc:
                out['reasons'].append('normal sampling sigma validation failed: %s: %s' % (type(exc).__name__, exc))
    except Exception as exc:  # noqa: BLE001 - UNCLASSIFIED with the reason
        out['name'] = UNCLASSIFIED
        out['reasons'].append('the sampling profile could not be made: %s: %s' % (type(exc).__name__, exc))
    return out
