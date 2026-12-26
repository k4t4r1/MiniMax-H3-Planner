# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Scope the planner's initial free-memory check to a single queue execution.

Lazy inputs can cause the same planner to run again after Text/Vision
release. Compare its plan with the original before reusing the initial
check. Audio encoding and step 1 still perform their own live checks.

The key combines prompt_id, the execution index assigned by PromptQueue.get()
and the planner node ID. Only the key of the matching currently_running
entry identifies the execution. The client can reuse both prompt_id and
item[0] (queue priority). An unreadable or ambiguous queue requires a fresh
check without reusing a record.

Keep only plan identifiers, dimensions and check metadata. Prune completed
requests when the queue can be trusted and enforce MAX_RECORDS regardless.
Records expire on process exit, before execution indices can restart.
'''

import copy
import threading
import time

MAX_RECORDS = 16


class PlannerRequestMismatch(RuntimeError):
    '''A second run of the planner in the same request made a plan that differs from the first one in what decides the execution: the run is stopped.'''

_RECORDS = {}            # identity -> record
_LOCK = threading.Lock()

# the parts of a plan that decide how the run is executed: a second run of the planner in the same request must give the same ones
COMPARED = ('signature', 'fit_status', 'selected', 'video_rows', 'expected_steps', 'total_vram_mib', 'route', 'sampling_profile', 'final_layer_pregate')
NOT_COMPARED = ('the contents of the images and of the audio (the signature has whether a first / last frame is given and the audio guide\'s rows, not the pixels or the samples)',)


def _running_items():
    '''[(run index, item)] of what ComfyUI is executing now (PromptQueue.currently_running: key -> (number, prompt_id, prompt, ...)), or None when the queue cannot be read
    (another ComfyUI, a test without a server).'''
    try:
        import server as comfy_server
        queue = comfy_server.PromptServer.instance.prompt_queue
        with queue.mutex:
            return list(queue.currently_running.items())
    except Exception:  # noqa: BLE001
        return None


def _entries(running):
    '''([(run index, api number, prompt_id)], None) of ``running``, or (None, reason) when it cannot be trusted (fail closed): not a list, or ONE entry that is not
    (int key, (number, prompt_id, ...)). A malformed entry is not left out: the list it is in is not used at all, neither to identify the request (a normal entry next to it
    could be another state than the one it seems) nor to sweep records (the malformed entry may be the request a record belongs to).'''
    if running is None:
        return None, 'the queue of running requests cannot be read'
    if not isinstance(running, (list, tuple)):
        return None, 'the queue of running requests is not a list of (key, item)'
    out = []
    for entry in running:
        if not (isinstance(entry, (tuple, list)) and len(entry) == 2):
            return None, 'the queue of running requests has an entry that is not a (key, item) pair'
        index, item = entry
        if isinstance(index, bool) or not isinstance(index, int):
            return None, 'the queue of running requests has a key that is not an int'
        if not (isinstance(item, (tuple, list)) and len(item) > 1):
            return None, 'the queue of running requests has an item that is not (number, prompt_id, ...)'
        out.append((index, item[0], item[1]))
    return out, None


def _executing_prompt_id():
    try:
        from comfy_execution.utils import get_executing_context
        context = get_executing_context()
        return None if context is None else context.prompt_id
    except Exception:  # noqa: BLE001
        return None


def identity(unique_id, prompt_id=None, running=None):
    '''((prompt_id, run index, node id), None) of the request executing this planner, or (None, reason).'''
    found, why = _identity(unique_id, prompt_id, running)
    return (None, why) if found is None else (found[0], None)


def _identity(unique_id, prompt_id=None, running=None):
    '''((key, api number), None) or (None, reason).'''
    prompt_id = _executing_prompt_id() if prompt_id is None else prompt_id
    if not prompt_id:
        return None, 'the prompt_id of the running request is not known here (comfy_execution.utils.get_executing_context)'
    if unique_id is None:
        return None, 'the id of the planner node is not known'
    running = _running_items() if running is None else running
    entries, why = _entries(running)
    if entries is None:
        return None, why
    mine = [e for e in entries if e[2] == prompt_id]
    if len(mine) != 1:
        return None, '%d running requests have the prompt_id %s (one is expected)' % (len(mine), prompt_id)
    index, number, _ = mine[0]
    return ((str(prompt_id), index, str(unique_id)), number), None


def facts(plan):
    '''What COMPARED reads of a plan (plain values).'''
    selected = plan.get('selected') or {}
    return {
        'signature': plan.get('signature'), 'fit_status': plan.get('fit_status'),
        'selected': None if not selected else {k: selected.get(k) for k in ('id', 'route', 'groups', 'nocopy', 'kitchen_head_groups')},
        'video_rows': (plan.get('layout') or {}).get('video_rows'), 'expected_steps': plan.get('expected_steps'), 'total_vram_mib': plan.get('total_vram_mib'),
        'route': plan.get('route'), 'sampling_profile': plan.get('sampling_profile'), 'final_layer_pregate': bool((plan.get('final_layer_pregate') or {}).get('active')),
    }


def differences(first, now):
    '''[(name, first value, value now)] of COMPARED that differ.'''
    return [(k, first.get(k), now.get(k)) for k in COMPARED if first.get(k) != now.get(k)]


def _numbers_only(check):
    if not isinstance(check, dict):
        return check
    return {k: copy.deepcopy(v) for k, v in check.items() if isinstance(v, (str, int, float, bool, type(None), dict, list, tuple))}


def _sweep(running):
    '''Remove the records of requests that are no longer running, then keep at most MAX_RECORDS (the oldest go). running None: only the cap. the caller passes the list
    only when it identified the running request from it (a list that cannot be trusted, or in which this request is not found once, removes nothing but by the cap).'''
    removed = []
    entries = None if running is None else _entries(running)[0]
    if entries is not None:
        alive = {(str(prompt_id), index) for index, _number, prompt_id in entries}
        for key in list(_RECORDS):
            if (key[0], key[1]) not in alive:
                removed.append(key)
                del _RECORDS[key]
    while len(_RECORDS) > MAX_RECORDS:
        oldest = min(_RECORDS, key=lambda k: _RECORDS[k]['created'])
        removed.append(oldest)
        del _RECORDS[oldest]
    return removed


def lookup_or_start(unique_id, prompt_id=None, running=None):
    '''At each planner execution, before anything is judged: (identity or None, the first record of this request or None, reason when no identity, swept keys, the API number of
    the item or None). No identity (the queue not readable or not trusted, this request not found once): no record is read and only the cap is applied.'''
    running = _running_items() if running is None else running
    found, why = _identity(unique_id, prompt_id, running)
    key, number = (None, None) if found is None else found
    with _LOCK:
        swept = _sweep(running if key is not None else None)
        record = None if key is None else _RECORDS.get(key)
        if record is not None:
            record['calls'] += 1
            record = copy.deepcopy(record)
    return key, record, why, swept, number


def remember(key, plan, check, api_number=None):
    '''The first execution of the planner in the request ``key``: keep its facts and its check (numbers only). api_number: item[0] of the queue item, for the record only.'''
    if key is None:
        return None
    record = {'identity': list(key), 'api_number': api_number, 'created': time.time(), 'calls': 1, 'facts': facts(plan), 'check': _numbers_only(check)}
    record['disabled_spark_paths'] = list(plan.get('inputs', {}).get('disabled_spark_paths', ()))
    with _LOCK:
        _RECORDS[key] = record
        _sweep(None)
    return copy.deepcopy(record)


def records():
    with _LOCK:
        return copy.deepcopy(_RECORDS)


def reset():
    with _LOCK:
        _RECORDS.clear()
