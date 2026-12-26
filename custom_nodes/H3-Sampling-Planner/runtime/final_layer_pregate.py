# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''H3 Final Layer PreGate: the FinalLayer self test (pinned) BEFORE the text encode, instead of at step 1.

Why: at step 1 the self tests (about 8 GiB at 2K) run on top of the process use of step 1 and decide the peak of that phase. Run early, from the planner's own layout, they start from the
process baseline of the planner (a few GiB lower), and an unequal or skipped self test stops the run at once, not after the text encode and the keyframe VAE have been paid for.

The node passes the CLIP through unchanged. The workflow wires  H3QwenVBARWatermarkLimit -> this node -> MiniMaxH3ImageToVideo  so that MiniMaxH3ImageToVideo, which encodes the text, consumes this
node's output and the gate has completed before the encode (the order is a data dependence, not a position on the canvas).

  pinned     the planner's video rows R (plan.layout.video_rows) -> ``final_layer_pinned.self_tests(R, margin, headroom, ran_at='pregate')`` with the plan's estimation margin and user headroom.
             The records stay in the process cache of the self tests (the Apply Planned H3 Backend finds them at step 1 and runs nothing: cache_hit), and are listed here per test_key with the
             time and the reserved / free VRAM around the tests. Afterwards ``torch.cuda.synchronize(); torch.cuda.empty_cache()`` (the tests' tensors are cached by the allocator), with
             the reserved / free before and after recorded. An unequal self test, or a skipped test of the request's own R, raises (the run stops here).
  no CUDA    (a process that cannot run a GPU test): nothing is run, ``status: not_run`` with the reason is recorded and the node passes. The gate at step 1 is then what it was.
'''

import logging
import threading
import time

from comfy_api.latest import io

from . import final_layer_pinned as pinned
from . import vram_plan
from . import vram_planner_node

LOG_PREFIX = '[H3 Sampling Planner]'
NODE_ID = 'H3FinalLayerPreGate'
MODES = ('pinned',)  # Only the pinned final layer is supported.
MIB = 1 << 20

_RECORDS = {}                # test_key -> the record of a self test the PreGate saw (run or found in the cache)
_LAST = []                   # the record of the last PreGate execution of this process
_LOCK = threading.Lock()


class PreGateError(RuntimeError):
    pass


def records():
    '''{test_key: record} of the self tests the PreGate ran or found, in this process (a copy).'''
    with _LOCK:
        return dict(_RECORDS)


def last_record():
    '''The record of the last execution of the node in this process (a copy), or None.'''
    with _LOCK:
        return dict(_LAST[0]) if _LAST else None


def reset():
    '''Forget the records (tests).'''
    with _LOCK:
        _RECORDS.clear()
        del _LAST[:]


def _set_last(record):
    with _LOCK:
        _LAST[:] = [record]


# --- what the plan says

def plan_inputs(plan):
    '''(R, estimation margin MiB, user headroom MiB) of a plan of the planner node. Raises PreGateError for a value that is not a plan, one without the video rows, or one whose signature
    is not the one its own inputs give (the plan was changed, or made with another calibration).'''
    if not isinstance(plan, dict) or not isinstance(plan.get('layout'), dict):
        raise PreGateError('%s H3 Final Layer PreGate: vram_plan is not a plan of the H3 Sampling Planner' % LOG_PREFIX)
    try:
        rows = int(plan['layout']['video_rows'])
        margin, headroom = int(plan['estimation_margin_mib']), int(plan['user_headroom_mib'])
    except (KeyError, TypeError, ValueError) as exc:
        raise PreGateError('%s H3 Final Layer PreGate: the plan has no video rows / estimation margin / user headroom (%s: %s)' % (LOG_PREFIX, type(exc).__name__, exc)) from exc
    if rows <= 0 or margin < 0 or headroom < 0:
        raise PreGateError('%s H3 Final Layer PreGate: the plan says %d video rows, margin %d MiB, headroom %d MiB' % (LOG_PREFIX, rows, margin, headroom))
    shown = plan.get('shown_candidate')
    for candidate in plan.get('candidates') or []:
        if candidate.get('id') != shown:
            continue
        for name in ('final_layer_self_test', 'final_layer_self_test_pregate'):
            phase_rows = ((candidate.get('phases') or {}).get(name) or {}).get('rows')
            if phase_rows is not None and int(phase_rows) != rows:
                raise PreGateError('%s H3 Final Layer PreGate: the plan says %d video rows in its layout and %d in its %s phase' % (LOG_PREFIX, rows, int(phase_rows), name))
    try:
        rebuilt = vram_plan.rebuild(plan, plan.get('total_vram_mib'))
    except Exception as exc:  # noqa: BLE001 - a plan that cannot be built again is not accepted
        raise PreGateError('%s H3 Final Layer PreGate: the plan cannot be built again from its inputs (%s: %s)' % (LOG_PREFIX, type(exc).__name__, exc)) from exc
    if rebuilt['signature'] != plan.get('signature'):
        raise PreGateError('%s H3 Final Layer PreGate: the plan built again from its inputs has signature %s, the plan %s' % (LOG_PREFIX, rebuilt['signature'], plan.get('signature')))
    return rows, margin, headroom


# --- the GPU (module level, so that the tests can stand in for it)

def _cuda_available():
    import torch
    return bool(torch.cuda.is_available())


def _gpu_state():
    import torch
    free, total = torch.cuda.mem_get_info()
    return {'reserved_mib': torch.cuda.memory_reserved() // MIB, 'allocated_mib': torch.cuda.memory_allocated() // MIB, 'free_mib': free // MIB, 'total_mib': total // MIB}


def _release():
    '''The tests' tensors are cached by the allocator: back to the driver now.'''
    import torch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# --- the two modes

def _run_pinned(rows, margin, headroom, record):
    problems = pinned.check_environment()
    if problems:
        raise PreGateError('%s H3 Final Layer PreGate: pinned FinalLayer: %s' % (LOG_PREFIX, '; '.join(problems)))
    record['gpu_before'] = _gpu_state()
    test = error = None
    try:
        test = pinned.self_tests(rows, margin_mib=margin, user_headroom_mib=headroom, ran_at=pinned.RAN_AT_PREGATE)
    except Exception as exc:  # noqa: BLE001 - recorded, then raised after the cache is given back
        error = exc
    finally:
        record['gpu_after_tests'] = _gpu_state()
        _release()
        record['gpu_after_release'] = _gpu_state()
    if error is not None:
        raise PreGateError('%s H3 Final Layer PreGate: the self test could not run: %s: %s' % (LOG_PREFIX, type(error).__name__, error)) from error
    record['self_test'] = {'equal': test['equal'], 'actual_rows_tested': test['actual_rows_tested'], 'rows_tested': [int(t.get('rows', 0)) for t in test['tests']],
                           'skipped': [list(s) for s in test['skipped']], 'measurements': test['measurements'], 'ran_at': test.get('ran_at'), 'fresh_tests': test['fresh_tests']}
    for t in test['tests']:
        per_rows = int(t.get('rows', 0))
        try:
            key = pinned.test_key(per_rows)
        except Exception:  # noqa: BLE001 - no key, no entry (the self test cache could not have been used either)
            continue
        with _LOCK:
            _RECORDS[key] = {'ran_at': 'pregate', 'rows': per_rows, 'equal': bool(t.get('equal')), 'time': record['time'], 'gpu_before': record['gpu_before'], 'gpu_after_release': record['gpu_after_release']}
    if not test['equal']:
        bad = [int(t.get('rows', 0)) for t in test['tests'] if not t.get('equal')]
        raise PreGateError('%s H3 Final Layer PreGate: the self test found the pinned chunks unequal to the whole call (rows %s); the run stops before the text encode'
                           % (LOG_PREFIX, bad or 'none ran'))
    if not test['actual_rows_tested']:
        why = [s[1] for s in test['skipped'] if int(s[0]) == rows]
        raise PreGateError('%s H3 Final Layer PreGate: the self test of this request\'s own %d video rows did not run (%s); the pinned head passes only the row count it has tested%s'
                           % (LOG_PREFIX, rows, why[0] if why else 'not in the tests', pinned.untested_advice() if why else ''))


def run(plan, final_layer='pinned'):
    '''The gate of one request (see the module docstring). Returns the record (also kept as last_record()); raises PreGateError. final_layer: pinned.'''
    if final_layer not in MODES:
        raise PreGateError('%s H3 Final Layer PreGate: final_layer must be one of %s, got %r' % (LOG_PREFIX, ', '.join(MODES), final_layer))
    rows, margin, headroom = plan_inputs(plan)
    record = {'final_layer': final_layer, 'rows': rows, 'estimation_margin_mib': margin, 'user_headroom_mib': headroom, 'time': time.time(), 'status': 'failed', 'ran_at': 'pregate'}
    if not _cuda_available():
        record.update({'status': 'not_run', 'reason': 'CUDA is not available in this process: nothing was run here; the gate at step 1 decides'})
        _set_last(record)
        logging.warning('%s H3 Final Layer PreGate: %s', LOG_PREFIX, record['reason'])
        return record
    _set_last(record)
    _run_pinned(rows, margin, headroom, record)
    record['status'] = 'ran'
    logging.info('%s H3 Final Layer PreGate (%s): passed for %d video rows', LOG_PREFIX, final_layer, rows)
    return record


class H3FinalLayerPreGate(io.ComfyNode):
    '''The FinalLayer gate before the text encode; passes the CLIP through.'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name='H3 Final Layer PreGate',
            category='MiniMax H3/Planner',
            description=('Runs the FinalLayer self test (pinned) for the video rows of the H3 Sampling Planner BEFORE the text encode, so that the self test starts from '
                         'the process baseline of the planner and an unequal or skipped test stops the run at once. Wire CLIP through this node into H3 Image to Video (the encode). '
                         'Use the pinned mode required by Apply Planned H3 Backend.'),
            inputs=[
                io.Clip.Input('clip'),
                vram_planner_node.VramPlan.Input('vram_plan'),
                io.Combo.Input('final_layer', options=list(MODES), default='pinned'),
            ],
            outputs=[io.Clip.Output()],
            # not_idempotent adds the node ID to the cache key. ComfyUI can still
            # reuse the output, so the first model call must verify the cached
            # self-test record even when this node does not run again.
            not_idempotent=True,
        )

    @classmethod
    def execute(cls, clip, vram_plan, final_layer='pinned'):
        try:
            run(vram_plan, final_layer)
        except PreGateError:
            logging.error('%s H3 Final Layer PreGate: stopped', LOG_PREFIX)
            raise
        return io.NodeOutput(clip)
