# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Whole-workflow memory estimation for Kitchen and Spark. No GPU access."""

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import spark_estimate, kitchen_estimate
else:
    import spark_estimate, kitchen_estimate

MIB = 1 << 20
SCHEMA = 1
CALIBRATION_PATH = Path(__file__).with_name('vram_calibration.json')
FIT, NO_FIT, INCOMPLETE, OUTSIDE_CALIBRATION, PROVISIONAL_EXTRAPOLATED = 'FIT', 'NO_FIT', 'INCOMPLETE', 'OUTSIDE_CALIBRATION', 'PROVISIONAL_EXTRAPOLATED'
HARD_LIMIT = 'HARD_LIMIT'  # Model and tokenizer limits apply independently of the VRAM budget.
PROVISIONAL_CLAMPED = 'PROVISIONAL_CLAMPED'  # Estimate short layouts at the calibrated lower bound.
PROVISIONAL_UNMEASURED = 'PROVISIONAL_UNMEASURED'  # The selected route lacks a measurement for this layout.
PHASE_PROVISIONAL_UNMEASURED = 'provisional_unmeasured'
PROVISIONAL_AUDIO_GUIDE = 'PROVISIONAL_AUDIO_GUIDE'  # Guide rows are known, but encoding memory is estimated.
AUDIO_GUIDE_PHASE = 'audio_guide_encode'
MODEL_INSIDE, MODEL_OUTSIDE = 'INSIDE', 'OUTSIDE_MODEL_TRAINED_RANGE'  # The status key is retained for saved reports.
AUDIO_GUIDE_TOO_LONG = 'AUDIO_GUIDE_TOO_LONG'  # The input duration limit applies before resampling.
FIT_STATUSES = (FIT, NO_FIT, HARD_LIMIT, AUDIO_GUIDE_TOO_LONG, INCOMPLETE, OUTSIDE_CALIBRATION, PROVISIONAL_EXTRAPOLATED, PROVISIONAL_UNMEASURED, PROVISIONAL_CLAMPED, PROVISIONAL_AUDIO_GUIDE)
BLOCKING_STATUSES = (NO_FIT, OUTSIDE_CALIBRATION, HARD_LIMIT, AUDIO_GUIDE_TOO_LONG)
TEXT_VISION_KEY, TEXT_VISION_A_ON_KEY = 'text_vision_encode', 'text_vision_encode_a_on'
CALIBRATED, PROVISIONAL, UNCALIBRATED = 'calibrated', 'provisional', 'uncalibrated'
OUTSIDE_PHASE_CALIBRATION, COVERED_BY_OTHER_PHASE = 'OUTSIDE_PHASE_CALIBRATION', 'covered_by_other_phase'
ROUTE_ALL_KITCHEN = 'all_kitchen'
PROFILE_INTERACTIVE, PROFILE_DEDICATED, PROFILE_CUSTOM = 'interactive', 'dedicated', 'custom'
SAMPLING_NORMAL = 'normal_custom'

_CACHE = {}


def load_calibration(path=None):
    '''The calibration file as a dict (read once per path).'''
    key = str(path or CALIBRATION_PATH)
    if key not in _CACHE:
        with open(key, encoding='utf8') as f:
            _CACHE[key] = json.load(f)
    cal = _CACHE[key]
    # This is a property of the running allocator, never a workflow option.
    # Do not import torch or create a CUDA context just to render a preview.
    if path is None and 'kitchen_low_rows' in cal:
        try:
            if sys.modules['torch'].cuda.get_allocator_backend() == 'cudaMallocAsync':
                args = getattr(sys.modules.get('comfy.cli_args'), 'args', None)
                storage = ('resident' if getattr(args, 'disable_fast_disk', False)
                           else 'disk' if getattr(args, 'fast_disk', False) else 'auto')
                return dict(cal, kitchen_pool_reuse=True, ram_storage=storage)
        except (KeyError, AttributeError, RuntimeError, OSError):
            pass
    return cal



# Keep the self-test estimate in sync with final_layer_pinned.self_tests.

def self_test_need_mib(rows, cal=None):
    '''VRAM one self test of ``rows`` rows needs: the fp32 input, the head, the three outputs of final_layer_pinned.test_bytes, one more output-sized buffer and 64 MiB.'''
    s = (cal or load_calibration())['final_layer_self_test']
    k, n = s['head_width'], s['head_out']
    rows = int(rows)
    test_bytes = rows * k * 4 + n * k * 4 + 3 * rows * n * 4
    return test_bytes / MIB + rows * n * 4 / MIB + s['extra_mib']


def self_test_peak_mib(cal, rows, video_rows):
    '''(peak MiB, fixed part, start part, the sizes counted) of the pinned self test as a process peak. The test runs the request's video rows and then SELF_TEST_ROWS, and each
    size larger than every earlier one adds its need (the cache of the earlier tests stays); it starts from the process use at the start of step 1, whose upper line is
    start_upper (intercept + rows_coef x rows). The runtime gate is unchanged: the plan assumes every size runs.'''
    m = cal['phase_models']['final_layer_self_test']
    counted, biggest, fixed = [], 0, 0.0
    for size in [int(video_rows)] + [int(s) for s in m['test_rows_after_request']]:
        if size > biggest:
            counted.append(size)
            fixed += self_test_need_mib(size, cal)
            biggest = size
    start = m['start_upper']['intercept_mib'] + m['start_upper']['rows_coef'] * rows
    return start + fixed, fixed, start, counted


# --- the size of the run: the algorithm of MiniMaxH3ResolutionPlanner, constants in vram_calibration.json (resolution)

def normalize_scale(cal, resolution_scale):
    '''Snap to the same decimal grid as the ComfyUI widget and vram_plan_core.js.

    Integer hundredths avoid rounding a half-tile boundary differently when a scale
    such as 1.7 is computed by repeatedly adding 0.05. Both sides round ties to even.
    '''
    sc = cal['resolution']['scale']
    cents_min, cents_step = int(round(sc['min'] * 100)), int(round(sc['step'] * 100))
    return (cents_min + round((float(resolution_scale) - sc['min']) / sc['step']) * cents_step) / 100


def nearest_dimensions(cal, aspect_ratio, resolution_scale, portrait_mode):
    '''Return (width, height) in multiples of 32 using MiniMaxH3ResolutionPlanner's
    ``_nearest_h3_dimensions`` algorithm. Python and web/vram_plan_core.js share
    the constants in the calibration file's resolution section.'''
    r = cal['resolution']
    if aspect_ratio not in r['aspect_ratios']:
        raise ValueError('unknown aspect_ratio %r (one of %s)' % (aspect_ratio, ', '.join(r['aspect_ratios'])))
    resolution_scale = normalize_scale(cal, resolution_scale)
    multiple, tolerance = r['multiple'], r['aspect_tolerance']
    ratio_x, ratio_y = r['aspect_ratios'][aspect_ratio]
    long_to_short = max(ratio_x, ratio_y) / min(ratio_x, ratio_y)
    target_short = r['base_short_edge'] * float(resolution_scale)
    target_long = target_short * long_to_short
    if portrait_mode and long_to_short != 1.0:
        target_width, target_height = target_short, target_long
    else:
        target_width, target_height = target_long, target_short

    def nearby_multiples(value):
        center = max(1, round(value / multiple))
        return [block * multiple for block in range(max(1, center - 3), center + 4)]

    best = None
    for width in nearby_multiples(target_width):
        for height in nearby_multiples(target_height):
            actual_long_to_short = max(width, height) / min(width, height)
            aspect_error = abs(actual_long_to_short - long_to_short) / long_to_short
            scale_error = (abs(width - target_width) / target_width + abs(height - target_height) / target_height) / 2.0
            within_tolerance = aspect_error <= tolerance
            candidate = (0 if within_tolerance else 1, scale_error if within_tolerance else aspect_error, aspect_error if within_tolerance else scale_error, width * height, width, height)
            if best is None or candidate < best:
                best = candidate
    return best[4], best[5]


def check_frames(cal, frames):
    '''frames must be 17k + 5 (ComfyUI would round anything else up without saying so). Raises ValueError: an input error of the planner, not a BLOCK.'''
    f = cal['resolution']['frames']
    frames = _check_int('frames', int(frames), f['min'], f['max'])
    if (frames - 5) % 17:
        raise ValueError('frames must be 17k+5 (5, 22, ..., 73, ..., 345, 362), got %d: ComfyUI would round it up to %d without saying so' % (frames, frames + (17 - (frames - 5) % 17)))
    return frames


# --- the order of the decodes in the graph: the audio phase is calibrated only for the order the calibration runs had

AUDIO_DENOISE_RELEASE, AUDIO_VAE_DECODE, AUDIO_VAE_RELEASE, VIDEO_STREAM_SAVE = 'H3StrictDenoisePhaseRelease', 'VAEDecodeAudio', 'H3StrictAudioVAEPhaseRelease', 'H3StreamDecodeSave'
AUDIO_ORDER_CALIBRATED = 'denoise release -> VAEDecodeAudio%s -> H3StreamDecodeSave'
AUDIO_ORDER_NOT_GIVEN = 'the order of the decodes was not given (no graph)'


def _is_link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[1], bool)


def _class_of(graph, node_id):
    node = graph.get(str(node_id))
    return node.get('class_type') if isinstance(node, dict) else None


def _audio_order_result(calibrated, reason, order):
    return {'calibrated': calibrated, 'reason': reason, 'order': order}


# --- the video decode the run really uses (output decode resolution check)
VIDEO_DECODE_KINDS = ('stream', 'other', 'none', 'unknown')
KNOWN_OUTPUT_CLASSES = ('H3StreamDecodeSave', 'SaveVideo', 'SaveImage', 'PreviewImage', 'PreviewAny', 'SaveAnimatedWEBP', 'SaveAnimatedPNG', 'SaveAudio', 'PreviewAudio',
                        'VHS_VideoCombine')      # used only when the node registry cannot be asked (tests, a script); the planner asks ComfyUI's registry


def _is_video_decode(class_type):
    c = str(class_type or '')
    return c == VIDEO_STREAM_SAVE or ('Decode' in c and 'Audio' not in c)


def video_decode_of(graph, is_output=None):
    '''Which video decode the run executes: {'kind', 'stream_count', 'other', 'reason'}. ComfyUI runs the output nodes and what they need (comfy_execution.graph: OUTPUT_NODE), so the
    decodes counted are the ones an output node depends on (or is). kind: 'stream' - only H3StreamDecodeSave decodes the video (the formula of the video phase was measured with it);
    'other' - another decode runs (VAEDecode, a tiled or a custom decode: a node whose class has "Decode" and not "Audio"), with or without H3StreamDecodeSave: there is no formula
    for it; 'none' - no video decode runs (or one the planner does not recognise); 'unknown' - the graph cannot be read. is_output(class_type) says whether a class is an output node
    (None: KNOWN_OUTPUT_CLASSES). Nothing but 'stream' gives the video phase a value.'''
    if not isinstance(graph, dict):
        return {'kind': 'unknown', 'stream_count': 0, 'other': [], 'reason': 'the graph cannot be read'}
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}
    out = is_output or (lambda c: c in KNOWN_OUTPUT_CLASSES)
    pending = [k for k, v in nodes.items() if out(v.get('class_type'))]
    run = set()
    while pending:
        k = pending.pop()
        if k in run or k not in nodes:
            continue
        run.add(k)
        for value in (nodes[k].get('inputs') or {}).values():
            if _is_link(value):
                pending.append(str(value[0]))
    decodes = sorted(k for k in run if _is_video_decode(nodes[k].get('class_type')))
    stream = [k for k in decodes if nodes[k].get('class_type') == VIDEO_STREAM_SAVE]
    other = sorted({str(nodes[k].get('class_type')) for k in decodes if k not in stream})
    unused = sorted(k for k, v in nodes.items() if v.get('class_type') == VIDEO_STREAM_SAVE and k not in run)
    note = '' if not unused else '; %s node(s) %s are in the graph but no output uses them' % (VIDEO_STREAM_SAVE, ', '.join(unused))
    if other:
        return {'kind': 'other', 'stream_count': len(stream), 'other': other,
                'reason': 'the run decodes the video with %s%s: there is no formula for it%s' % (', '.join(other), ' (and %s)' % VIDEO_STREAM_SAVE if stream else '', note)}
    if stream:
        return {'kind': 'stream', 'stream_count': len(stream), 'other': [], 'reason': '%s decodes the video (%d node%s)%s' % (VIDEO_STREAM_SAVE, len(stream), '' if len(stream) == 1 else 's', note)}
    return {'kind': 'none', 'stream_count': 0, 'other': [], 'reason': 'no video decode the planner recognises runs in this graph%s' % note}


def _normalize_video_decode(inputs):
    '''The video_decode record of the inputs; an older caller that gives only video_decode_is_stream gets 'stream' / 'other'.'''
    vd = inputs.get('video_decode')
    if vd is None:
        stream = bool(inputs.get('video_decode_is_stream', True))
        return {'kind': 'stream' if stream else 'other', 'stream_count': 1 if stream else 0, 'other': [] if stream else ['not H3StreamDecodeSave'],
                'reason': 'given as video_decode_is_stream=%s' % stream}
    if not isinstance(vd, dict) or vd.get('kind') not in VIDEO_DECODE_KINDS:
        raise ValueError('video_decode must be {kind: %s, ...} as video_decode_of gives it, got %r' % (' | '.join(VIDEO_DECODE_KINDS), vd))
    return {'kind': vd['kind'], 'stream_count': int(vd.get('stream_count', 0)), 'other': [str(x) for x in vd.get('other') or []], 'reason': str(vd.get('reason') or '')}


def audio_order_of(graph):
    '''Whether the graph (an API-format prompt: {node id: {class_type, inputs}}) runs the decodes in the order the audio phase was calibrated in: {'calibrated', 'reason', 'order'}.
    Calibrated when ALL of these hold: (1) exactly one VAEDecodeAudio and one H3StreamDecodeSave; (2) the ``audio`` input of H3StreamDecodeSave is linked to VAEDecodeAudio directly, or through ONE
    H3StrictAudioVAEPhaseRelease whose own ``audio`` input is linked to VAEDecodeAudio; (3) the ``samples`` input of VAEDecodeAudio comes from an H3StrictDenoisePhaseRelease; (4) the ``samples`` input of
    H3StreamDecodeSave comes from the release of (2) when there is one, else from the H3StrictDenoisePhaseRelease of (3). Anything else (another node in between, a value that is not a link, a graph
    that cannot be read, a missing node) is NOT calibrated and the reason says which. The audio decode runs BEFORE the video decode in every calibration run (the events of 23 runs); web/vram_plan_core.js
    has the same function and the same reasons.'''
    if not isinstance(graph, dict):
        return _audio_order_result(False, 'the graph cannot be read', None)
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}
    audio_ids = [k for k, v in nodes.items() if v.get('class_type') == AUDIO_VAE_DECODE]
    stream_ids = [k for k, v in nodes.items() if v.get('class_type') == VIDEO_STREAM_SAVE]
    if len(stream_ids) == 0:
        return _audio_order_result(False, '%s is not in the graph' % VIDEO_STREAM_SAVE, None)
    if len(stream_ids) != 1:
        return _audio_order_result(False, 'the graph has %d %s nodes (one is expected)' % (len(stream_ids), VIDEO_STREAM_SAVE), None)
    if len(audio_ids) != 1:
        return _audio_order_result(False, 'the graph has %d %s nodes (one is expected)' % (len(audio_ids), AUDIO_VAE_DECODE), None)
    audio_id, stream_id = audio_ids[0], stream_ids[0]
    stream_inputs = nodes[stream_id].get('inputs') or {}
    audio_link = stream_inputs.get('audio')
    if not _is_link(audio_link):
        return _audio_order_result(False, 'the audio input of %s is not a link' % VIDEO_STREAM_SAVE, None)
    origin = str(audio_link[0])
    release_id = None
    if origin != audio_id:
        if _class_of(nodes, origin) != AUDIO_VAE_RELEASE:
            return _audio_order_result(False, 'the audio input of %s comes from node %s (%s), not from %s or %s' % (VIDEO_STREAM_SAVE, origin, _class_of(nodes, origin), AUDIO_VAE_DECODE, AUDIO_VAE_RELEASE), None)
        inner = (nodes[origin].get('inputs') or {}).get('audio')
        if not _is_link(inner):
            return _audio_order_result(False, 'the audio input of %s is not a link' % AUDIO_VAE_RELEASE, None)
        if str(inner[0]) != audio_id:
            return _audio_order_result(False, 'the audio input of %s comes from node %s (%s), not from %s' % (AUDIO_VAE_RELEASE, inner[0], _class_of(nodes, inner[0]), AUDIO_VAE_DECODE), None)
        release_id = origin
    samples = (nodes[audio_id].get('inputs') or {}).get('samples')
    if not _is_link(samples):
        return _audio_order_result(False, 'the samples input of %s is not a link' % AUDIO_VAE_DECODE, None)
    denoise_id = str(samples[0])
    if _class_of(nodes, denoise_id) != AUDIO_DENOISE_RELEASE:
        return _audio_order_result(False, 'the samples input of %s comes from node %s (%s), not from %s' % (AUDIO_VAE_DECODE, denoise_id, _class_of(nodes, denoise_id), AUDIO_DENOISE_RELEASE), None)
    video_samples = stream_inputs.get('samples')
    if not _is_link(video_samples):
        return _audio_order_result(False, 'the samples input of %s is not a link' % VIDEO_STREAM_SAVE, None)
    wanted = release_id if release_id is not None else denoise_id
    if str(video_samples[0]) != wanted:
        return _audio_order_result(False, 'the samples input of %s comes from node %s (%s), not from node %s (%s)' % (
            VIDEO_STREAM_SAVE, video_samples[0], _class_of(nodes, video_samples[0]), wanted, _class_of(nodes, wanted)), None)
    return _audio_order_result(True, None, AUDIO_ORDER_CALIBRATED % (' -> ' + AUDIO_VAE_RELEASE if release_id is not None else ''))


# --- the FinalLayer PreGate in the graph: the self test runs BEFORE the text encode, from the process baseline of the planner

PREGATE_CLASS, BACKEND_CLASS, PREGATE_CONSUMER_CLASS = 'H3FinalLayerPreGate', 'H3SamplingBackendApply', 'MiniMaxH3ImageToVideo'
CONSUMER_CLASSES = (PREGATE_CONSUMER_CLASS, 'H3ReferenceToVideo')
VRAM_PLAN_OUTPUT_INDEX, FRAMES_OUTPUT_INDEX, FINAL_LAYER_DEFAULT = 5, 2, 'pinned'
PREGATE_PHASE, SELF_TEST_PHASE = 'final_layer_self_test_pregate', 'final_layer_self_test'


def _pregate_result(active, reason):
    return {'active': active, 'reason': reason}


def _literal_final_layer(node):
    '''(value, why not): the ``final_layer`` of a node of the graph; an absent input is the node's default (pinned), a link is not readable.'''
    value = (node.get('inputs') or {}).get('final_layer', FINAL_LAYER_DEFAULT)
    if _is_link(value):
        return None, 'final_layer is a link'
    return value, None


def pregate_of(graph, planner_id):
    '''Whether the self test of this run runs BEFORE the text encode (the planner's phase final_layer_self_test_pregate): {'active', 'reason'}. Active only when ALL of these hold: (1) the graph can
    be read and the planner's id is known; (2) exactly one H3FinalLayerPreGate has its ``vram_plan`` input linked to this planner's VRAM_PLAN output (index 5) and its ``final_layer`` is pinned;
    (3) a MiniMaxH3ImageToVideo whose ``length`` is this planner's FRAMES output (the node that encodes the text) takes its ``clip`` from that PreGate, so that the gate completes before the encode;
    (4) at least one H3SamplingBackendApply has its execution_plan linked to this planner and uses pinned FinalLayer. Anything else (a muted / bypassed node is not in the graph; a
    linked final_layer; two PreGates; a clip that does not pass through it) is NOT active, and the reason says which: the plan then keeps the self test at step 1 (the safe reading).
    web/vram_plan_core.js has the same function and the same reasons.'''
    if not isinstance(graph, dict):
        return _pregate_result(False, 'the graph cannot be read')
    if planner_id is None:
        return _pregate_result(False, 'the id of the planner node is not known')
    planner_id = str(planner_id)
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}

    def from_planner(node, name, index):
        link = (node.get('inputs') or {}).get(name)
        return _is_link(link) and str(link[0]) == planner_id and link[1] == index
    gates = [k for k, v in nodes.items() if v.get('class_type') == PREGATE_CLASS and from_planner(v, 'vram_plan', VRAM_PLAN_OUTPUT_INDEX)]
    if len(gates) != 1:
        return _pregate_result(False, 'the graph has %d %s nodes taking the vram_plan of this planner (one is expected)' % (len(gates), PREGATE_CLASS))
    mode, why = _literal_final_layer(nodes[gates[0]])
    if mode != 'pinned':
        return _pregate_result(False, 'the final_layer of the %s is %s, not pinned' % (PREGATE_CLASS, why or repr(mode)))
    encoders = [k for k, v in nodes.items() if v.get('class_type') in CONSUMER_CLASSES and from_planner(v, 'length', FRAMES_OUTPUT_INDEX)]
    if not encoders:
        return _pregate_result(False, 'no %s takes its length from this planner' % PREGATE_CONSUMER_CLASS)
    for encoder in encoders:
        clip = (nodes[encoder].get('inputs') or {}).get('clip')
        if not (_is_link(clip) and str(clip[0]) == gates[0]):
            return _pregate_result(False, 'the clip of %s (node %s) does not come from the %s (node %s): the gate would not be complete before the text encode' % (nodes[encoder]['class_type'], encoder, PREGATE_CLASS, gates[0]))
    backends = [k for k, v in nodes.items() if v.get('class_type') == BACKEND_CLASS and from_planner(v, 'execution_plan', VRAM_PLAN_OUTPUT_INDEX)]
    if not backends:
        return _pregate_result(False, 'no %s takes the execution_plan of this planner' % BACKEND_CLASS)
    for backend in backends:
        mode, why = _literal_final_layer(nodes[backend])
        if mode != 'pinned':
            return _pregate_result(False, 'the final_layer of the %s (node %s) is %s, not pinned' % (BACKEND_CLASS, backend, why or repr(mode)))
    return _pregate_result(True, None)


TEXT_VISION_BOUNDARY_CLASS, TEXT_VISION_BOUNDARY_ON, TEXT_VISION_BOUNDARY_DEFAULT_MODE = 'H3TextVisionBoundary', 'a1_a2_a3', 'a1_a2_a3'
TEXT_VISION_CLIP_HOPS = 32


def _boundary_result(active, reason):
    return {'active': active, 'reason': reason}


def text_vision_boundary_of(graph, check_frames=False):
    '''Whether the text encode of this run goes through H3TextVisionBoundary with mode a1_a2_a3 (the A of the 29-point line, text_vision_encode_a_on): {'active', 'reason'}. Active only when the graph can be read
    and EVERY MiniMaxH3ImageToVideo (at least one) gets its ``clip`` through an H3TextVisionBoundary whose ``mode`` is the literal a1_a2_a3 (an absent input is the node's default, a1_a2_a3), following the ``clip``
    inputs upstream (the PreGate is in between in the wired workflows). A mode that is off, a link or not a string, a clip that does not pass through the node, no encoder, a graph that cannot be read: NOT active, the
    reason says which, and the plan then uses the baseline formula (the larger, the safe reading). A muted / bypassed node is not in the graph. web/vram_plan_core.js has the same function and the same reasons.'''
    if not isinstance(graph, dict):
        return _boundary_result(False, 'the graph cannot be read')
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}
    encoders = [k for k, v in nodes.items() if v.get('class_type') in CONSUMER_CLASSES]
    if not encoders:
        return _boundary_result(False, 'no %s in the graph' % PREGATE_CONSUMER_CLASS)
    frame_w2 = check_frames
    for encoder in encoders:
        node_id, found = encoder, None
        for _ in range(TEXT_VISION_CLIP_HOPS):
            link = (nodes[node_id].get('inputs') or {}).get('clip')
            if not _is_link(link) or str(link[0]) not in nodes:
                break
            node_id = str(link[0])
            if nodes[node_id].get('class_type') == TEXT_VISION_BOUNDARY_CLASS:
                found = node_id
                break
        if found is None:
            return _boundary_result(False, 'the clip of %s (node %s) does not come from an %s' % (nodes[encoder]['class_type'], encoder, TEXT_VISION_BOUNDARY_CLASS))
        mode = (nodes[found].get('inputs') or {}).get('mode', TEXT_VISION_BOUNDARY_DEFAULT_MODE)
        if _is_link(mode):
            return _boundary_result(False, 'the mode of the %s (node %s) is a link' % (TEXT_VISION_BOUNDARY_CLASS, found))
        if mode != TEXT_VISION_BOUNDARY_ON:
            return _boundary_result(False, 'the mode of the %s (node %s) is %r, not %s' % (TEXT_VISION_BOUNDARY_CLASS, found, mode, TEXT_VISION_BOUNDARY_ON))
        if frame_w2:
            link = (nodes[found].get('inputs') or {}).get('clip')
            limit = nodes.get(str(link[0]), {}) if _is_link(link) and link[1] == 0 else {}
            link = (limit.get('inputs') or {}).get('clip')
            window = nodes.get(str(link[0]), {}) if _is_link(link) and link[1] == 0 else {}
            opts = window.get('inputs') or {}
            frame_w2 = (limit.get('class_type') == 'H3QwenVBARWatermarkLimit'
                        and window.get('class_type') == 'H3QwenVBARRangeW2'
                        and opts.get('enabled') is True and opts.get('backend') == 'stock_guarded_sweep')
    result = _boundary_result(True, None)
    if frame_w2:
        result['frame_w2'] = True
    return result


def guide_boundary_of(graph, planner_id, frames_present):
    """Only count a separate audio phase downstream of the FL2VA releases."""
    boundary = text_vision_boundary_of(graph, True)
    w2 = boundary.get('frame_w2') is True
    if not frames_present:
        boundary.pop('frame_w2', None)
    if not w2 or planner_id is None:
        return boundary
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}

    def one(kind):
        matches = [k for k, v in nodes.items() if v.get('class_type') == kind]
        return matches[0] if len(matches) == 1 else None

    def linked(dst, field, src, slot):
        opts = nodes[dst].get('inputs')
        link = opts.get(field) if isinstance(opts, dict) else None
        return _is_link(link) and str(link[0]) == str(src) and link[1] == slot

    guide, release, qwen, image, decoder, guider = map(one, (
        'H3AudioGuide', 'H3StrictConditioningPhaseRelease', 'H3QwenPhaseVBARRelease',
        'MiniMaxH3ImageToVideo', AUDIO_VAE_DECODE, 'BasicGuider'))
    if None in (guide, release, qwen, image, decoder, guider):
        return boundary
    decoder_inputs = nodes[decoder].get('inputs')
    if (isinstance(decoder_inputs, dict) and linked(guide, 'audio_guide', planner_id, 8)
            and linked(guide, 'positive', release, 0)
            and linked(guide, 'latent', release, 1) and linked(release, 'latent', image, 1)
            and linked(release, 'conditioning', qwen, 0) and linked(release, 'qwen_release_report', qwen, 1)
            and linked(qwen, 'conditioning', image, 0) and linked(guider, 'conditioning', guide, 0)
            and _is_link(decoder_inputs.get('vae'))
            and decoder_inputs['vae'] == nodes[guide]['inputs'].get('audio_vae')):
        boundary['guide_release'] = True
    return boundary


def text_vision_boundary_not_given():
    '''The text_vision_boundary of a caller that has no graph (a test, a command line): NOT active (the baseline formula, the safe reading).'''
    return _boundary_result(False, 'the graph was not given')


def _normalize_text_vision_boundary(value):
    '''{'active': bool, 'reason': str | None} as text_vision_boundary_of gives it; not given: NOT active; anything else is an input error.'''
    if value is None:
        return text_vision_boundary_not_given()
    if not isinstance(value, dict) or not isinstance(value.get('active'), bool):
        raise ValueError('text_vision_boundary must be {active: bool, reason} as text_vision_boundary_of gives it, got %r' % (value,))
    reason = value.get('reason')
    if reason is not None and not isinstance(reason, str):
        raise ValueError('text_vision_boundary reason must be a string or None, got %r' % (value,))
    if not value['active'] and not reason:
        raise ValueError('text_vision_boundary that is not active needs a reason')
    result = {'active': value['active'], 'reason': reason}
    if value.get('guide_release') is True and value['active']:
        result['guide_release'] = True
    if value.get('frame_w2') is True and value['active']:
        result['frame_w2'] = True
    return result


def _normalize_hard_limit_reasons(value):
    '''The hard limits a caller already knows about (the tokenizer refusing the prompt, in the planner node): a list of strings, [] when none.'''
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v for v in value):
        raise ValueError('hard_limit_reasons must be a list of non-empty strings, got %r' % (value,))
    return list(value)


def hard_limit_reasons_of(cal, lay, given=()):
    '''the limits that exist, as texts (empty: none). total_conditioning_tokens above the context the model declares; text_tokens above what the tokenizer takes in one piece; plus the ones given
    (the tokenizer refused the prompt). NOT limits: the largest token counts the formulas were fitted on.'''
    h = cal['hard_limits']
    out = list(given)
    if lay['total_conditioning_tokens'] > h['max_conditioning_tokens']:
        out.append('total_conditioning_tokens %d (text %d + image %d, %d images) exceeds the %d the model declares (%s)' % (
            lay['total_conditioning_tokens'], lay['text_tokens'], lay['image_tokens'], lay['image_count'], h['max_conditioning_tokens'], h['max_conditioning_tokens_source']))
    if lay['text_tokens'] > h['max_text_tokens']:
        out.append('text_tokens %d exceeds the %d the tokenizer takes (%s)' % (lay['text_tokens'], h['max_text_tokens'], h['max_text_tokens_source']))
    return out


def audio_order_not_given():
    '''The audio_order of a caller that has no graph (a test, a command line): NOT calibrated (the safe reading); the nodes always give the result of audio_order_of.'''
    return _audio_order_result(False, AUDIO_ORDER_NOT_GIVEN, None)


# --- the layout of the run, from the inputs of the planner

def _round_half(value):
    return int(math.floor(value + 0.5))


def image_tokens(cal, width, height, images):
    '''Vision tokens of ``images`` keyframe images: images x ((width / 32) x (height / 32) + 8) (checked on 5 resolutions against the length of the Qwen forward input).'''
    layout = cal['layout']
    frame_rows = (int(height) // layout['spatial_divisor']) * (int(width) // layout['spatial_divisor'])
    return int(images) * (frame_rows + cal['text_rows']['image_extra_tok'])


def estimated_text_tokens(cal, prompt_chars):
    '''Token count of a prompt estimated from its characters (no tokenizer): ceil(chars / chars_per_token_upper). The measured ratio is 4.7-5.05 characters per token.'''
    return int(math.ceil(int(prompt_chars) / cal['text_rows']['chars_per_token_upper']))


def finish_layout(cal, lay, text_tokens_source):
    '''the tokens by kind (text_tokens, image_tokens, total_conditioning_tokens, image_count, text_tokens_source; the older text_tok / image_tok stay). ``layout_rows_for_coverage``, the
    structural rows (the rows of the layout less ALL the conditioning tokens: the video, audio and keyframe rows), the only rows the coverage (inside a measured range, OUTSIDE_CALIBRATION, UNMEASURED, clamped)
    is judged with, against ranges converted the same way (coverage_structural_rows). The formulas get the real rows. Python and JavaScript compute the same.'''
    total = lay['text_tok'] + lay['image_tok']
    # Coverage uses structural rows. Estimates and runtime validation use all
    # packed rows, including conditioning tokens and the external audio guide.
    guide = int(lay.get('cond_audio_rows') or 0)
    lay.update({'text_tokens': lay['text_tok'], 'image_tokens': lay['image_tok'], 'total_conditioning_tokens': total, 'image_count': lay.get('vision_blocks', lay['keyframes']),
                'text_tokens_source': text_tokens_source, 'layout_rows_for_coverage': lay['rows_estimate'] - total - guide})
    if 'cond_audio_rows' in lay:
        lay['structural_rows_with_audio_guide'] = lay['rows_estimate'] - total
    return lay


def tokens_record(lay):
    '''The token counts of the plan, by kind (the plan, PLAN_REPORT, the display and the manifest show these and never one mixed number).'''
    return {'text_tokens': lay['text_tokens'], 'image_tokens': lay['image_tokens'], 'total_conditioning_tokens': lay['total_conditioning_tokens'], 'image_count': lay['image_count'],
            'text_tokens_exact': bool(lay['text_tok_exact']), 'text_tokens_source': lay['text_tokens_source']}


def layout_rows(cal, width, height, frames, first_frame, last_frame, prompt_chars, text_tokens=None, text_tokens_source=None):
    '''Rows of the packed layout of a T2V / I2V / FL2VA request (no reference images): comfy_extras/nodes_minimax_h3.py and comfy/ldm/minimax/model.py.
    text rows = text_tok + image_tok. text_tok is ``text_tokens`` (counted by the tokenizer: exact) or, when it is None, estimated from the characters of the prompt.'''
    layout, text = cal['layout'], cal['text_rows']
    frame_count = max(5, int(frames))
    while frame_count % layout['latent_frame_period'] != layout['latent_frame_offset']:
        frame_count += 1
    latent_t = layout['latent_t_base'] if frame_count <= layout['latent_frame_offset'] else ((frame_count - layout['latent_frame_offset']) // layout['latent_frame_period']) * layout['latent_t_per_period'] + layout['latent_t_base']
    latent_h, latent_w = int(height) // layout['spatial_divisor'], int(width) // layout['spatial_divisor']
    frame_rows = latent_h * latent_w
    audio_t = _round_half(frame_count / layout['fps'] * layout['audio_latent_fps'])
    keyframes = (1 if first_frame else 0) + (1 if last_frame else 0)
    image_tok = keyframes * (frame_rows + text['image_extra_tok'])
    exact = text_tokens is not None
    text_tok = int(text_tokens) if exact else estimated_text_tokens(cal, prompt_chars)
    text_rows = text_tok + image_tok
    video_rows, audio_rows, keyframe_rows = latent_t * frame_rows, audio_t * 2, keyframes * frame_rows
    lay = {'frame_count': frame_count, 'latent_t': latent_t, 'latent_h': latent_h, 'latent_w': latent_w, 'audio_t': audio_t, 'keyframes': keyframes,
           'video_rows': video_rows, 'keyframe_rows': keyframe_rows, 'audio_rows': audio_rows, 'text_tok': text_tok, 'image_tok': image_tok, 'text_tok_exact': exact,
           'text_rows_estimate': text_rows, 'rows_estimate': text_rows + video_rows + audio_rows + keyframe_rows, 'text_rows_status': 'exact' if exact else text['status']}
    source = (text_tokens_source or 'given') if exact else 'estimated from the characters of the prompt (ceil(chars / chars_per_token_upper), an upper bound)'
    return finish_layout(cal, lay, source)


def with_references(cal, lay, reference):
    """Count Qwen vision inputs separately from DiT ref_img rows and FL2VA keyframes."""
    items = reference['items']
    segments = [r['rows'] for r in items]
    patches = sum(r['patches'] for r in items)
    wrappers = reference['label_and_wrapper_tokens']
    if not items or lay['keyframes'] or lay['text_tok'] != reference['prompt_tokens'] or not lay['text_tok_exact']:
        raise ValueError("A Ref2VA plan requires a nonempty pack, an exact matching tokenizer count and no first/last keyframes.")
    if min(segments) <= 0 or min(wrappers, patches) < 0:
        raise ValueError("Invalid Ref2VA layout.")
    out = dict(lay, reference_images=sum(r['kind']=='image' for r in items),
               reference_videos=sum(r['kind']=='video' for r in items), ref_segment_rows=segments,
               ref_img_rows=sum(segments), ref_kinds=[r['kind'] for r in items],
               vision_blocks=sum(r['blocks'] for r in items), vision_patch_tokens=patches,
               ref_label_and_wrapper_tokens=wrappers, image_tok=patches + wrappers,
               text_rows_estimate=lay['text_tok'] + patches + wrappers,
               rows_estimate=lay['rows_estimate'] + sum(segments) + patches + wrappers)
    return finish_layout(cal, out, lay['text_tokens_source'])


def with_audio_guide(cal, lay, rows):
    '''Include stereo guide rows in the packed layout without changing structural coverage.'''
    out = dict(lay, cond_audio_rows=int(rows), rows_estimate=lay['rows_estimate'] + int(rows))
    return finish_layout(cal, out, lay['text_tokens_source'])


def apply_actual_layout(lay, actual, cal=None):
    '''The layout of a run that has already been packed (actual: text_rows, video_rows, audio_rows, keyframe_rows, rows): its real rows replace the formula's. For the plan a node
    builds for itself, so that the selection is made on the rows the run really has (reference images and guide clips included).'''
    text_tok = max(0, int(actual['text_rows']) - lay['image_tok'])
    out = dict(lay, video_rows=int(actual['video_rows']), keyframe_rows=int(actual['keyframe_rows']), audio_rows=int(actual['audio_rows']), text_tok=text_tok,
               text_tok_exact=True, text_rows_estimate=int(actual['text_rows']), rows_estimate=int(actual['rows']), text_rows_status='exact (the layout of the run)')
    if int(actual.get('cond_audio_rows') or 0) or 'cond_audio_rows' in lay:
        out['cond_audio_rows'] = int(actual.get('cond_audio_rows') or 0)
    return finish_layout(cal or load_calibration(), out, 'the text rows of the layout of the run less the image tokens')


# --- the plan

def _check_int(name, value, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError('%s must be an integer, got %r' % (name, value))
    if low is not None and value < low:
        raise ValueError('%s must be at least %d, got %d' % (name, low, value))
    if high is not None and value > high:
        raise ValueError('%s must be at most %d, got %d' % (name, high, value))
    return value


def effective_headroom(cal, profile, custom_mib):
    '''(user headroom MiB used, whether the widget value was ignored). Only the custom profile uses the widget; interactive 2,048 and dedicated 0 ignore it.'''
    if profile == PROFILE_CUSTOM:
        return int(custom_mib), False
    fixed = cal['profiles'][profile]['user_headroom_mib']
    return int(fixed), int(custom_mib) != int(fixed)


def _normalize_audio_order(value):
    '''audio_order of the inputs: {'calibrated', 'reason', 'order'} as audio_order_of gives it. Not given: NOT calibrated (the safe reading); a value that is not that record is an input error.'''
    if value is None:
        return audio_order_not_given()
    if not isinstance(value, dict) or not isinstance(value.get('calibrated'), bool):
        raise ValueError('audio_order must be {calibrated: bool, reason, order} as audio_order_of gives it, got %r' % (value,))
    reason, order = value.get('reason'), value.get('order')
    if (reason is not None and not isinstance(reason, str)) or (order is not None and not isinstance(order, str)):
        raise ValueError('audio_order reason and order must be strings or None, got %r' % (value,))
    if not value['calibrated'] and not reason:
        raise ValueError('audio_order that is not calibrated needs a reason')
    return {'calibrated': value['calibrated'], 'reason': reason, 'order': order}


def _normalize_audio_guide(value):
    '''The audio guide of a plan (audio_guide.guide_record, or the rows of a layout that already has one), or None. Raises ValueError for a record without its rows.'''
    if not value:
        return None
    if not isinstance(value, dict) or 'rows' not in value:
        raise ValueError('audio_guide must be the record of audio_guide.guide_record (with its rows), got %r' % (value,))
    out = dict(value)
    out['rows'] = _check_int('audio_guide rows', int(out['rows']), 0)
    out.setdefault('latent_frames', out['rows'] // 2)
    out.setdefault('latent_frames_full', out['latent_frames'])
    out.setdefault('resolved_frame_index', None)
    return out


def audio_input_limit(guide):
    '''the 30 s cap of the audio guide's INPUT file (audio_guide.input_limit_of), from the record; None without a guide or without the input's samples.'''
    if not guide:
        return None
    if guide.get('input_limit'):
        return guide['input_limit']
    if guide.get('input_samples') is None or guide.get('input_sample_rate') is None:
        return None
    return _audio_guide_mod().input_limit_of(guide['input_samples'], guide['input_sample_rate'])


def audio_guide_encode_peak_mib(cal, frames, latent_frames_full):
    '''Estimate guide encoding from the audio decode peak for comparison only.

    Replace ComfyUI's decode workspace with its encode workspace for the full
    guide. The budget check uses the measured model in audio_guide instead.
    '''
    _, audio_t = _video_audio_t(cal, frames)
    decode_work = max(42_000_000, 220 * audio_t * 800 + 20_000_000) * 4 * 1.03 / MIB
    encode_work = (900 * int(latent_frames_full) * 800 + 105_000_000) * 4 * 1.03 / MIB
    return audio_peak_mib(cal, frames) - decode_work + encode_work, decode_work, encode_work


def _video_audio_t(cal, frames):
    layout = cal['layout']
    frame_count = max(5, int(frames))
    while frame_count % layout['latent_frame_period'] != layout['latent_frame_offset']:
        frame_count += 1
    return frame_count, _round_half(frame_count / layout['fps'] * layout['audio_latent_fps'])


def mode_sampling(normal_steps=20, normal_sampler='res_multistep'):
    if type(normal_steps) is not int or not 1 <= normal_steps <= 100:
        raise ValueError('normal_steps must be an integer from 1 to 100')
    if not isinstance(normal_sampler, str) or not normal_sampler:
        raise ValueError('normal_sampler must be a non-empty sampler name')
    return SAMPLING_NORMAL, normal_steps, normal_sampler


def sampling_record(profile, lay, normal_steps=20, normal_sampler='res_multistep'):
    '''What the plan says about the sampling (the Python and the JavaScript side build the same record).'''
    return {'profile': profile, 'label': 'Normal (variable steps)', 'line': 'Sampling: normal H3 / variable steps', 'steps': normal_steps,
            'vram_reduction_mode': False, 'peak_basis': None, 'peak_measured_max_video_rows': None, 'peak_unmeasured_at_this_size': False, 'sampler': normal_sampler}


def normalize_inputs(inputs, cal=None):
    '''The inputs of a plan, checked and with the defaults filled in (the signature is made from these). Raises ValueError.
    text_tokens: the token count of the prompt from the tokenizer (None: estimated from prompt_chars). allow_uncalibrated: retained for saved inputs and signatures. Extrapolation alone does not block a run.'''
    cal = cal or load_calibration()
    route = inputs.get('route', ROUTE_ALL_KITCHEN)
    profile = inputs.get('vram_profile', PROFILE_INTERACTIVE)
    if route != ROUTE_ALL_KITCHEN or route not in cal['routes']:
        raise ValueError('unknown route %r (one of %s)' % (route, ', '.join(cal['routes'])))
    if profile not in cal['profiles']:
        raise ValueError('unknown vram_profile %r (one of %s)' % (profile, ', '.join(cal['profiles'])))
    h = cal['user_headroom']
    custom = _check_int('user_headroom_mib', int(inputs.get('user_headroom_mib', h['default'])), h['min'], h['max'])
    chars = inputs.get('prompt_chars')
    source = inputs.get('prompt_chars_source')
    if chars is None:
        chars, source = cal['text_rows']['default_prompt_chars'], 'default (the prompt was not found)'
    else:
        chars, source = _check_int('prompt_chars', int(chars), 0), source or 'given'
    tokens = inputs.get('text_tokens')
    tokens = None if tokens is None else _check_int('text_tokens', int(tokens), 0)
    # The dedicated profile always reserves zero headroom, even with the switch on.
    raw_switch = inputs.get('use_user_headroom', True)
    if raw_switch is None:
        # API prompts without a switch use the profile defaults via effective_headroom.
        use_headroom = None
        headroom, ignored = effective_headroom(cal, profile, custom)
    else:
        use_headroom = bool(raw_switch)
        if not use_headroom or profile == PROFILE_DEDICATED:
            headroom, ignored = 0, True
        else:
            headroom, ignored = int(custom), False
    total = inputs.get('total_vram_mib')
    planner_context = inputs.get('planner_context', 'with_planner')
    if planner_context not in cal['outside_phase_policy']:
        raise ValueError('unknown planner_context %r (one of %s)' % (planner_context, ', '.join(cal['outside_phase_policy'])))
    audio_order = _normalize_audio_order(inputs.get('audio_order'))
    text_vision_boundary = _normalize_text_vision_boundary(inputs.get('text_vision_boundary'))
    if not (inputs.get('first_frame') or inputs.get('last_frame')):
        text_vision_boundary.pop('frame_w2', None)
    hard_limit_reasons = _normalize_hard_limit_reasons(inputs.get('hard_limit_reasons'))
    sampling, mode_steps, mode_sampler = mode_sampling(inputs.get('normal_steps', 20), inputs.get('normal_sampler', 'res_multistep'))
    backend = inputs.get('backend', 'Kitchen')
    if backend not in ('Kitchen', 'Spark'):
        raise ValueError('backend must be Kitchen or Spark')
    spectrum_enabled = bool(inputs.get('spectrum_enabled', False))
    spectrum_history_slots = _check_int('spectrum_history_slots', int(inputs.get('spectrum_history_slots', 0)), 0, 64)
    spectrum_history_note = str(inputs.get('spectrum_history_note') or '')
    audio_guide = _normalize_audio_guide(inputs.get('audio_guide'))
    width, height = _check_int('width', int(inputs['width']), 32), _check_int('height', int(inputs['height']), 32)
    divisor = cal['layout']['spatial_divisor']
    if width % divisor or height % divisor:
        raise ValueError('width and height must be multiples of %d (the image token count assumes it), got %dx%d' % (divisor, width, height))
    reference = inputs.get('reference')
    if reference is not None and any(reference[k] != inputs[k] for k in ('width', 'height', 'frames')):
        raise ValueError("Ref2VA: regenerate reference metadata for the requested canvas and duration.")
    return {'width': width, 'height': height, 'frames': _check_int('frames', int(inputs['frames']), 5),
            'reference': reference,
            'first_frame': bool(inputs.get('first_frame', False)), 'last_frame': bool(inputs.get('last_frame', False)),
            'prompt_chars': chars, 'prompt_chars_source': str(source), 'text_tokens': tokens,
            'text_tokens_source': str(inputs.get('text_tokens_source') or ('given' if tokens is not None else 'estimated from the characters of the prompt')),
            'aspect_ratio': None if inputs.get('aspect_ratio') is None else str(inputs['aspect_ratio']),
            'resolution_scale': None if inputs.get('resolution_scale') is None else float(inputs['resolution_scale']),
            'portrait_mode': None if inputs.get('portrait_mode') is None else bool(inputs['portrait_mode']),
            'layout_actual': inputs.get('layout_actual') or None,       # Optional runtime layout, excluded from the planner signature.
            'allow_uncalibrated': bool(inputs.get('allow_uncalibrated', False)), 'allow_without_live_check': bool(inputs.get('allow_without_live_check', False)),
            'video_decode': _normalize_video_decode(inputs), 'audio_order': audio_order,
            'video_decode_is_stream': _normalize_video_decode(inputs)['kind'] == 'stream', 'final_layer_pregate': bool(inputs.get('final_layer_pregate', False)),
            'text_vision_boundary': text_vision_boundary, 'hard_limit_reasons': hard_limit_reasons,
            'sampling_profile': sampling, 'normal_steps': mode_steps if sampling == SAMPLING_NORMAL else 20, 'normal_sampler': mode_sampler if sampling == SAMPLING_NORMAL else 'res_multistep', 'audio_guide': audio_guide, 'planner_context': planner_context, 'route': route, 'vram_profile': profile,
            'backend': backend, 'spectrum_enabled': spectrum_enabled, 'spectrum_history_slots': spectrum_history_slots, 'spectrum_history_note': spectrum_history_note,
            'ram_history_slots': min(mode_steps, _check_int('ram_history_slots', int(inputs.get('ram_history_slots', 0 if spectrum_history_slots else 5)), 0, 65)) if spectrum_enabled else 0,
            'user_headroom_input_mib': custom, 'user_headroom_mib': headroom, 'user_headroom_input_ignored': ignored, 'use_user_headroom': use_headroom,
            'total_vram_mib': None if total is None else _check_int('total_vram_mib', int(total), 1), 'total_vram_source': str(inputs.get('total_vram_source') or ('given' if total is not None else 'unknown'))}


SIGNATURE_FIELDS = ('width', 'height', 'frames', 'first_frame', 'last_frame', 'prompt_chars', 'text_tokens', 'allow_uncalibrated', 'allow_without_live_check', 'video_decode_is_stream', 'audio_order',
                    'route', 'vram_profile', 'user_headroom_mib')
PLAN_INPUT_FIELDS = ('aspect_ratio', 'resolution_scale', 'portrait_mode', 'width', 'height', 'frames', 'first_frame', 'last_frame', 'prompt_chars', 'prompt_chars_source', 'text_tokens', 'text_tokens_source', 'allow_uncalibrated',
                     'allow_without_live_check', 'video_decode_is_stream', 'audio_order', 'final_layer_pregate', 'text_vision_boundary', 'hard_limit_reasons', 'planner_context', 'route', 'vram_profile', 'user_headroom_input_mib', 'user_headroom_mib', 'user_headroom_input_ignored',
                     'sampling_profile', 'backend', 'spectrum_enabled', 'spectrum_history_slots', 'spectrum_history_note', 'ram_history_slots')


def ram_estimate(cal, rows, shown, history_slots):
    """Informational per-process peaks, cold Windows run. No effect on VRAM decisions."""
    cfg = cal['ram_estimate']
    est = shown.get('spark_estimate')
    mode = est['basis'] if est and est['eligible'] else 'kitchen'
    # Windows target: register the exact byte count on a dedicated 4 KiB page mapping.
    payload = est['host']['host_pinned_bytes'] if mode == 'host' else 0
    alloc = (payload + 4095) // 4096 * 4096
    tiled_host = (shown.get('kitchen_estimate') or {}).get('basis', 'host') == 'host'
    kitchen = rows * 7168 * 2 if mode == 'kitchen' and tiled_host else 0
    history = rows * 5376 * 2 * history_slots
    def mib(n):
        return (n + 1048575) // 1048576
    base = cfg['base_mib'] + (rows * cfg['per_1k'] + 999) // 1000
    kc = cfg.get('kitchen') if shown.get('kitchen_estimate') else None
    if kc:
        base += kc['base_adjust_mib'][shown['kitchen_estimate']['basis']]
    ws = base + mib(kitchen) + mib(alloc) + mib(history)
    sampling = max((shown['phases'].get(k) or {}).get('peak_mib') or 0 for k in ('step1','step2_n'))
    # A Windows pagefile-backed section counts toward the working set and
    # system commit. Exclude it from process private bytes.
    offset = cfg['private_offset_mib'][mode]
    if kc:
        offset = min(0, kc['private_intercept_mib'] + math.ceil(rows * kc['private_per_1k_mib'] / 1000))
    # Private Bytes was calibrated against the original sampling predictor.
    # Preserve its regressor even when the VRAM phase estimate changes.
    private_sampling = sampling
    if kc and shown['kitchen_estimate']['basis'] == 'stock' and shown['kitchen_estimate'].get('stock_live'):
        private_sampling = shown['kitchen_estimate']['stock_live']['prior_sampling_mib']
    if kc:
        route = shown['kitchen_estimate']
        private_sampling = route.get('tiled_prior_mib', {}).get(route['basis'], private_sampling)
    if kc and shown['kitchen_estimate'].get('low_rows'):
        route = shown['kitchen_estimate']
        key = model_key(cal, ROUTE_ALL_KITCHEN, 'step2_n')
        low = cal['phase_models'][key]['measured_range']['rows'][0]
        private_sampling = (math.ceil(quadratic_peak_mib(cal, key, max(low, rows)))
                            + route[route['basis']]['extra_mib'] + route['history_mib'])
    if est and mode == 'stock' and est.get('low_rows'):
        private_sampling = max(private_sampling, est['low_rows']['private_floor_mib'])
    private = ws - mib(alloc) + max(0, private_sampling + offset) if sampling else None
    return dict(version=(kc or cfg)['version'], mode=mode, rows=rows, base_mib=base,
                working_set_mib=ws, private_mib=private, sampling_mib=sampling,
                spectrum_slots=history_slots, spectrum_mib=mib(history),
                spill_bytes=payload, spill_mib=mib(payload), spill_page_bytes=alloc, spill_allocator_mib=mib(alloc),
                kitchen_buffer_mib=mib(kitchen), step1_free_check_mib=12288 + (mib(rows * 35840) if tiled_host else 0))



def frame_input_storage(*images):
    """Unique live CPU storage, including any batch behind a view. No tensor copy."""
    seen = {}
    for image in images:
        if image is None:
            continue
        try:
            if image.device.type != 'cpu':
                return None
            storage = image.untyped_storage()
            ptr, size = storage.data_ptr(), storage.nbytes()
            if not ptr or type(size) is not int or size <= 0:
                return None
            seen[ptr] = max(size, seen.get(ptr, 0))
        except (AttributeError, TypeError, RuntimeError, ValueError):
            return None
    return sum(seen.values()) if seen else None


def _ram_phases(cal, n, lay, shown, ram):
    # Informational only. Never replace a VRAM phase, budget, or free-RAM check.
    cfg = cal.get('ram_phases')
    storage = cal.get('ram_storage')
    frame = _frame_profile(cal, n) if storage == 'disk' else None
    guide = _guide_profile(cal, n) if storage == 'disk' else None
    if (not cfg or storage not in ('disk', 'resident', 'auto') or not cal.get('kitchen_pool_reuse')
            or n['normal_steps'] != 20 or not n['video_decode_is_stream'] or (n['audio_guide'] and not guide)
            or ((n['first_frame'] or n['last_frame']) and not frame) or n['spectrum_history_slots']
            or not ram['sampling_mib']):
        return
    ref = n.get('reference') or {}
    if ref and not ref.get('cpu_inputs'):
        return
    spark = shown.get('spark_estimate')
    kitchen = shown.get('kitchen_estimate')
    if not (spark or kitchen):
        return
    rows, tokens = lay['rows_estimate'], lay['total_conditioning_tokens']
    def scale(rate):
        return (rows * rate + 999) // 1000
    def mib(size):
        return (size + MIB - 1) // MIB
    disk = storage == 'disk'
    cpu = ram.get('reference_input_mib', 0)
    a = cfg['prepare']
    ready = (a['disk_ws'] if disk else a['ram_ws']) + scale(a['per_1k']) + cpu
    extra = a['disk_private'] if disk else a['ram_private']
    if ref:
        ready += (a['disk_ref'] if disk else a['ram_ref']) + math.ceil(a['token_square_bytes'] * tokens**2 / MIB)
        extra += a['ref_private'] + math.ceil(max(0, tokens-a['ref_token_anchor']) * a['ref_private_per_1k'] / 1000)

    common = cal['ram_estimate']
    kc = common['kitchen']
    base = common['base_mib'] + scale(common['per_1k'])
    if kitchen:
        mode = kitchen['basis']
        base += kc['base_adjust_mib'][mode]
        c = cfg['kitchen']
        dynamic = c['private_base'] + scale(c['private_per_1k']) + c['route_extra'][mode] + kitchen[mode]['extra_mib']
        if rows > c['curve_start']:
            # The private-memory curve was fitted with the tiled-derived predictor.
            live = kitchen.get('stock_live') if mode == 'stock' else None
            prior = kitchen.get('tiled_prior_mib', {}).get(mode, ram['sampling_mib'])
            dynamic = max(dynamic, live['prior_sampling_mib'] if live else prior)
    elif not spark['eligible']:
        c = cfg['dense']
        base += c['base_adjust']
        dynamic = c['private_base'] + scale(c['private_per_1k'])
    else:
        c = cfg['spark']
        base += c['disk_adjust'] if disk else c['ram_adjust']
        if n['spectrum_enabled']:
            base += c['spectrum_adjust']
        path = spark[spark['basis']]
        dynamic = mib(path['live_bytes']) + path['residual_mib'] + path.get('later_growth_mib', 0)
        dynamic += min(c['private_limit'], c['private_base'] + scale(c['private_per_1k']))
        if n['spectrum_enabled']:
            dynamic += c['spectrum_private']
    if frame:
        canvas = n['width'] * n['height'] * 3 * 4 * lay['keyframes']
        observed = cal.get('frame_input_bytes')
        known = type(observed) is int and observed > 0
        inputs = mib(observed if known else canvas)
        ram.update(frame_input_bytes=observed if known else None, frame_input_mib=inputs,
                   frame_canvas_mib=mib(canvas), frame_profile=frame['version'])
        ready += inputs + mib(canvas) + frame['prepare_ws']
        extra += math.ceil(max(0, tokens - frame['prepare_token_anchor']) * frame['prepare_private_per_1k'] / 1000)
        base += inputs + frame['sampling_ws'] + 2 * mib(canvas)
        dynamic += frame['sampling_private']
    if ref:
        # Only use a uniquely identified local file. The hint is never a model selector.
        delta = ram.get('checkpoint_delta_mib', 0)
        size = cal.get('ram_reference_bytes')
        if type(size) is int and kc['min_observed_checkpoint_mib'] <= mib(size) <= kc['reference_checkpoint_mib']:
            delta = mib(size) - kc['reference_checkpoint_mib']
        if spark:
            for key in ('stream_calibration', 'stream_ws_mib', 'stream_private_mib'):
                ram.pop(key, None)
        overhead = kc['reference_overhead_mib']
        if spark and (ref.get('buffers') or {}).get('stream_input_bytes_avoided'):
            overhead += math.ceil(cfg['spark']['stream_square_bytes'] * tokens**2 / MIB)
        ram.update(checkpoint_delta_mib=delta, reference_overhead_mib=overhead)
        ram['base_mib_before_reference'] = base
        base += cpu + overhead + delta
        profile = _reference_profile(cal, n)
        if profile:
            rc = profile['ram']
            ram['reference_profile'] = profile['version']
            buf = ref['buffers']
            streamed = bool(buf.get('stream_input_bytes_avoided'))
            # The empty AV latent is created before reference encoding. CPU buffers
            # for tokenization and the Lanczos resize need not coexist at peak.
            latent = mib(lay['video_rows'] * 384 + lay['audio_t'] * 256)
            stills = buf.get('resized_pictures_cpu_bytes', 0)
            sampled = buf.get('sampled_videos_cpu_bytes', 0)
            pad = buf.get('padded_copies_cpu_bytes', 0)
            staging = mib(stills + sampled + max(buf.get('max_lanczos_stack_with_previous_cpu_bytes', 0),
                                                pad + buf.get('last_resized_video_cpu_bytes', 0)))
            ram.update(reference_staging_mib=staging, empty_av_mib=latent)
            if disk:
                # The retained conditioning is smaller for short image/clip packs.
                discount = rc['disk_context_mib'] * max(0, rc['context_anchor'] - tokens) // rc['context_anchor']
                base -= discount
                ram['reference_context_credit_mib'] = discount
                if tokens <= rc['context_anchor'] and (not spark or spark['basis'] == 'stock'):
                    ready = (a['disk_ws'] + rc['prepare_base_disk'] + cpu + latent
                             + mib(stills + sampled + pad + buf.get('last_resized_video_cpu_bytes', 0))
                             + math.ceil(a['token_square_bytes'] * tokens**2 / MIB))
                    extra = (rc['prepare_commit_disk'] + math.ceil(tokens * rc['private_per_1k'] / 1000)
                             + math.ceil(max(0, tokens - rc['private_slope_after']) * rc['private_late_per_1k'] / 1000))
            ready = max(ready, a['disk_ws'] + cpu + latent + staging)
            if spark and spark['eligible'] and storage != 'auto':
                base += rc['spark_disk_adjust'] if disk else rc['spark_resident_adjust']
                if streamed and (ref['memory_policy'].get('mlp_guard') or tokens <= rc['context_anchor']):
                    base += (rc['stream_base_adjust'] + math.ceil(rc['stream_square_bytes'] * tokens**2 / MIB)
                             - math.ceil(cfg['spark']['stream_square_bytes'] * tokens**2 / MIB))
                if disk and spark['basis'] == 'stock':
                    dynamic += rc['spark_private_stock']
            ram['reference_overhead_mib'] = base - ram['base_mib_before_reference'] - cpu - delta
    if guide:
        # The waveform exists before Qwen. Only the AV guide phase also
        # needs resampling and full-length VAE scratch. The output latent
        # is clipped before sampling; already included in the packed rows.
        g = n['audio_guide']
        ac = guide['ram']
        waveform = g['input_samples'] * g['input_channels'] * 4
        resample = (g['samples_32k'] * g['input_channels'] * 4
                    if g['input_sample_rate'] != _audio_guide_mod().VAE_SAMPLE_RATE else 0)
        latent = g['latent_frames'] * 32 * 2 * 4
        resident = mib(waveform + latent)
        state = ac['with_frames' if frame else 'without_frames']
        model = shown['phases'][AUDIO_GUIDE_PHASE]['audio_model']
        encode_ws = ready + state['encode_ws'] + mib(waveform + resample)
        encode_pb = encode_ws + ac['encode_private'] + math.ceil(model['torch_reserved_mib'])
        ready += state['prepare_ws'] + resident
        extra -= state['prepare_ws']
        base += state['sampling_ws'] + resident
        dynamic += ac['sampling_private'][n['backend']] - state['sampling_ws']
        ram.update(guide_profile=guide['version'], guide_input_bytes=waveform,
                   guide_resampled_bytes=resample, guide_latent_bytes=latent)
    # CPU history grows one slot at a time. The Spark spill is pagefile-backed.
    spill, hist = ram['spill_allocator_mib'], ram['spectrum_mib']
    first_hist = mib(rows * 10752) if ram['spectrum_slots'] else 0
    growth = cfg['step_growth']
    ws = base + ram['kitchen_buffer_mib'] + spill
    private = ws - spill + dynamic
    def point(w, p):
        return dict(working_set_mib=w, private_mib=p)
    phases = dict(
        prepare=point(ready, ready + extra),
        step1=point(ws + first_hist - growth['resident'],
                    private + first_hist - min(growth['limit'], scale(growth['private_per_1k']))),
        step2_n=point(ws + hist, private + hist))
    if guide:
        # The guide window is contained in preparation. Do not sum the two peaks.
        phases[AUDIO_GUIDE_PHASE] = point(encode_ws, encode_pb)
        phases['prepare'] = point(max(ready, encode_ws), max(ready + extra, encode_pb))
    # Cold PreGate and encoding are sequential. CUDA reservations can raise
    # Windows commit without an equivalent increase in the working set.
    gate_base = a.get('pregate_private_base_mib')
    grid = cal.get('kitchen_low_rows', {}).get('pool_grid_mib')
    if disk and n['final_layer_pregate'] and gate_base and grid:
        tests = cal['phase_models'][SELF_TEST_PHASE]['test_rows_after_request']
        largest = max([lay['video_rows'], *tests])
        gate_pb = gate_base + math.ceil(self_test_need_mib(largest, cal) / grid) * grid
        phases['prepare']['private_mib'] = max(phases['prepare']['private_mib'], gate_pb)
    ram.update(version=cfg['version'], storage=storage, phases=phases, base_mib=base,
               working_set_mib=max(p['working_set_mib'] for p in phases.values()),
               private_mib=max(p['private_mib'] for p in phases.values()))


def signature_of(normalized, cal=None, layout=None):
    '''Hash of the inputs that decide the plan and of the calibration id. The total VRAM is not in it (the node and the run each read their own; both are recorded).'''
    cal = cal or load_calibration()
    body = {'schema': SCHEMA, 'calibration_id': cal['calibration_id'], 'inputs': {k: normalized[k] for k in SIGNATURE_FIELDS}}
    # Preserve legacy Kitchen/off signatures. Non-default backend, Spectrum,
    # and VRAM history settings change the stock estimate and are signature inputs.
    if normalized.get('backend', 'Kitchen') != 'Kitchen' or normalized.get('spectrum_enabled') or normalized.get('spectrum_history_slots', 0):
        body['inputs'].update({k: normalized[k] for k in ('backend', 'spectrum_enabled', 'spectrum_history_slots')})
    if normalized.get('disabled_spark_paths'):
        body['inputs']['disabled_spark_paths'] = normalized['disabled_spark_paths']
    if normalized.get('reference'):
        body['inputs']['reference'] = normalized['reference']
        body['reference_encode'] = cal['reference_encode']
        if _reference_profile(cal, normalized):
            body['reference_phases'] = cal['reference_phases']
            body['reference_middle'] = cal['spark_low_rows']['llm_middle']
        if (normalized['reference'].get('memory_policy') or {}).get('mlp_guard'):
            body['stream_reference_mlp'] = cal.get('stream_reference_mlp')
        body['reference_tv_lines'] = [cal['phase_models'][k] for k in (TEXT_VISION_KEY, TEXT_VISION_A_ON_KEY)]
    if _guide_profile(cal, normalized):
        body['audio_guide_phases'] = cal['audio_guide_phases']
        body['guide_shape'] = [normalized['audio_guide'][k] for k in (
            'input_samples', 'input_sample_rate', 'input_channels')]
    if _frame_profile(cal, normalized):
        body['frame_phases'] = cal['frame_phases']
    if normalized.get('backend') == 'Kitchen':
        body['kitchen_version'] = kitchen_estimate.VERSION
        live = _stock_live_profile(cal, normalized, layout)
        if live:
            body['kitchen_stock_live'] = live
        if cal.get('kitchen_pool_reuse'):
            body['kitchen_low_rows'] = cal.get('kitchen_low_rows')
    if normalized.get('backend') == 'Spark':
        body['spark_estimate_calibration'] = cal.get('spark_estimate')
        body['spark_tiles_calibration'] = cal['spark_tiles']
        if layout is not None and _spark_pool(cal, normalized):
            body['spark_low_rows'] = cal['spark_low_rows']
            body['shared_pool'] = cal['kitchen_low_rows']
    if normalized.get('final_layer_pregate'):
        body['inputs']['final_layer_pregate'] = True  # Omit optional fields when inactive to keep saved signatures stable.
    body['inputs'].update({'sampling_profile': SAMPLING_NORMAL, 'normal_steps': normalized['normal_steps'], 'normal_sampler': normalized['normal_sampler']})
    if (normalized.get('text_vision_boundary') or {}).get('active'):
        body['inputs']['text_vision_boundary'] = True
    if normalized.get('hard_limit_reasons'):
        body['inputs']['hard_limit_reasons'] = list(normalized['hard_limit_reasons'])
    if normalized.get('video_decode', {}).get('kind', 'stream') != 'stream':
        body['inputs']['video_decode'] = {k: normalized['video_decode'][k] for k in ('kind', 'other')}
    if normalized.get('audio_guide'):
        body['inputs']['audio_guide'] = {k: normalized['audio_guide'][k] for k in ('rows', 'resolved_frame_index', 'latent_frames_full')}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()[:16]


def phase_status(cal, phase, route):
    return (cal.get('route_phase_status', {}).get(route, {}) or {}).get(phase, cal['phase_status'][phase])


def _candidates(cal, route):
    return cal['all_kitchen_candidates']


def _phase(status, peak, **detail):
    out = {'status': status, 'peak_mib': peak}
    out.update(detail)
    return out


# Phase models from vram_calibration.json. Step 1 is estimated separately.

def text_vision_peak_mib(cal, images, image_tok, tok, key=TEXT_VISION_KEY):
    '''Peak of the text and image encode (conditioning node to the end of the Qwen forward): intercept + image_const [images > 0] + image_tok_coef image_tok + tok_coef tok + tok_sq_coef tok^2 (tok = the total conditioning
    tokens; the real count, never clamped or limited). key: the line of every graph (text_vision_encode: 3,059.45 + 1,315.06 [images > 0] + 0.196592 image_tok + 0.347717 tok + 2.09428e-5 tok^2) or the
    line of a graph with H3TextVisionBoundary a1_a2_a3 (text_vision_encode_a_on: 3,055.26 + 167.16 [images > 0] + 0.036832 image_tok + 0.362244 tok + 1.78596e-5 tok^2).'''
    m = cal['phase_models'][key]
    return m['intercept_mib'] + (m['image_const_mib'] if images > 0 else 0) + m['image_tok_coef'] * image_tok + m['tok_coef'] * tok + m['tok_sq_coef'] * tok * tok


def model_key(cal, route, phase):
    '''The phase_models key of the line ``route`` uses for ``phase`` (step1 / step2_n): the model has one line per route and never uses the other route's.'''
    return cal['phase_model_keys'][route][phase]


def reference_encode_peak(cal, reference, lay, tv_key, legacy, compact=None):
    """Provisional process peaks for sequential stages of the shared Ref2VA node."""
    cfg = cal['reference_encode']
    policy = reference.get('memory_policy') or {}
    window_status = policy.get('w2', 'unknown')
    reduced = (window_status == 'enabled' and policy.get('eligible') is True and policy.get('version') == cfg['policy']
               and tv_key == TEXT_VISION_A_ON_KEY)
    items = reference['items']
    tile = cfg['structure']['tile_side']
    tile_area = max((min(tile, it['width']) * min(tile, it['height']) for it in items
                     if it['kind'] == 'video'), default=0)
    largest = max(it['patches'] / it['blocks'] for it in items)
    total = lay['total_conditioning_tokens']
    patches = lay['vision_patch_tokens']
    grid = cfg['reserved_grid_mib']
    def reserve(value):
        return math.ceil(value / grid) * grid
    tile_fraction = tile_area / (tile * tile)
    vae = reserve(cfg['vae_video_tile_mib'] * tile_fraction)
    carry = 0 if reduced else cfg['fallback_vision_tile_floor_mib'] * tile_fraction
    vision = reserve(max(cfg['vision_min_reserved_mib'], carry,
                         cfg['vision_reserved_mib'] + cfg['per_patch'] * patches
                         + cfg['per_largest_block_patch'] * largest))
    quad = cal['phase_models'][cfg['llm_quadratic_source']]['tok_sq_coef']
    llm = reserve(max(cfg['llm_min_reserved_mib'],
                      cfg['llm_reserved_mib'] + cfg['per_token'] * total + quad * total * total))
    cfg_mlp = cal.get('stream_reference_mlp') or {}
    probe_mlp = (reduced and cfg_mlp.get('version') == 'stream-mlp-v2'
                 and policy.get('mlp_guard') == cfg_mlp['version']
                 and (reference.get('buffers') or {}).get('stream_input_bytes_avoided', 0) > 0
                 and 1 <= lay['reference_videos'] <= 3)
    if probe_mlp:
        h, mid = cfg_mlp['hidden'], cfg_mlp['intermediate']
        allocated = 4 * (total * total + total * (cfg_mlp['hidden_equivalent'] * h
                          + cfg_mlp['mul_buffers'] * mid) + h * mid)
        pooled = math.ceil(4 * total * mid * cfg_mlp['allocator_mlp_buffers'])
        llm = reserve(max(cfg['llm_min_reserved_mib'], (allocated + pooled) / MIB))
    concat_bytes = 0
    llm_adjusted = False
    plain = not policy.get('mlp_guard') and not (reference.get('buffers') or {}).get('stream_input_bytes_avoided')
    if (compact and reduced and (plain or (probe_mlp and compact.get('stream_pool_floor')))
            and 1 <= lay['reference_videos'] <= 3 and lay['reference_images'] <= 9):
        points = compact['llm_tokens_mib']
        within = points[0][0] <= total <= points[-1][0]
        if within:
            (left, lo), (right, hi) = next((a, b) for a, b in zip(points, points[1:]) if total <= b[0])
            bound = lo + (hi - lo) * (total - left) / (right - left)
            guarded = reserve(bound + compact['llm_extra_pages'] * grid)
            # For verified streamed MLP reuse, live bytes are an independent
            # bound. Never lower them to the small W1 calibration envelope.
            adjusted = max(llm, guarded) if probe_mlp else min(llm, guarded)
            llm_adjusted = adjusted != llm
            llm = adjusted
        elif probe_mlp and total > points[-1][0]:
            # The first token beyond the W1 interval must not lower the bound.
            floor = reserve(points[-1][1] + compact['llm_extra_pages'] * grid)
            llm_adjusted = llm < floor
            llm = max(llm, floor)
        # Qwen3VL.build_image_inputs joins each DeepStack level before the
        # boundary drops the individual tensors. Text length does not change
        # those copies. Keep the original Kitchen calibration interval.
        if (within or compact.get('stream_pool_floor')) and sum(it['blocks'] for it in items) > 1:
            ds = compact['deepstack']
            concat_bytes = patches * ds['width'] * ds['levels'] * ds['element_bytes']
            vision += reserve(concat_bytes / MIB)
    estimates = dict(reference_vae=cfg['vae_base_mib'] + vae,
                     vision=cfg['vision_base_mib'] + vision,
                     llm=(cfg['llm_base_mib'] if reduced else cfg['fallback_llm_base_mib']) + llm)
    if not reduced:
        estimates['vision'] += cfg['fallback_vision_extra_mib']
        if window_status != 'enabled':
            legacy = max(legacy, text_vision_peak_mib(cal, lay['image_count'], lay['image_tok'], total))
        estimates['legacy_floor'] = math.ceil(legacy)
    detail = dict(status=cfg['status'], reduced=reduced, w2=window_status, peak_mib=estimates,
                  reserved_mib=dict(reference_vae=vae, vision=vision, llm=llm),
                  peak_phase=max(estimates, key=estimates.get), legacy_mib=math.ceil(legacy),
                  video_tile_pixels=tile_area, video_clip_frames=cfg['structure']['clip_frames'] if tile_area else 0,
                  largest_block_patches=largest, vision_patches=patches, tok=total)
    formula = cfg['version'] + ('.reduced' if reduced else '.conservative')
    if concat_bytes:
        detail['vision_concat_bytes'] = concat_bytes
    if llm_adjusted:
        detail['llm_pool_envelope'] = True
        formula += '.pool'
    if probe_mlp:
        detail.update(mlp_reuse_required=True, llm_live_bytes=allocated, pool_bytes=pooled)
        formula += '.' + cfg_mlp['version']
    return max(estimates.values()), formula, detail


def quadratic_peak_mib(cal, key, rows):
    '''a + b rows + c rows^2 of the phase model ``key`` (the process total, not an increment); the order of the terms is the one of the JavaScript.'''
    m = cal['phase_models'][key]
    return m['intercept_mib'] + m['rows_coef'] * rows + m['rows2_coef'] * rows * rows


def step2_peak_mib(cal, rows, route):
    '''Peak of step 2 onward (Kitchen head groups 2; inside the final layer call) of ``route``: the calibrated Kitchen quadratic.'''
    return quadratic_peak_mib(cal, model_key(cal, route, 'step2_n'), rows)


def step1_all_kitchen_peak_mib(cal, rows):
    '''Peak of step 1 of the All Kitchen route (phase_models.step1_all_kitchen; the same quadratic as its step 2 onward).'''
    return quadratic_peak_mib(cal, model_key(cal, ROUTE_ALL_KITCHEN, 'step1'), rows)


def video_peak_mib(cal, width, height, mp=None, frames=None):
    '''Peak of the video decode and save: 3,233.9 + 602.06 MP + 0.30 MP max(0, frames - 124) (MP = width x height / 1e6, or ``mp`` when it is given: the value below the measured range is raised to its
    minimum; frames None: no frame term).'''
    m = cal['phase_models']['video_decode_save']
    mp = int(width) * int(height) / 1e6 if mp is None else mp
    return m['intercept_mib'] + m['mp_coef'] * mp + video_frame_term_mib(cal, mp, frames)


def video_frame_term_mib(cal, mp, frames):
    '''frame_coef x MP x max(0, frames - frame_knee) of the video phase: the 2K 362f decode starts from what the denoise left behind. 0 when frames is None or at / below the knee.'''
    m = cal['phase_models']['video_decode_save']
    return 0.0 if frames is None else m['frame_coef'] * mp * max(0, frames - m['frame_knee'])


def audio_peak_mib(cal, frames):
    '''Peak of the audio decode: 713.4 + 1.3099 frames.'''
    m = cal['phase_models']['audio_decode']
    return m['intercept_mib'] + m['frames_coef'] * frames


def _outside_range(rng, **values):
    '''What lies ABOVE the measured range rng (a dict name -> [low, high]), as [{variable, requested, measured_min, measured_max}]; a missing range has nothing outside. Below the range
    is never outside: the formulas rise with their variables, so the value is evaluated at the minimum instead (``_lower``); that monotonicity is NOT checked.'''
    if not rng:
        return []
    return [{'variable': name, 'requested': value, 'measured_min': rng[name][0], 'measured_max': rng[name][1]}
            for name, value in values.items() if name in rng and value > rng[name][1]]


def _lower(rng, name, value):
    '''(the value to evaluate at, the clamped_below_range entry or None): a value below the minimum of the range is evaluated at the minimum.'''
    low = rng[name][0] if rng and name in rng else None
    if low is not None and value < low:
        return low, {'variable': name, 'requested': value, 'evaluated_at': low}
    return value, None


def coverage_range(model):
    '''the range the coverage is judged against, on the structural rows ({'rows': [low, high]}, and 'video_rows' where the model has one): ``coverage_structural_rows`` of a phase model / line.
    The ends are the structural rows (rows - total_conditioning_tokens) of the measurements that defined them; measured_range keeps the full rows as provenance.'''
    return model['coverage_structural_rows']


def _lower_rows(model, structural_rows, rows):
    '''(the rows to evaluate the formula at, the clamped_below_range entry or None). The entry is made when the structural rows (the video, audio and keyframe rows) are below the smallest measured;
    the formula is evaluated at the real rows, but never below the smallest measured full rows (the lines rise with their variable; that is NOT checked).'''
    cov_low = coverage_range(model)['rows'][0]
    full_low = model['measured_range']['rows'][0]
    evaluated = max(rows, full_low)
    if structural_rows < cov_low:
        return evaluated, {'variable': 'structural_rows', 'requested': structural_rows, 'measured_min': cov_low, 'evaluated_at': evaluated}
    return evaluated, None


def _valued_phase(cal, name, route, peak, rng, values, clamped=(), **detail):
    '''A phase with a formula: its status from the calibration (uncalibrated: no value; a provisional / calibrated one that is outside its measured range: provisional_extrapolated).'''
    base = phase_status(cal, name, route)
    if base == UNCALIBRATED:
        return _phase(UNCALIBRATED, None, **detail), []
    outside = _outside_range(rng, **values)
    status = OUTSIDE_PHASE_CALIBRATION if (outside and base in (PROVISIONAL, CALIBRATED)) else base
    if clamped:
        detail['clamped_below_range'] = list(clamped)
    return _phase(status, int(math.ceil(peak)), **detail), outside


def _reference_profile(cal, n):
    ref = n.get('reference') or {}
    policy = ref.get('memory_policy') or {}
    if (not ref or not cal.get('kitchen_pool_reuse') or not cal.get('kitchen_low_rows')
            or not cal.get('spark_low_rows') or n['audio_guide'] or n['spectrum_enabled']
            or n['normal_steps'] != 20 or n['normal_sampler'] != 'res_multistep'
            or not n['video_decode_is_stream'] or not n['final_layer_pregate']
            or not n['text_vision_boundary']['active'] or policy.get('eligible') is not True
            or policy.get('w2') != 'enabled' or policy.get('version') != cal['reference_encode']['policy']
            or not ref.get('cpu_inputs') or not ref.get('buffers')
            or (ref.get('auto_size') or {}).get('status') == 'unavailable'):
        return None
    return cal.get('reference_phases')


def _guide_profile(cal, n):
    """Standard FL2VA guide. Unknown wiring or partial metadata keeps the general model."""
    g = n.get('audio_guide')
    if (not g or not cal.get('audio_guide_phases') or not cal.get('kitchen_pool_reuse')
            or not cal.get('kitchen_low_rows') or not cal.get('spark_low_rows')
            or n.get('reference') or n['spectrum_enabled'] or n['spectrum_history_slots']
            or n['normal_steps'] != 20 or n['normal_sampler'] != 'res_multistep'
            or not n['video_decode_is_stream'] or not n['final_layer_pregate']
            or not n['audio_order']['calibrated'] or not n['text_vision_boundary'].get('guide_release')
            or ((n['first_frame'] or n['last_frame']) and (
                not n['text_vision_boundary'].get('frame_w2') or not cal.get('frame_phases')))):
        return None
    fields = ('input_samples', 'input_sample_rate', 'input_channels', 'input_batch',
              'samples_32k', 'latent_frames_full', 'latent_frames', 'rows', 'resolved_frame_index')
    if not all(type(g.get(k)) is int and g[k] > 0 for k in fields[:-1]):
        return None
    idx = g.get('resolved_frame_index')
    samples, rate = g['input_samples'], g['input_sample_rate']
    if (type(idx) is not int or not 0 <= idx < n['frames'] or audio_input_limit(g)['status'] != 'inside'
            or g['input_channels'] > 2 or g['input_batch'] != 1):
        return None
    ag = _audio_guide_mod()
    full = g['samples_32k'] // ag.SAMPLES_PER_LATENT
    room = math.floor(ag.video_shape(n['frames'])[1] - ag.FRAME_RESCALE * idx)
    if (g['samples_32k'] != ag.resampled_length(samples, rate)
            or g['latent_frames_full'] != full or g['latent_frames'] != min(full, room)
            or g['rows'] != g['latent_frames'] * ag.ROWS_PER_LATENT):
        return None
    return cal['audio_guide_phases']


def _frame_profile(cal, n):
    """The standard FL2VA keyframe graph. Latent and image rows are already packed."""
    if (cal.get('kitchen_pool_reuse') and cal.get('kitchen_low_rows')
            and (n['first_frame'] or n['last_frame']) and not n.get('reference')
            and (not n.get('audio_guide') or _guide_profile(cal, n)) and not n['spectrum_enabled']
            and n['normal_steps'] == 20 and n['normal_sampler'] == 'res_multistep'
            and n['video_decode_is_stream'] and n['final_layer_pregate']
            and n['text_vision_boundary'].get('frame_w2') is True):
        return cal.get('frame_phases')
    return None


def _stock_live_profile(cal, n, lay):
    cfg = cal.get('kitchen_stock_live')
    if (cfg and lay and n['backend'] == 'Kitchen'
            and cal.get('kitchen_pool_reuse') and cal.get('kitchen_low_rows')
            and not n['reference'] and not n['spectrum_enabled'] and not n['spectrum_history_slots']
            and n['normal_steps'] == 20 and n['normal_sampler'] == 'res_multistep'
            and n['video_decode_is_stream'] and n['final_layer_pregate']
            and (not lay['keyframes'] or _frame_profile(cal, n))
            and (not n['audio_guide'] or _guide_profile(cal, n))
            and lay['frame_count'] <= cfg['max_frames']):
        if lay['rows_estimate'] <= cfg['max_rows']:
            return cfg
        extent = cal.get('kitchen_stock_extent')
        if extent and lay['latent_w'] * lay['latent_h'] <= extent['max_frame_rows']:
            out = dict(cfg, extent=extent)
            if 'tiled_guard_mib' in extent and not lay['keyframes'] and not n['audio_guide']:
                key = model_key(cal, ROUTE_ALL_KITCHEN, 'step2_n')
                out['tiled_floor_mib'] = math.ceil(quadratic_peak_mib(cal, key, cfg['max_rows']))
            return out
    return None


def _spark_pool(cal, n):
    """Pool reuse is independent of the packed attention row count."""
    if (n['backend'] == 'Spark' and cal.get('kitchen_pool_reuse') and cal.get('kitchen_low_rows')
            and n['normal_steps'] == 20 and (not n['audio_guide'] or _guide_profile(cal, n))
            and ((not n['first_frame'] and not n['last_frame']) or _frame_profile(cal, n))):
        return cal.get('spark_low_rows')
    return None


def _compact_profile(cal, n, lay):
    # The allocator flag also applies to the shared PreGate and Qwen stages.
    if not cal.get('kitchen_pool_reuse') or not cal.get('kitchen_low_rows'):
        return None
    if n['backend'] == 'Spark':
        # Below min_tokens ComfyUI can use dense attention, with different costs.
        if not _spark_pool(cal, n) or lay['rows_estimate'] < cal['spark_estimate']['min_tokens']:
            return None
    elif n['backend'] != 'Kitchen':
        return None
    high = cal['phase_models'][model_key(cal, ROUTE_ALL_KITCHEN, 'step2_n')]['measured_range']['rows'][0]
    if lay['rows_estimate'] >= high:
        return None
    return cal.get('kitchen_low_rows')


def _grouped_peak(cfg, rows, high, end):
    # A monotone ceiling over both step phases. Blend back to the shared
    # quadratic above the last short measurement instead of extrapolating.
    (left, lo), (right, hi) = cfg['grouped_rows_mib']
    grid = cfg['pool_grid_mib']
    guard = math.ceil(cfg['spread_mib'] / grid) * grid
    if rows <= right:
        value = lo + (hi - lo) * max(0, rows - left) / (right - left) + guard
        return math.ceil(value / grid) * grid
    start = math.ceil((hi + guard) / grid) * grid
    return start + (end - start) * (rows - right) / (high - right)


def _candidate(cal, n, lay, baseline, cand):
    '''One candidate with the phase peaks as process VRAM (MiB, rounded up) and, when the total is known, its fit.'''
    route, model = n['route'], cal['model']
    models = cal['phase_models']
    pregate = n['final_layer_pregate']
    phases = {(PREGATE_PHASE if (pregate and name == SELF_TEST_PHASE) else name): _phase(phase_status(cal, name, route), None) for name in cal['phases']}
    extrapolated, clamped_phases, unmeasured_phases = {}, {}, {}

    def put(name, result, unmeasured=None):
        phases[name], outside = result
        if phases[name]['status'] == OUTSIDE_PHASE_CALIBRATION:
            extrapolated[name] = outside
        elif unmeasured and phases[name]['status'] == PROVISIONAL and phases[name]['peak_mib'] is not None:
            phases[name]['status'] = PHASE_PROVISIONAL_UNMEASURED
            phases[name]['unmeasured_reason'] = unmeasured
            unmeasured_phases[name] = unmeasured
        if phases[name].get('clamped_below_range'):
            clamped_phases[name] = phases[name]['clamped_below_range']

    # Use actual token counts and the formula for the active Text/Vision path.
    tok_asked = lay['text_tok'] + lay['image_tok']
    tv_key = TEXT_VISION_A_ON_KEY if n['text_vision_boundary']['active'] else TEXT_VISION_KEY
    tv_peak = text_vision_peak_mib(cal, lay['image_count'], lay['image_tok'], tok_asked, tv_key)
    compact = _compact_profile(cal, n, lay)
    spark_pool = _spark_pool(cal, n)
    frame = _frame_profile(cal, n)
    guide = _guide_profile(cal, n)
    ref_profile = _reference_profile(cal, n)
    pool = cal['kitchen_low_rows'] if spark_pool or frame or ref_profile else compact
    tv_detail = {}
    if frame and tok_asked <= frame['qwen_max_tokens']:
        # Both images share the Qwen context. VAE.encode then runs once per
        # still in sequence. Count the larger envelope only once.
        grid = pool['pool_grid_mib']
        raw = frame['qwen_base'] + frame['qwen_per_1k'] * tok_asked / 1000
        limit = max(frame['qwen_floor'], (math.ceil(raw / grid) + frame['qwen_guard_pages']) * grid)
        tv_detail['detail'] = dict(frame_profile=frame['version'], legacy_mib=math.ceil(tv_peak),
                                   sequential_vae_calls=lay['keyframes'], pool_mib=limit)
        tv_peak = min(tv_peak, limit)
    if n['reference']:
        qwen = pool
        # The W1 envelope is measured without streamed MLP reuse. Kitchen
        # streams already have a live + allocator bound for the guarded path.
        # Keep Spark's own floor and the non-streamed W1 calibration.
        streamed_mlp = (ref_profile
                        and n['reference']['memory_policy'].get('mlp_guard') == 'stream-mlp-v2'
                        and (cal.get('stream_reference_mlp') or {}).get('version') == 'stream-mlp-v2'
                        and n['reference']['buffers'].get('stream_input_bytes_avoided'))
        if spark_pool or (ref_profile and not streamed_mlp):
            lo, hi = pool['llm_tokens_mib']
            qwen = dict(pool, llm_tokens_mib=[lo, cal['spark_low_rows']['llm_middle'], hi], stream_pool_floor=True)
        tv_peak, tv_key, tv_detail['detail'] = reference_encode_peak(cal, n['reference'], lay, tv_key, tv_peak, qwen)
    put('text_vision_encode', _valued_phase(cal, 'text_vision_encode', route, tv_peak, None, {},
                                            tok=tok_asked, text_tokens=lay['text_tok'], image_tokens=lay['image_tok'], total_conditioning_tokens=tok_asked, image_count=lay['image_count'],
                                            text_tok_exact=lay['text_tok_exact'], formula_id=tv_key, **tv_detail))
    rows = lay['rows_estimate']
    cov_rows = lay['layout_rows_for_coverage']       # the structural rows, the only rows the coverage is judged with; the formulas get ``rows``
    key2 = model_key(cal, route, 'step2_n')
    grouped = None
    if (compact and n['backend'] == 'Kitchen' and pregate and n['video_decode_is_stream']
            and (not lay['keyframes'] or frame)
            and n['frames'] <= compact['grouped_max_frames'] and (not n['audio_guide'] or guide)
            and not n['spectrum_enabled'] and n['normal_steps'] == 20
            and (not n['reference'] or tv_detail['detail']['reduced'])):
        high = models[key2]['measured_range']['rows'][0]
        grouped = _grouped_peak(compact, rows, high, quadratic_peak_mib(cal, key2, high))
    # The residual excludes the attention workspace. compare() adds the
    # live bytes for each route once, exactly as for unconditioned input.
    ref_stock = None
    if (ref_profile and (n['backend'] == 'Kitchen' or rows >= cal['spark_estimate']['min_tokens'])
            and n['frames'] <= pool['grouped_max_frames']
            and rows <= ref_profile['kitchen']['upper_rows']):
        rc = ref_profile['kitchen']
        grid = pool['pool_grid_mib']
        def residual(offset):
            return math.ceil((offset + rc['per_1k'] * max(rows, pool['grouped_rows_mib'][0][0]) / 1000) / grid) * grid
        ref_stock = residual(rc['residual_base'])
        floor = math.ceil((pool['grouped_rows_mib'][0][1] + pool['spread_mib']) / grid) * grid
        tiled = max(floor, residual(rc['tiled_base']))
        grouped = min(grouped, tiled) if grouped is not None else tiled
    if route == ROUTE_ALL_KITCHEN:
        key = model_key(cal, route, 'step1')
        rows_eval, c = _lower_rows(models[key], cov_rows, rows)
        if grouped is not None and c:
            c['evaluated_at'] = max(rows, pool['grouped_rows_mib'][0][0])
        step1 = grouped if grouped is not None else quadratic_peak_mib(cal, key, rows_eval)
        put('step1', _valued_phase(cal, 'step1', route, step1, coverage_range(models[key]), {'rows': cov_rows}, clamped=[c] if c else [],
                                   detail=key, formula_id=key, rows=rows))
    rows_eval, c = _lower_rows(models[key2], cov_rows, rows)
    if compact:
        rows_eval = max(rows, compact['grouped_rows_mib'][0][0])
        if c:
            c['evaluated_at'] = rows_eval
    later = grouped if grouped is not None else quadratic_peak_mib(cal, key2, rows_eval)
    put('step2_n', _valued_phase(cal, 'step2_n', route, later, coverage_range(models[key2]), {'rows': cov_rows}, clamped=[c] if c else [],
                                 detail=key2, formula_id=key2, rows=rows))
    spark_record = None
    if n['backend'] == 'Spark':
        if route != ROUTE_ALL_KITCHEN:
            raise ValueError('Spark stock estimates require the all-Kitchen baseline route')
        kitchen1_mib = phases['step1']['peak_mib']
        kitchen2_mib = phases['step2_n']['peak_mib']
        if kitchen1_mib is None or kitchen2_mib is None:
            raise ValueError('Spark stock estimate needs both Kitchen phase baselines')
        spark_record = spark_estimate.estimate(
            cal, rows, n['spectrum_enabled'], int(kitchen1_mib), int(kitchen2_mib), n['spectrum_history_slots'])
        if spark_pool:
            spark_record['phase_policy'] = dict(version=spark_pool['version'], pregate_pool=pregate,
                stream_save=n['video_decode_is_stream'], short_layout=bool(compact),
                llm_pool=tv_detail.get('detail', {}).get('llm_pool_envelope', False))
        if compact:
            # Ordered Spark keeps its byte-counted workspace floor. Only the
            # shared late-step baseline uses the lower row cutoff.
            high = models[key2]['measured_range']['rows'][0]
            spark_record['low_rows'] = dict(version=cal['spark_low_rows']['version'],
                private_floor_mib=math.ceil(quadratic_peak_mib(cal, key2, high))
                    + spark_record['spectrum_mib'] + spark_record['history_mib'])
        if spark_pool and spark_record['eligible']:
            # The same first-step policy on either side of the late-step fit.
            # Later steps include history, which is not live on the first.
            grid = pool['pool_grid_mib']
            host_pages = math.ceil(rows * spark_pool['host_first_per_1k'] / (1000 * grid))
            for path, pages in (('rows_gpu', spark_pool['gpu_first_min_pages']),
                                ('host', max(host_pages, spark_pool['host_first_min_pages']))):
                tile = spark_record[path]
                tile['step1'] += min(tile['later_growth_mib'], pages * grid)
        version = spark_record['version']
        step1_key = model_key(cal, route, 'step1')
        step2_key = model_key(cal, route, 'step2_n')
        put('step1', _valued_phase(
            cal, 'step1', route, spark_record['stock']['step1'], coverage_range(models[step1_key]), {'rows': cov_rows},
            clamped=phases['step1'].get('clamped_below_range', []), detail='Spark stock estimate',
            formula_id='spark_estimate.%s.stock.step1' % version, rows=rows))
        put('step2_n', _valued_phase(
            cal, 'step2_n', route, spark_record['stock']['step2_n'], coverage_range(models[step2_key]), {'rows': cov_rows},
            clamped=phases['step2_n'].get('clamped_below_range', []), detail='Spark stock estimate',
            formula_id='spark_estimate.%s.stock.step2_n' % version, rows=rows))
    st_range = coverage_range(models['final_layer_self_test'])
    st_rows, c_st = _lower_rows(models['final_layer_self_test'], cov_rows, rows)
    st_peak, st_fixed, st_start, st_counted = self_test_peak_mib(cal, st_rows, lay['video_rows'])
    if pregate:
        # the self test runs before the text encode (H3FinalLayerPreGate): it starts from the process baseline of the planner, not from the use at the start of step 1
        if pool:
            grid = pool['pool_grid_mib']
            rounded = math.ceil(self_test_need_mib(max(st_counted), cal) / grid) * grid
            # Even a single allocation can round up. Capping at its unrounded
            # size would decrease the estimate across the largest test size.
            st_fixed = rounded if spark_pool or frame or ref_profile else min(st_fixed, rounded)
        put(PREGATE_PHASE, _valued_phase(cal, SELF_TEST_PHASE, route, baseline + st_fixed, st_range, {'rows': cov_rows, 'video_rows': lay['video_rows']}, clamped=[c_st] if c_st else [],
                                         formula_id=PREGATE_PHASE, need_mib=int(math.ceil(st_fixed)), rows=lay['video_rows'], fixed_part_mib=int(math.ceil(st_fixed)), runtime_part_mib=int(math.ceil(baseline)),
                                         test_rows_counted=st_counted,
                                         runtime_part_note='PreGate: process baseline plus the rounded largest self-test need with pool reuse' if pool else 'the fixed part is the sum of the need of the sizes counted; the other part is the process baseline of the planner (process_baseline.outside_torch_mib): the self test runs before the text encode (H3FinalLayerPreGate)'))
    else:
        put(SELF_TEST_PHASE, _valued_phase(cal, SELF_TEST_PHASE, route, st_peak, st_range, {'rows': cov_rows, 'video_rows': lay['video_rows']}, clamped=[c_st] if c_st else [],
                                           formula_id='final_layer_self_test', need_mib=int(math.ceil(st_fixed)), rows=lay['video_rows'], fixed_part_mib=int(math.ceil(st_fixed)), runtime_part_mib=int(math.ceil(st_start)),
                                           test_rows_counted=st_counted,
                                           runtime_part_note='the fixed part is the sum of the need of the sizes counted; the other part is the upper line of the process use at the start of step 1 (the self test starts from it)'))
    video_range = models['video_decode_save']['measured_range']
    mp_eval, c = _lower(video_range, 'MP', n['width'] * n['height'] / 1e6)
    video_need = video_peak_mib(cal, n['width'], n['height'], mp_eval, n['frames'])
    if pool and n['video_decode_is_stream']:
        grid = pool['pool_grid_mib']
        video_need = math.ceil(video_need / grid) * grid
        if spark_pool:
            video_need = max(video_need + grid * spark_pool['save_guard_pages'], spark_pool['save_floor_mib'])
            extra = grid * spark_pool['spectrum_save_pages'] if n['spectrum_enabled'] else 0
            video_need += extra
            spark_record['phase_policy']['spectrum_tail_mib'] = extra
    video = _valued_phase(cal, 'video_decode_save', route, video_need, video_range,
                          {'MP': n['width'] * n['height'] / 1e6, 'frames': n['frames']}, clamped=[c] if c else [], stream_decode=n['video_decode_is_stream'],
                          formula_id='video_decode_save', frame_term_mib=int(math.ceil(video_frame_term_mib(cal, mp_eval, n['frames']))))
    if n['video_decode']['kind'] != 'stream':
        # the line is the formula of H3StreamDecodeSave only. Any other decode (or none found, or a graph that cannot be read) has no formula: the phase has no value, the
        # peak of the run is a lower bound (INCOMPLETE, never a block for this alone), and the stream line is kept as a reference only
        video = (_phase(UNCALIBRATED, None, formula_id='video_decode_save', no_formula=True, decode=n['video_decode']['kind'], decode_other=list(n['video_decode']['other']),
                        no_formula_reason=n['video_decode']['reason'], reference_stream_mib=video[0]['peak_mib']), [])
    put('video_decode_save', video)
    frames_eval, c = _lower(models['audio_decode']['measured_range'], 'frames', n['frames'])
    audio_line = audio_peak_mib(cal, frames_eval)
    order = n['audio_order']
    video_peak = phases['video_decode_save']['peak_mib']
    if order['calibrated']:
        # audio runs before the video decode and both start from the same held state; the video increment is the larger one, so the audio phase is at least the video phase
        audio_value = audio_line if video_peak is None else max(video_peak, audio_line)
        audio = _valued_phase(cal, 'audio_decode', route, audio_value, models['audio_decode']['measured_range'], {'frames': n['frames']}, clamped=[c] if c else [], frames=n['frames'],
                              audio_rule='calibrated_order_max_video', audio_order=order['order'], audio_line_mib=int(math.ceil(audio_line)), formula_id='audio_decode')
    else:
        audio = _valued_phase(cal, 'audio_decode', route, audio_line, models['audio_decode']['measured_range'], {'frames': n['frames']}, clamped=[c] if c else [], frames=n['frames'],
                              audio_rule='audio_line_reference_only', audio_order=None, audio_line_mib=int(math.ceil(audio_line)), formula_id='audio_decode')
        if audio[0]['peak_mib'] is not None:
            audio = (dict(audio[0], status=OUTSIDE_PHASE_CALIBRATION), audio[1] + [{'variable': 'audio_order', 'requested': order['reason'], 'measured_min': AUDIO_ORDER_CALIBRATED % '', 'measured_max': AUDIO_ORDER_CALIBRATED % ''}])
    put('audio_decode', audio)
    if n['audio_guide']:
        # Keep the ComfyUI workspace estimate in the report for comparison only.
        old, decode_work, encode_work = audio_guide_encode_peak_mib(cal, frames_eval, n['audio_guide']['latent_frames_full'])
        ag_est = _audio_guide_mod().encode_audio_model(n['audio_guide']['latent_frames_full'])
        phases[AUDIO_GUIDE_PHASE] = _phase(PROVISIONAL, ag_est['peak_mib'], estimate='audio encode prediction (measured on one machine, 1 - 120 s; %s)' % (
                                               'between measured lengths' if ag_est['range'] == 'inside' else ('below 1 s: not measured, evaluated at 1 s' if ag_est['range'] == 'below' else 'above 120 s: extrapolated')),
                                           formula_id=AUDIO_GUIDE_PHASE, reference_estimate_mib=int(math.ceil(old)), decode_work_mib=int(math.ceil(decode_work)), encode_work_mib=int(math.ceil(encode_work)),
                                           latent_frames_full=n['audio_guide']['latent_frames_full'], measured=False, audio_model=ag_est)
    kitchen_record = None
    if n['backend'] == 'Kitchen':
        stock_base = ref_stock
        if frame and n['frames'] <= pool['grouped_max_frames']:
            grid = pool['pool_grid_mib']
            stock_base = math.ceil((frame['stock_base'] + frame['stock_per_1k'] * rows / 1000) / grid) * grid
        kitchen_record = kitchen_estimate.compare(rows, phases, n['total_vram_mib'],
                                                  n['user_headroom_mib'], cal['estimation_margin_mib'],
                                                  n['spectrum_history_slots'] if n['spectrum_enabled'] else 0,
                                                  stock_base_mib=stock_base,
                                                  live_profile=_stock_live_profile(cal, n, lay),
                                                  layout=lay, grid=cal.get('kitchen_low_rows', {}).get('pool_grid_mib'))
        if compact:
            kitchen_record['low_rows'] = dict(version=compact['version'], grouped=grouped is not None,
                                               pregate_pool=pregate, llm_pool=tv_detail.get('detail', {}).get('llm_pool_envelope', False))
    if spark_record is not None:
        spark_estimate.compare_tiles(cal, spark_record, phases, n['total_vram_mib'],
                                     n['user_headroom_mib'], n['normal_steps'], lay, n.get('disabled_spark_paths', ()))
    valued = [(name, p['peak_mib']) for name, p in phases.items() if p['peak_mib'] is not None]
    selectable = not unmeasured_phases
    out = {'id': cand['id'], 'route': route, 'groups': cand.get('groups'), 'nocopy': cand.get('nocopy'), 'kitchen_head_groups': cand.get('kitchen_head_groups'),
           'speed_rank': cand['speed_rank'], 'phases': phases, 'workflow_peak_mib': max((p for _, p in valued), default=None),
           'display_status': (PROVISIONAL_EXTRAPOLATED if extrapolated else (PROVISIONAL_UNMEASURED if unmeasured_phases else (PROVISIONAL_CLAMPED if clamped_phases else 'PROVISIONAL'))),
           'extrapolated_phases': extrapolated, 'clamped_phases': clamped_phases, 'unmeasured_phases': unmeasured_phases, 'auto_selectable': selectable,
           'unmeasured_reason': None if selectable else '; '.join('%s: %s' % (name, reason) for name, reason in unmeasured_phases.items()),
           'remaining_mib': None, 'shortfall_mib': None, 'blocking_phase': None, 'fits': None, 'reason': None}
    if spark_record is not None:
        out['spark_estimate'] = spark_record
    if kitchen_record is not None:
        out['kitchen_estimate'] = kitchen_record
    need_total = n['user_headroom_mib'] + cal['estimation_margin_mib']
    total = n['total_vram_mib']
    if total is not None:
        worst, worst_phase = None, None
        for name, peak in valued:
            shortfall = peak - (total - need_total)           # > 0: the phase does not fit
            if worst is None or shortfall > worst:
                worst, worst_phase = shortfall, name
        out['remaining_mib'] = None if out['workflow_peak_mib'] is None else total - out['workflow_peak_mib']
        out['shortfall_mib'] = None if worst is None else max(0, worst)
        if worst is not None and worst > 0:
            out['fits'] = False
            out['blocking_phase'] = worst_phase
            out['reason'] = '%s: process peak %d MiB + margin %d MiB + user headroom %d MiB exceeds the total %d MiB by %d MiB' % (
                worst_phase, dict(valued)[worst_phase], cal['estimation_margin_mib'], n['user_headroom_mib'], total, worst)
        elif worst is not None:
            out['fits'] = True
        # a plan with an uncalibrated estimate (the audio guide encode, measured=False) tells the shortfall of the measured phases apart from the estimate's
        estimated = [name for name, _ in valued if phases[name].get('measured') is False]
        if estimated:
            def worst_of(names):
                rows = [(dict(valued)[x] - (total - need_total), x) for x in names]
                return max(rows) if rows else (None, None)
            cal_short, cal_phase = worst_of([x for x, _ in valued if x not in estimated])
            est_short, est_phase = worst_of(estimated)
            out['shortfall_split'] = {'estimated_phases': estimated,
                                      'calibrated': {'shortfall_mib': None if cal_short is None else max(0, cal_short), 'phase': cal_phase if cal_short is not None and cal_short > 0 else None},
                                      'estimate': {'shortfall_mib': None if est_short is None else max(0, est_short), 'phase': est_phase if est_short is not None and est_short > 0 else None}}
    if AUDIO_GUIDE_PHASE in phases and phases[AUDIO_GUIDE_PHASE].get('audio_model'):
        # the audio guide encode against the budget (total - margin - headroom): the prediction (judges, no margin in it) and the margin (added once) apart
        ph = phases[AUDIO_GUIDE_PHASE]; c = ph['audio_model']
        budget = None if total is None else total - need_total
        others = max((p for name, p in valued if name != AUDIO_GUIDE_PHASE), default=None)
        g = n['audio_guide']
        out['audio_guide_vram'] = {
            # The original audio prediction ID is part of the diagnostic record format.
            'judged_by': 'g14_prediction', 'prediction_mib': c['peak_mib'], 'prediction_range': c['range'], 'prediction_id': c['id'], 'encoded_seconds': c['seconds'],
            'seconds_used': g.get('seconds_used'), 'seconds_unused': g.get('seconds_cut'), 'support': c['support'],
            'reference_estimate_mib': ph['reference_estimate_mib'], 'loo_max_under_mib': c['loo_max_under_mib'], 'loo_max_over_mib': c['loo_max_over_mib'], 'scope': c['scope'], 'conditions': c['conditions'],
            'margin_mib': cal['estimation_margin_mib'], 'headroom_mib': n['user_headroom_mib'], 'total_vram_mib': total,
            'budget_mib': budget, 'remaining_mib': None if budget is None else budget - c['peak_mib'], 'fits_budget': None if budget is None else c['peak_mib'] <= budget,
            'largest_other_phase_mib': others, 'encode_is_workflow_peak': None if others is None else c['peak_mib'] > others,
            # which phase is the predicted peak of the whole run, and the largest phase besides the encode (by name), for the display
            'peak_phase': max(valued, key=lambda v: v[1])[0] if valued else None,
            'largest_other_phase': max(((name, p) for name, p in valued if name != AUDIO_GUIDE_PHASE), key=lambda v: v[1], default=(None, None))[0]}
    return out


def _audio_guide_mod():
    try:
        from . import audio_guide
    except ImportError:          # imported as a top-level module (a command line)
        import audio_guide
    return audio_guide



def _restricted(cal, route, restrict):
    return _candidates(cal, route)


def _outside_text(detail, rows, rows_outside, cal):
    '''Which variables are outside which phase's measured range: the requested value against the measured maximum.'''
    parts = []
    if rows_outside:
        parts.append('layout structural rows %d > %d (the largest layout run, 2560x1440 362f first+last, less its conditioning tokens; the tokens of this request are not counted in this judgement)' % (rows, cal['outside_calibration']['coverage_structural_rows_max']))
    for name, items in detail.items():
        parts.append('%s: %s' % (name, ', '.join('%s requested %s, measured %s..%s' % (i['variable'], i['requested'], i['measured_min'], i['measured_max']) for i in items)))
    return '; '.join(parts)


def outside_calibration_reason(cal, rows, rows_outside=True, detail=None):
    return ('the prediction is outside the calibration (%s); review the estimated VRAM and execution limits'
            % _outside_text(detail or {}, rows, rows_outside, cal))


def model_range_of(cal, frames):
    '''Flag lengths beyond the workflow benchmark without changing the budget verdict.

    The configuration key trained_max denotes the tested frame count (362 at
    24 fps). It does not establish the training limit of the model.
    '''
    trained_max = int(cal['resolution']['frames']['trained_max'])
    if int(frames) <= trained_max:
        return {'status': MODEL_INSIDE, 'frames': int(frames), 'trained_max_frames': trained_max}
    return {'status': MODEL_OUTSIDE, 'frames': int(frames), 'trained_max_frames': trained_max}


BASIS_TEXT = 'the %d frames this workflow uses as its basis for about 15 s (the official generation length is 15 s at most, at 24 fps); a longer video is not verified with this workflow, so the quality of the output is not known, whatever the VRAM prediction says (the status name is kept for compatibility; it is not a claim about what the model was trained on)'      # the same words in web/vram_plan_core.js


def model_range_prefix(model_range):
    return 'workflow の検証基準(%df・約 15 秒)超(frames %d):' % (model_range['trained_max_frames'], model_range['frames'])


def model_range_warning(model_range):
    return ('OUTSIDE_MODEL_TRAINED_RANGE: frames %d is above ' + BASIS_TEXT) % (model_range['frames'], model_range['trained_max_frames'])


def budget_suggestions(cal, inputs, plan, guide_for_frames=None, reference_for_size=None):
    """Advice only. Re-plan both axes independently, preserving every other setting."""
    if plan['fit_status'] != NO_FIT or plan['total_vram_mib'] is None or (inputs.get('reference') and not reference_for_size):
        return None
    frames = inputs['frames']
    width, height = inputs['width'], inputs['height']
    sc = cal['resolution']['scale']
    grid = cal['resolution']['frames']
    scale = normalize_scale(cal, inputs['resolution_scale'])
    current = round(100 * scale)

    def shorter():
        for f in range(frames - grid['step'], grid['min'] - 1, -grid['step']):
            trial = dict(inputs, frames=f)
            if inputs.get('audio_guide') is not None:
                if guide_for_frames is None:
                    return
                try:
                    trial['audio_guide'] = guide_for_frames(f)
                except ValueError:  # e.g. the anchor is outside this shorter duration
                    continue
            yield trial

    def smaller():
        seen = {(width, height)}
        step = round(100 * sc['step'])
        for cents in range(min(current - step, round(100 * sc['max'])), round(100 * sc['min']) - 1, -step):
            size = nearest_dimensions(cal, inputs['aspect_ratio'], cents / 100, inputs['portrait_mode'])
            if size in seen or size[0] > width or size[1] > height:
                continue
            seen.add(size)
            yield dict(inputs, width=size[0], height=size[1], resolution_scale=cents / 100)

    def choose(trials):
        closest = None
        for trial in trials:
            if trial.get('reference'):
                trial['reference'] = reference_for_size(trial['width'], trial['height'], trial['frames'])
            p = build_plan(trial, cal)
            peak = p['workflow_peak_mib']
            if not p['selected'] or peak is None or not p['safety_judgement_complete'] or p['fit_status'] in BLOCKING_STATUSES:
                continue
            left = p['budget_mib'] - p['estimation_margin_mib'] - peak
            if left < 0:
                continue
            item = {k: trial[k] for k in ('width', 'height', 'frames', 'resolution_scale')}
            item.update(peak_mib=peak, remaining_mib=left)
            if left >= 1024:
                return item
            if closest is None:
                closest = item
        return closest

    return {'keep_resolution': choose(shorter()), 'keep_duration': choose(smaller())}

def build_plan(inputs, cal=None, restrict=None):
    '''The plan of one run (a dict made of JSON values). inputs: see normalize_inputs; total_vram_mib None = not known, the plan is then not evaluated against the GPU (INCOMPLETE).
    restrict: optional constraints for callers that fix candidate settings. The planner node leaves these unset.'''
    cal = cal or load_calibration()
    n = normalize_inputs(inputs, cal)
    disabled = inputs.get('disabled_spark_paths', ())
    if disabled:
        if n['backend'] != 'Spark' or not isinstance(disabled, (list, tuple)) or any(k not in ('rows_gpu','host') for k in disabled):
            raise ValueError('Invalid Spark path exclusion')
        n['disabled_spark_paths'] = sorted(set(disabled))
    margin = cal['estimation_margin_mib']
    baseline = cal['process_baseline']['outside_torch_mib']
    lay = layout_rows(cal, n['width'], n['height'], n['frames'], n['first_frame'], n['last_frame'], n['prompt_chars'], n['text_tokens'], n['text_tokens_source'])
    if n['reference']:
        lay = with_references(cal, lay, n['reference'])
    if n['audio_guide']:
        lay = with_audio_guide(cal, lay, n['audio_guide']['rows'])
    signature_layout = lay  # Runtime observations are excluded from the request signature.
    if n['layout_actual']:
        lay = apply_actual_layout(lay, n['layout_actual'], cal)
    total = n['total_vram_mib']
    hard_limits = hard_limit_reasons_of(cal, lay, n['hard_limit_reasons'])        # the only token-related stop that is not the VRAM budget
    rows_outside = lay['layout_rows_for_coverage'] > cal['outside_calibration']['coverage_structural_rows_max']
    limit = audio_input_limit(n['audio_guide'])
    too_long = bool(limit) and limit['status'] == 'over'                              # the audio guide file is longer than 30 s: blocks before anything is planned to run
    candidates = [_candidate(cal, n, lay, baseline, c) for c in _restricted(cal, n['route'], restrict)]
    phase_outside = any(c['extrapolated_phases'] for c in candidates)
    outside = rows_outside or phase_outside                                              # a layout above the rows ever run, or a phase above its measured range
    # Keep legacy policy keys for older configurations and diagnostic records.
    phase_policy = cal['outside_phase_policy'][n['planner_context']]
    # Coverage is descriptive. The budget uses the predicted peak even when a phase is extrapolated.
    blocked_outside = False
    warnings = []
    selected = None
    # Prefer eligible candidates in route order, then fall back to any fitting estimate.
    groups_fixed = bool(restrict) and restrict.get('groups') is not None
    if too_long or hard_limits or blocked_outside:
        selected = None
    elif total is not None:
        selected = next((c for c in candidates if c['fits'] and (c['auto_selectable'] or groups_fixed)), None)       # first eligible fit in configured order
        if selected is None:      # no measured candidate fits: one that fits by its prediction is taken (PROVISIONAL_UNMEASURED), not a NO_FIT
            selected = next((c for c in candidates if c['fits']), None)
    elif n['route'] == ROUTE_ALL_KITCHEN:
        selected = candidates[0]
    no_fit = total is not None and not too_long and not hard_limits and not blocked_outside and selected is None and not any(c['fits'] is None for c in candidates)  # An unknown cost cannot establish a budget failure.
    # Report the selected route or the smallest shortfall, breaking ties in speed order.
    if selected is not None:
        shown = selected
    elif total is not None:
        pool = [c for c in candidates if c['auto_selectable']] or candidates          # nothing taken: the auto-selectable candidate that falls short least (all of them when none is)
        shown = min(pool, key=lambda c: (10 ** 9 if c['shortfall_mib'] is None else c['shortfall_mib'], c['speed_rank']))
        if shown['shortfall_mib'] is None:
            shown = candidates[0]
    else:
        shown = candidates[0]
    incomplete = []
    if total is None:
        incomplete.append('the total VRAM is not known (CUDA is not initialized and NVML could not be read, or /system_stats could not be read): the plan is not evaluated against the GPU')
    uncal = [name for name, p in shown['phases'].items() if p['status'] == UNCALIBRATED]
    for name in uncal:
        if shown['phases'][name].get('no_formula'):      # say which decode has no formula
            ref = shown['phases'][name]['reference_stream_mib']
            incomplete.append('%s has no prediction: %s (the H3StreamDecodeSave line, %s, is a reference only, not this decode; the peak is the largest prediction of the computed phases, not a proven lower bound)'
                              % (name, shown['phases'][name]['no_formula_reason'], 'no value' if ref is None else '%d MiB' % ref))
    if uncal:
        incomplete.append('the safety judgement of the whole run is not complete: uncalibrated phases without a prediction: %s' % ', '.join(uncal))
    prov = [name for name, p in shown['phases'].items() if p['status'] in (PROVISIONAL, OUTSIDE_PHASE_CALIBRATION, PHASE_PROVISIONAL_UNMEASURED)]
    extrapolated = sorted(shown['extrapolated_phases'], key=list(shown['phases']).index)
    model_range = model_range_of(cal, n['frames'])
    block_reason = None
    if too_long:
        status = AUDIO_GUIDE_TOO_LONG
        block_reason = _audio_guide_mod().input_limit_text(limit)
    elif hard_limits:
        status = HARD_LIMIT
        block_reason = 'HARD_LIMIT: %s' % '; '.join(hard_limits)
    elif blocked_outside:
        status = OUTSIDE_CALIBRATION
        block_reason = outside_calibration_reason(cal, lay['layout_rows_for_coverage'], rows_outside, shown['extrapolated_phases'] if phase_policy == 'block' else {})
    elif no_fit:
        status = NO_FIT
        block_reason = 'no candidate of route %s fits the total VRAM of %d MiB (margin %d MiB + user headroom %d MiB): %s' % (
            ('Spark (%s)' % shown['spark_estimate']['basis'] if n['backend'] == 'Spark' else 'Kitchen (%s)' % shown['kitchen_estimate']['basis']), total, margin, n['user_headroom_mib'], shown['reason'] or 'no reason recorded')
        if shown['shortfall_mib']:
            block_reason += ' (short by %d MiB in phase %s)' % (shown['shortfall_mib'], shown['blocking_phase'])
        split = shown.get('shortfall_split')
        if split:      # what is short by measurement-based phases, and what only by the uncalibrated estimate
            c, e = split['calibrated'], split['estimate']
            agv = shown.get('audio_guide_vram') or {}
            kind = ('a prediction measured on one machine only, not guaranteed%s' % (
                {'inside': ', between the measured lengths', 'below': ', below the measured 1 s', 'above': ', EXTRAPOLATED above the measured 120 s'}.get(agv.get('prediction_range'), '')
                + ('' if (agv.get('support') or {}).get('status') != 'outside' else '; the audio is outside the supported 15 s')))
            block_reason += ('; the calibrated phases %s; the uncalibrated prediction (%s: %s) %s' % (
                'are short by %d MiB (%s)' % (c['shortfall_mib'], c['phase']) if c['phase'] else 'fit',
                ', '.join(split['estimated_phases']), kind,
                'is short by %d MiB - ONLY the uncalibrated prediction is short, no calibrated phase is (no setting lifts this; the prediction counts the whole encoded audio, '
                'also the part that does not go into the video)' % e['shortfall_mib'] if e['phase'] and not c['phase'] else ('is short by %d MiB' % e['shortfall_mib'] if e['phase'] else 'fits')))
        held_back = [c for c in candidates if c['fits'] and not c['auto_selectable']]
        if held_back:
            block_reason += ('; fits but is not auto-selectable (not measured for it): %s'
                             % '; '.join('%s (%s)' % (c['id'], c['unmeasured_reason']) for c in held_back))
    elif incomplete:
        status = INCOMPLETE
    elif outside:
        status = PROVISIONAL_EXTRAPOLATED         # report coverage independently of the budget verdict
    elif shown['unmeasured_phases'] or n['reference']:
        status = PROVISIONAL_UNMEASURED
    elif shown['clamped_phases']:
        status = PROVISIONAL_CLAMPED
    elif n['audio_guide']:
        status = PROVISIONAL_AUDIO_GUIDE
    else:
        status = FIT
    if block_reason is not None and model_range['status'] == MODEL_OUTSIDE:
        block_reason = '%s %s' % (model_range_prefix(model_range), block_reason)
    if model_range['status'] == MODEL_OUTSIDE:
        warnings.append(model_range_warning(model_range))
    if n['reference']:
        from .references import WARNING
        if (_reference_profile(cal, n) and cal.get('ram_phases')
                and cal.get('ram_storage') in ('disk', 'resident', 'auto')):
            warnings.append('Ref2VA の概算は暫定値です。参照元の CPU 入力と、読み込み・整形時の一時領域を考慮します。')
        else:
            warnings.append(WARNING)
        if shown['phases'][TEXT_VISION_KEY]['detail']['w2'] != 'enabled':
            warnings.append('Ref2VA の Qwen メモリ制御ノード（W2）の有効化を確認できません。VRAM予測の精度確認対象外で、実際の使用量と大きくずれる可能性があります。')
    if status == INCOMPLETE:
        warnings.extend(incomplete)
    if outside and n['allow_uncalibrated']:
        warnings.append('OUTSIDE_CALIBRATION: %s; the prediction is an extrapolation' % _outside_text(shown['extrapolated_phases'], lay['layout_rows_for_coverage'], rows_outside, cal))
    elif extrapolated:
        warnings.append('PROVISIONAL_EXTRAPOLATED: %s' % _outside_text(shown['extrapolated_phases'], lay['layout_rows_for_coverage'], rows_outside, cal))
    if shown['unmeasured_phases']:
        warnings.append('PROVISIONAL_UNMEASURED: %s (the value of the current formula is used; %s)' % (
            '; '.join('%s: %s' % (name, reason) for name, reason in shown['unmeasured_phases'].items()),
            'the candidate %s was taken because head_groups is fixed on the widget' % shown['id'] if selected is not None else 'it is not taken automatically'))
    if shown['clamped_phases']:
        warnings.append('PROVISIONAL_CLAMPED: below the measured range, evaluated at its minimum (the formulas rise with their variables; not checked): %s' % '; '.join(
            '%s: %s' % (name, ', '.join('%s %s -> %s' % (c['variable'], c['requested'], c['evaluated_at']) for c in items)) for name, items in shown['clamped_phases'].items()))
    if n['audio_guide']:
        g = n['audio_guide']
        agv = shown.get('audio_guide_vram') or {}
        warnings.append('PROVISIONAL_AUDIO_GUIDE: the audio guide adds %d cond_audio rows (counted in every formula and check; not in the structural rows of the coverage); the phase %s is the '
                        'audio encode prediction (%s MiB; measured on one machine, not a guaranteed value)%s'
                        % (g['rows'], AUDIO_GUIDE_PHASE, shown['phases'].get(AUDIO_GUIDE_PHASE, {}).get('peak_mib'),
                           '; ComfyUI cuts %.2f s of it (longer than the time left after the start frame)' % g['seconds_cut'] if g.get('cut_to_video') else ''))
        sup = agv.get('support') or {}
        if sup.get('status') == 'outside' and not too_long:
            # 15 s < encoded AUDIO, input file <= 30 s: not blocked for its length alone (the VRAM checks still apply and can stop it). It is about the
            # audio input only: the video length is judged on its own by the frames (OUTSIDE_MODEL_TRAINED_RANGE above 362), whatever the audio is.
            warnings.append('AUDIO_GUIDE_OUTSIDE_SUPPORT: the AUDIO guide encodes %.2f s, longer than the supported %.0f s of audio (judged on the ENCODED length; the 30 s cap is judged on the input file): '
                            'it is not blocked for its length (the run can still stop for another reason, such as the VRAM budget or the free VRAM checks); the WHOLE audio is encoded, %s, '
                            'and the VRAM prediction counts all of it (%s, not guaranteed). '
                            'This is about the audio input, not the video: the video length is judged on its own by the frames (%s)'
                            % (sup['encoded_seconds'], sup['max_seconds'],
                               'also the %.2f s that do not go into the video' % g['seconds_cut'] if g.get('cut_to_video') else 'all of it goes into the video',
                               'an EXTRAPOLATION above the measured 120 s' if agv.get('prediction_range') == 'above' else 'a prediction outside the supported audio length',
                               '%d frames, within the %d frames this workflow treats as about 15 s' % (model_range['frames'], model_range['trained_max_frames']) if model_range['status'] != MODEL_OUTSIDE
                               else '%d frames, above the %d frames this workflow treats as about 15 s: OUTSIDE_MODEL_TRAINED_RANGE, a separate warning'
                               % (model_range['frames'], model_range['trained_max_frames'])))
        if lay.get('structural_rows_with_audio_guide', 0) > cal['outside_calibration']['coverage_structural_rows_max']:
            warnings.append('AUDIO_GUIDE_LAYOUT_UNMEASURED: the structural rows %d (video / frames) are inside the measured %d, but with the %d guide rows the layout has %d - %d more than any '
                            'layout measured; the phases are evaluated at the real rows (an extrapolation of %d rows), not shown as verified'
                            % (lay['layout_rows_for_coverage'], cal['outside_calibration']['coverage_structural_rows_max'], lay['cond_audio_rows'], lay['structural_rows_with_audio_guide'],
                               lay['structural_rows_with_audio_guide'] - cal['outside_calibration']['coverage_structural_rows_max'],
                               lay['structural_rows_with_audio_guide'] - cal['outside_calibration']['coverage_structural_rows_max']))
    if n['prompt_chars_source'].startswith('default') and n['text_tokens'] is None:
        warnings.append('the prompt length is the default of %d characters (%s)' % (n['prompt_chars'], n['prompt_chars_source']))
    sampling = sampling_record(n['sampling_profile'], lay, n['normal_steps'], n['normal_sampler'])
    if n['sampling_profile'] == SAMPLING_NORMAL:
        warnings.append('Normal sampling: the step count is not a multiplier in the peak-VRAM formula; this sampler/step combination has not been individually peak-calibrated')
    peak = shown['workflow_peak_mib']
    remaining = None if (peak is None or total is None) else total - peak
    external = None
    plan = {
        'schema': SCHEMA, 'signature': signature_of(n, cal, signature_layout), 'calibration_id': cal['calibration_id'],
        'inputs': dict({k: n[k] for k in PLAN_INPUT_FIELDS}, **({'audio_guide': n['audio_guide']} if n['audio_guide'] else {})),
        'route': n['route'], 'vram_profile': n['vram_profile'], 'total_vram_mib': total, 'total_vram_source': n['total_vram_source'],
        'user_headroom_mib': n['user_headroom_mib'], 'user_headroom_input_ignored': n['user_headroom_input_ignored'], 'estimation_margin_mib': margin,
        'budget_mib': None if total is None else total - n['user_headroom_mib'],
        'layout': lay, 'tokens': tokens_record(lay), 'hard_limit': {'reasons': hard_limits, 'limits': {k: cal['hard_limits'][k] for k in ('max_conditioning_tokens', 'max_text_tokens')}},
        'text_vision_formula': shown['phases'][TEXT_VISION_KEY]['formula_id'], 'text_vision_boundary': dict(n['text_vision_boundary']),
        'assumptions': ['final layer: pinned (the node default); its self test is for the video rows of the request', 'release_cache on',
                        'process outside torch at step 1: %d MiB (provisional, from the 15 runs of 2026-11-19)' % baseline,
                        'the selection is made against the physical total VRAM less the user headroom; the free VRAM of the moment is not an input'] + (
                            ['the self test runs before the text encode (H3FinalLayerPreGate): phase %s starts from the process baseline of the planner' % PREGATE_PHASE] if n['final_layer_pregate'] else []),
        'candidates': candidates,
        'selected': None if selected is None else {k: selected[k] for k in ('id', 'route', 'groups', 'nocopy', 'kitchen_head_groups', 'speed_rank')},
        'shown_candidate': shown['id'], 'display_status': shown['display_status'], 'extrapolated_phases': extrapolated,
        'phases': {name: {'status': p['status'], 'peak_mib': p['peak_mib']} for name, p in shown['phases'].items()},
        'formulas': formula_record(cal, n, lay, shown, candidates),
        'workflow_peak_mib': peak, 'workflow_peak_is_lower_bound': bool(uncal), 'safety_judgement_complete': not uncal,
        'outside_calibration': outside, 'allow_uncalibrated': n['allow_uncalibrated'], 'allow_without_live_check': n['allow_without_live_check'],
        'extrapolated_detail': shown['extrapolated_phases'], 'clamped_phases': shown['clamped_phases'], 'unmeasured_phases': shown['unmeasured_phases'], 'model_range': model_range, 'outside_phase_policy': phase_policy, 'planner_context': n['planner_context'],
        'process_baseline_mib': baseline, 'process_dedicated_at_preflight_mib': None,
        'predicted_generation_growth_mib': None if peak is None else peak - baseline,
        'predicted_remaining_before_external_mib': remaining, 'external_estimate_mib': external,
        'predicted_effective_remaining_mib': remaining, 'predicted_remaining_mib': remaining,
        'fit_status': status, 'block_reason': block_reason, 'incomplete_reasons': incomplete, 'provisional_phases': prov, 'warnings': warnings,
        'sampling_profile': n['sampling_profile'], 'expected_steps': sampling['steps'], 'sampling': sampling,
        'backend': n['backend'], 'spectrum_enabled': n['spectrum_enabled'],
        'spectrum_history_slots': n['spectrum_history_slots'], 'spectrum_history_note': n['spectrum_history_note'],
        'spark_estimate': shown.get('spark_estimate'),
        'ram_estimate': ram_estimate(cal, lay['rows_estimate'], shown, n['ram_history_slots']),
    }
    if n['reference']:
        plan['inputs']['reference'] = n['reference']
        plan['reference_calibrated'] = False
        plan['phases'][TEXT_VISION_KEY].update({k: shown['phases'][TEXT_VISION_KEY][k] for k in ('detail', 'formula_id')})
        cpu = n['reference'].get('cpu_inputs')
        if cpu:
            ram = plan['ram_estimate']
            ram['reference_input_mib'] = (cpu['unique_bytes'] + 1048575) // 1048576
            ram['working_set_mib'] += ram['reference_input_mib']
            kc = cal['ram_estimate'].get('kitchen')
            if kc and n['backend'] == 'Kitchen':
                # Unique CPU input storage was counted in WS only. The
                # additional Ref2VA allowance is empirical, not a live tensor.
                delta = 0
                size = cpu.get('checkpoint_bytes')
                if type(size) is int and size > 0:
                    size_mib = (size + MIB - 1) // MIB
                    if kc['min_observed_checkpoint_mib'] <= size_mib <= kc['reference_checkpoint_mib']:
                        delta = size_mib - kc['reference_checkpoint_mib']
                overhead = kc['reference_overhead_mib']
                ram.update(reference_overhead_mib=overhead, checkpoint_delta_mib=delta)
                ram['working_set_mib'] += overhead + delta
                if ram['private_mib'] is not None:
                    ram['private_mib'] += ram['reference_input_mib'] + overhead + delta
            wc = cal.get('stream_reference_ram')
            if (wc and n['backend'] == 'Spark' and ram['mode'] in wc['private_extra_mib']
                    and (n['reference'].get('buffers') or {}).get('stream_input_bytes_avoided')):
                ws_delta = math.ceil(wc['ws_base_mib'] + wc['ws_per_token_squared_bytes']
                                     * lay['total_conditioning_tokens'] ** 2 / MIB)
                private_delta = wc['private_extra_mib'][ram['mode']]
                ram['working_set_mib'] += ws_delta
                if ram['private_mib'] is not None:
                    ram['private_mib'] += private_delta
                ram.update(stream_ws_mib=ws_delta, stream_private_mib=private_delta,
                           stream_calibration=wc['version'])
        plan['tokens'].update({k: lay[k] for k in ('reference_images', 'reference_videos', 'vision_blocks',
                                                 'vision_patch_tokens', 'ref_label_and_wrapper_tokens')})
    _ram_phases(cal, n, lay, shown, plan['ram_estimate'])
    if n['sampling_profile'] == SAMPLING_NORMAL:
        plan['inputs'].update({'normal_steps': n['normal_steps'], 'normal_sampler': n['normal_sampler']})
        plan['expected_sampler'] = sampling['sampler']
    if n.get('disabled_spark_paths'):
        plan['inputs']['disabled_spark_paths'] = list(n['disabled_spark_paths'])
    if shown.get('kitchen_estimate'):
        plan['kitchen_estimate'] = shown['kitchen_estimate']
        if plan.get('selected'):
            plan['selected']['kitchen_path'] = shown['kitchen_estimate']['active']
    if plan.get('spark_estimate') and plan.get('selected'):
        plan['selected']['spark_path'] = plan['spark_estimate']['active']
    if n['video_decode']['kind'] != 'stream':
        plan['inputs']['video_decode'] = dict(n['video_decode'])      # only when not the stream decode (rebuild() reads it)
    if n['use_user_headroom'] is not True:
        plan['inputs']['use_user_headroom'] = n['use_user_headroom']      # only when off (False) or a request without the switch (None); rebuild() reads it
    if shown.get('audio_guide_vram'):
        plan['audio_guide_vram'] = shown['audio_guide_vram']      # display only
    if limit:
        plan['audio_guide_input_limit'] = dict(limit)             # only with a guide
    return plan


def formula_record(cal, n, lay, shown, candidates):
    '''What formulas the plan used: the formula id of every phase of the shown candidate, the calibration id (= the formula version), S_cal of the check before step 1,
    the order of the decodes and the audio rule, the frame term of the video phase, and per candidate whether it may be taken automatically (and why not).'''
    s_cal = check_baseline_detail(cal, STAGE_STEP1, lay['rows_estimate'], lay['layout_rows_for_coverage'])
    video = shown['phases']['video_decode_save']
    audio = shown['phases']['audio_decode']
    return {'formula_version': cal['calibration_id'], 'route': n['route'],
            'phase_formulas': {name: p.get('formula_id') for name, p in shown['phases'].items() if p.get('formula_id') is not None},
            's_cal_step1': {'mib': round(s_cal['mib'], 1), 'source': s_cal['source'], 'cap_mib': s_cal['cap_mib'], 'cap_applied': s_cal['cap_applied']},
            'audio_order': dict(n['audio_order']), 'audio_rule': audio.get('audio_rule'), 'audio_line_mib': audio.get('audio_line_mib'),
            'text_vision': {'formula': shown['phases'][TEXT_VISION_KEY]['formula_id'], 'boundary': dict(n['text_vision_boundary'])},
            'video_frame_term': {'frame_coef': cal['phase_models']['video_decode_save']['frame_coef'], 'frame_knee': cal['phase_models']['video_decode_save']['frame_knee'],
                                 'applied_mib': video.get('frame_term_mib'), 'frames': n['frames']},
            'candidates': {c['id']: {'auto_selectable': c['auto_selectable'], 'unmeasured_reason': c['unmeasured_reason']} for c in candidates}}


def rebuild(plan, total_vram_mib, cal=None, restrict=None):
    '''The plan again from the inputs it records, with the total VRAM of the run (None: not known). Used by the sampling backend at run time: the signature must equal the plan's.'''
    inputs = dict(plan['inputs'])
    inputs['user_headroom_mib'] = inputs.pop('user_headroom_input_mib')
    inputs.pop('user_headroom_input_ignored', None)
    inputs['use_user_headroom'] = plan['inputs'].get('use_user_headroom', True)      # True / False / None (the rule of a request without the switch)
    inputs['total_vram_mib'] = total_vram_mib
    observed = (plan.get('ram_estimate') or {}).get('frame_input_bytes')
    if type(observed) is int and observed > 0:
        cal = dict(cal if cal is not None else load_calibration(), frame_input_bytes=observed)
    return build_plan(inputs, cal, restrict)


LEVEL_FIT, LEVEL_WARNING, LEVEL_BLOCK = 'FIT', 'WARNING', 'BLOCK'


def result_level(plan, check=None):
    '''Map plan status, the workflow frame benchmark and the live memory check to a display level.'''
    verdict = (check or {}).get('verdict')
    if plan['fit_status'] in BLOCKING_STATUSES or verdict in ('stop', 'nvml_unavailable_stop'):
        return LEVEL_BLOCK
    if (plan['fit_status'] in (PROVISIONAL_EXTRAPOLATED, PROVISIONAL_UNMEASURED, PROVISIONAL_CLAMPED, PROVISIONAL_AUDIO_GUIDE, INCOMPLETE) or (plan.get('model_range') or {}).get('status') == MODEL_OUTSIDE
            or verdict in ('warn', 'nvml_unavailable_warn')):
        return LEVEL_WARNING
    return LEVEL_FIT


# --- the check just before a run: the selected configuration's prediction against the free VRAM of that moment. It never selects again.
#
# NVML reports free memory after current allocations. Convert each predicted
# process peak to additional demand by subtracting the calibrated starting
# footprint (S_cal) for this stage. Cached blocks may be too small to reuse,
# so subtracting all current allocations could underestimate demand.
#
# When current use exceeds S_cal, reusable blocks can make the check conservative.
# Below S_cal, demand can be understated by the difference. Free memory may
# change again before allocation. Apply the estimation margin only in pre_run_rule.

# the PreGate phase is in the planner stage only (it has run before step 1 is reached); a plan without a PreGate has no such phase and the name is not looked at
PRE_RUN_ALL_PHASES = ('spark_probe', 'text_vision_encode', 'keyframe_vae_encode', 'step1', 'step2_n', 'final_layer_self_test', PREGATE_PHASE, AUDIO_GUIDE_PHASE, 'video_decode_save', 'audio_decode')
PRE_RUN_FROM_STEP1 = ('step1', 'step2_n', 'final_layer_self_test', 'video_decode_save', 'audio_decode')
STAGE_PLANNER, STAGE_STEP1 = 'planner_node', 'step1'
STAGE_PHASES = {STAGE_PLANNER: PRE_RUN_ALL_PHASES, STAGE_STEP1: PRE_RUN_FROM_STEP1}
PRE_RUN_OK, PRE_RUN_WARN, PRE_RUN_STOP, PRE_RUN_SKIPPED = 'ok', 'warn', 'stop', 'skipped'
PRE_RUN_UNAVAILABLE_STOP, PRE_RUN_UNAVAILABLE_WARN = 'nvml_unavailable_stop', 'nvml_unavailable_warn'
# the reason of a verdict, the same names for the video phases and the audio guide encode
PRE_RUN_REASON_SHORT, PRE_RUN_REASON_MARGIN, PRE_RUN_REASON_HEADROOM = 'prediction_does_not_fit', 'margin', 'headroom'
PRE_RUN_RULE_ID = 'shared-pre-run-rule'


def pre_run_additional_mib(peak_mib, s_cal_mib):
    '''what a phase still needs from the moment of a check, in whole MiB: max(0, its predicted peak - S_cal), rounded UP (the need is never rounded down). No margin in it.'''
    return int(math.ceil(max(0.0, float(peak_mib) - float(s_cal_mib))))


def pre_run_rule(free_mib, additional_mib, margin_mib, headroom_mib):
    '''Classify live VRAM at planning, audio encoding and step 1.

    Callers round free MiB down and additional demand up. Stop only when the
    demand exceeds free memory. Warn if the remaining space cannot cover the
    estimation margin and then the requested headroom. Count the margin once.
    '''
    free_mib, additional_mib, margin_mib, headroom_mib = int(free_mib), int(additional_mib), int(margin_mib), int(headroom_mib)
    after_prediction = free_mib - additional_mib
    after_margin = after_prediction - margin_mib
    if after_prediction < 0:
        verdict, reason = PRE_RUN_STOP, PRE_RUN_REASON_SHORT
    elif after_margin < 0:
        verdict, reason = PRE_RUN_WARN, PRE_RUN_REASON_MARGIN
    elif after_margin < headroom_mib:
        verdict, reason = PRE_RUN_WARN, PRE_RUN_REASON_HEADROOM
    else:
        verdict, reason = PRE_RUN_OK, None
    return {'rule': PRE_RUN_RULE_ID, 'verdict': verdict, 'verdict_reason': reason, 'free_mib': free_mib, 'additional_mib': additional_mib, 'after_prediction_mib': after_prediction,
            'margin_mib': margin_mib, 'after_margin_mib': after_margin, 'headroom_mib': headroom_mib,
            'shortfall_mib': -after_prediction if after_prediction < 0 else 0, 'margin_shortfall_mib': -after_margin if after_prediction >= 0 and after_margin < 0 else 0}


# the order of the verdicts when several phases are judged by one check: the worst wins (stop > warn into the margin > warn into the headroom > ok)
_PRE_RUN_RANK = {(PRE_RUN_OK, None): 0, (PRE_RUN_WARN, PRE_RUN_REASON_HEADROOM): 1, (PRE_RUN_WARN, PRE_RUN_REASON_MARGIN): 2, (PRE_RUN_STOP, PRE_RUN_REASON_SHORT): 3}


def pre_run_rank(rule):
    return _PRE_RUN_RANK[(rule['verdict'], rule['verdict_reason'])]


def check_baseline_detail(cal, stage, rows, structural_rows):
    '''Return the calibrated process footprint at the start of this stage.

    The planner uses a constant. At step 1, structural rows select the valid
    range and total rows determine the capped estimate within that range.
    Use the measured fallback outside that range.
    '''
    b = cal['check_baseline']
    if stage == STAGE_PLANNER:
        return {'mib': float(b['pre_node6_mib']), 'source': 'pre_node6_mib (the baseline value at conditioning start across 17 calibration runs)', 'cap_mib': None, 'cap_applied': False}
    line = b['step1_start_lower']
    low, high = line['coverage_structural_rows']['rows']
    if low <= structural_rows <= high:
        value = line['intercept_mib'] + line['rows_coef'] * rows
        cap = line.get('cap_mib')
        if cap is not None and value > cap:
            return {'mib': float(cap), 'source': 'the lower line capped at %d MiB (structural rows %d is inside %d-%d; the line at %d rows gives %.1f)' % (cap, structural_rows, low, high, rows, value), 'cap_mib': cap, 'cap_applied': True}
        return {'mib': value, 'source': 'the lower line (structural rows %d is inside %d-%d%s; at %d rows)' % (structural_rows, low, high, '' if cap is None else '; below the cap of %d MiB' % cap, rows), 'cap_mib': cap, 'cap_applied': False}
    return {'mib': float(line['outside_range_mib']), 'source': 'outside_range_mib (structural rows %d is outside %d-%d: the line is not extrapolated)' % (structural_rows, low, high), 'cap_mib': line.get('cap_mib'), 'cap_applied': False}


def check_baseline_mib(cal, stage, rows, structural_rows):
    '''(S_cal of the pre-run check at ``stage`` in MiB, where it comes from); see check_baseline_detail.'''
    d = check_baseline_detail(cal, stage, rows, structural_rows)
    return d['mib'], d['source']


def pre_run_target_peak(plan, phases):
    '''(the largest predicted peak among ``phases`` of the plan's shown (= selected) candidate, its phase), or (None, None) when none of them has a value.'''
    best = (None, None)
    for name in phases:
        peak = (plan.get('phases') or {}).get(name, {}).get('peak_mib')
        if peak is not None and (best[0] is None or peak > best[0]):
            best = (peak, name)
    return best


def pre_run_skipped(stage, reason):
    return {'when': stage, 'verdict': PRE_RUN_SKIPPED, 'verdict_reason': None, 'reason': reason, 'nvml_free_mib': None, 'nvml_total_mib': None, 'process_now_mib': None, 's_cal_mib': None,
            's_cal_source': None, 'additional_mib': None, 'after_prediction_mib': None, 'after_margin_mib': None, 'headroom_mib': None, 'estimation_margin_mib': None,
            'target_phase': None, 'target_peak_mib': None}


def nvml_unavailable_decision(plan, stage, error, cal=None):
    '''What the check does when NVML cannot be read: by the profile (vram_calibration.json, pre_run_check.nvml_unavailable_policy: interactive and custom stop, dedicated warns), and the
    planner's allow_without_live_check turns a stop into a warning. Returns the record (verdict nvml_unavailable_stop | nvml_unavailable_warn).'''
    cal = cal or load_calibration()
    policy = cal['pre_run_check']['nvml_unavailable_policy'][plan['vram_profile']]
    allowed = bool((plan.get('inputs') or {}).get('allow_without_live_check') or plan.get('allow_without_live_check'))
    stop = policy == 'stop' and not allowed
    record = pre_run_skipped(stage, 'NVML could not be read (%s)' % error)
    record.update({'verdict': PRE_RUN_UNAVAILABLE_STOP if stop else PRE_RUN_UNAVAILABLE_WARN, 'policy': policy, 'allow_without_live_check': allowed,
                   'headroom_mib': int(plan['user_headroom_mib']), 'estimation_margin_mib': int(cal['estimation_margin_mib'])})
    return record


def pre_run_check(plan, stage, nvml_free_mib, nvml_total_mib, process_now_mib, cal=None):
    '''The second stage of the judgement, for the phases of ``stage`` of the selected candidate (see the comment above). every phase with a prediction is judged by
    pre_run_rule with the S_cal of ``stage`` and the worst verdict wins; the top-level numbers are those of the phase that decides (the largest additional, the same phase as the
    largest peak since the S_cal is one per stage). With an audio guide its encode keeps its own sub-record (audio_guide_encode) as well. The configuration is never changed.
    Pure. nvml_total_mib and nvml_free_mib come from the same read of the same device.'''
    cal = cal or load_calibration()
    margin = int(cal['estimation_margin_mib'])
    headroom = int(plan['user_headroom_mib'])
    agv = plan.get('audio_guide_vram')
    judge_audio = bool(agv) and AUDIO_GUIDE_PHASE in STAGE_PHASES[stage]
    peaks = []
    for name in STAGE_PHASES[stage]:
        if judge_audio and name == AUDIO_GUIDE_PHASE:
            peaks.append((name, int(agv['prediction_mib'])))      # the audio encode prediction (the same number as the phase's peak)
            continue
        peak = (plan.get('phases') or {}).get(name, {}).get('peak_mib')
        if peak is not None:
            peaks.append((name, int(peak)))
    if not peaks:
        return pre_run_skipped(stage, 'the plan has no predicted peak for the phases of this check')
    rows = int(plan['layout']['rows_estimate'])
    structural_rows = int(plan['layout']['layout_rows_for_coverage'])
    baseline = check_baseline_detail(cal, stage, rows, structural_rows)
    s_cal, s_cal_source = baseline['mib'], baseline['source']
    judged = []
    for name, peak in peaks:
        rule = pre_run_rule(nvml_free_mib, pre_run_additional_mib(peak, s_cal), margin, headroom)
        judged.append((pre_run_rank(rule), rule['additional_mib'], name, peak, rule))
    # the worst verdict; among equals the largest additional (the phase that is closest to not fitting), then the order of the phases
    _, _, phase, peak, decide = max(judged, key=lambda j: (j[0], j[1], -[n for n, _ in peaks].index(j[2])))
    extra = {}
    if judge_audio:
        # the audio guide encode's own part, with the same S_cal, margin and rule as the video phases. Deducted from the prediction: S_cal, the process
        # use at this point in the calibration runs - not the process use now (the free VRAM already excludes it) and not reserved - allocated (a cached segment is reusable
        # only by a block that fits it). H3 Audio Guide checks again right before the encode, from the state of that moment (the same rule, its own S_cal).
        a = [j[4] for j in judged if j[2] == AUDIO_GUIDE_PHASE][0]
        extra['audio_guide_encode'] = dict(a, **{'prediction_mib': int(agv['prediction_mib']), 's_cal_mib': round(s_cal, 1), 's_cal_source': s_cal_source, 'is_prediction': True,
                                                'support': (agv.get('support') or {}).get('status'), 'prediction_range': agv.get('prediction_range')})
        video = [j for j in judged if j[2] != AUDIO_GUIDE_PHASE]
        if video:
            v = max(video, key=lambda j: (j[0], j[1]))
            extra['video_phases'] = dict(v[4], target_phase=v[2], target_peak_mib=v[3])
        extra['verdict_from'] = phase
    phase_verdicts = {name: {'peak_mib': pk, 'additional_mib': r['additional_mib'], 'verdict': r['verdict'], 'verdict_reason': r['verdict_reason']} for _, _, name, pk, r in judged}
    return dict(extra, **{'when': stage, 'rule': PRE_RUN_RULE_ID, 'verdict': decide['verdict'], 'verdict_reason': decide['verdict_reason'], 'reason': None,
            'nvml_free_mib': int(nvml_free_mib), 'nvml_total_mib': None if nvml_total_mib is None else int(nvml_total_mib),
            'process_now_mib': None if process_now_mib is None else int(process_now_mib), 'process_now_use': 'recorded only: not in the verdict',
            's_cal_mib': round(s_cal, 1), 's_cal_source': s_cal_source, 's_cal_cap_mib': baseline['cap_mib'], 's_cal_cap_applied': baseline['cap_applied'],
            'additional_mib': decide['additional_mib'], 'after_prediction_mib': decide['after_prediction_mib'], 'after_margin_mib': decide['after_margin_mib'],
            'shortfall_mib': decide['shortfall_mib'], 'margin_shortfall_mib': decide['margin_shortfall_mib'],
            'headroom_mib': headroom, 'estimation_margin_mib': margin, 'target_phase': phase, 'target_peak_mib': int(peak), 'phase_verdicts': phase_verdicts,
            'rounding': 'NVML free rounded down to MiB; additional = ceil(max(0, peak - S_cal)); integer comparisons'})


def pre_run_text(check):
    '''One sentence for the log and for the stop.'''
    if check['verdict'] == PRE_RUN_SKIPPED:
        return 'pre-run check (%s) skipped: %s' % (check['when'], check['reason'])
    if check['verdict'] in (PRE_RUN_UNAVAILABLE_STOP, PRE_RUN_UNAVAILABLE_WARN):
        base = 'pre-run check (%s): %s; the free VRAM cannot be compared with the prediction' % (check['when'], check['reason'])
        if check['verdict'] == PRE_RUN_UNAVAILABLE_STOP:
            return base + ' (the %s profile stops without it; set allow_without_live_check on the planner to go on without the check)' % ('interactive or custom')
        return base + ' (warning only: %s)' % ('the dedicated profile or allow_without_live_check')
    text = 'pre-run check (%s): decided by %s; %s' % (check['when'], check['target_phase'], pre_run_numbers_text(check, check['target_phase'], check['target_peak_mib'], check['s_cal_mib']))
    ag = check.get('audio_guide_encode')
    if ag:
        if check.get('verdict_from') == AUDIO_GUIDE_PHASE:
            if check['verdict'] == PRE_RUN_STOP:
                text += ' (or use a shorter audio: a different input, the output changes)'
            other = check.get('video_phases')
            if other:
                text += ' | the video phases (the same rule): %s' % pre_run_numbers_text(other, other['target_phase'], other['target_peak_mib'], check['s_cal_mib'])
        else:
            text += ' | the audio guide encode (the same rule): %s' % pre_run_numbers_text(ag, AUDIO_GUIDE_PHASE, ag['prediction_mib'], check['s_cal_mib'])
    if self_test_separate(check):
        text += ' | ' + SELF_TEST_SEPARATE_NOTE % check.get('estimation_margin_mib', 512)
    return text


def self_test_separate(check):
    '''whether a warning of this check is followed by the note on the FinalLayer self test (the check counted a self test phase). Words only (pre_run_text and the node display).'''
    return bool(check) and check.get('verdict') == PRE_RUN_WARN and bool(set(check.get('phase_verdicts') or ()) & {SELF_TEST_PHASE, PREGATE_PHASE})


# The FinalLayer parity check can still stop a run after a live VRAM warning.
SELF_TEST_SEPARATE_NOTE = ('the FinalLayer self test (pinned) is a separate check that this warning does not cover, and it can stop the run: the test of the request\'s own video rows '
                           'has to have run and be equal. A row count already tested in this ComfyUI process uses that record without judging the free VRAM again; otherwise a '
                           'test runs only when its need + the %d MiB estimation margin fit in torch\'s free VRAM above the user headroom (the 9,768-row test always runs). A '
                           'diagnostic size that does not fit is skipped and the run goes on; a test that ran unequal, or a cuBLASLt answer unlike the tested one, is a stop of its own')


def pre_run_verdict_text(rule):
    '''the verdict of pre_run_rule in words (an estimate either way).'''
    if rule['verdict'] == PRE_RUN_STOP:
        return ('STOP: the estimate itself does not fit the free VRAM, short by %d MiB (it would spill into shared memory and run extremely slowly, or fail); the configuration is '
                'not changed, free the GPU and run again' % rule['shortfall_mib'])
    if rule['verdict_reason'] == PRE_RUN_REASON_MARGIN:
        return ('WARNING (estimation margin short): the estimate fits, but the %d MiB estimation margin does not, short by %d MiB: if the run uses more than estimated it can run out '
                'of VRAM (OOM); going on, the configuration is not changed' % (rule['margin_mib'], rule['margin_shortfall_mib']))
    if rule['verdict_reason'] == PRE_RUN_REASON_HEADROOM:
        return ('WARNING (user headroom short): the margin fits, but %d MiB are left after it, below the user headroom of %d MiB (the headroom is eaten into); going on, the '
                'configuration is not changed' % (rule['after_margin_mib'], rule['headroom_mib']))
    return 'ok (%d MiB left after the margin, the user headroom is %d MiB; an estimate, not a guarantee)' % (rule['after_margin_mib'], rule['headroom_mib'])


def pre_run_numbers_text(rule, phase, peak_mib, s_cal_mib):
    '''the numbers of one judged phase, in the order of the rule: free now, the additional estimate (no margin), left after it, the margin, left after it, the headroom, the verdict.'''
    free = rule.get('nvml_free_mib', rule.get('free_mib'))
    margin = rule.get('estimation_margin_mib', rule.get('margin_mib'))
    return ('the predicted peak of %s is %d MiB, the calibration runs held %.1f MiB at this point (S_cal), so %d MiB more are estimated (no margin in it); NVML reports %d MiB free; '
            '%d MiB are left after the estimate, %d MiB after the %d MiB estimation margin; user headroom %d MiB: %s'
            % (phase, peak_mib, s_cal_mib, rule['additional_mib'], free, rule['after_prediction_mib'], rule['after_margin_mib'], margin, rule['headroom_mib'],
               pre_run_verdict_text(dict(rule, margin_mib=margin))))
