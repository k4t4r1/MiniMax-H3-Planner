# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Estimate and apply the optional AUDIO input through MiniMaxH3AddGuide.

An audio guide conditions generation at a target frame. Ref2VA reference
audio uses a separate input type that this node does not accept.

How ComfyUI 0.42.1 takes the audio (comfy_extras/nodes_minimax_h3.py MiniMaxH3AddGuide / _encode_ref_audio, comfy/sd.py VAE.encode, comfy/audio.py resample):
  - the first item of the batch only; resampled to 32 kHz (output length ceil(float32(L x 32000 / sr)), the gcd-reduced rates);
  - mono is repeated to stereo, more than 2 channels keep the first 2;
  - the length is CUT to a multiple of 800 samples (one audio latent frame, 25 ms): floor(L32 / 800) latent frames, the remainder dropped half before, half after;
  - anchored at ``frame_idx`` (a pixel frame of the target video; negative counts from the end): outside the video, or past the end of the audio track, is a ValueError;
  - longer than the time left after frame_idx: CUT to floor(audio_t - 5/3 x resolved_frame_index) latent frames, without a message (the kit records it);
  - in the packed layout one 'cond_audio' segment of 2 rows per latent frame (comfy/ldm/minimax/model.py).

guide_record() repeats this arithmetic without the GPU, so that the planner knows the rows before the run; the sampling backend checks them against the real layout at step 1.'''

import math
import os

import numpy as np

VAE_SAMPLE_RATE = 32000
SAMPLES_PER_LATENT = 800            # hop of the H3 audio VAE: 2 x 4 x 4 x 5 x 5
LATENTS_PER_SECOND = 40
FRAME_RESCALE = 5.0 / 3.0           # comfy.ldm.minimax.model.FRAME_RESCALE: the time-line units per pixel frame (1.0 per audio latent frame)
ROWS_PER_LATENT = 2                 # stereo: 2 rows per latent frame
FPS = 24
GUIDE_TYPE = 'H3_AUDIO_GUIDE'
LOG_PREFIX = '[H3 Sampling Planner]'


class AudioGuideError(ValueError):
    pass


def resampled_length(length, sample_rate):
    '''The length comfy.audio.resample gives to ``length`` samples at ``sample_rate`` when it resamples them to 32 kHz (the same arithmetic, without the convolution).'''
    length, sample_rate = int(length), int(sample_rate)
    if sample_rate == VAE_SAMPLE_RATE:
        return length
    if sample_rate <= 0:
        raise AudioGuideError('the audio guide has the sample rate %d; it must be positive' % sample_rate)
    divisor = math.gcd(sample_rate, VAE_SAMPLE_RATE)
    orig, new = sample_rate // divisor, VAE_SAMPLE_RATE // divisor
    return int(math.ceil(np.float32(new * length / orig)))


def video_shape(frames):
    '''(frame_count, audio_t) of MiniMaxH3ImageToVideo for ``frames`` (snapped up to 17k + 5, as EmptyMiniMaxH3LatentAV / MiniMaxH3ImageToVideo do).'''
    n = max(5, int(frames))
    while n % 17 != 5:
        n += 1
    return n, int(round(n / FPS * LATENTS_PER_SECOND))


def describe_audio(audio):
    '''(samples, sample_rate, channels, batch) of a ComfyUI AUDIO, without touching the values.'''
    if not isinstance(audio, dict) or 'waveform' not in audio or 'sample_rate' not in audio:
        raise AudioGuideError('the audio guide is not a ComfyUI AUDIO (a dict with waveform and sample_rate)')
    shape = tuple(audio['waveform'].shape)
    if len(shape) != 3:
        raise AudioGuideError('the audio guide waveform has the shape %s; ComfyUI AUDIO is [batch, channels, samples]' % (shape,))
    return int(shape[2]), int(audio['sample_rate']), int(shape[1]), int(shape[0])


def guide_record(audio, frame_idx, frames):
    '''What ComfyUI will make of this audio guide in a video of ``frames`` frames (the rows of the 'cond_audio' segment and how the audio is cut), or AudioGuideError for an input
    ComfyUI would refuse (or could not encode). The record goes into the plan (inputs.audio_guide) and the manifest.'''
    samples, sample_rate, channels, batch = describe_audio(audio)
    if batch < 1 or channels < 1:
        raise AudioGuideError('the audio guide has %d item(s) of %d channel(s); it needs at least one channel' % (batch, channels))
    if samples <= 0:
        raise AudioGuideError('the audio guide is empty (0 samples)')
    length32 = resampled_length(samples, sample_rate)
    full = length32 // SAMPLES_PER_LATENT
    if full < 1:
        raise AudioGuideError('the audio guide is %.4f s long, shorter than one audio latent frame (%d samples at 32 kHz = 25 ms); it cannot be encoded' % (samples / sample_rate, SAMPLES_PER_LATENT))
    frame_count, audio_t = video_shape(frames)
    idx = int(frame_idx)
    resolved = idx if idx >= 0 else frame_count + idx
    if resolved < 0 or resolved + 1 > frame_count:
        raise AudioGuideError('audio_guide_frame_idx %d is outside the video\'s %d frames (0 .. %d, or -1 .. -%d from the end)' % (idx, frame_count, frame_count - 1, frame_count))
    max_rt = int(math.floor(audio_t - FRAME_RESCALE * resolved))
    if max_rt < 1:
        raise AudioGuideError('audio_guide_frame_idx %d is past the end of the video\'s audio track' % idx)
    used = min(full, max_rt)
    return {'frame_idx': idx, 'resolved_frame_index': resolved, 'start_seconds': round(resolved / FPS, 4),
            'input_samples': samples, 'input_sample_rate': sample_rate, 'input_channels': channels, 'input_batch': batch,
            'input_seconds': round(samples / sample_rate, 4), 'samples_32k': length32,
            'channels_used': 'mono repeated to stereo' if channels == 1 else ('stereo' if channels == 2 else 'the first 2 of %d channels' % channels),
            'batch_used': 'the first item' if batch == 1 else 'the first of %d items' % batch,
            'latent_frames_full': full, 'latent_frames_room': max_rt, 'latent_frames': used, 'rows': used * ROWS_PER_LATENT,
            'seconds_used': round(used / LATENTS_PER_SECOND, 4), 'cut_to_video': full > max_rt, 'seconds_cut': round((full - used) / LATENTS_PER_SECOND, 4),
            'cut_to_800_samples': length32 - full * SAMPLES_PER_LATENT, 'video_frame_count': frame_count, 'audio_t': audio_t,
            'input_limit': input_limit_of(samples, sample_rate)}      # the 30 s cap on the input file (the planner blocks 'over')


# Estimate process peak from ten encoded durations (1 to 120 seconds) on
# one WDDM GPU. The calibration includes a CUDA baseline after Text/Vision
# release and encoder weights held outside the PyTorch allocator.
#
# Five live FP32 tensors in the first two encoder levels cost 2,560 bytes
# per 32 kHz sample (78.1 MiB/s, measured 78.6 MiB/s). The allocator can
# reserve about 20% extra depending on length. Use the upper observed ratio
# and a separate allowance for short clips. Leave-one-out errors in the
# model below are in MiB. The input duration limit applies independently.
AUDIO_ENCODE_MODEL = {'id': 'audio-guide-encode-2026-11-23', 'base_mib': 274.0, 'nontorch_mib': 424.0, 'alloc_mib_per_s': 78.616, 'alloc_icpt_mib': 11.598, 'frag': 0.2030,
                 'tail_mib': 155.2, 'measured_seconds': (1.0, 120.0), 'loo_max_under_mib': 101, 'loo_max_over_mib': 1573,
                 'scope': '1376x768 FL2V 124f on one 16 GB GPU (torch 2.14.0+cu130, cuDNN 9.24, aimdo 0.5.6, WDDM); other GPUs, drivers, PyTorch or allocator settings are not calibrated'}


AUDIO_ENCODE_CONDITIONS = ('measured with the kit phase release order: the Text/Vision encoders released before the guide encode, the audio VAE loaded by the encode and unloaded right '
                  'after it (release_audio_vae); the process held 274 MiB at the encode start in every measured run. A different start state (other models held, a larger torch cache) '
                  'changes the peak; the check right before the encode reads the state of that moment.')

# Apply the support warning to the full encoded duration after resampling
# and cropping to whole 800-sample frames. The independent 30-second hard
# limit uses the original sample count, before resampling or cropping.
SUPPORT_MAX_SECONDS = 15.0
SUPPORT_MAX_LATENT_FRAMES = int(round(SUPPORT_MAX_SECONDS * LATENTS_PER_SECOND))      # 600


# the input file itself may be at most 30 s. Judged on the INPUT, before any resampling or cropping to 25 ms frames, from the integer sample count
# and the integer sample rate (samples > 30 x rate: over), never from a rounded string: 30.000 s exactly passes, one sample more is blocked. No switch lifts it. The overlay never cuts
# the audio; an audio the user edits to 30 s is a different input and the output may change. The supported 15 s above is judged on a DIFFERENT basis (the encoded length).
INPUT_MAX_SECONDS = 30
INPUT_LIMIT_BASIS = 'the input file before resampling or cropping: its sample count against 30 s x its sample rate (integers; not a rounded length)'


def input_limit_of(samples, sample_rate):
    '''{'status': 'inside' | 'over', ...}: the 30 s cap on the INPUT file, from the integer sample count and rate.'''
    samples, sample_rate = int(samples), int(sample_rate)
    if sample_rate <= 0:
        raise AudioGuideError('the audio guide has the sample rate %d; it must be positive' % sample_rate)
    max_samples = INPUT_MAX_SECONDS * sample_rate
    over = samples > max_samples
    return {'status': 'over' if over else 'inside', 'input_samples': samples, 'input_sample_rate': sample_rate, 'input_seconds_exact': samples / sample_rate,
            'max_seconds': INPUT_MAX_SECONDS, 'max_samples': max_samples, 'over_by_samples': samples - max_samples if over else 0, 'basis': INPUT_LIMIT_BASIS}


def exact_seconds_text(samples, sample_rate):
    '''samples / rate with enough digits that one sample more than the cap never shows as the cap (at least 6 decimals; one more per digit of the rate above 6).'''
    digits = max(6, len(str(int(sample_rate))))
    return '%.*f' % (digits, int(samples) / int(sample_rate))


def input_limit_text(limit):
    '''The BLOCK reason of an input over 30 s (also the stop of H3 Audio Guide). the limit and the input as seconds with enough digits and as samples / rate, then the result.'''
    rate = limit['input_sample_rate']
    return ('AUDIO_GUIDE_TOO_LONG: the audio guide file is longer than %d s. limit: %s s (%s samples / %s Hz); input: %s s (%s samples / %s Hz); '
            'result: over the limit by %s samples (%s s): BLOCK (judged on the integer sample count of the input file before resampling, not on a rounded length; '
            '%d samples at %d Hz). The file was read; nothing was encoded or sampled. The planner never shortens the audio: if you cut it to %d s yourself, that is a different '
            'input and the output may change. There is no switch to lift this limit.'
            % (limit['max_seconds'], exact_seconds_text(limit['max_samples'], rate), format(limit['max_samples'], ','), format(rate, ','),
               exact_seconds_text(limit['input_samples'], rate), format(limit['input_samples'], ','), format(rate, ','),
               format(limit['over_by_samples'], ','), exact_seconds_text(limit['over_by_samples'], rate), limit['input_samples'], rate, limit['max_seconds']))


def support_of(latent_frames_full):
    '''{'status': 'inside' | 'outside', 'encoded_seconds', 'max_seconds', 'basis'}: the supported range of the audio guide, judged on the encoded length.'''
    lf = int(latent_frames_full)
    return {'status': 'inside' if lf <= SUPPORT_MAX_LATENT_FRAMES else 'outside', 'encoded_seconds': round(lf / LATENTS_PER_SECOND, 4), 'encoded_latent_frames': lf,
            'max_seconds': SUPPORT_MAX_SECONDS, 'max_latent_frames': SUPPORT_MAX_LATENT_FRAMES,
            'basis': 'the length ComfyUI encodes: resampled to 32 kHz and cropped to whole 25 ms latent frames (latent_frames_full / 40 s)'}


def encode_audio_model(latent_frames_full):
    '''The audio encode prediction (the value the planner judges the encode with) for the process peak of the encode of ``latent_frames_full`` latent frames (the WHOLE encoded
    audio, not the part that fits the video): {'peak_mib', 'increment_mib' (over the process at the encode start), 'torch_reserved_mib', 'seconds', 'range' ('inside' | 'below' |
    'above' the measured 1 - 120 s), 'support', 'id'}. No margin is in it (the 512 MiB margin is added once, where it is compared). Below 1 s (not measured) it is evaluated at 1 s.'''
    c = AUDIO_ENCODE_MODEL
    seconds = int(latent_frames_full) / LATENTS_PER_SECOND
    low, high = c['measured_seconds']
    at = max(seconds, low)
    reserved = (1.0 + c['frag']) * (c['alloc_icpt_mib'] + c['alloc_mib_per_s'] * at) + c['tail_mib']
    peak = c['base_mib'] + c['nontorch_mib'] + reserved
    return {'id': c['id'], 'seconds': round(seconds, 4), 'evaluated_at_seconds': round(at, 4), 'range': 'below' if seconds < low else ('above' if seconds > high else 'inside'),
            'peak_mib': int(math.ceil(peak)), 'increment_mib': int(math.ceil(peak - c['base_mib'])), 'torch_reserved_mib': int(math.ceil(reserved)),
            'loo_max_under_mib': c['loo_max_under_mib'], 'loo_max_over_mib': c['loo_max_over_mib'], 'scope': c['scope'], 'conditions': AUDIO_ENCODE_CONDITIONS,
            'support': support_of(latent_frames_full)}


PRE_ENCODE_CACHE_NOTE = ('reserved - allocated (the torch cache that is free inside the process) is NOT deducted: the encoder allocates a few large tensors (5 live [2, C, L\'] fp32, '
                         'hundreds of MiB each for long audio) and a cached segment can be reused only by a block that fits in it, which the totals do not tell; it is recorded only')


PRE_ENCODE_STOP, PRE_ENCODE_WARN, PRE_ENCODE_OK = 'stop', 'warn', 'ok'
PRE_ENCODE_UNAVAILABLE_STOP, PRE_ENCODE_UNAVAILABLE_WARN = 'nvml_unavailable_stop', 'nvml_unavailable_warn'


def encode_verdict(free_mib, need_mib, margin_mib, headroom_mib):
    """Use the same rounded MiB thresholds as the video stages. Return the verdict and warning reason."""
    from . import vram_plan
    r = vram_plan.pre_run_rule(int(math.floor(float(free_mib))), int(math.ceil(float(need_mib))), margin_mib, headroom_mib)
    return r['verdict'], (r['verdict_reason'] if r['verdict'] == PRE_ENCODE_WARN else None)


def pre_encode_check(latent_frames_full, free_mib, reserved_mib, allocated_mib, margin_mib=512, headroom_mib=0, free_source=None):
    """the check right before the encode (H3AudioGuide stops the run on 'stop' only). What the encode still needs from THIS moment: the audio encode prediction's
    increment over the encode start (the weights paged in outside torch + the torch reserved peak), against the free VRAM of the device read through NVML (``free_source`` says how;
    torch.cuda.mem_get_info is not used: on WDDM it does not see the other applications). NVML free already excludes what this process holds now, so that is not added. The torch
    cache that is free now is not deducted (PRE_ENCODE_CACHE_NOTE). The margin is counted once, here; the verdict is encode_verdict (stop only when the prediction alone does not fit).
    The need is a prediction: 'ok' or 'warn' does not guarantee the encode finishes."""
    from . import vram_plan
    cand = encode_audio_model(latent_frames_full)
    cache_free = max(0.0, float(reserved_mib) - float(allocated_mib))
    # the shared definition: additional = ceil(max(0, the predicted peak - S_cal)), S_cal = the process use at the encode start in the audio calibration runs (base_mib, 274 MiB). The same
    # number as before (nontorch 424 + the torch reserved peak, rounded up): peak_mib - base_mib.
    s_cal = float(AUDIO_ENCODE_MODEL['base_mib'])
    rule = vram_plan.pre_run_rule(int(math.floor(float(free_mib))), vram_plan.pre_run_additional_mib(cand['peak_mib'], s_cal), margin_mib, headroom_mib)
    return dict(rule, **{'when': 'audio_guide_encode', 'prediction_peak_mib': cand['peak_mib'], 's_cal_mib': s_cal,
            's_cal_source': 'base_mib (baseline process use at encode start)', 'range': cand['range'], 'support': cand['support']['status'],
            'encoded_seconds': cand['seconds'], 'free_source': free_source, 'short_without_margin': rule['verdict'] == PRE_ENCODE_STOP,
            'torch_cache_free_mib': int(cache_free), 'torch_cache_deducted_mib': 0, 'torch_cache_note': PRE_ENCODE_CACHE_NOTE,
            'warn_reason': rule['verdict_reason'] if rule['verdict'] == PRE_ENCODE_WARN else None, 'is_prediction': True})


def length_text(input_seconds, encoded_seconds, used_seconds=None, limit=None):
    """the lengths side by side, and the two limits with their two bases, so that a file's shown length is not taken for the judged one."""
    used = '' if used_seconds is None else '; into the video %.3f s' % used_seconds
    cap = ''
    if limit:
        cap = ('; input cap %d s on the INPUT file (%d samples at %d Hz, cap %d samples): %s'
               % (limit['max_seconds'], limit['input_samples'], limit['input_sample_rate'], limit['max_samples'], 'OVER - BLOCK' if limit['status'] == 'over' else 'inside'))
    shown = ('%s' % exact_seconds_text(limit['input_samples'], limit['input_sample_rate'])) if limit else ('%.3f' % input_seconds)      # the exact digits when the samples are known
    return ('input file %s s; encoded length %.3f s%s; supported: an ENCODED length up to %.0f s (the range this release is meant for, measured on one machine; '
            'not a guarantee of safety or quality in every condition)%s' % (shown, encoded_seconds, used, SUPPORT_MAX_SECONDS, cap))


def pre_encode_text(check):
    """The message of a stop (or a warning) right before the encode."""
    if check['verdict'] in (PRE_ENCODE_UNAVAILABLE_STOP, PRE_ENCODE_UNAVAILABLE_WARN):
        return ('%s H3 Audio Guide: right before the audio guide encode the free VRAM could not be read through NVML (%s); %s'
                % (LOG_PREFIX, check.get('error'), 'stopped (the %s profile stops without it; set allow_without_live_check on the planner to go on)' % check.get('vram_profile')
                   if check['verdict'] == PRE_ENCODE_UNAVAILABLE_STOP else 'going on without the check (%s)' % ('allow_without_live_check' if check.get('allow_without_live_check') else 'the %s profile' % check.get('vram_profile'))))
    from . import vram_plan
    head = ('%s H3 Audio Guide: right before the audio guide encode (predicted for %.2f s encoded, %s the supported 15 s; measured on one machine, not a guarantee; NVML read: %s): '
            % (LOG_PREFIX, check['encoded_seconds'], 'inside' if check['support'] == 'inside' else 'OUTSIDE', check.get('free_source') or 'NVML'))
    text = head + vram_plan.pre_run_numbers_text(check, 'the audio guide encode', check['prediction_peak_mib'], check['s_cal_mib'])
    if check['verdict'] == PRE_ENCODE_STOP:
        text += ('. The tiled fallback cannot encode this audio VAE input if VRAM runs out. '
                 'Free up VRAM or use a shorter audio file. Shortening the guide changes the output.')
    return text


def guide_summary(record):
    '''One line for PLAN_REPORT and the node.'''
    if not record:
        return 'Audio guide: none'
    cut = (' (cut to the time left: %.2f s of %.2f s dropped)' % (record['seconds_cut'], record['latent_frames_full'] / LATENTS_PER_SECOND)) if record['cut_to_video'] else ''
    return ('Audio guide: %.2f s used from frame %d (%.2f s), %d rows (%d latent frames); input %d Hz, %d ch, %.2f s%s'
            % (record['seconds_used'], record['resolved_frame_index'], record['start_seconds'], record['rows'], record['latent_frames'],
               record['input_sample_rate'], record['input_channels'], record['input_seconds'], cut))


def encode_length_lines(record):
    '''PLAN_REPORT lines on what is encoded: ComfyUI encodes the WHOLE audio (the VRAM follows the full length), then keeps what fits the video.'''
    if not record:
        return []
    full_s = record['latent_frames_full'] / LATENTS_PER_SECOND
    lines = ['audio guide encode: the whole %.2f s is encoded (%d latent frames), %.2f s go into the video, %.2f s are encoded and not used; the VRAM of the encode follows the %.2f s'
             % (full_s, record['latent_frames_full'], record['seconds_used'], record['seconds_cut'], full_s)]
    if record['cut_to_video']:
        used = encode_audio_model(record['latent_frames'])
        lines.append('  shortening the file yourself to %.2f s would need about %d MiB (estimated) - but it is a different input: the output may change (the planner never shortens it)'
                     % (record['seconds_used'], used['peak_mib']))
    return lines


def release_audio_vae(audio_vae):
    '''Unload the audio VAE the guide was encoded with (only it and its clones), so that its 577 MiB fp32 weights are not on the GPU during sampling. The same ComfyUI call as the
    strict phase release of H3 Adaptive VRAM (model_management.unload_model_and_clones, nested models not followed). Returns a record; never raises for a VAE that is not loaded.'''
    import comfy.model_management as model_management
    patcher = getattr(audio_vae, 'patcher', None)
    if patcher is None:
        return {'released': False, 'reason': 'the audio VAE has no patcher'}
    before = len(model_management.loaded_models())
    model_management.unload_model_and_clones(patcher, unload_additional_models=False)
    left = [m for m in model_management.loaded_models() if m is patcher or getattr(m, 'clone_base_uuid', object()) == getattr(patcher, 'clone_base_uuid', None)]
    return {'released': not left, 'loaded_models_before': before, 'loaded_models_after': len(model_management.loaded_models()), 'left': len(left)}


def _pre_encode_check_now(record, context=None):
    """the check right before the encode, from the device of this moment through the planner's NVML path (vram_headroom.read_device_memory; never
    torch.cuda.mem_get_info), logged (one JSON line). ``context`` is what the planner passed with the guide: the plan (its VRAM profile, user headroom and allow_without_live_check).
    NVML not readable: the planner's own rule (vram_plan.nvml_unavailable_decision: by the profile; allow_without_live_check turns a stop into a warning)."""
    import json
    import logging
    if not record:
        return None
    from . import vram_headroom
    plan = (context or {}).get('plan') or {}
    headroom = int(plan.get('user_headroom_mib') or 0)
    sample, error = vram_headroom.read_device_memory()
    if sample is None:
        check = {'error': error, 'free_source': None, 'is_prediction': True}
        try:
            from . import vram_plan
            d = vram_plan.nvml_unavailable_decision(plan, 'audio_guide_encode', error)
            check.update({'verdict': PRE_ENCODE_UNAVAILABLE_STOP if d['verdict'] == vram_plan.PRE_RUN_UNAVAILABLE_STOP else PRE_ENCODE_UNAVAILABLE_WARN,
                          'policy': d.get('policy'), 'allow_without_live_check': d.get('allow_without_live_check'), 'vram_profile': plan.get('vram_profile')})
        except Exception as exc:  # noqa: BLE001 - no plan to decide with (a guide not made by the planner): the strict reading
            check.update({'verdict': PRE_ENCODE_UNAVAILABLE_STOP, 'policy': None, 'allow_without_live_check': False, 'vram_profile': plan.get('vram_profile'),
                          'policy_error': '%s: %s' % (type(exc).__name__, exc)})
    else:
        try:
            import torch
            reserved, allocated = torch.cuda.memory_reserved() / 1048576.0, torch.cuda.memory_allocated() / 1048576.0
        except Exception:  # noqa: BLE001 - only the recorded cache depends on it
            reserved = allocated = 0.0
        check = pre_encode_check(record['latent_frames_full'], sample['free_mib'], reserved, allocated, headroom_mib=headroom, free_source=sample['source'])
        try:      # a record only, never judged: on WDDM it does not see the other applications (the reason NVML is used above)
            check['torch_mem_get_info_free_mib_record_only'] = int(torch.cuda.mem_get_info()[0] // 1048576)
        except Exception:  # noqa: BLE001
            check['torch_mem_get_info_free_mib_record_only'] = None
    import time
    check['checked_at'] = time.time()      # when this check read the free VRAM (its own time, not the planner's)
    logging.warning('%s H3 Audio Guide pre-encode check: %s', LOG_PREFIX, json.dumps(check, sort_keys=True))
    if check['verdict'] not in (PRE_ENCODE_OK, PRE_ENCODE_STOP, PRE_ENCODE_UNAVAILABLE_STOP):
        logging.warning('%s', pre_encode_text(check))
    return check


def _io():
    from comfy_api.latest import io
    return io


io = _io()
AudioGuideSpec = io.Custom(GUIDE_TYPE)


NO_AUDIO = '(なし)'      # the first choice of H3AudioGuideInput: no audio guide (not a file; nothing is read or encoded)


def _input_audio_files():
    import folder_paths
    input_dir = folder_paths.get_input_directory()
    try:
        names = os.listdir(input_dir)
    except OSError:
        names = []
    return sorted(folder_paths.filter_files_content_types(names, ['audio', 'video']))


def audio_input_in_use(audio, use_audio):
    '''whether H3AudioGuideInput hands an audio on: a file is chosen and use_audio is on.'''
    return bool(use_audio) and audio not in (None, '', NO_AUDIO)


class H3AudioGuideInput(io.ComfyNode):
    '''the audio of the optional guide, or nothing. "(なし)" or use_audio off gives no AUDIO (None): the planner then plans without a guide and H3 Audio Guide passes the
    conditioning through unchanged; no silent file is needed and nothing is encoded. A file is read the way ComfyUI's Load Audio reads it (comfy_extras.nodes_audio.load).'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3AudioGuideInput',
            display_name='H3 Audio Guide Input（任意）',
            category='MiniMax H3/Planner',
            description=('音声ガイドに使う音声ファイル(任意)。「(なし)」のまま、または use_audio を false にすると、音声ガイドなしで生成します(conditioning は変わりません)。'
                         'ファイルを選ぶと、planner が長さ・rows・VRAM を判定してから H3 Audio Guide に渡します。30 秒を超える音声は止まります。'),
            inputs=[
                io.Combo.Input('audio', upload=io.UploadType.audio, options=[NO_AUDIO] + _input_audio_files(), default=NO_AUDIO),
                io.Boolean.Input('use_audio', default=True),
            ],
            outputs=[io.Audio.Output(display_name='AUDIO')],
        )

    @classmethod
    def execute(cls, audio, use_audio=True):
        if not audio_input_in_use(audio, use_audio):
            return io.NodeOutput(None)
        import folder_paths
        from comfy_extras.nodes_audio import load
        waveform, sample_rate = load(folder_paths.get_annotated_filepath(audio))
        return io.NodeOutput({'waveform': waveform.unsqueeze(0), 'sample_rate': sample_rate})

    @classmethod
    def fingerprint_inputs(cls, audio, use_audio=True):
        if not audio_input_in_use(audio, use_audio):
            return 'none'
        import hashlib
        import folder_paths
        m = hashlib.sha256()
        with open(folder_paths.get_annotated_filepath(audio), 'rb') as f:
            m.update(f.read())
        return m.hexdigest()

    @classmethod
    def validate_inputs(cls, audio, use_audio=True):
        if not audio_input_in_use(audio, use_audio):
            return True
        import folder_paths
        if not folder_paths.exists_annotated_filepath(audio):
            return 'Invalid audio file: {}'.format(audio)
        return True


class H3AudioGuide(io.ComfyNode):
    '''Anchor the optional audio guide from the planner on the conditioning (ComfyUI's MiniMaxH3AddGuide, audio only). Without an audio: the conditioning passes unchanged.'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3AudioGuide',
            display_name='H3 Audio Guide（任意）',
            category='MiniMax H3/Planner',
            description=(
                'Optional INPUT audio (not the generated soundtrack): anchors the audio connected to the planner\'s audio_guide at its audio_guide_frame_idx through ComfyUI\'s '
                'MiniMaxH3AddGuide. Without an audio the conditioning passes through unchanged. ComfyUI resamples it to 32 kHz, makes it stereo (mono is repeated, more than 2 channels '
                'keep the first 2), cuts it to a multiple of 25 ms and CUTS whatever is longer than the time left after the start frame (PLAN_REPORT says how much). '
                'The audio VAE is unloaded right after the encode. This is not the Ref2VA reference audio.'),
            inputs=[
                io.Conditioning.Input('positive'),
                io.Latent.Input('latent'),
                AudioGuideSpec.Input('audio_guide', optional=True),
                io.Vae.Input('audio_vae', optional=True),
            ],
            outputs=[io.Conditioning.Output(display_name='positive')],
        )

    @classmethod
    def execute(cls, positive, latent, audio_guide=None, audio_vae=None):
        audio = (audio_guide or {}).get('audio') if isinstance(audio_guide, dict) else None
        if audio is None:
            return io.NodeOutput(positive)       # no audio: the conditioning object itself, unchanged
        if audio_vae is None:
            raise AudioGuideError('%s H3 Audio Guide: an audio guide is connected but audio_vae is not; connect the audio VAE the workflow already loads' % LOG_PREFIX)
        record = audio_guide.get('record') or {}
        # the 30 s cap again, from the audio itself (not from the record), before anything is encoded; the planner has already blocked such an input
        samples, sample_rate, _, _ = describe_audio(audio)
        limit = input_limit_of(samples, sample_rate)
        if limit['status'] == 'over':
            raise AudioGuideError('%s H3 Audio Guide: %s' % (LOG_PREFIX, input_limit_text(limit)))
        check = _pre_encode_check_now(record, audio_guide)
        if check and check.get('verdict') in (PRE_ENCODE_STOP, PRE_ENCODE_UNAVAILABLE_STOP):
            raise AudioGuideError(pre_encode_text(check))
        import comfy_extras.nodes_minimax_h3 as stock
        out = stock.MiniMaxH3AddGuide.execute(positive=positive, latent=latent, frame_idx=int(audio_guide['frame_idx']), audio_vae=audio_vae, audio=audio)
        conditioning = out.args[0] if hasattr(out, 'args') else out[0]
        frames = [kf.get('audio_latent') for kf in conditioning[0][1].get('minimax_keyframes', []) if kf.get('audio_latent') is not None]
        got = int(frames[-1].shape[-1]) if frames else 0
        if record and got != int(record['latent_frames']):
            raise AudioGuideError('%s H3 Audio Guide: ComfyUI encoded %d audio latent frames, the planner counted %d; the planner\'s arithmetic does not match this ComfyUI'
                                  % (LOG_PREFIX, got, record['latent_frames']))
        released = release_audio_vae(audio_vae)
        import logging
        logging.warning('%s H3 Audio Guide: %s; audio VAE released: %s', LOG_PREFIX, guide_summary(record) if record else '%d latent frames' % got, released)
        return io.NodeOutput(conditioning)
