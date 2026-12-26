# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only advice for auto-width streamed references. Never used to admit a run."""
import logging


def required(plan, cal=None):
    from . import vram_plan as vp
    peak, phase = vp.pre_run_target_peak(plan, vp.STAGE_PHASES[vp.STAGE_STEP1])
    if phase is None:
        return None
    layout = plan['layout']
    baseline = vp.check_baseline_detail(cal or vp.load_calibration(), vp.STAGE_STEP1,
                                        layout['rows_estimate'], layout['layout_rows_for_coverage'])
    return vp.pre_run_additional_mib(peak, baseline['mib'])


def _narrower(plan, free, cal):
    # Recompute spatial dimensions only. Frame counts, timestamps, label tokens,
    # prompt, audio, output dimensions and image geometry do not change.
    from . import vram_plan as vp, references, reference_fit
    from .reference_stream import FileVideo
    ref = plan['inputs']['reference']
    selection = ref.get('auto_size') or {}
    if selection.get('status') not in ('unchanged', 'reduced'):
        return
    videos = [i for i in ref['items'] if i['kind']=='video']
    if not videos or not ref.get('buffers', {}).get('stream_input_bytes_avoided'):
        return
    high = max(i['width'] for i in videos)
    for cap in range(high - 32, 0, -32):
        items = []
        for it in ref['items']:
            if it['kind']!='video' or it['width'] <= cap:
                items.append(it)
                continue
            shape = (it['input_frames'], it['input_height'], it['input_width'], 3)
            w, h, f = FileVideo(None, '', (), shape, cap, it['frames']).geometry(ref['frames'])
            if f != it['frames']:
                return
            qw, qh, count = references._vision_size(w,h,True)
            items.append(dict(it,width=w,height=h,qwen_width=qw,qwen_height=qh,
                              patches=count*it['blocks'],rows=it['latent_t']*(w//32)*(h//32)))
        # Counterfactual only. Buffer diagnostics are not used by step 1.
        trial_ref = dict(ref, items=items)
        trial_ref.pop('auto_size',None)
        alternate = dict(plan, inputs=dict(plan['inputs'], reference=trial_ref))
        other = vp.rebuild(alternate, plan['total_vram_mib'], cal)
        if not reference_fit.fits(other):
            continue
        need = required(other, cal)
        if need is not None and need <= free:
            return dict(width_limit=cap, step1_required_mib=need, free_mib=free,
                        remaining_mib=free-need, rows=other['layout']['rows_estimate'],
                        route=(other['selected'].get('spark_path') or other['selected']['route']),
                        sizes=[[i['width'],i['height']] for i in items if i['kind']=='video'])


def for_failure(plan, check, cal=None):
    from . import vram_plan as vp
    if (check.get('when') != vp.STAGE_STEP1 or check.get('verdict') != vp.PRE_RUN_STOP
            or check.get('verdict_reason') != vp.PRE_RUN_REASON_SHORT
            or type(check.get('nvml_free_mib')) is not int or check['nvml_free_mib']<0
            or not (plan.get('inputs',{}).get('reference') or {}).get('auto_size')):
        return None
    try:
        return _narrower(plan, check['nvml_free_mib'], cal or vp.load_calibration())
    except Exception:
        # Advisory calculation must not mask the original stop.
        logging.warning('Cannot calculate a smaller reference width for this stop.', exc_info=True)
        return None


def message(data):
    if not data:
        return ''
    return ('\n再試行の候補　video_width_limit=%d px（参照のみ縮小・出力は変わります）。'
            '今回と同じ空きならstep 1直前の必要量は概算%d MiB、残り%d MiB。'
            '次回の空きにより再停止する場合があります。自動再実行はしません。'
            % (data['width_limit'], data['step1_required_mib'], data['remaining_mib']))
