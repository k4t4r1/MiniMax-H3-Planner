# SPDX-License-Identifier: GPL-3.0-or-later
"""Pick the largest common width cap. Never mutate a cached or shared pack."""
from dataclasses import replace


def cap_pack(pack, cap):
    if cap == 0:
        return pack
    def limited(source):
        return replace(source, width_limit=min(source.width_limit or cap, cap))
    return dict(pack, ref_videos={k: limited(v) for k, v in pack['ref_videos'].items()})


def dimensions(pack, frames):
    return [list(src.geometry(frames)) for src in pack['ref_videos'].values()]


def fits(plan):
    from . import vram_plan as vp
    return bool(plan.get('selected') and plan.get('safety_judgement_complete')
                and plan['fit_status'] not in vp.BLOCKING_STATUSES
                and plan.get('budget_mib') is not None and plan.get('workflow_peak_mib') is not None
                and plan['workflow_peak_mib'] + plan['estimation_margin_mib'] <= plan['budget_mib'])


def select(inputs, pack, cal, describe):
    """Return deterministic metadata. Use exactly the production planner for each candidate."""
    from . import vram_plan as vp
    if not pack.get('streamed') or not pack.get('ref_videos'):
        raise ValueError('Automatic sizing requires file-backed reference videos.')
    w, h, f = (inputs[k] for k in ('width', 'height', 'frames'))
    initial = dimensions(pack, f)
    top = max(a[0] for a in initial)
    if top % 32:
        raise ValueError('Unexpected reference video alignment.')
    # Search in descending order: the backend can change at an intermediate width.
    # Cap 0 preserves both stock geometry and any explicit manual limits.
    # Changing the width changes image content. Keep automatic sizing
    # on its original budget envelope; refine only the selected geometry.
    if cal and cal.get('reference_phases'):
        cal = dict(cal, reference_phases=None)
    checked = 0
    for cap in [0, *range(top - 32, 0, -32)]:
        trial = cap_pack(pack, cap)
        sizes = dimensions(trial, f)
        ref = describe(trial, w, h, f) if cap else dict(inputs['reference'])
        checked += 1
        plan = vp.build_plan(dict(inputs, reference=ref), cal)
        if fits(plan):
            return dict(ref, auto_size=dict(status='reduced' if cap else 'unchanged',
                        original=initial, chosen=sizes, width_cap=cap, checked=checked))
        if plan['fit_status'] not in (vp.NO_FIT, vp.HARD_LIMIT) or inputs.get('total_vram_mib') is None:
            break
    # Preserve the requested geometry and its actual block/unknown reason.
    return dict(inputs['reference'], auto_size=dict(status='unavailable', original=initial,
                chosen=initial, width_cap=0, checked=checked))


def resolve(pack, plan, width, height, length, prompt):
    """At consumption, verify the link, text, token counts and exact geometry again."""
    from . import references, vram_plan as vp
    if not isinstance(plan, dict) or plan.get('schema') != vp.SCHEMA or not fits(plan):
        raise ValueError('Auto reference sizing requires a complete, fitting H3 execution plan.')
    ref = plan['inputs']['reference']
    selection = ref.get('auto_size') or {}
    if (selection.get('status') not in ('unchanged', 'reduced')
            or dimensions(pack, length) != selection['original']):
        raise ValueError('Missing or changed automatic reference selection.')
    cap = selection['width_cap']
    if type(cap) is not int or cap < 0 or cap % 32 or bool(cap) != (selection['status']=='reduced'):
        raise ValueError('Invalid automatic width cap.')
    selected = cap_pack(pack, cap)
    current = references.describe(selected, width, height, length, prompt)
    if (dimensions(selected, length) != selection['chosen']
            or any(value != ref.get(k) for k, value in current.items())):
        raise ValueError('Reference geometry or conditioning changed after planning. Queue again.')
    return selected


def label(selection):
    if selection['status'] == 'unavailable':
        return '参照動画の自動選択不可。予算と接続を確認してください。'
    fmt = '、'.join('%d×%d' % (w,h) for w,h,_ in selection['chosen'])
    suffix = '（参照を縮小・出力が変わります）' if selection['width_cap'] else '（縮小なし）'
    return '参照動画の自動選択　' + fmt + suffix
