# SPDX-License-Identifier: GPL-3.0-or-later
"""Budget the installed dense Kitchen attention or the two tiled output stores."""

VERSION = 2
ORDER = ('stock', 'rows_gpu', 'host')
MIB = 1 << 20
HEADS = 56
QUERY_ROWS = 4096  # calibrated two-group Kitchen path


def stock_workspace(rows):
    """Additional live bytes vs the calibrated two-group Lower VRAM path.

    ComfyUI 0.49, batch one, BF16, unmasked D=128. Attention.forward uses
    three views of one projection. The container consumer drops them before
    attend. Allocator reservations and non-attention phases are estimated
    separately. This is a shape model, not an allocator upper bound.
    """
    tile = 128 if rows > 1024 else 64
    qb = (rows + 127) // 128
    kb = (rows + tile - 1) // tile
    norm = rows * HIDDEN * 2
    packed = INNER * (2 * rows + kb * tile) + HEADS * 4 * (32 * qb + 4 * kb + 128)
    output = rows * INNER * 2
    quantize = norm + 3 * output + packed + HEADS * 4  # K anchor indices
    reorder = norm + packed + 2 * output
    project = norm + output + norm
    # The base already includes one 28-head INT8 K/V pair and a Q slab
    # (BF16 Q, packed Q and BF16 result). Do not credit full BF16 V,
    # weight storage, output reshape reuse or temporary allocator savings.
    group = INNER // 2
    grouped = group * (2 * rows + min(QUERY_ROWS, rows) * (2 + 1 + 2))
    return dict(quantize_bytes=quantize, reorder_bytes=reorder, project_bytes=project,
                grouped_bytes=grouped, extra_bytes=max(quantize, reorder, project) - grouped)
INNER = 56 * 128
HIDDEN = 5376


def stock_live(cfg, layout, workspace, grid):
    """Whole process estimate at the dense consumer, independent of the tiled fit."""
    rows = layout['rows_estimate']
    # The unmodified residual survives normalization. Both angles (96 FP32)
    # and the rotation table (48 matrices of 2x2 BF16) span the block loop.
    residual = rows * HIDDEN * 2
    rope = rows * (96 * 4 + 48 * 4 * 2)
    attention = max(workspace[k] for k in ('quantize_bytes', 'reorder_bytes', 'project_bytes'))
    latent = 4 * (24 * 2 * 2 * layout['video_rows'] + 32 * layout['audio_rows'])
    conditioning = (5120 * 2 * layout['text_rows_estimate']
                    + 384 * layout['keyframe_rows'] + 128 * layout.get('cond_audio_rows', 0))
    common = attention + residual + rope + conditioning
    page = grid * MIB
    fixed = cfg['fixed_mib'] + cfg['pool_pages'] * grid
    # These are measured equivalents, not a count of independent tensor objects.
    peaks = {k: fixed + grid * ((common + count * latent + page - 1) // page)
             for k, count in zip(('step1', 'step2_n'), cfg['latent_equivalents'])}
    return dict(version=cfg['version'], attention_bytes=attention, residual_bytes=residual,
                rope_bytes=rope, latent_bytes=latent, conditioning_bytes=conditioning,
                allowance_mib=fixed, **peaks)


def compare(rows, phases, total, headroom, margin, history_slots=0, stock_base_mib=None,
            live_profile=None, layout=None, grid=None):
    output = rows * INNER * 2
    workspace = stock_workspace(rows)
    dense = workspace['extra_bytes']
    additions = {'stock': dense, 'rows_gpu': output, 'host': 0}
    history = (rows * HIDDEN * 2 * history_slots + MIB - 1) // MIB
    rec = dict(version=VERSION, rows=rows, history_mib=history, stock_workspace=workspace)
    steps = ('step1', 'step2_n')
    other = max((v.get('peak_mib') or 0 for k, v in phases.items() if k not in steps), default=0)
    for path, amount in additions.items():
        extra = (amount + MIB - 1) // MIB
        # A measured stock residual must never discount either tiled path.
        base = {k: phases[k]['peak_mib'] for k in steps}
        if path == 'stock' and stock_base_mib is not None:
            base = {k: min(b, stock_base_mib) for k, b in base.items()}
            rec['stock_base_mib'] = base
        peaks = {k: b + extra for k, b in base.items()}
        if path == 'stock' and live_profile and not history:
            live = stock_live(live_profile, layout, workspace, grid)
            live['prior_sampling_mib'] = max(peaks.values())
            if live_profile.get('extent'):
                live['extrapolated'] = True
            rec['stock_live'] = live
            peaks = {k: min(peaks[k], live[k]) for k in steps}
            rec['stock_base_mib'] = {k: peaks[k] - extra for k in steps}
        if path != 'stock' and live_profile and 'tiled_floor_mib' in live_profile and not history:
            live = rec['stock_live']
            heads = HEADS // 2
            width = INNER // 2
            tile = min(rows, QUERY_ROWS)
            blocks = (rows + 127) // 128
            # INT8 K and padded V plus their FP32 scales. Only one group is live.
            packed = width * (rows + 128 * blocks) + 4 * heads * (4 * blocks + 128)
            # Q in BF16 and INT8, BF16 result and reshape copy, and Q scales.
            scratch = 7 * width * tile + 4 * heads * 32 * ((tile + 127) // 128)
            state = live['residual_bytes'] + live['rope_bytes'] + live['conditioning_bytes']
            floor = live_profile['tiled_floor_mib'] + extra
            guard = live_profile['extent']['tiled_guard_mib']
            rec.setdefault('tiled_prior_mib', {})[path] = max(peaks.values())
            for k, count in zip(steps, live_profile['latent_equivalents']):
                size = packed + scratch + state + amount + count * live['latent_bytes']
                peak = live['allowance_mib'] + grid * ((size + grid * MIB - 1) // (grid * MIB))
                peaks[k] = min(peaks[k], max(floor, peak) + guard)
        peaks['step2_n'] += history
        peak = max(other, *peaks.values())
        required = peak + headroom + margin
        rec[path] = dict(peaks, extra_mib=extra, workflow_peak_mib=peak,
                         host_pinned_bytes=output if path == 'host' else 0,
                         required_mib=required, budget_left_mib=None if total is None else total - required)
    active = next((k for k in ORDER if total is None or rec[k]['required_mib'] <= total), None)
    basis = active or min(ORDER, key=lambda k: rec[k]['required_mib'])
    rec.update(active=active, basis=basis)
    if basis != 'host' or history or basis in rec.get('tiled_prior_mib', {}):
        for k in steps:
            phases[k].update(peak_mib=rec[basis][k], formula_id=f'kitchen.{VERSION}.{basis}.{k}',
                             detail='Kitchen ' + basis)
    return rec
