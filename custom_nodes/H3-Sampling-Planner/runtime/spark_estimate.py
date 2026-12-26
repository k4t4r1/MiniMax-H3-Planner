# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""H3 batch 1, ordered Spark (56 x 128), no token augmentation.

All memory in bytes until the empirical remainder is added.  See the matching
JS function in web/vram_plan_core.js. Neither version touches a CUDA context.
"""
MIB = 1 << 20


def _div(x, d):
    return (x + d - 1) // d


def workspace(t, heads):
    """Size the separately aligned regions of comfy-kitchen 0.2.43 Sol-Attn.
    The tiled path stages data in K/V storage and routes up to seven heads at a time.
    """
    n = _div(t, 64)
    padded = n * 64
    pools = _div(n, 64) * 64
    def slots(count, widths):
        return sum(_div(count * w, 128) * 128 for w in widths)
    def routing(h):
        return slots(h*n, (2*n, 4, 256, 4, 4, 4*_div(n, 32)))
    main = slots(heads, (128*t, 4*t, 128*padded, 8*padded, 128*padded,
                         512, 128*pools, 4*pools, 256*pools, 4*n, 128*n, 4*n,
                         512, 512*n, 128*pools, 8*pools, 128*pools))
    scratch = slots(heads, (512*(pools+3),))
    return main + scratch + routing(heads), heads*padded*264, main + max(scratch, routing(min(7, heads)))


def estimate(cal, rows, spectrum_enabled, kitchen1_mib, kitchen2_mib, history_slots=0):
    """Estimate process peaks, before the caller's margin and user headroom."""
    cfg = cal['spark_estimate']
    if type(rows) is not int or rows < 0 or type(history_slots) is not int or not 0 <= history_slots <= 64:
        raise ValueError('Invalid Spark row count or Spectrum history size')
    history_slots = history_slots if spectrum_enabled else 0
    eligible = rows >= cfg['min_tokens']
    unit = rows * 5376 * 2
    attention = rows * 7168 * 2
    ws, stage, _ = workspace(rows, 56)
    compact = workspace(rows, 14)[2]
    stock = 2 * unit + ws + stage
    # Stock _group_rows takes a new set of principal directions every 4
    # levels. Upper bound on depth ignores the ungrouped conditioning prefix.
    levels, blocks = 0, _div(rows, 64)
    while blocks > 16:
        levels += 1
        blocks = _div(blocks, 2)
    extra_pass = max(0, (levels - 1) // 4 - 1)
    deep_mib = (cfg['deep_sort_mib'] * (16 ** (extra_pass - 1))) if extra_pass and eligible else 0
    spectrum_mib = _div(rows * cfg['spectrum_per_1k'], 1000) if spectrum_enabled else 0
    history_mib = _div(unit * history_slots, MIB)
    residual = cfg['stock_base'] + _div(rows * cfg['stock_per_1k'], 1000) + deep_mib
    spark = _div(stock, MIB) + residual if eligible else 0
    actual = dict(step1=max(kitchen1_mib, spark),
                  step2_n=max(kitchen2_mib, spark) + spectrum_mib + history_mib,
                  live_bytes=stock if eligible else 0, residual_mib=residual if eligible else 0)
    tile = cal['spark_tiles']
    def split(spill):
        # Three 14-head results move off device; the fourth remains on GPU.
        # The 4096-row projection tiles are temporary, covered by the residual.
        host = 3 * (attention // 4) if spill and eligible else 0
        live = unit + attention - host + compact if eligible else 0
        base = tile['base_mib'] + _div(rows * tile['per_1k'], 1000) if eligible else 0
        later = tile['later_mib'] + _div(rows * tile['later_per_1k'], 1000) if eligible else 0
        initial = _div(live, MIB) + base + spectrum_mib
        return dict(step1=initial if eligible else actual['step1'],
                    step2_n=initial + later + history_mib if eligible else actual['step2_n'],
                    live_bytes=live, residual_mib=base, later_growth_mib=later,
                    host_pinned_bytes=host, host_pinned_mib=_div(host, MIB))
    return dict(version=cfg['version'], active='stock', rows=rows, eligible=eligible,
                blocks_64=blocks_total(rows), hidden_bytes=unit, attention_bytes=attention,
                probe_mib=cfg['stock_base']+tile['probe_reserved_mib'],
                spectrum_enabled=bool(spectrum_enabled), spectrum_mib=spectrum_mib,
                history_slots=history_slots, history_mib=history_mib,
                workspace_bytes=ws if eligible else 0, staging_bytes=stage if eligible else 0,
                compact_bytes=compact if eligible else 0, deep_sort_mib=deep_mib,
                stock=actual, tile_version=tile['version'], rows_gpu=split(False), host=split(True))


def blocks_total(rows):
    return _div(rows,64)


def compare_tiles(cal, rec, phases, total, headroom, steps, layout, disabled=()):
    """Select by complete workflow budget. Mutate phases before all existing budget and live checks."""
    cfg = cal['spark_tiles']
    rec['row_parts'] = dict(text=layout['text_rows_estimate']-layout['image_tok'], image=layout['image_tok'],
                           video=layout['video_rows'], keyframes=layout['keyframe_rows'],
                           audio=layout['audio_rows'], guide=layout.get('cond_audio_rows') or 0)
    if layout.get('ref_img_rows'):
        rec['row_parts']['ref_img'] = layout['ref_img_rows']
    if min(rec['row_parts'].values()) < 0 or sum(rec['row_parts'].values()) != rec['rows']:
        raise ValueError("Inconsistent Spark packed row count")
    shared = {k: v['peak_mib'] for k, v in phases.items()
              if k not in ('step1', 'step2_n') and v['peak_mib'] is not None}
    unknown = [k for k, v in phases.items() if v['peak_mib'] is None
               and v['status'] != 'covered_by_other_phase']
    tail = (cfg['tail_mib'] + (cfg['tail_spectrum_mib'] if rec['spectrum_enabled'] else 0)
            if rec['eligible'] and 'video_decode_save' in shared else 0)
    if tail:
        # Stock already pays this portion of the Spectrum save allowance.
        tail -= min(cfg['tail_spectrum_mib'], rec.get('phase_policy', {}).get('spectrum_tail_mib', 0))
        shared['video_decode_save'] += tail
    supported = rec['eligible'] and rec['rows'] <= cfg['max_rows']
    order = ('stock', 'rows_gpu', 'host')
    for strategy in order:
        item = rec[strategy]
        extra = 0 if strategy == 'stock' else tail
        peaks = {'step1': item['step1']}
        if steps > 1:
            peaks['step2_n'] = item['step2_n']
        sampling = max(peaks.values())
        peaks.update(shared)
        if strategy!='stock':
            peaks['spark_probe']=rec['probe_mib']
        if tail:
            peaks['video_decode_save'] += extra - tail
        phase = max(peaks, key=peaks.get)
        peak = peaks[phase]
        required = peak + headroom + cal['estimation_margin_mib']
        remaining = total - required if total is not None else None
        item.update(sampling_peak_mib=sampling, workflow_peak_mib=peak, peak_phase=phase,
                    tail_extra_mib=extra, required_mib=required, budget_left_mib=remaining,
                    uncounted_phases=unknown,
                    budget_status=('DENSE' if strategy != 'stock' and not rec['eligible'] else
                                   'UNSUPPORTED' if strategy != 'stock' and not supported else
                                   'SHORT' if remaining is not None and remaining < 0 else
                                   'UNKNOWN' if unknown or remaining is None else 'WITHIN'))
    choices = order if supported and not unknown else order[:1]
    if disabled:
        choices = tuple(path for path in choices if path not in disabled)
        for path in disabled:
            rec[path]['budget_status'] = 'UNSUPPORTED'
    active = next((k for k in choices if total is None or rec[k]['required_mib'] <= total), None)
    # If blocked, explain the smallest shortfall. Never run a non-fitting route.
    basis = active or min(choices, key=lambda k: rec[k]['required_mib'])
    rec.update(active=active, basis=basis)
    chosen = rec[basis]
    if basis!='stock':
        phases['spark_probe']=dict(status='estimated',peak_mib=rec['probe_mib'],formula_id='spark.hg4.probe',
                                   detail='separate 2241-row stock vs HG4 preflight')
    for k in ('step1','step2_n'):
        if k == 'step2_n' and steps == 1:
            phases[k].update(peak_mib=None, status='covered_by_other_phase', detail='single step')
        elif basis != 'stock':
            phases[k].update(peak_mib=chosen[k], formula_id=f"spark.{cfg['version']}.{basis}.{k}", detail='Spark '+basis)
    if chosen['tail_extra_mib']:
        p = phases['video_decode_save']
        p['peak_mib'] += chosen['tail_extra_mib']
        p['spark_tail_mib'] = chosen['tail_extra_mib']
