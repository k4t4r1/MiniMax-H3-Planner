# SPDX-License-Identifier: GPL-3.0-or-later
"""Planner-side status. Keep diagnostic information out of numerical plan signatures."""
import functools
import inspect
import logging
import time
from . import environment_check as ec, vram_plan

LABELS = {'stock':'Spark 標準', 'rows_gpu':'GPU内分割', 'host':'RAM退避', 'kitchen':'Kitchen'}


@functools.lru_cache(maxsize=4)
def _api(backend, epoch):
    from . import upstream
    upstream.check(require_embedding=False)
    from comfy.ldm.modules import attention
    if not callable(getattr(attention, 'attention_comfy_kitchen_int8', None)):
        raise RuntimeError('Missing Kitchen INT8 attention API')
    if backend == 'Kitchen':
        from comfy_kitchen import sage_attention as ck
        inspect.signature(ck.PrequantizedInt8Attention).bind(
            q=None, k=None, v=None, q_scale=None, k_scale=None, v_scale=None,
            original_head_dim=128, input_dtype=None, attention_scale=None, cta_k=None, attn_mask=None)
        inspect.signature(ck.int8_attention_from_prequantized).bind(None)
    if backend == 'Spark':
        from comfy_extras import nodes_sparse_attention as sparse
        inspect.signature(sparse.apply_block_sparse_attention).bind(
            None, tau=1.3, topk_ratio=.2, vsa=False, spark_attn=True, start_percent=0.,
            end_percent=1., min_tokens=12288, dense_blocks=(), sink_conditioning='exact_kv_and_rows',
            extra_tokens=0, verbose=True)


def _validate(mode, rows):
    try:
        from . import spark_hg4
    except (ImportError, OSError) as exc:
        logging.warning('H3 Planner: cannot load Spark HG4: %s', exc)
        return None
    try:
        spark_hg4.check_contract()
        spark_hg4._layout(rows)
        return spark_hg4.validate(mode)
    except spark_hg4.SparkContractError as exc:
        logging.warning('H3 Planner: preflight rejected %s: %s', mode, exc)
        return None


def inspect_plan(plan, inputs, cal, block, check, cpu, retry_check, repeated=False):
    start = time.perf_counter()
    backend = plan['backend']
    checks = []
    def note(label, status, detail):
        checks.append(dict(label=label, status=status, detail=detail))
    def mode_of(p):
        return ((p.get('selected') or {}).get('spark_path') if backend == 'Spark' else 'kitchen')
    sheet = dict(backend=backend, mode=mode_of(plan), spectrum=plan['spectrum_enabled'],
                 device='CPU' if cpu else '', versions=dict(ec._platform_info()), checks=checks,
                 source='none', checked_at='', seconds=0)
    if backend == 'Kitchen':
        sheet['kitchen_path'] = (plan.get('selected') or {}).get('kitchen_path')
    if not cpu:
        import torch
        if torch.cuda.is_initialized():
            sheet['device'] = torch.cuda.get_device_name(torch.cuda.current_device())
    try:
        _api(backend, ec.epoch())
        if sheet.get('kitchen_path') == 'stock':
            from comfy.ldm.modules.attention import attention_comfy_kitchen_int8
            from comfy.ldm.minimax.model import Attention
            if not callable(getattr(attention_comfy_kitchen_int8, 'container_function', None)):
                raise RuntimeError('Missing Kitchen container consumer')
            inspect.signature(Attention.forward).bind(None, None, rope_freqs=None, transformer_options={})
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        logging.error('H3 Planner: incompatible API: %s', exc)
        note('演算API','failed','必要な関数または引数を確認できません。起動ログを確認してください。')
        block = block or '演算APIの互換性を確認できません。'
    else:
        note('演算API','pass', backend+' と H3-Optimizations の接続')
    # Planner.execute already required the Spectrum bridge when requested.
    if plan['spectrum_enabled']:
        note('Spectrum','pass','連携APIを確認。予測直前の空き確認は別途行います。')
    for name in inputs.get('disabled_spark_paths', ()):
        note(LABELS[name],'failed','この要求の事前検査で対象外')
    while not block and not cpu and mode_of(plan) in ('rows_gpu', 'host'):
        mode = mode_of(plan)
        proof = _validate(mode, plan['spark_estimate']['rows'])
        if proof:
            plan['spark_device_check'] = proof
            last = ec.last_check()
            sheet.update(source=last['source'], checked_at=last['checked_at'])
            if last['driver']:
                sheet['versions']['NVIDIA'] = last['driver']
            note(LABELS[mode], 'pass' if last['source']=='fresh' else 'cached',
                 '純正と部分一致（2,241行 × 2回、Attention・K平均・Vスケール）')
            if mode == 'host':
                note('RAM退避・復元',checks[-1]['status'],'登録・転送・解除')
            break
        note(LABELS[mode], 'failed', '互換性または部分一致を確認できません。')
        if repeated:
            block = '同じ要求内で検査結果が変わりました。再実行してください。'
            break
        # Only clean contract/bit rejections can reach this branch. Never
        # recover from a CUDA/API execution failure or an uncertain release.
        inputs['disabled_spark_paths'] = [*inputs.get('disabled_spark_paths', ()), mode]
        pg = plan['final_layer_pregate']
        plan = vram_plan.build_plan(inputs, cal)
        plan['final_layer_pregate'] = pg
        sheet['mode'] = mode_of(plan)
        check = None
        if plan['fit_status'] in vram_plan.BLOCKING_STATUSES or not sheet['mode']:
            block = '環境チェック後、予算内で使えるSpark経路がありません。'
            break
        check = retry_check(plan)
        plan['pre_run_check'] = check
        if check['verdict'] in (vram_plan.PRE_RUN_STOP, vram_plan.PRE_RUN_UNAVAILABLE_STOP):
            block = vram_plan.pre_run_text(check)
    if cpu:
        note('GPU動作確認','pending','CPUモードのため未実施')
    elif block:
        note('GPU動作確認','skipped','処理を停止しました。')
    elif backend == 'Kitchen':
        note('Kitchen', 'pass', '演算APIを確認。生成結果の比較はこの検査に含みません。')
    elif sheet['mode'] not in ('host','rows_gpu'):
        note('分割の一致試験','skipped','選択した経路では不要です。')
    sheet['seconds'] = round(time.perf_counter()-start, 6)
    return plan, block, check, sheet
