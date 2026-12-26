# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference pack planning, with independent CPU-only inputs and no model loads."""
from copy import deepcopy
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3-Sampling-Planner"
sys.path.insert(0, str(ROOT))
from runtime import vram_plan as vp

CAL = dict(vp.load_calibration(ROOT / "runtime/vram_calibration.json"),
           kitchen_pool_reuse=True, ram_storage="disk")
PREVIOUS = dict(CAL, reference_phases=None)


def case(images=9, videos=3, stream=False, backend='Kitchen', width=864, height=480):
    items = []
    for _ in range(images):
        items.append(dict(kind='image', rows=405, blocks=1, patches=405, frames=1,
                          width=864, height=480, input_frames=1, samples=1))
    for _ in range(videos):
        items.append(dict(kind='video', rows=544, blocks=3, patches=96, frames=56,
                          width=256, height=128, input_frames=56, samples=5))
    policy = dict(version='ref_vae_w1_embedding_v1', eligible=True, w2='enabled', trim=True)
    inputs = images * 864 * 480 * 12
    video = videos * 256 * 144 * 56 * 12
    if stream:
        policy.update(mlp_guard='stream-mlp-v2')
    buffers = dict(resized_pictures_cpu_bytes=inputs, sampled_videos_cpu_bytes=videos*5*256*128*12,
                   padded_copies_cpu_bytes=videos*6*256*128*12, reference_latents_fp32_bytes=0,
                   last_resized_video_cpu_bytes=0 if stream or not videos else 56*256*128*12,
                   max_lanczos_stack_with_previous_cpu_bytes=56*256*128*12 if videos else 0)
    if stream:
        buffers.update(stream_input_bytes_avoided=video, largest_stream_clip_bytes=56*256*128*12)
    ref = dict(width=width, height=height, frames=124, items=items, prompt_tokens=444,
               label_and_wrapper_tokens=images*8+videos*30, memory_policy=policy, buffers=buffers,
               cpu_inputs=dict(unique_bytes=inputs+(0 if stream else video)))
    return dict(width=width,height=height,frames=124,normal_steps=20,backend=backend,
                final_layer_pregate=True,text_vision_boundary=dict(active=True),
                text_tokens=444,total_vram_mib=16384,reference=ref)


class ReferencePhases(unittest.TestCase):
    def setUp(self):
        # The planner only reads WARNING. Leave the ComfyUI extension unimported.
        stub = types.ModuleType('runtime.references')
        stub.WARNING = 'Ref2VA'
        scope = patch.dict(sys.modules, {'runtime.references':stub})
        scope.start()
        self.addCleanup(scope.stop)

    def test_pack_required(self):
        with self.assertRaises(ValueError):
            vp.build_plan(case(0,0), CAL)

    def test_layout_and_live_checks(self):
        for b in ('Kitchen','Spark'):
            for i,j in ((1,0),(9,0),(0,1),(0,2),(0,3),(3,2),(9,3)):
                for stream in ([False,True] if j else [False]):
                    req=case(i,j,stream,b)
                    saved=deepcopy(req)
                    q=vp.build_plan(req,CAL)
                    baseline=vp.build_plan(req,PREVIOUS)
                    self.assertEqual(req,saved)
                    self.assertEqual(q['layout'],baseline['layout'])
                    self.assertEqual(q['layout']['ref_img_rows'],405*i+544*j)
                    self.assertEqual(q['layout']['vision_blocks'],i+3*j)
                    self.assertEqual(q['layout']['total_conditioning_tokens'],444+413*i+126*j)
                    self.assertEqual(q['budget_mib'],baseline['budget_mib'])
                    self.assertEqual(q['estimation_margin_mib'],baseline['estimation_margin_mib'])
                    self.assertEqual(q['ram_estimate']['step1_free_check_mib'],
                                     baseline['ram_estimate']['step1_free_check_mib'])
                    self.assertEqual(q['workflow_peak_mib'],max(z['peak_mib'] or 0 for z in q['phases'].values()))
                    self.assertEqual(q['signature'],vp.rebuild(q,16384,CAL)['signature'])
                    self.assertNotEqual(q['signature'],baseline['signature'])
                    self.assertIn('reference_profile',q['ram_estimate'])

    def test_fallback(self):
        for opts in (dict(spectrum_enabled=True),dict(normal_steps=8),dict(final_layer_pregate=False),
                     dict(text_vision_boundary=dict(active=False,reason="disabled"))):
            req=dict(case(),**opts)
            self.assertEqual(vp.build_plan(req,CAL),vp.build_plan(req,PREVIOUS))
        for key,value in [('eligible',False),('w2','unknown'),('version','unrecognized')]:
            req=case()
            req['reference']['memory_policy'][key]=value
            self.assertEqual(vp.build_plan(req,CAL),vp.build_plan(req,PREVIOUS))
        req=case()
        self.assertEqual(vp.build_plan(req,dict(CAL,kitchen_pool_reuse=False)),
                         vp.build_plan(req,dict(PREVIOUS,kitchen_pool_reuse=False)))

    def test_large_text_with_small_structural_layout(self):
        # The step 1 coverage note can outlive the short-rows profile.
        for backend in ('Kitchen', 'Spark'):
            req=case(images=1,videos=0,backend=backend,width=512,height=288)
            req['frames']=req['reference']['frames']=5
            req['text_tokens']=req['reference']['prompt_tokens']=44500
            q=vp.build_plan(req,CAL)
            self.assertGreater(q['layout']['rows_estimate'],43126)
            self.assertLess(q['layout']['layout_rows_for_coverage'],8994)
            self.assertEqual(q['fit_status'],vp.NO_FIT)

    def test_resize_and_display_accounting(self):
        for backend in ('Kitchen', 'Spark'):
            req=case(3,2,True,backend)
            buf=req['reference']['buffers']
            buf['max_lanczos_stack_with_previous_cpu_bytes']=8*1024**3
            r=vp.build_plan(req,CAL)['ram_estimate']
            self.assertGreaterEqual(r['phases']['prepare']['working_set_mib'],8192)
            self.assertGreaterEqual(r['reference_staging_mib'],8192)
            self.assertEqual(r['base_mib'], r['base_mib_before_reference']+r['reference_input_mib']
                             +r['reference_overhead_mib']+r['checkpoint_delta_mib'])

    def test_disabled_calibration_and_no_disk_hint(self):
        for backend in ('Kitchen','Spark'):
            req=case(0,2,True,backend)
            for key in ('cpu_inputs','buffers'):
                alt=deepcopy(req)
                alt['reference'].pop(key)
                self.assertEqual(vp.build_plan(alt,CAL),vp.build_plan(alt,PREVIOUS))
            for mode in ('auto','resident'):
                r=vp.build_plan(req,dict(CAL,ram_storage=mode))['ram_estimate']
                self.assertNotIn('reference_context_credit_mib',r)

    def test_memory_stages_and_stream_floor(self):
        for j in (1,2,3):
            q=vp.build_plan(case(videos=j,stream=True),CAL)
            t=q['phases']['text_vision_encode']
            details=t['detail']
            self.assertTrue(details['mlp_reuse_required'])
            self.assertGreaterEqual(details['reserved_mib']['llm']*1048576,
                                    details['llm_live_bytes']+details['pool_bytes'])
            self.assertEqual(t['peak_mib'],max(details['peak_mib'].values()))
            ram=q['ram_estimate']
            self.assertEqual(ram['reference_input_mib'],43)
            for field in ('working_set_mib','private_mib'):
                self.assertEqual(ram[field],max(z[field]for z in ram['phases'].values()))

    def test_automatic_width_budget(self):
        req=case(stream=True)
        req['reference']['auto_size']={'status':'unavailable'}
        self.assertEqual(vp.build_plan(req,CAL),vp.build_plan(req,PREVIOUS))

    def test_kitchen_stream_retains_guarded_mlp_estimate(self):
        for tokens in (380, 520, 1900, 3000, 8000):
            req=case(9,3,True)
            req['text_tokens']=req['reference']['prompt_tokens']=tokens
            a=vp.build_plan(req,PREVIOUS)
            b=vp.build_plan(req,CAL)
            phase='text_vision_encode'
            self.assertEqual(a['phases'][phase],b['phases'][phase])
            self.assertTrue(b['phases'][phase]['detail']['mlp_reuse_required'])

    def test_standard_workspace_and_split(self):
        for w,h,limit in ((1920,1088,8664),(2560,1440,13744)):
            q=vp.build_plan(case(width=w,height=h),CAL)
            stock=q['kitchen_estimate']['stock']
            self.assertGreaterEqual(stock['step2_n'],limit)
            self.assertLess(stock['step2_n'],limit+256)
            for key in ('stock','host','rows_gpu'):
                route=q['kitchen_estimate'][key]
                self.assertEqual(route['required_mib'],route['workflow_peak_mib']+
                                 q['estimation_margin_mib']+q['user_headroom_mib'])
            low=vp.build_plan(dict(case(width=w,height=h),total_vram_mib=2048),CAL)
            self.assertEqual(low['fit_status'],vp.NO_FIT)

if __name__=='__main__':
    unittest.main()
