# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline parity, selection and fallback tests for the Kitchen small-layout estimates."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3-Sampling-Planner"
sys.path.insert(0, str(ROOT / "runtime"))
import vram_plan as vr

BASE = vr.load_calibration(ROOT / "runtime/vram_calibration.json")
POOL = dict(BASE, kitchen_pool_reuse=True)


def case(width=864, height=480, scale=1.0, **kw):
    return dict(dict(width=width, height=height, resolution_scale=scale, aspect_ratio="16:9",
                     portrait_mode=False, backend="Kitchen", frames=124, normal_steps=20,
                     final_layer_pregate=True, text_tokens=384, total_vram_mib=16384), **kw)


def edges():
    for w, h, scale in [(864,480,1.0), (1024,576,1.2), (1376,768,1.6), (1920,1088,2.25)]:
        for f in (107, 124, 141):
            row = case(w,h,scale,frames=f)
            k = vr.build_plan(row, POOL)['kitchen_estimate']
            for n in sorted({k[path]['required_mib'] for path in vr.kitchen_estimate.ORDER}):
                for delta in (-1,0,1):
                    yield dict(row, total_vram_mib=n+delta)
    for t in (383,384,385,2463,2464,2465):
        yield case(text_tokens=t) if t<1000 else case(1376,768,1.6,first_frame=True,last_frame=True,text_tokens=t)
    for r in (38981,38982,38983,43125,43126,43127):
        yield case(1376,768,1.6,text_tokens=r-38598)
    yield case(spectrum_enabled=True)
    yield case(normal_steps=8)
    yield case(first_frame=True)
    yield case(final_layer_pregate=False)


class KitchenLowRows(unittest.TestCase):
    def test_runtime_only(self):
        for backend in ("native", "cudaMallocAsync", None):
            cuda = types.SimpleNamespace(get_allocator_backend=lambda: backend)
            with patch.dict(sys.modules, torch=types.SimpleNamespace(cuda=cuda)):
                self.assertEqual(bool(vr.load_calibration().get("kitchen_pool_reuse")),
                                 backend == "cudaMallocAsync")
        self.assertNotIn('kitchen_pool_reuse', BASE)
        p = vr.build_plan(case(kitchen_pool_reuse=True), BASE)
        self.assertNotIn('low_rows', p['kitchen_estimate'])
        self.assertEqual(p['workflow_peak_mib'], 4574)

    def test_profile_bounds(self):
        for r in (15782,15783,15784,38981,38982,38983,43125,43126,43127):
            i = case(text_tokens=r-15399) if r<38000 else case(1376,768,1.6,text_tokens=r-38598)
            a, b = [vr.build_plan(i,c) for c in (BASE,POOL)]
            self.assertEqual(b['layout']['rows_estimate'], r)
            self.assertEqual('low_rows' in b['kitchen_estimate'], r<43126)
            if r>=43126:
                # Isolate the small-layout fit. The dense stock profile also
                # applies above this boundary and must leave both tiles alone.
                without_live = vr.build_plan(i, {k:v for k,v in POOL.items() if k != 'kitchen_stock_live'})
                for k in ('phases','kitchen_estimate','ram_estimate','selected','workflow_peak_mib'):
                    self.assertEqual(a[k],without_live[k],k)
                for path in ('rows_gpu','host'):
                    self.assertEqual(a['kitchen_estimate'][path],b['kitchen_estimate'][path])
                self.assertIn('stock_live',b['kitchen_estimate'])
        for opt in [dict(spectrum_enabled=True),dict(normal_steps=8),dict(first_frame=True),
                    dict(frames=141),dict(final_layer_pregate=False)]:
            self.assertFalse(vr.build_plan(case(**opt),POOL)['kitchen_estimate']['low_rows']['grouped'])
        for b in (case(backend='Spark'), case(backend='Spark',spectrum_enabled=True)):
            kitchen_only = {k:v for k,v in POOL.items() if k != "spark_low_rows"}
            self.assertEqual(vr.build_plan(b,BASE),vr.build_plan(b,kitchen_only))

    def test_route_ram_and_safety(self):
        for i in edges():
            p = vr.build_plan(i,POOL)
            k = p['kitchen_estimate']
            chosen = next((m for m in vr.kitchen_estimate.ORDER
                           if k[m]['required_mib']<=i['total_vram_mib']),None)
            self.assertEqual(k['active'],chosen,i)
            self.assertEqual(p['fit_status']==vr.NO_FIT,chosen is None,i)
            self.assertEqual(vr.rebuild(p,i['total_vram_mib'],POOL)['kitchen_estimate'], k)
            for m in vr.kitchen_estimate.ORDER:
                with patch.object(vr.kitchen_estimate,'ORDER',(m,)):
                    a,b = [vr.build_plan(i,c) for c in (BASE,POOL)]
                    for key in ('working_set_mib','private_mib'):
                        self.assertEqual(a['ram_estimate'][key],b['ram_estimate'][key],(m,key,i))
                    self.assertEqual(a['estimation_margin_mib'],b['estimation_margin_mib'])
                    self.assertEqual(a['budget_mib'],b['budget_mib'])

    def test_reference_component(self):
        policy = dict(version=BASE['reference_encode']['policy'], eligible=True, w2='enabled')
        ref = dict(items=[dict(kind='video',width=256,height=128,patches=405,blocks=1)],
                   memory_policy=policy)
        layout = dict(total_conditioning_tokens=4539, vision_patch_tokens=3933,
                      reference_images=9, reference_videos=3, image_count=9, image_tok=3933)
        def evaluate(obj,lay,profile):
            return vr.reference_encode_peak(POOL,obj,lay,vr.TEXT_VISION_A_ON_KEY,5386,profile)
        cfg = POOL['kitchen_low_rows']
        old,new = [evaluate(ref,layout,c) for c in (None,cfg)]
        self.assertEqual((old[0],new[0]),(4320,4256))
        for name in ('reference_vae','vision'):
            self.assertEqual(old[2]['peak_mib'][name],new[2]['peak_mib'][name])
        multi = dict(ref,items=ref['items'] * 2)
        before,after = [evaluate(multi,layout,c) for c in (None,cfg)]
        self.assertNotIn('vision_concat_bytes', new[2])
        self.assertEqual(after[2]['vision_concat_bytes'],241643520)
        self.assertEqual(after[2]['peak_mib']['vision']-before[2]['peak_mib']['vision'],256)
        self.assertEqual(after[0],4256)
        for obj,lay in [(dict(ref,memory_policy=dict(policy,w2='unknown')),layout),
                        (dict(ref,buffers=dict(stream_input_bytes_avoided=1)),layout),
                        (ref,dict(layout,total_conditioning_tokens=4145)),
                        (ref,dict(layout,total_conditioning_tokens=6636))]:
            self.assertEqual(evaluate(obj,lay,None),evaluate(obj,lay,cfg))

    @unittest.skipUnless(shutil.which("node"), "Node.js required for browser checks")
    def test_browser(self):
        cases = list(edges())
        js = (ROOT / "web/vram_plan_core.js").read_text("utf8") + """
import fs from "node:fs";
const [cal, cases] = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(i => {
    const p = buildPlan(cal, i);
    return [p.kitchen_estimate, p.fit_status, p.workflow_peak_mib, p.ram_estimate, budgetSuggestions(cal,i,p)];
})));
"""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"plans.mjs"
            file.write_text(js, encoding="utf8")
            rows = json.loads(subprocess.check_output(["node",str(file)],input=json.dumps([POOL,cases]).encode()))
        self.assertEqual(len(rows),len(cases))
        for i,row in zip(cases,rows):
            p=vr.build_plan(i,POOL)
            self.assertEqual(row,[p['kitchen_estimate'],p['fit_status'],p['workflow_peak_mib'],
                                  p['ram_estimate'],vr.budget_suggestions(POOL,i,p)],i)
