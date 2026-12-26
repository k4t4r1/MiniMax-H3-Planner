# SPDX-License-Identifier: GPL-3.0-or-later
"""Dense Kitchen workspace, launch guards, and agreement with preview."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'custom_nodes' / 'H3-Sampling-Planner'
sys.path.insert(0, str(ROOT / 'runtime'))
import vram_plan as vr

CAL = dict(vr.load_calibration(vr.CALIBRATION_PATH), kitchen_pool_reuse=True, ram_storage='disk')
STANDARD = dict(CAL, kitchen_stock_extent={k:v for k,v in CAL['kitchen_stock_extent'].items()
                                            if k != 'tiled_guard_mib'})
OLD = {k:v for k,v in CAL.items() if k != 'kitchen_stock_live'}


def case(**kwargs):
    return dict(dict(width=1376, height=768, frames=362, backend='Kitchen',
                     total_vram_mib=16384, text_tokens=44, normal_steps=20,
                     first_frame=True, last_frame=True, final_layer_pregate=True,
                     text_vision_boundary=dict(active=True, frame_w2=True)), **kwargs)


def matrix():
    for w,h in [(864,480),(1376,768),(1920,1088),(2560,1440)]:
        for f in (5,124,141,243,260,345,362,379):
            for i in range(4):
                yield case(width=w,height=h,frames=f,first_frame=bool(i&1),last_frame=bool(i&2))


class StockLive(unittest.TestCase):
    def test_shape(self):
        p = vr.build_plan(case(), CAL)
        lay = dict(p['layout'],cond_audio_rows=1206,rows_estimate=117024)
        ws = vr.kitchen_estimate.stock_workspace(117024)
        t = vr.kitchen_estimate.stock_live(CAL['kitchen_stock_live'],lay,ws,32)
        self.assertEqual(t['latent_bytes'],(24*107*48*86+32*2*603)*4)
        self.assertEqual(t['attention_bytes'],8815789920)
        self.assertEqual(t['conditioning_bytes'],2124*10240+2064*384+1206*128)
        self.assertEqual(t['residual_bytes'],117024*5376*2)
        self.assertEqual(t['rope_bytes'],117024*(96*4+48*4*2))
        self.assertEqual((t['step1'],t['step2_n']),(11424,11520))

    def test_isolation(self):
        for i in matrix():
            a,b = (vr.build_plan(i,c) for c in (OLD,STANDARD))
            r,t = a['kitchen_estimate'],b['kitchen_estimate']
            if 'stock_live' not in t:
                self.assertEqual(a,b)
                continue
            self.assertNotEqual(a['signature'],b['signature'])
            for key in ('host','rows_gpu','stock_workspace'):
                self.assertEqual(r[key],t[key])
            for phase in ('step1','step2_n'):
                self.assertEqual(t['stock'][phase],min(r['stock'][phase],t['stock_live'][phase]))
            for phase in set(a['phases']) - {'step1','step2_n'}:
                self.assertEqual(a['phases'][phase],b['phases'][phase])
            if t['basis']==r['basis']:
                for key in ('private_mib','working_set_mib','step1_free_check_mib'):
                    self.assertEqual(a['ram_estimate'][key],b['ram_estimate'][key],i)
            self.assertEqual(t,vr.rebuild(b,i['total_vram_mib'],STANDARD)['kitchen_estimate'])

    def test_fallback(self):
        for change in (dict(normal_steps=8),dict(normal_sampler='euler'),dict(spectrum_enabled=True),
                       dict(text_vision_boundary=dict(active=True)),dict(video_decode_is_stream=False),
                       dict(backend='Spark'),dict(frames=379),dict(final_layer_pregate=False),
                       dict(width=2592,height=1440)):
            i=case(**change)
            self.assertEqual(vr.build_plan(i,OLD),vr.build_plan(i,CAL),change)
        self.assertEqual(*[vr.build_plan(case(),dict(c,kitchen_pool_reuse=False)) for c in (OLD,CAL)])

    def test_budget(self):
        n=vr.build_plan(case(),CAL)['kitchen_estimate']['stock']['required_mib']
        for delta,chosen in [(-1,'rows_gpu'),(0,'stock'),(1,'stock')]:
            p=vr.build_plan(case(total_vram_mib=n+delta),CAL)
            self.assertEqual(p['selected']['kitchen_path'],chosen)
            self.assertEqual(p['estimation_margin_mib'],512)
            self.assertEqual(p['kitchen_estimate']['stock']['budget_left_mib'],delta)

    def test_wide_kitchen(self):
        prior = {k:v for k,v in STANDARD.items() if k != 'kitchen_stock_extent'}
        for w,h,path,expected in [(1536,864,'stock',13504),(1920,1088,'rows_gpu',20384),
                                  (2560,1440,'host',34816),(1440,2560,'host',34816)]:
            i=case(width=w,height=h,first_frame=False,last_frame=False)
            p=vr.build_plan(i,STANDARD)['kitchen_estimate']
            self.assertEqual(p['active'],path)
            self.assertTrue(p['stock_live']['extrapolated'])
            self.assertEqual(p['stock']['step2_n'],expected)
            for total in (16384,49152):
                a,b=[vr.build_plan(dict(i,total_vram_mib=total),c) for c in (prior,STANDARD)]
                for k in ('rows_gpu','host','stock_workspace'):
                    self.assertEqual(a['kitchen_estimate'][k],b['kitchen_estimate'][k])
                if a['kitchen_estimate']['active']==b['kitchen_estimate']['active']:
                    for k in ('working_set_mib','private_mib','step1_free_check_mib'):
                        self.assertEqual(a['ram_estimate'][k],b['ram_estimate'][k])

    def test_grouped_wide(self):
        for f,g,h in [(311,13216,8672),(328,13824,9056),(362,15104,9824)]:
            for reserve in (2048,4096,8192):
                i=case(width=2560,height=1440,frames=f,first_frame=False,last_frame=False,
                       user_headroom_mib=reserve,total_vram_mib=16375)
                p,q=[vr.build_plan(i,c) for c in (STANDARD,CAL)]
                x,y=p['kitchen_estimate'],q['kitchen_estimate']
                self.assertEqual(x['stock'],y['stock'])
                self.assertEqual(y['rows_gpu']['step2_n'],g)
                self.assertEqual(y['host']['step2_n'],h)
                self.assertEqual(q['phases']['step2_n']['peak_mib'],y[y['basis']]['step2_n'])
                if x['basis']==y['basis']:
                    for key in ('working_set_mib','private_mib','step1_free_check_mib'):
                        self.assertEqual(p['ram_estimate'][key],q['ram_estimate'][key])
                self.assertEqual(y,vr.rebuild(q,16375,CAL)['kitchen_estimate'])
                self.assertNotIn('tiled_prior_mib',vr.build_plan(dict(i,last_frame=True),CAL)['kitchen_estimate'])

    def test_guard_and_routing(self):
        unguarded = dict(CAL, kitchen_stock_extent=dict(CAL['kitchen_stock_extent'],tiled_guard_mib=0))
        for f,mode,left in [(311,'rows_gpu',599),(328,'host',-9)]:
            i=case(width=2560,height=1440,frames=f,first_frame=False,last_frame=False,
                   user_headroom_mib=2048,total_vram_mib=16375)
            a,b=[vr.build_plan(i,c)['kitchen_estimate'] for c in (unguarded,CAL)]
            self.assertEqual(a['active'],'rows_gpu')
            self.assertEqual(b['active'],mode)
            self.assertEqual(a['stock'],b['stock'])
            self.assertEqual(b['rows_gpu']['budget_left_mib'],left)
            for route in ('rows_gpu','host'):
                for phase in ('step1','step2_n'):
                    self.assertEqual(b[route][phase],a[route][phase]+32)
            for delta in (-1,0,1):
                p=vr.build_plan(dict(i,total_vram_mib=b['rows_gpu']['required_mib']+delta),CAL)
                self.assertEqual(p['kitchen_estimate']['active'],'host' if delta<0 else 'rows_gpu')
                self.assertEqual(p['estimation_margin_mib'],512)

    def test_conditioning_boundary(self):
        prior = {k:v for k,v in CAL.items() if k != 'kitchen_stock_extent'}
        for tok in (383,384,385,2048):
            i=case(width=2560,height=1440,frames=124,first_frame=False,last_frame=False,text_tokens=tok)
            a,b=[vr.build_plan(i,c) for c in (prior,CAL)]
            k=b['kitchen_estimate']
            self.assertEqual(k['rows'],133998+tok-384)
            self.assertEqual(k['stock_live']['conditioning_bytes'],tok*10240)
            self.assertEqual(k['stock_live'].get('extrapolated',False),tok>384)
            if tok<=384:
                self.assertEqual(a,b)
            else:
                self.assertNotIn('stock_live',a['kitchen_estimate'])
                self.assertLess(k['stock']['step2_n'],a['kitchen_estimate']['stock']['step2_n'])

    @unittest.skipUnless(shutil.which('node'),'Node.js required')
    def test_preview(self):
        cases=list(matrix())+[case(total_vram_mib=m) for m in (6400,10000,13000,14000)]
        cases.extend(case(width=2560,height=1440,total_vram_mib=m) for m in (16384,24576,49152))
        cases.extend(case(width=2560,height=1440,frames=f,total_vram_mib=m,
                          first_frame=False,last_frame=False,user_headroom_mib=2048)
                     for f in (311,328) for m in (16375,16383,16384,16385))
        script=(ROOT/'web/vram_plan_core.js').read_text('utf8')+"""
import fs from 'node:fs';
const [cal,inputs]=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(inputs.map(i=>{
    const p=buildPlan(cal,i);
    return [p.kitchen_estimate,p.ram_estimate,p.workflow_peak_mib,p.fit_status];
})));
"""
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'compare.mjs'
            f.write_text(script,encoding='utf8')
            out=json.loads(subprocess.check_output(['node',str(f)],input=json.dumps([CAL,cases]).encode()))
        self.assertEqual(len(out),len(cases))
        for i,row in zip(cases,out):
            p=vr.build_plan(i,CAL)
            self.assertEqual(row,[p['kitchen_estimate'],p['ram_estimate'],p['workflow_peak_mib'],p['fit_status']],i)
