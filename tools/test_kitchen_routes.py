# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU coverage for live, backend and pre-run Kitchen planning."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3-Sampling-Planner"
sys.path.insert(0, str(ROOT / 'runtime'))
import vram_plan as vr

PATHS = ('stock', 'rows_gpu', 'host')


def inputs(**options):
    return dict(dict(width=2560, height=1440, frames=124, text_tokens=605,
                     backend='Kitchen', normal_steps=20, final_layer_pregate=True,
                     total_vram_mib=16384), **options)


class KitchenRoutes(unittest.TestCase):
    def test_workflow_budget_edges(self):
        estimate = vr.build_plan(inputs())['kitchen_estimate']
        for i, path in enumerate(PATHS):
            required = estimate[path]['required_mib']
            for delta in (0, -1):
                with self.subTest(path=path, delta=delta):
                    total = required + delta
                    p = vr.build_plan(inputs(total_vram_mib=total))
                    e = p['kitchen_estimate']
                    expected = (PATHS + (None,))[i - delta]
                    self.assertEqual(e['active'], expected)
                    self.assertEqual(vr.rebuild(p, total)['kitchen_estimate'], e)
                    if expected is None:
                        self.assertEqual(p['fit_status'], vr.NO_FIT)
                        self.assertIsNone(p['selected'])
                        self.assertEqual(p['workflow_peak_mib'], estimate['host']['workflow_peak_mib'])
                        continue
                    self.assertEqual(p['selected']['kitchen_path'], expected)
                    for k in ('step1', 'step2_n'):
                        self.assertEqual(p['phases'][k]['peak_mib'], e[expected][k])
                    self.assertEqual(p['workflow_peak_mib'], e[expected]['workflow_peak_mib'])
                    buf = e['rows'] * 56 * 128 * 2 if expected == 'host' else 0
                    self.assertEqual(e[expected]['host_pinned_bytes'], buf)
                    self.assertEqual(p['ram_estimate']['kitchen_buffer_mib'], (buf+1048575)//1048576)
                    self.assertEqual(p['ram_estimate']['step1_free_check_mib'],
                                     12288 + (buf*5//2+1048575)//1048576)
                    check = vr.pre_run_check(p, vr.STAGE_STEP1, 128, total, None)
                    self.assertEqual(check['verdict'], vr.PRE_RUN_STOP)

    def test_history_and_headroom(self):
        p = vr.build_plan(inputs(spectrum_enabled=True, spectrum_history_slots=4))
        e = p['kitchen_estimate']
        base = vr.build_plan(inputs())['kitchen_estimate']
        self.assertEqual(e['history_mib'], (4 * e['rows'] * 5376 * 2 + 1048575) // 1048576)
        for k in PATHS:
            self.assertEqual(e[k]['step2_n'], base[k]['step2_n'] + e['history_mib'])
            self.assertEqual(e[k]['step1'], base[k]['step1'])
        other = vr.build_plan(inputs(use_user_headroom=False))['kitchen_estimate']
        for k in PATHS:
            self.assertEqual(base[k]['required_mib'] - other[k]['required_mib'], 2048)

    def test_other_phase_dominates(self):
        p = vr.build_plan(inputs(width=864, height=480, text_tokens=18000, total_vram_mib=65536))
        e = p['kitchen_estimate']
        self.assertEqual(len(set(e[k]['required_mib'] for k in PATHS)), 1)
        self.assertEqual(e['active'], 'stock')
        q = vr.build_plan(inputs(width=864, height=480, text_tokens=18000,
                                 total_vram_mib=e['stock']['required_mib']-1))
        self.assertIsNone(q['selected'])

    def test_spark_is_separate(self):
        p = vr.build_plan(inputs(backend='Spark'))
        self.assertNotIn('kitchen_estimate', p)
        self.assertNotIn('kitchen_path', p['selected'])
        self.assertEqual(p['spark_estimate']['active'], p['selected']['spark_path'])

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js for UI math')
    def test_live_estimator(self):
        cases = []
        for w, h, f in ((864,480,124), (1376,768,124), (1920,1088,124),
                        (2560,1440,124), (2560,1440,362)):
            for slots in (None, 0, 4):
                a = inputs(width=w, height=h, frames=f, spectrum_enabled=slots is not None,
                           spectrum_history_slots=slots or 0)
                est = vr.build_plan(a)['kitchen_estimate']
                for cap in [None, 16384] + [est[k]['required_mib']+d for k in PATHS for d in (0,-1)]:
                    cases.append(dict(a, total_vram_mib=cap))
        js = (ROOT / 'web/vram_plan_core.js').read_text('utf-8') + """
import fs from 'node:fs';
const [config, testCases] = JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(testCases.map(x=>{
    const p = buildPlan(config, x);
    return [p.kitchen_estimate, p.selected?.kitchen_path ?? null, p.workflow_peak_mib, p.ram_estimate];
})));
"""
        data = json.dumps([vr.load_calibration(), cases]).encode()
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            script = Path(d,'check.mjs')
            script.write_text(js, encoding='utf-8')
            result = subprocess.check_output(['node',str(script)],input=data)
        actual = json.loads(result)
        self.assertEqual(len(actual), len(cases))
        for c, row in zip(cases,actual):
            p = vr.build_plan(c)
            self.assertEqual(row, [p['kitchen_estimate'], (p['selected'] or {}).get('kitchen_path'),
                                   p['workflow_peak_mib'], p['ram_estimate']], c)
