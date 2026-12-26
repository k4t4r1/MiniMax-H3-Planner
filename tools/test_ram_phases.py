# SPDX-License-Identifier: GPL-3.0-or-later
"""RAM hints never influence the start check, the signature or route selection."""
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
sys.path.insert(0, str(ROOT))
from runtime import vram_plan as vr

BASE = dict(vr.load_calibration(ROOT / "runtime/vram_calibration.json"), kitchen_pool_reuse=True)
DISK = dict(BASE, ram_storage="disk")


def case(**opts):
    return dict(dict(width=864, height=480, frames=124, normal_steps=20,
                     backend="Spark", final_layer_pregate=True, text_vision_boundary={"active": True},
                     text_tokens=384, total_vram_mib=16384), **opts)


def matrix():
    for backend in ("Kitchen", "Spark"):
        for width, height in ((224,224), (864,480), (1376,768), (1920,1088), (2560,1440)):
            for f in (5, 73, 124, 362, 3592):
                for budget in (5000, 8500, 16384):
                    for enabled in (False, True):
                        yield case(backend=backend, width=width, height=height, frames=f,
                                   total_vram_mib=budget, spectrum_enabled=enabled)


class RamPhases(unittest.TestCase):
    def test_pregate_commit_only(self):
        prior = json.loads(json.dumps(DISK))
        prior['ram_phases']['prepare'].pop('pregate_private_base_mib')
        for backend in ('Kitchen', 'Spark'):
            for frames, rows, expected in ((311, 331200, 12064), (328, 349200, 12448),
                                           (362, 385200, 13248)):
                args = case(backend=backend, width=2560, height=1440, frames=frames,
                            text_tokens=44, normal_sampler='res_multistep',
                            total_vram_mib=16375, user_headroom_mib=2048)
                before = vr.build_plan(args, prior)
                after = vr.build_plan(args, DISK)
                self.assertEqual(after['layout']['video_rows'], rows)
                self.assertEqual(after['ram_estimate']['phases']['prepare']['private_mib'], expected)
                before['ram_estimate']['phases']['prepare']['private_mib'] = expected
                self.assertEqual(before, after)
                self.assertEqual(vr.rebuild(after, 16375, DISK)['ram_estimate'], after['ram_estimate'])

    def test_pregate_scope_and_peak(self):
        prior = json.loads(json.dumps(DISK))
        prior['ram_phases']['prepare'].pop('pregate_private_base_mib')
        for args, mode in ((case(), 'disk'),
                           (case(width=2560, height=1440, frames=328, final_layer_pregate=False), 'disk'),
                           (case(width=2560, height=1440, frames=328), 'auto'),
                           (case(width=2560, height=1440, frames=328), 'resident')):
            self.assertEqual(vr.build_plan(args, dict(DISK, ram_storage=mode)),
                             vr.build_plan(args, dict(prior, ram_storage=mode)))
        # Force the self-test peak to dominate, including the 110424-row diagnostic.
        enlarged = json.loads(json.dumps(DISK))
        enlarged['ram_phases']['prepare']['pregate_private_base_mib'] = 50000
        ram = vr.build_plan(case(), enlarged)['ram_estimate']
        self.assertEqual(ram['phases']['prepare']['private_mib'], 52496)
        self.assertEqual(ram['private_mib'], 52496)

    def test_runtime_storage_flag(self):
        class Allocator:
            def get_allocator_backend(self):
                return "cudaMallocAsync"
        for fast, disabled, expected in ((False, False, "auto"), (True, False, "disk"),
                                         (False, True, "resident"), (True, True, "resident")):
            mods = {"torch":types.SimpleNamespace(cuda=Allocator()), "comfy.cli_args":
                    types.SimpleNamespace(args=types.SimpleNamespace(fast_disk=fast,disable_fast_disk=disabled))}
            with patch.dict(sys.modules, mods):
                self.assertEqual(vr.load_calibration()["ram_storage"],expected)
        self.assertNotIn("ram_storage", BASE)

    def test_unchanged_execution(self):
        for inputs in matrix():
            a, b = (vr.build_plan(inputs, c) for c in (BASE, DISK))
            prev, ram = a.pop('ram_estimate'), b.pop('ram_estimate')
            self.assertEqual(a, b)
            for name in ('spill_bytes', 'spill_page_bytes', 'step1_free_check_mib',
                         'spectrum_mib', 'kitchen_buffer_mib'):
                self.assertEqual(prev[name],ram[name])
            for name in ('working_set_mib','private_mib'):
                self.assertEqual(ram[name],max(v[name] for v in ram['phases'].values()))
            self.assertEqual(ram['working_set_mib'], ram['base_mib'] + ram['kitchen_buffer_mib']
                             + ram['spill_allocator_mib'] + ram['spectrum_mib'])

    def test_legacy_scope(self):
        for changes in (dict(normal_steps=8), dict(first_frame=True,final_layer_pregate=False),
                        dict(last_frame=True,text_vision_boundary={"active":False,"reason":"off"}),
                        dict(video_decode_is_stream=False),dict(spectrum_enabled=True,spectrum_history_slots=5)):
            inputs = case(**changes)
            self.assertEqual(vr.build_plan(inputs,BASE),vr.build_plan(inputs,DISK))
        self.assertNotIn('phases',vr.build_plan(case(),dict(DISK,kitchen_pool_reuse=False))['ram_estimate'])

    def test_reference_hint(self):
        stub = types.ModuleType('runtime.references')
        stub.WARNING = 'Ref2VA'
        with patch.dict(sys.modules, {'runtime.references':stub}):
            def run(size, cpu=114):
                ref = dict(width=864, height=480, frames=124, label_and_wrapper_tokens=3,
                           prompt_tokens=384, items=[dict(kind="image", patches=405, blocks=1, rows=405)],
                           cpu_inputs=dict(unique_bytes=cpu * vr.MIB))
                return vr.build_plan(case(reference=ref),dict(DISK,ram_reference_bytes=size))
            origin = run(None)
            for size in (0, True, 19344*vr.MIB, 20000*vr.MIB):
                self.assertEqual(run(size),origin)
            changed = run(19346*vr.MIB)
            self.assertEqual(origin['signature'],changed['signature'])
            for field in ('working_set_mib','private_mib'):
                self.assertEqual(changed['ram_estimate'][field] - origin['ram_estimate'][field],-653)
                self.assertEqual(origin['ram_estimate'][field] - run(None, 1)['ram_estimate'][field],113)

    @unittest.skipUnless(shutil.which('node'), 'Node.js required')
    def test_preview(self):
        js = (ROOT / 'web/vram_plan_core.js').read_text('utf8') + """
import fs from "node:fs";
const [cal,cases] = JSON.parse(fs.readFileSync(0,"utf8"));
console.log(JSON.stringify(cases.map(i=>buildPlan(cal,i).ram_estimate)));
"""
        inputs = list(matrix())
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp)/'test.mjs'
            script.write_text(js,encoding='utf8')
            for mode in ('disk', 'resident', 'auto'):
                c = dict(BASE,ram_storage=mode)
                out = subprocess.check_output(['node',str(script)],input=json.dumps([c,inputs]).encode())
                results = json.loads(out)
                self.assertEqual(len(results),len(inputs))
                for x,row in zip(inputs,results):
                    self.assertEqual(row,vr.build_plan(x,c)['ram_estimate'],x)
