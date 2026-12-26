# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU tests for stock Kitchen lifetime and process RAM estimates."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / 'custom_nodes' / 'H3-Sampling-Planner'
sys.path.insert(0, str(ROOT))
from runtime import kitchen_estimate as ke, vram_plan as vr


class KitchenWorkspace(unittest.TestCase):
    def test_storage_layout(self):
        # Actual padded V length and K scale blocks on either side of CTA boundaries.
        for n, padded, blocks in ((384,384,6), (1024,1024,16), (1025,1152,9),
                                  (133998,134016,1047), (143430,143488,1121)):
            with self.subTest(rows=n):
                packed = 56 * (128 * (n+n+padded) + 4 * (32*((n+127)//128) + blocks*4 + 128))
                raw = 3 * 56 * 128 * n * 2
                norm = n * 5376 * 2
                w = ke.stock_workspace(n)
                self.assertEqual(w['quantize_bytes'], norm+raw+packed+56*4)
                self.assertEqual(w['reorder_bytes'], norm+packed+2*(raw//3))
                self.assertEqual(w['grouped_bytes'], 28*128*(2*n+5*min(n,4096)))
                self.assertEqual(w['extra_bytes']+w['grouped_bytes'],w['quantize_bytes'])

    def test_ceiling_and_tail(self):
        for rows in (15783, 76278, 133998, 143430, 393606):
            plan = ke.compare(rows, {'step1':dict(peak_mib=5000),'step2_n':dict(peak_mib=4999)},
                              None, 2048, 512)
            extra = plan['stock_workspace']['extra_bytes']
            billed = plan['stock']['extra_mib']*ke.MIB
            self.assertTrue(0 <= billed-extra < ke.MIB)
            self.assertEqual(plan['stock']['required_mib'], 7560+billed//ke.MIB)

    def ref_plan(self, size, unique=1):
        cpu = dict(unique_bytes=unique)
        if size is not None:
            cpu['checkpoint_bytes'] = size
        ref = dict(width=864, height=480, frames=124, label_and_wrapper_tokens=3, prompt_tokens=384,
                   items=[dict(kind='image', patches=405, blocks=1, rows=405)], cpu_inputs=cpu)
        stub = types.ModuleType('runtime.references')
        stub.WARNING = 'Ref2VA'
        with patch.dict(sys.modules, {'runtime.references':stub}):
            return vr.build_plan(dict(width=864,height=480,frames=124,reference=ref,
                                 text_tokens=384,backend='Kitchen',total_vram_mib=16384))

    def test_ref_checkpoint_window(self):
        origin = self.ref_plan(None)
        for size in (None, False, 0, 1, 19344*ke.MIB, 20000*ke.MIB, 19999*ke.MIB, 19346*ke.MIB):
            with self.subTest(size=size):
                q = self.ref_plan(size)
                adjustment = -653 if size==19346*ke.MIB else 0
                self.assertEqual(q['kitchen_estimate'], origin['kitchen_estimate'])
                self.assertEqual(q['selected'], origin['selected'])
                for key in ('working_set_mib','private_mib'):
                    self.assertEqual(q['ram_estimate'][key]-origin['ram_estimate'][key], adjustment)

    def test_unique_input_once(self):
        a, b = (self.ref_plan(None, n) for n in (1, 114*ke.MIB))
        for key in ('working_set_mib','private_mib'):
            self.assertEqual(b['ram_estimate'][key]-a['ram_estimate'][key],113)
        self.assertEqual(a['ram_estimate']['step1_free_check_mib'], b['ram_estimate']['step1_free_check_mib'])
        self.assertEqual(a['workflow_peak_mib'], b['workflow_peak_mib'])
