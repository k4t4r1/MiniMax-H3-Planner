# SPDX-License-Identifier: GPL-3.0-or-later
"""Guide length, release topology, memory estimates and fallback. No GPU needed."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'custom_nodes' / 'H3-Sampling-Planner'))
from runtime import vram_plan as vr


def record(seconds, idx=0, frames=124, channels=2, sr=48000, extra=0):
    shape = (1, channels, int(seconds * sr) + extra)
    return ag.guide_record(dict(waveform=types.SimpleNamespace(shape=shape), sample_rate=sr), idx, frames)


def case(seconds=3, images=False, **opts):
    args = dict(width=864, height=480, frames=124, first_frame=images, last_frame=images,
                text_tokens=44, total_vram_mib=16384, final_layer_pregate=True,
                audio_order=dict(calibrated=True, order='release before save'),
                text_vision_boundary=dict(active=True, frame_w2=images, guide_release=True))
    args.update(opts)
    args.setdefault('audio_guide', record(seconds, frames=args['frames']))
    return args


class GuidePhases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global ag
        import numpy  # resampling rounds to float32
        stub = types.ModuleType('comfy_api.latest')
        stub.io = types.SimpleNamespace(Custom=lambda name: name, ComfyNode=object)
        import importlib.util
        spec = importlib.util.spec_from_file_location('runtime.guide_test', Path(vr.__file__).with_name('audio_guide.py'))
        ag = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'comfy_api.latest': stub}):
            spec.loader.exec_module(ag)
        cls.cal = dict(vr.load_calibration(vr.CALIBRATION_PATH), kitchen_pool_reuse=True, ram_storage='disk')
        cls.old = {k: v for k, v in cls.cal.items() if k != 'audio_guide_phases'}

    def setUp(self):
        stub = patch.object(vr, '_audio_guide_mod', return_value=ag)
        stub.start()
        self.addCleanup(stub.stop)

    def test_chain(self):
        graph = {}
        def node(name, kind, **inputs):
            graph[name] = dict(class_type=kind, inputs=inputs)
        node('p', 'H3SamplingPlanner')
        node('w', 'H3QwenVBARRangeW2', enabled=True, backend='stock_guarded_sweep')
        node('l', 'H3QwenVBARWatermarkLimit', clip=['w', 0])
        node('t', 'H3TextVisionBoundary', clip=['l', 0])
        node('i', 'MiniMaxH3ImageToVideo', clip=['t', 0])
        node('q', 'H3QwenPhaseVBARRelease', conditioning=['i', 0])
        node('r', 'H3StrictConditioningPhaseRelease', conditioning=['q', 0],
             qwen_release_report=['q', 1], latent=['i', 1])
        node('v', 'VAEDecodeAudio', vae=['a', 0])
        node('a', 'VAELoader')
        node('g', 'H3AudioGuide', audio_guide=['p', 8], positive=['r', 0],
             latent=['r', 1], audio_vae=['a', 0])
        node('b', 'BasicGuider', conditioning=['g', 0])
        for images in (False, True):
            self.assertTrue(vr.guide_boundary_of(graph, 'p', images)['guide_release'])
            self.assertNotIn('guide_release', vr.guide_boundary_of(graph, 'other', images))
        for name, key in [('g', 'positive'), ('g', 'audio_vae'), ('b', 'conditioning'),
                          ('w', 'enabled'), ('r', 'qwen_release_report'), ('q', 'conditioning')]:
            with patch.dict(graph[name]['inputs'], {key: None}):
                self.assertNotIn('guide_release', vr.guide_boundary_of(graph, 'p', True))

    def test_unchanged_fallback(self):
        for backend in ('Kitchen', 'Spark'):
            for opt in [dict(audio_guide=None), dict(normal_steps=4), dict(spectrum_enabled=True),
                        dict(text_vision_boundary=dict(active=True)), dict(final_layer_pregate=False),
                        dict(audio_order=None), dict(video_decode_is_stream=False),
                        dict(audio_guide=record(3, channels=4)), dict(audio_guide=dict(record(3), rows=244))]:
                args = case(backend=backend, **opt)
                self.assertEqual(vr.build_plan(args, self.old), vr.build_plan(args, self.cal), opt)
            args = case(backend=backend)
            self.assertIsNone(vr._guide_profile(self.cal, dict(vr.normalize_inputs(args, self.cal), audio_guide={'rows': 240})))
            self.assertEqual(*[vr.build_plan(args, dict(c, kitchen_pool_reuse=False)) for c in (self.old, self.cal)])

    def test_lengths_and_limit(self):
        for rate in (22050, 32000, 44100, 48000):
            exact = record(30, sr=rate)
            p = vr.build_plan(case(audio_guide=exact), self.cal)
            self.assertEqual(p['layout']['cond_audio_rows'], 414)
            self.assertEqual(exact['latent_frames_full'], 1200)
            self.assertEqual(p['audio_guide_input_limit']['status'], 'inside')
            over = vr.build_plan(case(audio_guide=record(30, sr=rate, extra=1)), self.cal)
            self.assertEqual(over['audio_guide_input_limit']['status'], 'over')
            self.assertIsNotNone(over['block_reason'])
        self.assertTrue(ag.support_of(600)['status'] != ag.support_of(601)['status'])
        self.assertEqual(record(15, idx=-100)['rows'], 334)

    def test_independent_phases(self):
        for backend in ('Spark', 'Kitchen'):
            for images in (True, False):
                def plan(t, idx):
                    return vr.build_plan(case(backend=backend, images=images, audio_guide=record(t, idx)), self.cal)
                a, b, c = plan(15, 0), plan(30, 0), plan(30, 24)
                self.assertLess(a['phases'][vr.AUDIO_GUIDE_PHASE]['peak_mib'], b['phases'][vr.AUDIO_GUIDE_PHASE]['peak_mib'])
                self.assertEqual(a['layout'], b['layout'])
                self.assertEqual(b['layout']['rows_estimate'] - c['layout']['rows_estimate'], 80)
                self.assertEqual(b['phases'][vr.AUDIO_GUIDE_PHASE], c['phases'][vr.AUDIO_GUIDE_PHASE])
                for k in ('step1', 'step2_n', 'video_decode_save', 'text_vision_encode'):
                    self.assertEqual(a['phases'][k]['peak_mib'], b['phases'][k]['peak_mib'])
                self.assertNotEqual(a['signature'], b['signature'])
                self.assertEqual(vr.rebuild(b, 16384, self.cal)['signature'], b['signature'])
                self.assertEqual(b['workflow_peak_mib'], max(x['peak_mib'] or 0 for x in b['phases'].values()))

    def test_guard(self):
        for t in (1, 3, 15, 30):
            args = case(t)
            old, new = [vr.build_plan(args, c) for c in (self.old, self.cal)]
            self.assertEqual(new['ram_estimate']['step1_free_check_mib'], old['ram_estimate']['step1_free_check_mib'])
            for free in (0, 3000, 6200, 12600):
                check = lambda p, c: vr.pre_run_check(p, 'planner_node', free, 16384, 200, c)['audio_guide_encode']
                self.assertEqual(check(old, self.old), check(new, self.cal))
            need = ag.encode_audio_model(40*t)['increment_mib']
            for delta, expected in ((-1, 'stop'), (0, 'warn'), (511, 'warn'), (512, 'ok')):
                self.assertEqual(ag.pre_encode_check(40*t, need+delta, 999, 0)['verdict'], expected)

    def test_ram_lifetimes(self):
        for channels, rate in ((1, 32000), (2, 44100), (2, 48000)):
            g = record(30, idx=24, channels=channels, sr=rate)
            args = case(audio_guide=g)
            ram = vr.build_plan(args, self.cal)['ram_estimate']
            self.assertEqual(ram['guide_input_bytes'], 30*rate*channels*4)
            self.assertEqual(ram['guide_resampled_bytes'], 30*32000*channels*4 if rate != 32000 else 0)
            self.assertEqual(ram['guide_latent_bytes'], 167*32*2*4)
            phases = ram['phases']
            for k in ('working_set_mib', 'private_mib'):
                self.assertGreaterEqual(phases['prepare'][k], phases[vr.AUDIO_GUIDE_PHASE][k])
                self.assertEqual(ram[k], max(x[k] for x in phases.values()))
            for storage in ('auto', 'resident'):
                other = vr.build_plan(args, dict(self.cal, ram_storage=storage))['ram_estimate']
                self.assertNotIn('guide_profile', other)

    def test_guide_aware_alternative(self):
        args = case(15, True, width=1376, height=768, aspect_ratio='16:9',
                    resolution_scale=1.6, portrait_mode=False, total_vram_mib=6200,
                    user_headroom_mib=2048, use_user_headroom=True)
        p = vr.build_plan(args, self.cal)
        self.assertEqual(p['fit_status'], vr.NO_FIT)
        offer = vr.budget_suggestions(self.cal, args, p, guide_for_frames=lambda f: record(15, frames=f))
        alt = offer['keep_duration']
        self.assertEqual(alt['frames'], 124)
        q = vr.build_plan(dict(args, **{k: alt[k] for k in ('width', 'height', 'resolution_scale')}), self.cal)
        self.assertEqual(alt['peak_mib'], q['workflow_peak_mib'])
        self.assertLessEqual(alt['peak_mib'] + 2048 + 512, 6200)
        self.assertEqual(q['layout']['cond_audio_rows'], 414)
