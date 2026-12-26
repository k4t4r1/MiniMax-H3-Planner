# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-phase precision, memory guards, and duration boundaries."""
import unittest

from test_spark_low_rows import case, vr, BASE, POOL, ORDER


def sample(scale, frames, aspect='16:9', **kwargs):
    w, h = vr.nearest_dimensions(POOL, aspect, scale, False)
    return case(width=w, height=h, frames=frames, resolution_scale=scale, aspect_ratio=aspect, **kwargs)


class SparkPhaseBoundaries(unittest.TestCase):
    def test_largest_sequential_test_rounding(self):
        # The requested test overtakes the fixed largest test (110424 rows).
        peaks = []
        for frames in (107, 124, 141):
            plan = vr.build_plan(sample(3.25, frames, '5:4'), POOL)
            peaks.append((plan['layout']['video_rows'], plan['phases'][vr.PREGATE_PHASE]['peak_mib']))
        self.assertEqual(peaks[:2], [(95648, 3216), (110593, 3216)])
        self.assertGreater(peaks[2][1], peaks[1][1])

    def test_sparse_step_floor_transition(self):
        last = {}
        for rows in (43124, 43125, 43126, 43127):
            plan = vr.build_plan(sample(.8, 124, text_tokens=rows-9738), POOL)
            s = plan['spark_estimate']
            self.assertEqual(s['rows'], rows)
            self.assertEqual('low_rows' in s, rows < 43126)
            for mode in ORDER:
                for stage in ('step1', 'step2_n'):
                    val = s[mode][stage]
                    self.assertGreaterEqual(val, last.get((mode, stage), 0))
                    last[mode, stage] = val

    def test_streamed_reference_does_not_undercut_w1_floor(self):
        policy = dict(version=BASE['reference_encode']['policy'], eligible=True, w2='enabled',
                      mlp_guard='stream-mlp-v2')
        ref = dict(items=[dict(kind='video', width=256, height=128, patches=405, blocks=1)]*3,
                   buffers=dict(stream_input_bytes_avoided=1), memory_policy=policy)
        layout = dict(total_conditioning_tokens=4539, vision_patch_tokens=3933,
                      reference_images=9, reference_videos=3, image_count=9, image_tok=3933)
        lo, hi = POOL['kitchen_low_rows']['llm_tokens_mib']
        spark = dict(POOL['kitchen_low_rows'], stream_pool_floor=True,
                     llm_tokens_mib=[lo, POOL['spark_low_rows']['llm_middle'], hi])
        def evaluate(total, profile):
            shape = dict(layout, total_conditioning_tokens=total)
            return vr.reference_encode_peak(POOL, ref, shape, vr.TEXT_VISION_A_ON_KEY, 5386, profile)[2]
        data = evaluate(4539, spark)
        self.assertTrue(data['mlp_reuse_required'])
        self.assertEqual(data['peak_mib']['llm'], 4160)
        self.assertEqual(data['vision_concat_bytes'], 241643520)
        for tokens in (4146, 4539, 6635):
            self.assertGreaterEqual(evaluate(tokens, spark)['peak_mib']['llm'],
                                    evaluate(tokens, None)['peak_mib']['llm'])
        for tokens in (4145, 6636, 14004):
            self.assertEqual(evaluate(tokens, spark)['vision_concat_bytes'], 241643520)
        self.assertEqual(evaluate(6636, spark)['peak_mib']['llm'], 5088)
        for tokens in (4145, 14004):
            self.assertEqual(evaluate(tokens, spark)['peak_mib']['llm'],
                             evaluate(tokens, None)['peak_mib']['llm'])
        for streamed in (True, False):
            if not streamed:
                ref.pop('buffers')
                policy.pop('mlp_guard')
            previous = 0
            for tokens in range(4096, 7010):
                peaks = evaluate(tokens, spark)['peak_mib']
                self.assertEqual(peaks['vision'], data['peak_mib']['vision'])
                self.assertGreaterEqual(peaks['llm'], previous)
                previous = peaks['llm']

    def test_entire_grid(self):
        valid = []
        for f in range(0, 3610):
            if f in range(5, 3601, 17):
                valid.append(vr.check_frames(POOL, f))
            else:
                with self.assertRaises(ValueError):
                    vr.check_frames(POOL, f)
        self.assertEqual((len(valid), valid[0], valid[-1]), (212, 5, 3592))
        for f in valid:
            for scale, aspect in ((.5, '1:1'), (1., '16:9'), (3., '16:9')):
                i = sample(scale, f, aspect, spectrum_enabled=f % 2 == 0)
                p = vr.build_plan(i, POOL)
                k = p['spark_estimate']
                self.assertTrue(k['phase_policy']['pregate_pool'])
                self.assertEqual(k['eligible'], k['rows'] >= 12288)
                self.assertEqual('low_rows' in k, 12288 <= k['rows'] < 43126)
                self.assertEqual(k['rows'], sum(k['row_parts'].values()))
                self.assertEqual(k['active'], next((m for m in ORDER if k[m]['budget_status']=='WITHIN'), None))
                self.assertEqual(p['workflow_peak_mib'], max(x['peak_mib'] or 0 for x in p['phases'].values()))
                for m in ORDER:
                    self.assertEqual(k[m]['required_mib'], k[m]['workflow_peak_mib'] + 2048 + 512)
                if not k['eligible'] or k['rows'] > POOL['spark_tiles']['max_rows']:
                    self.assertIn(k['active'], ('stock', None))

    def test_pool_and_attention_are_independent(self):
        for f, w, scale in [(5,864,1.), (124,1920,2.25), (362,448,.5)]:
            i = sample(scale, f)
            self.assertEqual(i['width'], w)
            p = vr.build_plan(i, POOL)
            self.assertEqual(p['phases'][vr.PREGATE_PHASE]['peak_mib'], 3216)
            self.assertEqual('low_rows' in p['spark_estimate'], w == 448)
        p = vr.build_plan(sample(3.,362), POOL)
        self.assertEqual(p['spark_estimate']['basis'], 'host')
        self.assertGreaterEqual(p['phases'][vr.PREGATE_PHASE]['peak_mib'], 9250)
        self.assertGreaterEqual(p['phases']['step1']['peak_mib'], 11151)
        self.assertLessEqual(p['phases']['step1']['peak_mib'], p['phases']['step2_n']['peak_mib'])

    def test_spectrum_reserve_is_counted_once(self):
        for scale in (1., 1.6, 2.25, 3.):
            p, q = [vr.build_plan(sample(scale,124,spectrum_enabled=s), POOL) for s in (False, True)]
            ds = q['phases']['video_decode_save']['peak_mib'] - p['phases']['video_decode_save']['peak_mib']
            self.assertEqual(ds, 96)
            for m in ('host','rows_gpu'):
                t0,t1 = [x['spark_estimate'][m]['tail_extra_mib'] for x in (p,q)]
                self.assertEqual(ds+t1-t0, POOL['spark_tiles']['tail_spectrum_mib'])
        self.assertGreater(q['phases']['video_decode_save']['peak_mib'], 5596.57)

    def test_regression_and_fallback(self):
        for s in (False,True):
            for f in (5,107,124,141,192,362,3592):
                i = sample(1., f, spectrum_enabled=s, spectrum_history_slots=5 if s else 0)
                a,b = [vr.build_plan(i, c) for c in (BASE, POOL)]
                if a['spark_estimate']['basis'] == b['spark_estimate']['basis']:
                    for field in ('private_mib','working_set_mib','spill_bytes'):
                        self.assertEqual(a['ram_estimate'][field], b['ram_estimate'][field])
                self.assertEqual(vr.rebuild(b, b['total_vram_mib'], POOL)['signature'], b['signature'])
                self.assertNotEqual(a['signature'], b['signature'])
                self.assertNotIn('phase_policy', a['spark_estimate'])
                self.assertEqual(vr.build_plan(i, dict(POOL,kitchen_pool_reuse=False)), a)

    def test_non_pregate_keeps_it_in_step_one(self):
        i=sample(1.,124,final_layer_pregate=False)
        p=vr.build_plan(i, POOL)
        self.assertNotIn(vr.PREGATE_PHASE,p['phases'])
        self.assertEqual(p['phases'][vr.SELF_TEST_PHASE],vr.build_plan(i,BASE)['phases'][vr.SELF_TEST_PHASE])


if __name__ == '__main__':
    unittest.main()
