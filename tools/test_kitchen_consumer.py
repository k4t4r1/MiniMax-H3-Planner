# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the real request wrapper with CPU stand-ins for the ComfyUI runtime."""
import importlib
import sys
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3-Sampling-Planner"


class KitchenConsumer(unittest.TestCase):
    def setUp(self):
        modules = {
            "torch": NS(is_tensor=lambda value: False),
            "comfy": NS(patcher_extension=NS()),
            "comfy.patcher_extension": NS(),
            "comfy_api.latest": NS(io=None, ui=None),
            "comfy_kitchen": NS(sage_attention=NS(
                PrequantizedInt8Attention=NS,
                int8_attention_from_prequantized=Mock(return_value=NS(shape=(1, 2, 13, 128))),
            )),
        }
        for dep in ("adapters", "embedding_chunked", "final_layer_pinned", "final_layer_pregate",
                    "sampling_profile", "text_vision_boundary", "token_refiner_kitchen",
                    "vram_headroom", "vram_plan", "vram_planner_node"):
            modules["runtime." + dep] = Mock()
        modules["runtime.adapters"].request = nullcontext
        modules["runtime.embedding_chunked"].run_scope = nullcontext
        modules["runtime.vram_plan"].ROUTE_ALL_KITCHEN = "all_kitchen"
        modules["runtime.vram_plan"].load_calibration.return_value = {
            "profiles": {"interactive": {"user_headroom_mib": 2048}}, "estimation_margin_mib": 512}
        for ctx in (patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules, modules)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.engine = importlib.import_module("runtime.sampling_engine")
        self.hg = self.engine.head_group
        self.consume = modules["comfy_kitchen"].sage_attention.int8_attention_from_prequantized
        self.packet = NS(q=NS(shape=(1, 2, 13, 128)), k=object(), v=object(),
                         q_scale=object(), k_scale=object(), v_scale=object(),
                         original_head_dim=128, input_dtype=object(), attention_scale=0.5,
                         cta_k=64, attn_mask=None)

    def sample(self, backend, reference, execute):
        plan = {"backend": backend, "inputs": {"reference": reference},
                "spark_estimate": {"active": "stock", "rows": 100}}
        state = Mock(lock=threading.Lock(), request=None, serial=0, plan_record={"plan": plan})
        request = Mock(manifest={}, total_steps=20)
        with patch.multiple(self.engine, _Request=Mock(return_value=request),
                            _step_boundary_release_policy=Mock(return_value={"effective": "on"}),
                            overlay_section=Mock(), count_mlp_routes=Mock(),
                            _finish_outer_request=Mock()), patch.object(self.hg, "require_exact_host_buffer"):
            self.engine.make_outer_wrapper(state)(execute)
        return request.manifest

    def test_both_kitchen_routes_borrow_the_same_buffers(self):
        for ref, key in ((False, "kitchen_attention"), (True, "ref2va_kitchen")):
            with self.subTest(reference=ref):
                def execute(**kwargs):
                    self.hg._stock_attention(self.packet, self.hg.STOCK_KITCHEN_RECORD.get())
                manifest = self.sample("Kitchen", ref, execute)
                self.assertEqual(manifest[key]["calls"], 1)
                forwarded = self.consume.call_args.args[0]
                for attr in vars(self.packet):
                    self.assertIs(getattr(forwarded, attr), getattr(self.packet, attr))
                self.assertIsNone(self.hg.STOCK_KITCHEN_RECORD.get())

    def test_spark_does_not_opt_in(self):
        def execute(**kwargs):
            self.assertIsNone(self.hg.STOCK_KITCHEN_RECORD.get())
        self.sample("Spark", False, execute)
        self.consume.assert_not_called()

    def test_error_restores_context_and_propagates(self):
        self.consume.side_effect = RuntimeError("consumer failed")
        def execute(**kwargs):
            self.hg._stock_attention(self.packet, self.hg.STOCK_KITCHEN_RECORD.get())
        with self.assertRaisesRegex(RuntimeError, "consumer failed"):
            self.sample("Kitchen", False, execute)
        self.assertIsNone(self.hg.STOCK_KITCHEN_RECORD.get())

    def test_mismatched_plans_fail_before_execution(self):
        from copy import deepcopy
        p = dict(backend='Kitchen', kitchen_estimate=dict(active='stock', rows=15000),
                 selected=dict(kitchen_path='stock'), phases=dict(step1=dict(peak_mib=4500)))
        self.engine._check_attention_path(p, deepcopy(p))
        for field, key, value in [('kitchen_estimate','active','host'), ('selected','kitchen_path','rows_gpu'),
                                  ('phases','step1',dict(peak_mib=1))]:
            altered = deepcopy(p)
            altered[field][key] = value
            with self.assertRaises(self.engine.SamplingEngineError):
                self.engine._check_attention_path(altered,p)

    def test_slab_order_and_transfer_lifetime(self):
        # One partial Q slab and one partial output slab in both implementations.
        for mode, pinned, q_rows in (("host", True, 2048), ("host", False, 4096),
                                     ("rows_gpu", False, 4096)):
            with self.subTest(mode=mode, pinned=pinned):
                self.exercise_slabs(mode, pinned, q_rows)

    def exercise_slabs(self, mode, pinned, q_rows):
        hg = self.hg
        q_ranges, copies, restores, projections = [], [], [], []
        pending = []
        compute, dma = Mock(), Mock()
        ready, done = Mock(), Mock()
        def wait(event):
            self.assertIs(event, done)
            pending.pop()
        compute.wait_event.side_effect = wait

        class Buffer:
            def numel(self):
                return 4103 * 7168
            def element_size(self):
                return 2
            def __getitem__(self, key):
                return self
            def copy_(buf, tensor):
                self.assertFalse(pending)
            def transpose(self, *args):
                return self
            def reshape(self, *args):
                return self
            def squeeze(self, *args):
                return self
            def view(self, *args):
                return self
            shape = (1, 28, 2048, 128)

        class Host:
            def is_pinned(self):
                return pinned
            def __getitem__(self, key):
                def put(tensor, non_blocking):
                    copies.append((key[0], key[1].start, key[1].stop))
                    if pinned:
                        pending.append(key)
                return NS(copy_=put)

        def group_q(held, module, x, rope, start, end, h0, h1):
            q_ranges.append((h0 // 28, start, end))
            return Buffer()
        def restore(host, start, end, device, groups):
            self.assertFalse(pending)
            restores.append((start, end))
            return Buffer()
        def write(rows, start, end, *args):
            projections.append((start, end))

        x = Buffer()
        x.shape, x.device, x.dtype = (4103, 5376), NS(type="cuda"), "bf16"
        residual = NS(attention_residual_pending=True, write_attention_residual=write,
                      finish_attention_residual=lambda: "complete")
        prepared = NS(x=x, output_buffer=residual, module=object(), rope_freqs=None, groups=2,
                      group_heads=28, host_buffer=Host() if mode == "host" else None, projection_mode=None)
        class Held:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        mod = NS(HeldConvRotINT8QKV=Held, create_held_qkv=lambda *a: Held(),
                 _quantize_q_chunk=lambda *a: Buffer())
        cuda = NS(current_stream=lambda device: compute, Stream=Mock(return_value=dma),
                  Event=Mock(side_effect=[ready, done]), stream=lambda s: nullcontext())
        tensor = NS(cuda=cuda, bfloat16=x.dtype, empty=Mock(side_effect=lambda *a, **kw: Buffer()))
        record = {"mode": mode}
        with patch.multiple(hg, torch=tensor, up=NS(mod=lambda name: mod), _stage=lambda name: nullcontext(),
                            STOCK_KITCHEN_RECORD=NS(get=lambda: record), _group_q=group_q,
                            _restore_host_rows=restore, _build_group_carrier=lambda *a: None,
                            _stock_attention=lambda *a: Buffer()):
            result = hg.execute_head_grouped(NS(query_chunk_rows=4096), None,
                                             NS(head_dim=128, out_proj=None), prepared, None)
        self.assertEqual(result, "complete")
        self.assertEqual(q_ranges, [(g, i, min(i+q_rows, 4103))
                                    for g in range(2) for i in range(0, 4103, q_rows)])
        self.assertEqual(projections, [(0, 4096), (4096, 4103)])
        self.assertEqual(copies, q_ranges if mode == "host" else [])
        self.assertEqual(restores, projections if mode == "host" else [])
        self.assertEqual(cuda.Stream.call_count, int(pinned))
        if pinned:
            dma.synchronize.assert_called_once()
            self.assertEqual(tensor.empty.call_count, 2)
            self.assertEqual(done.record.call_count, len(copies))
            self.assertEqual(ready.record.call_count, len(copies))
            self.assertEqual(dma.wait_event.call_count, len(copies))
            self.assertFalse(pending)

    def test_transfer_retry_keeps_storage_and_original_stream(self):
        stream = Mock()
        stream.synchronize.side_effect = [RuntimeError("copy"), None]
        stage = object()
        with patch.object(self.hg, "_HOST_ATTENTION", {"buffer": object()}) as host:
            with self.assertRaisesRegex(RuntimeError, "copy"):
                self.hg._drain_host_copies(stream, stage, None)
            self.assertIs(host["release_stream"], stream)
            self.assertIs(host["pending_stage"], stage)
            with self.assertRaises(self.hg.HeadGroupError):
                self.hg._require_host_buffer_reusable()
            self.hg.release_head_group_host_buffer()
            self.hg.release_head_group_host_buffer()
            self.assertFalse(host)
            self.assertEqual(stream.synchronize.call_count, 2)

    def test_transfer_failure_preserves_primary_error(self):
        stream = Mock()
        stream.synchronize.side_effect = RuntimeError("sync")
        with patch.object(self.hg, "_HOST_ATTENTION", {"buffer": object()}) as host:
            with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "primary"):
                try:
                    raise ValueError("primary")
                finally:
                    self.hg._drain_host_copies(stream, object(), sys.exc_info()[1])
            self.assertEqual(host["release_state"], "sync_pending")

    def test_mask_or_wrong_shape_rejected(self):
        record = {"calls": 0}
        self.packet.attn_mask = object()
        with self.assertRaises(self.hg.HeadGroupError):
            self.hg._stock_attention(self.packet, record)
        self.consume.assert_not_called()
        self.packet.attn_mask = None
        self.consume.return_value = NS(shape=(1, 13, 2, 128))
        with self.assertRaises(self.hg.HeadGroupError):
            self.hg._stock_attention(self.packet, record)
        self.assertEqual(record["calls"], 0)


if __name__ == "__main__":
    unittest.main()
