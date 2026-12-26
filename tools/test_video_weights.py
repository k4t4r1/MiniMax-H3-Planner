# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Python 3.10+ without torch, model files or ComfyUI."""
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes" / "H3ModelLoaders"))
import video_weights as vw


class Layout:
    """Represent the offsets of a full model without allocating the weights."""
    def __init__(self):
        self.entries = {}
        self.data = {}
        self.size = 0
        self.meta = {}
        self.add("adaln_t_table", [1025, 8], "F32")
        for k, shape in vw._SAMPLES.items():
            self.add(k, shape, "BF16")
        self.add("final_layer.audio_out.weight", [32, 5376], "F32")
        for i in range(50):
            for suffix, shape in vw._PROJECTIONS.items():
                layer = f"blocks.{i}.{suffix}"
                self.add(layer + ".weight", shape, "I8")
                self.add(layer + ".weight_scale", [shape[0], 1], "F32")
                self.add(layer + ".comfy_quant", [72], "U8")
        self.conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        for k in self.entries:
            if k.endswith(".comfy_quant"):
                self.data[k] = json.dumps(self.conf).encode()

    def add(self, key, shape, dtype):
        end = self.size + math.prod(shape) * vw._BYTES[dtype]
        self.entries[key] = dict(shape=shape, dtype=dtype, data_offsets=[self.size, end])
        self.size = end

    def inspect(self, prefix="", trim=0):
        header = {prefix + k: v for k, v in self.entries.items()}
        raw = json.dumps({"__metadata__": self.meta, **header}).encode()
        buf = io.BytesIO(len(raw).to_bytes(8, "little") + raw)
        base = 8 + len(raw)
        ranges = {base + v["data_offsets"][0]: self.data.get(k, bytes(256))
                  for k, v in self.entries.items()}

        class Stream:
            def seek(self, pos):
                self.pos = pos

            def read(self, count):
                if self.pos < base:
                    buf.seek(self.pos)
                    return buf.read(count)
                if count > 256:
                    raise AssertionError("Unexpected payload read")
                return ranges[self.pos][:count]

        return vw.inspect_stream(Stream(), base + self.size - trim)


class TestVideoWeights(unittest.TestCase):
    def setUp(self):
        self.layout = Layout()

    def test_manual_without_family(self):
        self.assertEqual(self.layout.inspect(), vw.MANUAL)

    def test_metadata_and_prefix(self):
        for tag, role in (("FL2VA", "model"), ("minimax-h3/Ref2VA", "reference")):
            self.layout.meta = {"modelspec.architecture": tag}
            self.assertEqual(self.layout.inspect("model.diffusion_model."), role)

    def test_do_not_read_family_from_free_text(self):
        self.layout.meta = {"prompt": "Ref2VA", "title": "FL2VA"}
        self.assertEqual(self.layout.inspect(), vw.MANUAL)

    def test_ambiguous_family(self):
        self.layout.meta = {"h3_variant": "FL2VA", "model_type": "Ref2VA"}
        self.assertEqual(self.layout.inspect(), vw.MANUAL)
        self.layout.meta.pop("model_type")
        with patch.object(vw, "_FAMILY", {vw.hashlib.blake2b(bytes(1280), digest_size=16).hexdigest(): "reference"}):
            self.assertEqual(self.layout.inspect(), vw.MANUAL)

    def test_late_invalid_quant(self):
        key = "blocks.49.mlp.fc2.comfy_quant"
        for old, new in ((b"true", b"false"), (b"256", b"128"), (b"int8", b"fp8")):
            raw = json.dumps(self.layout.conf).encode().replace(old, new)
            self.layout.data[key] = raw.ljust(72)[:72] if len(raw) <= 72 else raw.replace(b": ", b":", 1)
            with self.assertRaisesRegex(ValueError, "ConvRot"):
                self.layout.inspect()

    def test_metadata_override(self):
        k = "blocks.25.attn.out_proj"
        self.layout.meta["_quantization_metadata"] = json.dumps({"layers": {k: dict(self.layout.conf, convrot=False)}})
        with self.assertRaisesRegex(ValueError, "ConvRot"):
            self.layout.inspect()
        conf = dict(format="int8_tensorwise", params=dict(convrot=True))
        self.layout.meta["_quantization_metadata"] = json.dumps({"layers": {k: conf}})
        self.assertEqual(self.layout.inspect(), vw.MANUAL)

    def test_invalid_scale(self):
        self.layout.entries["blocks.16.mlp.fc1.weight_scale"]["shape"] = [1]
        with self.assertRaises(ValueError):
            self.layout.inspect()

    def test_missing_descriptor(self):
        key = "blocks.49.attn.out_proj.comfy_quant"
        self.layout.entries["unrelated"] = self.layout.entries.pop(key)
        with self.assertRaises(KeyError):
            self.layout.inspect()

    def test_mixed_weights(self):
        for dtype in ("BF16", "U8", "F8_E4M3"):
            self.layout.entries["blocks.23.attn.out_proj.weight"]["dtype"] = dtype
            with self.assertRaises(ValueError):
                self.layout.inspect()

    def test_truncated_file(self):
        with self.assertRaises(ValueError):
            self.layout.inspect(trim=1)


if __name__ == "__main__":
    unittest.main()
