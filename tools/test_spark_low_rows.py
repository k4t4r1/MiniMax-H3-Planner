# SPDX-License-Identifier: GPL-3.0-or-later
"""Spark estimate limits, unchanged memory accounting and browser parity."""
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
ORDER = ("stock", "rows_gpu", "host")


def case(**kwargs):
    return dict(dict(width=864, height=480, resolution_scale=1.0, aspect_ratio="16:9",
                     portrait_mode=False, backend="Spark", frames=124, normal_steps=20,
                     final_layer_pregate=True, text_vision_boundary={"active": True},
                     text_tokens=384, total_vram_mib=16384), **kwargs)


def cases():
    for w, h, scale in [(672,384,0.8), (864,480,1.0), (1024,576,1.2), (1376,768,1.6)]:
        raw = case(width=w, height=h, resolution_scale=scale)
        k = vr.build_plan(raw, POOL)["spark_estimate"]
        for total in {k[mode]["required_mib"] for mode in ORDER}:
            for delta in (-1, 0, 1):
                yield dict(raw, total_vram_mib=total+delta)
    for count in (12287,12288,12289,15782,15783,15784,43125,43126,43127):
        yield case(width=672,height=384,resolution_scale=0.8,text_tokens=count-9738)
    for row in [case(spectrum_enabled=True),case(frames=141),case(first_frame=True),
                case(normal_steps=8),case(final_layer_pregate=False)]:
        yield row


class SparkLowRows(unittest.TestCase):
    def test_allocator_and_dense_fallback(self):
        for allocator in ("cudaMallocAsync", "native", None):
            cuda = types.SimpleNamespace(get_allocator_backend=lambda: allocator)
            with patch.dict(sys.modules, torch=types.SimpleNamespace(cuda=cuda)):
                p = vr.build_plan(case(kitchen_pool_reuse=True))
                self.assertEqual("low_rows" in p["spark_estimate"], allocator=="cudaMallocAsync")
        for count in (12287,12288,12289,43125,43126,43127):
            i = case(width=672,height=384,resolution_scale=0.8,text_tokens=count-9738)
            p = vr.build_plan(i,POOL)
            self.assertEqual(p["layout"]["rows_estimate"],count)
            self.assertEqual("low_rows" in p["spark_estimate"],12288<=count<43126)
            if count<12288 or count>=43126:
                old = vr.build_plan(i,BASE)["spark_estimate"]
                for field in ("step1","step2_n","live_bytes","residual_mib"):
                    self.assertEqual(old["stock"][field],p["spark_estimate"]["stock"][field])

    def test_peaks(self):
        p = vr.build_plan(case(),POOL)
        rec = p["spark_estimate"]
        self.assertEqual(p["phases"][vr.PREGATE_PHASE]["peak_mib"],3216)
        self.assertEqual(rec["stock"]["peak_phase"],"video_decode_save")
        self.assertEqual(rec["stock"]["workflow_peak_mib"],3712)
        self.assertEqual(rec["stock"]["required_mib"],3712+512+2048)
        self.assertEqual(rec["host"]["workflow_peak_mib"],3776)
        self.assertEqual(rec["stock"]["step2_n"],3213)
        self.assertGreaterEqual(rec["host"]["step1"],1927)
        self.assertNotEqual(p["signature"],vr.build_plan(case(),BASE)["signature"])

    def test_bounds_and_selection(self):
        for i in cases():
            a,b = (vr.build_plan(i,c) for c in (BASE,POOL))
            k = b["spark_estimate"]
            if "phase_policy" not in k:
                self.assertEqual(a,b)
                continue
            self.assertEqual(vr.rebuild(b,i["total_vram_mib"],POOL)["spark_estimate"],k)
            self.assertEqual(a["budget_mib"],b["budget_mib"])
            self.assertEqual(a["estimation_margin_mib"],b["estimation_margin_mib"])
            for name in ("workspace_bytes","staging_bytes","compact_bytes","history_mib","probe_mib"):
                self.assertEqual(k[name],a["spark_estimate"][name])
            for path in ORDER:
                self.assertEqual(k[path]["live_bytes"],a["spark_estimate"][path]["live_bytes"])
            self.assertEqual(k["host"]["host_pinned_bytes"],a["spark_estimate"]["host"]["host_pinned_bytes"])
            if k["basis"] == a["spark_estimate"]["basis"]:
                for name in ("working_set_mib","private_mib"):
                    self.assertEqual(a["ram_estimate"][name],b["ram_estimate"][name])
            chosen = next((mode for mode in ORDER if k[mode]["budget_status"]=="WITHIN"),None)
            self.assertEqual(k["active"],chosen)
            self.assertEqual(b["fit_status"]==vr.NO_FIT,chosen is None)
            peak = max(x["peak_mib"] or 0 for x in b["phases"].values())
            self.assertEqual(peak,k[k["basis"]]["workflow_peak_mib"])

    def test_no_change_outside_scope(self):
        legacy = {k:v for k,v in POOL.items() if k != "frame_phases"}
        for i in (case(first_frame=True),case(last_frame=True),case(normal_steps=8)):
            self.assertEqual(vr.build_plan(i,legacy),vr.build_plan(i,BASE))
        for i in (case(first_frame=True,normal_steps=8), case(last_frame=True,spectrum_enabled=True)):
            self.assertEqual(vr.build_plan(i,POOL),vr.build_plan(i,BASE))
        n = vr.normalize_inputs(case(),POOL)
        lay = vr.build_plan(case(),POOL)["layout"]
        self.assertIsNone(vr._compact_profile(POOL,dict(n,audio_guide={"rows":240}),lay))
        for ref in ({"memory_policy":{"mlp_guard":"stream-mlp-v2"}},
                    {"buffers":{"stream_input_bytes_avoided":1}}):
            # Ref encoding eligibility no longer gates attention row counting.
            self.assertIsNotNone(vr._compact_profile(POOL,dict(n,reference=ref),lay))

    @unittest.skipUnless(shutil.which("node"), "Node.js required for JS comparison")
    def test_js(self):
        inputs = list(cases())
        js = (ROOT / "web/vram_plan_core.js").read_text("utf8") + """
import fs from "node:fs";
const [cal, cases] = JSON.parse(fs.readFileSync(0, "utf8"));
const sample = cases.find(i => i.width === 864);
if (!buildPlan(cal, sample).spark_estimate.low_rows) throw Error("missing small Spark profile");
for (const flag of ["audio_guide", "audio_guide_linked"]) {
    if (buildPlan(cal, {...sample, [flag]: true}).spark_estimate.low_rows)
        throw Error("audio guide requires a full estimate");
}
console.log(JSON.stringify(cases.map(i => {
    const p = buildPlan(cal, i);
    return [p.spark_estimate,p.fit_status,p.workflow_peak_mib,p.ram_estimate,budgetSuggestions(cal,i,p)];
})));
"""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"plans.mjs"
            file.write_text(js,encoding="utf8")
            rows = json.loads(subprocess.check_output(["node",str(file)],input=json.dumps([POOL,inputs]).encode()))
        self.assertEqual(len(rows),len(inputs))
        for i,row in zip(inputs,rows):
            p = vr.build_plan(i,POOL)
            self.assertEqual(row,[p["spark_estimate"],p["fit_status"],p["workflow_peak_mib"],
                                  p["ram_estimate"],vr.budget_suggestions(POOL,i,p)],i)
