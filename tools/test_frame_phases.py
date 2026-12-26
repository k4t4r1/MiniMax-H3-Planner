# SPDX-License-Identifier: GPL-3.0-or-later
"""FL2VA first / last frame plans. No device or model is needed."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1] / "custom_nodes" / "H3-Sampling-Planner"
sys.path.insert(0, str(ROOT))
from runtime import vram_plan as vr

CAL = dict(vr.load_calibration(ROOT / "runtime/vram_calibration.json"),
           kitchen_pool_reuse=True, ram_storage="disk")
OLD = {k:v for k,v in CAL.items() if k != "frame_phases"}


def case(**opts):
    return dict(dict(width=864, height=480, frames=124, normal_steps=20,
                     backend="Kitchen", final_layer_pregate=True, text_vision_boundary={"active":True,"frame_w2":True},
                     first_frame=True,last_frame=True,text_tokens=384,total_vram_mib=16384), **opts)


def matrix():
    for backend in ("Kitchen", "Spark"):
        for w,h in ((512,288),(864,480),(1376,768),(1920,1088),(2560,1440)):
            for frames in (5,56,124,362):
                for budget in (4900,6100,16384):
                    for a,b in ((True,False),(False,True),(True,True)):
                        yield case(backend=backend,width=w,height=h,frames=frames,
                                   first_frame=a,last_frame=b,total_vram_mib=budget)


class FramePhases(unittest.TestCase):
    def test_active_window(self):
        graph = {
            "1":{"class_type":"MiniMaxH3ImageToVideo","inputs":{"clip":["2",0]}},
            "2":{"class_type":"H3TextVisionBoundary","inputs":{"mode":"a1_a2_a3","clip":["3",0]}},
            "3":{"class_type":"H3QwenVBARWatermarkLimit","inputs":{"clip":["4",0]}},
            "4":{"class_type":"H3QwenVBARRangeW2","inputs":{"enabled":True,"backend":"stock_guarded_sweep"}},
        }
        self.assertNotIn("frame_w2",vr.text_vision_boundary_of(graph))
        self.assertTrue(vr.text_vision_boundary_of(graph, True)["frame_w2"])
        for enabled in (False, ["other",0], None):
            graph["4"]["inputs"]["enabled"]=enabled
            tv=vr.text_vision_boundary_of(graph, True)
            self.assertTrue(tv["active"])
            self.assertNotIn("frame_w2",tv)
            self.assertEqual(vr.build_plan(case(text_vision_boundary=tv),CAL),
                             vr.build_plan(case(text_vision_boundary=tv),OLD))

    def test_storage(self):
        def fake(ptr, size, device="cpu"):
            return types.SimpleNamespace(device=types.SimpleNamespace(type=device),
                untyped_storage=lambda:types.SimpleNamespace(data_ptr=lambda:ptr,nbytes=lambda:size))
        a, view, other = fake(42,900), fake(42,900), fake(77,40)
        self.assertEqual(vr.frame_input_storage(a,view),900)
        self.assertEqual(vr.frame_input_storage(None,other),40)
        self.assertEqual(vr.frame_input_storage(a,other),940)
        for args in ((None,None),(a,object()),(fake(23,70,"cuda"),a),(fake(0,80),None)):
            self.assertIsNone(vr.frame_input_storage(*args))

    def test_hint_is_ram_only(self):
        for backend in ("Kitchen","Spark"):
            i=case(backend=backend)
            p=vr.build_plan(i,CAL)
            q=vr.build_plan(i,dict(CAL,frame_input_bytes=21*1048576))
            self.assertEqual(vr.rebuild(q,16384,CAL)['ram_estimate'],q['ram_estimate'])
            a,b=p.pop("ram_estimate"),q.pop("ram_estimate")
            self.assertEqual(p,q)
            self.assertEqual(a["frame_input_mib"],10)
            self.assertEqual(b["frame_input_mib"],21)
            for k in ("private_mib","working_set_mib"):
                self.assertEqual(b[k]-a[k],11)
            self.assertEqual(a['step1_free_check_mib'],b['step1_free_check_mib'])

    def test_profile_guards(self):
        for backend in ("Kitchen","Spark"):
            for change in (dict(normal_steps=8), dict(final_layer_pregate=False),
                           dict(text_vision_boundary={"active":False,"reason":"off"}),dict(spectrum_enabled=True),
                           dict(first_frame=False,last_frame=False),dict(video_decode_is_stream=False)):
                i=case(backend=backend,**change)
                self.assertEqual(vr.build_plan(i,CAL),vr.build_plan(i,OLD))
            self.assertEqual(vr.build_plan(case(backend=backend),dict(CAL,kitchen_pool_reuse=False)),
                             vr.build_plan(case(backend=backend),dict(OLD,kitchen_pool_reuse=False)))

    def test_plan(self):
        for i in matrix():
            a,b=[vr.build_plan(i,c) for c in (OLD,CAL)]
            self.assertEqual(a["layout"],b["layout"])
            self.assertEqual(a["budget_mib"],b["budget_mib"])
            self.assertEqual(a["estimation_margin_mib"],b["estimation_margin_mib"])
            self.assertNotEqual(a["signature"],b["signature"])
            self.assertEqual(vr.rebuild(b,i["total_vram_mib"],CAL)["signature"],b["signature"])
            for size in ('working_set_mib','private_mib'):
                ram=b['ram_estimate']
                self.assertEqual(ram[size],max(row[size] for row in ram['phases'].values()))
            route=b.get("kitchen_estimate") or b["spark_estimate"]
            if route.get('eligible',True):
                self.assertEqual(b["workflow_peak_mib"],route[route["basis"]]["workflow_peak_mib"])
                self.assertEqual(b["fit_status"]==vr.NO_FIT,route["active"] is None)
            if i['first_frame'] and not i['last_frame']:
                last=vr.build_plan(dict(i,first_frame=False,last_frame=True),CAL)
                self.assertEqual(b['phases'],last['phases'])
                self.assertEqual(b['ram_estimate'],last['ram_estimate'])

    @unittest.skipUnless(shutil.which("node"),"Node.js required")
    def test_preview(self):
        script=(ROOT/"web/vram_plan_core.js").read_text("utf8")+"""
import fs from "node:fs";
const [cal,inputs]=JSON.parse(fs.readFileSync(0,"utf8"));
console.log(JSON.stringify(inputs.map(x=>{
    const p=buildPlan(cal,x);
    return [p.ram_estimate,p.workflow_peak_mib,p.fit_status,
            Object.fromEntries(Object.entries(p.phases).map(([k,v])=>[k,v.peak_mib]))];
})));
"""
        inputs=list(matrix())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"check.mjs"
            path.write_text(script,"utf8")
            for cfg in (CAL,dict(CAL,frame_input_bytes=15501234),dict(CAL,ram_storage="auto")):
                result=subprocess.check_output(["node",str(path)],input=json.dumps([cfg,inputs]).encode())
                js=json.loads(result)
                self.assertEqual(len(inputs),len(js))
                for i,a in zip(inputs,js):
                    p=vr.build_plan(i,cfg)
                    self.assertEqual([p["ram_estimate"],p["workflow_peak_mib"],p["fit_status"],
                                      {k:v['peak_mib'] for k,v in p["phases"].items()}],a,i)
