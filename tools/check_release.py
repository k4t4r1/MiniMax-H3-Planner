# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline checks for the kit. Uses Python 3.10+ without ComfyUI or GPU drivers."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "custom_nodes"
PACKS = {"ComfyUI-H3-Adaptive-VRAM", "H3-Sampling-Planner", "H3ModelLoaders"}
RUNTIME = NODES / "H3-Sampling-Planner/runtime"
EXAMPLES = ROOT / "example_workflows"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(path):
    return path.read_text(encoding="utf-8-sig")


def check_links(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    require(len(nodes) == len(graph["nodes"]), "Duplicate node ID")
    seen = set()
    for link in graph["links"]:
        if isinstance(link, dict):
            edge, src, port, dst, slot = (link[k] for k in
                ("id", "origin_id", "origin_slot", "target_id", "target_slot"))
        else:
            edge, src, port, dst, slot = link[:5]
        require(edge not in seen, f"Duplicate link {edge}")
        seen.add(edge)
        if src in nodes:
            require(edge in nodes[src]["outputs"][port]["links"], f"Source of {edge}")
        else:
            require(src == graph["inputNode"]["id"], f"Bad graph input {src}")
        if dst in nodes:
            require(nodes[dst]["inputs"][slot]["link"] == edge, f"Target of {edge}")
        else:
            require(dst == graph["outputNode"]["id"], f"Bad graph output {dst}")
    for n in nodes.values():
        for item in n.get("inputs", []):
            require(item.get("link") is None or item["link"] in seen, "Dangling input")
        for item in n.get("outputs", []):
            require(set(item.get("links") or []) <= seen, "Dangling output")


def check_stream_links(data):
    def find(graph, kind):
        node, = [n for n in graph["nodes"] if n["type"] == kind]
        return node

    def source(graph, target, socket):
        idx, = [i for i, pin in enumerate(target["inputs"]) if pin["name"] == socket]
        link_id = target["inputs"][idx]["link"]
        edge, = [e for e in graph["links"] if (e["id"] if isinstance(e, dict) else e[0]) == link_id]
        if isinstance(edge, dict):
            return edge["origin_id"], edge["origin_slot"]
        return tuple(edge[1:3])

    pack = find(data, "H3StreamReferencePack")
    planner = find(data, "H3SamplingPlanner")
    require(source(data, pack, "ref_video_1") == (find(data, "LoadVideo")["id"], 0), "Direct VIDEO link")
    require(source(data, planner, "reference_pack") == (pack["id"], 0), "Planner must see the same pack")
    group, = [g for g in data["definitions"]["subgraphs"]
              if any(n["type"] == "H3ReferenceToVideo" for n in g["nodes"])]
    outer = find(data, group["id"])
    consumer = find(group, "H3ReferenceToVideo")
    for socket, upstream, port in [("reference_pack", pack, 0), ("vram_plan", planner, 5),
                                   ("width", planner, 0), ("height", planner, 1), ("length", planner, 2)]:
        origin, slot = source(group, consumer, socket)
        require(origin == group["inputNode"]["id"] and outer["inputs"][slot]["name"] == socket,
                f"Missing subgraph input for {socket}")
        require(source(data, outer, socket) == (upstream["id"], port), f"Wrong source for {socket}")


def check_example(path):
    raw = text(path)
    data = json.loads(raw)
    require(not re.search(r'(?i)(?:[a-z]:[\\/]|/home/|/users/|file://)', raw), path)
    graphs = [data, *data["definitions"]["subgraphs"]]
    for g in graphs:
        check_links(g)
    nodes = [n for g in graphs for n in g["nodes"]]
    def single(name):
        n, = [n for n in nodes if n["type"] == name]
        return n["widgets_values"]
    plan = single("H3SamplingPlanner")
    ref = "ref2va" in path.name
    backend = "Kitchen" if "kitchen" in path.name else "Spark"
    spectrum = "_on_" in path.name
    require(plan[:7] == ["16:9", 1, False, 124, backend, spectrum, 2048], path)
    require(plan[9:11] == ["res_multistep", 20], path)
    require(single("SpectrumApplyMiniMaxH3")[0] is spectrum, path)
    require(single("H3StreamDecodeSave")[0] == 24, path)
    require(single("RandomNoise") == [0, "randomize"], path)
    require(single("H3AdditionalLoRAStack")[::2] == ["(なし)"] * 10, path)
    prompt = single("H3ReferenceToVideo" if ref else "MiniMaxH3ImageToVideo")
    require(prompt == ["", 864, 480, 124], path)
    require(any(n.get("widgets_values") == [864, 480, 124, 20, spectrum, ""]
                for n in data["nodes"]), path)
    if path.name == "h3_ref2va_stream_auto_ui.json":
        require(single("H3StreamReferencePack") == ["match", 0, 0, True], path)
        check_stream_links(data)
    elif ref:
        require(single("H3ReferencePack") == ["match"], path)
    for n in nodes:
        if n["type"] in {"H3FrameInput", "H3AudioGuideInput"}:
            require(n["widgets_values"][0] == "(なし)", path)
        if n["type"] == "LoadVideo":
            require(not any(n["widgets_values"]), path)
    print("OK", path.name)


def check_retry_advice():
    """Exercise the real pre-run formula and the conditions for giving advice."""
    from unittest.mock import patch
    sys.path.insert(0, str(RUNTIME.parent))
    try:
        from runtime import step1_reference_advice as advice, vram_plan as vp
    finally:
        sys.path.pop(0)
    plan = {"layout": {"rows_estimate": 448607, "layout_rows_for_coverage": 437131},
            "phases": {"step2_n": {"peak_mib": 13214}}, "user_headroom_mib": 2048,
            "inputs": {"reference": {"auto_size": {"status": "reduced"}}}}
    need = advice.required(plan)
    require(need == 12428, "Unexpected pre-run baseline")
    def check(free):
        return vp.pre_run_check(plan, vp.STAGE_STEP1, free, 16375, None)
    shortage = check(need - 10)
    require(shortage["additional_mib"] == need and shortage["verdict"] == vp.PRE_RUN_STOP, "No stop")
    suggestion = dict(width_limit=608, step1_required_mib=12353, remaining_mib=65)
    with patch.object(advice, "_narrower", return_value=suggestion) as search:
        for entry in (check(need), check(need + 2500), dict(shortage, nvml_free_mib=None),
                      dict(shortage, when="planner_node"), dict(shortage, verdict_reason="unknown")):
            require(advice.for_failure(plan, entry) is None, "Unexpected retry suggestion")
        require(advice.for_failure(dict(plan, inputs={}), shortage) is None, "Manual input")
        search.assert_not_called()
        require("video_width_limit=608" in advice.message(advice.for_failure(plan, shortage)), "Retry text")
        search.assert_called_once()
    print("OK step 1 advisory conditions and pre-run threshold")


def main():
    require({p.name for p in NODES.iterdir() if p.is_dir()} == PACKS, NODES)
    for name in PACKS:
        folder = NODES / name
        require((folder / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes(), name)
        require("GPL-3.0-or-later" in text(folder / "pyproject.toml"), name)
        require((folder / "__init__.py").is_file(), name)
    for path in NODES.rglob("*.py"):
        compile(text(path), str(path), "exec")
    for path in [*NODES.rglob("*.py"), *NODES.rglob("*.js")]:
        require("SPDX-License-Identifier: GPL-3.0-or-later" in text(path)[:300], path)
    json.loads(text(RUNTIME / "vram_calibration.json"))
    digest = next(ast.literal_eval(n.value) for n in ast.parse(text(RUNTIME / "spark_hg4.py")).body
                  if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DIGEST" for t in n.targets))
    dll = RUNTIME / "spark_tiles_multi.dll"
    require(hashlib.sha256(dll.read_bytes()).hexdigest() == digest, "DLL digest")
    for name in ["LICENSE", "NOTICE", "build.cmd", "sol_layout.cuh", "mma.cuh", "math.cuh"]:
        require((ROOT / "cuda" / name).is_file(), name)
    for unit in re.findall(r"[\w.-]+\.cu\b", text(ROOT / "cuda/build.cmd")):
        require((ROOT / "cuda" / unit).is_file(), unit)
    check_retry_advice()
    examples = sorted(EXAMPLES.glob("*.json"))
    require(len(examples) == 7 and (EXAMPLES / "h3_ref2va_stream_auto_ui.json").is_file(), "Expected seven examples")
    ids = [g["id"] for path in examples for g in json.loads(text(path))["definitions"]["subgraphs"]]
    require(len(ids) == len(set(ids)), "Subgraphs share an ID across examples")
    for path in examples:
        check_example(path)
    for doc in ROOT.rglob("*.md"):
        for link in re.findall(r'\]\(([^)\s]+)\)|<img[^>]*src="([^"]+)"', text(doc)):
            rel = (link[0] or link[1]).split("#")[0]
            if rel and not rel.startswith(("https://", "http://")):
                target = (doc.parent / rel).resolve()
                require(target.is_relative_to(ROOT) and target.exists(), f"Broken link in {doc.name}: {rel}")
    print("PASS: packages, Python syntax, calibration JSON, licenses, DLL, workflows and local links")


if __name__ == "__main__":
    main()
