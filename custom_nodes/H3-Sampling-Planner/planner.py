# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Kitchen or Spark attention with an independent Spectrum switch."""

from comfy_api.latest import io

from .runtime import vram_plan, vram_planner_node
from .runtime.references import ReferencePack


NODE_ID = "H3SamplingPlanner"


def require_spectrum_bridge():
    """Require the unmodified Spectrum runtime API supported by our bridge."""
    import nodes
    import sys
    cls = nodes.NODE_CLASS_MAPPINGS.get("SpectrumApplyMiniMaxH3")
    if cls is None:
        raise RuntimeError(
            "Spectrum ON requires the registered SpectrumApplyMiniMaxH3 node."
        )
    package = getattr(cls, "__module__", "").rpartition(".")[0]
    runtime_module = sys.modules.get(package + ".runtime")
    sampling_module = sys.modules.get(package + ".sampling")
    minimax_module = sys.modules.get(package + ".minimax_h3")
    runtime_type = getattr(runtime_module, "SpectrumH3Runtime", None)
    begin = getattr(runtime_type, "begin_model_call", None)
    predict = getattr(runtime_type, "predict", None)
    if runtime_type is None or begin is None or predict is None or sampling_module is None:
        raise RuntimeError(
            "Spectrum ON requires the reviewed Spectrum H3 Runtime and sampling modules; "
            "restart ComfyUI after installing the supported unmodified Spectrum release."
        )
    if getattr(sampling_module, "RUNTIME_KEY", None) != "spectrum_h3_runtime":
        raise RuntimeError(
            "Spectrum ON found an unsupported sampling.RUNTIME_KEY; refusing to bypass the call-local gate."
        )
    try:
        import inspect
        begin_parameters = inspect.signature(begin).parameters
        predict_parameters = inspect.signature(predict).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Spectrum ON could not inspect the runtime call contract: %s: %s"
            % (type(exc).__name__, exc)
        ) from exc
    if not {"topology", "labels", "expected_shape"}.issubset(begin_parameters):
        raise RuntimeError(
            "Spectrum ON found an unsupported begin_model_call contract; refusing to bypass the forecast gate."
        )
    if not {"device", "dtype"}.issubset(predict_parameters):
        raise RuntimeError(
            "Spectrum ON found an unsupported predict device/dtype contract; refusing to bypass the forecast gate."
        )
    if getattr(minimax_module, "H3_PLANNER_PINNED_GATE", None) is not None:
        raise RuntimeError(
            "Spectrum ON requires the unmodified Spectrum H3 source; remove the external Planner compatibility patch."
        )
    if callable(getattr(minimax_module, "_check_pinned_forecast_capacity", None)):
        raise RuntimeError(
            "Spectrum ON found the external compatibility capacity gate; use the unmodified Spectrum source with the Planner call-local bridge."
        )

BACKENDS = ("Kitchen", "Spark")

class H3SamplingPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        cal = vram_plan.load_calibration()
        res = cal["resolution"]
        headroom = cal["user_headroom"]
        samplers = vram_planner_node._available_samplers()
        return io.Schema(
            node_id=NODE_ID,
            display_name="H3 Sampling Planner",
            category="MiniMax H3/Planner",
            description=(
                "Choose Kitchen or Spark and optionally enable Spectrum. "
                "The planner estimates VRAM and RAM. Within either backend it checks "
                "standard, GPU split and RAM offload in order, and selects the first "
                "route that meets the VRAM budget and execution requirements."
            ),
            inputs=[
                io.Combo.Input("aspect_ratio", options=list(res["aspect_ratios"]), default=res["default_aspect_ratio"]),
                io.Float.Input("resolution_scale", default=res["scale"]["default"], min=res["scale"]["min"], max=res["scale"]["max"], step=res["scale"]["step"]),
                io.Boolean.Input("portrait_mode", default=res["default_portrait_mode"]),
                io.Int.Input("frames", default=res["frames"]["default"], min=res["frames"]["min"], max=res["frames"]["max"], step=res["frames"]["step"]),
                io.Combo.Input("backend", options=list(BACKENDS), default="Kitchen"),
                io.Boolean.Input("spectrum_enabled", display_name="Spectrum speed mode", default=False),
                io.Int.Input("user_headroom_mib", default=headroom["default"], min=headroom["min"], max=headroom["max"], step=headroom["step"]),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.Boolean.Input("allow_uncalibrated", default=False, optional=True),
                io.Boolean.Input("allow_without_live_check", default=False, optional=True),
                io.Combo.Input("normal_sampler", options=samplers, default="res_multistep", optional=True),
                io.Int.Input("normal_steps", default=20, min=1, max=100, step=1, optional=True),
                io.Audio.Input("audio_guide", optional=True, display_name="Audio Guide (optional)"),
                io.Int.Input("audio_guide_frame_idx", default=0, min=-9999, max=9999, optional=True),
                io.Boolean.Input("use_user_headroom", default=True, optional=True),
                ReferencePack.Input("reference_pack", optional=True,
                                    tooltip="Ref2VA only. Connect the same H3 Reference Pack to H3 Reference to Video. Leave first/last frame disconnected."),
            ],
            outputs=[
                io.Int.Output(display_name="WIDTH"),
                io.Int.Output(display_name="HEIGHT"),
                io.Int.Output(display_name="FRAMES"),
                io.Image.Output(display_name="FIRST_FRAME"),
                io.Image.Output(display_name="LAST_FRAME"),
                vram_planner_node.VramPlan.Output(display_name="EXECUTION_PLAN"),
                io.String.Output(display_name="PLAN_REPORT"),
                io.Int.Output(display_name="STEPS"),
                vram_planner_node.audio_guide_mod.AudioGuideSpec.Output(display_name="AUDIO_GUIDE"),
                io.Boolean.Output(display_name="SPECTRUM_ENABLED"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # ComfyUI keys all input widgets. Keep the original fingerprint in the
        # embedded prompt; only extra downstream dependencies belong in it.
        return vram_planner_node.PlannerRuntime.fingerprint_inputs.__func__(cls, **kwargs)

    @classmethod
    def execute(
        cls,
        aspect_ratio,
        resolution_scale,
        portrait_mode,
        frames,
        backend="Kitchen",
        spectrum_enabled=False,
        user_headroom_mib=2048,
        first_frame=None,
        last_frame=None,
        allow_uncalibrated=False,
        allow_without_live_check=False,
        normal_sampler="res_multistep",
        normal_steps=20,
        audio_guide=None,
        audio_guide_frame_idx=0,
        use_user_headroom=True,
        reference_pack=None,
    ):
        if backend not in BACKENDS:
            raise ValueError("backend must be Kitchen or Spark")

        if spectrum_enabled:
            require_spectrum_bridge()

        # Backend and Spectrum are part of the plan itself so signatures,
        # rebuilds, selection, and both NVML checks use the same stock estimate.
        result = vram_planner_node.PlannerRuntime.execute.__func__(
            cls,
            aspect_ratio=aspect_ratio,
            resolution_scale=resolution_scale,
            portrait_mode=portrait_mode,
            frames=frames,
            route=vram_plan.ROUTE_ALL_KITCHEN,
            vram_profile=vram_plan.PROFILE_INTERACTIVE,
            user_headroom_mib=user_headroom_mib,
            first_frame=first_frame,
            last_frame=last_frame,
            allow_uncalibrated=allow_uncalibrated,
            allow_without_live_check=allow_without_live_check,
            audio_guide=audio_guide,
            audio_guide_frame_idx=audio_guide_frame_idx,
            use_user_headroom=use_user_headroom,
            reference_pack=reference_pack,
            normal_sampler=normal_sampler,
            normal_steps=int(normal_steps),
            backend=backend,
            spectrum_enabled=bool(spectrum_enabled),
        )
        outputs = list(result.args)
        outputs.append(bool(spectrum_enabled))
        return io.NodeOutput(*outputs, ui=getattr(result, "ui", None))
