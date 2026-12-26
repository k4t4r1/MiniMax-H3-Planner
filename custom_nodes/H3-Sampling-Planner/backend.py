# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Consume H3SamplingPlanner's plan and apply its selected backend."""

import logging

from comfy_api.latest import io, ui

from .runtime import (
    sampling_engine as engine,
    vram_plan,
    vram_planner_node,
)


LOG_PREFIX = "[H3 Sampling Planner]"
SPARK_KEEP_PERCENT = 20.0
SPARK_MIN_TOKENS = 12288


def _spark_attention(model, mode):
    """Apply the ComfyUI 0.48 built-in Spark-Attn model patch."""
    try:
        from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention
    except Exception as exc:
        raise RuntimeError(
            "Spark requires ComfyUI 0.48 comfy_extras.nodes_sparse_attention: %s: %s"
            % (type(exc).__name__, exc)
        ) from exc
    try:
        if mode != "stock":
            from .runtime import spark_hg4
            apply_block_sparse_attention = spark_hg4.scoped_apply(mode)
        return apply_block_sparse_attention(
            model,
            tau=1.3,
            topk_ratio=SPARK_KEEP_PERCENT / 100.0,
            vsa=False,
            spark_attn=True,
            start_percent=0.0,
            end_percent=1.0,
            min_tokens=SPARK_MIN_TOKENS,
            dense_blocks=(),
            sink_conditioning="exact_kv_and_rows",
            extra_tokens=0,
            verbose=True,
        )
    except Exception as exc:
        raise RuntimeError("ComfyUI Spark-Attn could not be applied: %s: %s" % (type(exc).__name__, exc)) from exc


def _apply_kitchen_route(cls, model, plan):
    """Reuse the existing verified all-Kitchen runtime, never its cuDNN route."""
    if plan.get("route") != vram_plan.ROUTE_ALL_KITCHEN:
        raise RuntimeError("the execution plan must use the all-Kitchen route")
    selected = plan.get("selected")
    if selected:
        if selected.get("route") != vram_plan.ROUTE_ALL_KITCHEN:
            raise RuntimeError("the selected VRAM route is not all-Kitchen")
    # Use the public node class for access to ComfyUI hidden inputs.
    result = engine.SamplingEngine.execute.__func__(
        cls,
        model,
        head_groups="auto",
        nocopy="auto",
        exact_mlp=True,
        final_layer="pinned",
        kitchen_head_groups="2",
        release_cache=True,
        embed_chunk_rows=16384,
        step_boundary_release=True,
        vram_plan=plan,
    )
    return result.args[0]


class H3SamplingBackendApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3SamplingBackendApply",
            display_name="Apply Planned H3 Backend",
            category="MiniMax H3/Planner",
            description=(
                "Applies the Kitchen or Spark route selected by H3 Sampling Planner: "
                "standard, GPU split or RAM offload. Spark uses sparse attention "
                "on eligible blocks. The route stays fixed during sampling."
            ),
            inputs=[
                io.Model.Input("model"),
                vram_planner_node.VramPlan.Input("execution_plan"),
            ],
            outputs=[
                io.Model.Output(display_name="MODEL"),
                io.String.Output(display_name="BACKEND_REPORT"),
            ],
            hidden=[io.Hidden.prompt],
        )

    @classmethod
    def execute(cls, model, execution_plan):
        if not isinstance(execution_plan, dict) or execution_plan.get("schema") != vram_plan.SCHEMA:
            raise ValueError("execution_plan must come from H3 Sampling Planner")
        backend = execution_plan.get("backend")
        if backend not in ("Kitchen", "Spark"):
            raise ValueError("execution_plan has an unknown backend: %r" % (backend,))
        plan_inputs = execution_plan.get("inputs") or {}
        if plan_inputs.get("backend", "Kitchen") != backend:
            raise ValueError("execution plan backend does not match its normalized inputs")
        spectrum_enabled = bool(execution_plan.get("spectrum_enabled", False))
        if bool(plan_inputs.get("spectrum_enabled", False)) != spectrum_enabled:
            raise ValueError("execution plan Spectrum mode does not match its normalized inputs")
        if backend == "Spark":
            estimate = execution_plan.get("spark_estimate")
            calibration_version = vram_plan.load_calibration().get("spark_estimate", {}).get("version")
            if not isinstance(estimate, dict) or estimate.get("active") not in ("stock", "rows_gpu", "host") or estimate.get("version") != calibration_version:
                raise ValueError("Spark execution requires the matching versioned auto-path estimate")
            if bool(estimate.get("spectrum_enabled")) != spectrum_enabled or int(estimate.get("history_slots", 0)) != int(execution_plan.get("spectrum_history_slots", 0)):
                raise ValueError("Spark estimate Spectrum/history inputs do not match the execution plan")

            if estimate['active'] != 'stock':
                from .runtime import spark_hg4
                spark_hg4.verify_device(estimate['active'], execution_plan.get('spark_device_check'))
        # Retain existing low-VRAM and numeric-identity patches in both modes.
        patched = _apply_kitchen_route(cls, model, execution_plan)
        if spectrum_enabled:
            # Spectrum is left unmodified. This model-local ComfyUI wrapper
            # injects a delegating Runtime proxy only for the current call.
            from . import spectrum_bridge
            spectrum_bridge.install(patched)
        if backend == "Spark":
            mode = estimate["active"]
            patched = _spark_attention(patched, mode)
            attention_note = (
                "Spark-Attn requested (keep %.1f%%, min tokens %d). Eligible blocks use Spark; "
                "path %s."
                % (SPARK_KEEP_PERCENT, SPARK_MIN_TOKENS, mode)
            )
        else:
            mode = execution_plan["kitchen_estimate"]["active"]
            attention_note = "Kitchen INT8 path %s." % mode

        report = "Backend: %s\n%s\n%s\nSpectrum: %s" % (
            backend,
            attention_note,
            "VRAM basis: Kitchen calibration" if backend == "Kitchen" else "VRAM basis: Spark %s / %s (step1 %s MiB; step2_n %s MiB)%s" % (
                mode, estimate["tile_version"], estimate[mode].get("step1"), estimate[mode].get("step2_n"),
                "; dense fallback at this shape" if estimate.get("eligible") is False else ""),
            ("enabled by the connected Spectrum node; history %s slots (%s MiB)" % (execution_plan.get("spectrum_history_slots", 0), estimate.get("history_mib", 0)) if spectrum_enabled and backend == "Spark" else ("enabled by the connected Spectrum node" if spectrum_enabled else "OFF")),
        )
        return io.NodeOutput(patched, report, ui=ui.PreviewText(report))
