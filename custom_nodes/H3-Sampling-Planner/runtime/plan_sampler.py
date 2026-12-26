# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Select the actual sampler from the planner's mode, not a UI-only value.

The selector receives the same plan that guards sampling. No duplicate switch or
sampler widget can become stale when the workflow is edited or queued by API.
"""
from comfy_api.latest import io
from .vram_planner_node import VramPlan
from . import vram_plan as plan_core


class H3PlanSamplerSelect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3PlanSamplerSelect', display_name='H3 Planner Sampler',
            category='MiniMax H3/Planner',
            description='Uses the sampler selected in H3 Sampling Planner.',
            inputs=[VramPlan.Input('vram_plan')],
            outputs=[io.Custom('SAMPLER').Output(display_name='SAMPLER')],
        )

    @classmethod
    def execute(cls, vram_plan):
        import comfy.samplers
        if not isinstance(vram_plan, dict) or vram_plan.get('schema') != plan_core.SCHEMA:
            raise ValueError('H3 Plan Sampler requires a valid planner plan')
        name = vram_plan.get('expected_sampler', 'euler')
        if name not in comfy.samplers.KSampler.SAMPLERS:
            raise ValueError('H3 Plan Sampler: unsupported sampler %r' % name)
        return io.NodeOutput(comfy.samplers.sampler_object(name))
