# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""MiniMax H3 Sampling Planner for ComfyUI."""
from comfy_api.latest import ComfyExtension
from .runtime.extension import NODES, register_calibration_route
from .backend import H3SamplingBackendApply
from .planner import H3SamplingPlanner

WEB_DIRECTORY = './web'
__version__ = '1.0.0'


class H3SamplingPlannerExtension(ComfyExtension):
    async def get_node_list(self):
        register_calibration_route()
        return [H3SamplingPlanner, H3SamplingBackendApply, *NODES]


async def comfy_entrypoint() -> H3SamplingPlannerExtension:
    return H3SamplingPlannerExtension()
