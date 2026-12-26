# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Registration and live previews for the Sampling Planner."""

import logging


from . import vram_plan
from .audio_guide import H3AudioGuide, H3AudioGuideInput
from .final_layer_pregate import H3FinalLayerPreGate
from .frame_input import H3FrameInput
from .plan_report_view import H3PlanReportView
from .plan_sampler import H3PlanSamplerSelect
from .references import H3ReferencePack, H3ReferenceToVideo, H3StreamReferencePack
from .stream_node import H3StreamDecodeSave
from .text_vision_boundary import H3TextVisionBoundary

NODES = (H3StreamDecodeSave, H3FinalLayerPreGate, H3TextVisionBoundary, H3AudioGuide, H3AudioGuideInput, H3FrameInput, H3PlanReportView, H3PlanSamplerSelect,
             H3ReferencePack, H3ReferenceToVideo, H3StreamReferencePack)
CALIBRATION_ROUTE = '/h3_sampling_planner/vram_calibration'
GPU_ROUTE = '/h3_sampling_planner/gpu'      # which GPU the plan is for (nvidia-smi's number, the PCI bus), for the display
_ROUTE_REGISTERED = []


def register_calibration_route():
    '''GET /h3_sampling_planner/vram_calibration: the calibration file the Python plan and web/vram_plan_core.js both read. Never raises (the display says it could not read it).'''
    if _ROUTE_REGISTERED:
        return True
    try:
        from aiohttp import web
        from server import PromptServer
        instance = getattr(PromptServer, 'instance', None)
        if instance is None:
            return False

        @instance.routes.get(CALIBRATION_ROUTE)
        async def vram_calibration(_request):
            return web.json_response(vram_plan.load_calibration())

        @instance.routes.get(GPU_ROUTE)
        async def gpu_identity(_request):
            from . import vram_headroom, vram_planner_node
            if vram_planner_node.comfy_runs_on_cpu():
                return web.json_response({'cpu_mode': True})
            identity, reason = vram_headroom.device_identity()      # never initializes CUDA, never allocates VRAM
            return web.json_response({'cpu_mode': False, 'identity': identity, 'reason': reason})
        @instance.routes.post('/h3_planner/environment/recheck')
        async def recheck(request):
            from . import environment_check
            if request.content_type != 'application/json':
                raise web.HTTPUnsupportedMediaType()
            queue = getattr(instance, 'prompt_queue', None)
            if queue is not None and queue.get_tasks_remaining():
                return web.json_response({'queued':False, 'reason':'busy'}, status=409)
            import asyncio
            persisted = await asyncio.to_thread(environment_check.invalidate)
            return web.json_response({'queued': True, 'persistent': persisted})
        _ROUTE_REGISTERED.append(True)
        return True
    except Exception as exc:  # noqa: BLE001 - the display is a convenience
        logging.warning('[H3 Sampling Planner] the VRAM calibration route %s was not registered: %s: %s', CALIBRATION_ROUTE, type(exc).__name__, exc)
        return False
