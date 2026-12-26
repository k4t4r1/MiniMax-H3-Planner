# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Call-local capacity bridge for the unmodified Spectrum H3 runtime.

The wrapper is attached to one ComfyUI ModelPatcher. It copies only the
transformer-options mapping for the current diffusion call and substitutes a
delegating Spectrum runtime proxy there; no Spectrum module or class is patched.
"""

from __future__ import annotations

import math
import logging
import inspect
from typing import Any

LOG = logging.getLogger(__name__)
LOG_PREFIX = "[H3 Sampling Planner]"
WRAPPER_KEY = "h3_sampling_planner_spectrum_capacity_v1"
RUNTIME_KEY = "spectrum_h3_runtime"
PINNED_FINAL_LAYER_MARKER = "_h3_optimizations_final_layer_pinned"


class PinnedForecastCapacityError(RuntimeError):
    """Raised when the monolithic pinned forecast cannot fit in current VRAM."""


def _check_pinned_forecast_capacity(
    inner: Any,
    device: Any,
    expected_shape: tuple[int, ...],
    dtype: Any,
    audio_rows: int,
    video_rows: int,
) -> None:
    """Check the additional monolithic Spectrum forecast before it allocates.

    The method intentionally returns for CPU and non-pinned final layers. The
    512 MiB planner margin is already part of the planner decision and is not
    added again here.
    """
    if getattr(device, "type", None) != "cuda":
        return

    import torch

    try:
        current_device = int(torch.cuda.current_device())
    except Exception as exc:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity gate could not identify the active CUDA device: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    device_index = getattr(device, "index", None)
    if device_index is not None and int(device_index) != current_device:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity gate refused a device mismatch: "
            f"forecast device={device}, current CUDA device={current_device}"
        )

    layer = getattr(inner, "final_layer", None)
    forward = getattr(layer, "forward", None)
    if not bool(getattr(forward, PINNED_FINAL_LAYER_MARKER, False)):
        return
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError) as exc:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check cannot inspect the live FinalLayer grids contract"
        ) from exc
    if not {"sigma", "sample_sigmas", "grids"}.issubset(parameters):
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check requires the ComfyUI 0.48 grids FinalLayer contract"
        )
    try:
        import nodes
        import sys

        spectrum_node = nodes.NODE_CLASS_MAPPINGS.get("SpectrumApplyMiniMaxH3")
        package = getattr(spectrum_node, "__module__", "").rpartition(".")[0]
        minimax = sys.modules.get(package + ".minimax_h3")
        native_module = minimax._native_module(inner)
        contract = minimax._final_layer_pdd_contract(native_module)
        stream_supported = minimax._final_layer_stream_supported(inner)
    except Exception as exc:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check could not verify the native grids/monolithic contract: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if contract != "grids":
        raise PinnedForecastCapacityError(
            f"Spectrum pinned forecast requires the ComfyUI 0.48 grids contract; found {contract!r}"
        )
    if stream_supported:
        raise PinnedForecastCapacityError(
            "Spectrum pinned FinalLayer unexpectedly qualifies for CPU slab streaming; refusing to change the reviewed monolithic forecast path"
        )

    video_head = getattr(layer, "video_out", None)
    audio_head = getattr(layer, "audio_out", None)
    if video_head is None or not hasattr(video_head, "in_features"):
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check cannot inspect the live video head"
        )
    pdd_steps = int(getattr(layer, "pdd_steps", 1))
    if pdd_steps < 1 or int(video_head.out_features) % pdd_steps:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check found an invalid PDD video head"
        )

    try:
        item_bytes = torch.empty((), dtype=dtype).element_size()
        hidden_bytes = math.prod(expected_shape) * item_bytes
        video_dim = int(video_head.out_features) // pdd_steps
        video_output_bytes = int(video_rows) * video_dim * 4
        pinned_weight_bytes = (int(video_head.in_features) * video_dim + video_dim) * 4
        audio_output_bytes = 0
        if audio_rows and audio_head is not None:
            audio_dim = int(audio_head.out_features) // pdd_steps
            audio_output_bytes = int(audio_rows) * audio_dim * 4
    except Exception as exc:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity check could not size the live H3 tensors: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    required_bytes = hidden_bytes + video_output_bytes + audio_output_bytes + pinned_weight_bytes
    read_memory = getattr(forward, "_h3_planner_read_device_memory", None)
    if not callable(read_memory):
        raise PinnedForecastCapacityError(
            "Pinned Spectrum forecast requires the Planner NVML callback."
        )
    try:
        sample, error = read_memory()
    except Exception as exc:
        sample, error = None, f"{type(exc).__name__}: {exc}"
    if sample is None or error is not None:
        raise PinnedForecastCapacityError(
            "Spectrum pinned forecast capacity gate could not read NVML memory for the current CUDA device UUID: "
            f"{error or 'no sample'}"
        )
    free_bytes = int(sample["free_mib"]) * (1 << 20)
    if free_bytes < required_bytes:
        mib = 1 << 20
        raise PinnedForecastCapacityError(
            "Spectrum pinned monolithic forecast capacity gate failed before allocation: "
            f"estimated additional need={required_bytes / mib:.1f} MiB "
            f"(hidden={hidden_bytes / mib:.1f}, final_head="
            f"{(video_output_bytes + audio_output_bytes + pinned_weight_bytes) / mib:.1f}, "
            f"existing planner margin not re-added), NVML free={free_bytes / mib:.1f} MiB "
            f"(source={sample.get('source', 'NVML UUID')})"
        )
    LOG.warning(
        "%s Spectrum pinned forecast capacity check passed: estimated_additional_mib=%.1f nvml_free_mib=%.1f source=%s",
        LOG_PREFIX,
        required_bytes / (1 << 20),
        free_bytes / (1 << 20),
        sample.get("source", "NVML UUID"),
    )


def _topology_row_count(topology: Any, name: str) -> int:
    """Read a required row count from Spectrum's immutable topology tuple."""
    if not isinstance(topology, tuple):
        raise PinnedForecastCapacityError(
            "Spectrum runtime API changed: topology is not the reviewed tuple shape"
        )
    for item in topology:
        if isinstance(item, tuple) and len(item) == 2 and item[0] == name:
            value = item[1]
            if isinstance(value, int) and value >= 0:
                return value
    raise PinnedForecastCapacityError(
        f"Spectrum runtime API changed: topology lacks integer {name}"
    )


def _runtime_proxy_class(runtime_type):
    """Build the exact Spectrum Runtime subclass needed by its isinstance guard."""
    class SpectrumRuntimeProxy(runtime_type):
        def __new__(cls, runtime, inner, input_device):
            proxy = object.__new__(cls)
            object.__setattr__(proxy, "_h3_runtime", runtime)
            object.__setattr__(proxy, "_h3_inner", inner)
            object.__setattr__(proxy, "_h3_input_device", input_device)
            object.__setattr__(proxy, "_h3_forecast_call", None)
            return proxy

        def __init__(self, runtime, inner, input_device):
            # SpectrumH3Runtime.__init__ allocates controller state; this proxy
            # must delegate all state and methods to the already-live runtime.
            pass

        def __getattribute__(self, name):
            if name in {
                "_h3_runtime", "_h3_inner", "_h3_input_device", "_h3_forecast_call", "__class__", "__dict__",
                "__getattribute__", "__setattr__", "__new__",
                "begin_model_call", "predict",
            }:
                return object.__getattribute__(self, name)
            runtime = object.__getattribute__(self, "_h3_runtime")
            return getattr(runtime, name)

        def __setattr__(self, name, value):
            if name.startswith("_h3_"):
                object.__setattr__(self, name, value)
            else:
                setattr(object.__getattribute__(self, "_h3_runtime"), name, value)

        def begin_model_call(self, run_id, step_id, *, topology, labels, expected_shape):
            runtime = object.__getattribute__(self, "_h3_runtime")
            result = runtime.begin_model_call(
                run_id,
                step_id,
                topology=topology,
                labels=labels,
                expected_shape=expected_shape,
            )
            if not isinstance(result, tuple) or len(result) != 2:
                raise PinnedForecastCapacityError(
                    "Spectrum runtime API changed: begin_model_call must return (call_id, actual)"
                )
            call_id, actual = result
            if not actual:
                normalized_shape = tuple(int(v) for v in expected_shape)
                audio_rows = _topology_row_count(topology, "target_audio_rows")
                video_rows = _topology_row_count(topology, "target_video_rows")
                if (
                    len(normalized_shape) != 3
                    or normalized_shape[0] != 1
                    or normalized_shape[1] != audio_rows + video_rows
                ):
                    raise PinnedForecastCapacityError(
                        "Spectrum runtime API changed: target rows do not match the reviewed H3 feature shape"
                    )
                object.__setattr__(
                    self,
                    "_h3_forecast_call",
                    (
                        int(call_id),
                        normalized_shape,
                        audio_rows,
                        video_rows,
                    ),
                )
            return result

        def predict(self, run_id, step_id, call_id, *args, **kwargs):
            forecast_call = object.__getattribute__(self, "_h3_forecast_call")
            object.__setattr__(self, "_h3_forecast_call", None)
            if forecast_call is None or int(call_id) != forecast_call[0]:
                raise PinnedForecastCapacityError(
                    "Spectrum runtime API changed: predict does not match a recorded forecast model call"
                )
            device = kwargs.get("device")
            dtype = kwargs.get("dtype")
            if device is None or dtype is None:
                raise PinnedForecastCapacityError(
                    "Spectrum runtime API changed: predict must provide its effective device and dtype"
                )
            input_device = object.__getattribute__(self, "_h3_input_device")
            forward = getattr(
                getattr(object.__getattribute__(self, "_h3_inner"), "final_layer", None),
                "forward",
                None,
            )
            if (
                getattr(input_device, "type", None) == "cuda"
                and getattr(device, "type", None) != "cuda"
                and bool(getattr(forward, PINNED_FINAL_LAYER_MARKER, False))
            ):
                raise PinnedForecastCapacityError(
                    "Spectrum pinned FinalLayer forecast unexpectedly moved a CUDA input to CPU slabs; "
                    "refusing to change the reviewed monolithic numerical path"
                )
            _check_pinned_forecast_capacity(
                object.__getattribute__(self, "_h3_inner"),
                device,
                forecast_call[1],
                dtype,
                forecast_call[2],
                forecast_call[3],
            )
            runtime = object.__getattribute__(self, "_h3_runtime")
            return runtime.predict(run_id, step_id, call_id, *args, **kwargs)

    SpectrumRuntimeProxy.__name__ = f"H3Planner{runtime_type.__name__}Proxy"
    return SpectrumRuntimeProxy


def _make_wrapper():
    try:
        from comfy.patcher_extension import WrappersMP
        import nodes
        import sys

        spectrum_node = nodes.NODE_CLASS_MAPPINGS.get("SpectrumApplyMiniMaxH3")
        if spectrum_node is None:
            raise RuntimeError("SpectrumApplyMiniMaxH3 is not registered")
        package = getattr(spectrum_node, "__module__", "").rpartition(".")[0]
        runtime_module = sys.modules.get(package + ".runtime")
        sampling_module = sys.modules.get(package + ".sampling")
        minimax_module = sys.modules.get(package + ".minimax_h3")
        SpectrumH3Runtime = getattr(runtime_module, "SpectrumH3Runtime", None)
        if not isinstance(SpectrumH3Runtime, type):
            raise RuntimeError("Spectrum's loaded runtime class could not be resolved")
        if getattr(sampling_module, "RUNTIME_KEY", None) != RUNTIME_KEY:
            raise RuntimeError("Spectrum sampling.RUNTIME_KEY does not match the reviewed key")
        if callable(getattr(minimax_module, "_check_pinned_forecast_capacity", None)):
            raise RuntimeError(
                "Spectrum capacity bridge requires the unmodified Spectrum source; "
                "the external compatibility gate is present"
            )
    except Exception as exc:
        raise RuntimeError(
            "Spectrum capacity bridge requires the reviewed ComfyUI wrapper API and Spectrum H3 runtime: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    proxy_type = _runtime_proxy_class(SpectrumH3Runtime)

    def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
        options = dict(transformer_options or {})
        if RUNTIME_KEY not in options:
            raise RuntimeError(
                "Spectrum capacity bridge did not receive its runtime; Spectrum wrapper order or API changed"
            )
        runtime = options[RUNTIME_KEY]
        if not isinstance(runtime, SpectrumH3Runtime):
            raise RuntimeError(
                "Spectrum capacity bridge found an unknown runtime implementation; refusing to bypass the gate"
            )
        input_device = None
        if isinstance(x, (tuple, list)) and len(x) == 2:
            input_device = getattr(x[0], "device", None)
        options[RUNTIME_KEY] = proxy_type(runtime, executor.class_obj, input_device)
        return executor(
            x,
            timestep,
            context,
            options,
            *args,
            **kwargs,
        )

    return WrappersMP, wrapper


def install(model_patcher) -> bool:
    """Attach the call-local bridge to one ComfyUI model patcher.

    Returns True if newly installed, False if this model already has it.
    """
    if not callable(getattr(model_patcher, "add_wrapper_with_key", None)):
        raise RuntimeError(
            "Spectrum capacity bridge requires ComfyUI 0.48 ModelPatcher.add_wrapper_with_key"
        )
    wrappers_mp, wrapper = _make_wrapper()
    try:
        existing = model_patcher.get_wrappers(wrappers_mp.DIFFUSION_MODEL, WRAPPER_KEY)
    except Exception:
        existing = None
    if existing:
        return False
    model_patcher.add_wrapper_with_key(wrappers_mp.DIFFUSION_MODEL, WRAPPER_KEY, wrapper)
    return True

