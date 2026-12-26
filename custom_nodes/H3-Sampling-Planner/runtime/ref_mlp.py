# SPDX-License-Identifier: GPL-3.0-or-later
"""Request-scoped Qwen prefill scratch reuse for MiniMax Ref2VA. No change to GEMMs."""
import contextlib
import contextvars
import threading
import torch
from torch.nn import functional as F

_ACTIVE = contextvars.ContextVar('h3_reference_mlp', default=None)


def product(activated, up, record):
    # SiLU with inplace=False returns an unaliased temporary on the stock path.
    if (not torch.is_grad_enabled() and type(activated) is torch.Tensor and type(up) is torch.Tensor
            and activated.is_contiguous() and activated.shape == up.shape
            and activated.dtype == up.dtype and activated.device == up.device
            and activated._base is None and activated.data_ptr() != up.data_ptr()):
        out = torch.mul(activated, up, out=activated)
        record['reused'] += 1
        record['tensor_bytes'] = max(record['tensor_bytes'], activated.numel() * activated.element_size())
        return out
    if record.get('required'):
        raise RuntimeError('Ref2VA: cannot reuse Qwen temporary under this memory estimate.')
    return activated * up


def _wrap(mlp, owner, stats):
    original = mlp.forward

    def forward(x, norm=None):
        if (_ACTIVE.get() is not owner or owner[0] != threading.get_ident() or norm is not None
                or torch.is_grad_enabled() or not x.is_cuda or mlp.merged_mlp
                or mlp.activation is not F.silu or mlp.combined_gate_up._v_weight is not None):
            if stats.get('required') and _ACTIVE.get() is owner:
                raise RuntimeError('Ref2VA: Qwen MLP execution differs from plan.')
            return original(x) if norm is None else original(x, norm=norm)
        from comfy import ops
        combined = ops.linear_input_act(mlp.combined_gate_up, x, None)
        if combined is not NotImplemented:
            raise RuntimeError('Ref2VA Qwen: combined MLP became active during prefill.')
        stats['calls'] += 1
        # Preserve the original input, per-projection quantization, dtype, shape,
        # order and SiLU. Only the pointwise product reuses a temporary.
        return mlp.down_proj(product(mlp.activation(mlp.gate_proj(x)), mlp.up_proj(x), stats))
    return forward


@contextlib.contextmanager
def scope(model, stats):
    from comfy.text_encoders.llama import MLP, TransformerBlock
    from comfy.ops import CombinedLinear
    stats.update(calls=0, reused=0, tensor_bytes=0, restored=False)
    layers = model.layers
    if len(layers) != 50 or any(
        type(layer) is not TransformerBlock or type(layer.mlp) is not MLP
        or 'forward' in vars(layer.mlp) or layer.mlp.merged_mlp
        or layer.mlp.activation is not F.silu
        or type(getattr(layer.mlp, 'combined_gate_up', None)) is not CombinedLinear
        or layer.mlp._forward_hooks or layer.mlp._forward_pre_hooks for layer in layers
    ):
        if stats.get('required'):
            raise RuntimeError('Ref2VA: Qwen MLP layout cannot use planned memory reuse.')
        stats.update(skipped=True, restored=True)
        yield
        return
    if stats.get('required') and any(
            getattr(layer.mlp.gate_proj, 'in_features', None) != 5120 or
            getattr(layer.mlp.gate_proj, 'out_features', None) != 25600
            for layer in layers):
        raise RuntimeError('Ref2VA: Qwen dimensions do not match memory estimate.')
    owner = (threading.get_ident(), object())
    token = _ACTIVE.set(owner)
    installed = []
    try:
        for layer in layers:
            fn = _wrap(layer.mlp, owner, stats)
            layer.mlp.__dict__['forward'] = fn
            installed.append((layer.mlp, fn))
        yield
    finally:
        recovered = 0
        for mlp, fn in reversed(installed):
            if vars(mlp).get('forward') is fn:
                del mlp.__dict__['forward']
                recovered += 1
        stats['restored'] = recovered == len(installed)
        _ACTIVE.reset(token)
