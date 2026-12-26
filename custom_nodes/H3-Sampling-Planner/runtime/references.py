# SPDX-License-Identifier: GPL-3.0-or-later
"""Ref2VA on ComfyUI 0.49. Keep frame tensors in the pack, metadata in the plan."""

import hashlib
import inspect
import math

from comfy_api.latest import io
from . import reference_memory, reference_stream

ReferencePack = io.Custom("H3_REFERENCE_PACK")
CONSUMER = "H3ReferenceToVideo"
PACK_NODE = "H3ReferencePack"
IMAGE_NAMES = [f"ref_image_{i}" for i in range(1, 10)]
VIDEO_NAMES = [f"ref_video_{i}" for i in range(1, 4)]
WARNING = ("Ref2VA は未較正です。参照VAE・画像処理・言語モデルのピークは暫定式で見積もります。"
           "参照元のCPU入力は物理RAMの概算に含み、リサイズなどの一時領域は含みません。")


def _ordered(inputs, names, minimum):
    inputs = inputs or {}
    if not isinstance(inputs, dict) or set(inputs).difference(names):
        raise ValueError("Ref2VA: use the numbered H3 Reference Pack inputs in the supported range.")
    ordered = {}
    for key in names:
        batch = inputs.get(key)
        if batch is None:
            continue
        shape = getattr(batch, 'shape', ())
        if len(shape) != 4 or shape[1] < 1 or shape[2] < 1 or shape[3] < 3:
            raise ValueError(f"{key}: expected a nonempty IMAGE batch [frames, height, width, RGB].")
        if shape[0] < minimum:
            raise ValueError(f"{key}: expected at least {minimum} frames at 24 fps, received {shape[0]}.")
        ordered[key] = batch
    return ordered


class H3ReferencePack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # 0.49 TemplatePrefix starts at zero. TemplateNames keeps API slot 9 / 3 usable.
        return io.Schema(
            node_id=PACK_NODE, display_name="H3 Reference Pack", category="MiniMax H3/Planner",
            description="Connect this output to both H3 Sampling Planner and H3 Reference to Video. "
                        "Numbered by connected order, images first. Video input takes silent 24 fps IMAGE batches.",
            inputs=[
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="match uses output area, max allows a 2048 px short edge. Image references only."),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("ref_image", tooltip="One picture per slot. Uses only the first frame."),
                    names=IMAGE_NAMES, min=0)),
                io.Autogrow.Input("ref_videos", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("ref_video", tooltip="24 fps IMAGE batch without audio. At least 5 frames. "
                                                              "Cropped to the output duration and the 17k+5 grid."),
                    names=VIDEO_NAMES, min=0)),
            ], outputs=[ReferencePack.Output(display_name="REFERENCE_PACK")])

    @classmethod
    def execute(cls, ref_image_size="match", ref_images=None, ref_videos=None):
        if ref_image_size not in ("match", "max"):
            raise ValueError("ref_image_size must be match or max.")
        images = _ordered(ref_images, IMAGE_NAMES, 1)
        videos = _ordered(ref_videos, VIDEO_NAMES, 5)
        if not (images or videos):
            raise ValueError("H3 Reference Pack: connect at least one image or silent 24 fps video batch.")
        return io.NodeOutput(dict(ref_image_size=ref_image_size, ref_images=images, ref_videos=videos))


class H3StreamReferencePack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3StreamReferencePack", display_name="H3 Reference Pack · Stream Video",
            category="MiniMax H3/Planner",
            description="Connect Load Video directly. One silent 24 fps file is processed at a time.",
            inputs=[
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match"),
                io.Int.Input("video_width_limit", default=0, min=0, max=8192, step=32, advanced=True,
                             tooltip="0 keeps stock processing. A smaller width changes the reference and output."),
                io.Int.Input("video_frame_limit", default=0, min=0, max=3600, advanced=True,
                             tooltip="0 uses the stock duration. A positive limit takes a prefix on the 17k+5 grid."),
                io.Autogrow.Input("ref_images", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("ref_image"), names=IMAGE_NAMES, min=0)),
                *[io.Video.Input(name, optional=True) for name in VIDEO_NAMES],
                io.Boolean.Input("auto_reference_width", default=False,
                                 tooltip="出力と尺を維持し、VRAM予算内で参照動画の共通幅上限を自動選択します。縮小すると生成結果が変わります。要 EXECUTION_PLAN 接続。"),
            ], outputs=[ReferencePack.Output(display_name="REFERENCE_PACK")])

    @classmethod
    def execute(cls, ref_image_size="match", video_width_limit=0, video_frame_limit=0,
                ref_images=None, auto_reference_width=False, **inputs):
        if (ref_image_size not in ("match", "max") or not 0 <= video_width_limit <= 8192
                or video_width_limit % 32 or (video_frame_limit and not 5 <= video_frame_limit <= 3600)):
            raise ValueError("Invalid image mode or video limits. Use width 0 or a multiple of 32 and length 0 or at least 5.")
        images = _ordered(ref_images, IMAGE_NAMES, 1)
        videos = {key: reference_stream.FileVideo.open(inputs[key], video_width_limit, video_frame_limit)
                  for key in VIDEO_NAMES if inputs.get(key) is not None}
        if not videos:
            raise ValueError("Connect at least one 24 fps Load Video output.")
        return io.NodeOutput(dict(ref_image_size=ref_image_size, ref_images=images,
                                  ref_videos=videos, streamed=True, auto_reference_width=auto_reference_width))


class H3ReferenceToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import nodes
        return io.Schema(
            node_id=CONSUMER, display_name="H3 Reference to Video", category="MiniMax H3/Planner",
            description="Stock MiniMax H3 Ref2VA with a shared pack. Refer to <Picture 1> or <Video 1> in the prompt. "
                        "Use the Ref2VA model and a video VAE.",
            inputs=[io.Clip.Input("clip"), io.Vae.Input("vae"), ReferencePack.Input("reference_pack"),
                    io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                    io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                    io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                    io.Int.Input("length", default=124, min=5, max=3600, step=17),
                    io.Custom("H3_VRAM_PLAN").Input("vram_plan", optional=True)],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()])

    @classmethod
    def execute(cls, clip, vae, reference_pack, prompt, width, height, length, vram_plan=None):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        if vae is None or getattr(vae, 'latent_dim', 3) != 3:
            raise ValueError("H3 Reference to Video needs the H3 video VAE.")
        if reference_pack.get('auto_reference_width'):
            from .reference_fit import resolve
            reference_pack = resolve(reference_pack, vram_plan, width, height, length, prompt)
        elif vram_plan and (vram_plan['inputs'].get('reference') or {}).get('auto_size'):
            raise ValueError("The reference sizing mode changed after planning.")
        phase = (vram_plan or {}).get('phases', {}).get('text_vision_encode', {})
        required = bool(phase.get('detail', {}).get('mlp_reuse_required'))
        with reference_memory.conditioning_clip(clip, vae, reference_pack['ref_videos'], length,
                                                require_scratch=required) as (scoped_clip, videos):
            proxy = reference_stream.AppendVideos(scoped_clip, vae, videos, length) if reference_pack.get('streamed') else None
            output = MiniMaxH3ReferenceToVideo.execute(
                clip=proxy or scoped_clip, vae=vae, prompt=prompt, width=width, height=height, length=length,
                ref_image_size=reference_pack['ref_image_size'],
                ref_images=reference_pack['ref_images'], ref_videos=None if proxy else videos)
            return proxy.finish(output) if proxy else output


def _vision_size(width, height, video):
    from comfy.text_encoders.minimax import process_video_block
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images, smart_resize
    params = inspect.signature(process_video_block if video else process_qwen2vl_images).parameters
    # MiniMaxQwen3VL -> Qwen3VL.preprocess_embed passes patch_size=16 explicitly for pictures.
    patch = params['patch_size'].default if video else 16
    factor = patch * params['merge_size'].default
    h, w = smart_resize(height, width, factor, params['min_pixels'].default, params['max_pixels'].default)
    return w, h, (w // factor) * (h // factor)


def describe(pack, width, height, frames, prompt):
    """Mirror stock reference sizing and sampling. Tokenize real labels and timestamps on CPU.

    No frame data is read and no image or packed row buffers are allocated. This also
    works for requests that will be rejected by the context or memory budget checks.
    """
    import torch
    from comfy_extras import nodes_minimax_h3 as h3
    from .vram_planner_node import get_tokenizer, TOKENIZER_KEY

    if not isinstance(prompt, str):
        raise ValueError("Ref2VA: connect a readable prompt or enter a literal prompt in H3 Reference to Video.")
    tokenizer, error = get_tokenizer()
    if tokenizer is None:
        raise ValueError(f"Ref2VA needs MiniMaxH3Tokenizer for preflight: {error}")
    mode = pack['ref_image_size']
    count, _, _ = h3.temporal_shape(frames)
    multiple = h3.CANVAS_MULTIPLE
    def align(x):
        return max(multiple, round(x / multiple) * multiple)

    items, records = [], []
    for kind, inputs in (('image', pack['ref_images']), ('video', pack['ref_videos'])):
        for name, data in inputs.items():
            n, h, w = map(int, data.shape[:3])
            if kind == 'image':
                scale = min(1., math.sqrt(width * height / (w * h)) if mode == 'match'
                            else h3.REF_IMAGE_SHORT_EDGE / min(w, h))
                tw, th = align(w * scale), align(h * scale)
                used = latent_t = samples = blocks = 1
                items.append(dict(type='image', data=None))
            else:
                tw, th = h3.adapt_canvas(w, h)
                if w * h < tw * th:
                    tw, th = align(w), align(h)
                used = min(n, count)
                used -= (used - 5) % 17
                if isinstance(data, reference_stream.FileVideo):
                    tw, th, used = data.geometry(frames)
                latent_t = h3.video_latent_t(used)
                samples = len(range(0, used, h3.FPS // 2))
                blocks = (samples + 1) // 2
                # The stock tokenizer slices and repeat-pads odd batches. Only T matters.
                items.append(dict(type='video', data=torch.empty((samples, 0), device='cpu'),
                                  timestamps=[i / 2.0 for i in range(samples)]))
            qw, qh, patches = _vision_size(tw, th, kind == 'video')
            # PackedLayout emits one ref_img segment per silent video or picture,
            # with 2x2 latent patches and a spatial compression factor of 16.
            records.append(dict(slot=name, kind=kind, input_width=w, input_height=h, input_frames=n,
                                width=tw, height=th, frames=used, latent_t=latent_t,
                                qwen_width=qw, qwen_height=qh, samples=samples, blocks=blocks,
                                patches=patches * blocks, rows=latent_t * (tw // 32) * (th // 32)))
    def tokenize(refs):
        batches = tokenizer.tokenize_with_weights(prompt, minimax_ref_items=refs)[TOKENIZER_KEY]
        if len(batches) != 1:
            raise ValueError("HARD_LIMIT: MiniMax H3 text segment exceeds the supported prompt length.")
        return batches[0]
    tokens = tokenize(items)
    # Empty text alone gets one fallback token, which is absent when there are references.
    plain = len(tokenize(None)) if prompt else 0
    blocks = sum(isinstance(item[0], dict) for item in tokens)
    if blocks != sum(r['blocks'] for r in records):
        raise ValueError("Ref2VA: the installed MiniMax tokenizer's vision block count differs from the planner.")
    return dict(ref_image_size=mode, width=width, height=height, frames=frames,
                prompt_sha256=hashlib.sha256(prompt.encode('utf8')).hexdigest(),
                prompt_tokens=plain, label_and_wrapper_tokens=len(tokens) - blocks - plain, items=records)
