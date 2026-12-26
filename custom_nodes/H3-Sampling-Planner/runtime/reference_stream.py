# SPDX-License-Identifier: GPL-3.0-or-later
"""Read file-backed, silent reference videos sequentially using the ComfyUI 0.49 decoder.

The stock reference node handles all pictures. Its call to CLIP.tokenize is
the boundary after those pictures and before Qwen. Add the video inputs there
in slot order, keeping the original VAE and text encoder unchanged.
"""
import contextlib
import itertools
import os
from dataclasses import dataclass

import torch


class _DiscardAlpha:
    def append(self, _frame):
        pass


def identity(path):
    s = os.stat(path)
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


@contextlib.contextmanager
def frames(source):
    import av
    from comfy_api.latest._input_impl import video_types
    video = source.video
    if identity(source.path) != source.identity:
        raise RuntimeError("Reference video changed. Reload the input and queue again.")
    with av.open(source.path, mode="r") as container:
        stream = video._get_first_video_stream(container)
        stream.thread_type = "AUTO"
        # Use the same 8-bit normalization path as get_components_internal.
        # The alpha store is only used for the decoder's type test.
        store = video_types.frame_store()
        if isinstance(store, video_types.HostFrames):
            store.append = _DiscardAlpha().append
        else:
            store = _DiscardAlpha()
        with contextlib.closing(video._decode_frames(container, stream, None, [], store)) as decoded:
            yield decoded
    if identity(source.path) != source.identity:
        raise RuntimeError("Reference video changed while reading it. Reload the input.")


@dataclass(frozen=True)
class FileVideo:
    video: object
    path: str
    identity: tuple
    shape: tuple
    width_limit: int
    frame_limit: int

    @classmethod
    def open(cls, video, width_limit, frame_limit):
        from comfy_api.latest._input_impl.video_types import VideoFromFile
        if type(video) is not VideoFromFile or not callable(getattr(video, '_decode_frames', None)):
            raise ValueError("Connect Load Video directly. For other sources use Get Video Components and the IMAGE input.")
        path = video.get_stream_source()
        if not isinstance(path, str) or not os.path.isfile(path) or video.get_frame_rate() != 24:
            raise ValueError("Streamed references require local video files at 24 fps.")
        desc = cls(video, path, identity(path), (), width_limit, frame_limit)
        # Container frame counts can be rounded, absent or wrong. Count decoded
        # frames, including any trim/crop, without ever collecting the batch.
        count, shape = 0, None
        with frames(desc) as it:
            for frame in it:
                if shape is None:
                    shape = frame.shape
                if frame.shape != shape or len(shape) != 3 or shape[2] != 3:
                    raise ValueError("The reference must decode to constant-size RGB frames.")
                count += 1
        if count < 5:
            raise ValueError("Ref2VA needs at least five decoded reference frames.")
        return cls(video, path, desc.identity, (count, *shape), width_limit, frame_limit)

    def geometry(self, length):
        from comfy_extras import nodes_minimax_h3 as h3
        n, h, w, _ = self.shape
        tw, th = h3.adapt_canvas(w, h)
        m = h3.CANVAS_MULTIPLE
        def align(a):
            return max(m, round(a / m) * m)
        if w * h < tw * th:
            tw, th = align(w), align(h)
        if self.width_limit and self.width_limit < tw:
            tw, th = self.width_limit, min(th, align(h * self.width_limit / w))
        used = min(n, h3.temporal_shape(length)[0], self.frame_limit or n)
        return tw, th, used - (used - 5) % 17

    def read(self, length):
        from comfy_extras import nodes_minimax_h3 as h3
        tw, th, used = self.geometry(length)
        # Keep the NCHW-backed stride of stock Lanczos, including at the VAE.
        batch = torch.empty((used, 3, th, tw), dtype=torch.float32, device='cpu').movedim(1, -1)
        got = 0
        with frames(self) as decoded:
            for a in itertools.islice(decoded, used):
                if a.shape != self.shape[1:]:
                    raise ValueError("Reference video dimensions changed after planning.")
                rgb = torch.from_numpy(a)
                if rgb.dtype == torch.uint8:
                    rgb = torch.div(rgb, 255.0)
                if rgb.dtype != torch.float32:
                    raise RuntimeError("Unexpected decoder pixel format.")
                batch[got].copy_(h3._resize(rgb.unsqueeze(0), tw, th, "disabled")[0])
                got += 1
        if got != used:
            raise RuntimeError("Fewer frames decoded than planned.")
        return batch


class AppendVideos:
    def __init__(self, clip, vae, sources, length):
        self.clip, self.vae, self.sources, self.length = clip, vae, sources, length
        self.blocks = []

    def tokenize(self, prompt, *, minimax_ref_items):
        from comfy_extras import nodes_minimax_h3 as h3
        if self.blocks:
            raise RuntimeError("Unexpected repeated reference tokenization.")
        for source in self.sources.values():
            batch = source.read(self.length)
            n, h, w = batch.shape[:3]
            sampled = batch[list(range(0, n, h3.FPS // 2))]
            minimax_ref_items.append(dict(type="video", data=sampled,
                                          timestamps=[i / 2.0 for i in range(len(sampled))]))
            latent = self.vae.encode(batch)
            del batch
            if tuple(latent.shape[2:]) != (h3.video_latent_t(n), h // 16, w // 16):
                raise RuntimeError("Unexpected reference VAE shape.")
            self.blocks.append(dict(kind="video", latent_t=latent.shape[2], latent_h=h//16,
                                    latent_w=w//16, ref_audio_t=0, latent=latent, audio_latent=None))
        return self.clip.tokenize(prompt, minimax_ref_items=minimax_ref_items)

    def encode_from_tokens_scheduled(self, tokens):
        return self.clip.encode_from_tokens_scheduled(tokens)

    def finish(self, output):
        import node_helpers
        from comfy_api.latest import io
        if len(self.blocks) != len(self.sources):
            raise RuntimeError("Reference video hook was not called.")
        cond, latent = output.result
        return io.NodeOutput(node_helpers.conditioning_set_values(
            cond, {"minimax_refs": self.blocks}, append=True), latent)
