# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''H3 Stream Decode Save: decode the video latent and encode it chunk by chunk.

The stock path allocates the whole decoded video as float32 (14.9 GiB at
2560x1440 / 362 frames), hands it to Create Video, and encodes it afterwards.
This node decodes with the MiniMax H3 video VAE and streams every finalized
chunk straight into the H.264 encoder, so host memory no longer grows with the
frame count. The saved video and audio decode to the same values as the stock
Create Video + Save Video path.

Limits: 8-bit sRGB, H.264, MP4. The node outputs no IMAGE. The stock path's
tiled-decode fallback is not used; when the decode does not fit the free VRAM
the node fails instead of tiling.
'''

import json
import logging
import os
import sys
import time

from comfy_api.latest import io, ui

from .stream_save import FrameSink, StreamingVideoWriter

STREAM_CATEGORY = 'MiniMax H3/Video'
FRAME_HASH_ENV = 'H3_STREAM_FRAME_HASH'


def _optional_release_video_vae(vae):
    '''Run a strict VAE phase release when a pack that provides one is loaded.'''
    for module in list(sys.modules.values()):
        release = getattr(module, '_strict_release_patcher', None)
        patcher_of = getattr(module, '_strict_vae_patcher', None)
        if callable(release) and callable(patcher_of):
            return release('video_vae_decode_to_encode_save', patcher_of(vae, 'video VAE'))
    return None


def release_attention_host_buffers():
    '''Free the pinned head-group buffer the sampler parked attention rows in; it is only reallocated if a sampler runs again.'''
    from . import head_group

    head_group.release_head_group_host_buffer()


def decode_to_writer(vae, latent, writer_factory):
    '''Decode ``latent`` with ``vae`` into the writer returned by ``writer_factory(shape)``.'''
    import comfy.model_management as model_management
    import comfy.model_prefetch

    model = vae.first_stage_model
    if not getattr(model, 'comfy_has_chunked_io', False):
        raise RuntimeError('H3 Stream Decode Save needs the MiniMax H3 video VAE')
    shape = tuple(model.decode_output_shape(latent.shape))
    writer = writer_factory(shape)
    try:
        sink = FrameSink(shape, writer)
        with model_management.cuda_device_context(vae.device):
            memory_used = vae.memory_used_decode(latent.shape, vae.vae_dtype)
            with comfy.model_prefetch.pause_malloc_graph():
                model_management.load_models_gpu(
                    [vae.patcher],
                    memory_required=memory_used,
                    force_full_load=vae.disable_offload,
                )
            free_memory = vae.patcher.get_free_memory(vae.device)
            reliable = getattr(model, 'comfy_decode_estimate_is_reliable', False)
            if reliable and memory_used > free_memory:
                raise RuntimeError(
                    'The decode needs %.1f GiB but %.1f GiB is free. The stock path would tile '
                    'here; H3 Stream Decode Save does not.'
                    % (memory_used / 2**30, free_memory / 2**30)
                )
            z = latent.to(device=vae.device, dtype=vae.vae_dtype)
            if (type(model).__name__ == 'MiniMaxH3VideoVAE' and z.ndim == 5
                    and z.shape[0] == 1 and z.shape[2] > 1 and not z.requires_grad
                    and not model.noncausal and model.tiling and model.frame_overlap > 0):
                from .temporal import _View
                decoder = _View(model)
                decoder.decode(z, output_buffer=sink)
                logging.info('[H3 stream temporal] finalized %d frames, overlap %d, transitions %d',
                             shape[2], model.frame_overlap, decoder.transitions)
            else:
                model.decode(z, output_buffer=sink)
        sink.finish_check()
        writer.close()
    except BaseException:
        writer.abort()
        raise
    return sink, writer, shape


class H3StreamDecodeSave(io.ComfyNode):
    '''Decode an H3 video latent and save it as MP4 without holding the frames.'''

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3StreamDecodeSave',
            display_name='H3 Stream Decode Save',
            category=STREAM_CATEGORY,
            description=(
                'Decodes a MiniMax H3 video latent chunk by chunk and encodes each finished '
                'chunk straight into an 8-bit sRGB H.264 MP4, so host memory does not grow '
                'with the frame count. Replaces VAE Decode + Create Video + Save Video; '
                'it outputs no IMAGE.'
            ),
            search_aliases=['H3 streaming decode', 'H3 save video', 'H3 low RAM decode'],
            inputs=[
                io.Latent.Input(
                    'samples',
                ),
                io.Vae.Input('vae'),
                io.Audio.Input('audio', optional=True),
                io.Float.Input('fps', default=24.0, min=1.0, max=120.0, step=1.0),
                io.Boolean.Input(
                    'release_host_buffers',
                    default=True,
                    optional=True,
                ),
                io.String.Input(
                    'filename_prefix', default='MiniMax_H3/movie'
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[io.String.Output('report')],
        )

    @classmethod
    def execute(cls, samples, vae, fps=24.0, filename_prefix='MiniMax_H3/movie', audio=None, release_host_buffers=True):
        import folder_paths
        from comfy.cli_args import args

        started = time.perf_counter()
        latent = samples['samples']
        if getattr(latent, 'is_nested', False):
            latent = latent.unbind()[0]
        if latent.ndim != 5 or latent.shape[0] != 1:
            raise ValueError(
                'H3 Stream Decode Save needs one video latent [1, 24, T, H, W], got %s'
                % (tuple(latent.shape),)
            )

        metadata = None
        if not args.disable_metadata:
            collected = {}
            if cls.hidden.extra_pnginfo is not None:
                collected.update(cls.hidden.extra_pnginfo)
            if cls.hidden.prompt is not None:
                collected['prompt'] = cls.hidden.prompt
            metadata = collected or None

        if release_host_buffers:
            release_attention_host_buffers()

        target = {}

        def make_writer(shape):
            frames, height, width = shape[2], shape[3], shape[4]
            folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix, folder_paths.get_output_directory(), width, height
            )
            name = f'{filename}_{counter:05}_.mp4'
            target.update(name=name, subfolder=subfolder, path=os.path.join(folder, name))
            writer = StreamingVideoWriter(
                target['path'],
                width,
                height,
                frames,
                fps,
                audio=audio,
                metadata=metadata,
                hash_path=os.environ.get(FRAME_HASH_ENV) or None,
            )
            return writer

        sink, writer, shape = decode_to_writer(vae, latent, make_writer)
        released = _optional_release_video_vae(vae)
        report = json.dumps(
            {
                'frames': shape[2],
                'width': shape[4],
                'height': shape[3],
                'file': target['path'],
                'encode_seconds': round(writer.encode_seconds, 2),
                'sink_seconds': round(sink.seconds, 2),
                'total_seconds': round(time.perf_counter() - started, 2),
                'vae_released': released is not None,
            },
            sort_keys=True,
        )
        logging.info('[H3 stream] %s', report)
        saved = ui.SavedResult(target['name'], target['subfolder'], io.FolderType.output)
        return io.NodeOutput(report, ui=ui.PreviewVideo([saved]))
