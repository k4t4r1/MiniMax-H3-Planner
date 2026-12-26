# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
'''Frame sink and streaming H.264 writer for MiniMax H3 decode-to-file.

MiniMaxH3VideoVAE.decode_temporal writes each finalized (blended and clamped)
chunk of frames, in time order, into an output buffer. It uses only
``buffer.shape[2]``, ``buffer[:, :, a:b]`` slicing and ``.copy_()``. FrameSink
stands in for that buffer and hands each frame to StreamingVideoWriter, so the
full float32 video never exists in host memory.

StreamingVideoWriter follows ``VideoFromComponents.save_to`` step by step for
8-bit sRGB H.264 in MP4: metadata before the streams, the audio stream added
before the first video frame, per-frame ``(frame * 255).clamp(0, 255).byte()``
on CPU float32, the video flush, then the audio. Preserve this order so the
streaming path matches the stock writer for the same frames.
'''

from fractions import Fraction
import hashlib
import json
import math
import os
import time

import torch



def frame_to_u8(frame):
    '''Convert one float32 [H, W, 3] CPU frame in [0, 1] exactly like save_to.'''
    # Multiplication owns this temporary, so clamp can reuse it without touching
    # the decoder's frame view. Arithmetic order and uint8 conversion are unchanged.
    scaled = frame * 255
    return scaled.clamp_(0, 255).byte().cpu().numpy()


def frame_sha256(image_u8):
    import numpy as np

    # hashlib consumes the contiguous buffer directly; do not allocate an extra
    # RGB8-sized Python bytes object for every diagnostic frame.
    return hashlib.sha256(np.ascontiguousarray(image_u8)).hexdigest()


class StreamingVideoWriter:
    '''Write an 8-bit sRGB H.264/MP4 file one frame at a time.'''

    def __init__(
        self,
        path,
        width,
        height,
        frame_count,
        frame_rate,
        audio=None,
        metadata=None,
        crf=None,
        preset=None,
        hash_path=None,
    ):
        import av

        from comfy_api.latest._input_impl import video_types as vt
        from comfy_api.latest._util import VideoCodec, VideoContainer

        self._av = av
        self._vt = vt
        self.final_path = path
        self.tmp_path = path + '.part'
        self.frame_count = frame_count
        self.frame_rate = Fraction(round(float(frame_rate) * 1000), 1000)
        self.written = 0
        self.encode_seconds = 0.0
        self._hash_file = None
        self._output = None
        self._tmp_open_attempted = False
        self._audio_stream = None
        self._finished = False
        self._aborted = False
        try:
            open_kwargs, output_format, output_codec = vt.video_output_config(
                path, VideoContainer.MP4, VideoCodec.H264
            )
            self._hash_file = open(hash_path, 'w', encoding='utf-8') if hash_path else None
            # Before this point we do not own any existing partial file. Once
            # open is attempted, it may create the file and then raise.
            self._tmp_open_attempted = True
            self._output = av.open(self.tmp_path, **open_kwargs)
            if metadata is not None:
                for key, value in metadata.items():
                    self._output.metadata[key] = json.dumps(value)
            self._pix_fmt = 'yuv420p'
            self._video_stream = self._output.add_stream(
                vt.VIDEO_ENCODERS[output_codec], rate=self.frame_rate
            )
            self._video_stream.width = width
            self._video_stream.height = height
            self._video_stream.pix_fmt = self._pix_fmt
            self._video_stream.options = vt.video_encoder_options(output_codec, crf, preset)
            vt.set_video_color_properties(self._video_stream.codec_context, 'sRGB')
            if audio:
                self._add_audio_stream(audio)
        except BaseException:
            self.abort()
            raise

    def _add_audio_stream(self, audio):
        source_rate = int(audio['sample_rate'])
        waveform = audio['waveform']
        waveform = waveform[0, :, : math.ceil((source_rate / self.frame_rate) * self.frame_count)]
        self._layout = {1: 'mono', 2: 'stereo', 6: '5.1'}.get(waveform.shape[0], 'stereo')
        self._source_rate = source_rate
        self._waveform = waveform
        self._audio_stream = self._output.add_stream('aac', rate=source_rate, layout=self._layout)

    def write_frame(self, frame):
        '''Encode one float32 [H, W, 3] CPU frame in [0, 1].'''
        started = time.perf_counter()
        image = frame_to_u8(frame)
        self.write_image(image, conversion_seconds=time.perf_counter() - started)

    def write_image(self, image, conversion_seconds=0.0):
        """Encode the same RGB8 array; conversion is still done by the producer."""
        if self._finished or self._aborted:
            raise RuntimeError('cannot write to a closed stream writer')
        started = time.perf_counter()
        if self._hash_file is not None:
            self._hash_file.write('%d %s\n' % (self.written, frame_sha256(image)))
        video_frame = self._av.VideoFrame.from_ndarray(image, format='rgb24')
        video_frame = video_frame.reformat(format=self._pix_fmt, dst_colorspace=self._vt.BT709_NCL)
        self._vt.set_video_color_properties(video_frame, 'sRGB')
        self._output.mux(self._video_stream.encode(video_frame))
        self.written += 1
        codec_seconds = time.perf_counter() - started
        self.encode_seconds += conversion_seconds + codec_seconds

    def close(self):
        '''Flush video, then audio, finish the file and move it into place.'''
        if self._finished:
            return
        if self._aborted:
            raise RuntimeError('cannot close an aborted stream writer')
        try:
            if self.written != self.frame_count:
                raise RuntimeError('streamed %d frames, expected %d' % (self.written, self.frame_count))
            self._output.mux(self._video_stream.encode(None))
            if self._audio_stream is not None:
                frame = self._av.AudioFrame.from_ndarray(
                    self._waveform.float().cpu().contiguous().numpy(),
                    format='fltp',
                    layout=self._layout,
                )
                frame.sample_rate = self._source_rate
                frame.pts = 0
                self._output.mux(self._audio_stream.encode(frame))
                self._output.mux(self._audio_stream.encode(None))
            self._output.close()
            if self._hash_file is not None:
                self._hash_file.close()
            os.replace(self.tmp_path, self.final_path)
            self._finished = True
        except BaseException:
            self.abort()
            raise

    def abort(self):
        '''Drop the partial file after a failure; safe after partial initialization.'''
        if self._finished or self._aborted:
            return
        self._aborted = True
        if self._output is not None:
            try:
                self._output.close()
            except BaseException:
                pass
        if self._hash_file is not None:
            try:
                self._hash_file.close()
            except BaseException:
                pass
        if self._tmp_open_attempted:
            try:
                os.remove(self.tmp_path)
            except OSError:
                pass


class _SinkSlice:
    def __init__(self, sink, start, stop):
        self._sink = sink
        self._start = start
        self._stop = stop

    def copy_(self, source):
        self._sink.accept(self._start, self._stop, source)
        return self


class FrameSink:
    '''Duck-typed output_buffer ([B, 3, T, H, W]) that streams frames to a writer.'''

    def __init__(self, shape, writer):
        self.shape = tuple(shape)
        if len(self.shape) != 5 or self.shape[:2] != (1, 3):
            raise ValueError('FrameSink supports [1, 3, T, H, W], got %s' % (self.shape,))
        if any(dimension <= 0 for dimension in self.shape[2:]):
            raise ValueError('FrameSink dimensions must be positive, got %s' % (self.shape,))
        self._writer = writer
        self._next_frame = 0
        self.seconds = 0.0

    def __getitem__(self, key):
        plain = isinstance(key, tuple) and len(key) == 5 and all(isinstance(k, slice) for k in key)
        if not plain or any(k != slice(None) for k in (key[0], key[1], key[3], key[4])):
            raise TypeError('FrameSink supports only [:, :, a:b, :, :] slicing')
        start, stop, step = key[2].indices(self.shape[2])
        if step != 1:
            raise ValueError('FrameSink: slice step must be 1')
        return _SinkSlice(self, start, stop)

    def copy_(self, source):
        '''Single-latent path of MiniMaxH3VideoVAE.decode: output_buffer.copy_(frame).'''
        self.accept(0, source.shape[2], source)
        return self

    def accept(self, start, stop, source):
        started = time.perf_counter()
        if start != self._next_frame:
            raise RuntimeError(
                'FrameSink: out-of-order write (start %d, expected %d)' % (start, self._next_frame)
            )
        if start < 0 or stop < start or stop > self.shape[2]:
            raise RuntimeError('FrameSink: slice %d:%d is outside %d frames' % (start, stop, self.shape[2]))
        expected_shape = (1, 3, stop - start, self.shape[3], self.shape[4])
        if tuple(source.shape) != expected_shape:
            raise RuntimeError(
                'FrameSink: part shape %s does not match slice %d:%d'
                % (tuple(source.shape), start, stop)
            )
        # Same route as the full buffer: float32 copy to CPU, then per-frame conversion on CPU.
        part = source.to(device='cpu', dtype=torch.float32)
        for index in range(stop - start):
            self._writer.write_frame(part[0, :, index].movedim(0, -1))
        self._next_frame = stop
        self.seconds += time.perf_counter() - started

    def finish_check(self):
        if self._next_frame != self.shape[2]:
            raise RuntimeError(
                'FrameSink: received %d of %d frames' % (self._next_frame, self.shape[2])
            )
