# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Memory-efficient temporal decoding for H3 without global hooks.

Uses ComfyUI's original spatial decoder, temporal schedule, overlap weights,
float32 arithmetic and output writer. Inference only, fresh tile canvas required.
"""
class _View:
    def __init__(self,model):
        self.base=model
        self.transitions=0
    def __getattr__(self,name):
        return getattr(self.base,name)

    def blend(self,a,b,blend_extent,dim):
        # Called only by decode_temporal. Spatial blends run on the real model.
        if dim!=-3 or not self.base.tiling or a.device!=b.device or a.dtype!=b.dtype:
            raise RuntimeError('Unsupported temporal overlap')
        n=min(blend_extent,a.shape[2],b.shape[2])
        if n<=0 or a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr():
            raise RuntimeError('Invalid or aliased overlap')
        self.transitions+=1
        # The freshly decoded canvas owns b; no other consumer reads its prefix.
        # Restrict the original blend to its output extent to skip the tail cat.
        prefix=b[:,:,:n]
        prefix.copy_(self.base.blend(a,prefix,n,dim))
        return b

    def _finalize_pixels(self,x):
        # Deferred only within this scope. _Range.copy_ finalizes each group.
        return x

    def decode_temporal(self,z,output_buffer):
        if (output_buffer is None or z.shape[0]!=1 or self.base.noncausal or
                not self.base.tiling or self.base.frame_overlap<=0 or z.requires_grad):
            raise RuntimeError('H3 temporal decoding requires a fresh tiled canvas and a single stream.')
        target=_Output(self.base,output_buffer)
        type(self.base).decode_temporal(self,z,target)
        if target.pos!=target.shape[2]:
            raise RuntimeError('Incomplete temporal decode')
        return output_buffer

    def decode(self,z,output_buffer):
        return type(self.base).decode(self,z,output_buffer=output_buffer)


class _Output:
    def __init__(self,model,sink):
        self.model=model
        self.sink=sink
        self.shape=sink.shape
        self.pos=0
    def __getitem__(self,key):
        if len(key)!=5 or any(key[i]!=slice(None) for i in (0,1,3,4)):
            raise RuntimeError('Unexpected output slice')
        a,b,s=key[2].indices(self.shape[2])
        if a!=self.pos or s!=1:
            raise RuntimeError('Non-sequential output')
        return _Range(self,a,b)


class _Range:
    def __init__(self,target,start,end):
        self.target=target
        self.start=start
        self.end=end
    def copy_(self,x):
        out=self.target
        if x.shape[2]!=self.end-self.start or self.start!=out.pos:
            raise RuntimeError('Wrong frame count')
        # Derive the group from the native temporal overlap, never the resolution.
        for group in x.split(out.model.frame_overlap,dim=2):
            stop=out.pos+group.shape[2]
            out.sink[:,:,out.pos:stop,:,:].copy_(out.model._finalize_pixels(group))
            out.pos=stop
        return self
