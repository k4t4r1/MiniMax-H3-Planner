# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 katari and contributors
"""Ordered Spark HG4. Imported only for a split path."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
import ast
import ctypes as C
import hashlib, struct, types, inspect, mmap, threading, sys
from pathlib import Path
import torch
import comfy_kitchen as ck
import comfy_kitchen.backends.cuda as cu
from comfy_extras import nodes_sparse_attention as sp
from h3_optimizations.qkv.int8 import HeldConvRotINT8Linear as Hold
from h3_optimizations.normalized_rows import NormalizedRows, NORM1_SOURCE_KEY
from comfy.quant_ops import QuantizedTensor
from .spark_estimate import workspace


class SparkContractError(RuntimeError):
    """This split path failed a static or fully cleaned-up parity check."""


class _BitMismatch(RuntimeError):
    """Only a clean preflight failure can become a SparkContractError."""


DLL=Path(__file__).with_name('spark_tiles_multi.dll')
DIGEST='3007e4d323d740562ec2df45fe7b580825194333a0153331074c4c691ca1d286'
NATIVE={(8,0),(8,6),(8,9),(9,0),(10,0),(12,0),(12,1)}
def current_target():
    index=int(torch.cuda.current_device())
    cc=tuple(torch.cuda.get_device_capability(index))
    if cc not in NATIVE:
        raise SparkContractError(f'No native Spark HG4 image for CUDA:{index} SM{cc[0]}{cc[1]}.')
    return index, cc
def check_hash(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f'Spark HG4 incompatible file: {Path(path).name}')

check_hash(DLL, DIGEST)
fn=C.CDLL(str(DLL)).lab
fn.argtypes=[C.c_int,C.POINTER(C.c_int64),C.c_int]
fn.restype=C.c_int
keys='Tp NTB NPAD NQ HD qiP qs kiP ksb vTi vsc kciP kcs vcT thr cen8 cens idx cnt oPart mPart lPart statsV qmean vRow tokIdx tokCnt tokRef tokHist tokBits tokTiles tokTileCnt gCen8 gCens gRef gBits tokPartO tokPartM tokPartL skiP sksb svT scratch rkiP rksb rvRow stage total'.split()
def floats(v): return struct.unpack('q',struct.pack('d',v))[0]
def plan(t,h):
    rec=(C.c_int64*64)(t,h)
    if fn(0,rec,64)!=len(keys): raise RuntimeError('unsupported shape or native ABI')
    return dict(zip(keys,rec))
def bind(f,**kw):
    proxy=types.FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)
    proxy.__kwdefaults__=f.__kwdefaults__
    return proxy
def require(ok):
    if not ok:raise ValueError('unsupported Spark HG4 layout or CUDA contract')
def ptr(x,dtype,n):
    require(x.is_cuda and x.device.index==torch.cuda.current_device() and x.dtype==dtype and x.is_contiguous() and x.numel()==n and x.data_ptr()%16==0)
    return x.data_ptr()
class Bridge:
    def __init__(self):
        self.index=torch.cuda.current_device()
        self.calls=0
        self.parts=0
    def sol_attn_plan(self,b,t,h,*,token_aug,head_dim):
        require(b==1 and token_aug==0 and head_dim==128 and 0<h<=56 and 0<t<=450000)
        self.t,self.h=t,h
        require(h == 14)
        self.p=dict(_layout(t))
        return self.p
    def dispatch(self,op,ws,t,h,stream,*argv):
        require((self.t,self.h)==(t,h) and torch.cuda.current_device()==self.index and stream==torch.cuda.current_stream(self.index).cuda_stream)
        params=(t,h,stream,ptr(ws,torch.uint8,self.p['total']),self.p['total'],*argv)
        err=fn(op,(C.c_int64*len(params))(*params),len(params))
        if err:raise RuntimeError(f'Spark CUDA operation {op} failed with code {err}')
    def sol_producer_begin(self,ws,b,t,h,stream,*,token_aug,head_dim):
        require(b==1 and not token_aug and head_dim==128)
        self.dispatch(1,ws,t,h,stream)
    def sol_producer_chunk(self,ws,x,fab,qw,kw,km,vs,eps,rot,t0,m,b,t,h,stream,*,block_len,token_aug,split_half,staging,head_dim):
        require(b==1 and block_len is None and not token_aug and head_dim==128 and t0%64==0 and m>0 and t0>=0 and t0+m<=t and (m%64==0 or m+t0==t) and 0<rot<=128 and rot%8==0)
        bf,fp=torch.bfloat16,torch.float32
        self.dispatch(2,ws,t,h,stream,ptr(x,bf,m*3*h*128),ptr(fab,fp,t*rot*2),ptr(qw,bf,128),ptr(kw,bf,128),
            ptr(km,fp,h*128),ptr(vs,fp,h*128),ptr(staging,torch.uint8,self.p['stage']),floats(eps),rot,int(split_half),t0,m)
    def sol_attn_reorder(self,ws,stage,order,km,vs,b,t,h,stream,*,vfac,vfac_rows,head_dim):
        require(b==1 and head_dim==128 and (vfac is None or vfac_rows>0))
        vf=0 if vfac is None else ptr(vfac,torch.float32,((t+vfac_rows-1)//vfac_rows)*h*128)
        require(ptr(stage,torch.uint8,self.p['stage'])==ws.data_ptr()+self.p['kiP'])
        size=min(h,7)*self.p['Tp']*136
        temp=torch.empty(size,dtype=torch.uint8,device=ws.device)
        self.dispatch(3,ws,t,h,stream,ptr(temp,torch.uint8,size),ptr(order,torch.int32,h*t),
            ptr(km,torch.float32,h*128),ptr(vs,torch.float32,h*128),vf,vfac_rows,size)
    def sol_attn_core(self,ws,out,vs,km,vm,b,t,h,tau,scale,ss,se,qs,qe,stream,*,block_len,tail,token_aug,order,topk_count,head_dim):
        require(b==1 and head_dim==128 and block_len is None and tail==2 and not token_aug and 0<=ss<=se<=self.p['NTB'] and 0<=qs<=qe<=self.p['NQ'] and 0<=topk_count<=self.p['NTB'])
        extra=[0]*3
        self.dispatch(4,ws,t,h,stream,ptr(out,torch.bfloat16,t*h*128),ptr(vs,torch.float32,h*128),
            ptr(km,torch.float32,h*128),ptr(vm,torch.float32,h*128),ptr(order,torch.int32,t*h),
            floats(tau),floats(scale),ss,se,qs,qe,topk_count,*extra)
        self.calls+=1
        self.parts+=(h+6)//7
    def wrapped(self,order_kernel):
        bridge=self
        class Alloc:
            def __getattr__(self,name):return getattr(torch,name)
            def empty(self,*shape,**kw):
                if kw.get('dtype')==torch.uint8 and shape==(bridge.p['total'],):
                    require(not hasattr(self,'waiting'))
                    self.waiting=torch.empty(*shape,**kw)
                    return self.waiting
                if kw.get('dtype')==torch.uint8 and shape==(bridge.p['stage'],):
                    ws=self.waiting
                    del self.waiting
                    start=bridge.p['kiP']
                    require(start+shape[0]<=bridge.p['vsc'])
                    return ws[start:start+shape[0]]
                return torch.empty(*shape,**kw)
        class Features:
            def __init__(self,ws): self.ws=ws
            @property
            def device(self):return self.ws.device
            def __getitem__(self,k):
                require(isinstance(k,slice) and k.step is None and 0<=k.start<k.stop<=bridge.p['total'])
                if k.start==bridge.p['vTi']:
                    require(k.stop<=bridge.p['vsc'])
                    # Stock borrows V for feature rows. Raster V must survive here.
                    return self.ws.new_empty((k.stop-k.start,))
                return self.ws[k]
        def orderfn(ws,stage,p,*rest):
            require(ptr(stage,torch.uint8,p['stage'])==ws.data_ptr()+p['kiP'])
            return order_kernel(Features(ws),stage,p,*rest)
        return bind(cu.sol_attn_chunked,_C=self,_wrap_for_dlpack=lambda x:x,torch=Alloc(),_key_order_from_carriers=orderfn)


def _compat(ok, what):
    if not ok:
        raise SparkContractError(f"Spark HG4 incompatible {what}")


def _check_plan(p, t, h, split):
    """Ensure both native ABIs agree with the advertised budget and carrier layout."""
    stock, stage, compact = workspace(t, h)
    total = compact if split else stock
    n = (t + 63) // 64
    rows = n * 64
    pools = ((n + 63) // 64) * 64
    _compat(all(p.get(k) == v for k, v in dict(
        HD=128, Tp=rows, NTB=n, NQ=n, NPAD=pools, total=total, stage=stage,
        rkiP=0, rksb=h*rows*128, rvRow=h*rows*136).items()), 'workspace size or geometry')
    # The CUDA producer writes rows into these slots. Preserve the exact Q,
    # K and V offsets used by Python for routing and the staging alias.
    aligned = lambda x: (x + 127) // 128 * 128
    qs = aligned(t*h*128)
    k = qs + aligned(t*h*4)
    _compat(p['qiP'] == 0 and p['qs'] == qs and p['kiP'] == k
            and p['ksb'] == k + p['rksb'] and p['vTi'] == k + p['rvRow']
            and p['vsc'] == k + stage and p['vsc'] + 512*h <= total,
            'staging overlap')
    _compat(all(type(p[key]) is int and 0 <= p[key] <= total and p[key] % 128 == 0
                for key in keys[5:keys.index('rkiP')]), 'slot alignment or bounds')
    for key, length in [('statsV', h*512), ('qmean', h*n*512),
                        ('idx', (7 if split else h)*n*n*2),
                        ('scratch', h*512*(pools+3))]:
        _compat(p[key] + length <= total, f'{key} overrun')


@lru_cache(maxsize=32)
def _layout(t):
    # CPU integer arithmetic only, no tensor allocation. Also check each actual
    # run length on first use. The three plans intentionally differ in size.
    _compat(type(t) is int and 0 < t <= 450000, 'row count')
    for h in (56, 14):
        _check_plan(cu._C.sol_attn_plan(1, t, h, token_aug=0, head_dim=128), t, h, False)
    split = plan(t, 14)
    _check_plan(split, t, 14, True)
    return tuple(split.items())


def _directions(xsm, cnt, nd):
    # Small directional batches must match the full 56-head solver shape.
    orig_rows = xsm.shape[0]
    if orig_rows <= 224:
        xsm = xsm.repeat(4, 1, 1)
        cnt = cnt.repeat(4, 1, 1)
    mean = xsm.sum(1)
    gram = torch.bmm(xsm.transpose(1, 2), xsm) - (mean[:, :, None] * mean[:, None, :]) / cnt
    if orig_rows > 224:
        dirs = torch.cat([torch.linalg.eigh(piece)[1][:, :, -nd:].flip(-1)
                          for piece in gram.split(224)], dim=0)
    else:
        dirs = torch.linalg.eigh(gram)[1][:orig_rows, :, -nd:].flip(-1)
    return gram, dirs


@lru_cache(maxsize=1)
def _compact():
    """Replace a single verified expression block, independent of spacing or comments."""
    tree = ast.parse(inspect.getsource(cu._group_rows))
    _compat(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
            and tree.body[0].name == '_group_rows' and not tree.body[0].decorator_list,
            'group function')
    expected = ast.parse("""
mean = xsm.sum(1)
gram = torch.bmm(xsm.transpose(1, 2), xsm) - (mean[:, :, None] * mean[:, None, :]) / cnt
dirs = torch.linalg.eigh(gram)[1][:, :, -nd:].flip(-1)
projs = torch.bmm(xg, dirs.to(xg.dtype))
""").body
    matches = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for pos in range(len(node.body) - 3):
                if all(ast.dump(node.body[pos+i]) == ast.dump(expr) for i, expr in enumerate(expected)):
                    matches.append((node.body, pos))
    _compat(len(matches) == 1, 'group covariance or eigenvector computation')
    body, pos = matches[0]
    body[pos:pos+3] = ast.parse('gram, dirs = _hg4_dirs(xsm, cnt, nd)').body
    env = dict(cu._group_rows.__globals__, _hg4_dirs=_directions)
    exec(compile(tree, '<rows_14_fp56>', 'exec'), env)
    func = env['_group_rows']
    _compat('mean' not in func.__code__.co_names, 'group mean lifetime')
    return func


def _accepts(f, positional, *names):
    inspect.signature(f, follow_wrapped=False).bind(*([None]*positional), **dict.fromkeys(names))


def _references(f, **refs):
    # Our private wrappers replace symbols only in the copied function globals.
    used = inspect.getclosurevars(f).globals
    for key, obj in refs.items():
        _compat(key in used and used[key] is obj, f'{f.__qualname__} dependency {key}')


def _validate_contract():
    _compat(__debug__, 'Python validation (disable -O)')
    _compat(ck.sol_attn_chunked is cu.sol_attn_chunked and 128 in cu.SOL_ATTN_HEAD_DIMS,
            'chunked producer')
    _compat((sp.HEAD_DIM, sp.BLOCK_SIZE, sp.PRODUCER_CHUNK) == (128, 64, 4096), 'H3 dimensions')
    _compat((cu._SOL_GROUP_DIMS, cu._SOL_GROUP_DIRS, cu._SOL_GROUP_SAMPLES,
             cu._SOL_GROUP_BASIS_ROWS, cu._SOL_GROUP_SCORE_MAX) == (16, 4, 1024, 4096, 32766),
            'feature grouping settings')
    _accepts(sp.apply_block_sparse_attention, 1, 'tau', 'topk_ratio', 'vsa', 'spark_attn', 'start_percent',
             'end_percent', 'min_tokens','dense_blocks','sink_conditioning','extra_tokens','verbose')
    _accepts(sp.make_h3_block_patch, 3)
    _accepts(sp.h3_eligible, 6)
    _accepts(sp.h3_sparse_attention, 6)
    _accepts(sp.SparseAttnPatch.sol_attn_chunked, 7, 'rope_eps','sink_blocks','sink_q','key_order_from')
    _accepts(sp.SparseAttnPatch.sinks, 3)
    _accepts(cu.sol_attn_chunked, 5, 'kmean','vscale','tau','topk_ratio','token_aug',
             'rope_eps','sink_blocks','sink_q','key_order_from')
    _accepts(cu._key_order_from_carriers, 7)
    _accepts(cu._feature_basis, 3)
    _accepts(cu._group_rows, 1)
    _references(sp.apply_block_sparse_attention, make_h3_block_patch=sp.make_h3_block_patch)
    _references(sp.SparseAttnPatch.sol_attn_chunked, ck=ck)
    _references(cu.sol_attn_chunked, _C=cu._C, torch=torch, _wrap_for_dlpack=cu._wrap_for_dlpack,
                _key_order_from_carriers=cu._key_order_from_carriers)
    _references(cu._key_order_from_carriers, _feature_basis=cu._feature_basis, _group_rows=cu._group_rows)
    block = sp.make_h3_block_patch(types.SimpleNamespace(attn=None), 0, None)
    _references(block, h3_eligible=sp.h3_eligible)
    _references(inspect.getclosurevars(block).nonlocals['attention'], h3_sparse_attention=sp.h3_sparse_attention)
    for name in ('sol_producer_begin','sol_producer_chunk','sol_attn_reorder','sol_attn_core',
                 'sol_attn_plan','sol_group_features','sol_group_leaves'):
        _compat(callable(getattr(cu._C, name, None)), f'native function {name}')
    _compact()
    for t in (2241, 12288, 450000):
        _layout(t)


def _bindings():
    # Rebinding a dependency after the copied functions were built must not
    # silently pair an old closure with a new native or Python implementation.
    funcs = (sp.apply_block_sparse_attention, sp.make_h3_block_patch, sp.h3_sparse_attention,
             sp.h3_eligible, sp.SparseAttnPatch.sol_attn_chunked, sp.SparseAttnPatch.sinks,
             ck.sol_attn_chunked, cu.sol_attn_chunked, cu._key_order_from_carriers,
             cu._group_rows, cu._feature_basis, cu._wrap_for_dlpack)
    return (funcs, tuple(f.__code__ for f in funcs), cu._C, cu._C.sol_attn_plan, cu._C.sol_group_features,
            cu._C.sol_group_leaves, cu._C.sol_producer_begin, cu._C.sol_producer_chunk, cu._C.sol_attn_reorder,
            cu._C.sol_attn_core, sp.HEAD_DIM, sp.BLOCK_SIZE, sp.PRODUCER_CHUNK, cu._SOL_GROUP_DIMS,
            cu._SOL_GROUP_DIRS, cu._SOL_GROUP_SAMPLES, cu._SOL_GROUP_BASIS_ROWS, cu._SOL_GROUP_SCORE_MAX)


@lru_cache(maxsize=1)
def _checked_bindings():
    original = _bindings()
    _validate_contract()
    return original


def check_contract():
    """Cache structural checks. Verify live bindings each time without CUDA work."""
    try:
        _compat(_checked_bindings() == _bindings(), 'live bindings changed, restart ComfyUI')
    except SparkContractError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError, KeyError, OSError, SyntaxError, NameError) as exc:
        raise SparkContractError(f'Spark HG4 interface check failed: {exc}') from exc


_current = ContextVar("h3_spark_tiles", default=None)


def scoped_apply(mode):
    """Copy only the stock factory's globals. Keep its patch state, reset and pooling."""
    if not __debug__ or mode not in ('rows_gpu','host'):
        raise RuntimeError('Spark HG4 requires normal Python validation')
    device,_=current_target()
    check_contract()
    return _factory(mode, device)


@lru_cache(maxsize=16)
def _factory(mode,device):

    def dispatch(*args):
        ctx=_current.get()
        if ctx is None or ctx[0]!=mode or torch.cuda.current_device()!=device:
            raise RuntimeError('Spark HG4 outside its planned sampler')
        return ctx[1](*args)

    def checked_eligible(*args):
        if not sp.h3_eligible(*args):
            raise RuntimeError('Spark HG4 cannot silently change to dense attention')
        return True

    # Keep the real ComfyUI factory and both closures for Spectrum's block,
    # branch and pool-transition audit. No changes to module globals.
    factory=bind(sp.make_h3_block_patch,h3_sparse_attention=dispatch,h3_eligible=checked_eligible)
    def make_block(block,index,patch):
        replacement=factory(block,index,patch)
        attention=inspect.getclosurevars(replacement).nonlocals['attention']
        # Forward marker is the lazy residual contract with H3 Optimizations.
        attention.forward=bind(attention)
        attention.forward._h3_optimizations_lazy_norm_source=True
        return replacement
    return bind(sp.apply_block_sparse_attention,make_h3_block_patch=make_block)


def split_kernel(bridge):
    def basis(q,k,r):
        def qq():
            a=q()
            require(a.stride(0)==128 and a.shape[0]==14)
            return a.transpose(0,1).repeat(1,4,1).transpose(0,1)
        return cu._feature_basis(qq,lambda:k().repeat(4,1,1),r)[:14]
    order=bind(cu._key_order_from_carriers,_feature_basis=basis,_group_rows=_compact())
    return bridge.wrapped(order)


def same_bits(a,b,stage):
    if (a.dtype!=b.dtype or a.shape!=b.shape or a.device!=b.device
            or not torch.isfinite(a).all().item()
            or not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))):
        raise _BitMismatch(f'Spark HG4 bit mismatch at {stage}. Stopped before accepting output.')


# On an uncertain CUDA result keep the original storage alive. Never retry
# unregister blindly, and never switch to an unbudgeted pinned allocation.
_spill_owners = {}
_spill_lock = threading.Lock()


class _ExactSpill:
    def __init__(self, index):
        self.index = index
        self.tensor = self.stream = None
        self.state = 'empty'
        self.nbytes = 0

    def allocate(self, rows):
        require(self.state == 'empty' and rows > 0 and self.index == torch.cuda.current_device())
        n = rows * 3 * 14 * 128 * 2
        rt = torch.cuda.cudart()
        register, self.unregister, self.success = rt.cudaHostRegister, rt.cudaHostUnregister, rt.cudaError.success
        # Dedicated, page-aligned mapping. The tensor storage owns its lifetime
        # through frombuffer; do not close it while views may still exist.
        mapping = mmap.mmap(-1, n, access=mmap.ACCESS_WRITE)
        host = torch.frombuffer(mapping, dtype=torch.uint8, count=n).view(torch.bfloat16).view(3,rows,14,128)
        self.ptr = host.data_ptr()
        require(self.ptr % mmap.PAGESIZE == 0 and host.untyped_storage().nbytes() == n)
        with _spill_lock:
            if self.index in _spill_owners:
                raise RuntimeError('Spark host buffer active or retained after CUDA failure. Check tasks and restart ComfyUI after failure.')
            self.tensor, self.nbytes, self.state = host, n, 'register_uncertain'
            _spill_owners[self.index] = self
        status = register(self.ptr, n, 1)
        if status != self.success:
            raise RuntimeError(f'Spark cudaHostRegister failed ({status}); storage retained. Restart ComfyUI.')
        self.state = 'registered'
        require(host.is_pinned())
        return host

    def begin(self):
        require(self.state == 'registered' and self.stream is None and self.index == torch.cuda.current_device())
        self.stream = torch.cuda.current_stream(self.index)

    def finish(self):
        if self.stream is not None:
            self.stream.synchronize()
            self.stream = None

    def release(self):
        if self.state in ('empty','released'):
            return
        if self.state != 'registered':
            raise RuntimeError(f'Spark host buffer {self.state}. Restart ComfyUI.')
        self.finish()  # also on interrupted copies; always the original stream
        with torch.cuda.device(self.index):
            self.state = 'unregister_uncertain'
            status = self.unregister(self.ptr)
            if status != self.success:
                raise RuntimeError(f'Spark cudaHostUnregister failed ({status}); storage retained. Restart ComfyUI.')
            self.state = 'released'
        with _spill_lock:
            del _spill_owners[self.index]
        self.tensor = None

    def cleanup(self, record):
        error = sys.exc_info()[1]
        try:
            self.release()
        except BaseException as exc:
            record['spill_cleanup_error'] = repr(exc)
            if error is None:
                raise
            if hasattr(error, 'add_note'):
                error.add_note('Spark spill cleanup: '+repr(exc))
        finally:
            record.update(spill_state=self.state, spill_registered_bytes=self.nbytes,
                          spill_page_bytes=((self.nbytes+mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE)


def _probe(index,mode):
    spill = _ExactSpill(index) if mode == 'host' else None
    try:
        return _probe_body(index, spill)
    except _BitMismatch as exc:
        # Discard tensor-bearing tracebacks before considering an alternative.
        mismatch = str(exc)
        torch.cuda.current_stream(index).synchronize()
    finally:
        if spill is not None:
            spill.cleanup({})
    # Only a clean numerical failure can be retried on a different route.
    torch.cuda.empty_cache()
    raise SparkContractError(mismatch)


def _probe_body(index,spill):
    # Private RNG and CPU-only return data. Exercise first and pooled attention
    # on the same T and QKV as stock, including the ragged final tile.
    device=torch.device('cuda',index)
    gen=torch.Generator(device=device).manual_seed(1371297)
    t=2241
    data=torch.randn((t,3,56,128),device=device,dtype=torch.bfloat16,generator=gen)
    rope=torch.randn((t,1,64,2,2),device=device,dtype=torch.float32,generator=gen)
    norm=tuple(torch.ones(128,device=device,dtype=torch.bfloat16) for _ in range(2))
    bridge=Bridge()
    kernel=split_kernel(bridge)
    km=vs=None
    masks=dict(tau=1.3,topk_ratio=.2,sink_blocks=[0,2],sink_q=[0,2],key_order_from=128)
    host=spill.allocate(t) if spill is not None else None
    if spill is not None:
        spill.begin()
    for j in range(2):
        if j:data.neg_()
        # Two chunks on the first pass also exercise ragged vfac routing.
        chunk_size = t if j else 1536
        y,next_k,next_v=cu.sol_attn_chunked(lambda:iter(data.view(t,-1).split(chunk_size)),t,56,rope,norm,kmean=km,vscale=vs,**masks)
        for i in range(4):
            sl=slice(14*i,14*(i+1))
            chunk=data[:,:,sl,:].contiguous().view(t,-1)
            part,k,v=kernel(lambda:iter(chunk.split(chunk_size)),t,14,rope,norm,
                            kmean=None if km is None else km[sl],vscale=None if vs is None else vs[sl],**masks)
            if host is not None and i<3:
                host[i].copy_(part[0],non_blocking=False)
                part=host[i].unsqueeze(0).to(device,non_blocking=True)
            same_bits(y[:,:,sl,:],part,'attention')
            same_bits(next_k[sl],k,'kmean')
            same_bits(next_v[sl],v,'vscale')
            del part,k,v,chunk
        km,vs=next_k,next_v
        del y
    require((bridge.calls,bridge.parts)==(8,16))
    if spill is not None:
        spill.finish()
    else:
        torch.cuda.current_stream(index).synchronize()
    return t


def _passed(index,cc,mode,precision):
    import time
    then=time.perf_counter()
    with torch.inference_mode():
        t=_probe(index,mode)
    torch.cuda.empty_cache()
    return t,round(time.perf_counter()-then,4)


def validate(mode):
    from . import environment_check as ec
    scoped_apply(mode)
    index,cc=current_target()
    precision=torch.get_float32_matmul_precision()
    result=ec.probe(mode,index,cc,precision,lambda:_passed(index,cc,mode,precision))
    return dict(device=index,sm=cc[0]*10+cc[1],mode=mode,precision=precision,
                passes=2,dll_sha256=DIGEST,passed=True,**result)


def verify_device(mode,proof):
    index,cc=current_target()
    if not proof or proof.get('device')!=index or proof.get('mode')!=mode or proof!=validate(mode):
        raise RuntimeError('Spark HG4 device or self-test changed after planning. Re-run the planner.')


@contextmanager
def run(estimate, record, proof):
    mode=estimate['active']
    verify_device(mode,proof)
    _layout(estimate['rows'])
    record['self_test']=dict(proof)
    require(mode in ('rows_gpu','host') and _current.get() is None)
    bridge=Bridge()
    host=None
    exact=_ExactSpill(bridge.index) if mode=='host' else None
    count=0
    def never(*a):return False
    def packed(w,lo,hi):
        p=w._params
        assert not p.tiled and not p.transposed and p.convrot and p.convrot_groupsize==256
        assert w._qdata.shape==(21504,5376) and w._qdata.dtype==torch.int8
        def pick(a):
            return a.view(3,56,128,*a.shape[1:])[:,lo:hi].contiguous().view(-1,*a.shape[1:])
        scale=p.scale if p.scale.numel()==1 else pick(p.scale)
        codes=pick(w._qdata)
        return QuantizedTensor(codes,w._layout_cls,replace(p,orig_shape=tuple(codes.shape),scale=scale))
    def check_linear(m):
        assert not m._forward_hooks and not m._forward_pre_hooks and not m.weight_function and not m.bias_function
        assert getattr(m,'pre_quant_scale',None) is None and not getattr(m,'comfy_force_cast_weights',False)
        assert m.bias is None and not m._full_precision_mm and 'forward' not in vars(m)
    def hook(attn,x,rope_freqs,transformer_options,patch,block_index):
        nonlocal count
        source=transformer_options.get(NORM1_SOURCE_KEY)
        assert isinstance(source,NormalizedRows) and source.attention_residual_pending and source._x is x
        assert not torch.is_grad_enabled()
        count+=1
        residual=x
        x=source
        t,h=x.shape[0],attn.heads
        assert (t,h,attn.head_dim)==(estimate['rows'],56,128)
        assert patch.spark_attn and not patch.vsa and patch.sink_conditioning=='exact_kv_and_rows'
        assert patch.tau==1.3 and patch.topk_ratio==0.2 and not patch.extra_tokens
        sink,sink_q=patch.sinks(transformer_options,t)
        require(sink==sink_q and sink[0]==0 and 0<=sink[1]*64<t)
        assert x._output is None and x.dtype==torch.bfloat16
        nr=(t+4095)//4096
        assert block_index==(count-1)%50
        key=(block_index,t,tuple(transformer_options.get('uuids',())))
        check_linear(attn.qkv_proj)
        check_linear(attn.out_proj)
        sample=residual[:1]
        assert sample.dtype==torch.bfloat16 and sample.shape==(1,5376)
        first=key not in patch.pooled
        require(first == (count <= 50))
        poolfn=sp.SparseAttnPatch.sol_attn_chunked
        def with_core(core):
            return bind(poolfn,ck=types.SimpleNamespace(sol_attn_chunked=core))
        def original_chunks():
            raise RuntimeError("Spark HG4 cannot materialize full QKV")
        weights=tuple(m.weight.to(device=x.device) for m in (attn.q_norm,attn.k_norm))
        opts=dict(rope_eps=attn.q_norm.eps,sink_blocks=list(sink),sink_q=list(sink),key_order_from=sink[1]*64)
        inputs=(key,original_chunks,t,h,rope_freqs,weights)
        def grouped(groups,spill):
            width=h//groups
            require(groups==4 and width==14)
            kernel=split_kernel(bridge)
            nproj=0
            def core(_chunks,t,h,freqs,weights,**kw):
                nonlocal nproj,host
                parts=[]
                if spill and host is None:
                    with torch.inference_mode():
                        require(t*10752 == estimate['host']['host_pinned_bytes'])
                        host=exact.allocate(t)
                if spill:
                    exact.begin()
                with Hold(attn.qkv_proj,sample) as held:
                    if count==1:
                        mini=x[0:64]
                        full=held._linear(mini,held.weight).view(64,3,56,128)
                    for i in range(groups):
                        lo,hi=width*i,width*(i+1)
                        weight=packed(held.weight,lo,hi)
                        if count==1:
                            same_bits(full[:,:,lo:hi,:],held._linear(mini,weight).view(64,3,14,128),'live QKV')
                            if i==groups-1:
                                record['qkv_probe_rows']=64
                                del full,mini
                        def make():
                            nonlocal nproj
                            for start in range(0,t,4096):
                                z=x[start:start+4096]
                                chunk=held._linear(z,weight)
                                nproj+=1
                                del z
                                yield chunk
                                del chunk
                        opts2=kw.copy()
                        if not first:
                            for k in ('kmean','vscale'): opts2[k]=kw[k][lo:hi].contiguous()
                        a,km,vs=kernel(make,t,width,freqs,weights,**opts2)
                        if spill and i<3:
                            # Blocking D2H establishes ownership, including across streams and failures.
                            host[i].copy_(a[0],non_blocking=False)
                            parts.append((host[i].unsqueeze(0),km,vs))
                        else:
                            parts.append((a,km,vs))
                        del a,km,vs
                        del weight
                assert nproj==groups*nr
                km,vs=(torch.cat(col,0) for col in list(zip(*parts))[1:])
                # Keep K=7168 intact. Never sum head-wise partial products.
                with Hold(attn.out_proj,sample) as out:
                    for start in range(0,t,4096):
                        stop=min(t,start+4096)
                        # Keep a single full-width QKV output row tile on the GPU.
                        if spill:
                            tile=torch.cat([a[0,start:stop].to(residual.device,non_blocking=True) for a,_,_ in parts],1).view(-1,7168)
                        else:
                            tile=torch.cat([a[0,start:stop] for a,_,_ in parts],1).view(-1,7168)
                        source.write_attention_residual(tile,start,stop,out.linear,never)
                        del tile
                y=source.finish_attention_residual()
                assert y is residual and source._output is None
                if spill:
                    exact.finish()
                return y,km,vs
            return with_core(core)(patch,*inputs,**opts)
        result=grouped(4,mode=='host')
        require(bridge.calls==4*count and bridge.parts==8*count)
        patch.log_once(('producer',t),f'sparse producer path: {t} tokens, sinks {sink}/{sink}, key-grouped from row {sink[1]*64}, packed HG4 {mode}')
        return result

    token=_current.set((mode,hook))
    try:
        yield
        if not count or count%50 or bridge.calls!=count*4 or bridge.parts!=count*8:
            raise RuntimeError(f"Spark HG4 incomplete execution: {count} attention calls")
    finally:
        _current.reset(token)
        record.update(calls=count,cores=bridge.calls,tiles=bridge.parts,restored=True,
                      host_bytes=0 if host is None else host.numel()*2,dll_sha256=DIGEST)
        host=None
        if exact is not None:
            exact.cleanup(record)
