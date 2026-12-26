// Modified 2026-12-13 for head-tiled Spark routing with ordered BF16 inputs
// and batch size one. Reorder staged K and V separately to reuse the workspace.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Sol-Attn (arXiv 2607.24027) orchestration over one caller-allocated workspace:
//   preprocess  quantize Q/K/V, pool K/V per block, routing threshold
//   vtranspose  INT8 V^T for the exact stage's PV operand
//   route       choose the routed blocks; approximate tail from the centroids
//   exact       walk each routed list, resuming route's online softmax
// Entry paths: `launch_sol_attn` (post-rope q/k/v) or the chunked producer
// (`sol_producer_begin/chunk`, then `launch_sol_attn_core`). sm_80+, tuned
// for sm_120; tensors are (B, T, H, HEAD_DIM) bf16 or fp16 (the chunked producer
// takes bf16 only). On the q/k/v path k and v may be longer than q (seq_len
// queries, key_len keys): the query-side stages take one, the key-side
// stages the other.

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to
// link instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           void*, const void*, const void*, const void*,
                           int, int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, float, float, int, cudaStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_producer(const void*, const void*, const void*, const void*,
                         const void*, const void*, void*, void*, void*, void*,
                         void*, void*, void*, void*, void*, void*, void*, void*,
                         const void*, float, int, bool, int, int, int, int, int, int, int,
                         cudaStream_t);
void launch_sol_finish(void*, void*, void*, void*, const void*, const void*, void*,
                       const void*, int, int, int, int, int, int, float, float,
                       cudaStream_t);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int,
                           int64_t, int64_t, int64_t, int, cudaStream_t, const void*);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, void*, void*, void*, void*, void*,
                      void*, const void*, int,
                      int, int, int, int, int, int, int, int, int, int, int, int,
                      float, cudaStream_t, int);
void launch_sol_topk_threshold(const void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_sol_exact(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, int, void*,
                      int, int, int, int, int, int, float, int, cudaStream_t, const void*, const void*,
                      const void*, const void*, const void*, const void*, int);
void launch_sol_summary(const void*, const void*, const void*, const void*, void*, void*, void*, void*,
                        int, int, int, int, int, int, int, float, cudaStream_t);
void launch_sol_group_features(const void*, const void*, const void*, const void*, const void*, void*,
                               int, int, int, int, int, cudaStream_t);
void launch_sol_group_leaves(const void*, void*, int, int, int, int, cudaStream_t);
void launch_sol_reorder(const void*, const void*, void*,
                        void*, void*, void*, void*, void*, void*, void*, void*,
                        const void*, const void*, const void*, const void*, int,
                        int, int, int, int, int, int, int, cudaStream_t);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      int, int, int, int, int, int, int, int, int, float, cudaStream_t);
int sol_token_splits(int, int, int);

namespace {

constexpr int HD = sol::HEAD_DIM;
constexpr int BLK = sol::BLOCK;

// Slots start on 128 B lines (the workspace is a CUDA allocation, so it does too): a tile that starts
// mid-line costs the exact kernel a fifth fetch and twice the shared-memory writes per copy.
inline size_t align_slot(size_t n) { return (n + 127u) & ~(size_t)127u; }

// Workspace carve-up, a function of the shape and the token budget; exported by sol_attn_plan.
struct Plan {
    int Tp, NTB, NPAD, NQ;   // padded key tokens, key blocks (and padded), query blocks
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, skiP, sksb, svT, scratch;
    size_t total;
    // raster k / v rows staged for sol_attn_reorder: offsets into their own buffer of `stage` bytes, which the
    // caller releases once the carriers are regrouped (the output then takes its place)
    size_t rkiP, rksb, rvRow, stage;

    Plan(int B, int T, int Tk, int H, int n_tok) {
        NTB = (Tk + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;      // route reads pooled keys in 64-block groups
        NQ = (T + BLK - 1) / BLK;
        const size_t bh = (size_t)B * H, tok = (size_t)B * T * H;
        if (B!=1 || T!=Tk || n_tok!=0 || H<1 || H>56) throw std::runtime_error("lab unsupported");
        const size_t active = H < 7 ? H : 7;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align_slot(o + bytes); return s; };
        qiP     = take(tok * HD);
        qs      = take(tok * sizeof(float));
        kiP     = take(bh * Tp * HD);
        ksb     = take(bh * Tp * 2 * sizeof(float));
        vTi     = take(bh * HD * Tp);
        vsc     = take(bh * HD * sizeof(float));
        kciP    = take(bh * NPAD * HD);
        kcs     = take(bh * NPAD * sizeof(float));
        vcT     = take(bh * HD * NPAD * sizeof(uint16_t));
        thr     = take(bh * NQ * sizeof(float));
   // the only T^2 term

        cen8    = take(bh * NQ * HD);
        cens    = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)



        statsV  = take(bh * HD * sizeof(float));   // producer vamax accumulator
        qmean   = take(bh * NQ * HD * sizeof(float));     // f32 query-block means (coarse branch, token routing)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + sol::TOK_GROUP - 1) / sol::TOK_GROUP, W = (NTB + 31) / 32;
        vRow    = take(on * bh * Tp * HD);
        tokRef  = take(on * bh * NQ * sizeof(float));             // per query block (route)
        // also the summary tail's mask
        gCen8   = take(on * bh * NG * HD);                         // per group
        gCens   = take(on * bh * NG * sizeof(float));
        gRef    = take(on * bh * NG * sizeof(float));
        gBits   = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx  = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt  = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * sol::TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * bh;   // CTAs of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts = 0;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        // summary tail: one virtual key per key block
        skiP    = take(bh * NPAD * HD);
        sksb    = take(bh * NPAD * 2 * sizeof(float));
        svT     = take(bh * HD * NPAD);
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        // scratch is live through launch_sol_summary. Route/exact reuse it in the same stream.
        const size_t before_route=o;
        o=scratch;
        idx     = take(active * NQ * NTB * sizeof(uint16_t));
        cnt     = take(active * NQ * sizeof(int32_t));
        oPart   = take(active * NQ * HD * sizeof(uint16_t));
        mPart   = take(active * NQ * sizeof(float));
        lPart   = take(active * NQ * sizeof(float));
        tokBits = take(active * NQ * W * sizeof(uint32_t));
        total = o>before_route?o:before_route;
        o = 0;
        rkiP    = take(bh * Tp * HD);
        rksb    = take(bh * Tp * 2 * sizeof(float));
        rvRow   = take(bh * Tp * HD);
        stage = o;
        if (kiP + rksb != ksb || kiP + rvRow != vTi || kiP + stage > vsc)
            throw std::runtime_error("compact layout mismatch");
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > sol::NTOK_MAX || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to "
                                 + std::to_string(sol::NTOK_MAX) + ", got " + std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int key_len, int num_heads) {
    // a zero extent is a zero divisor in the Plan
    if (batch <= 0 || seq_len <= 0 || key_len <= 0 || num_heads <= 0)
        throw std::runtime_error("sol_attn: batch, the query and key lengths and num_heads must be positive");
    if ((max(seq_len, key_len) + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: sequence too long for 16-bit block ids");
    // gridDim.y for every stage.
    if ((int64_t)batch * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

// Throws if a launch since the last check was rejected, so the error is reported by the op that caused it.
void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": kernel launch failed: " + cudaGetErrorString(err));
}

}
// Plan dims and slot offsets, in the order sol_attn_plan_names lists them.
#if SOL_HEAD_DIM == 128
const char* const sol_attn_plan_names[] = {
    "Tp", "NTB", "NPAD", "NQ", "HD",
    "qiP", "qs", "kiP", "ksb", "vTi", "vsc", "kciP", "kcs", "vcT", "thr", "cen8", "cens",
    "idx", "cnt", "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokIdx", "tokCnt", "tokRef", "tokHist", "tokBits", "tokTiles", "tokTileCnt",
    "gCen8", "gCens", "gRef", "gBits", "tokPartO", "tokPartM", "tokPartL",
    "skiP", "sksb", "svT", "scratch", "rkiP", "rksb", "rvRow", "stage", "total", nullptr,
};
#endif
// Writes the values into out[0..count) and returns count; writes nothing if
// cap < count, so a caller with a fixed buffer can detect a grown Plan.
int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok,
                             int64_t* out, int cap) {
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ, HD,
        (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksb, (int64_t)p.vTi,
        (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT, (int64_t)p.thr,
        (int64_t)p.cen8, (int64_t)p.cens, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.oPart,
        (int64_t)p.mPart, (int64_t)p.lPart, (int64_t)p.statsV, (int64_t)p.qmean,
        (int64_t)p.vRow, (int64_t)p.tokIdx, (int64_t)p.tokCnt, (int64_t)p.tokRef, (int64_t)p.tokHist,
        (int64_t)p.tokBits, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt,
        (int64_t)p.gCen8, (int64_t)p.gCens, (int64_t)p.gRef, (int64_t)p.gBits,
        (int64_t)p.tokPartO, (int64_t)p.tokPartM, (int64_t)p.tokPartL,
        (int64_t)p.skiP, (int64_t)p.sksb, (int64_t)p.svT, (int64_t)p.scratch,
        (int64_t)p.rkiP, (int64_t)p.rksb, (int64_t)p.rvRow, (int64_t)p.stage, (int64_t)p.total,
    };
    const int count = (int)(sizeof(v) / sizeof(v[0]));
    if (cap >= count)
        for (int i = 0; i < count; ++i) out[i] = v[i];
    return count;
}

// ---- chunked producer path ----
void sol_producer_begin(void* workspace, int batch, int seq_len,
                                   int num_heads, int n_tok, cudaStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const size_t bh = (size_t)batch * num_heads;
    // route reads vcT's pad columns; statsV is an atomicMax accumulator
    cudaMemsetAsync(w + p.vcT, 0, bh * HD * p.NPAD * sizeof(uint16_t), stream);
    cudaMemsetAsync(w + p.statsV, 0, bh * HD * sizeof(float), stream);
}

void sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, bool split_half, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream,
    void* staging)   // sol_attn_reorder follows: k / V rows go to this buffer (Plan::stage bytes), else null
{
    validate_token_aug(n_tok);
    if (!split_half && HD / 32 % 2)   // norm_rope_rows: a lane must hold whole pairs
        throw std::runtime_error("sol_producer_chunk: head_dim " + std::to_string(HD)
                                 + " takes split-half rope pairs only");
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    char* s = reinterpret_cast<char*>(staging);
    launch_sol_producer(qkv, fab, qw, kw, kmean, vscale,
                        w + p.qiP, w + p.qs,
                        s ? s + p.rkiP : w + p.kiP, s ? s + p.rksb : w + p.ksb,
                        s ? nullptr : w + p.vTi, s ? s + p.rvRow : (n_tok ? w + p.vRow : nullptr),
                        w + p.vcT, w + p.scratch,
                        w + p.cen8, w + p.cens, w + p.qmean, w + p.statsV,
                        blen, rope_eps, rot_dim, split_half, t0, M, seq_len, p.Tp, num_heads,
                        p.NPAD, p.NQ, stream);
}

// Row-order planner: grouping features of the staged keys of blocks [b0, b0 + nblocks) (group_features).
void sol_group_features(const void* staging, const void* dir8, const void* dsc, const void* doff,
                                   void* feat, int batch, int seq_len, int num_heads,
                                   int b0, int nblocks, cudaStream_t stream)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    if (b0 < 0 || nblocks <= 0 || (b0 + nblocks) * BLK > seq_len)
        throw std::runtime_error("sol_group_features: blocks must be whole blocks of the sequence");
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_group_features(s + p.rkiP, s + p.rksb, dir8, dsc, doff, feat, batch * num_heads, p.Tp,
                              b0, nblocks, nblocks * BLK + 1, stream);
    check_launch("sol_group_features");
}

// Row-order planner: the last levels of the grouping tree, in place on perm (group_leaves).
#if SOL_HEAD_DIM == 128
void sol_group_leaves(const void* feat, void* perm, int bh, int n, int size, int total,
                                 cudaStream_t stream)
{
    if (bh <= 0 || bh > 65535)   // gridDim.y
        throw std::runtime_error("sol_group_leaves: batch * num_heads must be in [1, 65535], got "
                                 + std::to_string(bh));
    launch_sol_group_leaves(feat, perm, bh, n, size, total, stream);
    check_launch("sol_group_leaves");
}
#endif

// The staged raster carriers -> the kernels' carriers and block statistics in `order`, for
// launch_sol_attn_core with the same order; `staging` is free again once this has run.
// kmean / vscale: what the producer quantized with.
void sol_attn_reorder(void* workspace, const void* staging, const void* order,
                                 const void* kmean, const void* vscale,
                                 int batch, int seq_len, int num_heads, cudaStream_t stream,
                                 const void* vfac,   // per-chunk V scale / vscale [chunks, B*H, HD], or null
                                 int vfac_rows)      // rows per producer chunk
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_reorder(w + p.qiP, w + p.qs, const_cast<void*>(staging),
                       w + p.kiP, w + p.ksb, w + p.vTi, w + p.vcT, w + p.scratch,
                       w + p.cen8, w + p.cens, w + p.qmean, order, kmean, vscale, vfac, vfac_rows,
                       batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, stream);
    check_launch("sol_attn_reorder");
}

// vscale: the [B*H, HD] f32 scale the producer quantized V with.
// kmean_next / vamax_out ([B*H, HD] f32) receive this step's statistics.
void launch_sol_attn_core(
    void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail,
    int batch, int seq_len, int num_heads,
    float tau, float scale,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int n_tok, cudaStream_t stream,
    const void* order,   // [B*H, T] int32 row order of the carriers (sol_attn_reorder), or nullptr
    int topk_count, uint16_t* trace_idx, int32_t* trace_cnt, uint32_t* trace_bits)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = (size_t)batch * num_heads * HD * sizeof(float);
    cudaMemcpyAsync(w + p.vsc, vscale, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr,
                      w + p.cen8, w + p.cens, kmean_next, blen,
                      batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                      tau, scale_log2, stream);
    // No changes to scoring, tie handling, threshold selection or order of the exact walk.
    const int H=num_heads, T=seq_len, N=p.NQ, K=p.NTB, D=128, P=p.NPAD, T64=p.Tp;
    launch_sol_summary(w+p.kiP,w+p.ksb,w+p.vTi,w+p.qmean,w+p.scratch,w+p.skiP,w+p.sksb,w+p.svT,
                       1,T,T64,H,K,P,N,scale_log2,stream);
    for (int off=0;off<H;off+=7) {
        const int nh=H-off<7?H-off:7;
        const size_t q=(size_t)off*N, k=(size_t)off*P, hd=(size_t)off*D, raster=hd*T64;
        auto* ord=(const int32_t*)order+(size_t)off*T;
        auto route=[&](int score_pass) {
            launch_sol_route(w+p.cen8+q*D,w+p.cens+4*q,w+p.kciP+k*D,w+p.kcs+4*k,
                w+p.vcT+2*k*D,w+p.vsc+4*hd,w+p.thr+4*q,w+p.idx,w+p.cnt,
                w+p.oPart,w+p.mPart,w+p.lPart,nullptr,score_pass?nullptr:w+p.tokBits,
                nullptr,2,1,T,nh,K,P,N,sink_start,sink_end,sink_q_start,sink_q_end,0,0,scale_log2,stream,score_pass);
        };
        route(1);
        launch_sol_topk_threshold(w+p.idx,w+p.thr+4*q,nh,K,N,topk_count,sink_start,sink_end,stream);
        route(0);
        if (trace_idx) {
            size_t rows=(size_t)nh*N, W=(K+31)/32;
            cudaMemcpyAsync(trace_idx+q*K,w+p.idx,rows*K*2,cudaMemcpyDeviceToDevice,stream);
            cudaMemcpyAsync(trace_cnt+q,w+p.cnt,rows*4,cudaMemcpyDeviceToDevice,stream);
            cudaMemcpyAsync(trace_bits+q*W,w+p.tokBits,rows*W*4,cudaMemcpyDeviceToDevice,stream);
        }
        // Input Q and output remain token major with full H stride. K/V, order and summaries are head major.
        launch_sol_exact(w+p.qiP+hd,w+p.qs+off*4,w+p.kiP+raster,w+p.ksb+(size_t)off*T64*8,
            w+p.vTi+raster,w+p.vsc+hd*4,w+p.idx,w+p.cnt,w+p.oPart,w+p.mPart,w+p.lPart,
            nullptr,nullptr,nullptr,0,(char*)out+hd*2,nh,T,T64,H,N,K,scale_log2,sol::SOL_BF16,stream,ord,ord,
            w+p.skiP+k*D,w+p.sksb+k*8,w+p.svT+k*D,w+p.tokBits,P);
    }
    check_launch("spark tile");
    cudaMemcpyAsync(vamax_out,w+p.statsV,stats_bytes,cudaMemcpyDeviceToDevice,stream);
}

#include <cstring>
// The Python wrapper validates tensor pointers before calling this DLL entry point.
extern "C" __declspec(dllexport) int lab(int op, int64_t* a, int count) noexcept {
    try {
        if (!a || count<5 || a[0]<=0 || a[0]>450000 || a[1]<1 || a[1]>56) return -1;
        const int t=(int)a[0], h=(int)a[1];
        auto ptr=[&](int i){return reinterpret_cast<void*>(a[i]);};
        auto real=[&](int i){ double x; std::memcpy(&x,&a[i],8); return (float)x; };
        cudaStream_t stream=reinterpret_cast<cudaStream_t>(a[2]);
        const Plan p(1,t,t,h,0);
        if (op==0 && count==64) return sol_attn_plan(1,t,t,h,0,a,count);
        if (!ptr(3)||a[4]!=p.total) return -2;
        if (op==1 && count==5) sol_producer_begin(ptr(3),1,t,h,0,stream);
        else if (op==2 && count==17) {
            float eps=real(12);
            if (ptr(11)!=(char*)ptr(3)+p.kiP) return -5;
            sol_producer_chunk(ptr(3),ptr(5),ptr(6),ptr(7),ptr(8),ptr(9),ptr(10),nullptr,
                eps,(int)a[13],!!a[14],(int)a[15],(int)a[16],1,t,h,0,stream,ptr(11));
        } else if (op==3 && count==12 && a[11]==(int64_t)min(h,7)*p.Tp*136) {
            sol_attn_reorder(ptr(3),ptr(5),ptr(6),ptr(7),ptr(8),1,t,h,stream,ptr(9),(int)a[10]);
        } else if (op==4 && count==20) {
            float tau=real(10), scale=real(11);
            launch_sol_attn_core(ptr(3),ptr(5),ptr(6),ptr(7),ptr(8),nullptr,2,1,t,h,tau,scale,
                (int)a[12],(int)a[13],(int)a[14],(int)a[15],0,stream,ptr(9),(int)a[16],
                (uint16_t*)ptr(17),(int32_t*)ptr(18),(uint32_t*)ptr(19));
        } else return -3;
        return (int)cudaGetLastError();
    } catch (...) {return -4;}
}
