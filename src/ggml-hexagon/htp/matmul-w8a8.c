// nightmare (dit/115): the W8A8 INT8 HMX 2D matmul driver for this fork.
//
// Derived from llama.cpp ggml/src/ggml-hexagon/htp/matmul-hmx-w8a8.c at commit 6790357d4f
// (https://github.com/ggml-org/llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
// The kernels (activation quantizer, weight requantizer, HMX core, output epilogue) are upstream's, unchanged, in
// hmx-mm-w8a8-kernels.h. What is ours: the loop below runs them on this fork's older infrastructure (work queue,
// HMX queue, per-thread DMA queues, DDR pointers instead of upstream's dma pipelines), and our repacked weight tiles
// are converted in VTCM to the byte order upstream's tiles have before they are requantized.
//
// Why: Snapdragon 8s Gen 3 / 8s Gen 4 (Hexagon v73 builds) compute fp16 HMX wrong (zeros), so the DiT runs with HMX
// off on HVX, 25x slower. Their 8-bit HMX is the way back to the matrix unit (docs/ENGINE-PERF.md section 5).

#pragma clang diagnostic ignored "-Wunused-function"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hmx-utils.h"
#include "hmx-queue.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "matmul-ops.h"
#include "matmul-w8a8-ex.h"

#if __HVX_ARCH__ >= 73

#include "hmx-w8a8-compat.h"
#include "hvx-q2-k.h"
#include "hmx-mm-w8a8-kernels.h"

// --- our tiles -> upstream's weight.b byte order, in place, per tile ---
//
// Q4_0 (ours): byte cp*32 + row = q[row][2cp] | q[row][2cp+1] << 4, 16 column pairs, scales (f16 per row) at +512.
// Upstream: vector b (128 B), byte row*4 + j = q[row][8b+j] | q[row][8b+4+j] << 4, scales at +512. Our vector v holds
// k 8v..8v+7, so it maps to upstream's vector v.
static inline void nm_w8a8_fix_q4_0_tile(uint8_t * restrict tile) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        HVX_Vector     V = ((HVX_Vector *) tile)[v];
        HVX_Vector     L = Q6_V_vand_VV(V, m0f);          // k = 2cp
        HVX_Vector     H = Q6_Vub_vlsr_VubR(V, 4);        // k = 2cp + 1
        HVX_VectorPair W = Q6_W_vshuff_VVR(H, L, -1);     // per row: (k 2cp, 2cp+1); lo = cp 4v, 4v+1, hi = 4v+2, 4v+3
        HVX_Vector     A = Q6_Vh_vshuff_Vh(Q6_V_lo_W(W)); // per row: k 8v .. 8v+3
        HVX_Vector     B = Q6_Vh_vshuff_Vh(Q6_V_hi_W(W)); // per row: k 8v+4 .. 8v+7
        ((HVX_Vector *) tile)[v] = Q6_V_vor_VV(A, Q6_Vh_vasl_VhR(B, 4));
    }
}

// Q8_0 (ours): byte cp*64 + 2*row + {0,1} = q[row][2cp + {0,1}], scales at +1024.
// Upstream: vector b, byte row*4 + j = q[row][4b+j]. Our vector v = column pairs 2v, 2v+1: one halfword shuffle.
static inline void nm_w8a8_fix_q8_0_tile(uint8_t * restrict tile) {
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        ((HVX_Vector *) tile)[v] = Q6_Vh_vshuff_Vh(((HVX_Vector *) tile)[v]);
    }
}

// Q2_K tiles already hold upstream's bytes (row * 4 + k % 4), so they need no fix.
// F8_E4M3 (ours, the fp8 HMX layout): byte g*128 + row*4 + b holds k 4g + {0,2,1,3}[b]. Upstream: k 4g + b.
static inline void nm_w8a8_fix_f8_tile(uint8_t * restrict tile) {
    const HVX_Vector keep = Q6_V_vsplat_R(0xff0000ff);
    const HVX_Vector b1   = Q6_V_vsplat_R(0x0000ff00);
    const HVX_Vector b2   = Q6_V_vsplat_R(0x00ff0000);
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        HVX_Vector V = ((HVX_Vector *) tile)[v];
        HVX_Vector r = Q6_V_vand_VV(V, keep);
        r = Q6_V_vor_VV(r, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(V, 8), b1));
        r = Q6_V_vor_VV(r, Q6_V_vand_VV(Q6_Vw_vasl_VwR(V, 8), b2));
        ((HVX_Vector *) tile)[v] = r;
    }
}

static inline void nm_w8a8_fix_tiles(int wtype, uint8_t * base, uint32_t n_tiles, uint32_t stride) {
    switch (wtype) {
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_MXFP4:  // dit/139: the same nibbles, its 32 exponent bytes at +512 left alone
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_q4_0_tile(base + (size_t) t * stride); }
            break;
        case HTP_TYPE_Q8_0:
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_q8_0_tile(base + (size_t) t * stride); }
            break;
        case HTP_TYPE_F8_E4M3:
            for (uint32_t t = 0; t < n_tiles; ++t) { nm_w8a8_fix_f8_tile(base + (size_t) t * stride); }
            break;
        default:
            break;
    }
}

// --- weight requantization (upstream's hmx_w8a8_rescale_weight_chunk, even split, plus the layout fix) ---

typedef struct {
    int_weight_rescale_state_t st;
    int32_t                    weight_type;
    uint32_t                   n_tasks;
    uint32_t                   n_units;
    struct htp_thread_trace *  traces;
} nm_w8a8_rescale_job_t;

static void nm_w8a8_rescale_worker(unsigned int n, unsigned int i, void * data) {
    nm_w8a8_rescale_job_t *            job = (nm_w8a8_rescale_job_t *) data;
    const int_weight_rescale_state_t * st  = &job->st;
    struct htp_thread_trace *          tr  = &job->traces[i];
    (void) n;

    const uint32_t base  = job->n_units / job->n_tasks;
    const uint32_t rem   = job->n_units % job->n_tasks;
    const uint32_t start = i * base + (i < rem ? i : rem);
    const uint32_t end   = start + base + (i < rem ? 1 : 0);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (uint32_t u = start; u < end; ++u) {
        const uint32_t ct       = u / st->n_groups;
        const uint32_t g        = u - ct * st->n_groups;
        const uint32_t n_tiles  = (g + 1u < st->n_groups) ? HTP_MM_HMX_W8A8_KGROUP_TILES : st->tail_tiles;
        uint8_t *      src_base = (uint8_t *) st->src_raw +
                             ((size_t) ct * st->n_k_tiles + (size_t) g * HTP_MM_HMX_W8A8_KGROUP_TILES) * st->aligned_tile_size;
        nm_w8a8_fix_tiles(job->weight_type, src_base, n_tiles, st->aligned_tile_size);
        rescale_int_weight_unit(st, ct, g, u);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void nm_w8a8_rescale_fill(nm_w8a8_rescale_job_t * job, struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht,
                                 void * raw, uint8_t * wt, size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                                 uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride) {
    memset(job, 0, sizeof(*job));
    int_weight_rescale_state_t * st = &job->st;

    resolve_int_weight_rescale_fns(weight_type, use_fwht, &st->rescale_2k_fn, &st->rescale_tail_fn);
    st->dst_wt_base       = wt;
    st->dst_bias_base     = wt + bias_offset;
    st->dst_scales_base   = (float *) (wt + scales_offset);
    st->w_scale           = w_scale;
    st->w_scale_ct_stride = w_scale_ct_stride;
    st->src_raw           = (const uint8_t *) raw;
    st->n_col_tiles       = n_cols / 32;
    st->n_k_tiles         = k / 32;
    st->n_groups          = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    st->tail_tiles        = st->n_k_tiles - (st->n_groups - 1u) * HTP_MM_HMX_W8A8_KGROUP_TILES;
    st->aligned_tile_size = aligned_tile_size;
    st->raw_shift         = 0;
    st->n_groups_div      = init_fastdiv_values(st->n_groups);
    st->n_groups_m1_div   = init_fastdiv_values(st->n_groups > 1 ? st->n_groups - 1 : 1);

    job->weight_type = weight_type;
    job->n_units     = st->n_col_tiles * st->n_groups;
    job->n_tasks     = hex_smin(job->n_units, nth);
    job->traces      = ctx->trace;
    st->n_tot_units  = job->n_units;
    st->n_tasks      = job->n_tasks;
}

static void nm_w8a8_rescale(struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht, void * raw, uint8_t * wt,
                            size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                            uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride) {
    nm_w8a8_rescale_job_t job;
    nm_w8a8_rescale_fill(&job, ctx, nth, weight_type, use_fwht, raw, wt, bias_offset, scales_offset, n_cols, k, aligned_tile_size,
                         w_scale, w_scale_ct_stride);
    if (job.n_units == 0) {
        return;
    }
    worker_pool_run_func(ctx->worker_pool, nm_w8a8_rescale_worker, &job, job.n_tasks);
}

// --- activation quantization: 4 rows per step, DMA'd into this thread's VTCM rows, then upstream's quantizer ---

typedef struct {
    struct htp_context *      ctx;
    const float *             src;          // first row of this M chunk (DDR)
    uint8_t *                 vtcm_act;
    float *                   vtcm_act_scales;
    uint8_t *                 vtcm_f32;     // per-thread scratch base
    size_t                    f32_per_thread;
    uint32_t                  f32_slots;    // buffers of f32_per_thread a thread has: 1 or 2
    uint32_t                  n_rows;
    uint32_t                  mc_pad;
    uint32_t                  k;
    uint32_t                  act_stride;   // floats
    uint32_t                  n_groups;
    bool                      use_fwht;
    const float *             src1;         // dit/167: a row's values from k0 on, when they are in another tensor
    uint32_t                  src1_stride;  // floats
    uint32_t                  k0;
} nm_w8a8_act_job_t;

static inline uint32_t nm_w8a8_act_valid(const nm_w8a8_act_job_t * job, uint32_t r) {
    return r < job->n_rows ? hex_smin(job->n_rows - r, HTP_MM_W8A8_ACT_ROWS) : 0;
}

static inline void nm_w8a8_act_fetch(const nm_w8a8_act_job_t * job, dma_queue * q, uint8_t * buf, uint32_t r) {
    const uint32_t valid = nm_w8a8_act_valid(job, r);
    if (valid == 0) {
        return;
    }
    const size_t row_bytes = (size_t) job->k * sizeof(float);
    const size_t first     = job->src1 ? (size_t) job->k0 * sizeof(float) : row_bytes;
    dma_queue_push(q, dma_make_data(buf, job->src + (size_t) r * job->act_stride),
                   row_bytes, (size_t) job->act_stride * sizeof(float), first, valid);
    if (job->src1) {
        dma_queue_push(q, dma_make_data(buf + first, job->src1 + (size_t) r * job->src1_stride),
                       row_bytes, (size_t) job->src1_stride * sizeof(float), row_bytes - first, valid);
    }
}

static inline void nm_w8a8_act_wait(const nm_w8a8_act_job_t * job, dma_queue * q, uint32_t r) {
    if (nm_w8a8_act_valid(job, r) > 0) {
        dma_queue_pop(q);
        if (job->src1) {
            dma_queue_pop(q);
        }
    }
}

// FancyAI (d6438b2): with two buffers a thread's next rows are on their way while it quantizes the current ones.
static void nm_w8a8_act_worker(unsigned int n, unsigned int i, void * data) {
    const nm_w8a8_act_job_t * job = (const nm_w8a8_act_job_t *) data;
    struct htp_thread_trace * tr  = &job->ctx->trace[i];
    dma_queue *               q   = job->ctx->dma[i];
    const uint32_t            slots     = job->f32_slots;
    const uint32_t            step      = n * HTP_MM_W8A8_ACT_ROWS;
    const size_t              row_bytes = (size_t) job->k * sizeof(float);
    uint8_t * const           base      = job->vtcm_f32 + (size_t) i * slots * job->f32_per_thread;
    uint32_t                  slot      = 0;

    if (slots > 1) {
        nm_w8a8_act_fetch(job, q, base, i * HTP_MM_W8A8_ACT_ROWS);
    }
    for (uint32_t r = i * HTP_MM_W8A8_ACT_ROWS; r < job->mc_pad; r += step) {
        const uint32_t valid = nm_w8a8_act_valid(job, r);
        uint8_t *      buf   = base + slot * job->f32_per_thread;
        if (slots > 1) {
            slot ^= 1u;
            nm_w8a8_act_fetch(job, q, base + slot * job->f32_per_thread, r + step);
        } else {
            nm_w8a8_act_fetch(job, q, buf, r);
        }
        nm_w8a8_act_wait(job, q, r);
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);
        quantize_act_step_rows_f32_w8a8(job->vtcm_act, job->vtcm_act_scales, buf, row_bytes, r, valid, job->mc_pad,
                                        job->k / 32, job->n_groups, job->k, job->use_fwht);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);
    }
}

// --- output epilogue (upstream's hmx_w8a8_transfer_output and its two workers, on our work queue) ---

typedef struct {
    w8a8_output_col_chunk_fn_t col_chunk_fn;
    void *                     dst;
    const void *               bias;
    const uint8_t *            vtcm_src;
    const float *              vtcm_act_scales;
    const float *              vtcm_weight_scales;
    uint32_t                   n_rows;
    uint32_t                   mc_pad;
    uint32_t                   n_cols;
    uint32_t                   n_groups;
    uint32_t                   dst_stride;
    uint32_t                   bias_stride;
    uint32_t                   dst_cols;
    size_t                     dst_elem_size;
    size_t                     bias_elem_size;
    struct fastdiv_values      n_hvx_div;
    struct htp_thread_trace *  traces;
} nm_w8a8_output_state_t;

static void nm_w8a8_output_col_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    nm_w8a8_output_state_t *  st = (nm_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    const uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    const uint32_t b_first  = fastdiv(n_blocks * i, &st->n_hvx_div);
    const uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    if (b_first >= b_last) {
        return;
    }
    const uint32_t c_first = b_first * 32;
    const uint32_t c_len   = (b_last - b_first) * 32;

    const int chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols <= 0) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
    const void * bias = st->bias ? ((const uint8_t *) st->bias + (size_t) c_first * st->bias_elem_size) : NULL;
    void *       dst  = (uint8_t *) st->dst + (size_t) c_first * st->dst_elem_size;
    st->col_chunk_fn(dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
                     0, st->n_rows, st->mc_pad, c_first, c_len, st->n_cols, st->n_groups,
                     st->dst_stride, st->bias_stride, (uint32_t) chunk_dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void nm_w8a8_output_row_worker(unsigned int n, unsigned int i, void * data) {
    nm_w8a8_output_state_t *  st = (nm_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    const uint32_t n_quads   = (st->n_rows + 3u) >> 2;
    const uint32_t q_first   = (n_quads <= n) ? i : fastdiv(n_quads * i, &st->n_hvx_div);
    const uint32_t q_last    = (n_quads <= n) ? (i + 1u) : fastdiv(n_quads * (i + 1u), &st->n_hvx_div);
    const uint32_t row_start = q_first << 2;
    const uint32_t row_end   = hex_smin(st->n_rows, q_last << 2);
    if (row_start >= row_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
    const uint32_t chunk_size = row_end - row_start;
    void *         dst        = (uint8_t *) st->dst + (size_t) row_start * st->dst_stride * st->dst_elem_size;
    const void *   bias       = st->bias ? ((const uint8_t *) st->bias + (size_t) row_start * st->bias_stride * st->bias_elem_size) : NULL;
    st->col_chunk_fn(dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
                     row_start, chunk_size, st->mc_pad, 0, st->n_cols, st->n_cols, st->n_groups,
                     st->dst_stride, st->bias_stride, st->dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
}

static void nm_w8a8_output(struct htp_context * ctx, uint32_t nth, float * dst, const float * bias, uint32_t bias_stride,
                           const uint8_t * vtcm_out, const float * act_scales, const float * w_scales,
                           uint32_t n_rows, uint32_t n_cols, uint32_t n_groups, uint32_t dst_stride, int dst_cols) {
    if (n_rows == 0 || dst_cols <= 0) {
        return;
    }
    const uint32_t n_hvx   = nth;
    const bool     dst_nt  = ((((uintptr_t) dst | ((size_t) dst_stride * sizeof(float))) & 127u) == 0);

    nm_w8a8_output_state_t st;
    st.col_chunk_fn       = resolve_w8a8_output_col_chunk_fn(n_groups, sizeof(float), bias, sizeof(float), dst_nt);
    st.dst                = dst;
    st.bias               = bias;
    st.vtcm_src           = vtcm_out;
    st.vtcm_act_scales    = act_scales;
    st.vtcm_weight_scales = w_scales;
    st.n_rows             = n_rows;
    st.mc_pad             = hex_align_up(n_rows, 64);
    st.n_cols             = n_cols;
    st.n_groups           = n_groups;
    st.dst_stride         = dst_stride;
    st.bias_stride        = bias_stride;
    st.dst_cols           = (uint32_t) dst_cols;
    st.dst_elem_size      = sizeof(float);
    st.bias_elem_size     = sizeof(float);
    st.n_hvx_div          = (nth == ctx->n_threads) ? ctx->n_threads_div : init_fastdiv_values(nth);
    st.traces             = ctx->trace;

    const uint32_t n_blocks         = hmx_ceil_div(n_cols, 32);
    const bool     prefer_row_chunk = (n_rows >= n_hvx * 64u);
    if (n_hvx > 1 && !prefer_row_chunk && n_blocks >= n_hvx) {
        worker_pool_run_func(ctx->worker_pool, nm_w8a8_output_col_worker, &st, n_hvx);
        return;
    }
    const uint32_t actual = hex_smin(n_hvx, (n_rows + 3) >> 2);
    if (actual != n_hvx) {
        st.n_hvx_div = init_fastdiv_values(actual);
    }
    worker_pool_run_func(ctx->worker_pool, nm_w8a8_output_row_worker, &st, actual);
}

// --- HMX job ---

typedef struct {
    uint8_t *       output;
    const uint8_t * activation;
    const uint8_t * weight;
    const uint8_t * weight_bias;
    uint32_t        n_row_tiles;
    uint32_t        n_col_tiles;
    uint32_t        n_k_tiles;
    uint32_t        n_groups;
} nm_w8a8_hmx_job_t;

static void nm_w8a8_hmx_worker(void * data) {
    nm_w8a8_hmx_job_t * job = (nm_w8a8_hmx_job_t *) data;
    core_dot_chunk_w8a8_sm(job->output, job->activation, job->weight, job->weight_bias,
                           job->n_row_tiles, job->n_col_tiles, job->n_k_tiles, job->n_groups);
}

// --- the 2D matmul: dst[m, n] = act[m, k] x weight[n, k]^T (+ bias[m or 1, n]), f32 in and out ---

// --- nightmare (dit/166): kept INT8 tiles (matmul-ops.h) ---
// In VTCM the column tiles of a chunk lie in pairs, K tile by K tile, the last one alone when their number is odd. In DDR every column
// tile is by itself, so what one op stored fits another op's chunks: the DMA's stride does the pairing.
uint32_t nm_w8a8_keep_push(struct htp_context * ctx, bool store, uint8_t * wt, size_t bias_offset, uint8_t * scales, dma_addr_t tiles,
                           dma_addr_t tail, uint32_t ct0, uint32_t n_ct, uint32_t chunk_ct, uint32_t k) {
    dma_queue * const q      = ctx->dma[0];
    const size_t      T      = HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
    const uint32_t    nk     = k / 32;
    const uint32_t    groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const size_t      banks  = (size_t) groups * HTP_MM_W8A8_KEEP_BANKS, factors = (size_t) groups * HTP_MM_W8A8_KEEP_SCALES;
    const size_t      row    = banks + factors;
    for (uint32_t j = 0; j < n_ct; ++j) {
        const uint32_t c    = ct0 + j;
        const bool     pair = c < (chunk_ct & ~1u);
        uint8_t *      v    = pair ? wt + ((size_t) (c & ~1u) * nk + (c & 1u)) * T : wt + (size_t) c * nk * T;
        const size_t   vs   = pair ? 2 * T : T;
        dma_addr_t     d    = tiles + (size_t) j * nk * T;
        if (store) {
            dma_queue_push(q, dma_make_data(d, v), T, vs, T, nk);
        } else {
            dma_queue_push(q, dma_make_data(v, d), vs, T, T, nk);
        }
    }
    uint8_t * const vb = wt + bias_offset + (size_t) ct0 * banks;
    uint8_t * const vf = scales + (size_t) ct0 * factors;
    if (store) {
        dma_queue_push(q, dma_make_data(tail, vb), row, banks, banks, n_ct);
        dma_queue_push(q, dma_make_data(tail + banks, vf), row, factors, factors, n_ct);
    } else {
        dma_queue_push(q, dma_make_data(vb, tail), banks, row, banks, n_ct);
        dma_queue_push(q, dma_make_data(vf, tail + banks), factors, row, factors, n_ct);
    }
    return n_ct + 2;
}

void nm_w8a8_keep_scale(uint8_t * scales, const float * w_scale, uint32_t w_scale_ct_stride, uint32_t n_ct, uint32_t k) {
    const uint32_t groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    HVX_Vector *   v      = (HVX_Vector *) scales;
    for (uint32_t ct = 0; w_scale && ct < n_ct; ++ct) {
        const HVX_Vector s = hvx_vmem(w_scale + (size_t) ct * w_scale_ct_stride);
        for (uint32_t g = 0; g < groups; ++g, ++v) {
            *v = hvx_vec_mul_f32_f32(*v, s);
        }
    }
}

static void nm_w8a8_pop(dma_queue * q, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        dma_queue_pop(q);
    }
}

int hmx_w8a8_mm_2d_f32(struct htp_context * ctx, float * dst, const float * bias, uint32_t bias_stride,
                       const float * act, dma_addr_t weight, int m, int k, int n, int act_stride,
                       int weight_stride, int weight_type, int dst_stride, int dst_cols,
                       const struct htp_mm_kernel_params * kparams, float output_scale, const float * channel_scales,
                       int keep, uint32_t keep_tail, const float * act1, int act1_stride, int k0) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    if (!htp_mm_w8a8_weight_type(weight_type) || k <= 0 || n <= 0 || m <= 0 || (k % 64) != 0 || (n % 32) != 0) {
        return -1;
    }

    const uint32_t mc_max   = (uint32_t) kparams->m_chunk;
    const uint32_t nc_max   = (uint32_t) kparams->n_chunk;
    const bool     pipeline = kparams->pipeline != 0;
    const bool     use_fwht = (kparams->n_prefetch & HTP_MM_W8A8_FLAG_FWHT) != 0;
    const uint32_t ats      = (uint32_t) htp_tensor_get_tile_padded_size(weight_type);
    const uint32_t ts       = (uint32_t) htp_tensor_get_tile_size(weight_type);
    const uint32_t n_k_tiles = (uint32_t) k / 32;
    const uint32_t n_groups  = ((uint32_t) k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    if (mc_max == 0 || nc_max == 0 || (nc_max % 32) != 0 || ats == 0 || (keep && weight_type != HTP_TYPE_F8_E4M3)) {
        return -1;
    }

    struct htp_mm_w8a8_layout L;
    // the host sized VTCM for kparams->n_threads workers: use exactly that many
    const uint32_t nth = (kparams->n_threads > 0 && (uint32_t) kparams->n_threads <= ctx->n_threads) ? (uint32_t) kparams->n_threads : ctx->n_threads;
    htp_mm_w8a8_layout_build(&L, (uint32_t) k, mc_max, nc_max, (uint32_t) n, ats, pipeline, nth);
    if (L.total > ctx->vtcm_size) {
        FARF(ERROR, "hmx-w8a8-2d: VTCM overflow: %zu > %zu, m %d k %d n %d mc %u nc %u", L.total, ctx->vtcm_size, m, k, n,
             mc_max, nc_max);
        return -1;
    }

    uint8_t * const base       = (uint8_t *) ctx->vtcm_base;
    uint8_t *       vtcm_act   = base + L.off_act;
    float *         act_scales = (float *) (base + L.off_act_scales);
    float *         wscale     = (float *) (base + L.off_wscale);
    void *          raw[2]     = { base + L.off_raw[0], pipeline ? base + L.off_raw[1] : NULL };
    uint8_t *       wt[2]      = { base + L.off_wt[0], pipeline ? base + L.off_wt[1] : NULL };
    uint8_t *       out[2]     = { base + L.off_out[0], pipeline ? base + L.off_out[1] : NULL };

    // The per-column scale the requantizer folds into the weight's column scales: a per-channel scale tensor times the
    // per-tensor factor, or the per-tensor factor alone (then one 32-wide vector, stride 0).
    const float * w_scale        = NULL;
    uint32_t      w_scale_stride = 0;
    if (channel_scales) {
        for (int c = 0; c < n; ++c) {
            wscale[c] = channel_scales[c] * output_scale;
        }
        w_scale        = wscale;
        w_scale_stride = 32;
    } else if (output_scale != 1.0f) {
        for (int c = 0; c < 32; ++c) {
            wscale[c] = output_scale;
        }
        w_scale        = wscale;
        w_scale_stride = 0;
    }

    FARF(HIGH, "hmx-w8a8-2d: m %d k %d n %d wtype %d mc %u nc %u pipe %d fwht %d vtcm %zu/%zu", m, k, n, weight_type,
         mc_max, nc_max, (int) pipeline, (int) use_fwht, L.total, ctx->vtcm_size);

    const uint32_t     n_chunks = ((uint32_t) n + nc_max - 1) / nc_max;
    const uint32_t     slots    = pipeline ? 2 : 1;
    dma_queue * const  wq       = ctx->dma[0];
    nm_w8a8_hmx_job_t  jobs[2];

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    for (uint32_t mr = 0; mr < (uint32_t) m; mr += mc_max) {
        const uint32_t n_rows      = hex_smin((uint32_t) m - mr, mc_max);
        const uint32_t mc_pad      = hex_align_up(n_rows, 64);
        const uint32_t n_row_tiles = mc_pad / 64;

        // 1. activations -> u8 tiles + row scales (uses the weight area as f32 scratch, so nothing is in flight)
        {
            nm_w8a8_act_job_t aj = {
                .ctx             = ctx,
                .src             = act + (size_t) mr * act_stride,
                .vtcm_act        = vtcm_act,
                .vtcm_act_scales = act_scales,
                .vtcm_f32        = base + L.off_act_f32,
                .f32_per_thread  = L.act_f32_per_thread,
                .f32_slots       = L.act_f32_slots,
                .n_rows          = n_rows,
                .mc_pad          = mc_pad,
                .k               = (uint32_t) k,
                .act_stride      = (uint32_t) act_stride,
                .n_groups        = n_groups,
                .use_fwht        = use_fwht,
                .src1            = act1 ? act1 + (size_t) mr * act1_stride : NULL,
                .src1_stride     = (uint32_t) act1_stride,
                .k0              = (uint32_t) k0,
            };
            const uint32_t n_tasks = hex_smin(nth, mc_pad / HTP_MM_W8A8_ACT_ROWS);
            worker_pool_run_func(ctx->worker_pool, nm_w8a8_act_worker, &aj, n_tasks);
        }

        // dit/166: the first batch of rows makes the tiles and stores them, the next ones fetch them
        const bool   store     = keep == HTP_MM_W8A8_KEEP_STORE && mr == 0;
        const bool   fetch     = keep != 0 && !store;
        const size_t tail_row  = htp_mm_w8a8_keep_tail_bytes((uint32_t) k);
        const size_t scales_sz = (size_t) (nc_max / 32) * n_groups * HTP_MM_W8A8_KEEP_SCALES;
        dma_addr_t   kept      = weight;
        dma_addr_t   tail      = kept + (size_t) keep_tail * 128;
        // Fetched, a chunk's scales wait where the raw tiles were, in two places by turns: chunk i + slots is under way while chunk i's output reads its own
        #define W8_SCALES(i) (fetch ? (uint8_t *) raw[(i) % slots] + (((i) / slots) & 1) * scales_sz : wt[(i) % slots] + L.wt_scales_offset)
        #define W8_COLS(i)   hex_smin((uint32_t) n - (i) * nc_max, nc_max)
        #define W8_KEEP(i, st) nm_w8a8_keep_push(ctx, st, wt[(i) % slots], L.wt_bias_offset, W8_SCALES(i), kept + (size_t) (i) * nc_max * k, \
                                                 tail + (size_t) (i) * (nc_max / 32) * tail_row, 0, W8_COLS(i) / 32, W8_COLS(i) / 32, (uint32_t) k)

        // 2. prime the weight DMA: chunk 0 (and 1 when double-buffered)
        for (uint32_t s = 0; fetch && s < slots && s < n_chunks; ++s) {
            W8_KEEP(s, false);
        }
        for (uint32_t s = 0; !keep && s < slots && s < n_chunks; ++s) {
            const uint32_t nc     = s * nc_max;
            const uint32_t n_cols = hex_smin((uint32_t) n - nc, nc_max);
            dma_queue_push(wq, dma_make_data(raw[s], weight + (size_t) nc * weight_stride), ats, ts, ts,
                           (n_cols / 32) * n_k_tiles);
        }

        for (uint32_t i = 0; i < n_chunks; ++i) {
            const uint32_t s      = i % slots;
            const uint32_t nc     = i * nc_max;
            const uint32_t n_cols = hex_smin((uint32_t) n - nc, nc_max);

            // 3. this chunk's raw tiles -> s8 weight.b tiles, bias banks and column scales
            const float * ws = w_scale ? (w_scale_stride ? w_scale + nc : w_scale) : NULL;
            void *        curr_raw = raw[s];
            if (fetch) {
                nm_w8a8_pop(wq, n_cols / 32 + 2);
            } else {
                if (store) {
                    dma_queue_push(wq, dma_make_data(raw[s], weight + (size_t) nc * weight_stride), ats, ts, ts, (n_cols / 32) * n_k_tiles);
                }
                curr_raw = (void *) (uintptr_t) dma_queue_pop(wq).dst;
                nm_w8a8_rescale(ctx, nth, weight_type, use_fwht, curr_raw, wt[s], L.wt_bias_offset, L.wt_scales_offset, n_cols,
                                (uint32_t) k, ats, store ? NULL : ws, w_scale_stride);
            }
            if (store) {
                nm_w8a8_pop(wq, W8_KEEP(i, true));
            }
            if (keep) {
                nm_w8a8_keep_scale(W8_SCALES(i), ws, w_scale_stride, n_cols / 32, (uint32_t) k);
            }

            // 4. the buffer is free again: fetch chunk i + slots into it
            if (!keep && i + slots < n_chunks) {
                const uint32_t nn     = (i + slots) * nc_max;
                const uint32_t nn_cols = hex_smin((uint32_t) n - nn, nc_max);
                dma_queue_push(wq, dma_make_data(curr_raw, weight + (size_t) nn * weight_stride), ats, ts, ts,
                               (nn_cols / 32) * n_k_tiles);
            }

            // 5. HMX on this chunk
            jobs[s] = (nm_w8a8_hmx_job_t) {
                .output      = out[s],
                .activation  = vtcm_act,
                .weight      = wt[s],
                .weight_bias = wt[s] + L.wt_bias_offset,
                .n_row_tiles = n_row_tiles,
                .n_col_tiles = n_cols / 32,
                .n_k_tiles   = n_k_tiles,
                .n_groups    = n_groups,
            };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(nm_w8a8_hmx_worker, &jobs[s]));

            // 6. the previous chunk's output (this chunk's, when single-buffered) while the HMX works
            if (slots == 1 || i > 0) {
                const uint32_t pi      = (slots == 1) ? i : i - 1;
                const uint32_t ps      = pi % slots;
                const uint32_t pnc     = pi * nc_max;
                const uint32_t pn_cols = hex_smin((uint32_t) n - pnc, nc_max);
                hmx_queue_pop(ctx->hmx_queue);
                if (fetch && pi + slots < n_chunks) {  // the HMX is done with that buffer
                    W8_KEEP(pi + slots, false);
                }
                nm_w8a8_output(ctx, nth, dst + (size_t) mr * dst_stride + pnc,
                               bias ? bias + (size_t) mr * bias_stride + pnc : NULL, bias_stride,
                               out[ps], act_scales, (const float *) W8_SCALES(pi),
                               n_rows, pn_cols, n_groups, (uint32_t) dst_stride, dst_cols - (int) pnc);
            }
        }

        if (slots == 2) {
            const uint32_t pi      = n_chunks - 1;
            const uint32_t ps      = pi % slots;
            const uint32_t pnc     = pi * nc_max;
            const uint32_t pn_cols = hex_smin((uint32_t) n - pnc, nc_max);
            hmx_queue_pop(ctx->hmx_queue);
            nm_w8a8_output(ctx, nth, dst + (size_t) mr * dst_stride + pnc,
                           bias ? bias + (size_t) mr * bias_stride + pnc : NULL, bias_stride,
                           out[ps], act_scales, (const float *) W8_SCALES(pi),
                           n_rows, pn_cols, n_groups, (uint32_t) dst_stride, dst_cols - (int) pnc);
        }
        #undef W8_KEEP
        #undef W8_COLS
        #undef W8_SCALES
    }

    return 0;
}

// --- nightmare (dit/136): the pieces of this driver that MUL_MAT_EX runs itself (hmx-mm-ex.h) ---

_Static_assert(sizeof(nm_w8a8_rescale_job_t) <= NM_W8A8_RESCALE_JOB_BYTES, "NM_W8A8_RESCALE_JOB_BYTES");

void nm_w8a8_ex_rescale_init(void * mem, struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht, void * raw,
                             uint8_t * wt, size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                             uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride) {
    nm_w8a8_rescale_fill((nm_w8a8_rescale_job_t *) mem, ctx, nth, weight_type, use_fwht, raw, wt, bias_offset, scales_offset, n_cols, k,
                         aligned_tile_size, w_scale, w_scale_ct_stride);
}

void nm_w8a8_ex_rescale_part(unsigned int i, void * mem) {
    nm_w8a8_rescale_job_t * job = (nm_w8a8_rescale_job_t *) mem;
    if (i < job->n_tasks) {
        nm_w8a8_rescale_worker(job->n_tasks, i, job);
    }
}

void nm_w8a8_ex_quantize(struct htp_context * ctx, uint32_t nth, const float * src, uint32_t stride, uint32_t n_rows, uint32_t k,
                         uint8_t * act, float * act_scales, uint8_t * f32, size_t f32_per_thread, uint32_t f32_slots, bool use_fwht) {
    const uint32_t   mc_pad = hex_align_up(n_rows, 64);
    nm_w8a8_act_job_t aj = {
        .ctx = ctx, .src = src, .vtcm_act = act, .vtcm_act_scales = act_scales, .vtcm_f32 = f32, .f32_per_thread = f32_per_thread, .f32_slots = f32_slots,
        .n_rows = n_rows, .mc_pad = mc_pad, .k = k, .act_stride = stride,
        .n_groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP, .use_fwht = use_fwht,
    };
    worker_pool_run_func(ctx->worker_pool, nm_w8a8_act_worker, &aj, hex_smin(nth, mc_pad / HTP_MM_W8A8_ACT_ROWS));
}

void nm_w8a8_ex_hmx(uint8_t * out, const uint8_t * act, const uint8_t * wt, const uint8_t * wt_bias, uint32_t n_rows, uint32_t n_cols, uint32_t k) {
    core_dot_chunk_w8a8_sm(out, act, wt, wt_bias, hex_align_up(n_rows, 64) / 64, n_cols / 32, k / 32,
                           (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP);
}

// dit/140: the same conversion in fp16. y = sum over K groups of v x da x dw: v the planes' 16-bit integer, da the row's activation scale,
// dw the column's weight scale. da is taken as 2^e x m with the row's largest m in [2^-7, 2^-6), dw as 2^f x w with the chunk's largest
// w in [1, 2), so v x m x w stays between fp16's ends and the row's 2^(e + f) comes last. Four times fewer vector steps than
// f32, whose 162 cycles for 128 values were what the HMX waited for.
#define NM_W8A8_DW_MAX 24  // column tiles x groups a slice of columns. These tables are on a worker's 16 KB stack (dit/146)
#define NM_W8A8_HF_GROUPS 8  // K up to 16384; more groups take the f32 way
typedef struct {
    float      f_mul;                // 2^f
    HVX_Vector w[NM_W8A8_DW_MAX];    // [column tiles][groups] fp16, the 32 columns twice
} nm_w8a8_dw_t;

static bool nm_w8a8_dw_init(nm_w8a8_dw_t * d, const float * w_scales, uint32_t n_col_tiles, uint32_t n_groups) {
    const uint32_t n = n_col_tiles * n_groups;
    if (n > NM_W8A8_DW_MAX) {
        return false;
    }
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t i = 0; i < n; ++i) {
        vmax = Q6_Vw_vmax_VwVw(vmax, hvx_vmem(w_scales + (size_t) i * 32));  // scales are >= 0: f32s order as integers
    }
    for (int r = 64; r >= 4; r >>= 1) {
        vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, r));
    }
    union { uint32_t u; float f; } mx = { (uint32_t) Q6_R_vextract_VR(vmax, 0) }, e, inv_e;
    if (!(mx.f > 1e-30f && mx.f < 1e30f)) {
        return false;
    }
    e.u      = mx.u & 0x7f800000u;
    inv_e.u  = (254u << 23) - e.u;
    d->f_mul = e.f;
    const HVX_Vector inv = Q6_V_vsplat_R(inv_e.u);
    for (uint32_t i = 0; i < n; ++i) {
        const HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(w_scales + (size_t) i * 32), inv));
        d->w[i] = hvx_vec_f32_to_f16(v, v);
    }
    return true;
}

// dit/142: the row factors of 32 rows at once. Row by row in scalar code (dit/140) each fp16 was a library call and each group a
// division, dearer than the sums themselves in a narrow chunk.
typedef struct {
    uint16_t m[NM_W8A8_HF_GROUPS][64] __attribute__((aligned(128)));  // [groups][rows] fp16, da / (128 e)
    uint16_t f[64] __attribute__((aligned(128)));      // fp16, the rows' factor; 0 for a row of zeros
    bool     ok;                                       // every factor is 0 or a normal fp16
} nm_w8a8_rows_t;

static __attribute__((noinline)) void nm_w8a8_rows_init(nm_w8a8_rows_t * t, const uint32_t (*da)[32], uint32_t n_groups, float scale) {
    HVX_Vector mx = Q6_V_vzero();
    for (uint32_t g = 0; g < n_groups; ++g) {
        mx = Q6_Vw_vmax_VwVw(mx, *(const HVX_Vector *) da[g]);  // scales are >= 0: f32s order as integers
    }
    const HVX_Vector e   = Q6_V_vand_VV(mx, Q6_V_vsplat_R(0x7f800000));
    const HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((254 - 7) << 23), e);                        // 1 / (128 e)
    const HVX_Vector e7  = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(e, Q6_V_vzero()), Q6_Vw_vadd_VwVw(e, Q6_V_vsplat_R(7 << 23)));  // 128 e
    for (uint32_t g = 0; g < n_groups; ++g) {
        const HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) da[g], inv));
        *(HVX_Vector *) t->m[g] = hvx_vec_f32_to_f16(v, v);
    }
    const HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e7, hvx_vec_splat_f32(scale)));
    *(HVX_Vector *) t->f  = hvx_vec_f32_to_f16(f, f);
    union { float f; uint32_t u; } lo = { 1e-30f }, hi = { 1e30f }, flo = { 6.2e-5f }, fhi = { 32768.0f };
    HVX_VectorPred q = Q6_Q_vcmp_gt_VwVw(mx, Q6_V_vsplat_R(lo.u));
    q = Q6_Q_vcmp_gtand_QVwVw(q, Q6_V_vsplat_R(hi.u), mx);
    q = Q6_Q_vcmp_gtand_QVwVw(q, f, Q6_V_vsplat_R(flo.u));
    q = Q6_Q_vcmp_gtand_QVwVw(q, Q6_V_vsplat_R(fhi.u), f);
    HVX_Vector bad = Q6_V_vand_QnV(Q6_Q_or_QQ(q, Q6_Q_vcmp_eq_VwVw(mx, Q6_V_vzero())), Q6_V_vsplat_R(1));
    for (int r = 64; r >= 4; r >>= 1) {
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, r));
    }
    t->ok = Q6_R_vextract_VR(bad, 0) == 0;
}

// Four rows of every column tile. A function of its own: inlined, its qf16 sums are spilled and hexagon-clang 19 crashes on that.
static __attribute__((noinline)) void nm_w8a8_quad_hf(const uint8_t * restrict planes, size_t group, uint32_t n_groups,
                                                      uint32_t n_col_tiles, const HVX_Vector * restrict w,
                                                      const HVX_Vector * restrict m01, const HVX_Vector * restrict m23,
                                                      HVX_Vector f01, HVX_Vector f23, HVX_Vector * restrict out, bool add) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    for (uint32_t c = 0; c < n_col_tiles; ++c) {
        const uint8_t * tp  = planes + (size_t) c * 2 * HTP_MM_HMX_TILE_SIZE;
        HVX_Vector      a01 = Q6_V_vzero(), a23 = Q6_V_vzero();
        for (uint32_t g = 0; g < n_groups; ++g, tp += group, ++w) {
            const HVX_VectorPair v16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80), *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE), -1);
            const HVX_Vector p01 = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(v16)), m01[g]), *w);
            const HVX_Vector p23 = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(v16)), m23[g]), *w);
            a01 = g ? Q6_Vqf16_vadd_Vqf16Vqf16(a01, p01) : p01;
            a23 = g ? Q6_Vqf16_vadd_Vqf16Vqf16(a23, p23) : p23;
        }
        // two rows side by side -> interleaved, as the tile has them
        const HVX_Vector y01 = Q6_Vh_vshuff_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(a01, f01)));
        const HVX_Vector y23 = Q6_Vh_vshuff_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(a23, f23)));
        out[0] = add ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(y01, out[0])) : y01;
        out[1] = add ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(y23, out[1])) : y23;
        out += HTP_MM_HMX_TILE_SIZE / sizeof(HVX_Vector);
    }
}

// The same four rows in f32: for scales whose product has no normal fp16. Also apart, so that its qf32 factor lives in it alone.
static __attribute__((noinline)) void nm_w8a8_quad_sf(const uint8_t * planes, size_t group, uint32_t n_groups, uint32_t ct0,
                                                      uint32_t n_col_tiles, const uint32_t * da, const struct nm_w8a8_tiles_job * st, HVX_Vector * out) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector one     = hvx_vec_splat_f16(1.0);
    const HVX_Vector xs      = hvx_vec_splat_f32(st->x_scale);
    for (uint32_t c = 0; c < n_col_tiles; ++c) {
        HVX_Vector v[4];
        w8a8_sm_eval_tile_quad_ng_none(planes, st->w_scales, group, n_groups, da, sign_80, NULL, (size_t) (ct0 + c) * 32, 0,
                                       4, 0, true, &v[0], &v[1], &v[2], &v[3]);
        for (uint32_t p = 0; p < 2; ++p) {
            HVX_Vector a = Q6_Vqf32_vmpy_VsfVsf(v[2 * p], xs), b = Q6_Vqf32_vmpy_VsfVsf(v[2 * p + 1], xs);
            if (st->add) {
                const HVX_VectorPair l = Q6_Wqf32_vmpy_VhfVhf(out[p], one);
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_lo_W(l));
                b = Q6_Vqf32_vadd_Vqf32Vqf32(b, Q6_V_hi_W(l));
            }
            out[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(b, a));
        }
        out += HTP_MM_HMX_TILE_SIZE / sizeof(HVX_Vector);
    }
}

// The product's two 8-bit planes -> fp16 tiles, scaled by x_scale, on top of the LoRAs' product when it is there already. A row
// of the fp16 tile holds the output rows 2v and 2v + 1 interleaved, which is how a narrowing of the pair (2v, 2v + 1) packs them.
static void nm_w8a8_to_tiles_slice(const struct nm_w8a8_tiles_job * st, uint32_t first, uint32_t last, uint32_t ct0, uint32_t n_col_tiles) {
    const uint32_t all_tiles   = st->n_cols / 32;
    const uint32_t n_groups    = (st->k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const uint32_t mc_pad      = hex_align_up(st->n_rows, 64);
    const size_t   group       = (size_t) (mc_pad / 64) * all_tiles * 2 * HTP_MM_HMX_TILE_SIZE;
    uint32_t         da_mem[16][32] __attribute__((aligned(128)));
    uint32_t         da_block = UINT32_MAX;
    nm_w8a8_dw_t     dw;
    nm_w8a8_rows_t   rows;
    const bool       hf = n_groups <= NM_W8A8_HF_GROUPS && nm_w8a8_dw_init(&dw, st->w_scales + (size_t) ct0 * n_groups * 32, n_col_tiles, n_groups);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);

    for (uint32_t q = first; q < last; ++q) {
        const uint32_t r = q * 4;
        if (r / 32 != da_block) {
            da_block = r / 32;
            for (uint32_t g = 0; g < n_groups; ++g) {
                *(HVX_Vector *) da_mem[g] = hvx_vmem(st->act_scales + (size_t) g * mc_pad + (size_t) da_block * 32);
            }
            if (hf) {
                nm_w8a8_rows_init(&rows, (const uint32_t (*)[32]) da_mem, n_groups, dw.f_mul * st->x_scale);
            }
        }
        const uint8_t * planes = st->planes + ((size_t) (r / 64) * all_tiles + ct0) * 2 * HTP_MM_HMX_TILE_SIZE + (size_t) ((r % 64) / 4) * 128;
        __fp16 *        tiles  = st->tiles + ((size_t) (r / 32) * st->tile_stride + ct0) * HTP_MM_HMX_TILE_N_ELMS;
        // dit/140: in fp16 when these 32 rows' factors are normal fp16s
        const bool fast = hf && rows.ok;
        HVX_Vector m01[NM_W8A8_HF_GROUPS], m23[NM_W8A8_HF_GROUPS], f01 = Q6_V_vzero(), f23 = Q6_V_vzero();
        if (fast) {
            const uint32_t k = r % 32;
            #define NM_ROWS(h, i) Q6_V_vmux_QVV(q64, Q6_Vh_vsplat_R((h)[i]), Q6_Vh_vsplat_R((h)[(i) + 1]))
            for (uint32_t g = 0; g < n_groups; ++g) {
                m01[g] = NM_ROWS(rows.m[g], k);
                m23[g] = NM_ROWS(rows.m[g], k + 2);
            }
            f01 = NM_ROWS(rows.f, k);
            f23 = NM_ROWS(rows.f, k + 2);
            #undef NM_ROWS
        }
        if (fast) {
            nm_w8a8_quad_hf(planes, group, n_groups, n_col_tiles, dw.w, m01, m23, f01, f23,
                            (HVX_Vector *) tiles + (r % 32) / 2, st->add);
            continue;
        }
        nm_w8a8_quad_sf(planes - (size_t) ct0 * 2 * HTP_MM_HMX_TILE_SIZE, group, n_groups, ct0, n_col_tiles, &da_mem[0][r % 32], st, (HVX_Vector *) tiles + (r % 32) / 2);
    }
}

void nm_w8a8_ex_to_tiles(unsigned int n, unsigned int i, const struct nm_w8a8_tiles_job * st) {
    struct htp_thread_trace * tr = &st->ctx->trace[i];
    const uint32_t n_groups = (st->k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const uint32_t n_quads  = hmx_ceil_div(st->n_rows, 4);
    const uint32_t first    = (uint32_t) ((uint64_t) n_quads * i / n), last = (uint32_t) ((uint64_t) n_quads * (i + 1) / n);
    const uint32_t slice    = hex_smax(NM_W8A8_DW_MAX / n_groups, 1);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
    for (uint32_t ct = 0; ct < st->n_cols / 32; ct += slice) {
        nm_w8a8_to_tiles_slice(st, first, last, ct, hex_smin(slice, st->n_cols / 32 - ct));
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
}

#else  // __HVX_ARCH__ < 73: no INT8 HMX instructions to build on

int hmx_w8a8_mm_2d_f32(struct htp_context * ctx, float * dst, const float * bias, uint32_t bias_stride,
                       const float * act, dma_addr_t weight, int m, int k, int n, int act_stride,
                       int weight_stride, int weight_type, int dst_stride, int dst_cols,
                       const struct htp_mm_kernel_params * kparams, float output_scale, const float * channel_scales,
                       int keep, uint32_t keep_tail, const float * act1, int act1_stride, int k0) {
    (void) keep; (void) keep_tail; (void) act1; (void) act1_stride; (void) k0; (void) ctx; (void) dst; (void) bias; (void) bias_stride; (void) act; (void) weight; (void) m; (void) k; (void) n;
    (void) act_stride; (void) weight_stride; (void) weight_type; (void) dst_stride; (void) dst_cols; (void) kparams;
    (void) output_scale; (void) channel_scales;
    return -1;
}

void nm_w8a8_ex_rescale_init(void * mem, struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht, void * raw,
                             uint8_t * wt, size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                             uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride) {}
void nm_w8a8_ex_rescale_part(unsigned int i, void * mem) {}
void nm_w8a8_ex_quantize(struct htp_context * ctx, uint32_t nth, const float * src, uint32_t stride, uint32_t n_rows, uint32_t k,
                         uint8_t * act, float * act_scales, uint8_t * f32, size_t f32_per_thread, uint32_t f32_slots, bool use_fwht) {}
void nm_w8a8_ex_hmx(uint8_t * out, const uint8_t * act, const uint8_t * wt, const uint8_t * wt_bias, uint32_t n_rows, uint32_t n_cols, uint32_t k) {}
void nm_w8a8_ex_to_tiles(unsigned int n, unsigned int i, const struct nm_w8a8_tiles_job * st) {}
uint32_t nm_w8a8_keep_push(struct htp_context * ctx, bool store, uint8_t * wt, size_t bias_offset, uint8_t * scales, dma_addr_t tiles,
                           dma_addr_t tail, uint32_t ct0, uint32_t n_ct, uint32_t chunk_ct, uint32_t k) { return 0; }
void nm_w8a8_keep_scale(uint8_t * scales, const float * w_scale, uint32_t w_scale_ct_stride, uint32_t n_ct, uint32_t k) {}

#endif
