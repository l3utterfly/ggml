#ifndef HTP_MATMUL_OPS_H
#define HTP_MATMUL_OPS_H

#include <stdint.h>
#include <stddef.h>
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- HMX Tile Constraints ---
#define HTP_MM_HMX_TILE_N_COLS 32
#define HTP_MM_HMX_TILE_N_ROWS 32
#define HTP_MM_HMX_TILE_SIZE   (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS 1024
#define HTP_MM_HMX_MIN_NROWS   4

#define HTP_MM_WEIGHT_TILE_K_Q2_0             64
#define HTP_MM_WEIGHT_TILE_SIZE_Q2_0          HTP_TENSOR_TILE_SIZE_Q2_0
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0  640

// --- Activation Tiled Block Sizes (including padding) ---
#define HTP_MM_ACT_BLOCK_K             128
#define HTP_MM_ACT_TILE_SIZE_Q8_0      1152
#define HTP_MM_ACT_TILE_SIZE_Q8_1      1280
#define HTP_MM_ACT_TILE_SIZE_F16       2048

#define HTP_MM_MAX_PREFETCH 16

// --- Solver Cost Model Penalty Weights (HMX-specific) ---
#define HTP_MM_HMX_COST_W_DEQUANT 3 // cost penalty for quantized weight loading/dequantization
#define HTP_MM_HMX_COST_A_CONVERT 2 // cost penalty for activation loading/conversion

// --- DMA Activation Transfer Configuration ---
#define HTP_MM_DMA_ACT_ROWS_PER_STEP 2
#define HTP_MM_DMA_ACT_MULTIPLIER    (2 * HTP_MM_DMA_ACT_ROWS_PER_STEP)

enum htp_mm_kernel_type {
    HTP_MM_KERNEL_UNSUPPORTED = 0,

    // HMX paths
    HTP_MM_KERNEL_HMX_2D,
    HTP_MM_KERNEL_HMX_BATCHED,

    // HVX floating-point paths
    HTP_MM_KERNEL_HVX_F16_F16_VTCM,
    HTP_MM_KERNEL_HVX_F32_F32_VTCM,
    HTP_MM_KERNEL_HVX_BF16_F32_VTCM,

    // HVX quantized paths
    HTP_MM_KERNEL_HVX_QUANT_ROW,      // standard row-wise parallel quantization
    HTP_MM_KERNEL_HVX_QUANT_BLOCK,    // parallel block-wise quantization

    HTP_MM_KERNEL_HMX_W8A8_2D,
};

enum htp_mm_scale_flags {
    HTP_MM_SCALE_PARAM  = 1u << 0,
    HTP_MM_SCALE_TENSOR = 1u << 1,
};

#define HTP_MM_HMX_SCALE_BLOCK_SIZE 256

// Op-specific struct for precomputed matmul params
struct htp_mm_kernel_params {
    uint8_t  kernel_type;        // enum htp_mm_kernel_type
    uint8_t  pipeline;           // 1 = pipelined execution, 0 = standard
    uint8_t  scale_flags;        // enum htp_mm_scale_flags
    uint8_t  n_hmx;              // 1 = use HMX, 0 = use HVX

    uint8_t  n_threads;          // Number of threads to spawn
    uint8_t  n_act_threads;      // Number of threads for activation preparation
    uint8_t  n_prefetch;         // Prefetch lookahead buffers/rows in VTCM
    uint8_t  n_weights;          // Number of weights for fused NX

    int32_t  m_chunk;            // Row chunk size (M chunk)
    int32_t  n_chunk;            // Col chunk size (N chunk)
    int32_t  tile_size;          // Weight tile size
    int32_t  aligned_tile_size;  // Aligned weight tile size (padded to 128)
    int32_t  act_row_size;       // Row size for activation scratchpad
    int32_t  vtcm_size;          // Total required scratchpad size in VTCM
    int32_t  vtcm_bias_size;     // bias scratchpad size in VTCM (fused only)

    // Precomputed division values
    struct fastdiv_values div_ne12_ne1;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_n_act_threads;
    struct fastdiv_values div_ne00_padded;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
#endif

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
static inline int htp_mm_hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              size_t   m,
                              size_t   n,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (m == 0 || n == 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_tail_waste = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t max_nc_budget = (usable / per_n_cost);
    const size_t n_max = hex_align_down(hex_smin((size_t)n, max_nc_budget), HTP_MM_HMX_TILE_N_COLS);
    for (size_t nc = n_max; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (hex_mul_overflow(nc, per_n_cost, &n_fixed)) continue;
        if (n_fixed >= usable) goto next_nc;

        if (hex_mul_overflow(nc, per_mn_cost, &ncmn)) goto next_nc;
        if (hex_add_overflow(per_m_cost, ncmn, &mc_denom) || mc_denom == 0) goto next_nc;

        {
            size_t remain = usable - n_fixed;
            size_t mc = remain / mc_denom;
            mc = hex_align_down(mc, HTP_MM_HMX_TILE_N_ROWS);
            mc = hex_smin(mc, m);

            if (mc == 0) {
                goto next_nc;
            }

            size_t mblocks = ((size_t) m + mc - 1) / mc;
            size_t nblocks = ((size_t) n + nc - 1) / nc;
            size_t cost    = mblocks * m_block_cost + nblocks * n_block_cost;
            size_t rem     = n % nc;
            size_t tail_waste = (rem == 0) ? 0 : (nc - rem);
            size_t mn      = mc * nc;
            if (cost < best_cost ||
                (cost == best_cost && tail_waste < best_tail_waste) ||
                (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)) {
                best_cost       = cost;
                best_tail_waste = tail_waste;
                best_mn         = mn;
                best_m          = mc;
                best_n          = nc;
            }
        }

next_nc:
        if (nc == HTP_MM_HMX_TILE_N_COLS) break;  // avoid size_t underflow
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hex_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hex_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hex_mul_overflow(best_m, best_n, &mn))     return -1;
    if (hex_mul_overflow(mn, per_mn_cost, &t2))    return -1;
    if (hex_add_overflow(t0, t1, &total))          return -1;
    if (hex_add_overflow(total, t2, &total))       return -1;
    if (hex_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// weight types whose tiles carry a per-block offset (x = d * q + m): the activations need block sums (q8_1)
// (Q2_K: per-16 k sums, q8_1_s16)
static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K || weight_type == HTP_TYPE_Q5_K ||
           weight_type == HTP_TYPE_Q2_K || weight_type == HTP_TYPE_Q2_0;
}

// --- Activation/Row Size Helpers ---
static inline size_t htp_mm_q8_0_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_0;
}

static inline size_t htp_mm_q8_1_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_1;
}

static inline size_t htp_mm_f16_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_F16;
}

static inline size_t htp_mm_tiled_act_row_size(int weight_type, uint32_t ne) {
    if (weight_type == HTP_TYPE_F16) {
        return htp_mm_f16_tiled_row_size(ne);
    }
    return htp_mm_weight_has_offset(weight_type) ? htp_mm_q8_1_tiled_row_size(ne) : htp_mm_q8_0_tiled_row_size(ne);
}

static inline size_t htp_mm_act_raw_row_size(uint32_t ne) {
    return hex_round_up(ne, HTP_MM_ACT_BLOCK_K) * sizeof(float);
}

static inline size_t htp_mm_round_up(size_t n, size_t m) {
    return ((n + m - 1) / m) * m;
}

static inline bool htp_mm_hmx_pipeline(uint32_t m) {
    return m > 32;
}

static inline void htp_mm_hmx_get_2d_chunk_costs(
    int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
    const size_t row_stride = htp_tensor_get_row_size(wtype, k);
    const size_t vec_dot_size = k * sizeof(uint16_t);
    const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);
    const size_t qweight_row_stride = is_quant ? (size_t)(n_weight_tiles * aligned_tile_size) / 32 : 0;

    *size_per_n_out = (pipeline ? 2 : 1) * (is_quant ? qweight_row_stride : row_stride) +
                      (pipeline ? 2 : 1) * (wtype == HTP_TYPE_F8_E4M3 ? HTP_MM_HMX_SCALE_BLOCK_SIZE / 32 : vec_dot_size);
    *size_per_m_out = vec_dot_size;
    *size_per_mn_out = (pipeline ? 2 : 1) * sizeof(uint16_t);
}

static inline void htp_mm_hmx_get_batched_chunk_costs(
    uint32_t k, uint32_t group_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = 3 * vec_dot_size;
    *size_per_m_out = group_size * vec_dot_size;
    *size_per_mn_out = sizeof(uint16_t);
}

static inline size_t htp_mm_hmx_get_2d_overhead(bool pipeline, bool is_matmul_id) {
    size_t num_regions = pipeline ? 7 : (is_matmul_id ? 4 : 5);
    return num_regions * HTP_MM_HMX_TILE_SIZE + 256;
}

static inline size_t htp_mm_hmx_get_batched_overhead(void) {
    return 5 * HTP_MM_HMX_TILE_SIZE + 256;
}

struct htp_mm_hmx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_weight[2];     // [1] is only used when pipelined
    size_t off_act;
    size_t off_act_f32;       // fp32 activation conversion scratch
    size_t off_dst[2];        // [1] is only used when pipelined
    size_t off_scratch[2];    // dequantization scratch pads
    size_t off_scales;        // HMX scales (256 bytes)
    size_t off_bias;          // bias in VTCM

    // Cached sizes of regions for HMX kernel use
    size_t weight_area_bytes;
    size_t act_area_bytes;
    size_t act_f32_bytes;
    size_t output_area_bytes;
    size_t scratch_bytes[2];
    size_t act_head_stride;
    size_t bias_bytes;

    size_t total_bytes;
};

struct htp_mm_hvx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_act;           // vtcm_act (activation)
    size_t off_src0;          // vtcm_src0 (weight/Wk)
    size_t off_bias;          // vtcm_bias (bias / fused add only)
    size_t off_dst;           // vtcm_dst (output scratch)
    size_t off_act_raw;       // vtcm_act_raw (raw activation DMA staging)

    // Cached sizes
    size_t src0_bytes;
    size_t act_bytes;
    size_t bias_bytes;
    size_t dst_bytes;
    size_t act_raw_bytes;

    size_t total_bytes;
};

static inline void htp_mm_hmx_vtcm_layout_build(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_threads,
    uint32_t aligned_tile_size,
    size_t bias_size
) {
    size_t off = 0;

    if (kernel_type == HTP_MM_KERNEL_HMX_BATCHED) {
        const size_t vec_dot_size     = k * sizeof(uint16_t);
        const size_t act_head_stride   = mc * k;
        const size_t weight_area_size  = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t activation_area_size = hex_align_up(group_size * act_head_stride * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size  = hex_align_up(group_size * mc * nc * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t scratch_area_size = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t min_f32_size = hex_align_up(act_threads * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);

        // Group A: Permanent activation tiles and scales
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, activation_area_size);
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE); // Padded to 2K for alignment and future persistent data
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[1], scratch_area_size);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_threads * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = activation_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->scratch_bytes[0]  = scratch_area_size;
        L->scratch_bytes[1]  = scratch_area_size;
        L->act_head_stride   = act_head_stride;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    } else {
        // HTP_MM_KERNEL_HMX_2D
        const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
        const size_t row_stride = htp_tensor_get_row_size(wtype, k);
        const size_t vec_dot_size = k * sizeof(uint16_t);
        const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);

        const size_t min_f32_size = hex_align_up(act_threads * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);
        const size_t weight_area_size = is_quant
            ? hex_align_up((nc / 32) * n_weight_tiles * aligned_tile_size, HTP_MM_HMX_TILE_SIZE)
            : hex_align_up(nc * row_stride, HTP_MM_HMX_TILE_SIZE);
        const size_t act_area_size    = hex_align_up(mc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size = hex_align_up(mc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

        const bool direct_f8 = wtype == HTP_TYPE_F8_E4M3;
        const size_t scale_bytes = direct_f8 ? hex_align_up((nc / 32) * HTP_MM_HMX_SCALE_BLOCK_SIZE * (pipeline ? 2 : 1), HTP_MM_HMX_TILE_SIZE) : HTP_MM_HMX_TILE_SIZE;
        const size_t scratch0_size = direct_f8 ? 0 : hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t scratch1_size = pipeline ? scratch0_size : 0;

        // Group A:  Scales and activation tiles (must not overlap with Group B or C)
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, scale_bytes);
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, pipeline);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch0_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_scratch[1], scratch0_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, pipeline);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_threads * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = act_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->scratch_bytes[0]  = scratch0_size;
        L->scratch_bytes[1]  = scratch1_size;
        L->act_head_stride   = 0;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    }

    L->total_bytes = off;
}

static inline void htp_mm_hvx_vtcm_layout_build(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_threads,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    (void)act_row_size;
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = bias_row_size > 0 ? htp_mm_round_up(bias_row_size, 128) : 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;

    if (is_fused_nx) {
        uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        uint32_t n_k_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        uint32_t tile_row_size = n_k_tiles * aligned_tile_size;
        size_t weight_sz_per_thread = hex_round_up(n_prefetch * tile_row_size, 128);

        size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = hex_round_up(tiled_act_row_size * act_nrows, 128);
        size_t raw_row_size = htp_mm_act_raw_row_size(ne10);

        src0_sz    = weight_sz_per_thread * n_threads; // shared single-weight prefetch buffer
        act_sz     = q_act_sz;                         // quantized activation buffer
        bias_sz    = 0;
        dst_sz     = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else if (is_matmul_id) {
        const size_t act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t n_k_tiles         = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        const uint32_t tile_row_size     = n_k_tiles * aligned_tile_size;
        size_t src0_sz_per_thread        = htp_mm_round_up(n_prefetch * tile_row_size, 256);

        act_sz = htp_mm_round_up(act_row_size_tiled * act_nrows, 256);

        size_t raw_row_size = htp_mm_act_raw_row_size(ne10);

        src0_sz    = src0_sz_per_thread * n_threads;
        dst_sz     = 0;
        bias_sz    = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else {
        const size_t src0_row_size_padded = htp_mm_round_up(src0_row_size, 128);
        const size_t dst_nrows = (act_nrows > 1) ? 0 : 1;

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = htp_mm_round_up(ne10 * 2, 128);
                act_sz     = htp_mm_round_up(f16_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_threads;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_threads : 0;
                act_raw_sz = hex_round_up(hex_round_up(ne10 * sizeof(float), 128) * act_nrows, 128);
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = htp_mm_round_up(ne10 * 4, 128);
                act_sz     = htp_mm_round_up(f32_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_threads;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_threads : 0;
                act_raw_sz = 0;
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                size_t q_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
                uint32_t n_weight_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
                uint32_t tile_row_size = n_weight_tiles * aligned_tile_size;
                size_t tiled_vtcm_size = htp_mm_round_up(n_prefetch * tile_row_size, 256);

                src0_sz = tiled_vtcm_size * n_threads;
                act_sz  = htp_mm_round_up(q_act_row_size * act_nrows, 256);

                size_t dst_slice_per_thread = (dst_nrows > 0 && act_nrows == 1) ? htp_mm_round_up((dst_row_size + n_threads - 1) / n_threads, 128) : 0;
                dst_sz = dst_slice_per_thread * n_threads;
                size_t raw_row_size = htp_mm_act_raw_row_size(ne10);
                act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, bias_sz, bias_sz > 0);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC(off_group_b, off_src0, src0_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst, dst_sz, dst_sz > 0);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0);
    const size_t group_c_size = off_group_c - off_group_a;

    L->src0_bytes    = src0_sz;
    L->act_bytes     = act_sz;
    L->bias_bytes    = bias_sz;
    L->dst_bytes     = dst_sz;
    L->act_raw_bytes = act_raw_sz;
    L->total_bytes   = off_group_a + hex_smax(group_b_size, group_c_size);
}

static inline bool htp_mm_hvx_solve_vtcm_params(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_threads,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, act_nrows, n_threads,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = act_nrows;
        return true;
    }

    const size_t fixed_bytes = L.src0_bytes + L.bias_bytes + L.dst_bytes;
    if (vtcm_budget <= fixed_bytes) {
        return false;
    }

    const size_t avail_act = vtcm_budget - fixed_bytes;
    size_t row_size = 0;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        row_size = htp_mm_tiled_act_row_size(wtype, ne10);
    } else if (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        row_size = hex_round_up(ne10 * 2, 128);
    } else {
        row_size = hex_round_up(ne10 * 4, 128);
    }
    if (row_size == 0) {
        return false;
    }

    size_t eff_row_size = row_size;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        eff_row_size += htp_mm_act_raw_row_size(ne10);
    }

    uint32_t m_chunk = (uint32_t) (avail_act / eff_row_size);
    if (m_chunk > 1) {
        m_chunk &= ~1U;
    }
    if (m_chunk > act_nrows) {
        m_chunk = act_nrows;
    }
    if (m_chunk < 1) {
        return false;
    }

    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, m_chunk, n_threads,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    while (m_chunk > 2 && L.total_bytes > vtcm_budget) {
        m_chunk -= 2;
        htp_mm_hvx_vtcm_layout_build(
            &L, kernel_type, wtype, ne10, m_chunk, n_threads,
            dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
        );
    }

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = m_chunk;
        return true;
    }

    return false;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_threads, uint32_t aligned_tile_size, size_t bias_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, wtype, k, mc, nc, 1, pipeline, act_threads, aligned_tile_size, bias_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_batched_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, uint32_t group_size, bool pipeline, uint32_t act_threads, size_t bias_size) {
    (void)pipeline;
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_BATCHED, wtype, k, mc, nc, group_size, false, act_threads, 0, bias_size);
    return L.total_bytes;
}

static inline bool htp_mm_hmx_solve_batched_params(
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11,
    uint32_t group_size,
    int n_threads,
    bool pipeline,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_threads_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_threads = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    int act_threads = n_threads;
    while (act_threads >= 1) {
        size_t group_overhead = htp_mm_hmx_get_batched_overhead() + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t group_size_per_n, group_size_per_m, group_size_per_mn;
        htp_mm_hmx_get_batched_chunk_costs(k, group_size, &group_size_per_n, &group_size_per_m, &group_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, group_overhead, group_size_per_n, group_size_per_m, group_size_per_mn, hex_align_up(ne11, 32), ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) ne11 * HTP_MM_HMX_COST_A_CONVERT,
                                &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_batched_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, group_size, pipeline, act_threads, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) ne11 + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_threads > best_act_threads)) {
                    best_mblocks = mblocks;
                    best_act_threads = act_threads;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_threads == 1) {
            act_threads = 0;
        } else {
            act_threads /= 2;
        }
    }

    if (best_act_threads > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_threads_out = best_act_threads;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params(
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_threads,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_threads_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_threads = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    const int m_for_chunks = is_matmul_id ? hex_align_up(m_id_rows, 32) : ne11_padded;

    int act_threads = n_threads;
    while (act_threads >= 1) {
        size_t simple_2d_overhead = htp_mm_hmx_get_2d_overhead(pipeline, is_matmul_id) + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn;
        htp_mm_hmx_get_2d_chunk_costs(wtype, k, pipeline, aligned_tile_size, &simple_2d_size_per_n, &simple_2d_size_per_m, &simple_2d_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, simple_2d_overhead, simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn, m_for_chunks, ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) m_for_cost * HTP_MM_HMX_COST_A_CONVERT,
                               &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_2d_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, pipeline, is_matmul_id ? 0 : act_threads, aligned_tile_size, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) m_for_cost + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_threads > best_act_threads)) {
                    best_mblocks = mblocks;
                    best_act_threads = act_threads;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_threads == 1) {
            act_threads = 0;
        } else {
            act_threads /= 2;
        }
    }

    if (best_act_threads > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_threads_out = best_act_threads;
        return true;
    }
    return false;
}

// --- nightmare (dit/115): W8A8 INT8 HMX 2D matmul, shared by the host (chunk solver) and the DSP (layout) ---
//
// Activations are quantized per row to u8 with a scale per row and per 2048-wide K group, the weight's tiles are
// requantized in VTCM to s8 per output column and K group, and the HMX accumulates in int32 (the bias register
// carries the zero-point correction); the output is rescaled to f32 on HVX. Kernels: hmx-mm-w8a8-kernels.h (from
// upstream llama.cpp, MIT). The kparams blob is full (128 B), so the W8A8 flags ride in `n_prefetch`, which no HMX
// kernel reads.
#define HTP_MM_W8A8_FLAG_FWHT  1u   // online block-32 FWHT rotation along K (upstream's default for Q8_0 and F8_E4M3)
#define HTP_MM_W8A8_KGROUP     2048u
#define HTP_MM_W8A8_ACT_ROWS   4u   // rows one HVX thread quantizes per step

// nightmare (dit/166): an fp8 weight's INT8 tiles are kept. The op that first needs them makes them as before and writes them over the
// fp8 tiles, byte for byte the same room; the bias banks and column scales of a column tile go behind the tensor, in column order. The
// later ops only fetch. The host decides (op_params below) and knows which columns are kept.
#define HTP_MM_W8A8_KEEP_MODE   12u  // op_params: 0 as before, 1 make and store, 2 fetch
#define HTP_MM_W8A8_KEEP_TAIL   13u  // ... where the banks of src0's first column tile are, from its data, in 128 B; 14 the gate's
#define HTP_MM_W8A8_KEEP_STORE  1
#define HTP_MM_W8A8_KEEP_FETCH  2
#define HTP_MM_W8A8_KEEP_BANKS  512u // a column tile and K group: bias banks
#define HTP_MM_W8A8_KEEP_SCALES 128u // ... and 32 scales, without the weight's own scale

static inline uint32_t htp_mm_w8a8_keep_tail_bytes(uint32_t k) {  // a column tile
    return (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP * (HTP_MM_W8A8_KEEP_BANKS + HTP_MM_W8A8_KEEP_SCALES);
}

static inline bool htp_mm_w8a8_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0 || wtype == HTP_TYPE_Q8_0 || wtype == HTP_TYPE_F8_E4M3 || wtype == HTP_TYPE_MXFP4 ||  // dit/139
           wtype == HTP_TYPE_Q2_K;
}

struct htp_mm_w8a8_layout {
    size_t off_act;           // mc_pad x k u8 activation tiles (64 rows x 32 k a tile)
    size_t off_act_scales;    // n_groups x mc_pad f32
    size_t off_wscale;        // per-column weight scale (n_pad f32)
    size_t off_raw[2];        // DMA'd weight tiles, our repacked layout
    size_t off_wt[2];         // s8 weight.b tiles + bias banks + column scales
    size_t off_out[2];        // n_groups x mc_pad x nc_pad x 16-bit, two planes
    size_t off_act_f32;       // per-thread f32 rows for the activation quantizer (overlaps the weight area)
    size_t act_f32_per_thread;
    uint32_t act_f32_slots;   // 2: the next rows are fetched while the current ones are quantized
    size_t wt_bias_offset;
    size_t wt_scales_offset;
    size_t total;
};

static inline void htp_mm_w8a8_layout_build(struct htp_mm_w8a8_layout * L, uint32_t k, uint32_t mc, uint32_t nc, uint32_t n_total,
                                            uint32_t aligned_tile_size, bool pipeline, uint32_t n_threads) {
    const size_t T        = HTP_MM_HMX_TILE_SIZE;
    const size_t n_groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const size_t mc_pad   = hex_align_up(mc, 64);
    const size_t nc_pad   = hex_align_up(nc, 32);
    const size_t n_k_tiles = k / 32;
    const size_t slots    = pipeline ? 2 : 1;

    const size_t act_bytes    = hex_align_up(mc_pad * k, T);
    const size_t ascale_bytes = hex_align_up(n_groups * mc_pad * sizeof(float), T);
    const size_t wscale_bytes = hex_align_up((size_t) hex_align_up(n_total, 32) * sizeof(float), T);
    const size_t raw_bytes    = hex_align_up((nc_pad / 32) * n_k_tiles * aligned_tile_size, T);
    const size_t w_tiles      = hex_align_up(nc_pad * k, 256);
    const size_t w_bias       = hex_align_up((nc_pad / 32) * n_groups * 512, 256);
    const size_t w_scales     = hex_align_up(nc_pad * n_groups * sizeof(float), 256);
    const size_t wt_bytes     = hex_align_up(w_tiles + w_bias + w_scales, T);
    const size_t out_bytes    = hex_align_up(n_groups * mc_pad * nc_pad * sizeof(uint16_t), T);

    size_t off = 0;
    L->off_act        = off; off += act_bytes;
    L->off_act_scales = off; off += ascale_bytes;
    L->off_wscale     = off; off += wscale_bytes;
    const size_t group_b = off;
    for (size_t s = 0; s < 2; s++) {
        L->off_raw[s] = 0; L->off_wt[s] = 0; L->off_out[s] = 0;
    }
    for (size_t s = 0; s < slots; s++) { L->off_raw[s] = off; off += raw_bytes; }
    for (size_t s = 0; s < slots; s++) { L->off_wt[s]  = off; off += wt_bytes;  }
    for (size_t s = 0; s < slots; s++) { L->off_out[s] = off; off += out_bytes; }

    L->act_f32_per_thread = hex_align_up((size_t) HTP_MM_W8A8_ACT_ROWS * k * sizeof(float), 128);
    L->off_act_f32        = group_b;
    // The second slot only uses room the weight area already takes, so it never costs a smaller chunk.
    const size_t act_f32_one = L->act_f32_per_thread * (n_threads ? n_threads : 1);
    L->act_f32_slots         = group_b + 2 * act_f32_one <= off ? 2 : 1;
    const size_t act_f32_end = group_b + act_f32_one;

    L->wt_bias_offset   = w_tiles;
    L->wt_scales_offset = w_tiles + w_bias;
    L->total            = off > act_f32_end ? off : act_f32_end;
}

// Chunk sizes for a W8A8 2D matmul: as few M chunks as fit (every M chunk requantizes the whole weight), then the
// widest N chunk. Pipelined (double buffers, HMX overlapping HVX) unless single buffers fit at least twice the rows.
static inline bool htp_mm_w8a8_solve_one(uint32_t k, uint32_t m, uint32_t n, uint32_t aligned_tile_size, uint32_t n_threads,
                                         size_t vtcm_budget, bool pipeline, uint32_t * mc_out, uint32_t * nc_out,
                                         size_t * total_out) {
    const uint32_t m_pad   = hex_align_up(m, 64);
    uint32_t       prev_mc = 0;
    for (uint32_t parts = 1; parts <= m_pad / 64; parts++) {
        const uint32_t mc = hex_align_up((m + parts - 1) / parts, 64);
        if (mc == prev_mc) {
            continue;  // same chunk as the previous count
        }
        prev_mc = mc;
        // a wide N chunk keeps the per-chunk overhead down; for a long K, rows matter more than columns
        const uint32_t nc_want = (k >= 8192) ? 64 : 256;
        const uint32_t nc_min  = (mc <= 64) ? 32 : (n < nc_want ? n : nc_want);
        for (uint32_t nc = (n < 2048 ? n : 2048); nc >= nc_min; nc -= 32) {
            struct htp_mm_w8a8_layout L;
            htp_mm_w8a8_layout_build(&L, k, mc, nc, n, aligned_tile_size, pipeline, n_threads);
            if (L.total <= vtcm_budget) {
                *mc_out    = mc;
                *nc_out    = nc;
                *total_out = L.total;
                return true;
            }
            if (nc == 32) {
                break;
            }
        }
    }
    return false;
}

static inline bool htp_mm_w8a8_solve(uint32_t k, uint32_t m, uint32_t n, uint32_t aligned_tile_size, uint32_t n_threads,
                                     size_t vtcm_budget, uint32_t * mc_out, uint32_t * nc_out, bool * pipeline_out,
                                     size_t * total_out) {
    if (k == 0 || m == 0 || n == 0 || (k % 64) != 0 || (n % 32) != 0) {
        return false;
    }
    uint32_t mc1 = 0, nc1 = 0, mc0 = 0, nc0 = 0;
    size_t   t1 = 0, t0 = 0;
    const bool ok1 = htp_mm_w8a8_solve_one(k, m, n, aligned_tile_size, n_threads, vtcm_budget, true, &mc1, &nc1, &t1);
    const bool ok0 = htp_mm_w8a8_solve_one(k, m, n, aligned_tile_size, n_threads, vtcm_budget, false, &mc0, &nc0, &t0);
    if (ok1 && (!ok0 || mc0 < 2 * mc1)) {
        *mc_out = mc1; *nc_out = nc1; *pipeline_out = true; *total_out = t1;
        return true;
    }
    if (ok0) {
        *mc_out = mc0; *nc_out = nc0; *pipeline_out = false; *total_out = t0;
        return true;
    }
    return false;
}

// --- nightmare (dit/120): MUL_MAT_EX, a flat 2D matmul with its runtime LoRAs in the same HMX accumulator ---
//
// For one batch of M rows: the activation tiles are made once, each LoRA's (x * down^T) is multiplied from those same
// tiles into the z tiles, and every output tile accumulates the base product over K and then z * up^T over the ranks
// before its single conversion to fp16. The ranks of all LoRAs (each padded to 32) sit side by side in z and in the up
// tiles. Always pipelined (two weight, up and output buffers).
#define HTP_MM_EX_MAX_LORA 3

struct htp_mm_ex_vtcm_layout {
    size_t off_scales;       // fp16 scale blocks: [0] = 1.0, [1 + i] = LoRA i's scale
    size_t off_act;          // mc x k activation tiles
    size_t off_z;            // mc x r_tot rank tiles
    size_t off_weight[2];    // raw weight tiles from DDR
    size_t off_scratch[2];   // fp16 weight tiles
    size_t off_up[2];        // fp16 up tiles
    size_t off_dst[2];       // fp16 output tiles
    size_t off_col_scales[2];  // fp8: HMX scale blocks, one an output tile column (a per-channel weight scale)
    size_t off_act_f32;      // activation DMA scratch, over the buffers above
    size_t off_down;         // fp16 down tiles, over the same buffers (used between the activation and the weights)
    size_t act_f32_bytes;
    size_t down_bytes;
    size_t total_bytes;
};

static inline void htp_mm_ex_layout_build(struct htp_mm_ex_vtcm_layout * L, int wtype, uint32_t k, uint32_t r_tot,
                                          size_t mc, size_t nc, uint32_t act_threads, uint32_t aligned_tile_size) {
    const bool   is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32);
    const size_t tile     = HTP_MM_HMX_TILE_SIZE;
    const size_t weight   = hex_align_up(is_quant ? (nc / 32) * (k / 32) * aligned_tile_size
                                                  : nc * htp_tensor_get_row_size(wtype, k), tile);
    const bool   direct   = wtype == HTP_TYPE_F8_E4M3;  // the HMX reads the raw tiles
    const size_t scratch  = direct ? 0 : hex_align_up(nc * k * sizeof(uint16_t), tile);
    const size_t col_sc   = direct ? hex_align_up((nc / 32) * HTP_MM_HMX_SCALE_BLOCK_SIZE, tile) : 0;
    const size_t up       = hex_align_up(nc * r_tot * sizeof(uint16_t), tile);
    const size_t out      = hex_align_up(mc * nc * sizeof(uint16_t), tile);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_scales, tile);
    VTCM_LAYOUT_ALLOC(off, off_act, hex_align_up(mc * k * sizeof(uint16_t), tile));
    VTCM_LAYOUT_ALLOC(off, off_z, hex_align_up(mc * r_tot * sizeof(uint16_t), tile));
    const size_t shared = off;
    for (int i = 0; i < 2; i++) {
        VTCM_LAYOUT_ALLOC(off, off_weight[i], weight);
        VTCM_LAYOUT_ALLOC(off, off_scratch[i], scratch);
        VTCM_LAYOUT_ALLOC(off, off_up[i], up);
        VTCM_LAYOUT_ALLOC(off, off_dst[i], out);
        VTCM_LAYOUT_ALLOC(off, off_col_scales[i], col_sc);
    }
    const size_t shared_size = off - shared;
    const size_t min_f32     = hex_align_up((size_t) act_threads * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);
    const size_t max_f32     = (size_t) act_threads * 64 * k * sizeof(float);
    L->off_act_f32   = shared;
    L->act_f32_bytes = hex_align_up(hex_smin(max_f32, hex_smax(min_f32, shared_size)), 128);
    L->off_down      = shared;
    L->down_bytes    = shared_size;  // >= one 32-rank column, as both weight buffers hold at least 32 columns
    L->total_bytes   = shared + hex_smax(shared_size, L->act_f32_bytes);
}

// unit: what a chunk's columns are a multiple of: 32, 64 when a chunk holds the same columns of the output's two halves (an
// activation over the pair), a head's width when it holds whole heads.
static inline bool htp_mm_ex_solve(int wtype, uint32_t k, uint32_t r_tot, uint32_t n, uint32_t unit, uint32_t m, int n_threads,
                                   uint32_t aligned_tile_size, size_t vtcm_budget, size_t * mc_out, size_t * nc_out,
                                   int * act_threads_out, size_t * vtcm_size_out) {
    const bool   is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32);
    const size_t per_n    = 2 * ((is_quant ? (size_t) (k / 32) * aligned_tile_size / 32 : htp_tensor_get_row_size(wtype, k)) +
                              ((wtype == HTP_TYPE_F8_E4M3 ? 0 : k) + r_tot) * sizeof(uint16_t) +
                              (wtype == HTP_TYPE_F8_E4M3 ? HTP_MM_HMX_SCALE_BLOCK_SIZE / 32 : 0));
    const size_t per_m    = (k + r_tot) * sizeof(uint16_t);
    const size_t per_mn   = 2 * sizeof(uint16_t);
    const size_t overhead = 14 * HTP_MM_HMX_TILE_SIZE;

    size_t best_blocks = SIZE_MAX;
    for (int ats = n_threads; ats >= 1; ats /= 2) {
        size_t mc = 0, nc = 0, total = 0;
        // a batch of rows re-reads the weight and both LoRA factors
        if (htp_mm_hmx_compute_chunks(vtcm_budget, overhead, per_n, per_m, per_mn, hex_align_up(m, 32), n,
                                      (size_t) (n + r_tot) * HTP_MM_HMX_COST_W_DEQUANT, (size_t) m * HTP_MM_HMX_COST_A_CONVERT,
                                      &mc, &nc, &total) != 0) {
            continue;
        }
        nc -= nc % unit;
        if (nc == 0) {
            continue;
        }
        struct htp_mm_ex_vtcm_layout L;
        htp_mm_ex_layout_build(&L, wtype, k, r_tot, mc, nc, (uint32_t) ats, aligned_tile_size);
        if (L.total_bytes > vtcm_budget) {
            continue;
        }
        const size_t blocks = (m + mc - 1) / mc;
        if (blocks < best_blocks) {
            best_blocks      = blocks;
            *mc_out          = mc;
            *nc_out          = nc;
            *act_threads_out = ats;
            *vtcm_size_out   = L.total_bytes;
        }
    }
    return best_blocks != SIZE_MAX;
}

// --- nightmare (dit/136): MUL_MAT_EX with the base product on the INT8 HMX (W8A8), its LoRAs in fp16 beside it ---
//
// A batch's activations are quantized once. dit/137: a LoRA's z = x * down^T is an INT8 product of them too, the down factor made
// into q8_0 tiles on the way; tiling x a second time in fp16 cost more than the base product gained. For each column
// chunk the HMX makes z * up^T into the fp16 output tiles and the INT8 product into two 8-bit planes; the HVX threads add the
// planes onto those tiles, and from there every output stage of the fp16 op runs as it is.
struct htp_mm_ex_i8_layout {
    size_t off_scales;       // fp16 scale blocks, as htp_mm_ex_vtcm_layout
    size_t off_act;          // u8 activation tiles
    size_t off_act_scales;   // a scale a row and K group
    size_t off_wscale;       // a factor a weight column, or 32 times one
    size_t off_z;            // rank tiles
    size_t off_raw[2];       // weight tiles from DDR
    size_t off_wt[2];        // s8 weight tiles, bias banks, column scales
    size_t off_planes[2];    // the INT8 product
    size_t off_up[2];        // fp16 up tiles
    size_t off_dst[2];       // fp16 output tiles
    size_t off_act_f32;      // the quantizer's rows, over the buffers above
    size_t act_f32_per_thread;
    uint32_t act_f32_slots;  // as in htp_mm_w8a8_layout
    size_t off_down;         // with LoRAs, over the same buffers: down tiles, their s8 form and z's planes
    size_t down_bytes;
    size_t wt_bias_offset;
    size_t wt_scales_offset;
    size_t total_bytes;
};

// What z's INT8 product takes for `ranks` ranks at once: the q8_0 tiles, the s8 tiles with bias banks and scales, the planes.
static inline size_t htp_mm_ex_i8_down_bytes(uint32_t k, size_t mc_pad, size_t ranks, size_t * wt_off, size_t * bias_off, size_t * scales_off,
                                             size_t * planes_off) {
    const size_t T        = HTP_MM_HMX_TILE_SIZE;
    const size_t n_groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const size_t w_tiles  = hex_align_up(ranks * k, 256);
    const size_t w_bias   = hex_align_up((ranks / 32) * n_groups * 512, 256);
    *wt_off     = hex_align_up((ranks / 32) * (k / 32) * htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0), T);
    *bias_off   = w_tiles;
    *scales_off = w_tiles + w_bias;
    *planes_off = *wt_off + hex_align_up(w_tiles + w_bias + hex_align_up(ranks * n_groups * sizeof(float), 256), T);
    return *planes_off + hex_align_up(n_groups * mc_pad * ranks * 2, T);
}

static inline void htp_mm_ex_i8_layout_build(struct htp_mm_ex_i8_layout * L, uint32_t k, uint32_t r_tot, uint32_t n, size_t mc, size_t nc,
                                             uint32_t n_threads, uint32_t aligned_tile_size) {
    const size_t T        = HTP_MM_HMX_TILE_SIZE;
    const size_t n_groups = (k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP;
    const size_t mc_pad   = hex_align_up(mc, 64);
    const size_t w_tiles  = hex_align_up(nc * k, 256);
    const size_t w_bias   = hex_align_up((nc / 32) * n_groups * 512, 256);
    const size_t w_scales = hex_align_up(nc * n_groups * sizeof(float), 256);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_scales, T);
    VTCM_LAYOUT_ALLOC(off, off_act, hex_align_up(mc_pad * k, T));
    VTCM_LAYOUT_ALLOC(off, off_act_scales, hex_align_up(n_groups * mc_pad * sizeof(float), T));
    VTCM_LAYOUT_ALLOC(off, off_wscale, hex_align_up((size_t) n * sizeof(float), T));
    VTCM_LAYOUT_ALLOC(off, off_z, hex_align_up(mc_pad * r_tot * sizeof(uint16_t), T));
    const size_t shared = off;
    for (int i = 0; i < 2; i++) {
        VTCM_LAYOUT_ALLOC(off, off_raw[i], hex_align_up((nc / 32) * (k / 32) * aligned_tile_size, T));
        VTCM_LAYOUT_ALLOC(off, off_wt[i], hex_align_up(w_tiles + w_bias + w_scales, T));
        VTCM_LAYOUT_ALLOC(off, off_planes[i], hex_align_up(n_groups * mc_pad * nc * 2, T));
        VTCM_LAYOUT_ALLOC(off, off_up[i], hex_align_up(nc * r_tot * sizeof(uint16_t), T));
        VTCM_LAYOUT_ALLOC(off, off_dst[i], hex_align_up(mc_pad * nc * sizeof(uint16_t), T));
    }
    L->wt_bias_offset     = w_tiles;
    L->wt_scales_offset   = w_tiles + w_bias;
    L->off_act_f32        = shared;
    L->act_f32_per_thread = hex_align_up((size_t) HTP_MM_W8A8_ACT_ROWS * k * sizeof(float), 128);
    size_t end = hex_smax(off, shared + L->act_f32_per_thread * n_threads);
    if (r_tot) {
        size_t a, b, c, d;
        end = hex_smax(end, shared + htp_mm_ex_i8_down_bytes(k, mc_pad, 32, &a, &b, &c, &d));
    }
    L->act_f32_slots = shared + 2 * L->act_f32_per_thread * n_threads <= end ? 2 : 1;
    L->off_down   = shared;
    L->down_bytes = end - shared;
    L->total_bytes = end;
}

// Few row batches first (each re-reads and requantizes the whole weight), then wide column chunks. unit: as in htp_mm_ex_solve.
static inline bool htp_mm_ex_i8_solve(uint32_t k, uint32_t r_tot, uint32_t n, uint32_t unit, uint32_t m, uint32_t n_threads,
                                      uint32_t aligned_tile_size, size_t vtcm_budget, size_t * mc_out, size_t * nc_out, size_t * vtcm_size_out) {
    if (k == 0 || m == 0 || n == 0 || k % 64 != 0 || k > 16 * HTP_MM_W8A8_KGROUP || n % 32 != 0) {
        return false;
    }
    const size_t nc_max = hex_smin(n, 2048u / unit * unit);
    const size_t nc_min = hex_smin(nc_max, hex_align_up(k >= 8192 ? 64u : 256u, unit));
    size_t prev = 0;
    for (uint32_t parts = 1; parts <= (m + 63) / 64; parts++) {
        const size_t mc = hex_align_up((m + parts - 1) / parts, 64);
        if (mc == prev) {
            continue;
        }
        prev = mc;
        for (size_t nc = nc_max - nc_max % unit; nc >= unit && (nc >= nc_min || mc == 64); nc -= unit) {
            struct htp_mm_ex_i8_layout L;
            htp_mm_ex_i8_layout_build(&L, k, r_tot, n, mc, nc, n_threads, aligned_tile_size);
            if (L.total_bytes <= vtcm_budget) {
                *mc_out        = mc;
                *nc_out        = nc;
                *vtcm_size_out = L.total_bytes;
                return true;
            }
        }
    }
    return false;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_MATMUL_OPS_H
