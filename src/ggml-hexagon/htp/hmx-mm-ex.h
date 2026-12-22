#ifndef HMX_MM_EX_H
#define HMX_MM_EX_H

// nightmare (dit/120): MUL_MAT_EX, a linear layer with its runtime LoRAs as one op. Included at the end of matmul-ops.c,
// whose weight dequantizers, activation and output transfers it uses. The layout is htp_mm_ex_vtcm_layout (matmul-ops.h).
//
// Run as graph ops, MOSS-Image's speed LoRA cost ~57 ms of a ~230 ms block at 1024^2 on an 8 Elite: each up matmul wrote
// an f32 [N x tokens] tensor to DDR and an ADD read it back beside the base output. Here the low-rank product never
// leaves VTCM: z = x * down^T comes from the activation tiles the base product already has, and z * up^T is R / 32 more
// tiles of the same dot product.

#include "hvx-norm.h"
#include "qknorm-rope.h"

typedef struct {
    struct htp_thread_trace * traces;
    __fp16 *                  dst;
    const uint8_t *           src;         // row-major [rows][k], F32 or F16, anywhere in DDR
    size_t                    row_stride;
    bool                      f16;
    uint32_t                  rows;        // valid rows from src; the rest of the last tile column is zero
    uint32_t                  k;           // valid elements of a row; the rest of the last K tile is zero
    uint32_t                  n_col_tiles;
    uint32_t                  n_k_tiles;   // ceil(k / 32)
    uint32_t                  k_stride;    // K tiles between two tile columns in dst
    __fp16 *                  cache;       // dit/124: these tiles in DDR, [n_col_tiles][n_k_tiles], or NULL
    bool                      cached;      // true: copy them from there; false: make them and leave them there
    float                     mul;         // dit/128: every value times this,
    const float *             ws;          // and over this row's weight scale as the HMX holds it, or NULL
    float                     x_scale;
} mm_ex_tiles_state_t;

static inline HVX_Vector mm_ex_load_32hf(const uint8_t * p, bool f16, uint32_t n_valid, const HVX_Vector * mul) {
    if (n_valid == 0) {
        return Q6_V_vzero();
    }
    HVX_Vector v;
    if (mul) {
        const HVX_Vector sf = f16 ? Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(p))) : hvx_vmemu(p);
        v = hvx_vec_f32_to_f16(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sf, *mul)), Q6_V_vzero());
    } else {
        v = f16 ? hvx_vmemu(p) : hvx_vec_f32_to_f16(hvx_vmemu(p), Q6_V_vzero());
    }
    return Q6_V_vand_QV(Q6_Q_vsetq2_R(hex_smin(n_valid, 32u) * sizeof(__fp16)), v);
}

// dit/124: the factors' tiles are the same for every batch of rows, and making them is a scatter per half row, over rows
// 12 to 32 KB apart: ffn_down's 11 batches spent 38 thread-ms a call on it. The first batch leaves them in DDR.
static void mm_ex_tiles_copy_worker(const mm_ex_tiles_state_t * st, unsigned int n, unsigned int i) {
    const uint32_t n_tiles = st->n_col_tiles * st->n_k_tiles;
    const uint32_t first   = (uint32_t) ((uint64_t) n_tiles * i / n);
    const uint32_t last    = (uint32_t) ((uint64_t) n_tiles * (i + 1) / n);
    enum { AHEAD = 8 };
    if (first < last) {
        hex_l2fetch(st->cache + (size_t) first * HTP_MM_HMX_TILE_N_ELMS, HTP_MM_HMX_TILE_SIZE, HTP_MM_HMX_TILE_SIZE, hex_smin(last - first, AHEAD));
    }
    for (uint32_t t = first; t < last; ++t) {
        if ((t - first) % AHEAD == 0 && t + AHEAD < last) {
            hex_l2fetch(st->cache + (size_t) (t + AHEAD) * HTP_MM_HMX_TILE_N_ELMS, HTP_MM_HMX_TILE_SIZE, HTP_MM_HMX_TILE_SIZE,
                        hex_smin(last - t - AHEAD, AHEAD));
        }
        const HVX_Vector * src = (const HVX_Vector *) (st->cache + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector *       dst = (HVX_Vector *) (st->dst + ((size_t) (t / st->n_k_tiles) * st->k_stride + t % st->n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS);
        for (uint32_t v = 0; v < 16; ++v) {
            dst[v] = src[v];
        }
    }
}

// Weight tiles (32 outputs x 32 inputs): the input pair (2i, 2i+1) of output j is the word at byte 128 i + 4 j.
static void mm_ex_tiles_worker(unsigned int n, unsigned int i, void * data) {
    const mm_ex_tiles_state_t * st = (const mm_ex_tiles_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, i);
    if (st->cache && st->cached) {
        mm_ex_tiles_copy_worker(st, n, i);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, i);
        return;
    }

    enum { GROUP = 8 };  // K tiles converted per L2 prefetch
    const uint32_t n_groups = hmx_ceil_div(st->n_k_tiles, GROUP);
    const uint32_t n_units  = st->n_col_tiles * n_groups;
    const uint32_t first    = (uint32_t) ((uint64_t) n_units * i / n);
    const uint32_t last     = (uint32_t) ((uint64_t) n_units * (i + 1) / n);
    const size_t   es       = st->f16 ? sizeof(__fp16) : sizeof(float);

    const HVX_Vector     v_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_VectorPred q64    = Q6_Q_vsetq_R(64);

    for (uint32_t u = first; u < last; ++u) {
        for (uint32_t a = (u == first) ? 0 : 1; a < 2; ++a) {  // this unit's rows, then always the next one's
            if (u + a >= last) break;
            const uint32_t ct = (u + a) / n_groups, g = (u + a) % n_groups;
            const uint32_t rows = hex_smin(st->rows - ct * 32, 32u);
            const uint32_t k0   = g * GROUP * 32;
            hex_l2fetch(st->src + (size_t) ct * 32 * st->row_stride + k0 * es,
                        (uint32_t) (hex_smin(st->k - k0, GROUP * 32u) * es), (uint32_t) st->row_stride, rows);
        }
        const uint32_t ct   = u / n_groups;
        const uint32_t kt0  = (u % n_groups) * GROUP;
        const uint32_t kt1  = hex_smin(kt0 + GROUP, st->n_k_tiles);
        const uint32_t rows = hex_smin(st->rows - ct * 32, 32u);
        const uint8_t * src = st->src + (size_t) ct * 32 * st->row_stride;
        const bool scaled = st->ws || st->mul != 1.0f;
        HVX_Vector mul[32];
        for (uint32_t r = 0; scaled && r < rows; ++r) {
            const float ws = st->ws ? (float) (__fp16) (st->ws[ct * 32 + r] * st->x_scale) / st->x_scale : 1.0f;
            mul[r] = hvx_vec_splat_f32(ws != 0.0f ? st->mul / ws : 0.0f);
        }

        for (uint32_t kt = kt0; kt < kt1; ++kt) {
            __fp16 *       tile    = st->dst + ((size_t) ct * st->k_stride + kt) * HTP_MM_HMX_TILE_N_ELMS;
            const uint32_t n_valid = st->k - kt * 32;
            for (uint32_t r = 0; r < 32; ++r) {
                const HVX_Vector v     = mm_ex_load_32hf(src + r * st->row_stride + kt * 32 * es, st->f16, r < rows ? n_valid : 0, scaled && r < rows ? &mul[r] : NULL);
                const HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_base, Q6_V_vsplat_R(r * 4));
                Q6_vscatter_QRMVwV(q64, (size_t) tile, HTP_MM_HMX_TILE_SIZE - 1, v_off, v);
            }
        }
        const __fp16 * made = st->dst + ((size_t) ct * st->k_stride + kt0) * HTP_MM_HMX_TILE_N_ELMS;
        if (kt0 < kt1) {
            nm_scatter_land(made);  // before the HMX, or the copy below, reads them
        }
        if (st->cache) {
            HVX_Vector *   keep = (HVX_Vector *) (st->cache + ((size_t) ct * st->n_k_tiles + kt0) * HTP_MM_HMX_TILE_N_ELMS);
            for (uint32_t v = 0; v < (kt1 - kt0) * 16; ++v) {
                keep[v] = ((const HVX_Vector *) made)[v];
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, i);
}

static mm_ex_tiles_state_t mm_ex_tiles_state(struct htp_context * ctx, __fp16 * dst, const struct htp_tensor * t, uint32_t row0,
                                             uint32_t rows, uint32_t k_stride, __fp16 * cache, bool cached) {
    return (mm_ex_tiles_state_t) {
        .traces      = ctx->trace,
        .dst         = dst,
        .src         = (const uint8_t *) t->data + (size_t) row0 * t->nb[1],
        .row_stride  = t->nb[1],
        .f16         = t->type == HTP_TYPE_F16,
        .rows        = rows,
        .k           = t->ne[0],
        .n_col_tiles = hmx_ceil_div(rows, 32),
        .n_k_tiles   = hmx_ceil_div(t->ne[0], 32),
        .k_stride    = k_stride,
        .cache       = cache ? cache + (size_t) (row0 / 32) * hmx_ceil_div(t->ne[0], 32) * HTP_MM_HMX_TILE_N_ELMS : NULL,
        .cached      = cached,
        .mul         = 1.0f,
        .x_scale     = 1.0f,
    };
}

// One round of the worker threads per chunk: the weight's tiles and every LoRA's up tiles (a round each cost as much as
// the work in it, hundreds of chunks a call).
typedef struct {
    worker_callback_t        dequant_fn;
    tiled_dequantize_state_t weight;
    uint32_t                 n_up;
    mm_ex_tiles_state_t      up[HTP_MM_EX_MAX_LORA * 2];
} mm_ex_prepare_state_t;

static void mm_ex_prepare_worker(unsigned int n, unsigned int i, void * data) {
    mm_ex_prepare_state_t * st = (mm_ex_prepare_state_t *) data;
    if (st->dequant_fn) {
        st->dequant_fn(n, i, &st->weight);
    }
    for (uint32_t u = 0; u < st->n_up; ++u) {
        mm_ex_tiles_worker(n, i, &st->up[u]);
    }
}

typedef struct {
    __fp16 *       output;        // [row tiles][out_stride]
    const __fp16 * activation;    // [row tiles][n_dot_tiles]
    const __fp16 * weight;        // [col tiles][n_dot_tiles]
    const __fp16 * z;             // [row tiles][n_rank_tiles], or NULL
    const __fp16 * up;            // [col tiles][n_rank_tiles]
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
    uint32_t       n_rank_tiles;
    uint32_t       out_stride;    // tiles between two row tiles of the output
    bool           f8;            // weight is raw fp8 tiles
    const uint8_t * col_scales;   // fp8: a scale block a column tile, or NULL
} hmx_mm_ex_job_t;

static inline void mm_ex_accumulate(const __fp16 * act, const __fp16 * wgt, uint32_t n_tiles) {
    while (n_tiles > 0) {
        const uint32_t n     = hex_smin(n_tiles, 32u);
        const uint32_t range = (uint32_t) HTP_MM_HMX_TILE_SIZE * n - 1;
        asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(act), "r"(wgt));
        act += (size_t) n * HTP_MM_HMX_TILE_N_ELMS;
        wgt += (size_t) n * HTP_MM_HMX_TILE_N_ELMS;
        n_tiles -= n;
    }
}

#if __HVX_ARCH__ >= 79
// dit/128: the base product straight from fp8 tiles (which the HMX reads as value / 256), the low-rank one from fp16 tiles
// made 256 times smaller between z and up, both in the one accumulator.
static void hmx_mm_ex_f8(const hmx_mm_ex_job_t * job) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) job->scales));
    for (uint32_t c = 0; c < job->n_col_tiles; ++c) {
        if (job->col_scales) {
            asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) (job->col_scales + (size_t) c * HTP_MM_HMX_SCALE_BLOCK_SIZE)));
        }
        const uint8_t * col = (const uint8_t *) job->weight + (size_t) c * job->n_dot_tiles * HTP_TENSOR_TILE_SIZE_F8_E4M3;
        for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 *  act = job->activation + (size_t) r * job->n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;
            const uint8_t * wgt = col;
            asm volatile(HMX_CLRACC_F16());
            for (uint32_t kt = 0; kt < job->n_dot_tiles; kt += 32) {
                const uint32_t count = hex_smin(32u, job->n_dot_tiles - kt);
                asm volatile(
                    "{\n"
                    "    activation.hf = mxmem(%0, %1):deep\n"
                    "    weight.f8 = mxmem(%2, %3)\n"
                    "}\n"
                    :: "r"(act), "r"(count * HTP_MM_HMX_TILE_SIZE - 1), "r"(wgt), "r"(count * HTP_TENSOR_TILE_SIZE_F8_E4M3 - 1));
                act += (size_t) count * HTP_MM_HMX_TILE_N_ELMS;
                wgt += (size_t) count * HTP_TENSOR_TILE_SIZE_F8_E4M3;
            }
            if (job->z) {
                mm_ex_accumulate(job->z + (size_t) r * job->n_rank_tiles * HTP_MM_HMX_TILE_N_ELMS,
                                 job->up + (size_t) c * job->n_rank_tiles * HTP_MM_HMX_TILE_N_ELMS, job->n_rank_tiles);
            }
            asm volatile(
                "cvt.hf = acc(%0)\n"
                "mxmem(%1, %2) = cvt\n"
                :: "r"(2), "r"(job->output + ((size_t) r * job->out_stride + c) * HTP_MM_HMX_TILE_N_ELMS), "r"(0) : "memory");
        }
    }
}
#endif

static void hmx_mm_ex_worker_fn(void * data) {
    const hmx_mm_ex_job_t * job = (const hmx_mm_ex_job_t *) data;
#if __HVX_ARCH__ >= 79
    if (job->f8) {
        hmx_mm_ex_f8(job);
        return;
    }
#endif
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) job->scales));
    for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
        const __fp16 * act = job->activation + (size_t) r * job->n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;
        const __fp16 * z   = job->z ? job->z + (size_t) r * job->n_rank_tiles * HTP_MM_HMX_TILE_N_ELMS : NULL;
        __fp16 *       out = job->output + (size_t) r * job->out_stride * HTP_MM_HMX_TILE_N_ELMS;
        for (uint32_t c = 0; c < job->n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            mm_ex_accumulate(act, job->weight + (size_t) c * job->n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS, job->n_dot_tiles);
            if (z) {
                mm_ex_accumulate(z, job->up + (size_t) c * job->n_rank_tiles * HTP_MM_HMX_TILE_N_ELMS, job->n_rank_tiles);
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out), "r"(0) : "memory");
            out += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

// --- dit/121: MOSS-Image's activation on the output tiles ---
//
// f(g) = 4 tanh(g/4) sigmoid(g) and T(a) = 25 tanh(a/25) / a, the result f(g) * v * T(|v|). Both are functions of one
// fp16 value, so each is a table of polynomials in 16-bit fixed point, 64 lanes a vector: f over [-16, 16) in 16 quartics
// (Q13), T over [0, 128) in 16 cubics (Q15). Beyond the ranges both have saturated (f to 0 and 4, v T(v) to 25). Chebyshev
// fits; against the exact function 2-5e-4 rms relative, fp16 rounding alone is 2e-4.
// vlut16's nomatch form indexes 16 words with an index's low 4 bits and takes the rest from its register, which names one of
// four banks in a vector: 0 = words 0-15, 1 = words 16-31, 2 and 3 = the same words' high halves. Bank i is the power i.
static const int32_t mm_ex_situ_f[32] __attribute__((aligned(128))) = {
    (int32_t) 0x032916eb, (int32_t) 0xfc4f4d72, (int32_t) 0xfdd06bdb, (int32_t) 0xff187863,
    (int32_t) 0xffa77d2c, (int32_t) 0xffdf7ef5, (int32_t) 0xfff47f9e, (int32_t) 0xfffb7fdc,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x0000ffff, (int32_t) 0xfffefffc,
    (int32_t) 0xfff3ffe4, (int32_t) 0xffb7ff46, (int32_t) 0xff57fc25, (int32_t) 0x0500f791,
    (int32_t) 0xfdf11c19, (int32_t) 0xfff215df, (int32_t) 0x004909a3, (int32_t) 0x002503bf,
    (int32_t) 0x000f0168, (int32_t) 0x00060085, (int32_t) 0x00020031, (int32_t) 0x00010012,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x0000ffff, (int32_t) 0xfffffffc,
    (int32_t) 0xfffcffe5, (int32_t) 0xffeeff57, (int32_t) 0x0021fd39, (int32_t) 0x018e01fb
};
static const int32_t mm_ex_situ_f4[32] __attribute__((aligned(128))) = {
    (int32_t) 0x0000fff9, (int32_t) 0x00000029, (int32_t) 0x0000fffc, (int32_t) 0x0000fffc,
    (int32_t) 0x0000fffe, (int32_t) 0x0000ffff, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x0000ffff, (int32_t) 0x0000fffe, (int32_t) 0x0000001d, (int32_t) 0x0000ffe8,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000
};
static const int32_t mm_ex_situ_t[32] __attribute__((aligned(128))) = {
    (int32_t) 0xfefc7eeb, (int32_t) 0xff657700, (int32_t) 0xffdd6a3f, (int32_t) 0x00265c4b,
    (int32_t) 0x00404f71, (int32_t) 0x0040448c, (int32_t) 0x00373ba6, (int32_t) 0x002c3476,
    (int32_t) 0x00222ea7, (int32_t) 0x001a29ea, (int32_t) 0x00152601, (int32_t) 0x001022bd,
    (int32_t) 0x000d1ffb, (int32_t) 0x000a1d9f, (int32_t) 0x00081b95, (int32_t) 0x000719ce,
    (int32_t) 0x000bfddc, (int32_t) 0x0016fa81, (int32_t) 0x0011f910, (int32_t) 0x0008f92d,
    (int32_t) 0x0002fa09, (int32_t) 0xfffffb11, (int32_t) 0xfffefc02, (int32_t) 0xfffefcc7,
    (int32_t) 0xfffffd63, (int32_t) 0xfffffddb, (int32_t) 0xfffffe38, (int32_t) 0xfffffe81,
    (int32_t) 0x0000feba, (int32_t) 0x0000fee8, (int32_t) 0x0000ff0d, (int32_t) 0x0000ff2b
};

// round(v * scale) to int16, |v * scale| <= 32752 (as hvx_vec_i16_from_hf_rnd_sat, with the scale in the same product)
static inline HVX_Vector mm_ex_hf_to_fixed(HVX_Vector v, HVX_Vector scale) {
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, scale);
    const HVX_Vector v192K = Q6_V_vsplat_R(0x48400000);
    const HVX_Vector a = Q6_Vw_vasl_VwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), v192K)), 10);
    const HVX_Vector b = Q6_Vw_vasl_VwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), v192K)), 10);
    return Q6_Vh_vround_VwVw_sat(b, a);
}

static inline HVX_Vector mm_ex_horner(HVX_Vector r, HVX_Vector t, HVX_Vector c) {
    return Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, t), c);
}

// 64 values and gates in fp16, interleaved row pairs as the HMX writes them -> the pair of f32 rows
static inline HVX_VectorPair mm_ex_situ_64hf(HVX_Vector v, HVX_Vector g) {
    const HVX_Vector glim = Q6_Vh_vsplat_R(0x4bff);  // 15.992
    const HVX_Vector vlim = Q6_Vh_vsplat_R(0x57ff);  // 127.94
    g = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(g, glim), hvx_vec_neg_f16(glim));
    v = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(v, vlim), hvx_vec_neg_f16(vlim));

    // the segment is x's top 4 bits (a negative one lands in 8-15, as the table has them), t its place in it in [-1, 1)
    #define MM_EX_COEF(i, table, bank) Q6_V_lo_W(Q6_Wh_vlut16_VbVhR_nomatch((i), (table), (bank)))
    const HVX_Vector x  = mm_ex_hf_to_fixed(g, Q6_Vh_vsplat_R(0x6800));  // 2048
    const HVX_Vector xi = Q6_Vh_vasr_VhR(x, 12);
    const HVX_Vector xt = Q6_Vh_vasl_VhR(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(4095)), Q6_Vh_vsplat_R(2048)), 4);
    const HVX_Vector vf = hvx_vmem(mm_ex_situ_f);
    HVX_Vector f = MM_EX_COEF(xi, hvx_vmem(mm_ex_situ_f4), 0);
    f = mm_ex_horner(f, xt, MM_EX_COEF(xi, vf, 3));
    f = mm_ex_horner(f, xt, MM_EX_COEF(xi, vf, 2));
    f = mm_ex_horner(f, xt, MM_EX_COEF(xi, vf, 1));
    f = mm_ex_horner(f, xt, MM_EX_COEF(xi, vf, 0));

    const HVX_Vector y  = mm_ex_hf_to_fixed(hvx_vec_abs_f16(v), Q6_Vh_vsplat_R(0x5c00));  // 256
    const HVX_Vector yi = Q6_Vh_vasr_VhR(y, 11);
    const HVX_Vector yt = Q6_Vh_vasl_VhR(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(y, Q6_Vh_vsplat_R(2047)), Q6_Vh_vsplat_R(1024)), 5);
    const HVX_Vector vt = hvx_vmem(mm_ex_situ_t);
    HVX_Vector t = MM_EX_COEF(yi, vt, 3);
    t = mm_ex_horner(t, yt, MM_EX_COEF(yi, vt, 2));
    t = mm_ex_horner(t, yt, MM_EX_COEF(yi, vt, 1));
    t = mm_ex_horner(t, yt, MM_EX_COEF(yi, vt, 0));
    #undef MM_EX_COEF

    const HVX_Vector ft = Q6_Vh_vmpy_VhVh_s1_rnd_sat(f, t);  // Q13
    const HVX_Vector fh = Q6_Vhf_equals_Vh(ft);
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, fh);
    const HVX_Vector     q = hvx_vec_splat_f32(1.0f / 8192.0f);
    return Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), q),
                            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)), q));
}

// --- dit/129: GELU on the output tiles, the quick form this backend's GELU op computes ---
//
// x s(x), s(x) = sigmoid(1.702 x) as 16 cubics over [-8, 8) in Q15 (its ends are 0 and 1), laid out as mm_ex_situ_f: within about
// one fp16 rounding. Not ggml's tanh form, 1.0 % rms away: with that one the same seed gave another picture (Anima, 16 dB).
static const int32_t mm_ex_gelu_s[32] __attribute__((aligned(128))) = {
    (int32_t) 0xfc6f59a9, (int32_t) 0xfd5176c2, (int32_t) 0xff597e36, (int32_t) 0xffe07fac,
    (int32_t) 0xfffa7ff1, (int32_t) 0xffff7ffd, (int32_t) 0x00007fff, (int32_t) 0x00007fff,
    (int32_t) 0x00000000, (int32_t) 0x00000001, (int32_t) 0x00010003, (int32_t) 0x0006000f,
    (int32_t) 0x00200054, (int32_t) 0x00a701ca, (int32_t) 0x02af093e, (int32_t) 0x03912657,
    (int32_t) 0xff4a16d7, (int32_t) 0x0082074e, (int32_t) 0x002c0180, (int32_t) 0x00090048,
    (int32_t) 0x0002000d, (int32_t) 0x00000002, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000002, (int32_t) 0x0002000d,
    (int32_t) 0x00090048, (int32_t) 0x002c0180, (int32_t) 0x0082074e, (int32_t) 0xff4a16d7
};

// dit/135: ggml's GELU itself, s(x) = (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x^2))) / 2, the one the models are trained with
static const int32_t mm_ex_gelu_tanh_s[32] __attribute__((aligned(128))) = {
    (int32_t) 0xfd55587c, (int32_t) 0xfcf4776d, (int32_t) 0xff3e7f3c, (int32_t) 0xfff27ffb,
    (int32_t) 0x00007fff, (int32_t) 0x00007fff, (int32_t) 0x00007fff, (int32_t) 0x00007fff,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x000e0005, (int32_t) 0x00c200c4, (int32_t) 0x030c0893, (int32_t) 0x02ab2784,
    (int32_t) 0xff521684, (int32_t) 0x00660850, (int32_t) 0x00400120, (int32_t) 0x0008000c,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000, (int32_t) 0x00000000,
    (int32_t) 0x0008000c, (int32_t) 0x00400120, (int32_t) 0x00660850, (int32_t) 0xff521684
};

static inline HVX_VectorPair mm_ex_gelu_64hf(HVX_Vector v, const int32_t * table) {
    const HVX_Vector lim = Q6_Vh_vsplat_R(0x47ff);  // 7.996
    const HVX_Vector x   = mm_ex_hf_to_fixed(Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(v, lim), hvx_vec_neg_f16(lim)), Q6_Vh_vsplat_R(0x6c00));  // 4096
    const HVX_Vector xi  = Q6_Vh_vasr_VhR(x, 12);
    const HVX_Vector xt  = Q6_Vh_vasl_VhR(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(4095)), Q6_Vh_vsplat_R(2048)), 4);
    const HVX_Vector vs  = hvx_vmem(table);
    #define MM_EX_COEF(bank) Q6_V_lo_W(Q6_Wh_vlut16_VbVhR_nomatch(xi, vs, (bank)))
    HVX_Vector s = MM_EX_COEF(3);
    s = mm_ex_horner(s, xt, MM_EX_COEF(2));
    s = mm_ex_horner(s, xt, MM_EX_COEF(1));
    s = mm_ex_horner(s, xt, MM_EX_COEF(0));
    #undef MM_EX_COEF
    const HVX_Vector sh = Q6_Vhf_equals_Vh(s);
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, sh);
    const HVX_Vector     q = hvx_vec_splat_f32(1.0f / 32768.0f);
    return Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), q),
                            hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)), q));
}

typedef struct {
    struct htp_thread_trace * traces;
    const __fp16 *            tiles;        // [row tiles][value tiles, then gate tiles]
    float *                   dst;
    uint32_t                  dst_stride;
    uint32_t                  n_rows;
    uint32_t                  n_col_tiles;  // of one half
    const int32_t *           gelu;         // dit/129: one part, GELU of it by this table; or NULL
    bool                      swiglu;       // dit/154: value x gate x sigmoid(gate)
    int32_t                   out_scale;    // dit/173: and x this, the fp16 bits of a power of two
} mm_ex_situ_state_t;

// dit/154: 64 values and gates as mm_ex_situ_64hf takes them -> value x silu(gate), each f32 step the one GLU_SWIGLU takes on the
// rows the plain matmuls wrote, so the result is the same bit for bit.
// dit/173: the values are widened times a power of two, so a SCALE after the op is in the result, exactly and for nothing.
static inline HVX_VectorPair mm_ex_swiglu_64hf(HVX_Vector v, HVX_Vector g, int32_t out_scale) {
    const HVX_Vector     one = Q6_Vh_vsplat_R(0x3C00), mul = Q6_Vh_vsplat_R(out_scale);
    const HVX_Vector     one_sf = hvx_vec_splat_f32(1.0f), lim = hvx_vec_splat_f32(87.0f), neg = hvx_vec_splat_f32(-87.0f);
    const HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(v, mul), gp = Q6_Wqf32_vmpy_VhfVhf(g, one);
    const HVX_Vector     v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp)), v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
    const HVX_Vector     g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(gp)), g1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(gp));
    const HVX_Vector     s0 = hvx_vec_fast_sigmoid_f32_guard(g0, one_sf, lim, neg), s1 = hvx_vec_fast_sigmoid_f32_guard(g1, one_sf, lim, neg);
    return Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, s1), v1), hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, s0), v0));
}

static void mm_ex_situ_worker(unsigned int n, unsigned int i, void * data) {
    const mm_ex_situ_state_t * st = (const mm_ex_situ_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];
    const uint32_t n_pairs = (st->n_rows + 1) / 2;
    const uint32_t first   = (uint32_t) ((uint64_t) n_pairs * i / n);
    const uint32_t last    = (uint32_t) ((uint64_t) n_pairs * (i + 1) / n);
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
    for (uint32_t p = first; p < last; ++p) {
        const __fp16 * row  = st->tiles + (size_t) (p / 16) * (st->gelu ? 1 : 2) * st->n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;
        const uint32_t v    = p % 16;
        float *        out0 = st->dst + (size_t) (2 * p) * st->dst_stride;
        float *        out1 = 2 * p + 1 < st->n_rows ? out0 + st->dst_stride : NULL;
        for (uint32_t c = 0; c < st->n_col_tiles; ++c) {
            const HVX_Vector * val  = (const HVX_Vector *) (row + (size_t) c * HTP_MM_HMX_TILE_N_ELMS);
            const HVX_Vector * gate = (const HVX_Vector *) (row + (size_t) (st->n_col_tiles + c) * HTP_MM_HMX_TILE_N_ELMS);
            const HVX_VectorPair r  = st->gelu   ? mm_ex_gelu_64hf(val[v], st->gelu) :
                                      st->swiglu ? mm_ex_swiglu_64hf(val[v], gate[v], st->out_scale) :
                                                   mm_ex_situ_64hf(val[v], gate[v]);
            hvx_vmemu(out0 + c * 32) = Q6_V_lo_W(r);
            if (out1) {
                hvx_vmemu(out1 + c * 32) = Q6_V_hi_W(r);
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
}

// --- dit/122: an attention projection's output, written as heads ---
//
// The plain op wrote q, k and v as f32 [N x tokens] rows; QKNORM_ROPE then read q and k back and wrote [head][token], and a
// cast read k and v again for flash attention's f16. Here each output tile group goes to its head's plane once, normed and
// rotated on the way for q and k with QKNORM_ROPE's own arithmetic.
typedef struct {
    struct htp_thread_trace * traces;
    const __fp16 *            tiles;        // [row tiles][column tiles]
    uint8_t *                 dst;          // the chunk's first head, the batch's first token
    size_t                    row_stride;   // dst bytes from a token to the next
    size_t                    head_stride;  // and from a head to the next
    bool                      f16;
    const float *             norm;         // or NULL
    const float *             theta;        // [tokens][2 x head_dim], at the batch's first token
    bool                      pairs;        // dit/161: the rope turns neighbours (2j, 2j + 1), not (j, j + d/2)
    float                     eps;
    uint32_t                  head_dim;
    uint32_t                  n_heads;
    uint32_t                  n_rows;
} mm_ex_heads_state_t;

// dit/125: the norm and the rope of BLOCK tokens of one head at a time, so that no row waits out another's latencies, with the
// thetas dealt from their [cos, -sin, sin, cos] in the same pass (a scalar loop did it again for every head). The same
// operations in the same order for each row as hvx_fast_rms_norm_mul_f32 and qknorm_rope_apply_split_half.
enum { MM_EX_HEADS_BLOCK = 4 };

static inline __attribute__((always_inline)) void mm_ex_norm_rope_rows(uint8_t * const * out, const HVX_Vector (*x)[8], const float * weight,
                                                                       const float * const * theta, uint32_t d, HVX_Vector v_inv_d,
                                                                       HVX_Vector v_eps, bool f16, bool pairs) {
    const uint32_t nv = d / 32, nh = nv / 2;
    HVX_Vector scale[MM_EX_HEADS_BLOCK];
    #pragma unroll
    for (uint32_t s = 0; s < MM_EX_HEADS_BLOCK; ++s) {
        scale[s] = Q6_V_vzero();
    }
    for (uint32_t c = 0; c < nv; ++c) {
        #pragma unroll
        for (uint32_t s = 0; s < MM_EX_HEADS_BLOCK; ++s) {
            scale[s] = Q6_Vqf32_vadd_Vqf32Vqf32(scale[s], Q6_Vqf32_vmpy_VsfVsf(x[s][c], x[s][c]));
        }
    }
    #pragma unroll
    for (uint32_t s = 0; s < MM_EX_HEADS_BLOCK; ++s) {
        const HVX_Vector sum  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(scale[s]));
        const HVX_Vector mean = Q6_Vqf32_vmpy_VsfVsf(sum, v_inv_d);
        scale[s] = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(mean, v_eps)));
    }
    for (uint32_t c = 0; c < nh; ++c) {
        // dit/161: neighbours (2j, 2j + 1) are dealt into evens and odds, where the split halves are so already
        HVX_Vector w0 = hvx_vmemu(weight + (pairs ? 2 * c : c) * 32);
        HVX_Vector w1 = hvx_vmemu(weight + (pairs ? 2 * c + 1 : nh + c) * 32);
        if (pairs) {
            const HVX_VectorPair wp = Q6_W_vdeal_VVR(w1, w0, -4);
            w0 = Q6_V_lo_W(wp);
            w1 = Q6_V_hi_W(wp);
        }
        #pragma unroll
        for (uint32_t s = 0; s < MM_EX_HEADS_BLOCK; ++s) {
            const float *        t       = theta[s] + c * 128;
            const HVX_Vector     t0      = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vmemu(t + 32), hvx_vmemu(t), -4));
            const HVX_Vector     t1      = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vmemu(t + 96), hvx_vmemu(t + 64), -4));
            const HVX_VectorPair cos_sin = Q6_W_vdeal_VVR(t1, t0, -4);

            HVX_Vector r0 = x[s][pairs ? 2 * c : c], r1 = x[s][pairs ? 2 * c + 1 : nh + c];
            if (pairs) {
                const HVX_VectorPair xp = Q6_W_vdeal_VVR(r1, r0, -4);
                r0 = Q6_V_lo_W(xp);
                r1 = Q6_V_hi_W(xp);
            }
            const HVX_Vector xe = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, scale[s])), w0));
            const HVX_Vector xo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, scale[s])), w1));

            const HVX_Vector x0_c = Q6_Vqf32_vmpy_VsfVsf(xe, Q6_V_lo_W(cos_sin));
            const HVX_Vector x0_s = Q6_Vqf32_vmpy_VsfVsf(xe, Q6_V_hi_W(cos_sin));
            const HVX_Vector x1_c = Q6_Vqf32_vmpy_VsfVsf(xo, Q6_V_lo_W(cos_sin));
            const HVX_Vector x1_s = Q6_Vqf32_vmpy_VsfVsf(xo, Q6_V_hi_W(cos_sin));
            const HVX_Vector even = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(x0_c, x1_s));
            const HVX_Vector odd  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(x0_s, x1_c));
            const HVX_VectorPair p = Q6_W_vshuff_VVR(odd, even, -4);
            if (out[s] && f16) {
                hvx_vmemu(out[s] + c * 128) = hvx_vec_f32_to_f16(Q6_V_lo_W(p), Q6_V_hi_W(p));
            } else if (out[s]) {
                hvx_vmemu(out[s] + c * 256)       = Q6_V_lo_W(p);
                hvx_vmemu(out[s] + c * 256 + 128) = Q6_V_hi_W(p);
            }
        }
    }
}

static void mm_ex_heads_worker(unsigned int n, unsigned int i, void * data) {
    const mm_ex_heads_state_t * st = (const mm_ex_heads_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];
    enum { BLOCK = MM_EX_HEADS_BLOCK };  // tokens a head at a time, as QKNORM_ROPE
    HVX_Vector rows[BLOCK][8];
    const HVX_Vector v_inv_d = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) st->head_dim));
    const HVX_Vector v_eps   = hvx_vec_splat_f32(st->eps);

    const uint32_t d        = st->head_dim;
    const uint32_t tiles_h  = d / 32;
    const uint32_t n_blocks = hmx_ceil_div(st->n_rows, BLOCK);
    const uint32_t first    = (uint32_t) ((uint64_t) n_blocks * i / n);
    const uint32_t last     = (uint32_t) ((uint64_t) n_blocks * (i + 1) / n);
    const HVX_Vector one    = hvx_vec_splat_f16(1.0);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
    for (uint32_t b = first; b < last; ++b) {
        const uint32_t r0 = b * BLOCK;
        const uint32_t r1 = hex_smin(r0 + BLOCK, st->n_rows);
        if (st->norm) {
            hex_l2fetch(st->theta + (size_t) r1 * 2 * d, 2 * d * sizeof(float), 2 * d * sizeof(float), b + 1 < last ? BLOCK : 0);
        }
        const __fp16 * tile_row = st->tiles + (size_t) (r0 / 32) * st->n_heads * tiles_h * HTP_MM_HMX_TILE_N_ELMS;
        for (uint32_t h = 0; h < st->n_heads; ++h) {
            const __fp16 * ht = tile_row + (size_t) h * tiles_h * HTP_MM_HMX_TILE_N_ELMS;
            if (st->norm) {
                uint8_t *     out[BLOCK];
                const float * th[BLOCK];
                for (uint32_t s = 0; s < BLOCK; ++s) {  // a short block's rows are the tile's padding: made, not stored
                    out[s] = r0 + s < r1 ? st->dst + (size_t) h * st->head_stride + (size_t) (r0 + s) * st->row_stride : NULL;
                    th[s]  = st->theta + (size_t) (r0 + s < r1 ? r0 + s : r0) * 2 * d;
                }
                for (uint32_t c = 0; c < tiles_h; ++c) {
                    const HVX_Vector * t = (const HVX_Vector *) (ht + (size_t) c * HTP_MM_HMX_TILE_N_ELMS) + (r0 % 32) / 2;
                    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(t[0], one), q = Q6_Wqf32_vmpy_VhfVhf(t[1], one);
                    rows[0][c] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
                    rows[1][c] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
                    rows[2][c] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(q));
                    rows[3][c] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(q));
                }
                mm_ex_norm_rope_rows(out, (const HVX_Vector(*)[8]) rows, st->norm, th, d, v_inv_d, v_eps, st->f16, st->pairs);
                continue;
            }
            for (uint32_t r = r0; r < r1; r += 2) {
                const uint32_t v    = (r % 32) / 2;
                uint8_t *      out0 = st->dst + (size_t) h * st->head_stride + (size_t) r * st->row_stride;
                uint8_t *      out1 = r + 1 < r1 ? out0 + st->row_stride : NULL;
                if (st->f16) {
                    for (uint32_t c = 0; c < tiles_h; c += 2) {
                        const HVX_Vector a = ((const HVX_Vector *) (ht + (size_t) c * HTP_MM_HMX_TILE_N_ELMS))[v];
                        const HVX_Vector e = ((const HVX_Vector *) (ht + (size_t) (c + 1) * HTP_MM_HMX_TILE_N_ELMS))[v];
                        const HVX_VectorPair p = Q6_W_vdeal_VVR(e, a, -2);
                        hvx_vmemu(out0 + c * 64) = Q6_V_lo_W(p);
                        if (out1) {
                            hvx_vmemu(out1 + c * 64) = Q6_V_hi_W(p);
                        }
                    }
                    continue;
                }
                for (uint32_t c = 0; c < tiles_h; ++c) {
                    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) (ht + (size_t) c * HTP_MM_HMX_TILE_N_ELMS))[v], one);
                    hvx_vmemu(out0 + c * 128) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
                    if (out1) {
                        hvx_vmemu(out1 + c * 128) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
                    }
                }
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, first);
}

// --- dit/136: the base product on the INT8 HMX ---

typedef struct {
    hmx_mm_ex_job_t lora;       // z * up^T alone, into the output tiles
    bool            has_lora;
    uint8_t *       planes;
    const uint8_t * act;
    const uint8_t * wt;
    const uint8_t * wt_bias;
    uint32_t        n_rows;
    uint32_t        n_cols;
    uint32_t        k;
} mm_ex_i8_job_t;

static void hmx_mm_ex_i8_worker_fn(void * data) {
    mm_ex_i8_job_t * job = (mm_ex_i8_job_t *) data;
    if (job->has_lora) {
        hmx_mm_ex_worker_fn(&job->lora);
    }
    nm_w8a8_ex_hmx(job->planes, job->act, job->wt, job->wt_bias, job->n_rows, job->n_cols, job->k);
}

typedef struct {
    uint8_t             rescale[NM_W8A8_RESCALE_JOB_BYTES] __attribute__((aligned(128)));
    uint32_t            n_up;
    mm_ex_tiles_state_t up[HTP_MM_EX_MAX_LORA * 2];
} mm_ex_i8_prepare_state_t;

static void mm_ex_i8_prepare_worker(unsigned int n, unsigned int i, void * data) {
    mm_ex_i8_prepare_state_t * st = (mm_ex_i8_prepare_state_t *) data;
    nm_w8a8_ex_rescale_part(i, st->rescale);
    for (uint32_t u = 0; u < st->n_up; ++u) {
        mm_ex_tiles_worker(n, i, &st->up[u]);
    }
}

// dit/137: a LoRA's down factor as q8_0 tiles, the repacked weight's layout (byte cp * 64 + 2 * row + {0, 1} holds row's inputs
// 2cp, 2cp + 1; 32 fp16 scales at +1024). The scales are kept 1024 times larger, so that a small factor's are no fp16 subnormals.
#define MM_EX_Q8_GAIN 1024.0f

typedef struct {
    struct htp_thread_trace * traces;
    uint8_t *       dst;          // [col tiles][k tiles]
    const uint8_t * src;          // the first row
    size_t          row_stride;
    bool            f16;
    uint32_t        rows;
    uint32_t        n_k_tiles;
} mm_ex_q8_state_t;

static void mm_ex_q8_tiles_worker(unsigned int n, unsigned int i, void * data) {
    const mm_ex_q8_state_t * st = (const mm_ex_q8_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];
    enum { GROUP = 8 };  // K tiles converted per L2 prefetch, as mm_ex_tiles_worker
    const uint32_t n_groups = hmx_ceil_div(st->n_k_tiles, GROUP);
    const uint32_t n_units  = hmx_ceil_div(st->rows, 32) * n_groups;
    const uint32_t first    = (uint32_t) ((uint64_t) n_units * i / n), last = (uint32_t) ((uint64_t) n_units * (i + 1) / n);
    const size_t   es       = st->f16 ? sizeof(__fp16) : sizeof(float);
    const HVX_Vector magic  = hvx_vec_splat_f32(12582912.0f);  // 1.5 x 2^23: x + magic rounds x
    HVX_Vector x[32], amax[32];

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, i);
    for (uint32_t u = first; u < last; ++u) {
        for (uint32_t a = (u == first) ? 0 : 1; a < 2; ++a) {  // this unit's rows, then always the next one's
            if (u + a >= last) break;
            const uint32_t ct = (u + a) / n_groups, g = (u + a) % n_groups;
            hex_l2fetch(st->src + (size_t) ct * 32 * st->row_stride + (size_t) g * GROUP * 32 * es,
                        (uint32_t) (hex_smin(st->n_k_tiles - g * GROUP, GROUP) * 32u * es), (uint32_t) st->row_stride, hex_smin(st->rows - ct * 32, 32u));
        }
        const uint32_t  ct   = u / n_groups;
        const uint32_t  kt0  = (u % n_groups) * GROUP, kt1 = hex_smin(kt0 + GROUP, st->n_k_tiles);
        const uint32_t  rows = hex_smin(st->rows - ct * 32, 32u);
        const uint8_t * src  = st->src + (size_t) ct * 32 * st->row_stride;
        for (uint32_t kt = kt0; kt < kt1; ++kt) {
            uint8_t * tile = st->dst + ((size_t) ct * st->n_k_tiles + kt) * htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0);
            __fp16    sc[64] __attribute__((aligned(128)));  // one vector store to VTCM, not 32 scalar ones
            // the rows' largest magnitudes first, all of them, so that no scalar load waits for the vector store before it
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t * p = src + (size_t) r * st->row_stride + (size_t) kt * 32 * es;
                x[r]         = st->f16 ? Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(p))) : hvx_vmemu(p);
                HVX_Vector m = Q6_V_vand_VV(x[r], Q6_V_vsplat_R(0x7fffffff));  // magnitudes order as integers
                for (int d = 64; d >= 4; d >>= 1) {
                    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, d));
                }
                amax[r] = m;
            }
            for (uint32_t r = 0; r < 32; ++r) {
                const __fp16 h = r < rows ? (__fp16) (*(const float *) &amax[r] * (MM_EX_Q8_GAIN / 127.0f)) : (__fp16) 0.0f;
                sc[r] = h;
                sc[r + 32] = 0.0f;
                if (!(h > 0.0f)) {  // zeros, or nothing an fp16 scale can hold
                    x[r] = Q6_V_vzero();
                    continue;
                }
                const HVX_Vector y = Q6_Vqf32_vmpy_VsfVsf(x[r], hvx_vec_splat_f32(MM_EX_Q8_GAIN / (float) h));
                const HVX_Vector w = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(y, magic)), magic);
                x[r] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(w, Q6_V_vsplat_R(-127)), Q6_V_vsplat_R(127));
            }
            // halfword (row, cp) sits at 16 row + cp and goes to 32 cp + row: the index's 9 bits turned by 4, a deal a bit
            HVX_Vector t[8];
            for (int v = 0; v < 8; ++v) {
                t[v] = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(x[4 * v + 3], x[4 * v + 2]), Q6_Vh_vpacke_VwVw(x[4 * v + 1], x[4 * v]));
            }
            for (int b = 0; b < 4; ++b) {
                HVX_Vector d[8];
                for (int v = 0; v < 4; ++v) {
                    const HVX_VectorPair pr = Q6_W_vdeal_VVR(t[2 * v + 1], t[2 * v], -2);
                    d[v]     = Q6_V_lo_W(pr);
                    d[v + 4] = Q6_V_hi_W(pr);
                }
                memcpy(t, d, sizeof(t));
            }
            for (int v = 0; v < 8; ++v) {
                ((HVX_Vector *) tile)[v] = t[v];
            }
            *(HVX_Vector *) (tile + 1024) = *(const HVX_Vector *) sc;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, i);
}

// dit/138: a block between VTCM and DDR, with the HVX: what the DMA would read may still be in the cache
typedef struct {
    uint8_t *       dst;
    const uint8_t * src;
    size_t          bytes;  // a multiple of 128
} mm_ex_copy_state_t;

static void mm_ex_copy_worker(unsigned int n, unsigned int i, void * data) {
    const mm_ex_copy_state_t * st = (const mm_ex_copy_state_t *) data;
    enum { BLOCK = 8192 };
    const size_t n_blocks = (st->bytes + BLOCK - 1) / BLOCK;
    const size_t first = n_blocks * i / n, last = n_blocks * (i + 1) / n;
    for (size_t b = first; b < last; ++b) {
        if (b + 1 < last) {
            hex_l2fetch(st->src + (b + 1) * BLOCK, 128, 128, BLOCK / 128);
        }
        const HVX_Vector * src = (const HVX_Vector *) (st->src + b * BLOCK);
        HVX_Vector *       dst = (HVX_Vector *) (st->dst + b * BLOCK);
        const size_t       nv  = hex_smin((size_t) BLOCK, st->bytes - b * BLOCK) / 128;
        for (size_t v = 0; v < nv; ++v) {
            dst[v] = src[v];
        }
    }
}

static void mm_ex_i8_rescale_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    nm_w8a8_ex_rescale_part(i, data);
}

static void mm_ex_i8_to_tiles_worker(unsigned int n, unsigned int i, void * data) {
    nm_w8a8_ex_to_tiles(n, i, (const struct nm_w8a8_tiles_job *) data);
}

static int hmx_mm_ex_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context *      ctx    = octx->ctx;
    const struct htp_tensor * weight = octx->src[0];
    const struct htp_tensor * x      = octx->src[1];
    const int32_t             act    = octx->op_params[4];  // enum ggml_mul_mat_ex_act
    const bool                qknorm = act == 3 || act == 7;  // 7 (dit/161): with the rope on neighbours
    const bool                heads  = act == 2 || qknorm;
    const struct htp_tensor * bias   = heads ? NULL : octx->src[2];
    const struct htp_tensor * norm   = qknorm ? octx->src[2] : NULL;
    const struct htp_tensor * theta  = qknorm ? octx->src[9] : NULL;
    const struct htp_tensor * dst    = octx->dst;

    const uint32_t k         = weight->ne[0];
    // dit/154: SWIGLU's halves are two weights, the value's and the gate's, where SITU's are the halves of one
    const bool                swiglu = act == 6;
    const struct htp_tensor * weight2 = swiglu ? octx->src[9] : NULL;
    const uint32_t n         = weight->ne[1] * (swiglu ? 2 : 1);
    const uint32_t m         = x->ne[1];
    const int      wtype     = (int) weight->type;
    const int      n_threads = kparams->n_threads;
    const size_t   mc        = (size_t) kparams->m_chunk;
    const size_t   nc        = (size_t) kparams->n_chunk;
    const uint32_t n_lora    = (uint32_t) octx->op_params[0];
    const bool     situ      = act == 1;
    // With the activation a chunk is the same columns of both halves, side by side in every buffer.
    const uint32_t n_parts   = situ || swiglu ? 2 : 1;
    const uint32_t n_part    = n / n_parts;
    const size_t   nc_part   = nc / n_parts;

    if (n_lora > HTP_MM_EX_MAX_LORA || k % 32 != 0 || n % (32 * n_parts) != 0 || mc == 0 || nc == 0 || nc % (32 * n_parts) != 0 ||
        dst->ne[0] != (heads ? dst->ne[0] : n_part) || ((situ || act >= 4) && bias) || act < 0 || act > 7) {
        return -1;
    }
    if (swiglu && (!weight2 || n_lora || weight2->type != weight->type || weight2->ne[0] != k || weight2->ne[1] != n_part ||
                   weight2->nb[1] != weight->nb[1])) {
        return -1;
    }
    const uint32_t head_dim = dst->ne[0];
    if (heads && (head_dim % 64 != 0 || head_dim > 256 || n % head_dim != 0 || nc % head_dim != 0 || dst->ne[1] != m ||
                  dst->ne[2] != n / head_dim || (dst->type != HTP_TYPE_F16 && dst->type != HTP_TYPE_F32) ||
                  (qknorm && (!norm || !theta)))) {
        return -1;
    }
#if __HVX_ARCH__ >= 73
    const bool i8 = kparams->kernel_type == HTP_MM_KERNEL_HMX_W8A8_2D;  // dit/136
#else
    const bool i8 = false;
#endif
    if (i8 && (!htp_mm_w8a8_weight_type(wtype) || k % 64 != 0 || k > 16 * HTP_MM_W8A8_KGROUP || mc % 64 != 0)) {
        return -1;
    }
    // Layla also uploads full F16 matrices in HMX tiles. Those use the same ping-pong lifetime as FP8.
    const bool packed_f16 = wtype == HTP_TYPE_F16 && htp_tensor_is_tiled(weight);
    const tiled_dequant_task_fn_t dequant_task = i8 ? NULL : hmx_get_dequant_worker_fn(wtype, packed_f16);
    if (!i8 && !dequant_task && !packed_f16 && wtype != HTP_TYPE_F8_E4M3) {
        return -1;
    }
    const worker_callback_t dequant_fn = dequant_task ? dequantize_tiled_worker_loop : NULL;

    // dit/128: y = gain c (B + (zs s x D) (U up)), B the base product as the HMX makes it, c its output scale: the weight
    // scale over the base alone, and fp16 range kept, by the choice of zs and U = 1 / (gain zs).
    const bool f8 = wtype == HTP_TYPE_F8_E4M3 && !i8;  // INT8: the weight scale is folded into the columns' scales, gain 1
    float x_scale;
    memcpy(&x_scale, &octx->op_params[6], sizeof(x_scale));
    // (dit/164: plain heads keep it, for Z-Image's V / 128: there fp8's 256 is in the same scale)
    if (x_scale == 0.0f || (f8 && act == 0 && x_scale >= 1.0f / 256.0f)) {
        x_scale = 1.0f;  // fp8: the HMX's output is y / 256 as it is, and a channel's scale times 1/128 would be an fp16 subnormal
    }
    const struct htp_tensor * ws = act == 0 ? octx->src[9] : NULL;
    const uint32_t n_ws = ws ? ws->ne[0] * ws->ne[1] * ws->ne[2] * ws->ne[3] : 0;
    if ((act != 0 && act != 2 && x_scale != 1.0f) || (ws && (ws->type != HTP_TYPE_F32 || (n_ws != 1 && (n_ws != n || !(f8 || i8)))))) {
        return -1;
    }
    // dit/160: with an output step the weights' scales, one value each (SWIGLU has two weights), are the sources after the
    // LoRAs', and the HMX's own output scale takes them with fp8's 256: the step sees the product itself, as from any other type
    float part_ws[2] = { 1.0f, 1.0f };
    for (uint32_t s = 0; act != 0 && octx->op_params[7] != 0 && s < (swiglu ? 2u : 1u); ++s) {
        const struct htp_tensor * t = octx->src[3 + 2 * n_lora + s];
        if (!t || t->type != HTP_TYPE_F32 || t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] != 1 || (!f8 && !i8)) {
            return -1;
        }
        part_ws[s] = *(const float *) t->data;
    }
    if (!swiglu) {
        part_ws[1] = part_ws[0];
    }
    const float * ws_col = n_ws > 1 && !i8 ? (const float *) ws->data : NULL;
    const float   gain   = (f8 ? 256.0f : 1.0f) * (n_ws == 1 && !i8 ? *(const float *) ws->data : 1.0f) * (f8 ? part_ws[0] : 1.0f);
    float out_scale;  // dit/173
    memcpy(&out_scale, &octx->op_params[8], sizeof(out_scale));
    const __fp16 out_scale_hf = out_scale == 0.0f ? (__fp16) 1.0f : (__fp16) out_scale;
    int16_t      out_scale_bits;
    memcpy(&out_scale_bits, &out_scale_hf, sizeof(out_scale_bits));
    const float   zs     = x_scale * (f8 ? 0.0625f : 1.0f);
    const float   up_mul = gain != 0.0f ? 1.0f / (gain * zs) : 0.0f;
    if (gain == 0.0f && n_lora) {
        return -1;  // a zero weight scale would drop the LoRA
    }

    const struct htp_tensor * down[HTP_MM_EX_MAX_LORA];
    const struct htp_tensor * up[HTP_MM_EX_MAX_LORA];
    uint32_t r_off[HTP_MM_EX_MAX_LORA];  // in tiles
    uint32_t n_rank_tiles = 0;
    for (uint32_t l = 0; l < n_lora; ++l) {
        down[l] = octx->src[3 + 2 * l];
        up[l]   = octx->src[4 + 2 * l];
        if (!down[l] || !up[l] || (down[l]->type != HTP_TYPE_F32 && down[l]->type != HTP_TYPE_F16) ||
            (up[l]->type != HTP_TYPE_F32 && up[l]->type != HTP_TYPE_F16)) {
            return -1;
        }
        r_off[l] = n_rank_tiles;
        n_rank_tiles += hmx_ceil_div(down[l]->ne[1], 32);
    }

    struct htp_mm_ex_vtcm_layout L;
    struct htp_mm_ex_i8_layout   I;
    if (i8) {
        htp_mm_ex_i8_layout_build(&I, k, n_rank_tiles * 32, n, mc, nc, (uint32_t) n_threads, (uint32_t) kparams->aligned_tile_size);
        memset(&L, 0, sizeof(L));
        L.off_scales    = I.off_scales;
        L.off_z         = I.off_z;
        L.total_bytes   = I.total_bytes;
        for (int b = 0; b < 2; ++b) {
            L.off_weight[b] = I.off_raw[b];
            L.off_up[b]     = I.off_up[b];
            L.off_dst[b]    = I.off_dst[b];
        }
    } else {
        htp_mm_ex_layout_build(&L, wtype, k, n_rank_tiles * 32, mc, nc, (uint32_t) kparams->n_act_threads, (uint32_t) kparams->aligned_tile_size);
    }
    if (L.total_bytes > ctx->vtcm_size) {
        FARF(ERROR, "hmx-mm-ex: VTCM overflow: %zu of %zu, m %u k %u n %u mc %zu nc %zu", L.total_bytes, (size_t) ctx->vtcm_size, m, k, n, mc, nc);
        return -1;
    }

    // dit/124: the factors' tiles, down then up for each LoRA; without the memory every batch makes its own
    __fp16 * cache_down[HTP_MM_EX_MAX_LORA] = { NULL };
    __fp16 * cache_up[HTP_MM_EX_MAX_LORA]   = { NULL };
    if (n_lora && m > mc) {  // (the INT8 path makes its down tiles anew, in q8_0)
        const size_t need = (size_t) n_rank_tiles * (k / 32 + n / 32) * HTP_MM_HMX_TILE_SIZE;
        if (ctx->lora_tiles_size < need) {
            free(ctx->lora_tiles_base);
            ctx->lora_tiles_base = memalign(128, need);
            ctx->lora_tiles_size = ctx->lora_tiles_base ? need : 0;
        }
        __fp16 * p = (__fp16 *) ctx->lora_tiles_base;
        for (uint32_t l = 0; p && l < n_lora; ++l) {
            const size_t rank_tiles = hmx_ceil_div(down[l]->ne[1], 32);
            cache_down[l] = p;
            cache_up[l]   = p + rank_tiles * (k / 32) * HTP_MM_HMX_TILE_N_ELMS;
            p             = cache_up[l] + rank_tiles * (n / 32) * HTP_MM_HMX_TILE_N_ELMS;
        }
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    uint8_t * const scales = base + L.off_scales;
    __fp16 * const  v_act  = (__fp16 *) (base + L.off_act);
    __fp16 * const  v_z    = (__fp16 *) (base + L.off_z);
    __fp16 * const  v_down = (__fp16 *) (base + L.off_down);

    const __fp16 x_scale_hf = (__fp16) x_scale;
    uint16_t     x_scale_bits;
    memcpy(&x_scale_bits, &x_scale_hf, sizeof(x_scale_bits));
    hmx_init_column_scales(scales, Q6_V_vsplat_R(x_scale_bits));  // the word's upper half is the HMX's bias: 0
    for (uint32_t l = 0; l < n_lora; ++l) {
        float s;
        memcpy(&s, &octx->op_params[1 + l], sizeof(s));
        const __fp16 h = (__fp16) (s * zs);
        uint16_t bits;
        memcpy(&bits, &h, sizeof(bits));
        hmx_init_column_scales(scales + (size_t) (1 + l) * HTP_MM_HMX_SCALE_BLOCK_SIZE, Q6_V_vsplat_R(bits));
    }

    const bool     fwht        = i8 && (kparams->n_prefetch & HTP_MM_W8A8_FLAG_FWHT) != 0;
    const bool     step_ws     = act != 0 && octx->op_params[7] != 0;  // dit/160
    float * const  i8_wscale   = i8 && (n_ws || step_ws) ? (float *) (base + I.off_wscale) : NULL;
    for (uint32_t c = 0; i8_wscale && c < (n_ws > 1 ? n : 32u); ++c) {
        i8_wscale[c] = step_ws ? part_ws[0] : ((const float *) ws->data)[n_ws > 1 ? c : 0];
    }

    const bool     is_quant    = wtype != HTP_TYPE_F16;
    const uint32_t n_k_tiles   = k / 32;
    const size_t   row_stride  = htp_tensor_get_row_size(wtype, k);
    const uint32_t dma_dst     = is_quant ? (uint32_t) kparams->aligned_tile_size : (uint32_t) row_stride;
    const uint32_t dma_src     = is_quant ? (uint32_t) kparams->tile_size : weight->nb[1];
    const uint32_t dma_width   = is_quant ? (uint32_t) kparams->tile_size : (uint32_t) row_stride;
    const uint32_t x_stride    = x->nb[1] / sizeof(float);
    const uint32_t dst_stride  = dst->nb[1] / sizeof(float);
    const float *  bias_data   = bias ? (const float *) bias->data : NULL;
    const uint32_t n_chunks    = (uint32_t) ((n_part + nc_part - 1) / nc_part);
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const dma_addr_t part_data[2] = {
        weight->data,
        swiglu ? weight2->data : weight->data + (size_t) n_part * weight->nb[1],
    };

    // dit/166: kept INT8 tiles, the parts' column tiles one after the other in a chunk as their raw ones are
    const int      keep      = i8 ? octx->op_params[HTP_MM_W8A8_KEEP_MODE] : 0;
    const size_t   tail_row  = htp_mm_w8a8_keep_tail_bytes(k);
    const size_t   scales_sz = nc / 32 * ((k + HTP_MM_W8A8_KGROUP - 1) / HTP_MM_W8A8_KGROUP) * HTP_MM_W8A8_KEEP_SCALES;
    const dma_addr_t part_tail[2] = {
        part_data[0] + (size_t) (uint32_t) octx->op_params[HTP_MM_W8A8_KEEP_TAIL] * 128,
        swiglu ? part_data[1] + (size_t) (uint32_t) octx->op_params[HTP_MM_W8A8_KEEP_TAIL + 1] * 128
               : part_data[0] + (size_t) (uint32_t) octx->op_params[HTP_MM_W8A8_KEEP_TAIL] * 128 + (n_part / 32) * tail_row,
    };
    if (keep && wtype != HTP_TYPE_F8_E4M3) {
        return -1;
    }
    // Fetched, a chunk's scales wait where the raw tiles were, in two places by turns: chunk i + 2 is under way while chunk i's output reads its own
    #define MM_EX_I8_SCALES(i, fetch) ((fetch) ? base + I.off_raw[(i) & 1] + (((i) >> 1) & 1) * scales_sz : base + I.off_wt[(i) & 1] + I.wt_scales_offset)
    #define MM_EX_KEEP(i, st, n)                                                                                          \
        for (uint32_t s_ = 0; s_ < n_parts; ++s_) {                                                                       \
            const uint32_t ct_ = MM_EX_COLS(i) / 32;                                                                      \
            (n) += nm_w8a8_keep_push(ctx, st, base + I.off_wt[(i) & 1], I.wt_bias_offset, MM_EX_I8_SCALES(i, !(st)),      \
                                     part_data[s_] + (size_t) (i) * nc_part * k,                              \
                                     part_tail[s_] + (size_t) (i) * (nc_part / 32) * tail_row, s_ * ct_, ct_, ct_ * n_parts, k); \
        }

    // chunk i's columns in one part, and its weight rows: part by part into buf
    #define MM_EX_COLS(i) hex_smin((size_t) n_part - (size_t) (i) * nc_part, nc_part)
    #define MM_EX_PUSH_WEIGHT(i, buf)                                                                                     \
        for (uint32_t s_ = 0; s_ < n_parts; ++s_) {                                                                       \
            const size_t cols_ = MM_EX_COLS(i);                                                                           \
            const size_t rows_ = is_quant ? (cols_ / 32) * n_k_tiles : cols_;                                             \
            dma_queue_push(ctx->dma[0],                                                                                   \
                           dma_make_data((uint8_t *) (buf) + s_ * rows_ * dma_dst,                                         \
                                        part_data[s_] + (size_t) (i) * nc_part * weight->nb[1]),                       \
                           dma_dst, dma_src, dma_width, rows_);                                                           \
        }

    for (size_t mr = 0; mr < m; mr += mc) {
        const uint32_t n_rows      = (uint32_t) hex_smin((size_t) m - mr, mc);
        const uint32_t n_row_tiles = hmx_ceil_div(n_rows, 32);

        // 1. this batch's activation tiles
        struct activation_transfer_params act_params = {
            .ctx = ctx,
            .dst = v_act,
            .act_dma_addr = x->data + mr * x_stride * sizeof(float),
            .act_elem_size = sizeof(float),
            .n_rows = (int) n_rows,
            .k_block = (int) k,
            .k_stride = (int) x_stride,
            .n_threads = kparams->n_act_threads,
            .act_threads_div = &kparams->div_n_act_threads,
            .k_div = &kparams->div_ne00_padded,
            .k_valid = (int) k,
            .vtcm_f32_act = (float *) (base + L.off_act_f32),
            .vtcm_f32_act_bytes = L.act_f32_bytes,
        };
        if (i8) {
            nm_w8a8_ex_quantize(ctx, n_threads, (const float *) (uintptr_t) act_params.act_dma_addr, x_stride, n_rows, k, base + I.off_act, (float *) (base + I.off_act_scales),
                                base + I.off_act_f32, I.act_f32_per_thread, I.act_f32_slots, fwht);
        }
        else {
            transfer_activation_chunk_threaded(&act_params);
        }

        // 2. z = scale * x * down^T, the down tiles in as many columns as fit where the weights go afterwards
        for (uint32_t l = 0; i8 && l < n_lora; ++l) {  // dit/137: from the quantized activations
            const uint32_t rank = down[l]->ne[1];
            uint32_t at_once = hex_align_up(rank, 32);
            size_t   wt_off, bias_off, scales_off, planes_off;
            while (at_once > 32 && htp_mm_ex_i8_down_bytes(k, hex_align_up(mc, 64), at_once, &wt_off, &bias_off, &scales_off, &planes_off) > I.down_bytes) {
                at_once -= 32;
            }
            (void) htp_mm_ex_i8_down_bytes(k, hex_align_up(mc, 64), at_once, &wt_off, &bias_off, &scales_off, &planes_off);
            uint8_t * const raw = base + I.off_down, * const wt = raw + wt_off, * const planes = raw + planes_off;
            float s;
            memcpy(&s, &octx->op_params[1 + l], sizeof(s));
            float z_scale[32] __attribute__((aligned(128)));
            for (int c = 0; c < 32; ++c) {
                z_scale[c] = s * zs / MM_EX_Q8_GAIN;
            }
            // dit/138: the first batch of rows keeps the s8 tiles with their banks and scales, the others take them back: making them
            // in each of ffn_down's batches cost more than the INT8 product saved
            const size_t wt_bytes = planes_off - wt_off;
            uint8_t * keep = (uint8_t *) cache_down[l];
            if (keep && wt_bytes * hmx_ceil_div(rank, at_once) > (size_t) hmx_ceil_div(rank, 32) * n_k_tiles * HTP_MM_HMX_TILE_SIZE) {
                keep = NULL;
            }
            for (uint32_t r0 = 0; r0 < rank; r0 += at_once, keep = keep ? keep + wt_bytes : NULL) {
                const uint32_t rows = hex_smin(rank - r0, at_once), cols = hex_align_up(rows, 32);
                if (!(keep && mr > 0)) {
                mm_ex_q8_state_t qs = {
                    .traces = ctx->trace,
                    .dst = raw,
                    .src = (const uint8_t *) down[l]->data + (size_t) r0 * down[l]->nb[1],
                    .row_stride = down[l]->nb[1],
                    .f16 = down[l]->type == HTP_TYPE_F16,
                    .rows = rows,
                    .n_k_tiles = n_k_tiles,
                };
                worker_pool_run_func(ctx->worker_pool, mm_ex_q8_tiles_worker, &qs, n_threads);
                uint8_t rj[NM_W8A8_RESCALE_JOB_BYTES] __attribute__((aligned(128)));
                nm_w8a8_ex_rescale_init(rj, ctx, n_threads, HTP_TYPE_Q8_0, fwht, raw, wt, bias_off, scales_off, cols, k,
                                        htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0), z_scale, 0);
                worker_pool_run_func(ctx->worker_pool, mm_ex_i8_rescale_worker, rj, n_threads);
                }
                if (keep) {
                    mm_ex_copy_state_t cs = { .dst = mr ? wt : keep, .src = mr ? keep : wt, .bytes = wt_bytes };
                    worker_pool_run_func(ctx->worker_pool, mm_ex_copy_worker, &cs, n_threads);
                }
                mm_ex_i8_job_t job = {
                    .planes = planes, .act = base + I.off_act, .wt = wt, .wt_bias = wt + bias_off, .n_rows = n_rows, .n_cols = cols, .k = k,
                };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_mm_ex_i8_worker_fn, &job));
                hmx_queue_pop(ctx->hmx_queue);
                const struct nm_w8a8_tiles_job tj = {
                    .ctx = ctx,
                    .planes = planes,
                    .act_scales = (const float *) (base + I.off_act_scales),
                    .w_scales = (const float *) (wt + scales_off),
                    .tiles = v_z + (size_t) (r_off[l] + r0 / 32) * HTP_MM_HMX_TILE_N_ELMS,
                    .tile_stride = n_rank_tiles,
                    .x_scale = 1.0f,
                    .n_rows = hex_align_up(n_rows, 32),  // the padding rows are zeros, as the fp16 tiles have them
                    .n_cols = cols,
                    .k = k,
                };
                worker_pool_run_func(ctx->worker_pool, mm_ex_i8_to_tiles_worker, (void *) &tj, n_threads);
            }
        }
        for (uint32_t l = 0; !i8 && l < n_lora; ++l) {
            const uint32_t rank    = down[l]->ne[1];
            const uint32_t at_once = (uint32_t) (L.down_bytes / ((size_t) k * 32 * sizeof(__fp16))) * 32;
            for (uint32_t r0 = 0; r0 < rank; r0 += at_once) {
                const uint32_t rows = hex_smin(rank - r0, at_once);
                mm_ex_tiles_state_t st = mm_ex_tiles_state(ctx, v_down, down[l], r0, rows, n_k_tiles, cache_down[l], mr > 0);
                worker_pool_run_func(ctx->worker_pool, mm_ex_tiles_worker, &st, n_threads);
                hmx_mm_ex_job_t job = {
                    .output = v_z + (size_t) (r_off[l] + r0 / 32) * HTP_MM_HMX_TILE_N_ELMS,
                    .activation = v_act,
                    .weight = v_down,
                    .scales = (const __fp16 *) (scales + (size_t) (1 + l) * HTP_MM_HMX_SCALE_BLOCK_SIZE),
                    .n_row_tiles = n_row_tiles,
                    .n_col_tiles = hmx_ceil_div(rows, 32),
                    .n_dot_tiles = n_k_tiles,
                    .out_stride = n_rank_tiles,
                };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_mm_ex_worker_fn, &job));
                hmx_queue_pop(ctx->hmx_queue);
            }
        }

        // 3. the output columns, the HMX on chunk i while the HVX threads store i - 1 and prepare i + 1
        hmx_mm_ex_job_t jobs[2];
        mm_ex_i8_job_t  i8_jobs[2];
        const bool store = keep == HTP_MM_W8A8_KEEP_STORE && mr == 0;  // dit/166: the next batches of rows fetch what this one stores
        const bool fetch = keep != 0 && !store;
        uint32_t   n_dma = 0;
        for (uint32_t c = 0; fetch && c < hex_smin(n_chunks, 2); ++c) {
            MM_EX_KEEP(c, false, n_dma);
        }
        if (!keep) {
            MM_EX_PUSH_WEIGHT(0, base + L.off_weight[0]);
        }
        if (!keep && n_chunks > 1) {
            MM_EX_PUSH_WEIGHT(1, base + L.off_weight[1]);
        }
        for (uint32_t i = 0; i <= n_chunks; ++i) {
            if (i < n_chunks) {
                const uint32_t b      = i & 1;
                const uint32_t n_cols = (uint32_t) MM_EX_COLS(i) * n_parts;
                __fp16 *       v_wgt  = (__fp16 *) (base + L.off_scratch[b]);
                __fp16 *       v_up   = (__fp16 *) (base + L.off_up[b]);

                if (store) {
                    MM_EX_PUSH_WEIGHT(i, base + L.off_weight[b]);
                }
                void * raw = base + L.off_weight[b];
                for (uint32_t s = 0; s < (fetch ? n_cols / 32 + 2 * n_parts : n_parts); ++s) {
                    dma_queue_pop(ctx->dma[0]);
                }
                const uint32_t n_tiles = (n_cols / 32) * n_k_tiles;
                mm_ex_prepare_state_t prep;
                prep.dequant_fn = dequant_fn;
                prep.n_up       = 0;
                prep.weight     = (tiled_dequantize_state_t) {  // as dequantize_tiled_weight_chunk_to_fp16_tiles fills it
                    .ctx = ctx,
                    .traces = ctx->trace,
                    .dst = v_wgt,
                    .src = (const uint8_t *) raw,
                    .n_k_tiles_div = n_k_tiles_div,
                    .n_k_tiles = n_k_tiles,
                    .n_tot_tiles = n_tiles,
                    .n_tiles_per_task = hmx_ceil_div(n_tiles, n_threads),
                    .tile_size = htp_tensor_get_tile_size(wtype),
                    .aligned_tile_size = htp_tensor_get_tile_padded_size(wtype),
                    .n_tasks = hmx_ceil_div(n_tiles, hmx_ceil_div(n_tiles, n_threads)),
                    .n_cols = n_cols,
                    .k_block = k,
                    .row_stride = row_stride,
                    .weight_type = wtype,
                    .task_fn = dequant_task,
                };
                for (uint32_t l = 0; l < n_lora; ++l) {
                    for (uint32_t s = 0; s < n_parts; ++s) {
                        const uint32_t cols = n_cols / n_parts;
                        mm_ex_tiles_state_t * const t = &prep.up[prep.n_up++];
                        *t = mm_ex_tiles_state(ctx, v_up + ((size_t) s * (cols / 32) * n_rank_tiles + r_off[l]) * HTP_MM_HMX_TILE_N_ELMS,
                                              up[l], (uint32_t) (s * n_part + i * nc_part), cols, n_rank_tiles, cache_up[l], mr > 0);
                        t->mul     = up_mul;
                        t->ws      = ws_col ? ws_col + s * n_part + i * nc_part : NULL;
                        t->x_scale = x_scale;
                    }
                }
                if (i8) {
                    mm_ex_i8_prepare_state_t ip;
                    uint8_t * const wt = base + I.off_wt[b];
                    const bool two_ws = step_ws && part_ws[0] != part_ws[1];
                    for (uint32_t c = 0; two_ws && c < n_cols; ++c) {  // this chunk's values, then its gates
                        i8_wscale[c] = part_ws[c >= n_cols / 2];
                    }
                    const float * const chunk_ws = i8_wscale ? i8_wscale + (n_ws > 1 ? i * nc_part : 0) : NULL;
                    const uint32_t      ws_step  = n_ws > 1 || two_ws ? 32 : 0;
                    if (fetch) {
                        memset(ip.rescale, 0, sizeof(ip.rescale));  // a job of no tasks
                    } else {
                        nm_w8a8_ex_rescale_init(ip.rescale, ctx, n_threads, wtype, fwht, raw, wt, I.wt_bias_offset, I.wt_scales_offset, n_cols, k,
                                                (uint32_t) kparams->aligned_tile_size, store ? NULL : chunk_ws, ws_step);
                    }
                    ip.n_up = prep.n_up;
                    memcpy(ip.up, prep.up, prep.n_up * sizeof(prep.up[0]));
                    if (!fetch || ip.n_up) {
                        worker_pool_run_func(ctx->worker_pool, mm_ex_i8_prepare_worker, &ip, n_threads);
                    }
                    if (store) {
                        uint32_t n_st = 0;
                        MM_EX_KEEP(i, true, n_st);
                        for (uint32_t s = 0; s < n_st; ++s) {
                            dma_queue_pop(ctx->dma[0]);
                        }
                    }
                    if (keep) {
                        nm_w8a8_keep_scale(MM_EX_I8_SCALES(i, fetch), chunk_ws, ws_step, n_cols / 32, k);
                    }
                    i8_jobs[b] = (mm_ex_i8_job_t) {
                        .has_lora = n_lora != 0,
                        .planes = base + I.off_planes[b],
                        .act = base + I.off_act,
                        .wt = wt,
                        .wt_bias = wt + I.wt_bias_offset,
                        .n_rows = n_rows,
                        .n_cols = n_cols,
                        .k = k,
                    };
                } else if (dequant_fn || prep.n_up) {
                    worker_pool_run_func(ctx->worker_pool, mm_ex_prepare_worker, &prep, n_threads);
                }
                uint8_t * const col_scales = base + L.off_col_scales[b];
                if (ws_col) {
                    float scaled[32] __attribute__((aligned(128)));
                    for (uint32_t c = 0; c < n_cols; c += 32) {
                        for (uint32_t j = 0; j < 32; ++j) {
                            scaled[j] = ws_col[i * nc_part + c + j] * x_scale;
                        }
                        prepare_hmx_channel_scale_blocks((__fp16 *) (col_scales + (size_t) (c / 32) * HTP_MM_HMX_SCALE_BLOCK_SIZE), scaled, 32);
                    }
                }
                for (uint32_t c = 0; f8 && act != 0 && c < n_cols; c += 32) {  // dit/160
                    const __fp16 h = (__fp16) (256.0f * part_ws[c >= n_cols / n_parts] * x_scale);
                    uint16_t bits;
                    memcpy(&bits, &h, sizeof(bits));
                    hmx_init_column_scales(col_scales + (size_t) (c / 32) * HTP_MM_HMX_SCALE_BLOCK_SIZE, Q6_V_vsplat_R(bits));
                }
                if (!f8 && !packed_f16 && !keep && i + 2 < n_chunks) {  // fp8: the HMX reads raw itself, so that buffer waits for its job below
                    MM_EX_PUSH_WEIGHT(i + 2, raw);
                }
                jobs[b] = (hmx_mm_ex_job_t) {
                    .output = (__fp16 *) (base + L.off_dst[b]),
                    .activation = v_act,
                    .weight = (f8 || packed_f16) ? (const __fp16 *) raw : v_wgt,
                    .f8 = f8,
                    .col_scales = ws_col || (f8 && act != 0) ? col_scales : NULL,
                    .z = n_lora ? v_z : NULL,
                    .up = v_up,
                    .scales = (const __fp16 *) scales,
                    .n_row_tiles = n_row_tiles,
                    .n_col_tiles = n_cols / 32,
                    .n_dot_tiles = n_k_tiles,
                    .n_rank_tiles = n_rank_tiles,
                    .out_stride = n_cols / 32,
                };
                if (i8) {  // z * up^T alone: the ranks take the place of K
                    i8_jobs[b].lora              = jobs[b];
                    i8_jobs[b].lora.activation   = v_z;
                    i8_jobs[b].lora.weight       = v_up;
                    i8_jobs[b].lora.n_dot_tiles  = n_rank_tiles;
                    i8_jobs[b].lora.z            = NULL;
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_mm_ex_i8_worker_fn, &i8_jobs[b]));
                } else {
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_mm_ex_worker_fn, &jobs[b]));
                }
            }
            if (i > 0) {
                hmx_queue_pop(ctx->hmx_queue);
                if ((f8 || packed_f16) && i + 1 < n_chunks) {
                    MM_EX_PUSH_WEIGHT(i + 1, base + L.off_weight[(i - 1) & 1]);
                }
                if (fetch && i + 1 < n_chunks) {  // the same for the kept tiles
                    MM_EX_KEEP(i + 1, false, n_dma);
                }
                const size_t   c0     = (size_t) (i - 1) * nc_part;
                const uint32_t n_cols = (uint32_t) MM_EX_COLS(i - 1);
                if (i8) {
                    const uint32_t b = (i - 1) & 1;
                    const struct nm_w8a8_tiles_job tj = {
                        .ctx = ctx,
                        .planes = base + I.off_planes[b],
                        .act_scales = (const float *) (base + I.off_act_scales),
                        .w_scales = (const float *) MM_EX_I8_SCALES(i - 1, fetch),
                        .tiles = (__fp16 *) (base + L.off_dst[b]),
                        .tile_stride = n_cols * n_parts / 32,
                        .x_scale = x_scale,
                        .add = n_lora != 0,
                        .n_rows = n_rows,
                        .n_cols = n_cols * n_parts,
                        .k = k,
                    };
                    worker_pool_run_func(ctx->worker_pool, mm_ex_i8_to_tiles_worker, (void *) &tj, n_threads);
                }
                if (heads) {
                    mm_ex_heads_state_t st = {
                        .traces = ctx->trace,
                        .tiles = (const __fp16 *) (base + L.off_dst[(i - 1) & 1]),
                        .dst = (uint8_t *) dst->data + (c0 / head_dim) * dst->nb[2] + mr * dst->nb[1],
                        .row_stride = dst->nb[1],
                        .head_stride = dst->nb[2],
                        .f16 = dst->type == HTP_TYPE_F16,
                        .norm = norm ? (const float *) norm->data : NULL,
                        .theta = theta ? (const float *) theta->data + mr * 2 * head_dim : NULL,
                        .pairs = act == 7,
                        .head_dim = head_dim,
                        .n_heads = n_cols / head_dim,
                        .n_rows = n_rows,
                    };
                    memcpy(&st.eps, &octx->op_params[5], sizeof(st.eps));
                    worker_pool_run_func(ctx->worker_pool, mm_ex_heads_worker, &st, n_threads);
                    continue;
                }
                if (situ || act >= 4) {
                    mm_ex_situ_state_t st = {
                        .gelu = act == 4 ? mm_ex_gelu_s : act == 5 ? mm_ex_gelu_tanh_s : NULL,
                        .swiglu = swiglu,
                        .out_scale = out_scale_bits,
                        .traces = ctx->trace,
                        .tiles = (const __fp16 *) (base + L.off_dst[(i - 1) & 1]),
                        .dst = (float *) dst->data + mr * dst_stride + c0,
                        .dst_stride = dst_stride,
                        .n_rows = n_rows,
                        .n_col_tiles = n_cols / 32,
                    };
                    worker_pool_run_func(ctx->worker_pool, mm_ex_situ_worker, &st, n_threads);
                    continue;
                }
                transfer_output_chunk_threaded(ctx, (float *) dst->data + mr * dst_stride + c0, bias_data ? bias_data + c0 : NULL,
                                                      (const __fp16 *) (base + L.off_dst[(i - 1) & 1]), (int) n_rows, (int) n_cols,
                                                      (int) dst_stride, 0, (int) n_cols, n_threads, gain / x_scale);
            }
        }
    }
    #undef MM_EX_PUSH_WEIGHT
    #undef MM_EX_KEEP
    #undef MM_EX_I8_SCALES
    #undef MM_EX_COLS
    return 0;
}

// LoRA, bias and normalization inputs are read by HVX. They may be in a DMA-only mapping,
// in a tiled FP16 weight buffer, or still in BF16 when the rank was not tile aligned.
// Stage just these inputs, once per call. The base and gate always stream from their 64-bit addresses.
static bool mm_ex_stage_input(struct htp_context * ctx, const struct htp_tensor * src,
                              struct htp_tensor * dst, uint8_t * out) {
    *dst = *src;
    dst->data = (uintptr_t) out;
    if (htp_tensor_is_tiled(src)) {
        const uint32_t k = src->ne[0], n = src->ne[1];
        if (src->type != HTP_TYPE_F16 || (k | n) % 32 || src->ne[2] != 1 || src->ne[3] != 1) return false;
        // A pair of 32x32 HMX tiles is a 32x32 matrix of fp16 pairs.
        HVX_Vector * pair = (HVX_Vector *) ctx->vtcm_base;
        const uint32_t stride = k * sizeof(__fp16);
        for (uint32_t r = 0; r < n; r += 32) {
            for (uint32_t c = 0; c < k; c += 64) {
                const uint32_t width = k - c < 64 ? 32 : 64;
                dma_sync_read(ctx->dma[0], pair, src->data + (size_t) r * stride + c * 64, width * 64);
                uint8_t * rows = out + (size_t) r * stride + c * sizeof(__fp16);
                if (k % 64 == 0) {
                    hvx_transpose_32x32_w_shuff(rows, stride, pair, 32, 32);
                } else {
                    if (width == 32) memset(pair + 16, 0, 16 * sizeof(HVX_Vector));
                    uint8_t * tmp = (uint8_t *) (pair + 32);
                    hvx_transpose_32x32_w_shuff(tmp, 128, pair, 32, 32);
                    for (uint32_t j = 0; j < 32; ++j) memcpy(rows + j * stride, tmp + j * 128, width * 2);
                }
            }
        }
        dst->flags &= ~HTP_TENSOR_TILED;
    } else {
        for (size_t off = 0; off < src->size;) {
            const size_t bytes = hex_smin(src->size - off, 32768);
            dma_sync_read(ctx->dma[0], ctx->vtcm_base, src->data + off, bytes);
            memcpy(out + off, ctx->vtcm_base, bytes);
            off += bytes;
        }
        if (src->type == HTP_TYPE_BF16) {
            for (size_t j = 0; j < src->size / 2; ++j) {
                uint32_t bits = (uint32_t) ((uint16_t *) out)[j] << 16;
                float f;
                memcpy(&f, &bits, sizeof(f));
                ((__fp16 *) out)[j] = (__fp16) f;
            }
            dst->type = HTP_TYPE_F16;
        }
    }
    return true;
}

int op_matmul_ex(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }
    if (!kparams->n_hmx || octx->ctx->mdev.count > 1) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (!octx->src[0] || !octx->src[1] || htp_tensor_is_extended(octx->src[1]) || htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    struct htp_tensor local[HTP_OP_MAX_INPUTS];
    const struct htp_tensor * saved[HTP_OP_MAX_INPUTS];
    memcpy(saved, octx->src, sizeof(saved));
    size_t required = 0;
    const bool gate = octx->op_params[4] == 6;
    for (int i = 2; i < HTP_OP_MAX_INPUTS; ++i) {
        const struct htp_tensor * src = saved[i];
        if (!src || (i == 9 && gate)) continue;
        if (htp_tensor_is_extended(src) || htp_tensor_is_tiled(src) || src->type == HTP_TYPE_BF16) {
            if (required > SIZE_MAX - 256 || src->size > SIZE_MAX - required - 256) return HTP_STATUS_INVAL_PARAMS;
            required += hex_align_up(src->size, 128) + 128; // HVX can read a vector past a ragged row
        }
    }
    struct htp_context * ctx = octx->ctx;
    uint8_t * staged = required <= ctx->ddr_spad_size ? ctx->ddr_spad_base : memalign(128, required);
    if (required && (!staged || ctx->vtcm_size < 32768)) {
        if (staged != ctx->ddr_spad_base) free(staged);
        return HTP_STATUS_INTERNAL_ERR;
    }
    size_t offset = 0;
    bool ok = true;
    for (int i = 2; i < HTP_OP_MAX_INPUTS; ++i) {
        const struct htp_tensor * src = saved[i];
        if (!src || (i == 9 && gate)) continue;
        if (htp_tensor_is_extended(src) || htp_tensor_is_tiled(src) || src->type == HTP_TYPE_BF16) {
            if (!mm_ex_stage_input(ctx, src, &local[i], staged + offset)) {
                ok = false;
                break;
            }
            octx->src[i] = &local[i];
            offset += hex_align_up(src->size, 128) + 128;
        }
    }
    const int ret = ok ? hmx_mm_ex_2d(octx, kparams) : -1;
    memcpy(octx->src, saved, sizeof(saved));
    if (staged != ctx->ddr_spad_base) free(staged);
    if (ret != 0) {
        FARF(ERROR, "HMX mul-mat-ex failed (ret=%d)\n", ret);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

#endif  // HMX_MM_EX_H
