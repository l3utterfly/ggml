// nightmare (dit/175): flash attention on the INT8 HMX, for chips whose fp16 HMX is wrong (8s Gen 3, 8s Gen 4).
// The sizes, shared by the host (does it fit?) and the DSP (where is what).
#ifndef HTP_FLASH_ATTN_W8A8_H
#define HTP_FLASH_ATTN_W8A8_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FA_I8_TILE  2048u  // one 64 x 32 tile of bytes
#define FA_I8_WTILE 1024u  // one 32 x 32 tile of weights
#define FA_I8_MAXW  8u     // most groups of 64 query rows in a wave

struct fa_i8_layout {
    uint32_t n_ct;      // key tiles of 32
    uint32_t v_stride;  // bytes between two output tiles' weights of V
    uint32_t waves;     // groups of 64 query rows a wave
    size_t   k_wt, k_bias, k_dw, k_cq, v_wt, v_dv;
    size_t   sp[2], sp_group;  // scores, then the probabilities in their place: two byte planes a group
    size_t   q[2], q_group, o[2], o_group;
    size_t   meta, banks, scratch, scratch_one, total;
};

static inline size_t fa_i8_take(size_t * at, size_t bytes) {
    const size_t r = *at;
    *at += (bytes + FA_I8_TILE - 1) & ~(size_t) (FA_I8_TILE - 1);
    return r;
}

static inline void fa_i8_layout_build(struct fa_i8_layout * L, uint32_t n_kv, uint32_t dk, uint32_t dv, uint32_t n_threads,
                                      uint32_t waves) {
    const uint32_t n_ct = (n_kv + 31) / 32;
    size_t         at   = 0;
    L->n_ct     = n_ct;
    L->v_stride = ((n_ct + 1) & ~1u) * FA_I8_WTILE;
    L->waves    = waves;
    L->k_wt     = fa_i8_take(&at, (size_t) n_ct * (dk / 32) * FA_I8_WTILE);
    L->k_bias   = fa_i8_take(&at, (size_t) n_ct * 512);
    L->k_dw     = fa_i8_take(&at, (size_t) n_ct * 128);
    L->k_cq     = fa_i8_take(&at, (size_t) n_ct * 128);
    L->v_wt     = fa_i8_take(&at, (size_t) (dv / 32) * L->v_stride);
    L->v_dv     = fa_i8_take(&at, (size_t) dv * 4 + 128);
    L->sp_group = (size_t) n_ct * 2 * FA_I8_TILE;
    L->q_group  = (size_t) (dk / 32) * FA_I8_TILE;
    L->o_group  = (size_t) (dv / 32) * 4 * FA_I8_TILE;
    for (int i = 0; i < 2; ++i) {
        L->sp[i] = fa_i8_take(&at, waves * L->sp_group);
        L->q[i]  = fa_i8_take(&at, waves * L->q_group);
        L->o[i]  = fa_i8_take(&at, waves * L->o_group);
    }
    L->meta        = fa_i8_take(&at, (size_t) 4 * waves * 1024);
    L->banks       = fa_i8_take(&at, (size_t) 4 * waves * 1024);
    L->scratch_one = ((size_t) n_ct * 256 + 96 * 128 + FA_I8_TILE - 1) & ~(size_t) (FA_I8_TILE - 1);
    L->scratch     = fa_i8_take(&at, n_threads * L->scratch_one);
    L->total       = at;
}

// A worker's scratch holds two buffers of four output rows
static inline bool fa_i8_dma_output(const struct fa_i8_layout * L, uint32_t dv) {
    return (size_t) 8 * dv * sizeof(float) <= L->scratch_one;
}

// the widest wave that fits; 0 when not even one group does
static inline uint32_t fa_i8_solve(struct fa_i8_layout * L, uint32_t n_kv, uint32_t n_q, uint32_t dk, uint32_t dv,
                                   uint32_t n_threads, size_t vtcm) {
    uint32_t w = (n_q + 63) / 64;
    for (w = w < FA_I8_MAXW ? w : FA_I8_MAXW; w > 0; --w) {
        fa_i8_layout_build(L, n_kv, dk, dv, n_threads, w);
        if (L->total <= vtcm) {
            return w;
        }
    }
    return 0;
}

// nightmare (dit/183): the keys of one part
static inline uint32_t fa_i8_part(uint32_t n_kv, uint32_t parts) {
    return parts <= 1 ? n_kv : ((n_kv + parts - 1) / parts + 63) & ~63u;
}

// the fewest parts that fit, with two groups of queries a wave if that takes no more than twice the parts; 0 when nothing does
static inline uint32_t fa_i8_solve_parts(struct fa_i8_layout * L, uint32_t n_kv, uint32_t n_q, uint32_t dk, uint32_t dv,
                                         uint32_t n_threads, size_t vtcm, uint32_t * waves) {
    uint32_t first = 0;
    *waves         = fa_i8_solve(L, n_kv, n_q, dk, dv, n_threads, vtcm);
    if (*waves > 0) {
        return 1;
    }
    for (uint32_t p = 2; p <= 16 && (first == 0 || p <= 2 * first); ++p) {
        const uint32_t w = fa_i8_solve(L, fa_i8_part(n_kv, p), n_q, dk, dv, n_threads, vtcm);
        if (w >= 2) {
            *waves = w;
            return p;
        }
        if (w > 0 && first == 0) {
            first = p;
        }
    }
    if (first) {
        *waves = fa_i8_solve(L, fa_i8_part(n_kv, first), n_q, dk, dv, n_threads, vtcm);
    }
    return first;
}

#endif
