// nightmare (dit/178): 2D convolution on the INT8 HMX, for chips whose fp16 HMX is wrong (8s Gen 3, 8s Gen 4).
// The sizes, shared by the host (does it fit?) and the DSP (where is what).
#ifndef HTP_CONV2D_W8A8_H
#define HTP_CONV2D_W8A8_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CV_I8_TILE  2048u  // one 64 x 32 tile of bytes
#define CV_I8_WTILE 1024u  // one 32 x 32 tile of weights
#define CV_I8_PX    128u   // pixels of a group: two tiles' rows, what one transpose of 32 channels gives
#define CV_I8_MAXG  8u     // most groups in a wave

struct cv_i8_layout {
    uint32_t kt;         // K in tiles: kw * kh * ic / 32
    uint32_t nct;        // output tiles of 32 channels held at once
    uint32_t groups;     // groups a wave
    size_t   act_group;  // two row tiles, each a high and a low plane of kt tiles
    size_t   out_group;  // two row tiles, nct columns, two planes, a high and a low byte tile
    size_t   wt, bank, col;
    size_t   act[2], out[2];
    size_t   scratch, scratch_one, total;
};

static inline size_t cv_i8_take(size_t * at, size_t bytes) {
    const size_t r = *at;
    *at += (bytes + CV_I8_TILE - 1) & ~(size_t) (CV_I8_TILE - 1);
    return r;
}

static inline void cv_i8_layout_build(struct cv_i8_layout * L, uint32_t k, uint32_t nct, uint32_t n_threads, uint32_t groups) {
    size_t at    = 0;
    L->kt        = k / 32;
    L->nct       = nct;
    L->groups    = groups;
    L->act_group = (size_t) L->kt * 4 * CV_I8_TILE;
    L->out_group = (size_t) nct * 8 * CV_I8_TILE;
    L->wt        = cv_i8_take(&at, (size_t) nct * L->kt * CV_I8_WTILE);
    L->bank      = cv_i8_take(&at, (size_t) nct * 512);
    L->col       = cv_i8_take(&at, (size_t) nct * 256);  // what a unit of each output is worth, and the constant of each
    for (int i = 0; i < 2; ++i) {
        L->act[i] = cv_i8_take(&at, groups * L->act_group);
        L->out[i] = cv_i8_take(&at, groups * L->out_group);
    }
    L->scratch_one = 256 * 128;
    L->scratch     = cv_i8_take(&at, n_threads * L->scratch_one);
    L->total       = at;
}

// all the output channels at once if one group fits beside them, else as many as leave room for one; false when nothing fits
static inline bool cv_i8_solve(struct cv_i8_layout * L, uint32_t k, uint32_t oc, uint32_t n_threads, size_t vtcm) {
    for (uint32_t nct = (oc + 31) / 32; nct > 0; --nct) {
        for (uint32_t g = CV_I8_MAXG; g > 0; --g) {
            cv_i8_layout_build(L, k, nct, n_threads, g);
            if (L->total <= vtcm) {
                return true;
            }
        }
    }
    return false;
}

#endif
