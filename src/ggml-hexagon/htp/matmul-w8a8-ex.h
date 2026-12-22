// nightmare (dit/136): what MUL_MAT_EX (hmx-mm-ex.h, in matmul-ops.c) runs of the W8A8 driver (matmul-w8a8.c). v73 and up.
#ifndef MATMUL_W8A8_EX_H
#define MATMUL_W8A8_EX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct htp_context;

#define NM_W8A8_RESCALE_JOB_BYTES 512

struct nm_w8a8_tiles_job {
    struct htp_context * ctx;
    const uint8_t *      planes;
    const float *        act_scales;
    const float *        w_scales;
    __fp16 *             tiles;      // [row tiles of 32][column tiles]
    uint32_t             tile_stride;  // column tiles from a row of tiles to the next
    float                x_scale;
    bool                 add;        // the tiles hold the LoRAs' product
    uint32_t             n_rows;
    uint32_t             n_cols;
    uint32_t             k;
};

void nm_w8a8_ex_rescale_init(void * mem, struct htp_context * ctx, uint32_t nth, int weight_type, bool use_fwht, void * raw,
                             uint8_t * wt, size_t bias_offset, size_t scales_offset, uint32_t n_cols, uint32_t k,
                             uint32_t aligned_tile_size, const float * w_scale, uint32_t w_scale_ct_stride);
void nm_w8a8_ex_rescale_part(unsigned int i, void * mem);
void nm_w8a8_ex_quantize(struct htp_context * ctx, uint32_t nth, const float * src, uint32_t stride, uint32_t n_rows, uint32_t k,
                         uint8_t * act, float * act_scales, uint8_t * f32, size_t f32_per_thread, uint32_t f32_slots, bool use_fwht);
void nm_w8a8_ex_hmx(uint8_t * out, const uint8_t * act, const uint8_t * wt, const uint8_t * wt_bias, uint32_t n_rows, uint32_t n_cols, uint32_t k);
// dit/166: `n_ct` column tiles of kept INT8 weight between DDR and a chunk of `chunk_ct` in VTCM, where they begin at column tile `ct0`.
// Returns the DMA transfers pushed; the caller pops them.
uint32_t nm_w8a8_keep_push(struct htp_context * ctx, bool store, uint8_t * wt, size_t bias_offset, uint8_t * scales, dma_addr_t tiles,
                           dma_addr_t tail, uint32_t ct0, uint32_t n_ct, uint32_t chunk_ct, uint32_t k);
// The weight's own scale on the column scales, which are kept without it.
void nm_w8a8_keep_scale(uint8_t * scales, const float * w_scale, uint32_t w_scale_ct_stride, uint32_t n_ct, uint32_t k);
void nm_w8a8_ex_to_tiles(unsigned int n, unsigned int i, const struct nm_w8a8_tiles_job * st);

#endif
