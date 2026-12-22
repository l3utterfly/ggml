#include <HAP_farf.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "htp-ctx.h"
#include "hvx-norm.h"

struct qknorm_rope_context {
    struct htp_context * ctx;
    dma_addr_t src;
    const float * weight;
    dma_addr_t theta;
    uint8_t * dst;
    bool dst_f16;
    uint32_t head_dim;
    uint32_t n_heads;
    uint32_t n_tokens;
    uint32_t n_batches;
    uint32_t src_head_stride;
    uint32_t src_token_stride;
    uint32_t src_batch_stride;
    float epsilon;
    uint32_t scratch_stride;
    bool split_half;
};

#include "qknorm-rope.h"

static inline __attribute__((always_inline)) void qknorm_rope_apply_interleaved(void * restrict dst, const float * restrict src,
                                                  const float * restrict theta, uint32_t head_dim, bool f16) {
    const HVX_Vector * vx = (const HVX_Vector *) src;
    const HVX_Vector * vt = (const HVX_Vector *) theta;
    HVX_Vector * vo = (HVX_Vector *) dst;

    for (uint32_t i = 0; i < head_dim / 64; ++i) {
        const HVX_Vector x0 = *vx++;
        const HVX_Vector x1 = *vx++;
        const HVX_Vector t0 = *vt++;
        const HVX_Vector t1 = *vt++;
        const HVX_VectorPair x_even_odd = Q6_W_vdeal_VVR(x1, x0, -4);
        const HVX_VectorPair cos_sin = Q6_W_vdeal_VVR(t1, t0, -4);

        const HVX_Vector x0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(x_even_odd), Q6_V_lo_W(cos_sin));
        const HVX_Vector x0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(x_even_odd), Q6_V_hi_W(cos_sin));
        const HVX_Vector x1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(x_even_odd), Q6_V_lo_W(cos_sin));
        const HVX_Vector x1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(x_even_odd), Q6_V_hi_W(cos_sin));
        const HVX_Vector even = Q6_Vqf32_vsub_Vqf32Vqf32(x0_c, x1_s);
        const HVX_Vector odd = Q6_Vqf32_vadd_Vqf32Vqf32(x0_s, x1_c);
        const HVX_VectorPair out = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(odd), Q6_Vsf_equals_Vqf32(even), -4);

        vo = qknorm_rope_store(vo, out, f16);
    }
}

static void qknorm_rope_worker(unsigned int n, unsigned int i, void * data) {
    struct qknorm_rope_context * c = (struct qknorm_rope_context *) data;
    struct htp_thread_trace * tr = &c->ctx->trace[i];
    const uint32_t token_first = (uint32_t) (((uint64_t) c->n_tokens * i) / n);
    const uint32_t token_last = (uint32_t) (((uint64_t) c->n_tokens * (i + 1)) / n);
    enum { block_size = 4 };
    float theta_packed[block_size][256] __attribute__((aligned(128)));
    float normalized[256] __attribute__((aligned(128)));

    float * scratch = (float *) c->ctx->vtcm_base + c->head_dim + i * c->scratch_stride;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, token_first);
    for (uint32_t block = token_first; block < token_last;) {
        const uint32_t end = block + MIN(block_size, token_last - block);
        const uint32_t next = MIN(block_size, token_last - end);
        if (next) {
            const uint32_t theta_bytes = 2 * c->head_dim * sizeof(float);
            const dma_addr_t theta = c->theta + (dma_addr_t) end * theta_bytes;
            if (theta + next * theta_bytes - 1 <= UINT32_MAX) {
                hex_l2fetch((const void *) (uintptr_t) theta, next * theta_bytes, next * theta_bytes, 1);
            }
            const uint64_t width = (uint64_t) (c->n_heads - 1) * c->src_head_stride + c->head_dim * sizeof(float);
            if (width < 65536 && c->src_token_stride < 65536) {
                for (uint32_t batch = 0; batch < c->n_batches; ++batch) {
                    const dma_addr_t addr = c->src + (dma_addr_t) batch * c->src_batch_stride + (dma_addr_t) end * c->src_token_stride;
                    if (addr + (uint64_t) (next - 1) * c->src_token_stride + width - 1 <= UINT32_MAX) {
                        hex_l2fetch((const void *) (uintptr_t) addr, width, c->src_token_stride, next);
                    }
                }
            }
        }
        for (uint32_t token = block; token < end; ++token) {
            const dma_addr_t theta = c->theta + (dma_addr_t) token * 2 * c->head_dim * sizeof(float);
            const float * row_theta = (const float *) (uintptr_t) theta;
            if (theta > UINT32_MAX) {
                dma_sync_read(c->ctx->dma[i], scratch, theta, 2 * c->head_dim * sizeof(float));
                row_theta = scratch;
            }
            qknorm_rope_pack_theta(theta_packed[token - block], row_theta, c->head_dim);
        }
        for (uint32_t batch = 0; batch < c->n_batches; ++batch) {
            for (uint32_t head = 0; head < c->n_heads; ++head) {
                for (uint32_t token = block; token < end; ++token) {
                    const dma_addr_t addr = c->src + (dma_addr_t) batch * c->src_batch_stride +
                                        (size_t) token * c->src_token_stride +
                                        (size_t) head * c->src_head_stride;
                    const float * src = (const float *) (uintptr_t) addr;
                    if (addr > UINT32_MAX || (addr & 127)) {
                        dma_sync_read(c->ctx->dma[i], scratch, addr, c->head_dim * sizeof(float));
                        src = scratch;
                    }
                    uint8_t * dst = c->dst + (((size_t) batch * c->n_heads + head) * c->n_tokens + token) * c->head_dim *
                                             (c->dst_f16 ? sizeof(__fp16) : sizeof(float));
                    hvx_fast_rms_norm_mul_f32((const uint8_t *) src, (const uint8_t *) c->weight,
                                               (uint8_t *) normalized, c->head_dim, c->epsilon, 0.0f);
                    // constant arguments: each call is its own loop, without the output type's test inside
                    const float * packed = theta_packed[token - block];
                    if (c->split_half) {
                        if (c->dst_f16) {
                            qknorm_rope_apply_split_half(dst, normalized, packed, c->head_dim, true);
                        } else {
                            qknorm_rope_apply_split_half(dst, normalized, packed, c->head_dim, false);
                        }
                    } else if (c->dst_f16) {
                        qknorm_rope_apply_interleaved(dst, normalized, packed, c->head_dim, true);
                    } else {
                        qknorm_rope_apply_interleaved(dst, normalized, packed, c->head_dim, false);
                    }
                }
            }
        }
        block = end;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, token_first);
}

int op_qknorm_rope(struct htp_ops_context * octx) {
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * weight = octx->src[1];
    const struct htp_tensor * theta = octx->src[2];
    const struct htp_tensor * dst = octx->dst;

    if (!src || !weight || !theta || !dst || src->type != HTP_TYPE_F32 || weight->type != HTP_TYPE_F32 ||
        theta->type != HTP_TYPE_F32 || (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t head_dim = src->ne[0];
    const uint32_t n_heads = src->ne[1];
    const uint32_t n_tokens = src->ne[2];
    const uint32_t n_batches = src->ne[3];
    const uint64_t output_elements = (uint64_t) head_dim * n_heads * n_tokens * n_batches;
    const uint64_t weight_elements = (uint64_t) weight->ne[0] * weight->ne[1] * weight->ne[2] * weight->ne[3];
    const uint64_t theta_elements = (uint64_t) theta->ne[0] * theta->ne[1] * theta->ne[2] * theta->ne[3];
    const uint64_t dst_elements = (uint64_t) dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];

    if (head_dim == 0 || head_dim > 256 || head_dim % 64 != 0 || n_heads == 0 || n_tokens == 0 || n_batches == 0 ||
        weight_elements != head_dim || theta_elements < (uint64_t) n_tokens * 2 * head_dim ||
        dst_elements != output_elements || src->nb[0] != sizeof(float) ||
        src->nb[1] % sizeof(float) || src->nb[2] % sizeof(float) || src->nb[3] % sizeof(float)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    float epsilon = 0.0f;
    memcpy(&epsilon, &octx->op_params[0], sizeof(epsilon));
    const uint32_t n_threads = n_tokens < octx->n_threads ? n_tokens : octx->n_threads;
    if ((1 + 2 * n_threads) * head_dim * sizeof(float) > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    // Immutable weights can live beyond the DSP virtual address space.
    dma_sync_read(octx->ctx->dma[0], octx->ctx->vtcm_base, weight->data, head_dim * sizeof(float));
    struct qknorm_rope_context c = {
        .ctx = octx->ctx,
        .src = src->data,
        .weight = (const float *) octx->ctx->vtcm_base,
        .theta = theta->data,
        .dst = (uint8_t *) dst->data,
        .dst_f16 = dst->type == HTP_TYPE_F16,
        .head_dim = head_dim,
        .n_heads = n_heads,
        .n_tokens = n_tokens,
        .n_batches = n_batches,
        .src_head_stride = src->nb[1],
        .src_token_stride = src->nb[2],
        .src_batch_stride = src->nb[3],
        .epsilon = epsilon,
        .scratch_stride = 2 * head_dim,
        .split_half = octx->op == HTP_OP_QKNORM_ROPE_HALF,
    };

    work_queue_run(octx->ctx->work_queue, qknorm_rope_worker, &c, n_threads);
    return HTP_STATUS_OK;
}
