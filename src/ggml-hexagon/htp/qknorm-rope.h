#ifndef QKNORM_ROPE_H
#define QKNORM_ROPE_H

// The q/k norm's rope arithmetic, shared by QKNORM_ROPE and by MUL_MAT_EX's head output (nightmare dit/122).

#include <stdint.h>
#include "hvx-base.h"

static inline void qknorm_rope_pack_theta(float * restrict packed, const float * restrict src, uint32_t head_dim) {
    for (uint32_t i = 0; i < head_dim / 2; ++i) {
        packed[2 * i + 0] = src[4 * i + 0];
        packed[2 * i + 1] = src[4 * i + 2];
    }
}

// Two vectors of f32 rows out, or one of fp16 (FancyAI c05d8ee: attention's keys without a cast after)
static inline __attribute__((always_inline)) HVX_Vector * qknorm_rope_store(HVX_Vector * vo, HVX_VectorPair out, bool f16) {
    if (f16) {
        *vo++ = hvx_vec_f32_to_f16(Q6_V_lo_W(out), Q6_V_hi_W(out));
    } else {
        *vo++ = Q6_V_lo_W(out);
        *vo++ = Q6_V_hi_W(out);
    }
    return vo;
}

// nightmare (dit/119): the split-half rope (MOSS-Image) without the interleave copy before it. Pair j is (x[j],
// x[j + d/2]): the even lanes come straight from the first half and the odd lanes from the second, where the
// interleaved form deals them out of (2j, 2j + 1). Same thetas, same arithmetic, same interleaved output order, so the
// result is the interleaved op's on the permuted row (q.k unchanged; the norm's sum runs in another order).
static inline __attribute__((always_inline)) void qknorm_rope_apply_split_half(void * restrict dst, const float * restrict src,
                                                 const float * restrict theta, uint32_t head_dim, bool f16) {
    const HVX_Vector * vlo = (const HVX_Vector *) src;
    const HVX_Vector * vhi = (const HVX_Vector *) (src + head_dim / 2);
    const HVX_Vector * vt = (const HVX_Vector *) theta;
    HVX_Vector * vo = (HVX_Vector *) dst;

    for (uint32_t i = 0; i < head_dim / 64; ++i) {
        const HVX_Vector xe = *vlo++;
        const HVX_Vector xo = *vhi++;
        const HVX_Vector t0 = *vt++;
        const HVX_Vector t1 = *vt++;
        const HVX_VectorPair cos_sin = Q6_W_vdeal_VVR(t1, t0, -4);

        const HVX_Vector x0_c = Q6_Vqf32_vmpy_VsfVsf(xe, Q6_V_lo_W(cos_sin));
        const HVX_Vector x0_s = Q6_Vqf32_vmpy_VsfVsf(xe, Q6_V_hi_W(cos_sin));
        const HVX_Vector x1_c = Q6_Vqf32_vmpy_VsfVsf(xo, Q6_V_lo_W(cos_sin));
        const HVX_Vector x1_s = Q6_Vqf32_vmpy_VsfVsf(xo, Q6_V_hi_W(cos_sin));
        const HVX_Vector even = Q6_Vqf32_vsub_Vqf32Vqf32(x0_c, x1_s);
        const HVX_Vector odd = Q6_Vqf32_vadd_Vqf32Vqf32(x0_s, x1_c);
        const HVX_VectorPair out = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(odd), Q6_Vsf_equals_Vqf32(even), -4);

        vo = qknorm_rope_store(vo, out, f16);
    }
}

#endif  // QKNORM_ROPE_H
