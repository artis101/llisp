// IQ2_XXS: blocks of 256 weights in 66 bytes, `half d; ushort qs[32]`,
// eight groups of eight bytes, one for each 32 weights. A group's first
// four bytes are grid indices, one for each eight weights; its last four
// are a little-endian word of four 7-bit sign indices from the bottom and
// a 4-bit scale `s` on top. A weight is d * (0.5 + s) * 0.25 * grid value
// * sign. Needs iq2_xxs_grid.cuh.
//
// Two lanes share a group, each taking sixteen weights: its two index
// bytes are one word, and the group's sign and scale word is read by two
// lanes instead of four. The 32 lanes cover two blocks per step. The
// group's sum is scaled once, and the 0.25 once per row, as in ggml's
// kernel_mul_mv_iq2_xxs_f32 (ggml-metal, mul_mv.metal, MIT).
//
// decode16's sixteen weights are those ggml's dequantize_iq2_xxs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq2_xxs_block
// in quant/iq.rs multiplies them.

#ifndef IQ2_XXS_ROWS
#define IQ2_XXS_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 7) matvec_iq2_xxs(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(IQ2_XXS_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 66;
    const uint side = lane % 2;
    const uint s = (lane / 2) % 8;
    const uchar *r[IQ2_XXS_ROWS];
    #pragma unroll
    for (int i = 0; i < IQ2_XXS_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[IQ2_XXS_ROWS];
        #pragma unroll
        for (int i = 0; i < IQ2_XXS_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 16; b < blocks; b += 2) {
            const float *xb = x + 256 * b + 32 * s + 16 * side;
            float4 x0, x1, x2, x3;
            X8(xb, x0, x1);
            X8(xb + 8, x2, x3);
            #pragma unroll
            for (int i = 0; i < IQ2_XXS_ROWS; i++) {
                const uchar *block = r[i] + b * 66;
                const uchar *q = block + 2 + 8 * s;
                const uint idx = u16_at(q + 2 * side);
                const uint aux = u16_at(q + 4) | (u16_at(q + 6) << 16);
                const uint2 g0 = iq2xxs_grid[idx & 255u];
                const uint2 g1 = iq2xxs_grid[idx >> 8];
                const uint shift = 14 * side;
                const uint s0 = iq2_signs((aux >> shift) & 127u);
                const uint s1 = iq2_signs((aux >> (shift + 7)) & 127u);
                const float part = dot(x0, tiny4(g0.x, sign_bytes(s0))) + dot(x1, tiny4(g0.y, sign_bytes(s0 >> 4)))
                                 + dot(x2, tiny4(g1.x, sign_bytes(s1))) + dot(x3, tiny4(g1.y, sign_bytes(s1 >> 4)));
                sum[i] += half_even(block) * (0.5f + (float)(aux >> 28)) * part;
            }
        }
        #pragma unroll
        for (int i = 0; i < IQ2_XXS_ROWS; i++) {
            sum[i] *= 0.25f * TINY_UNSCALE;
        }
        write_rows<IQ2_XXS_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are half of a group: what one lane of the matvec takes.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 66;
    const uint s = (k % 256) / 32;
    const uint side = ((k % 256) / 16) % 2;
    const uchar *q = block + 2 + 8 * s;
    const uint idx = u16_at(q + 2 * side);
    const uint aux = u16_at(q + 4) | (u16_at(q + 6) << 16);
    const uint2 g0 = iq2xxs_grid[idx & 255u];
    const uint2 g1 = iq2xxs_grid[idx >> 8];
    const uint s0 = iq2_signs((aux >> (14 * side)) & 127u);
    const uint s1 = iq2_signs((aux >> (14 * side + 7)) & 127u);
    const float scale = half_even(block) * (0.5f + (float)(aux >> 28)) * 0.25f;
    put4(out, signed4(g0.x, s0) * scale);
    put4(out + 4, signed4(g0.y, s0 >> 4) * scale);
    put4(out + 8, signed4(g1.x, s1) * scale);
    put4(out + 12, signed4(g1.y, s1 >> 4) * scale);
}
