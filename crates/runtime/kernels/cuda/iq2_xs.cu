// IQ2_XS: blocks of 256 weights in 74 bytes, `half d; ushort qs[32];
// uchar scales[8]`. Each `qs` word covers eight weights: a 9-bit grid
// index below a 7-bit sign index. Each scale byte covers 32 weights, its
// low nibble the first sixteen and its high nibble the last sixteen. A
// weight is d * (0.5 + s) * 0.25 * grid value * sign. Needs
// iq2_xs_grid.cuh.
//
// Lane k takes the eight weights from 8k of every block, so the 32 lanes
// cover one block per step and none idles. The decode follows ggml's
// kernel_mul_mv_iq2_xs_f32 (ggml-metal, mul_mv.metal, MIT).
//
// decode16's sixteen weights are those ggml's dequantize_iq2_xs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq2_xs_block
// in quant/iq.rs multiplies them.

#ifndef IQ2_XS_ROWS
#define IQ2_XS_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 9) matvec_iq2_xs(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(IQ2_XS_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 74;
    const uint nibble = 4 * ((lane / 2) % 2);
    const uchar *r[IQ2_XS_ROWS];
    #pragma unroll
    for (int i = 0; i < IQ2_XS_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[IQ2_XS_ROWS];
        #pragma unroll
        for (int i = 0; i < IQ2_XS_ROWS; i++) {
            sum[i] = 0.0f;
        }
        const float *xb = x + 8 * lane;
        for (uint b = 0; b < blocks; b++, xb += 256) {
            float4 lo, hi;
            X8(xb, lo, hi);
            #pragma unroll
            for (int i = 0; i < IQ2_XS_ROWS; i++) {
                const uchar *block = r[i] + b * 74;
                const uint q = u16_at(block + 2 + 2 * lane);
                const uint2 grid = iq2xs_grid[q & 511u];
                const uint signs = iq2_signs(q >> 9);
                const uint s = (block[66 + lane / 4] >> nibble) & 15u;
                const float part = dot(lo, tiny4(grid.x, sign_bytes(signs)))
                                 + dot(hi, tiny4(grid.y, sign_bytes(signs >> 4)));
                sum[i] += half_even(block) * (0.5f + (float)s) * part;
            }
        }
        #pragma unroll
        for (int i = 0; i < IQ2_XS_ROWS; i++) {
            sum[i] *= 0.25f * TINY_UNSCALE;
        }
        write_rows<IQ2_XS_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are two of a block's 32 eights, which share a scale
// nibble.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 74;
    const uint e = (k % 256) / 8;
    const uint s = (block[66 + e / 4] >> (4 * ((e / 2) % 2))) & 15u;
    const float scale = half_even(block) * (0.5f + (float)s) * 0.25f;
    for (uint i = 0; i < 2; i++) {
        const uint q = u16_at(block + 2 + 2 * (e + i));
        const uint2 grid = iq2xs_grid[q & 511u];
        const uint signs = iq2_signs(q >> 9);
        put4(out + 8 * i, signed4(grid.x, signs) * scale);
        put4(out + 8 * i + 4, signed4(grid.y, signs >> 4) * scale);
    }
}
