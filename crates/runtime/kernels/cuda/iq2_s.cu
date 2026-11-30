// IQ2_S: blocks of 256 weights in 82 bytes, `half d; uchar qs[32];
// uchar signs[32]; uchar qh[8]; uchar scales[8]`. The grid index of the
// eight weights `l` (0 to 3) of 32-weight group `g` is ten bits: qs[4g + l]
// with bits 2l and 2l + 1 of qh[g] above it; their signs are the plain
// byte signs[4g + l], bit j for weight j. Scales as IQ2_XS. A weight is
// d * (0.5 + s) * 0.25 * grid value * sign. Needs iq2_s_grid.cuh.
//
// Lane k takes the eight weights from 8k of every block, so the 32 lanes
// cover one block per step and none idles. The decode follows ggml's
// kernel_mul_mv_iq2_s_f32 (ggml-metal, mul_mv.metal, MIT).

#ifndef IQ2_S_ROWS
#define IQ2_S_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 7) matvec_iq2_s(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(IQ2_S_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 82;
    const uint g = lane / 4;
    const uint high = 8 - 2 * (lane % 4);
    const uint nibble = 4 * ((lane / 2) % 2);
    const uchar *r[IQ2_S_ROWS];
    #pragma unroll
    for (int i = 0; i < IQ2_S_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[IQ2_S_ROWS];
        #pragma unroll
        for (int i = 0; i < IQ2_S_ROWS; i++) {
            sum[i] = 0.0f;
        }
        const float *xb = x + 8 * lane;
        for (uint b = 0; b < blocks; b++, xb += 256) {
            float4 lo, hi;
            X8(xb, lo, hi);
            #pragma unroll
            for (int i = 0; i < IQ2_S_ROWS; i++) {
                const uchar *block = r[i] + b * 82;
                const uint index = block[2 + lane] | (((uint)block[66 + g] << high) & 0x300u);
                const uint2 grid = iq2s_grid[index];
                const uint signs = block[34 + lane];
                const uint s = (block[74 + g] >> nibble) & 15u;
                const float part = dot(lo, tiny4(grid.x, sign_bytes(signs)))
                                 + dot(hi, tiny4(grid.y, sign_bytes(signs >> 4)));
                sum[i] += half_even(block) * (0.5f + (float)s) * part;
            }
        }
        #pragma unroll
        for (int i = 0; i < IQ2_S_ROWS; i++) {
            sum[i] *= 0.25f * TINY_UNSCALE;
        }
        write_rows<IQ2_S_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are two of a block's 32 groups of eight.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 82;
    const float d = half_even(block);
    for (uint half_ = 0; half_ < 2; half_++) {
        const uint l = (k % 256) / 8 + half_;
        const uint g = l / 4;
        const uint index = block[2 + l] | (((uint)block[66 + g] << (8 - 2 * (l % 4))) & 0x300u);
        const uint2 grid = iq2s_grid[index];
        const uint signs = block[34 + l];
        const uint s = (block[74 + g] >> (4 * ((l / 2) % 2))) & 15u;
        const float scale = d * (0.5f + (float)s) * 0.25f;
        put4(out + 8 * half_, signed4(grid.x, signs) * scale);
        put4(out + 8 * half_ + 4, signed4(grid.y, signs >> 4) * scale);
    }
}
