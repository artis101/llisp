// IQ1_S: blocks of 256 weights in 50 bytes, `half d; uchar qs[32];
// ushort qh[8]`. qh[g] covers weights 32g to 32g + 31: from the bottom,
// four 3-bit high parts of the grid indices of its four eights, a 3-bit
// scale `s` and a bit that makes delta negative. The grid index of eight
// `l` is qs[4g + l] with bits 3l to 3l + 2 of qh[g] above it, and a grid
// entry is eight values from {-1, 0, 1}. A weight is
// d * (2s + 1) * (value + delta), delta = +-0.125. Needs iq1_s_grid.cuh.
//
// Lane k takes the eight weights from 8k of every block, so the 32 lanes
// cover one block per step and none idles. The delta term is
// delta * (sum of x), once per eight, as in ggml's kernel_mul_mv_iq1_s_f32
// (ggml-metal, MIT); the grid values are kept signed, not shifted to 0..2
// as ggml has them, so that nothing large cancels.
//
// decode16's sixteen weights are those ggml's dequantize_iq1_s (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as iq1_s_block in
// quant/iq.rs multiplies them.

#ifndef IQ1_S_ROWS
#define IQ1_S_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 10) matvec_iq1_s(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(IQ1_S_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 50;
    const uint shift = 3 * (lane % 4);
    const uchar *r[IQ1_S_ROWS];
    #pragma unroll
    for (int i = 0; i < IQ1_S_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[IQ1_S_ROWS];
        #pragma unroll
        for (int i = 0; i < IQ1_S_ROWS; i++) {
            sum[i] = 0.0f;
        }
        const float *xb = x + 8 * lane;
        for (uint b = 0; b < blocks; b++, xb += 256) {
            float4 lo, hi;
            X8(xb, lo, hi);
            const float4 both = lo + hi;
            const float sumx = (both.x + both.y) + (both.z + both.w);
            #pragma unroll
            for (int i = 0; i < IQ1_S_ROWS; i++) {
                const uchar *block = r[i] + b * 50;
                const uint h = u16_at(block + 34 + 2 * (lane / 4));
                const uint2 grid = iq1s_grid[block[2 + lane] | (((h >> shift) & 7u) << 8)];
                const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
                const float part = dot(lo, sbytes4(grid.x)) + dot(hi, sbytes4(grid.y))
                                 + delta * sumx;
                sum[i] += half_even(block) * (float)(2 * ((h >> 12) & 7u) + 1) * part;
            }
        }
        write_rows<IQ1_S_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are two of a block's 32 eights, which share a `qh`
// word.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 50;
    const uint e = (k % 256) / 8;
    const uint h = u16_at(block + 34 + 2 * (e / 4));
    const float dl = half_even(block) * (float)(2 * ((h >> 12) & 7u) + 1);
    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
    for (uint i = 0; i < 2; i++) {
        const uint l = e + i;
        const uint2 grid = iq1s_grid[block[2 + l] | (((h >> (3 * (l % 4))) & 7u) << 8)];
        put4(out + 8 * i, dl * (sbytes4(grid.x) + delta));
        put4(out + 8 * i + 4, dl * (sbytes4(grid.y) + delta));
    }
}
