// Q8_0: blocks of 32 weights in 34 bytes, `half d; int8 qs[32]`.
// A weight is qs[i] * d.

// The eight codes at `q`, an even address, as two words: the three
// aligned words around them, shifted into place, so that every lane reads
// the same way whichever blocks it has (the third word only where the
// codes reach into it). A read is what a row's time goes on.
static __device__ __forceinline__ void codes8(const uchar *q, uint &lo, uint &hi) {
    const uint *at = (const uint *)((size_t)q & ~(size_t)3);
    const uint shift = 8 * ((size_t)q & 3);
    const uint a = at[0], b = at[1];
    const uint c = shift != 0 ? at[2] : 0u;
    lo = __funnelshift_r(a, b, shift);
    hi = __funnelshift_r(b, c, shift);
}

// Rows to a warp: the inputs a lane reads serve four rows.
#ifndef Q8_0_ROWS
#define Q8_0_ROWS 4
#endif

// A lane takes a quarter of a block at a time, eight codes and eight
// inputs, in each of the warp's rows; the inputs are read once for all.
// Blocks to a multiprocessor: see WARPS in common.cuh. One row to a warp
// is fastest left to the compiler.
#if Q8_0_ROWS > 1
#define Q8_0_BOUNDS __launch_bounds__(WARPS * LANES, 8)
#else
#define Q8_0_BOUNDS
#endif
extern "C" __global__ void Q8_0_BOUNDS matvec_q8_0(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(Q8_0_ROWS)
    const uint units = p.cols / 8;
    const uint row_bytes = (p.cols / 32) * 34;
    const uchar *r[Q8_0_ROWS];
    #pragma unroll
    for (int i = 0; i < Q8_0_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[Q8_0_ROWS];
        #pragma unroll
        for (int i = 0; i < Q8_0_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint u = lane; u < units; u += LANES) {
            float4 x0, x1;
            X8(x + 8 * u, x0, x1);
            #pragma unroll
            for (int i = 0; i < Q8_0_ROWS; i++) {
                const uchar *q = r[i] + (u / 4) * 34;
                uint lo, hi;
                codes8(q + 2 + 8 * (u % 4), lo, hi);
                sum[i] += half_even(q) * (dot(sbytes4(lo), x0) + dot(sbytes4(hi), x1));
            }
        }
        write_rows<Q8_0_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *q = row + (k / 32) * 34;
    const float d = half_even(q);
    const uchar *codes = q + 2 + k % 32;
    for (uint i = 0; i < 16; i++) {
        out[i] = (float)(signed char)codes[i] * d;
    }
}
