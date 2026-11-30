// Q4_K: blocks of 256 weights in 144 bytes, `half d; half dmin;
// uchar scales[12]; uchar qs[128]`. The block is four runs of 64 weights,
// run k from qs[32k..32k + 32]: the low nibbles are its first 32 weights
// (sub-block 2k), the high nibbles the next 32 (sub-block 2k + 1). Each
// sub-block has a 6-bit scale and a 6-bit min packed into `scales` (see
// scale_min_k4 in quant/kquant.rs). A weight is d * scale * code -
// dmin * min.
//
// Each half of a warp takes half of its rows, and its sixteen lanes share
// a block, one block per step, so a row of 9 or 12 blocks keeps every lane
// busy to the end. Lane k of a half takes run k / 4 and, from 8 (k % 4)
// into it, one 64-bit word of codes: eight weights of sub-block 2 (k / 4)
// from the low nibbles, eight of the next from the high ones. Sixteen
// weights to a lane read the block's scales half as often as eight did.
// Each sub-block's sum is scaled once, and its min times the sum of its
// inputs subtracted once, and the scales and mins are unpacked in 16-bit
// pairs, as in ggml's kernel_mul_mv_q4_K_f32 (ggml-metal, mul_mv.metal,
// MIT). Reads the weights in 64-bit words.
//
// decode16's sixteen weights are those ggml's dequantize_q4_K (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as q4_k_block in
// quant/kquant.rs multiplies them.

static __device__ __forceinline__ float4 nibbles(uint q) {
    return ubytes4(q & 0x0f0f0f0fu);
}

#ifndef Q4_K_ROWS
#define Q4_K_ROWS 4
#endif
#define Q4_K_HALF (Q4_K_ROWS / 2)

// Blocks to a multiprocessor: see WARPS in common.cuh. The output head's
// eight rows to a warp are fastest left to the compiler.
#if Q4_K_ROWS <= 4
#define Q4_K_BOUNDS __launch_bounds__(WARPS * LANES, 8)
#else
#define Q4_K_BOUNDS
#endif
extern "C" __global__ void Q4_K_BOUNDS matvec_q4_k(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(Q4_K_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 144;
    const uint m = lane % 16;
    const uint run = m / 4;
    const uint at = 8 * (m % 4);
    const uint pair = 2 * (run % 2);
    const bool packed = run >= 2;
    const uchar *r[Q4_K_HALF];
    #pragma unroll
    for (int i = 0; i < Q4_K_HALF; i++) {
        r[i] = ROW_AT((lane / 16) * Q4_K_HALF + i, row_bytes);
    }
    MATVEC_EACH
        float sum[Q4_K_HALF];
        #pragma unroll
        for (int i = 0; i < Q4_K_HALF; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = 0; b < blocks; b++) {
            const float *xb = x + 256 * b + 64 * run + at;
            float4 a0, a1, b0, b1;
            X8(xb, a0, a1);
            X8(xb + 32, b0, b1);
            const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float ya = dot(a0, one) + dot(a1, one), yb = dot(b0, one) + dot(b1, one);
            #pragma unroll
            for (int i = 0; i < Q4_K_HALF; i++) {
                const uchar *block = r[i] + b * 144;
                const uint *words = (const uint *)block;
                const float2 dm = half_pair(words[0]);
                const uint lo = u16_at(block + 4 + pair);
                const uint mid = u16_at(block + 8 + pair);
                const uint hi = u16_at(block + 12 + pair);
                const uint s = packed ? (hi & 0x0f0fu) | ((lo & 0xc0c0u) >> 2) : lo & 0x3f3fu;
                const uint mn = packed ? ((hi >> 4) & 0x0f0fu) | ((mid & 0xc0c0u) >> 2) : mid & 0x3f3fu;
                const uint2 q = *(const uint2 *)(block + 16 + 32 * run + at);
                const float sa = dot(a0, nibbles(q.x)) + dot(a1, nibbles(q.y));
                const float sb = dot(b0, nibbles(q.x >> 4)) + dot(b1, nibbles(q.y >> 4));
                sum[i] += dm.x * (sa * (float)(s & 63u) + sb * (float)(s >> 8))
                        - dm.y * (ya * (float)(mn & 63u) + yb * (float)(mn >> 8));
            }
        }
        write_half_rows<Q4_K_HALF>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// The 6-bit scale and min of sub-block `j` (0 to 7) from the twelve bytes
// at `q`, as scale_min_k4 in quant/kquant.rs unpacks them.
static __device__ __forceinline__ uint2 scale_min(const uchar *q, uint j) {
    if (j < 4) {
        return make_uint2(q[j] & 63u, q[j + 4] & 63u);
    }
    return make_uint2((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// Sixteen weights are half of a sub-block: sixteen bytes of codes, their
// low or high nibbles.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 144;
    const uint j = k % 256;
    const uint sub = j / 32;
    const uint2 sm = scale_min(block + 4, sub);
    const float ds = half_even(block) * (float)sm.x;
    const float dm = half_even(block + 2) * (float)sm.y;
    const uint *q = (const uint *)(block + 16 + 32 * (j / 64) + j % 32);
    const uint shift = 4 * (sub % 2);
    for (uint i = 0; i < 4; i++) {
        put4(out + 4 * i, ds * nibbles(q[i] >> shift) - dm);
    }
}
