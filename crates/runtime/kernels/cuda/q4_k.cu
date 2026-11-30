// Q4_K: blocks of 256 weights in 144 bytes, `half d; half dmin;
// uchar scales[12]; uchar qs[128]`. The block is four runs of 64 weights,
// run k from qs[32k..32k + 32]: the low nibbles are its first 32 weights
// (sub-block 2k), the high nibbles the next 32 (sub-block 2k + 1). Each
// sub-block has a 6-bit scale and a 6-bit min packed into `scales` (see
// scale_min_k4 in quant/kquant.rs). A weight is d * scale * code -
// dmin * min.
//
// All 32 lanes share a block, one block per step, so a row of 9 or 12
// blocks keeps every lane busy to the end. Lane k takes run k / 8 and,
// from 4 (k % 8) into it, one 32-bit word of codes: four weights of
// sub-block 2 (k / 8) from the low nibbles, four of the next from the high
// ones. Each sub-block's sum is scaled once, and its min times the sum of
// its inputs subtracted once, and the scales and mins are unpacked in
// 16-bit pairs, as in ggml's kernel_mul_mv_q4_K_f32 (ggml-metal,
// mul_mv.metal, MIT). Reads the weights in 32-bit words.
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

extern "C" __global__ void matvec_q4_k(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(Q4_K_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 144;
    const uint run = lane / 8;
    const uint at = 4 * (lane % 8);
    // Runs 0 and 1 have their sub-blocks' scales and mins in the low six
    // bits of bytes 2 run, 2 run + 1 and 4 + 2 run, 5 + 2 run; runs 2 and 3
    // have the low four bits of each in bytes 8 + 2 (run - 2) and on, and
    // the top two on top of the first four bytes.
    const uint pair = 2 * (run % 2);
    const bool packed = run >= 2;
    const uchar *r[Q4_K_ROWS];
    #pragma unroll
    for (int i = 0; i < Q4_K_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[Q4_K_ROWS];
        #pragma unroll
        for (int i = 0; i < Q4_K_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = 0; b < blocks; b++) {
            const float *xb = x + 256 * b + 64 * run + at;
            const float4 a0 = x4(xb);
            const float4 b0 = x4(xb + 32);
            const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float ya = dot(a0, one), yb = dot(b0, one);
            #pragma unroll
            for (int i = 0; i < Q4_K_ROWS; i++) {
                const uchar *block = r[i] + b * 144;
                const uint *words = (const uint *)block;
                const float2 dm = half_pair(words[0]);
                const uint lo = u16_at(block + 4 + pair);
                const uint mid = u16_at(block + 8 + pair);
                const uint hi = u16_at(block + 12 + pair);
                const uint s = packed ? (hi & 0x0f0fu) | ((lo & 0xc0c0u) >> 2) : lo & 0x3f3fu;
                const uint m = packed ? ((hi >> 4) & 0x0f0fu) | ((mid & 0xc0c0u) >> 2) : mid & 0x3f3fu;
                const uint *q = words + (16 + 32 * run + at) / 4;
                const uint u0 = q[0];
                const float sa = dot(a0, nibbles(u0));
                const float sb = dot(b0, nibbles(u0 >> 4));
                sum[i] += dm.x * (sa * (float)(s & 63u) + sb * (float)(s >> 8))
                        - dm.y * (ya * (float)(m & 63u) + yb * (float)(m >> 8));
            }
        }
        write_rows<Q4_K_ROWS>(y, row_scale, row0, p.rows, sum, lane);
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
