// Q6_K: blocks of 256 weights in 210 bytes, `uchar ql[128]; uchar qh[64];
// int8 scales[16]; half d`. The block is two halves of 128 weights. In
// half n, byte l of qh[32n..] (l from 0 to 31) holds the top two bits of
// weights l, l + 32, l + 64 and l + 96, from the bottom up; their low four
// bits are the low nibbles of ql[64n + l] and ql[64n + 32 + l], then the
// high nibbles of the same. Sixteen weights share a scale. A weight is
// d * scale * (code - 32).
//
// Sixteen lanes share a block, so the 32 lanes cover two blocks per step.
// Lane k of the sixteen takes the four weights from l = 4 (k % 8) of each
// quarter of half k / 8: a 32-bit word of ql for each pair of quarters
// and one of qh. As in ggml's kernel_mul_mv_q6_K_f32 (ggml-metal,
// mul_mv.metal, MIT), whose lane layout this follows, the 32 is taken off
// each code before the product. The block is not a multiple of four bytes
// long, so its words are read as 16-bit halves.
//
// decode16's sixteen weights are those ggml's dequantize_q6_K (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as q6_k_block in
// quant/kquant.rs multiplies them.

static __device__ __forceinline__ uint u32_at(const uchar *p) {
    return u16_at(p) | (u16_at(p + 2) << 16);
}

// Four codes from four low nibbles and four 2-bit top parts already in
// bits 4 and 5, less 32.
static __device__ __forceinline__ float4 codes6(uint low, uint top) {
    return ubytes4((low & 0x0f0f0f0fu) | (top & 0x30303030u)) - 32.0f;
}

#ifndef Q6_K_ROWS
#define Q6_K_ROWS 4
#endif

// Blocks to a multiprocessor: see WARPS in common.cuh.
extern "C" __global__ void __launch_bounds__(WARPS * LANES, 6) matvec_q6_k(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(Q6_K_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 210;
    const uint n = (lane / 8) % 2;
    const uint l = 4 * (lane % 8);
    const uchar *r[Q6_K_ROWS];
    #pragma unroll
    for (int i = 0; i < Q6_K_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[Q6_K_ROWS];
        #pragma unroll
        for (int i = 0; i < Q6_K_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 16; b < blocks; b += 2) {
            const float *xb = x + 256 * b + 128 * n + l;
            const float4 x0 = x4(xb);
            const float4 x1 = x4(xb + 32);
            const float4 x2 = x4(xb + 64);
            const float4 x3 = x4(xb + 96);
            #pragma unroll
            for (int i = 0; i < Q6_K_ROWS; i++) {
                const uchar *block = r[i] + b * 210;
                const uint q1 = u32_at(block + 64 * n + l);
                const uint q2 = u32_at(block + 64 * n + 32 + l);
                const uint qh = u32_at(block + 128 + 32 * n + l);
                const signed char *sc = (const signed char *)block + 192 + 8 * n + l / 16;
                const float part = dot(x0, codes6(q1, qh << 4)) * (float)sc[0]
                                 + dot(x1, codes6(q2, qh << 2)) * (float)sc[2]
                                 + dot(x2, codes6(q1 >> 4, qh)) * (float)sc[4]
                                 + dot(x3, codes6(q2 >> 4, qh >> 2)) * (float)sc[6];
                sum[i] += half_even(block + 208) * part;
            }
        }
        write_rows<Q6_K_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are those of one of the block's sixteen scales: sixteen
// low nibbles and sixteen top bit pairs.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 210;
    const uint j = k % 256;
    const uint n = j / 128;
    const uint quarter = (j % 128) / 32;
    const uint l = j % 32;
    const uchar *ql = block + 64 * n + 32 * (quarter % 2) + l;
    const uchar *qh = block + 128 + 32 * n + l;
    const signed char sc = ((const signed char *)block)[192 + 8 * n + 2 * quarter + l / 16];
    const float scale = half_even(block + 208) * (float)sc;
    for (uint i = 0; i < 4; i++) {
        const uint low = u32_at(ql + 4 * i) >> (4 * (quarter / 2));
        const uint top = (u32_at(qh + 4 * i) >> (2 * quarter)) << 4;
        put4(out + 4 * i, codes6(low, top) * scale);
    }
}
