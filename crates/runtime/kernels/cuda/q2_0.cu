// Q2_0: blocks of 64 weights in 18 bytes, `half d; uchar qs[16]`, four
// 2-bit codes to a byte, the first weight in the lowest bits. A weight is
// (code - 1) * d.
//
// Eight lanes share a block, lane k of them the eight weights from 8k (one
// 16-bit word of codes), so the 32 lanes cover four blocks per step. As
// in ggml's dequantize_q2_0 (ggml-metal, MIT), the codes are shifted out
// of the word and one is subtracted before the product, which is exact.
//
// decode16's sixteen weights are those ggml's dequantize_q2_0 (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as q2_0_block in
// quant/simple.rs multiplies them.

// The four 2-bit codes in the low byte of `q`, first in the lowest bits,
// less one.
static __device__ __forceinline__ float4 codes2(uint q) {
    return make_float4((float)(q & 3u), (float)((q >> 2) & 3u),
                       (float)((q >> 4) & 3u), (float)((q >> 6) & 3u)) - 1.0f;
}

#ifndef Q2_0_ROWS
#define Q2_0_ROWS 4
#endif

extern "C" __global__ void matvec_q2_0(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(Q2_0_ROWS)
    const uint blocks = p.cols / 64;
    const uint row_bytes = blocks * 18;
    const uint k = lane % 8;
    const uchar *r[Q2_0_ROWS];
    #pragma unroll
    for (int i = 0; i < Q2_0_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[Q2_0_ROWS];
        #pragma unroll
        for (int i = 0; i < Q2_0_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 8; b < blocks; b += 4) {
            float4 lo, hi;
            x8(x + 64 * b + 8 * k, lo, hi);
            #pragma unroll
            for (int i = 0; i < Q2_0_ROWS; i++) {
                const uchar *block = r[i] + b * 18;
                const uint q = u16_at(block + 2 + 2 * k);
                const float part = dot(lo, codes2(q)) + dot(hi, codes2(q >> 8));
                sum[i] += half_even(block) * part;
            }
        }
        write_rows<Q2_0_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are four bytes of codes, four weights to a byte.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 64) * 18;
    const float d = half_even(block);
    const uchar *qs = block + 2 + (k % 64) / 4;
    const uint q = u16_at(qs) | (u16_at(qs + 2) << 16);
    for (uint i = 0; i < 4; i++) {
        put4(out + 4 * i, codes2(q >> (8 * i)) * d);
    }
}
