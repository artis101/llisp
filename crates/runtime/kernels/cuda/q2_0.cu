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

// Code j of the eight in the low sixteen bits of `q`, less one, times
// 4^j, where `q` has the bits of 2^23 above them: the code where it lies,
// in the mantissa of 2^23, is the float 2^23 + code * 4^j exactly, and
// taking 2^23 + 4^j away is exact too. Two steps a weight, where shifting
// the code down and converting it take four; the 4^-j goes on the input
// instead, and changes neither the product nor any sum, being a power of
// two (short of inputs below 2^-112, whose bits it would cut).
template <int J>
static __device__ __forceinline__ float code_at(uint q) {
    return __uint_as_float(q & (0x4b000000u | (3u << (2 * J)))) - (8388608.0f + (float)(1u << (2 * J)));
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
            X8(x + 64 * b + 8 * k, lo, hi);
            lo = make_float4(lo.x, lo.y * 0x1p-2f, lo.z * 0x1p-4f, lo.w * 0x1p-6f);
            hi = make_float4(hi.x * 0x1p-8f, hi.y * 0x1p-10f, hi.z * 0x1p-12f, hi.w * 0x1p-14f);
            #pragma unroll
            for (int i = 0; i < Q2_0_ROWS; i++) {
                const uchar *block = r[i] + b * 18;
                const uint q = u16_at(block + 2 + 2 * k) | 0x4b000000u;
                const float4 w0 = make_float4(code_at<0>(q), code_at<1>(q), code_at<2>(q), code_at<3>(q));
                const float4 w1 = make_float4(code_at<4>(q), code_at<5>(q), code_at<6>(q), code_at<7>(q));
                const float part = dot(lo, w0) + dot(hi, w1);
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
