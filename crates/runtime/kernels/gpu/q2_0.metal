// Q2_0: blocks of 64 weights in 18 bytes, `half d; uchar qs[16]`, four
// 2-bit codes to a byte, the first weight in the lowest bits. A weight is
// (code - 1) * d.
//
// Eight lanes share a block, lane k of them the eight weights from 8k (one
// 16-bit word of codes), so the 32 lanes cover four blocks per step. As
// in ggml's dequantize_q2_0 (ggml-metal, MIT), the codes are shifted out
// of the word and one is subtracted before the product, which is exact
// (codes4).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.
//
// decode16's sixteen weights are those ggml's dequantize_q2_0 (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as q2_0_block in
// quant/simple.rs multiplies them.

// The four 2-bit codes in the low byte of `q`, lowest first, less one,
// as floats, exactly: each code is put in the mantissa of 2^23, and
// 2^23 + 1 taken off again.
static inline float4 codes4(uint q) {
    return as_type<float4>(((uint4(q) >> uint4(0, 2, 4, 6)) & 3u) | 0x4b000000u) - 8388609.0f;
}

kernel void matvec_q2_0(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant MatvecParams &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]],
                        device const float *scales [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 64;
    const uint row_bytes = blocks * 18;
    const uint k = lane % 8;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 8; b < blocks; b += 4) {
            float4 lo, hi;
            x8(x + 64 * b + 8 * k, lo, hi);
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 18;
                    const uint q = u16_at(block + 2 + 2 * k);
                    const float part = dot(lo, codes4(q)) + dot(hi, codes4(q >> 8));
                    sum[i] += half_even(block) * part;
                }
            }
        }
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            if (i < span_rows) {
                write_row(y, row_scale, row + i, sum[i], lane);
            }
        }
    MATVEC_END
}

// Sixteen weights are four bytes of codes, one float4 to a byte.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 64) * 18;
    const float d = half_even(block);
    device const uchar *qs = block + 2 + (k % 64) / 4;
    const uint q = u16_at(qs) | (u16_at(qs + 2) << 16);
    for (uint i = 0; i < 4; i++) {
        out[i] = (float4((uint4(q >> (8 * i)) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * d;
    }
}
