// IQ1_S: blocks of 256 weights in 50 bytes, `half d; uchar qs[32];
// ushort qh[8]`. qh[g] covers weights 32g to 32g + 31: from the bottom,
// four 3-bit high parts of the grid indices of its four eights, a 3-bit
// scale `s` and a bit that makes delta negative. The grid index of eight
// `l` is qs[4g + l] with bits 3l to 3l + 2 of qh[g] above it, and a grid
// entry is eight values from {-1, 0, 1}. A weight is
// d * (2s + 1) * (value + delta), delta = +-0.125. Needs iq1_s_grid.metal.
//
// Lane k of each half of the SIMD group takes the sixteen weights from
// 16k, two eights that share a `qh` word, so the 32 lanes cover two
// blocks per step. The delta term is delta * (sum of x), once per
// sixteen, as in ggml's kernel_mul_mv_iq1_s_f32 (ggml-metal, MIT); the
// grid values are kept signed, not shifted to 0..2 as ggml has them, so
// that nothing large cancels.
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.
//
// decode16's sixteen weights are those ggml's dequantize_iq1_s (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as iq1_s_block in
// quant/iq.rs multiplies them.

// The four values of a grid word, low first, as floats, exactly: each
// byte, -1, 0 or 1, moved up by 128 and put in the mantissa of 2^23,
// and 2^23 + 128 taken off again.
static inline float4 grid4(uint word) {
    return as_type<float4>(((uint4(word ^ 0x80808080u) >> uint4(0, 8, 16, 24)) & 0xffu) | 0x4b000000u) - 8388736.0f;
}

kernel void matvec_iq1_s(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant MatvecParams &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 50;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        const uint k = lane % 16;
        const uint low = 6 * (k % 2);
        for (uint b = lane / 16; b < blocks; b += 2) {
            device const float *xs = x + 256 * b + 16 * k;
            float4 x0, x1, x2, x3;
            x8(xs, x0, x1);
            x8(xs + 8, x2, x3);
            const float4 both = (x0 + x1) + (x2 + x3);
            const float sumx = (both.x + both.y) + (both.z + both.w);
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 50;
                    const uint h = u16_at(block + 34 + 2 * (k / 2));
                    const uint qs = u16_at(block + 2 + 2 * k);
                    const uint2 g0 = iq1s_grid[(qs & 255u) | (((h >> low) & 7u) << 8)];
                    const uint2 g1 = iq1s_grid[(qs >> 8) | (((h >> (low + 3)) & 7u) << 8)];
                    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
                    const float part = dot(x0, grid4(g0.x)) + dot(x1, grid4(g0.y))
                                     + dot(x2, grid4(g1.x)) + dot(x3, grid4(g1.y)) + delta * sumx;
                    sum[i] += half_even(block) * float(2 * ((h >> 12) & 7u) + 1) * part;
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

// Sixteen weights are two of a block's 32 eights, which share a `qh`
// word.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 50;
    const uint e = (k % 256) / 8;
    const uint h = u16_at(block + 34 + 2 * (e / 4));
    const float dl = half_even(block) * float(2 * ((h >> 12) & 7u) + 1);
    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
    for (uint i = 0; i < 2; i++) {
        const uint l = e + i;
        const uint2 grid = iq1s_grid[block[2 + l] | (((h >> (3 * (l % 4))) & 7u) << 8)];
        out[2 * i] = dl * (float4(as_type<char4>(grid.x)) + delta);
        out[2 * i + 1] = dl * (float4(as_type<char4>(grid.y)) + delta);
    }
}
