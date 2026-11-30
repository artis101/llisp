// IQ2_XS: blocks of 256 weights in 74 bytes, `half d; ushort qs[32];
// uchar scales[8]`. Each `qs` word covers eight weights: a 9-bit grid
// index below a 7-bit sign index. Each scale byte covers 32 weights, its
// low nibble the first sixteen and its high nibble the last sixteen. A
// weight is d * (0.5 + s) * 0.25 * grid value * sign. Needs
// iq2_xs_grid.metal.
// The matvec reads the same grid as halves, iq2xs_grid_h, which gpu.rs
// makes (half_tables).
//
// Lane k of each half of the SIMD group takes the sixteen weights from
// 16k, two `qs` words that share a scale nibble, so the 32 lanes cover
// two blocks per step. Grid and signs as in iq2_s.metal (halves4,
// flip4). The decode follows ggml's kernel_mul_mv_iq2_xs_f32 (ggml-metal,
// mul_mv.metal, MIT).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.
//
// decode16's sixteen weights are those ggml's dequantize_iq2_xs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq2_xs_block
// in quant/iq.rs multiplies them.

kernel void matvec_iq2_xs(device const uchar *w [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant MatvecParams &p [[buffer(3)]],
                          device const uint *ids [[buffer(4)]],
                          device const float *scales [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 74;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        const uint k = lane % 16;
        for (uint b = lane / 16; b < blocks; b += 2) {
            device const float *xs = x + 256 * b + 16 * k;
            float4 x0, x1, x2, x3;
            x8(xs, x0, x1);
            x8(xs + 8, x2, x3);
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 74;
                    const uint q0 = u16_at(block + 2 + 4 * k);
                    const uint q1 = u16_at(block + 4 + 4 * k);
                    const uint4 g0 = iq2xs_grid_h[q0 & 511u];
                    const uint4 g1 = iq2xs_grid_h[q1 & 511u];
                    const uint s0 = iq2_signs(q0 >> 9);
                    const uint s1 = iq2_signs(q1 >> 9);
                    const uint s = (block[66 + k / 2] >> (4 * (k % 2))) & 15u;
                    const float part = dot(flip4(x0, s0), halves4(g0.xy)) + dot(flip4(x1, s0 >> 4), halves4(g0.zw))
                                     + dot(flip4(x2, s1), halves4(g1.xy)) + dot(flip4(x3, s1 >> 4), halves4(g1.zw));
                    sum[i] += half_even(block) * (0.5f + float(s)) * part;
                }
            }
        }
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            if (i < span_rows) {
                write_row(y, row_scale, row + i, sum[i] * 0.25f, lane);
            }
        }
    MATVEC_END
}

// Sixteen weights are two of a block's 32 eights, which share a scale
// nibble.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 74;
    const uint e = (k % 256) / 8;
    const uint s = (block[66 + e / 4] >> (4 * ((e / 2) % 2))) & 15u;
    const float scale = half_even(block) * (0.5f + float(s)) * 0.25f;
    for (uint i = 0; i < 2; i++) {
        const uint q = u16_at(block + 2 + 2 * (e + i));
        const uint2 grid = iq2xs_grid[q & 511u];
        const uint signs = iq2_signs(q >> 9);
        out[2 * i] = signed4(grid.x, signs) * scale;
        out[2 * i + 1] = signed4(grid.y, signs >> 4) * scale;
    }
}
