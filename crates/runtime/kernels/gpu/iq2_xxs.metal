// IQ2_XXS: blocks of 256 weights in 66 bytes, `half d; ushort qs[32]`,
// eight groups of eight bytes, one for each 32 weights. A group's first
// four bytes are grid indices, one for each eight weights; its last four
// are a little-endian word of four 7-bit sign indices from the bottom and
// a 4-bit scale `s` on top. A weight is d * (0.5 + s) * 0.25 * grid value
// * sign. Needs iq2_xxs_grid.metal.
// The matvec reads the same grid as halves, iq2xxs_grid_h, which gpu.rs
// makes (half_tables).
//
// Two lanes share a group, each taking sixteen weights: its two index
// bytes are one word, and the group's sign and scale word is read by two
// lanes instead of four. The 32 lanes cover two blocks per step. The
// group's sum is scaled once, and the 0.25 once per row, as in ggml's
// kernel_mul_mv_iq2_xxs_f32 (ggml-metal, mul_mv.metal, MIT). Grid and
// signs as in iq2_s.metal (halves4, flip4).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.
//
// decode16's sixteen weights are those ggml's dequantize_iq2_xxs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq2_xxs_block
// in quant/iq.rs multiplies them.

kernel void matvec_iq2_xxs(device const uchar *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant MatvecParams &p [[buffer(3)]],
                           device const uint *ids [[buffer(4)]],
                           device const float *scales [[buffer(5)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 66;
    const uint side = lane % 2;
    const uint s = (lane / 2) % 8;
    const uint shift = 14 * side;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 16; b < blocks; b += 2) {
            device const float *xb = x + 256 * b + 32 * s + 16 * side;
            float4 x0, x1, x2, x3;
            x8(xb, x0, x1);
            x8(xb + 8, x2, x3);
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 66;
                    device const uchar *q = block + 2 + 8 * s;
                    const uint idx = u16_at(q + 2 * side);
                    const uint aux = u16_at(q + 4) | (u16_at(q + 6) << 16);
                    const uint4 g0 = iq2xxs_grid_h[idx & 255u];
                    const uint4 g1 = iq2xxs_grid_h[idx >> 8];
                    const uint s0 = iq2_signs((aux >> shift) & 127u);
                    const uint s1 = iq2_signs((aux >> (shift + 7)) & 127u);
                    const float part = dot(flip4(x0, s0), halves4(g0.xy)) + dot(flip4(x1, s0 >> 4), halves4(g0.zw))
                                     + dot(flip4(x2, s1), halves4(g1.xy)) + dot(flip4(x3, s1 >> 4), halves4(g1.zw));
                    sum[i] += half_even(block) * (0.5f + float(aux >> 28)) * part;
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

// Sixteen weights are half of a group: what one lane of the matvec takes.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 66;
    const uint s = (k % 256) / 32;
    const uint side = ((k % 256) / 16) % 2;
    device const uchar *q = block + 2 + 8 * s;
    const uint idx = u16_at(q + 2 * side);
    const uint aux = u16_at(q + 4) | (u16_at(q + 6) << 16);
    const uint2 g0 = iq2xxs_grid[idx & 255u];
    const uint2 g1 = iq2xxs_grid[idx >> 8];
    const uint s0 = iq2_signs((aux >> (14 * side)) & 127u);
    const uint s1 = iq2_signs((aux >> (14 * side + 7)) & 127u);
    const float scale = half_even(block) * (0.5f + float(aux >> 28)) * 0.25f;
    out[0] = signed4(g0.x, s0) * scale;
    out[1] = signed4(g0.y, s0 >> 4) * scale;
    out[2] = signed4(g1.x, s1) * scale;
    out[3] = signed4(g1.y, s1 >> 4) * scale;
}
