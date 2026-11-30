// IQ2_S: blocks of 256 weights in 82 bytes, `half d; uchar qs[32];
// uchar signs[32]; uchar qh[8]; uchar scales[8]`. The grid index of the
// eight weights `l` (0 to 3) of 32-weight group `g` is ten bits: qs[4g + l]
// with bits 2l and 2l + 1 of qh[g] above it; their signs are the plain
// byte signs[4g + l], bit j for weight j. Scales as IQ2_XS. A weight is
// d * (0.5 + s) * 0.25 * grid value * sign. Needs iq2_s_grid.metal.
// The matvec reads the same grid as halves, iq2s_grid_h, which gpu.rs
// makes (half_tables).
//
// Lane k of each half of the SIMD group takes the sixteen weights from
// 16k, two eights that share their qh and scale bytes, so the 32 lanes
// cover two blocks per step. The grid is read as halves (halves4) and
// the signs negate the inputs (flip4), both in common.metal: on this
// device those are cheaper than converting signed bytes, and the time
// here goes to that arithmetic and the grid lookups more than to memory.
// The decode follows ggml's kernel_mul_mv_iq2_s_f32 (ggml-metal,
// mul_mv.metal, MIT).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.

kernel void matvec_iq2_s(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant MatvecParams &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 82;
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
                    device const uchar *block = r + i * row_bytes + b * 82;
                    const uint qs = u16_at(block + 2 + 2 * k);
                    const uint signs = u16_at(block + 34 + 2 * k);
                    const uint qh = uint(block[66 + k / 2]) >> (4 * (k % 2));
                    const uint4 g0 = iq2s_grid_h[(qs & 255u) | ((qh << 8) & 0x300u)];
                    const uint4 g1 = iq2s_grid_h[(qs >> 8) | ((qh << 6) & 0x300u)];
                    const uint s = (block[74 + k / 2] >> (4 * (k % 2))) & 15u;
                    const float part = dot(flip4(x0, signs), halves4(g0.xy)) + dot(flip4(x1, signs >> 4), halves4(g0.zw))
                                     + dot(flip4(x2, signs >> 8), halves4(g1.xy)) + dot(flip4(x3, signs >> 12), halves4(g1.zw));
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

// Sixteen weights are two of a block's 32 groups of eight.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 82;
    const float d = half_even(block);
    for (uint half_ = 0; half_ < 2; half_++) {
        const uint l = (k % 256) / 8 + half_;
        const uint g = l / 4;
        const uint index = block[2 + l] | ((uint(block[66 + g]) << (8 - 2 * (l % 4))) & 0x300u);
        const uint2 grid = iq2s_grid[index];
        const uint signs = block[34 + l];
        const uint s = (block[74 + g] >> (4 * ((l / 2) % 2))) & 15u;
        const float scale = d * (0.5f + float(s)) * 0.25f;
        out[2 * half_] = signed4(grid.x, signs) * scale;
        out[2 * half_ + 1] = signed4(grid.y, signs >> 4) * scale;
    }
}
