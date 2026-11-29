// IQ2_XS: blocks of 256 weights in 74 bytes, `half d; ushort qs[32];
// uchar scales[8]`. Each `qs` word covers eight weights: a 9-bit grid
// index below a 7-bit sign index. Each scale byte covers 32 weights, its
// low nibble the first sixteen and its high nibble the last sixteen. A
// weight is d * (0.5 + s) * 0.25 * grid value * sign. Needs
// iq2_xs_grid.metal.
//
// Lane k takes the eight weights from 8k of every block, so the 32 lanes
// cover one block per step and none idles (sixteen to a lane measured no
// faster here). The decode follows ggml's kernel_mul_mv_iq2_xs_f32
// (ggml-metal, mul_mv.metal, MIT).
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
    MATVEC_JOB
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 74;
    const uint nibble = 4 * ((lane / 2) % 2);
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum = 0.0f;
        device const float *xb = x + 8 * lane;
        for (uint b = 0; b < blocks; b++, xb += 256) {
            float4 lo, hi;
            x8(xb, lo, hi);
            device const uchar *block = r + b * 74;
            const uint q = u16_at(block + 2 + 2 * lane);
            const uint2 grid = iq2xs_grid[q & 511u];
            const uint signs = iq2_signs(q >> 9);
            const uint s = (block[66 + lane / 4] >> nibble) & 15u;
            const float part = dot(lo, signed4(grid.x, signs)) + dot(hi, signed4(grid.y, signs >> 4));
            sum += half_even(block) * (0.5f + float(s)) * part;
        }
        sum *= 0.25f;
        write_row(y, row_scale, row, sum, lane);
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
