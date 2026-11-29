// IQ3_XXS: blocks of 256 weights in 98 bytes, `half d; uchar qs[64];
// ushort sas[16]`. Each byte of qs is a grid index for four weights; the
// eight words of sas, one for each 32 weights, are laid out as an IQ2_XXS
// group's last four bytes: four 7-bit sign indices from the bottom, each
// for eight weights, and a 4-bit scale `s` on top. A weight is
// d * (0.5 + s) * 0.5 * grid value * sign. Needs iq3_xxs_grid.metal.
//
// Laid out over the lanes as iq2_xxs.metal is: two lanes share a group of
// 32 weights, each taking sixteen (four index bytes, two sign indices), so
// the 32 lanes cover two blocks per step. The group's sum is scaled once,
// and the 0.5 once per row, as in ggml's kernel_mul_mv_iq3_xxs_f32
// (ggml-metal, mul_mv.metal, MIT).
//
// decode16's sixteen weights are those ggml's dequantize_iq3_xxs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq3_xxs_block
// in quant/iq.rs multiplies them.

kernel void matvec_iq3_xxs(device const uchar *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant MatvecParams &p [[buffer(3)]],
                           device const uint *ids [[buffer(4)]],
                           device const float *scales [[buffer(5)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 98;
    const uint side = lane % 2;
    const uint s = (lane / 2) % 8;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum = 0.0f;
        for (uint b = lane / 16; b < blocks; b += 2) {
            device const float *xb = x + 256 * b + 32 * s + 16 * side;
            float4 x0, x1, x2, x3;
            x8(xb, x0, x1);
            x8(xb + 8, x2, x3);
            device const uchar *block = r + b * 98;
            device const uchar *q = block + 2 + 8 * s + 4 * side;
            const uint idx = u16_at(q) | (u16_at(q + 2) << 16);
            device const uchar *sas = block + 66 + 4 * s;
            const uint aux = u16_at(sas) | (u16_at(sas + 2) << 16);
            const uint shift = 14 * side;
            const uint s0 = iq2_signs((aux >> shift) & 127u);
            const uint s1 = iq2_signs((aux >> (shift + 7)) & 127u);
            const float part = dot(x0, signed4(iq3xxs_grid[idx & 255u], s0))
                             + dot(x1, signed4(iq3xxs_grid[(idx >> 8) & 255u], s0 >> 4))
                             + dot(x2, signed4(iq3xxs_grid[(idx >> 16) & 255u], s1))
                             + dot(x3, signed4(iq3xxs_grid[idx >> 24], s1 >> 4));
            sum += half_even(block) * (0.5f + float(aux >> 28)) * part;
        }
        sum *= 0.5f;
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

// Sixteen weights are half of a group: what one lane of the matvec takes.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 98;
    const uint s = (k % 256) / 32;
    const uint side = ((k % 256) / 16) % 2;
    device const uchar *q = block + 2 + 8 * s + 4 * side;
    const uint idx = u16_at(q) | (u16_at(q + 2) << 16);
    device const uchar *sas = block + 66 + 4 * s;
    const uint aux = u16_at(sas) | (u16_at(sas + 2) << 16);
    const uint s0 = iq2_signs((aux >> (14 * side)) & 127u);
    const uint s1 = iq2_signs((aux >> (14 * side + 7)) & 127u);
    const float scale = half_even(block) * (0.5f + float(aux >> 28)) * 0.5f;
    out[0] = signed4(iq3xxs_grid[idx & 255u], s0) * scale;
    out[1] = signed4(iq3xxs_grid[(idx >> 8) & 255u], s0 >> 4) * scale;
    out[2] = signed4(iq3xxs_grid[(idx >> 16) & 255u], s1) * scale;
    out[3] = signed4(iq3xxs_grid[idx >> 24], s1 >> 4) * scale;
}
