// IQ3_XXS: blocks of 256 weights in 98 bytes, `half d; uchar qs[64];
// ushort sas[16]`. Each byte of qs is a grid index for four weights; the
// eight words of sas, one for each 32 weights, are laid out as an IQ2_XXS
// group's last four bytes: four 7-bit sign indices from the bottom, each
// for eight weights, and a 4-bit scale `s` on top. A weight is
// d * (0.5 + s) * 0.5 * grid value * sign. Needs iq3_xxs_grid.cuh.
//
// Laid out over the lanes as iq2_xxs.cu is: two lanes share a group of
// 32 weights, each taking sixteen (four index bytes, two sign indices), so
// the 32 lanes cover two blocks per step. The group's sum is scaled once,
// and the 0.5 once per row, as in ggml's kernel_mul_mv_iq3_xxs_f32
// (ggml-metal, mul_mv.metal, MIT).
//
// decode16's sixteen weights are those ggml's dequantize_iq3_xxs (ggml-
// metal, dequantize.h, MIT) gives for one `il`, multiplied as iq3_xxs_block
// in quant/iq.rs multiplies them.

#ifndef IQ3_XXS_ROWS
#define IQ3_XXS_ROWS 4
#endif

extern "C" __global__ void matvec_iq3_xxs(MATVEC_ARGS) {
    MATVEC_JOB_ROWS(IQ3_XXS_ROWS)
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 98;
    const uint side = lane % 2;
    const uint s = (lane / 2) % 8;
    const uchar *r[IQ3_XXS_ROWS];
    #pragma unroll
    for (int i = 0; i < IQ3_XXS_ROWS; i++) {
        r[i] = ROW_AT(i, row_bytes);
    }
    MATVEC_EACH
        float sum[IQ3_XXS_ROWS];
        #pragma unroll
        for (int i = 0; i < IQ3_XXS_ROWS; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 16; b < blocks; b += 2) {
            const float *xb = x + 256 * b + 32 * s + 16 * side;
            float4 x0, x1, x2, x3;
            X8(xb, x0, x1);
            X8(xb + 8, x2, x3);
            #pragma unroll
            for (int i = 0; i < IQ3_XXS_ROWS; i++) {
                const uchar *block = r[i] + b * 98;
                const uchar *q = block + 2 + 8 * s + 4 * side;
                const uint idx = u16_at(q) | (u16_at(q + 2) << 16);
                const uchar *sas = block + 66 + 4 * s;
                const uint aux = u16_at(sas) | (u16_at(sas + 2) << 16);
                const uint shift = 14 * side;
                const uint s0 = iq2_signs((aux >> shift) & 127u);
                const uint s1 = iq2_signs((aux >> (shift + 7)) & 127u);
                const float part = dot(x0, signed4(iq3xxs_grid[idx & 255u], s0))
                                 + dot(x1, signed4(iq3xxs_grid[(idx >> 8) & 255u], s0 >> 4))
                                 + dot(x2, signed4(iq3xxs_grid[(idx >> 16) & 255u], s1))
                                 + dot(x3, signed4(iq3xxs_grid[idx >> 24], s1 >> 4));
                sum[i] += half_even(block) * (0.5f + (float)(aux >> 28)) * part;
            }
        }
        #pragma unroll
        for (int i = 0; i < IQ3_XXS_ROWS; i++) {
            sum[i] *= 0.5f;
        }
        write_rows<IQ3_XXS_ROWS>(y, row_scale, row0, p.rows, sum, lane);
    MATVEC_END
}

// Sixteen weights are half of a group: what one lane of the matvec takes.
static __device__ __forceinline__ void decode16(const uchar *row, uint k, float *out) {
    const uchar *block = row + (k / 256) * 98;
    const uint s = (k % 256) / 32;
    const uint side = ((k % 256) / 16) % 2;
    const uchar *q = block + 2 + 8 * s + 4 * side;
    const uint idx = u16_at(q) | (u16_at(q + 2) << 16);
    const uchar *sas = block + 66 + 4 * s;
    const uint aux = u16_at(sas) | (u16_at(sas + 2) << 16);
    const uint s0 = iq2_signs((aux >> (14 * side)) & 127u);
    const uint s1 = iq2_signs((aux >> (14 * side + 7)) & 127u);
    const float scale = half_even(block) * (0.5f + (float)(aux >> 28)) * 0.5f;
    put4(out, signed4(iq3xxs_grid[idx & 255u], s0) * scale);
    put4(out + 4, signed4(iq3xxs_grid[(idx >> 8) & 255u], s0 >> 4) * scale);
    put4(out + 8, signed4(iq3xxs_grid[(idx >> 16) & 255u], s1) * scale);
    put4(out + 12, signed4(iq3xxs_grid[idx >> 24], s1 >> 4) * scale);
}
