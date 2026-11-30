// MXFP4: blocks of 32 weights in 17 bytes, `uchar e; uchar qs[16]`, byte
// j's low nibble weight j and its high nibble weight j + 16. A weight is
// kvalues_fp4[code] * 2^(e - 128). Needs fp4.metal.
//
// Four lanes share a block, lane k of them bytes 4k to 4k + 3, so the 32
// lanes cover eight blocks per step. Blocks are 17 bytes, so the bytes are
// read one by one. After ggml's kernel_mul_mv_mxfp4_f32 (ggml-metal, MIT).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.
//
// decode16's sixteen weights are those ggml's dequantize_mxfp4 (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as mxfp4_block in
// quant/fp4.rs multiplies them.

// Half of what an E8M0 byte stands for, 2^(e - 128), as ggml has it: bytes
// 0 and 1 are f32 subnormals, which the device may flush to zero.
static inline float e8m0_half(uint e) {
    return as_type<float>(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}

kernel void matvec_mxfp4(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant MatvecParams &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 32;
    const uint row_bytes = blocks * 17;
    const uint k = lane % 4;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 4; b < blocks; b += 8) {
            device const float *xb = x + 32 * b + 4 * k;
            const float4 lo = float4(*(device const packed_float4 *)xb);
            const float4 hi = float4(*(device const packed_float4 *)(xb + 16));
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 17;
                    device const uchar *qs = block + 1 + 4 * k;
                    const uint q = uint(qs[0]) | (uint(qs[1]) << 8) | (uint(qs[2]) << 16) | (uint(qs[3]) << 24);
                    const float part = dot(lo, e2m1(q, 0)) + dot(hi, e2m1(q, 1));
                    sum[i] += e8m0_half(block[0]) * (part * E2M1_UNSCALE);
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

// Sixteen weights are the low or the high nibbles of a block's sixteen
// bytes. The code is unscaled
// before the block's scale multiplies it, so that no product overflows
// that the decoder's does not.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 32) * 17;
    const float d = e8m0_half(block[0]);
    const uint h = (k % 32) / 16;
    for (uint i = 0; i < 4; i++) {
        device const uchar *qs = block + 1 + 4 * i;
        const uint q = uint(qs[0]) | (uint(qs[1]) << 8) | (uint(qs[2]) << 16) | (uint(qs[3]) << 24);
        out[i] = (e2m1(q, h) * E2M1_UNSCALE) * d;
    }
}
