// NVFP4: blocks of 64 weights in 36 bytes, `uchar d[4]; uchar qs[32]`:
// four runs of sixteen weights, run s scaled by the UE4M3 byte d[s] and
// coded in the eight bytes qs[8s ..], byte j's low nibble weight j of the
// run and its high nibble weight j + 8. A weight is kvalues_fp4[code] *
// ue4m3_half(d[s]). Needs fp4.metal.
//
// Eight lanes share a block, lane k of them half a run: run k / 2, bytes
// 4 (k % 2) to 4 (k % 2) + 3, read as one word. After ggml's
// kernel_mul_mv_nvfp4_f32 (ggml-metal, MIT).
//
// Each SIMD group takes four rows (MATVEC_SPAN, set in gpu.rs), a step's
// inputs loaded once for all four: a row alone is too little work for a
// SIMD group, and four of them measured fastest.

// Half of what a UE4M3 byte stands for, with ggml's quirks: 0x00 and 0x7f
// are zero, the top bit is ignored, and so 0xff is 240.
static inline float ue4m3_half(uint b) {
    const uint e = (b >> 3) & 15u;
    const uint m = b & 7u;
    const float value = e == 0 ? float(m) * (1.0f / 1024.0f) : as_type<float>(((e + 119u) << 23) | (m << 20));
    return (b == 0u || b == 0x7fu) ? 0.0f : value;
}

kernel void matvec_nvfp4(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant MatvecParams &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]],
                         device const float *scales [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB_SPAN(MATVEC_SPAN)
    const uint blocks = p.cols / 64;
    const uint row_bytes = blocks * 36;
    const uint k = lane % 8;
    const uint run = k / 2;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum[MATVEC_SPAN];
        for (uint i = 0; i < MATVEC_SPAN; i++) {
            sum[i] = 0.0f;
        }
        for (uint b = lane / 8; b < blocks; b += 4) {
            device const float *xb = x + 64 * b + 16 * run + 4 * (k % 2);
            const float4 lo = float4(*(device const packed_float4 *)xb);
            const float4 hi = float4(*(device const packed_float4 *)(xb + 8));
            for (uint i = 0; i < MATVEC_SPAN; i++) {
                if (i < span_rows) {
                    device const uchar *block = r + i * row_bytes + b * 36;
                    const uint q = *(device const uint *)(block + 4 + 4 * k);
                    const float part = dot(lo, e2m1(q, 0)) + dot(hi, e2m1(q, 1));
                    sum[i] += ue4m3_half(block[run]) * (part * E2M1_UNSCALE);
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

// Sixteen weights are one run.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 64) * 36;
    const uint run = (k % 64) / 16;
    device const uint *q = (device const uint *)(block + 4 + 8 * run);
    const float scale = ue4m3_half(block[run]) * E2M1_UNSCALE;
    out[0] = e2m1(q[0], 0) * scale;
    out[1] = e2m1(q[1], 0) * scale;
    out[2] = e2m1(q[0], 1) * scale;
    out[3] = e2m1(q[1], 1) * scale;
}
