// Q5_K: blocks of 256 weights in 176 bytes, `half d; half dmin;
// uchar scales[12]; uchar qh[32]; uchar qs[128]`. As Q4_K, with a fifth
// bit on each code: byte l of qh holds it for weight l of each of the
// eight 32-weight sub-blocks, sub-block s at bit s. A weight is
// d * scale * code - dmin * min.
//
// Eight lanes share a block, so the 32 lanes cover four blocks per step.
// Lane k of the eight takes eight weights of each of sub-blocks 2h,
// 2h + 1, 2h + 4 and 2h + 5 (h = k / 4), from 8 (k % 4) into each: two
// words of low nibbles from run h and two from run h + 2, and the two
// words of qh that hold their fifth bits. The lane layout, the scale and
// min unpacking and the arithmetic (each sub-block's sum scaled once, its
// min times the sum of its inputs subtracted once) follow ggml's
// kernel_mul_mv_q4_K_f32 and kernel_mul_mv_q5_K_f32 (ggml-metal,
// mul_mv.metal, MIT). One block per step, as q4_k.metal does it, measured
// no faster here. Reads the weights in 32-bit words.
//
// decode16's sixteen weights are those ggml's dequantize_q5_K (ggml-metal,
// dequantize.h, MIT) gives for one `il`, multiplied as q5_k_block in
// quant/kquant.rs multiplies them.

// Four codes: the low nibbles of `q`, with bit 0 of each byte of `high`
// as their fifth bit.
static inline float4 codes5(uint q, uint high) {
    return float4(as_type<uchar4>((q & 0x0f0f0f0fu) | ((high & 0x01010101u) << 4)));
}

kernel void matvec_q5_k(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant MatvecParams &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]],
                        device const float *scales [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    MATVEC_JOB
    const uint blocks = p.cols / 256;
    const uint row_bytes = blocks * 176;
    const uint k = lane % 8;
    const uint h = k / 4;
    const uint at = 8 * (k % 4);
    const uint bit = 2 * h;
    device const uchar *r = w + ulong(row) * row_bytes;
    MATVEC_EACH
        float sum = 0.0f;
        for (uint b = lane / 8; b < blocks; b += 4) {
            device const float *xb = x + 256 * b + 64 * h + at;
            float4 a0, a1, b0, b1, c0, c1, d0, d1;
            x8(xb, a0, a1);
            x8(xb + 32, b0, b1);
            x8(xb + 128, c0, c1);
            x8(xb + 160, d0, d1);
            device const uchar *block = r + b * 176;
            device const uint *words = (device const uint *)block;
            const float2 dm = float2(as_type<half2>(words[0]));
            const uint lo = u16_at(block + 4 + 2 * h);
            const uint mid = u16_at(block + 8 + 2 * h);
            const uint hi = u16_at(block + 12 + 2 * h);
            const uint s01 = lo & 0x3f3fu;
            const uint m01 = mid & 0x3f3fu;
            const uint s45 = (hi & 0x0f0fu) | ((lo & 0xc0c0u) >> 2);
            const uint m45 = ((hi >> 4) & 0x0f0fu) | ((mid & 0xc0c0u) >> 2);
            device const uint *qh = words + (16 + at) / 4;
            device const uint *q1 = words + (48 + 32 * h + at) / 4;
            device const uint *q2 = q1 + 16;
            const uint h0 = qh[0] >> bit, h1 = qh[1] >> bit;
            const uint u0 = q1[0], u1 = q1[1], v0 = q2[0], v1 = q2[1];
            const float sa = dot(a0, codes5(u0, h0)) + dot(a1, codes5(u1, h1));
            const float sb = dot(b0, codes5(u0 >> 4, h0 >> 1)) + dot(b1, codes5(u1 >> 4, h1 >> 1));
            const float sc = dot(c0, codes5(v0, h0 >> 4)) + dot(c1, codes5(v1, h1 >> 4));
            const float sd = dot(d0, codes5(v0 >> 4, h0 >> 5)) + dot(d1, codes5(v1 >> 4, h1 >> 5));
            const float4 one = float4(1.0f);
            const float ya = dot(a0 + a1, one), yb = dot(b0 + b1, one);
            const float yc = dot(c0 + c1, one), yd = dot(d0 + d1, one);
            sum += dm.x * (sa * float(s01 & 63u) + sb * float(s01 >> 8)
                           + sc * float(s45 & 63u) + sd * float(s45 >> 8))
                 - dm.y * (ya * float(m01 & 63u) + yb * float(m01 >> 8)
                           + yc * float(m45 & 63u) + yd * float(m45 >> 8));
        }
        write_row(y, row_scale, row, sum, lane);
    MATVEC_END
}

// The 6-bit scale and min of sub-block `j` (0 to 7) from the twelve bytes
// at `q`, as scale_min_k4 in quant/kquant.rs unpacks them.
static inline uint2 scale_min(device const uchar *q, uint j) {
    if (j < 4) {
        return uint2(q[j] & 63u, q[j + 4] & 63u);
    }
    return uint2((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// Sixteen weights are half of a sub-block: sixteen bytes of low nibbles,
// low or high, and the sixteen bytes of qh that hold the sub-block's
// fifth bits.
static inline void decode16(device const uchar *row, uint k, thread float4x4 &out) {
    device const uchar *block = row + (k / 256) * 176;
    const uint j = k % 256;
    const uint sub = j / 32;
    const uint2 sm = scale_min(block + 4, sub);
    const float ds = half_even(block) * float(sm.x);
    const float dm = half_even(block + 2) * float(sm.y);
    device const uint *qh = (device const uint *)(block + 16 + j % 32);
    device const uint *q = (device const uint *)(block + 48 + 32 * (j / 64) + j % 32);
    const uint shift = 4 * (sub % 2);
    for (uint i = 0; i < 4; i++) {
        out[i] = ds * codes5(q[i] >> shift, qh[i] >> sub) - dm;
    }
}
